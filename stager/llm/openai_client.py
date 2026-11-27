"""OpenAI LLM Provider implementation for STAGER.

This module implements the LLMProvider protocol for OpenAI models (GPT-5.2).
It uses the OpenAI Responses API with structured output (JSON schema) for
reliable parsing of StepResponse.

Per Spec-06:
- Uses response_format with JSON schema for structured output
- Implements rate limiting via aiolimiter
- Implements retry logic via tenacity
- Tracks token usage and cost
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from aiolimiter import AsyncLimiter
from openai import APIConnectionError, AsyncOpenAI, RateLimitError
from pydantic import ValidationError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from stager.config import Settings, settings
from stager.llm.circuit_breaker import CircuitBreaker, CircuitBreakerConfig
from stager.llm.converters import (
    count_images_in_messages,
    get_system_prompt_for_openai,
    messages_to_openai_input,
)
from stager.llm.io_logging import record_model_io
from stager.llm.model_registry import DEFAULT_OPENAI_MODEL, validate_model_id
from stager.llm.pricing import calculate_cost, calculate_image_cost_openai
from stager.llm.protocol import (
    LLMError,
    LLMParseError,
    LLMResponse,
    Message,
    StepResponse,
    TokenUsage,
)
from stager.llm.schemas import step_response_json_schema_openai
from stager.utils.logging import get_logger

logger = get_logger(__name__)


# =============================================================================
# Type Protocols
# =============================================================================


@runtime_checkable
class _OpenAIResponseUsage(Protocol):
    """Protocol for OpenAI API response usage data.

    This captures the expected interface for token usage from OpenAI's
    Responses API without coupling to the SDK's internal types.

    Note: The SDK's ResponseUsage uses non-nullable int, but we keep
    defensive None checks in case SDK behavior changes.
    """

    input_tokens: int
    output_tokens: int


# =============================================================================
# Helper Functions
# =============================================================================


def _build_json_schema(
    *,
    coord_mode: str = "pixel",
    crop_mode: str = "box",
) -> dict[str, Any]:
    """Build JSON schema for StepResponse structured output.

    Uses the OpenAI-specific flattened schema (no oneOf).

    Returns:
        OpenAI-compatible JSON schema dictionary.
    """
    return {
        "name": "StepResponse",
        "strict": True,
        "schema": step_response_json_schema_openai(
            coord_mode=coord_mode,
            crop_mode=crop_mode,
        ),
    }


def _normalize_openai_response(data: dict[str, Any]) -> dict[str, Any]:
    """Convert OpenAI's flattened response to StepResponse-compatible format.

    The OpenAI schema has all action fields present with nulls for unused ones.
    This function filters out the null fields so pydantic can validate properly.

    Args:
        data: Raw parsed JSON from OpenAI response.

    Returns:
        Normalized dict suitable for StepResponse.model_validate().

    Raises:
        LLMParseError: If action_type is unknown.
    """
    if "action" not in data or not isinstance(data["action"], dict):
        return data

    action = data["action"]
    action_type = action.get("action_type")

    if action_type == "crop":
        normalized_action = {
            "action_type": "crop",
            "x": action.get("x"),
            "y": action.get("y"),
            "width": action.get("width"),
            "height": action.get("height"),
            "x_ratio": action.get("x_ratio"),
            "y_ratio": action.get("y_ratio"),
            "width_ratio": action.get("width_ratio"),
            "height_ratio": action.get("height_ratio"),
            "center_x": action.get("center_x"),
            "center_y": action.get("center_y"),
            "center_x_ratio": action.get("center_x_ratio"),
            "center_y_ratio": action.get("center_y_ratio"),
            "fov_size": action.get("fov_size"),
        }
    elif action_type == "answer":
        normalized_action = {
            "action_type": "answer",
            "answer_text": action.get("answer_text"),
        }
    elif action_type == "conch":
        normalized_action = {
            "action_type": "conch",
            "hypotheses": action.get("hypotheses"),
        }
    else:
        # Raise clear error instead of confusing pydantic discriminator error
        raise LLMParseError(
            (
                f"Unknown action_type '{action_type}'. Expected "
                "'crop', 'answer', or 'conch'."
            ),
            raw_output=str(action),
            provider="openai",
        )

    return {
        "reasoning": data.get("reasoning"),
        "action": normalized_action,
    }


def _calculate_openai_usage_and_cost(
    *,
    response_usage: _OpenAIResponseUsage | None,
    model: str,
    messages: list[Message],
) -> TokenUsage:
    if response_usage is None:
        raise LLMError(
            "API response missing usage data - cannot track costs",
            provider="openai",
            model=model,
        )
    prompt_tokens = response_usage.input_tokens
    completion_tokens = response_usage.output_tokens

    if prompt_tokens is None or completion_tokens is None:
        raise LLMError(
            "API response has None token counts "
            f"(input={prompt_tokens}, output={completion_tokens})",
            provider="openai",
            model=model,
        )

    total_tokens = prompt_tokens + completion_tokens

    text_cost = calculate_cost(model, prompt_tokens, completion_tokens)
    image_count = count_images_in_messages(messages)
    image_cost = calculate_image_cost_openai(model, image_count)
    total_cost = text_cost + image_cost

    return TokenUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        cost_usd=total_cost,
    )


def _parse_openai_step_response(
    *,
    output_text: str | None,
    model: str,
    token_usage: TokenUsage,
) -> StepResponse:
    if output_text is None:
        raise LLMParseError(
            "No output text in response",
            provider="openai",
            model=model,
            usage=token_usage,
        )
    if not output_text.strip():
        raise LLMParseError(
            "Empty output text in response",
            raw_output=output_text,
            provider="openai",
            model=model,
            usage=token_usage,
        )

    try:
        # Parse JSON using raw_decode to handle trailing text (BUG-038 B2)
        # LLMs sometimes append explanatory text after the JSON object
        decoder = json.JSONDecoder()
        leading_ws = len(output_text) - len(output_text.lstrip())
        raw_data, end_idx = decoder.raw_decode(output_text, idx=leading_ws)
        if end_idx < len(output_text.rstrip()):
            logger.debug(
                "Ignored trailing text after JSON: %s",
                output_text[end_idx:].strip()[:50],
            )
        normalized_data = _normalize_openai_response(raw_data)
        return StepResponse.model_validate(normalized_data)
    except json.JSONDecodeError as e:
        raise LLMParseError(
            f"Failed to parse JSON: {e}",
            raw_output=output_text,
            provider="openai",
            model=model,
            usage=token_usage,
        ) from e
    except ValidationError as e:
        raise LLMParseError(
            f"Failed to parse StepResponse: {e}",
            raw_output=output_text,
            provider="openai",
            model=model,
            usage=token_usage,
        ) from e
    except LLMParseError as e:
        raise LLMParseError(
            str(e),
            raw_output=e.raw_output,
            provider=e.provider or "openai",
            model=e.model or model,
            usage=token_usage,
        ) from e


@dataclass
class OpenAIProvider:
    """OpenAI LLM provider implementation.

    Uses the Responses API with JSON schema for structured output.
    Implements rate limiting, retry logic, and circuit breaker.

    Usage:
        provider = OpenAIProvider()
        response = await provider.generate_response(messages)
    """

    model: str = DEFAULT_OPENAI_MODEL
    settings: Settings = field(default_factory=lambda: settings)
    log_model_io: bool = False
    model_io_log_dir: str | None = None
    coord_mode: str = "pixel"
    crop_mode: str = "box"

    # Internal state (initialized in __post_init__)
    _client: AsyncOpenAI = field(init=False, repr=False)
    _limiter: AsyncLimiter = field(init=False, repr=False)
    _circuit_breaker: CircuitBreaker = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Initialize the OpenAI client and rate limiter."""
        validate_model_id(self.model, provider="openai")
        api_key = self.settings.require_openai_key()
        self._client = AsyncOpenAI(api_key=api_key)
        self._limiter = AsyncLimiter(
            max_rate=self.settings.OPENAI_RPM,
            time_period=60,
        )
        self._circuit_breaker = CircuitBreaker(
            provider_name="openai",
            config=CircuitBreakerConfig(
                failure_threshold=10,
                cooldown_seconds=60.0,
            ),
        )

    def get_model_name(self) -> str:
        """Get the model identifier."""
        return self.model

    def get_provider_name(self) -> str | None:
        return "openai"

    def get_target_size(self) -> int:
        """Get the target image size for OpenAI (1000px per paper)."""
        return self.settings.IMAGE_SIZE_OPENAI

    async def generate_response(self, messages: list[Message]) -> LLMResponse:
        """Generate a response from OpenAI.

        Args:
            messages: Conversation history.

        Returns:
            LLMResponse with parsed StepResponse and metadata.

        Raises:
            LLMError: If API call fails after retries.
            LLMParseError: If response cannot be parsed.
            CircuitBreakerOpenError: If circuit is open.
        """
        self._circuit_breaker.check()

        try:
            return await self._call_with_retry(messages)
        except LLMParseError:
            # Schema/prompt mismatch: don't treat as provider outage.
            raise
        except (RateLimitError, APIConnectionError) as e:
            self._circuit_breaker.record_failure()
            raise LLMError(
                f"OpenAI API call failed after retries: {e}",
                provider="openai",
                model=self.model,
                cause=e,
            ) from e
        # Note: Other exceptions (application bugs, validation errors, etc.)
        # propagate without tripping circuit breaker - only transient/remote
        # errors should affect circuit breaker state.

    # Retry configuration tuned for OpenAI API rate limits:
    # - min=1s wait prevents hammering on transient errors
    # - max=60s caps backoff to avoid long hangs
    # - 6 attempts provides ~2-3 min total with exponential backoff
    # These values match production recommendations; do not configure.
    @retry(
        wait=wait_random_exponential(min=1, max=60),
        stop=stop_after_attempt(6),
        retry=retry_if_exception_type((RateLimitError, APIConnectionError)),
        reraise=True,
    )
    async def _call_with_retry(self, messages: list[Message]) -> LLMResponse:
        """Make API call with retry logic.

        Args:
            messages: Conversation history.

        Returns:
            LLMResponse with parsed output.
        """
        try:
            # Build request
            system_prompt = get_system_prompt_for_openai(messages)
            input_messages = messages_to_openai_input(messages)

            # Make API call using responses.create for structured output
            json_schema = _build_json_schema(
                coord_mode=self.coord_mode,
                crop_mode=self.crop_mode,
            )
            request_payload = {
                "model": self.model,
                "input": input_messages,
                "instructions": system_prompt,
                "temperature": self.settings.OPENAI_TEMPERATURE,
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": json_schema["name"],
                        "schema": json_schema["schema"],
                        "strict": json_schema.get("strict", True),
                    }
                },
            }
            async with self._limiter:
                start_time = time.perf_counter()
                try:
                    response = await self._client.responses.create(  # type: ignore[call-overload]
                        **request_payload
                    )
                except (RateLimitError, APIConnectionError) as e:
                    latency_ms = (time.perf_counter() - start_time) * 1000
                    if self.log_model_io and self.model_io_log_dir is not None:
                        record_model_io(
                            log_dir=self.model_io_log_dir,
                            provider="openai",
                            model=self.model,
                            api="responses.create",
                            request=request_payload,
                            response=None,
                            latency_ms=latency_ms,
                            error=e,
                        )
                    raise

            latency_ms = (time.perf_counter() - start_time) * 1000
            if self.log_model_io and self.model_io_log_dir is not None:
                record_model_io(
                    log_dir=self.model_io_log_dir,
                    provider="openai",
                    model=self.model,
                    api="responses.create",
                    request=request_payload,
                    response=response,
                    latency_ms=latency_ms,
                )

            # Calculate usage and cost early so parse failures still record usage.
            token_usage = _calculate_openai_usage_and_cost(
                response_usage=response.usage,
                model=self.model,
                messages=messages,
            )
            step_response = _parse_openai_step_response(
                output_text=response.output_text,
                model=self.model,
                token_usage=token_usage,
            )

            self._circuit_breaker.record_success()

            return LLMResponse(
                step_response=step_response,
                usage=token_usage,
                model=self.model,
                latency_ms=latency_ms,
            )

        except (RateLimitError, APIConnectionError):
            # Let tenacity handle retries
            raise
        except LLMParseError:
            # Don't wrap parse errors
            raise
        except LLMError:
            # Don't wrap already-wrapped LLM errors
            raise
        except Exception as e:
            raise LLMError(
                f"OpenAI API call failed: {e}",
                provider="openai",
                model=self.model,
                cause=e,
            ) from e
