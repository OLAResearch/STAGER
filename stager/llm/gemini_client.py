"""Gemini LLM Provider implementation for STAGER.

This provider targets the Gemini Developer API via the REST generateContent
endpoint. It uses structured JSON output so the rest of STAGER can consume the
same StepResponse shape as the OpenAI and Qwen providers.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

import httpx
from aiolimiter import AsyncLimiter
from pydantic import ValidationError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from stager.config import Settings, settings
from stager.llm.circuit_breaker import CircuitBreaker, CircuitBreakerConfig
from stager.llm.converters import extract_system_prompt
from stager.llm.io_logging import record_model_io
from stager.llm.model_registry import DEFAULT_GOOGLE_MODEL, validate_model_id
from stager.llm.pricing import calculate_cost
from stager.llm.protocol import (
    LLMError,
    LLMParseError,
    LLMResponse,
    Message,
    MessageContent,
    StepResponse,
    TokenUsage,
)
from stager.llm.schemas import step_response_json_schema_openai
from stager.utils.logging import get_logger

logger = get_logger(__name__)

_GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
_CROP_CALL_RE = re.compile(
    r"crop\s*\(\s*(?P<body>.*?)\s*\)",
    re.IGNORECASE | re.DOTALL,
)
_ANSWER_CALL_RE = re.compile(
    r"answer\s*\(\s*(?P<body>.*?)\s*\)",
    re.IGNORECASE | re.DOTALL,
)
_FIELD_VALUE_RE = re.compile(r"(?P<key>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?P<value>.+)")


def _message_content_to_gemini(content: MessageContent) -> dict[str, Any]:
    if content.type == "text":
        if content.text is None:
            raise ValueError("Text content requires 'text' field")
        return {"text": content.text}

    if content.type == "image":
        if content.image_base64 is None:
            raise ValueError("Image content requires 'image_base64' field")
        return {
            "inline_data": {
                "mime_type": content.media_type,
                "data": content.image_base64,
            }
        }

    raise ValueError(f"Unknown content type: {content.type}")


def _message_to_gemini(message: Message) -> dict[str, Any]:
    if message.role == "system":
        raise ValueError(
            "System messages should be passed via system_instruction, "
            "not as Gemini contents."
        )
    if message.role == "assistant":
        for content in message.content:
            if content.type == "image":
                raise ValueError("Gemini assistant messages cannot contain images")

    return {
        "role": "model" if message.role == "assistant" else "user",
        "parts": [_message_content_to_gemini(c) for c in message.content],
    }


def messages_to_gemini_contents(messages: list[Message]) -> list[dict[str, Any]]:
    return [_message_to_gemini(m) for m in messages if m.role != "system"]


def _schema_for_gemini(schema: dict[str, Any]) -> dict[str, Any]:
    """Return a Gemini structured-output compatible JSON schema.

    Gemini supports a JSON Schema subset. Keep the OpenAI-friendly flattened
    action shape, but remove constraints that Gemini may reject even though
    Pydantic still validates the final parsed response.
    """

    def convert(value: Any) -> Any:
        if isinstance(value, list):
            return [convert(item) for item in value]
        if not isinstance(value, dict):
            return value

        result: dict[str, Any] = {}
        for key, child in value.items():
            if key == "minLength":
                continue
            if key == "exclusiveMinimum":
                if isinstance(child, int) and not isinstance(child, bool):
                    result["minimum"] = child + 1
                else:
                    result["minimum"] = child
                continue
            result[key] = convert(child)
        return result

    converted = convert(schema)
    if not isinstance(converted, dict):
        raise TypeError("Gemini schema conversion must produce an object")
    return converted


def _build_gemini_generation_config(
    *,
    temperature: float,
    max_tokens: int | None,
    coord_mode: str = "pixel",
    crop_mode: str = "box",
) -> dict[str, Any]:
    config = {
        "temperature": temperature,
        "responseMimeType": "application/json",
        "responseJsonSchema": _schema_for_gemini(
            step_response_json_schema_openai(
                coord_mode=coord_mode,
                crop_mode=crop_mode,
            )
        ),
    }
    if max_tokens is not None:
        config["maxOutputTokens"] = max_tokens
    return config


def _normalize_gemini_response(data: dict[str, Any]) -> dict[str, Any]:
    """Normalize flattened structured-output action fields for StepResponse."""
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
        raise LLMParseError(
            (
                f"Unknown action_type '{action_type}'. Expected "
                "'crop', 'answer', or 'conch'."
            ),
            raw_output=str(action),
            provider="google",
        )

    return {"reasoning": data.get("reasoning"), "action": normalized_action}


def _extract_gemini_output_text(response_json: dict[str, Any]) -> str | None:
    try:
        parts = response_json["candidates"][0]["content"]["parts"]
    except (KeyError, IndexError, TypeError):
        return None

    text_parts = [part.get("text") for part in parts if isinstance(part, dict)]
    joined = "".join(part for part in text_parts if isinstance(part, str))
    return joined or None


def _calculate_gemini_usage_and_cost(
    *,
    usage_metadata: dict[str, Any] | None,
    model: str,
) -> TokenUsage:
    if usage_metadata is None:
        raise LLMError(
            "API response missing usage data - cannot track costs",
            provider="google",
            model=model,
        )

    prompt_tokens = usage_metadata.get("promptTokenCount")
    candidate_tokens = usage_metadata.get("candidatesTokenCount")
    total_tokens = usage_metadata.get("totalTokenCount")

    if prompt_tokens is None or candidate_tokens is None or total_tokens is None:
        raise LLMError(
            "API response has missing token counts "
            f"(prompt={prompt_tokens}, candidates={candidate_tokens}, "
            f"total={total_tokens})",
            provider="google",
            model=model,
        )
    if not all(isinstance(v, int) for v in (prompt_tokens, candidate_tokens, total_tokens)):
        raise LLMError(
            "API response token counts must be integers",
            provider="google",
            model=model,
        )

    # Gemini bills output including thinking tokens. If totalTokenCount includes
    # hidden thinking tokens, total - prompt is the safer completion estimate.
    completion_tokens = max(candidate_tokens, total_tokens - prompt_tokens)
    total_for_record = prompt_tokens + completion_tokens
    cost = calculate_cost(model, prompt_tokens, completion_tokens)

    return TokenUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_for_record,
        cost_usd=cost,
    )


def _parse_gemini_text_fallback(output_text: str) -> StepResponse | None:
    text = output_text.strip()
    if not text:
        return None

    answer_match = _ANSWER_CALL_RE.search(text)
    if answer_match is not None:
        answer_text = answer_match.group("body").strip().strip('"').strip("'")
        if answer_text:
            return StepResponse.model_validate(
                {
                    "reasoning": text[: answer_match.start()].strip()
                    or "Model returned an answer action without JSON formatting.",
                    "action": {"action_type": "answer", "answer_text": answer_text},
                }
            )

    crop_match = _CROP_CALL_RE.search(text)
    if crop_match is None:
        return None

    body = crop_match.group("body")
    crop_fields: dict[str, Any] = {"action_type": "crop"}
    positional: list[str] = []
    for raw_part in body.split(","):
        part = raw_part.strip()
        if not part:
            continue
        field_match = _FIELD_VALUE_RE.fullmatch(part)
        if field_match is None:
            positional.append(part)
            continue
        key = field_match.group("key")
        value = field_match.group("value").strip()
        if key not in {
            "x",
            "y",
            "width",
            "height",
            "x_ratio",
            "y_ratio",
            "width_ratio",
            "height_ratio",
            "center_x",
            "center_y",
            "center_x_ratio",
            "center_y_ratio",
            "fov_size",
        }:
            return None
        try:
            crop_fields[key] = float(value) if key.endswith("_ratio") else int(value)
        except ValueError:
            return None

    if positional:
        if len(positional) != 4 or len(crop_fields) > 1:
            return None
        try:
            x, y, width, height = (int(value) for value in positional)
        except ValueError:
            return None
        crop_fields.update({"x": x, "y": y, "width": width, "height": height})

    if len(crop_fields) == 1:
        return None

    return StepResponse.model_validate(
        {
            "reasoning": text[: crop_match.start()].strip()
            or "Model returned a crop action without JSON formatting.",
            "action": crop_fields,
        }
    )


def _parse_gemini_step_response(
    *,
    output_text: str | None,
    model: str,
    token_usage: TokenUsage,
) -> StepResponse:
    if output_text is None:
        raise LLMParseError(
            "No output text in response",
            provider="google",
            model=model,
            usage=token_usage,
        )
    if not output_text.strip():
        raise LLMParseError(
            "Empty output text in response",
            raw_output=output_text,
            provider="google",
            model=model,
            usage=token_usage,
        )

    try:
        decoder = json.JSONDecoder()
        leading_ws = len(output_text) - len(output_text.lstrip())
        raw_data, end_idx = decoder.raw_decode(output_text, idx=leading_ws)
        if end_idx < len(output_text.rstrip()):
            logger.debug(
                "Ignored trailing text after Gemini JSON: %s",
                output_text[end_idx:].strip()[:50],
            )
        normalized_data = _normalize_gemini_response(raw_data)
        return StepResponse.model_validate(normalized_data)
    except json.JSONDecodeError as e:
        fallback = _parse_gemini_text_fallback(output_text)
        if fallback is not None:
            return fallback
        raise LLMParseError(
            f"Failed to parse JSON: {e}",
            raw_output=output_text,
            provider="google",
            model=model,
            usage=token_usage,
        ) from e
    except ValidationError as e:
        raise LLMParseError(
            f"Failed to parse StepResponse: {e}",
            raw_output=output_text,
            provider="google",
            model=model,
            usage=token_usage,
        ) from e
    except LLMParseError as e:
        raise LLMParseError(
            str(e),
            raw_output=e.raw_output,
            provider=e.provider or "google",
            model=e.model or model,
            usage=token_usage,
        ) from e


def _json_or_text_response(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        return response.text


def _http_error_message(e: httpx.HTTPStatusError) -> str:
    body = _json_or_text_response(e.response)
    return f"{e}; response body: {body}"


@dataclass
class GeminiProvider:
    """Gemini Developer API provider implementation."""

    model: str = DEFAULT_GOOGLE_MODEL
    settings: Settings = field(default_factory=lambda: settings)
    log_model_io: bool = False
    model_io_log_dir: str | None = None
    coord_mode: str = "pixel"
    crop_mode: str = "box"

    _client: httpx.AsyncClient = field(init=False, repr=False)
    _limiter: AsyncLimiter = field(init=False, repr=False)
    _circuit_breaker: CircuitBreaker = field(init=False, repr=False)
    _api_key: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        validate_model_id(self.model, provider="google")
        self._api_key = self.settings.require_google_key()
        self._client = httpx.AsyncClient(timeout=240.0)
        self._limiter = AsyncLimiter(
            max_rate=self.settings.GEMINI_RPM,
            time_period=60,
        )
        self._circuit_breaker = CircuitBreaker(
            provider_name="google",
            config=CircuitBreakerConfig(
                failure_threshold=10,
                cooldown_seconds=60.0,
            ),
        )

    def get_model_name(self) -> str:
        return self.model

    def get_provider_name(self) -> str | None:
        return "google"

    def get_target_size(self) -> int:
        return self.settings.IMAGE_SIZE_GEMINI

    async def generate_response(self, messages: list[Message]) -> LLMResponse:
        self._circuit_breaker.check()

        try:
            return await self._call_with_retry(messages)
        except LLMParseError:
            raise
        except (httpx.RequestError, httpx.HTTPStatusError, httpx.TimeoutException) as e:
            self._circuit_breaker.record_failure()
            message = _http_error_message(e) if isinstance(e, httpx.HTTPStatusError) else str(e)
            raise LLMError(
                f"Gemini API call failed after retries: {message}",
                provider="google",
                model=self.model,
                cause=e,
            ) from e

    @retry(
        wait=wait_random_exponential(min=1, max=60),
        stop=stop_after_attempt(6),
        retry=retry_if_exception_type(
            (httpx.RequestError, httpx.HTTPStatusError, httpx.TimeoutException)
        ),
        reraise=True,
    )
    async def _call_with_retry(self, messages: list[Message]) -> LLMResponse:
        try:
            system_prompt = extract_system_prompt(messages)
            request_payload = {
                "contents": messages_to_gemini_contents(messages),
                "generationConfig": _build_gemini_generation_config(
                    temperature=self.settings.GEMINI_TEMPERATURE,
                    max_tokens=self.settings.GEMINI_MAX_TOKENS,
                    coord_mode=self.coord_mode,
                    crop_mode=self.crop_mode,
                ),
            }
            if system_prompt:
                request_payload["system_instruction"] = {
                    "parts": [{"text": system_prompt}]
                }

            url = f"{_GEMINI_API_BASE}/models/{self.model}:generateContent"
            headers = {
                "Content-Type": "application/json",
                "x-goog-api-key": self._api_key,
            }

            async with self._limiter:
                start_time = time.perf_counter()
                try:
                    response = await self._client.post(
                        url,
                        headers=headers,
                        json=request_payload,
                    )
                    response.raise_for_status()
                except (httpx.RequestError, httpx.HTTPStatusError, httpx.TimeoutException) as e:
                    latency_ms = (time.perf_counter() - start_time) * 1000
                    if self.log_model_io and self.model_io_log_dir is not None:
                        record_model_io(
                            log_dir=self.model_io_log_dir,
                            provider="google",
                            model=self.model,
                            api="models.generateContent",
                            request=request_payload,
                            response=(
                                _json_or_text_response(e.response)
                                if isinstance(e, httpx.HTTPStatusError)
                                else None
                            ),
                            latency_ms=latency_ms,
                            error=e,
                        )
                    raise

            latency_ms = (time.perf_counter() - start_time) * 1000
            response_json = response.json()
            if self.log_model_io and self.model_io_log_dir is not None:
                record_model_io(
                    log_dir=self.model_io_log_dir,
                    provider="google",
                    model=self.model,
                    api="models.generateContent",
                    request=request_payload,
                    response=response_json,
                    latency_ms=latency_ms,
                )

            token_usage = _calculate_gemini_usage_and_cost(
                usage_metadata=response_json.get("usageMetadata"),
                model=self.model,
            )
            step_response = _parse_gemini_step_response(
                output_text=_extract_gemini_output_text(response_json),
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

        except (httpx.RequestError, httpx.HTTPStatusError, httpx.TimeoutException):
            raise
        except LLMParseError:
            raise
        except LLMError:
            raise
        except Exception as e:
            raise LLMError(
                f"Gemini API call failed: {e}",
                provider="google",
                model=self.model,
                cause=e,
            ) from e
