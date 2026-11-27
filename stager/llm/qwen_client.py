"""OpenAI-compatible Qwen provider implementation for STAGER.

This provider targets self-hosted Qwen VL servers that expose the OpenAI
Chat Completions API, such as vLLM, SGLang, or compatible gateways.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from aiolimiter import AsyncLimiter
from openai import APIConnectionError, APIStatusError, AsyncOpenAI, RateLimitError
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
from stager.llm.model_registry import DEFAULT_QWEN_MODEL, validate_model_id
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

_STEP_RESPONSE_SCHEMA_NAME = "StepResponse"


_PIXEL_BOX_CROP_ACTION_RE = re.compile(
    r"crop\s*\(\s*x\s*=\s*(?P<x>\d+)\s*,\s*y\s*=\s*(?P<y>\d+)\s*,\s*"
    r"width\s*=\s*(?P<width>\d+)\s*,\s*height\s*=\s*(?P<height>\d+)\s*\)",
    re.IGNORECASE | re.DOTALL,
)
_CROP_ACTION_CALL_RE = re.compile(
    r"crop\s*\(\s*(?P<body>.*?)\s*\)",
    re.IGNORECASE | re.DOTALL,
)
_ANSWER_ACTION_RE = re.compile(
    r"answer\s*\(\s*(?P<body>.*?)\s*\)",
    re.IGNORECASE | re.DOTALL,
)
_FIELD_VALUE_RE = re.compile(r"(?P<key>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?P<value>.+)")
_MARKDOWN_JSON_FENCE_MODELS = frozenset({"OpenGVLab/InternVL3-38B"})
_MARKDOWN_JSON_FENCE_RE = re.compile(
    r"\s*```(?:json)?\s*(?P<body>.*?)\s*```\s*",
    re.IGNORECASE | re.DOTALL,
)


@runtime_checkable
class _ChatCompletionUsage(Protocol):
    """Protocol for OpenAI-compatible chat completion usage data."""

    prompt_tokens: int
    completion_tokens: int


def _json_instruction(
    *,
    coord_mode: str = "pixel",
    crop_mode: str = "box",
    answer_schema_variant: str | None = None,
    include_evidence_need: bool = False,
    include_spatial_intent: bool = False,
    reasoning_only: bool = False,
    answer_only: bool = False,
) -> str:
    schema = step_response_json_schema_openai(
        coord_mode=coord_mode,
        crop_mode=crop_mode,
        answer_schema_variant=answer_schema_variant,
        include_evidence_need=include_evidence_need,
        include_spatial_intent=include_spatial_intent,
        reasoning_only=reasoning_only,
        answer_only=answer_only,
    )
    return (
        "Return ONLY one JSON object that matches this schema. "
        "Do not wrap it in Markdown or add extra text.\n"
        f"{json.dumps(schema, ensure_ascii=False)}"
    )


def _build_qwen_response_format(
    *,
    use_json_schema: bool,
    coord_mode: str = "pixel",
    crop_mode: str = "box",
    answer_schema_variant: str | None = None,
    include_evidence_need: bool = False,
    include_spatial_intent: bool = False,
    reasoning_only: bool = False,
    answer_only: bool = False,
) -> dict[str, Any]:
    """Build OpenAI-compatible response_format for JSON-only decoding."""
    if use_json_schema:
        return {
            "type": "json_schema",
            "json_schema": {
                "name": _STEP_RESPONSE_SCHEMA_NAME,
                "schema": step_response_json_schema_openai(
                    coord_mode=coord_mode,
                    crop_mode=crop_mode,
                    answer_schema_variant=answer_schema_variant,
                    include_evidence_need=include_evidence_need,
                    include_spatial_intent=include_spatial_intent,
                    reasoning_only=reasoning_only,
                    answer_only=answer_only,
                ),
                "strict": True,
            },
        }

    return {"type": "json_object"}


def _build_qwen_extra_body(extra_body_json: str | None) -> dict[str, Any] | None:
    """Parse optional OpenAI-compatible provider-specific request controls."""
    if extra_body_json is None or not extra_body_json.strip():
        return None

    try:
        extra_body = json.loads(extra_body_json)
    except json.JSONDecodeError as e:
        raise LLMError(
            f"QWEN_EXTRA_BODY_JSON is not valid JSON: {e}",
            provider="qwen",
        ) from e

    if not isinstance(extra_body, dict):
        raise LLMError(
            "QWEN_EXTRA_BODY_JSON must decode to a JSON object",
            provider="qwen",
        )

    return extra_body


def _message_content_to_qwen(content: MessageContent) -> dict[str, Any]:
    if content.type == "text":
        if content.text is None:
            raise ValueError("Text content requires 'text' field")
        return {"type": "text", "text": content.text}

    if content.type == "image":
        if content.image_base64 is None:
            raise ValueError("Image content requires 'image_base64' field")
        return {
            "type": "image_url",
            "image_url": {
                "url": f"data:{content.media_type};base64,{content.image_base64}"
            },
        }

    raise ValueError(f"Unknown content type: {content.type}")


def _messages_to_qwen_chat(
    messages: list[Message],
    *,
    coord_mode: str = "pixel",
    crop_mode: str = "box",
    answer_schema_variant: str | None = None,
    include_evidence_need: bool = False,
    include_spatial_intent: bool = False,
    reasoning_only: bool = False,
    answer_only: bool = False,
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []

    system_prompt = extract_system_prompt(messages)
    json_instruction = _json_instruction(
        coord_mode=coord_mode,
        crop_mode=crop_mode,
        answer_schema_variant=answer_schema_variant,
        include_evidence_need=include_evidence_need,
        include_spatial_intent=include_spatial_intent,
        reasoning_only=reasoning_only,
        answer_only=answer_only,
    )
    if system_prompt:
        result.append(
            {
                "role": "system",
                "content": f"{system_prompt}\n\n{json_instruction}",
            }
        )
    else:
        result.append({"role": "system", "content": json_instruction})

    for message in messages:
        if message.role == "system":
            continue

        content = [_message_content_to_qwen(c) for c in message.content]
        result.append({"role": message.role, "content": content})

    return result


def _normalize_qwen_response(
    data: dict[str, Any],
    *,
    include_evidence_need: bool = False,
    include_spatial_intent: bool = False,
    reasoning_only: bool = False,
) -> dict[str, Any]:
    """Normalize flattened OpenAI-style action fields for StepResponse."""
    if include_evidence_need and set(data) == {"answer"}:
        answer = data["answer"]
        if isinstance(answer, (str, int)) and not isinstance(answer, bool):
            answer_text = str(answer).strip()
            if answer_text:
                return {
                    "reasoning": "Final answer selected.",
                    "evidence_need": None,
                    "action": {
                        "action_type": "answer",
                        "answer_text": answer_text,
                    },
                }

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
        if include_spatial_intent:
            normalized_action.update(
                {
                    "direction": action.get("direction"),
                    "zoom": action.get("zoom"),
                }
            )
    elif action_type == "retrieve" and reasoning_only:
        normalized_action = {"action_type": "retrieve"}
    elif action_type == "answer":
        answer_text = action.get("answer_text")
        if isinstance(answer_text, dict):
            answer_text = json.dumps(answer_text, separators=(",", ":"))
        normalized_action = {
            "action_type": "answer",
            "answer_text": answer_text,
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
                "'crop', 'retrieve', 'answer', or 'conch'."
            ),
            raw_output=str(action),
            provider="qwen",
        )

    normalized = {"reasoning": data.get("reasoning"), "action": normalized_action}
    if include_evidence_need and "evidence_need" in data:
        evidence_need = data.get("evidence_need")
        normalized["evidence_need"] = (
            evidence_need.strip() if isinstance(evidence_need, str) else evidence_need
        )
    return normalized


def _validate_evidence_need(
    response: StepResponse,
    *,
    required: bool,
    raw_output: str,
    model: str,
    token_usage: TokenUsage,
) -> StepResponse:
    """Enforce the evidence-mode semantics that JSON Schema cannot express."""
    if not required:
        return response

    if response.action.action_type == "answer":
        return response.model_copy(update={"evidence_need": None})

    if response.evidence_need is None or not response.evidence_need.strip():
        raise LLMParseError(
            "evidence_need must be a non-empty string for non-answer actions",
            raw_output=raw_output,
            provider="qwen",
            model=model,
            usage=token_usage,
        )
    return response


def _validate_spatial_intent(
    response: StepResponse,
    *,
    required: bool,
    raw_output: str,
    model: str,
    token_usage: TokenUsage,
) -> StepResponse:
    """Require discrete spatial labels only for crop actions in the new mode."""
    if not required or response.action.action_type != "crop":
        return response
    if response.action.direction is None or response.action.zoom is None:
        raise LLMParseError(
            "direction and zoom are required for crop actions",
            raw_output=raw_output,
            provider="qwen",
            model=model,
            usage=token_usage,
        )
    return response


def _validate_numeric_choice_answer(
    response: StepResponse,
    *,
    required: bool,
    raw_output: str,
    model: str,
    token_usage: TokenUsage,
) -> StepResponse:
    """Reject malformed InternVL3-38B choices in the opt-in numeric schema."""
    if (
        required
        and model == "OpenGVLab/InternVL3-38B"
        and response.action.action_type == "answer"
    ):
        if re.fullmatch(r"[0-9]+", response.action.answer_text) is None:
            raise LLMParseError(
                "answer_text must be a numeric option",
                raw_output=raw_output,
                provider="qwen",
                model=model,
                usage=token_usage,
            )
    return response


def _calculate_qwen_usage_and_cost(
    *,
    response_usage: _ChatCompletionUsage | None,
    model: str,
) -> TokenUsage:
    if response_usage is None:
        raise LLMError(
            "API response missing usage data - cannot track costs",
            provider="qwen",
            model=model,
        )

    prompt_tokens = response_usage.prompt_tokens
    completion_tokens = response_usage.completion_tokens

    if prompt_tokens is None or completion_tokens is None:
        raise LLMError(
            "API response has None token counts "
            f"(prompt={prompt_tokens}, completion={completion_tokens})",
            provider="qwen",
            model=model,
        )

    total_tokens = prompt_tokens + completion_tokens

    return TokenUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        cost_usd=calculate_cost(model, prompt_tokens, completion_tokens),
    )


def _record_qwen_raw_output(
    *,
    output_text: str | None,
    model: str,
    token_usage: TokenUsage,
    raw_output_log_path: str | None,
) -> None:
    """Log and optionally persist the raw Qwen model output for debugging."""
    logger.info(
        "Raw Qwen model output",
        model=model,
        prompt_tokens=token_usage.prompt_tokens,
        completion_tokens=token_usage.completion_tokens,
        raw_output=output_text,
    )

    if raw_output_log_path is None:
        return

    record = {
        "timestamp": datetime.now(UTC).isoformat(),
        "model": model,
        "prompt_tokens": token_usage.prompt_tokens,
        "completion_tokens": token_usage.completion_tokens,
        "total_tokens": token_usage.total_tokens,
        "raw_output": output_text,
    }

    try:
        path = Path(raw_output_log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as e:
        logger.warning(
            "Failed to write raw Qwen model output",
            path=raw_output_log_path,
            error=str(e),
        )


def _extract_reasoning_and_action_text(
    output_text: str,
    *,
    include_evidence_need: bool = False,
) -> tuple[str, str, str | None] | None:
    text = output_text.strip()
    if not text:
        return None

    lower_text = text.lower()
    reasoning_idx = lower_text.find("reasoning:")
    action_idx = lower_text.find("action:")

    if action_idx == -1:
        return None

    evidence_need: str | None = None
    evidence_idx = lower_text.find("evidence need:")
    has_evidence_section = (
        include_evidence_need
        and evidence_idx != -1
        and evidence_idx < action_idx
    )
    reasoning_end_idx = evidence_idx if has_evidence_section else action_idx

    if reasoning_idx != -1 and reasoning_idx < reasoning_end_idx:
        reasoning = text[
            reasoning_idx + len("reasoning:") : reasoning_end_idx
        ].strip()
    else:
        reasoning = text[:reasoning_end_idx].strip()

    if has_evidence_section:
        raw_evidence_need = text[
            evidence_idx + len("evidence need:") : action_idx
        ].strip()
        if raw_evidence_need.lower() not in {"", "null", "none"}:
            evidence_need = raw_evidence_need

    action_text = text[action_idx + len("action:") :].strip()
    if not action_text:
        return None

    if not reasoning:
        reasoning = "Model returned an action without explicit JSON formatting."

    return reasoning, action_text, evidence_need


def _parse_fallback_answer_action(action_text: str) -> dict[str, Any]:
    match = _ANSWER_ACTION_RE.search(action_text)
    answer_text = action_text

    if match:
        answer_text = match.group("body").strip()
        field_match = _FIELD_VALUE_RE.fullmatch(answer_text)
        if field_match and field_match.group("key").lower() in {
            "answer",
            "answer_text",
            "final_answer",
        }:
            answer_text = field_match.group("value").strip()

    answer_text = answer_text.strip().strip('"').strip("'")
    if not answer_text:
        raise LLMParseError(
            "Fallback answer action was empty",
            raw_output=action_text,
            provider="qwen",
        )

    return {
        "action_type": "answer",
        "answer_text": answer_text,
    }


def _parse_fallback_crop_action(
    action_text: str,
    *,
    include_spatial_intent: bool = False,
) -> dict[str, Any] | None:
    match = _CROP_ACTION_CALL_RE.search(action_text)
    if match is None:
        return None

    crop_fields: dict[str, Any] = {"action_type": "crop"}
    for raw_part in match.group("body").split(","):
        part = raw_part.strip()
        if not part:
            continue

        field_match = _FIELD_VALUE_RE.fullmatch(part)
        if field_match is None:
            return None

        key = field_match.group("key")
        value = field_match.group("value").strip()
        numeric_fields = {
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
        }
        spatial_fields = {"direction", "zoom"}
        if key not in numeric_fields and not (
            include_spatial_intent and key in spatial_fields
        ):
            return None

        if key in spatial_fields:
            crop_fields[key] = value.strip('"').strip("'").lower()
            continue
        try:
            if key.endswith("_ratio"):
                crop_fields[key] = float(value)
            else:
                crop_fields[key] = int(value)
        except ValueError:
            return None

    return crop_fields if len(crop_fields) > 1 else None


def _parse_pixel_box_fallback_crop_action(action_text: str) -> dict[str, Any] | None:
    match = _PIXEL_BOX_CROP_ACTION_RE.search(action_text)
    if match is None:
        return None

    return {
        "action_type": "crop",
        "x": int(match.group("x")),
        "y": int(match.group("y")),
        "width": int(match.group("width")),
        "height": int(match.group("height")),
    }


def _parse_fallback_action_text(
    output_text: str,
    *,
    allow_generic_crop_fallback: bool = False,
    include_evidence_need: bool = False,
    include_spatial_intent: bool = False,
    reasoning_only: bool = False,
) -> dict[str, Any] | None:
    extracted = _extract_reasoning_and_action_text(
        output_text,
        include_evidence_need=include_evidence_need,
    )
    if extracted is None:
        return None

    reasoning, action_text, evidence_need = extracted

    def response_data(action: dict[str, Any]) -> dict[str, Any]:
        data: dict[str, Any] = {"reasoning": reasoning, "action": action}
        if include_evidence_need:
            data["evidence_need"] = evidence_need
        return data

    crop_action = _parse_pixel_box_fallback_crop_action(action_text)
    if crop_action is None and allow_generic_crop_fallback:
        crop_action = _parse_fallback_crop_action(
            action_text,
            include_spatial_intent=include_spatial_intent,
        )
    if crop_action is not None:
        return response_data(crop_action)

    action_text_lower = action_text.lower()
    if reasoning_only and action_text_lower.startswith("retrieve"):
        return response_data({"action_type": "retrieve"})
    if action_text_lower.startswith("answer"):
        return response_data(_parse_fallback_answer_action(action_text))

    return response_data(
        {
            "action_type": "answer",
            "answer_text": action_text.strip().strip('"').strip("'"),
        }
    )


def _env_flag_enabled(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _allows_generic_crop_fallback_from_env() -> bool:
    """Return whether generic crop text fallback is explicitly allowed."""
    return (
        _env_flag_enabled("QWEN_SFT_ALLOW_GENERIC_CROP_FALLBACK")
        or os.environ.get("BENCHMARK_NAME") in {"tcga", "gtex"}
    )


def _parse_qwen_step_response(
    *,
    output_text: str | None,
    model: str,
    token_usage: TokenUsage,
    allow_text_fallback: bool = False,
    allow_generic_crop_fallback: bool = False,
    require_evidence_need: bool = False,
    require_spatial_intent: bool = False,
    reasoning_only: bool = False,
    answer_schema_variant: str | None = None,
) -> StepResponse:
    if output_text is None:
        raise LLMParseError(
            "No output text in response",
            provider="qwen",
            model=model,
            usage=token_usage,
        )
    if not output_text.strip():
        raise LLMParseError(
            "Empty output text in response",
            raw_output=output_text,
            provider="qwen",
            model=model,
            usage=token_usage,
        )

    json_text = output_text
    if model in _MARKDOWN_JSON_FENCE_MODELS:
        fenced_json = _MARKDOWN_JSON_FENCE_RE.fullmatch(output_text)
        if fenced_json is not None:
            json_text = fenced_json.group("body")

    try:
        decoder = json.JSONDecoder()
        leading_ws = len(json_text) - len(json_text.lstrip())
        raw_data, end_idx = decoder.raw_decode(json_text, idx=leading_ws)
        if end_idx < len(json_text.rstrip()):
            logger.debug(
                "Ignored trailing text after JSON: %s",
                json_text[end_idx:].strip()[:50],
            )
        normalized_data = _normalize_qwen_response(
            raw_data,
            include_evidence_need=require_evidence_need,
            include_spatial_intent=require_spatial_intent,
            reasoning_only=reasoning_only,
        )
        parsed = StepResponse.model_validate(normalized_data)
        parsed = _validate_evidence_need(
            parsed,
            required=require_evidence_need,
            raw_output=output_text,
            model=model,
            token_usage=token_usage,
        )
        parsed = _validate_spatial_intent(
            parsed,
            required=require_spatial_intent,
            raw_output=output_text,
            model=model,
            token_usage=token_usage,
        )
        return _validate_numeric_choice_answer(
            parsed,
            required=answer_schema_variant == "numeric_choice",
            raw_output=output_text,
            model=model,
            token_usage=token_usage,
        )
    except json.JSONDecodeError as e:
        fallback_data = _parse_fallback_action_text(
            output_text,
            allow_generic_crop_fallback=allow_generic_crop_fallback,
            include_evidence_need=require_evidence_need,
            include_spatial_intent=require_spatial_intent,
            reasoning_only=reasoning_only,
        )
        if allow_text_fallback and fallback_data is not None:
            try:
                parsed = StepResponse.model_validate(fallback_data)
                parsed = _validate_evidence_need(
                    parsed,
                    required=require_evidence_need,
                    raw_output=output_text,
                    model=model,
                    token_usage=token_usage,
                )
                parsed = _validate_spatial_intent(
                    parsed,
                    required=require_spatial_intent,
                    raw_output=output_text,
                    model=model,
                    token_usage=token_usage,
                )
                return _validate_numeric_choice_answer(
                    parsed,
                    required=answer_schema_variant == "numeric_choice",
                    raw_output=output_text,
                    model=model,
                    token_usage=token_usage,
                )
            except ValidationError as fallback_error:
                raise LLMParseError(
                    f"Failed to parse fallback StepResponse: {fallback_error}",
                    raw_output=output_text,
                    provider="qwen",
                    model=model,
                    usage=token_usage,
                ) from fallback_error

        raise LLMParseError(
            f"Failed to parse JSON: {e}",
            raw_output=output_text,
            provider="qwen",
            model=model,
            usage=token_usage,
        ) from e
    except ValidationError as e:
        raise LLMParseError(
            f"Failed to parse StepResponse: {e}",
            raw_output=output_text,
            provider="qwen",
            model=model,
            usage=token_usage,
        ) from e
    except LLMParseError as e:
        raise LLMParseError(
            str(e),
            raw_output=e.raw_output,
            provider=e.provider or "qwen",
            model=e.model or model,
            usage=token_usage,
        ) from e


@dataclass
class QwenProvider:
    """Provider for self-hosted Qwen VL via OpenAI Chat Completions."""

    model: str = DEFAULT_QWEN_MODEL
    settings: Settings = field(default_factory=lambda: settings)
    log_model_io: bool = False
    model_io_log_dir: str | None = None
    coord_mode: str = "pixel"
    crop_mode: str = "box"
    answer_schema_variant: str | None = None
    require_evidence_need: bool = False
    require_spatial_intent: bool = False
    reasoning_only: bool = False
    answer_only: bool = False
    disable_structured_output: bool = False

    _client: AsyncOpenAI = field(init=False, repr=False)
    _limiter: AsyncLimiter = field(init=False, repr=False)
    _circuit_breaker: CircuitBreaker = field(init=False, repr=False)

    def __post_init__(self) -> None:
        validate_model_id(self.model, provider="qwen")
        self._client = AsyncOpenAI(
            api_key=self.settings.require_qwen_key(),
            base_url=self.settings.QWEN_BASE_URL,
        )
        self._limiter = AsyncLimiter(
            max_rate=self.settings.QWEN_RPM,
            time_period=60,
        )
        self._circuit_breaker = CircuitBreaker(
            provider_name="qwen",
            config=CircuitBreakerConfig(
                failure_threshold=10,
                cooldown_seconds=60.0,
            ),
        )

    def get_model_name(self) -> str:
        return self.model

    def get_provider_name(self) -> str | None:
        return "qwen"

    def get_target_size(self) -> int:
        return self.settings.IMAGE_SIZE_QWEN

    async def generate_response(self, messages: list[Message]) -> LLMResponse:
        self._circuit_breaker.check()

        try:
            return await self._call_with_retry(messages)
        except LLMParseError:
            raise
        except (RateLimitError, APIConnectionError, APIStatusError, TimeoutError) as e:
            self._circuit_breaker.record_failure()
            raise LLMError(
                f"Qwen API call failed after retries: {e}",
                provider="qwen",
                model=self.model,
                cause=e,
            ) from e

    @retry(
        wait=wait_random_exponential(min=1, max=60),
        stop=stop_after_attempt(6),
        retry=retry_if_exception_type(
            (RateLimitError, APIConnectionError, APIStatusError)
        ),
        reraise=True,
    )
    async def _call_with_retry(self, messages: list[Message]) -> LLMResponse:
        try:
            use_response_format = (
                self.settings.QWEN_USE_RESPONSE_FORMAT
                and not self.disable_structured_output
            )
            use_guided_json = (
                self.settings.QWEN_USE_GUIDED_JSON
                and not self.disable_structured_output
            )
            chat_messages = _messages_to_qwen_chat(
                messages,
                coord_mode=self.coord_mode,
                crop_mode=self.crop_mode,
                answer_schema_variant=self.answer_schema_variant,
                include_evidence_need=self.require_evidence_need,
                include_spatial_intent=self.require_spatial_intent,
                reasoning_only=self.reasoning_only,
                answer_only=self.answer_only,
            )
            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": chat_messages,
                "temperature": self.settings.QWEN_TEMPERATURE,
            }
            if self.settings.QWEN_SEED is not None:
                kwargs["seed"] = self.settings.QWEN_SEED
            if self.settings.QWEN_MAX_TOKENS is not None:
                kwargs["max_tokens"] = self.settings.QWEN_MAX_TOKENS
            if use_response_format:
                kwargs["response_format"] = _build_qwen_response_format(
                    use_json_schema=use_guided_json,
                    coord_mode=self.coord_mode,
                    crop_mode=self.crop_mode,
                    answer_schema_variant=self.answer_schema_variant,
                    include_evidence_need=self.require_evidence_need,
                    include_spatial_intent=self.require_spatial_intent,
                    reasoning_only=self.reasoning_only,
                    answer_only=self.answer_only,
                )
            extra_body = _build_qwen_extra_body(self.settings.QWEN_EXTRA_BODY_JSON)
            if extra_body is not None:
                kwargs["extra_body"] = extra_body

            request_payload = dict(kwargs)
            async with self._limiter:
                start_time = time.perf_counter()
                try:
                    create_response = self._client.chat.completions.create(**kwargs)
                    if self.settings.QWEN_REQUEST_TIMEOUT_SECONDS is None:
                        response = await create_response
                    else:
                        response = await asyncio.wait_for(
                            create_response,
                            timeout=self.settings.QWEN_REQUEST_TIMEOUT_SECONDS,
                        )
                except (
                    RateLimitError,
                    APIConnectionError,
                    APIStatusError,
                    TimeoutError,
                ) as e:
                    latency_ms = (time.perf_counter() - start_time) * 1000
                    if self.log_model_io and self.model_io_log_dir is not None:
                        record_model_io(
                            log_dir=self.model_io_log_dir,
                            provider="qwen",
                            model=self.model,
                            api="chat.completions.create",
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
                    provider="qwen",
                    model=self.model,
                    api="chat.completions.create",
                    request=request_payload,
                    response=response,
                    latency_ms=latency_ms,
                )

            token_usage = _calculate_qwen_usage_and_cost(
                response_usage=response.usage,
                model=self.model,
            )

            output_text = None
            if response.choices:
                content = response.choices[0].message.content
                if isinstance(content, str):
                    output_text = content

            if self.settings.QWEN_LOG_RAW_OUTPUTS:
                _record_qwen_raw_output(
                    output_text=output_text,
                    model=self.model,
                    token_usage=token_usage,
                    raw_output_log_path=self.settings.QWEN_RAW_OUTPUT_LOG_PATH,
                )

            step_response = _parse_qwen_step_response(
                output_text=output_text,
                model=self.model,
                token_usage=token_usage,
                allow_text_fallback=not (
                    use_response_format or use_guided_json
                ),
                allow_generic_crop_fallback=_allows_generic_crop_fallback_from_env(),
                require_evidence_need=self.require_evidence_need,
                require_spatial_intent=self.require_spatial_intent,
                reasoning_only=self.reasoning_only,
                answer_schema_variant=self.answer_schema_variant,
            )

            self._circuit_breaker.record_success()

            return LLMResponse(
                step_response=step_response,
                usage=token_usage,
                model=self.model,
                latency_ms=latency_ms,
            )

        except (RateLimitError, APIConnectionError, APIStatusError, TimeoutError):
            raise
        except LLMParseError:
            raise
        except LLMError:
            raise
        except Exception as e:
            raise LLMError(
                f"Qwen API call failed: {e}",
                provider="qwen",
                model=self.model,
                cause=e,
            ) from e
