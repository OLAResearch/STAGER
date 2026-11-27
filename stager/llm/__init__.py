"""LLM Provider abstraction for STAGER.

This package provides the abstraction layer for Large Multimodal Models (LMMs).
It decouples the core agent logic from specific API implementations.

Public API:
    - Protocol & Data Models: LLMProvider, Message, StepResponse, etc.
    - Providers: OpenAIProvider, AnthropicProvider
    - Factory: create_provider()
    - Exceptions: LLMError, LLMParseError, CircuitBreakerOpenError

Usage:
    from stager.llm import create_provider, Message, MessageContent

    provider = create_provider("openai", model="gpt-5.2")
    response = await provider.generate_response(messages)
"""

from stager.llm.anthropic_client import AnthropicProvider
from stager.llm.circuit_breaker import CircuitBreaker, CircuitBreakerConfig, CircuitState
from stager.llm.model_registry import (
    DEFAULT_ANTHROPIC_MODEL,
    DEFAULT_GOOGLE_MODEL,
    DEFAULT_OPENAI_MODEL,
    DEFAULT_QWEN_MODEL,
    validate_model_id,
)
from stager.llm.gemini_client import GeminiProvider
from stager.llm.openai_client import OpenAIProvider
from stager.llm.pricing import (
    PRICING_USD_PER_1K,
    calculate_cost,
    calculate_image_cost_anthropic,
    calculate_image_cost_openai,
    calculate_total_cost,
    get_model_pricing,
)
from stager.llm.protocol import (
    Action,
    BoundingBoxAction,
    CircuitBreakerOpenError,
    ConchAction,
    FinalAnswerAction,
    LLMError,
    LLMParseError,
    LLMProvider,
    LLMResponse,
    Message,
    MessageContent,
    RetrieveAction,
    StepResponse,
    TokenUsage,
)
from stager.llm.qwen_client import QwenProvider

__all__ = [
    "PRICING_USD_PER_1K",
    "Action",
    "AnthropicProvider",
    "BoundingBoxAction",
    "CircuitBreaker",
    "CircuitBreakerConfig",
    "CircuitBreakerOpenError",
    "CircuitState",
    "ConchAction",
    "FinalAnswerAction",
    "GeminiProvider",
    "LLMError",
    "LLMParseError",
    "LLMProvider",
    "LLMResponse",
    "Message",
    "MessageContent",
    "OpenAIProvider",
    "QwenProvider",
    "RetrieveAction",
    "StepResponse",
    "TokenUsage",
    "calculate_cost",
    "calculate_image_cost_anthropic",
    "calculate_image_cost_openai",
    "calculate_total_cost",
    "create_provider",
    "get_model_pricing",
]


def create_provider(
    provider: str,
    *,
    model: str | None = None,
    log_model_io: bool = False,
    model_io_log_dir: str | None = None,
    coord_mode: str = "pixel",
    crop_mode: str = "box",
    require_evidence_need: bool = False,
    require_spatial_intent: bool = False,
    reasoning_only: bool = False,
    answer_only: bool = False,
) -> LLMProvider:
    """Factory function to create LLM providers.

    Args:
        provider: Provider name ("openai", "anthropic", "google", "gemini", or "qwen").
        model: Optional model override. If not specified, uses provider defaults:
            - OpenAI: DEFAULT_OPENAI_MODEL
            - Anthropic: DEFAULT_ANTHROPIC_MODEL
            - Google/Gemini: DEFAULT_GOOGLE_MODEL
            - Qwen: DEFAULT_QWEN_MODEL
        log_model_io: Whether to write model API request/response JSONL records.
        model_io_log_dir: Directory for model API JSONL records when enabled.
        coord_mode: Crop coordinate mode for structured crop outputs.
        crop_mode: Crop shape mode for structured crop outputs.

    Returns:
        An LLMProvider instance.

    Raises:
        ValueError: If provider is unknown.

    Example:
        provider = create_provider("openai", model="gpt-5.2")
        response = await provider.generate_response(messages)
    """
    if (require_evidence_need or require_spatial_intent or reasoning_only) and provider != "qwen":
        raise ValueError(
            "Evidence Need and spatial intent structured output are currently "
            "supported only by qwen"
        )
    if provider == "openai":
        chosen_model = model or DEFAULT_OPENAI_MODEL
        validate_model_id(chosen_model, provider="openai")
        return OpenAIProvider(
            model=chosen_model,
            log_model_io=log_model_io,
            model_io_log_dir=model_io_log_dir,
            coord_mode=coord_mode,
            crop_mode=crop_mode,
        )
    elif provider == "anthropic":
        chosen_model = model or DEFAULT_ANTHROPIC_MODEL
        validate_model_id(chosen_model, provider="anthropic")
        return AnthropicProvider(
            model=chosen_model,
            log_model_io=log_model_io,
            model_io_log_dir=model_io_log_dir,
            coord_mode=coord_mode,
            crop_mode=crop_mode,
        )
    elif provider in {"google", "gemini"}:
        chosen_model = model or DEFAULT_GOOGLE_MODEL
        validate_model_id(chosen_model, provider="google")
        return GeminiProvider(
            model=chosen_model,
            log_model_io=log_model_io,
            model_io_log_dir=model_io_log_dir,
            coord_mode=coord_mode,
            crop_mode=crop_mode,
        )
    elif provider == "qwen":
        chosen_model = model or DEFAULT_QWEN_MODEL
        validate_model_id(chosen_model, provider="qwen")
        return QwenProvider(
            model=chosen_model,
            log_model_io=log_model_io,
            model_io_log_dir=model_io_log_dir,
            coord_mode=coord_mode,
            crop_mode=crop_mode,
            require_evidence_need=require_evidence_need,
            require_spatial_intent=require_spatial_intent,
            reasoning_only=reasoning_only,
            answer_only=answer_only,
        )
    else:
        raise ValueError(
            f"Unknown provider: {provider}. Supported providers: "
            "'openai', 'anthropic', 'google', 'gemini', 'qwen'"
        )
