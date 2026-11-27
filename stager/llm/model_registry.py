"""Model IDs for the paper workflows and public provider defaults."""

from __future__ import annotations

DEFAULT_OPENAI_MODEL: str = "gpt-5.2"
DEFAULT_ANTHROPIC_MODEL: str = "claude-sonnet-4-5-20250929"
DEFAULT_GOOGLE_MODEL: str = "gemini-3.5-flash"
DEFAULT_QWEN_MODEL: str = "Qwen3-VL-8B-Instruct"
QWEN_35B_A3B_MODEL: str = "Qwen/Qwen3.5-35B-A3B"
QWEN_35_4B_MODEL: str = "Qwen/Qwen3.5-4B"
QWEN_35_9B_MODEL: str = "Qwen/Qwen3.5-9B"
LINGSHU_7B_MODEL: str = "lingshu-medical-mllm/Lingshu-7B"
MIMO_VL_7B_RL_MODEL: str = "XiaomiMiMo/MiMo-VL-7B-RL"
MEDGEMMA_15_4B_MODEL: str = "google/medgemma-1.5-4b-it"
INTERNVL3_38B_MODEL: str = "OpenGVLab/InternVL3-38B"

DEFAULT_MODELS_BY_PROVIDER: dict[str, str] = {
    "openai": DEFAULT_OPENAI_MODEL,
    "anthropic": DEFAULT_ANTHROPIC_MODEL,
    "google": DEFAULT_GOOGLE_MODEL,
    "gemini": DEFAULT_GOOGLE_MODEL,
    "qwen": DEFAULT_QWEN_MODEL,
}

OPENAI_MODELS: frozenset[str] = frozenset(
    {
        DEFAULT_OPENAI_MODEL,
    }
)

ANTHROPIC_MODELS: frozenset[str] = frozenset(
    {
        DEFAULT_ANTHROPIC_MODEL,
    }
)

GOOGLE_MODELS: frozenset[str] = frozenset(
    {
        DEFAULT_GOOGLE_MODEL,
    }
)

QWEN_MODELS: frozenset[str] = frozenset(
    {
        DEFAULT_QWEN_MODEL,
        QWEN_35B_A3B_MODEL,
        QWEN_35_4B_MODEL,
        QWEN_35_9B_MODEL,
        LINGSHU_7B_MODEL,
        MIMO_VL_7B_RL_MODEL,
        MEDGEMMA_15_4B_MODEL,
        INTERNVL3_38B_MODEL,
    }
)

APPROVED_MODELS: frozenset[str] = (
    OPENAI_MODELS | ANTHROPIC_MODELS | GOOGLE_MODELS | QWEN_MODELS
)

APPROVED_MODELS_BY_PROVIDER: dict[str, frozenset[str]] = {
    "openai": OPENAI_MODELS,
    "anthropic": ANTHROPIC_MODELS,
    "google": GOOGLE_MODELS,
    "gemini": GOOGLE_MODELS,
    "qwen": QWEN_MODELS,
}


def get_default_model(provider: str) -> str:
    """Return the default model id for a provider.

    Raises:
        ValueError: If provider is unknown.
    """
    try:
        return DEFAULT_MODELS_BY_PROVIDER[provider]
    except KeyError as e:
        raise ValueError(
            f"Unknown provider: {provider!r}. Supported providers: "
            + ", ".join(sorted(DEFAULT_MODELS_BY_PROVIDER))
        ) from e


def validate_model_id(model: str, *, provider: str | None = None) -> None:
    """Validate that `model` is approved (and matches `provider` if provided).

    Raises:
        ValueError: If the model is not approved.
    """
    if provider is None:
        allowed = APPROVED_MODELS
        label = "GIANT approved models"
    else:
        if provider not in APPROVED_MODELS_BY_PROVIDER:
            raise ValueError(
                f"Unknown provider: {provider!r}. Supported providers: "
                + ", ".join(sorted(APPROVED_MODELS_BY_PROVIDER))
            )
        allowed = APPROVED_MODELS_BY_PROVIDER[provider]
        label = f"{provider} approved models"

    if model not in allowed:
        allowed_list = ", ".join(sorted(allowed))
        raise ValueError(
            f"Model {model!r} is not approved. Allowed for {label}: {allowed_list}."
        )
