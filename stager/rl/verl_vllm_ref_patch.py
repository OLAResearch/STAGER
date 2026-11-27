"""Qwen3.5 and per-request LoRA compatibility patches for VeRL."""

from __future__ import annotations

import os
from functools import wraps
from typing import Any

import torch

from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMHttpServer


_MARKER = "_giant_per_request_lora_selection"
_QWEN35_LAYER_TYPE_MARKER = "_giant_qwen35_layer_type_alias"
_FSDP2_FP32_AUTOCAST_MARKER = "_giant_fsdp2_fp32_params_bf16_autocast"


def install_qwen35_layer_type_compatibility(
    decoder_classes: tuple[type[Any], ...] | None = None,
) -> None:
    """Alias the renamed Qwen3.5 ``block_type`` field for VeRL 0.8.

    Current Transformers stores each decoder mixer kind in ``block_type``,
    while VeRL Qwen3.5 forward patch still reads ``layer_type``. Installing
    the alias on the original class also covers FSDP2 dynamic subclasses.
    """
    if decoder_classes is None:
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5DecoderLayer,
        )
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
            Qwen3_5MoeDecoderLayer,
        )

        decoder_classes = (Qwen3_5DecoderLayer, Qwen3_5MoeDecoderLayer)

    for decoder_class in decoder_classes:
        if getattr(decoder_class, _QWEN35_LAYER_TYPE_MARKER, False):
            continue
        init_code = getattr(decoder_class.__init__, "__code__", None)
        init_names = getattr(init_code, "co_names", ())
        if "block_type" not in init_names:
            continue

        decoder_class.layer_type = property(  # type: ignore[attr-defined]
            lambda instance: instance.block_type
        )
        setattr(decoder_class, _QWEN35_LAYER_TYPE_MARKER, True)


def install_qwen35_linear_attention_compatibility(
    gated_delta_specs: tuple[tuple[type[Any], Any], ...] | None = None,
) -> None:
    """Expose FLA and causal-conv kernels under the names VeRL 0.8 uses."""
    if gated_delta_specs is None:
        from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
        from fla.ops.gated_delta_rule import (
            chunk_gated_delta_rule,
            fused_recurrent_gated_delta_rule,
        )
        from transformers.models.qwen3_5 import modeling_qwen3_5
        from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe

        kernels = {
            "causal_conv1d_fn": causal_conv1d_fn,
            "causal_conv1d_update": causal_conv1d_update,
            "chunk_gated_delta_rule": chunk_gated_delta_rule,
            "fused_recurrent_gated_delta_rule": (
                fused_recurrent_gated_delta_rule
            ),
        }
        gated_delta_specs = (
            (modeling_qwen3_5.Qwen3_5GatedDeltaNet, kernels),
            (modeling_qwen3_5_moe.Qwen3_5MoeGatedDeltaNet, kernels),
        )

    kernel_names = {
        "causal_conv1d_fn": "causal_conv1d_fn",
        "causal_conv1d_update": "causal_conv1d_update",
        "chunk_gated_delta_rule": "chunk_gated_delta_rule",
        "recurrent_gated_delta_rule": "fused_recurrent_gated_delta_rule",
    }
    for gated_delta_class, kernels in gated_delta_specs:
        init_code = getattr(gated_delta_class.__init__, "__code__", None)
        init_names = getattr(init_code, "co_names", ())
        if "causal_conv1d_fn" in init_names:
            continue
        for target_name, source_name in kernel_names.items():
            if hasattr(gated_delta_class, target_name):
                continue
            kernel = (
                kernels[source_name]
                if isinstance(kernels, dict)
                else getattr(kernels, source_name)
            )
            setattr(gated_delta_class, target_name, staticmethod(kernel))


def install_fsdp2_fp32_param_bf16_autocast(
    engine_class: type[Any] | None = None,
    *,
    enabled: bool | None = None,
) -> None:
    """Use BF16 autocast with opt-in FP32 FSDP2 parameter policy.

    PyTorch 2.9 can produce a BF16 DTensor gradient for the default FSDP2
    BF16 parameter policy and then reject assigning it to the FP32 sharded
    parameter. Keeping FSDP2 parameters and reductions in FP32 while using
    ordinary BF16 autocast preserves FP32 LoRA optimizer state and avoids the
    incompatible DTensor assignment.
    """
    if enabled is None:
        enabled = (
            os.environ.get("GIANT_RL_FSDP2_FP32_PARAMS_BF16_AUTOCAST") == "1"
        )
    if not enabled:
        return
    if engine_class is None:
        from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

        engine_class = FSDPEngineWithLMHead

    original = engine_class._build_fsdp_module
    if getattr(original, _FSDP2_FP32_AUTOCAST_MARKER, False):
        return

    @wraps(original)
    def build_fsdp_module_with_bf16_autocast(self: Any, module: Any) -> Any:
        wrapped = original(self, module)
        config = self.engine_config
        mixed_precision = getattr(config, "mixed_precision", None)
        param_dtype = (
            mixed_precision.get("param_dtype")
            if mixed_precision is not None
            else None
        )
        if (
            config.strategy == "fsdp2"
            and not config.forward_only
            and str(param_dtype).lower() in {"fp32", "float32"}
        ):
            self._autocast_dtype = torch.bfloat16
        return wrapped

    setattr(
        build_fsdp_module_with_bf16_autocast,
        _FSDP2_FP32_AUTOCAST_MARKER,
        True,
    )
    engine_class._build_fsdp_module = build_fsdp_module_with_bf16_autocast


class _NoLoRAServerView:
    """Delegate server state while forcing the base-model request path."""

    def __init__(self, server: Any) -> None:
        self._server = server

    @property
    def lora_as_adapter(self) -> bool:
        return False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._server, name)


def install_per_request_lora_selection(server_class: type[Any]) -> None:
    """Add a concurrency-safe ``use_lora`` switch to vLLM generation."""

    original = server_class.generate
    if getattr(original, _MARKER, False):
        return

    async def generate_with_lora_selection(
        self: Any,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        request_id: str,
        image_data: list[Any] | None = None,
        video_data: list[Any] | None = None,
        audio_data: list[Any] | None = None,
        mm_processor_kwargs: dict[str, Any] | None = None,
        priority: int = 0,
        kv_transfer_params: dict[str, Any] | None = None,
        session_id: str | None = None,
        use_lora: bool = True,
    ) -> Any:
        target = self if use_lora else _NoLoRAServerView(self)
        return await original(
            target,
            prompt_ids=prompt_ids,
            sampling_params=sampling_params,
            request_id=request_id,
            image_data=image_data,
            video_data=video_data,
            audio_data=audio_data,
            mm_processor_kwargs=mm_processor_kwargs,
            priority=priority,
            kv_transfer_params=kv_transfer_params,
            session_id=session_id,
        )

    setattr(generate_with_lora_selection, _MARKER, True)
    server_class.generate = generate_with_lora_selection


install_fsdp2_fp32_param_bf16_autocast()
install_qwen35_layer_type_compatibility()
install_qwen35_linear_attention_compatibility()
install_per_request_lora_selection(vLLMHttpServer)
