"""Narrow VeRL 0.8 memory, batching, and checkpoint-lifecycle patches."""

from __future__ import annotations

from functools import wraps
from pathlib import Path
import inspect
import json
import logging
import os
from typing import Any

import numpy as np
import torch
from verl import DataProto
from verl.utils import tensordict_utils as tu
from verl.utils.debug import metrics as verl_debug_metrics
from verl.utils.memory_utils import aggressive_empty_cache, get_memory_info
from verl.workers.engine import utils as engine_utils
from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead
from verl.workers.engine_workers import ActorRolloutRefWorker
from verl.trainer.ppo import ray_trainer as verl_ray_trainer
from verl.trainer.ppo.ray_trainer import RayPPOTrainer

from stager.rl.padded_microbatch import (
    partition_by_padded_tokens,
    partition_by_padded_tokens_dp,
    split_partitions_to_count,
)


logger = logging.getLogger(__name__)
_PATCH_MARKER = "_giant_pre_weight_wake_cache_cleanup"
_LORA_EXPORT_MARKER = "_giant_post_checkpoint_lora_export"
_PADDING_AWARE_BATCH_MARKER = "_giant_padding_aware_dynamic_batching"
_OLD_LOG_PROB_ENTROPY_MARKER = "_giant_skip_old_log_prob_entropy"
_ROLLOUT_LOG_PROB_VALIDATION_MARKER = "_giant_rollout_log_prob_validation"
_VLLM_REF_LOG_PROB_MARKER = "_giant_vllm_ref_log_prob"
_OVERLENGTH_ADVANTAGE_MARKER = "_giant_overlength_advantage_exclusion"
_OVERLENGTH_ACTOR_MARKER = "_giant_overlength_actor_exclusion"
_EXPECTED_REARRANGE_PARAMETERS = (
    "batch",
    "max_token_len",
    "dp_group",
    "num_batches_divided_by",
    "same_micro_num_in_dp",
    "min_num_micro_batch",
    "use_dynamic_bsz_balance",
    "force_group_size",
)


def _uses_naive_sync(worker: Any, mode: str) -> bool:
    if mode != "auto":
        return mode == "naive"
    return worker.config.rollout.checkpoint_engine.backend == "naive"


def _clear_inactive_cuda_cache() -> None:
    before = get_memory_info()
    aggressive_empty_cache(force_sync=True)
    after = get_memory_info()
    logger.warning(
        "Pre-weight-wake CUDA cache cleanup: reserved %.2f -> %.2f GiB; "
        "allocated %.2f -> %.2f GiB",
        before.get("reserved_memory_gb", 0.0),
        after.get("reserved_memory_gb", 0.0),
        before.get("allocated_memory_gb", 0.0),
        after.get("allocated_memory_gb", 0.0),
    )


def _validate_rearrange_signature(function: Any) -> None:
    parameters = tuple(inspect.signature(function).parameters)
    if parameters != _EXPECTED_REARRANGE_PARAMETERS:
        raise RuntimeError(
            "Unsupported VeRL rearrange_micro_batches signature: "
            f"expected {_EXPECTED_REARRANGE_PARAMETERS}, got {parameters}"
        )


def install_padding_aware_dynamic_batching(module: Any = engine_utils) -> None:
    """Bound padded SDPA microbatches by batch_size * local_max_length."""

    original = module.rearrange_micro_batches
    if getattr(original, _PADDING_AWARE_BATCH_MARKER, False):
        return
    _validate_rearrange_signature(original)
    prepare_micro_batches = getattr(module, "prepare_micro_batches", None)
    if prepare_micro_batches is not None and (
        getattr(prepare_micro_batches, "__globals__", {}).get(
            "rearrange_micro_batches"
        )
        is not original
        or not callable(getattr(module, "restore_dynamic_batch", None))
    ):
        raise RuntimeError(
            "Unsupported VeRL dynamic-batching call structure: expected "
            "prepare_micro_batches to resolve the engine utils rearranger and "
            "restore_dynamic_batch"
        )

    @wraps(original)
    def rearrange_micro_batches_padding_aware(
        batch: Any,
        max_token_len: int,
        dp_group: Any = None,
        num_batches_divided_by: int | None = None,
        same_micro_num_in_dp: bool = True,
        min_num_micro_batch: int | None = None,
        use_dynamic_bsz_balance: bool = True,
        force_group_size: int = 1,
    ) -> tuple[list[Any], list[list[int]]]:
        use_remove_padding = tu.get_non_tensor_data(
            data=batch, key="use_remove_padding", default=True
        )
        if use_remove_padding:
            return original(
                batch,
                max_token_len=max_token_len,
                dp_group=dp_group,
                num_batches_divided_by=num_batches_divided_by,
                same_micro_num_in_dp=same_micro_num_in_dp,
                min_num_micro_batch=min_num_micro_batch,
                use_dynamic_bsz_balance=use_dynamic_bsz_balance,
                force_group_size=force_group_size,
            )

        if force_group_size != 1:
            raise NotImplementedError(
                "Padding-aware dynamic batching only supports force_group_size=1"
            )
        if num_batches_divided_by is not None or min_num_micro_batch is not None:
            raise NotImplementedError(
                "Padding-aware dynamic batching does not support pipeline or "
                "minimum-microbatch constraints"
            )
        if not same_micro_num_in_dp or not use_dynamic_bsz_balance:
            raise NotImplementedError(
                "Padding-aware dynamic batching only supports VeRL default "
                "group-balancing arguments"
            )
        input_ids = batch["input_ids"]
        if not input_ids.is_nested:
            raise TypeError(
                "Padding-aware dynamic batching requires nested input_ids so each "
                "microbatch is padded to its local maximum"
            )
        sequence_lengths = input_ids.offsets().diff().cpu().tolist()
        partition_strategy = os.environ.get(
            "GIANT_RL_PADDING_PARTITION_STRATEGY", "power_of_two"
        )
        min_padding_utilization = float(
            os.environ.get("GIANT_RL_PADDING_MIN_UTILIZATION", "0.8")
        )
        if partition_strategy == "power_of_two":
            soft_token_target = int(max_token_len)
            partitions, stats = partition_by_padded_tokens(
                sequence_lengths, int(max_token_len)
            )
        elif partition_strategy == "sorted_dp":
            soft_token_target = int(
                os.environ.get(
                    "GIANT_RL_PADDING_SOFT_TOKEN_TARGET", str(max_token_len)
                )
            )
            partitions, stats = partition_by_padded_tokens_dp(
                sequence_lengths,
                int(max_token_len),
                soft_token_target=soft_token_target,
                min_padding_utilization=min_padding_utilization,
            )
        else:
            raise RuntimeError(
                "Unsupported GIANT_RL_PADDING_PARTITION_STRATEGY="
                f"{partition_strategy!r}"
            )

        dp_world_size = 1
        dp_rank = 0
        if torch.distributed.is_initialized():
            dp_world_size = torch.distributed.get_world_size(group=dp_group)
            dp_rank = torch.distributed.get_rank(group=dp_group)
            if dp_world_size > 1:
                count_device = getattr(input_ids, "device", input_ids.offsets().device)
                synchronized_count = torch.tensor(
                    [len(partitions)], dtype=torch.int64, device=count_device
                )
                torch.distributed.all_reduce(
                    synchronized_count,
                    op=torch.distributed.ReduceOp.MAX,
                    group=dp_group,
                )
                synchronized_count_value = int(synchronized_count.item())
                if partition_strategy == "sorted_dp":
                    partitions, stats = partition_by_padded_tokens_dp(
                        sequence_lengths,
                        int(max_token_len),
                        soft_token_target=soft_token_target,
                        min_padding_utilization=min_padding_utilization,
                        target_count=synchronized_count_value,
                    )
                else:
                    partitions, stats = split_partitions_to_count(
                        sequence_lengths,
                        partitions,
                        synchronized_count_value,
                        int(max_token_len),
                    )

        micro_batches = [
            tu.index_select_tensor_dict(batch, partition)
            for partition in partitions
        ]
        padded_costs = [
            len(partition)
            * max(sequence_lengths[index] for index in partition)
            for partition in partitions
        ]
        average_budget_fill = stats.padded_tokens / (
            stats.microbatch_count * int(max_token_len)
        )

        logger.warning(
            "Padding-aware microbatches: samples=%d batches=%d batch_size=%d..%d "
            "actual_tokens=%d padded_tokens=%d utilization=%.3f "
            "max_padded_tokens=%d budget=%d soft_target=%d strategy=%s "
            "average_budget_fill=%.3f padded_costs=%s oversize_singletons=%d "
            "dp_rank=%d/%d",
            stats.sample_count,
            stats.microbatch_count,
            stats.min_batch_size,
            stats.max_batch_size,
            stats.actual_tokens,
            stats.padded_tokens,
            stats.padding_utilization,
            stats.max_padded_tokens,
            max_token_len,
            soft_token_target,
            partition_strategy,
            average_budget_fill,
            padded_costs,
            stats.oversize_singletons,
            dp_rank,
            dp_world_size,
        )
        if stats.oversize_singletons:
            logger.warning(
                "%d sequence(s) exceeded padded-token budget %d and will run "
                "as singletons; lengths=%s",
                stats.oversize_singletons,
                max_token_len,
                [length for length in sequence_lengths if length > max_token_len],
            )
        return micro_batches, partitions

    setattr(
        rearrange_micro_batches_padding_aware,
        _PADDING_AWARE_BATCH_MARKER,
        True,
    )
    module.rearrange_micro_batches = rearrange_micro_batches_padding_aware


def install_old_log_prob_entropy_skip(engine_class: type[Any]) -> None:
    """Skip VeRL's metric-only old-policy entropy when explicitly enabled."""

    original = engine_class.prepare_model_outputs
    if getattr(original, _OLD_LOG_PROB_ENTROPY_MARKER, False):
        return

    @wraps(original)
    def prepare_model_outputs_without_old_entropy(
        self: Any,
        output: Any,
        output_args: Any,
        micro_batch: Any,
        logits_processor_func: Any,
    ) -> Any:
        skip_enabled = os.environ.get(
            "GIANT_RL_SKIP_OLD_LOG_PROB_ENTROPY", "0"
        ) == "1"
        calculate_entropy = tu.get_non_tensor_data(
            data=micro_batch, key="calculate_entropy", default=False
        )
        compute_loss = tu.get_non_tensor_data(
            data=micro_batch, key="compute_loss", default=False
        )
        if not (skip_enabled and calculate_entropy and not compute_loss):
            return original(
                self, output, output_args, micro_batch, logits_processor_func
            )

        tu.assign_non_tensor(tensor_dict=micro_batch, calculate_entropy=False)
        try:
            model_output = original(
                self, output, output_args, micro_batch, logits_processor_func
            )
        finally:
            tu.assign_non_tensor(tensor_dict=micro_batch, calculate_entropy=True)

        model_output["entropy"] = torch.zeros_like(model_output["log_probs"])
        if not getattr(self, "_giant_logged_old_entropy_skip", False):
            logger.warning(
                "Skipped metric-only old-log-prob entropy computation; "
                "actor/entropy will be reported as 0"
            )
            self._giant_logged_old_entropy_skip = True
        return model_output

    setattr(
        prepare_model_outputs_without_old_entropy,
        _OLD_LOG_PROB_ENTROPY_MARKER,
        True,
    )
    engine_class.prepare_model_outputs = prepare_model_outputs_without_old_entropy



def rollout_log_prob_validation_metrics(data: Any) -> dict[str, float | int]:
    """Compare vLLM rollout and PyTorch actor log-probs on policy tokens."""

    rollout = data.batch["rollout_log_probs"]
    actor = data.batch["old_log_probs"]
    mask = data.batch["response_mask"].bool()
    if rollout.shape != actor.shape or mask.shape != actor.shape:
        raise RuntimeError(
            "Cannot validate rollout log-probs with mismatched tensor shapes: "
            f"rollout={tuple(rollout.shape)} actor={tuple(actor.shape)} "
            f"mask={tuple(mask.shape)}"
        )
    rollout = rollout.masked_select(mask)
    actor = actor.masked_select(mask)
    if not rollout.numel():
        raise RuntimeError("Cannot validate rollout log-probs without policy tokens")
    if not torch.isfinite(rollout).all() or not torch.isfinite(actor).all():
        raise RuntimeError("Non-finite rollout or actor log-prob during validation")

    absolute_error = (actor - rollout).abs().float()
    ratio = torch.exp((actor - rollout).float())
    outside_clip = ((ratio < 0.8) | (ratio > 1.2)).float().mean()
    median = torch.quantile(absolute_error, 0.50)
    p95 = torch.quantile(absolute_error, 0.95)
    p99 = torch.quantile(absolute_error, 0.99)
    metrics: dict[str, float | int] = {
        "validation/rollout_logprob_policy_tokens": int(absolute_error.numel()),
        "validation/rollout_logprob_abs_mean": absolute_error.mean().item(),
        "validation/rollout_logprob_abs_median": median.item(),
        "validation/rollout_logprob_abs_p95": p95.item(),
        "validation/rollout_logprob_abs_p99": p99.item(),
        "validation/rollout_logprob_abs_max": absolute_error.max().item(),
        "validation/rollout_actor_ratio_mean": ratio.mean().item(),
        "validation/rollout_actor_ratio_outside_0.8_1.2_fraction": outside_clip.item(),
    }
    metrics["validation/rollout_logprob_pass"] = int(
        median.item() < 1e-3
        and p99.item() < 1e-2
        and outside_clip.item() == 0.0
    )
    return metrics



def rollout_log_prob_validation_tail(
    data: Any,
    *,
    top_k: int = 20,
    context_radius: int = 4,
) -> list[dict[str, Any]]:
    """Return the largest policy-token log-prob discrepancies with context."""

    rollout = data.batch["rollout_log_probs"]
    actor = data.batch["old_log_probs"]
    mask = data.batch["response_mask"].bool()
    responses = data.batch["responses"]
    if not (
        rollout.shape == actor.shape == mask.shape == responses.shape
    ):
        raise RuntimeError(
            "Cannot inspect rollout log-prob tail with mismatched tensor shapes"
        )

    coordinates = mask.nonzero(as_tuple=False)
    if not coordinates.numel():
        raise RuntimeError("Cannot inspect rollout log-prob tail without policy tokens")
    signed_delta = (actor - rollout).float()
    policy_delta = signed_delta.masked_select(mask)
    count = min(int(top_k), int(policy_delta.numel()))
    _, top_indices = torch.topk(policy_delta.abs(), k=count, largest=True)

    rows: list[dict[str, Any]] = []
    for rank, flat_index in enumerate(top_indices.tolist(), start=1):
        sample_index, response_position = coordinates[flat_index].tolist()
        delta = float(signed_delta[sample_index, response_position].item())
        ratio = float(torch.exp(torch.tensor(delta)).item())
        start = max(0, response_position - context_radius)
        stop = min(responses.shape[1], response_position + context_radius + 1)
        previous_is_policy = bool(
            response_position > 0 and mask[sample_index, response_position - 1]
        )
        identifiers = {}
        non_tensor_batch = getattr(data, "non_tensor_batch", {})
        for key in ("request_id", "case_key", "rollout_context"):
            values = non_tensor_batch.get(key)
            if values is not None and sample_index < len(values):
                value = values[sample_index]
                identifiers[key] = (
                    value.item() if hasattr(value, "item") else value
                )
        rows.append(
            {
                **identifiers,
                "rank": rank,
                "sample_index": sample_index,
                "response_position": response_position,
                "token_id": int(responses[sample_index, response_position].item()),
                "rollout_log_prob": float(
                    rollout[sample_index, response_position].item()
                ),
                "actor_log_prob": float(actor[sample_index, response_position].item()),
                "signed_delta_actor_minus_rollout": delta,
                "absolute_error": abs(delta),
                "ratio_actor_over_rollout": ratio,
                "outside_ppo_clip_0.8_1.2": not (0.8 <= ratio <= 1.2),
                "assistant_turn_start": not previous_is_policy,
                "context_start": start,
                "context_token_ids": responses[sample_index, start:stop].tolist(),
                "context_policy_mask": mask[sample_index, start:stop].int().tolist(),
            }
        )
    return rows


def write_rollout_log_prob_validation_report(
    metrics: dict[str, Any],
    tail: list[dict[str, Any]],
) -> Path | None:
    """Persist calibration metrics and decoded top-tail tokens when configured."""

    destination_value = os.environ.get("GIANT_RL_LOGPROB_VALIDATION_PATH")
    if not destination_value:
        return None
    destination = Path(destination_value)
    report_tail = [dict(row) for row in tail]
    model_path = os.environ.get("GIANT_RL_LORA_BASE_MODEL")
    if model_path:
        try:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                local_files_only=True,
            )
            for row in report_tail:
                row["token_text"] = tokenizer.decode(
                    [row["token_id"]],
                    skip_special_tokens=False,
                )
                row["context_text"] = tokenizer.decode(
                    row["context_token_ids"],
                    skip_special_tokens=False,
                )
        except Exception as error:
            logger.warning(
                "Could not decode rollout log-prob validation tokens: %s",
                error,
            )

    payload = {
        "metrics": {
            key: value
            for key, value in metrics.items()
            if key.startswith("validation/")
        },
        "top_tail_tokens": report_tail,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)
    return destination



def install_rollout_log_prob_validation(module: Any = verl_debug_metrics) -> None:
    """Add strict calibration metrics while retaining recomputed old log-probs."""

    original = module.calculate_debug_metrics
    if getattr(original, _ROLLOUT_LOG_PROB_VALIDATION_MARKER, False):
        return

    @wraps(original)
    def calculate_debug_metrics_with_validation(data: Any) -> dict[str, Any]:
        metrics = original(data)
        if os.environ.get("GIANT_RL_VALIDATE_ROLLOUT_LOG_PROBS", "0") == "1":
            metrics.update(rollout_log_prob_validation_metrics(data))
            logger.warning("Rollout log-prob validation metrics: %s", metrics)
            tail = rollout_log_prob_validation_tail(data, top_k=20)
            report_path = write_rollout_log_prob_validation_report(metrics, tail)
            logger.warning(
                "Rollout log-prob validation top-20 report: %s",
                report_path,
            )
        return metrics

    setattr(
        calculate_debug_metrics_with_validation,
        _ROLLOUT_LOG_PROB_VALIDATION_MARKER,
        True,
    )
    module.calculate_debug_metrics = calculate_debug_metrics_with_validation


def vllm_ref_log_prob_validation(
    data: Any,
    pytorch_ref: torch.Tensor,
    vllm_ref: torch.Tensor,
    kl_loss_coef: float = 0.005,
) -> tuple[dict[str, float | int], list[dict[str, Any]]]:
    """Compare vLLM and PyTorch ref scores, including implied actor KL loss."""

    mask = data.batch["response_mask"].bool()
    responses = data.batch["responses"]
    if not (pytorch_ref.shape == vllm_ref.shape == mask.shape == responses.shape):
        raise RuntimeError(
            "Cannot validate vLLM ref log-probs with mismatched shapes: "
            f"pytorch={tuple(pytorch_ref.shape)} vllm={tuple(vllm_ref.shape)} "
            f"mask={tuple(mask.shape)} responses={tuple(responses.shape)}"
        )
    pytorch_policy = pytorch_ref.masked_select(mask).float()
    vllm_policy = vllm_ref.masked_select(mask).float()
    if not pytorch_policy.numel():
        raise RuntimeError("Cannot validate vLLM ref log-probs without policy tokens")
    if not torch.isfinite(pytorch_policy).all() or not torch.isfinite(vllm_policy).all():
        raise RuntimeError("Non-finite PyTorch or vLLM reference log-prob")

    delta = pytorch_policy - vllm_policy
    absolute_error = delta.abs()
    ratio = torch.exp(delta)
    outside_clip = ((ratio < 0.8) | (ratio > 1.2)).float().mean()
    # Match VeRL 0.8 low_var_kl with the initial PyTorch policy as logprob and
    # the proposed vLLM reference as ref_logprob. A nonzero value here is
    # backend-induced KL even though both represent the same frozen policy.
    ref_minus_policy = torch.clamp(vllm_policy - pytorch_policy, min=-20, max=20)
    implied_low_var_kl = torch.clamp(
        torch.exp(ref_minus_policy) - ref_minus_policy - 1,
        min=-10,
        max=10,
    )
    implied_weighted_kl_loss = implied_low_var_kl * kl_loss_coef
    metrics: dict[str, float | int] = {
        "validation/ref_logprob_policy_tokens": int(delta.numel()),
        "validation/ref_logprob_abs_mean": absolute_error.mean().item(),
        "validation/ref_logprob_abs_median": torch.quantile(absolute_error, 0.50).item(),
        "validation/ref_logprob_abs_p95": torch.quantile(absolute_error, 0.95).item(),
        "validation/ref_logprob_abs_p99": torch.quantile(absolute_error, 0.99).item(),
        "validation/ref_logprob_abs_max": absolute_error.max().item(),
        "validation/ref_pytorch_over_vllm_ratio_mean": ratio.mean().item(),
        "validation/ref_ratio_outside_0.8_1.2_fraction": outside_clip.item(),
        "validation/ref_kl_loss_coef": kl_loss_coef,
        "validation/ref_implied_low_var_kl_mean": implied_low_var_kl.mean().item(),
        "validation/ref_implied_low_var_kl_p95": torch.quantile(
            implied_low_var_kl, 0.95
        ).item(),
        "validation/ref_implied_low_var_kl_p99": torch.quantile(
            implied_low_var_kl, 0.99
        ).item(),
        "validation/ref_implied_low_var_kl_max": implied_low_var_kl.max().item(),
        "validation/ref_implied_weighted_kl_loss_mean": (
            implied_weighted_kl_loss.mean().item()
        ),
        "validation/ref_implied_weighted_kl_loss_p99": torch.quantile(
            implied_weighted_kl_loss, 0.99
        ).item(),
        "validation/ref_implied_weighted_kl_loss_max": (
            implied_weighted_kl_loss.max().item()
        ),
    }
    metrics["validation/ref_logprob_pass"] = int(
        metrics["validation/ref_logprob_abs_median"] < 1e-3
        and metrics["validation/ref_logprob_abs_p99"] < 1e-2
        and outside_clip.item() == 0.0
    )

    coordinates = mask.nonzero(as_tuple=False)
    count = min(20, int(delta.numel()))
    _, indices = torch.topk(absolute_error, k=count, largest=True)
    tail = []
    for rank, flat_index in enumerate(indices.tolist(), start=1):
        sample_index, response_position = coordinates[flat_index].tolist()
        signed_delta = float(
            (pytorch_ref - vllm_ref)[sample_index, response_position].item()
        )
        context_start = max(0, response_position - 4)
        context_stop = min(responses.shape[1], response_position + 5)
        tail.append(
            {
                "rank": rank,
                "sample_index": sample_index,
                "response_position": response_position,
                "token_id": int(responses[sample_index, response_position].item()),
                "pytorch_ref_log_prob": float(
                    pytorch_ref[sample_index, response_position].item()
                ),
                "vllm_ref_log_prob": float(
                    vllm_ref[sample_index, response_position].item()
                ),
                "signed_delta_pytorch_minus_vllm": signed_delta,
                "absolute_error": abs(signed_delta),
                "ratio_pytorch_over_vllm": float(
                    torch.exp(torch.tensor(signed_delta)).item()
                ),
                "implied_low_var_kl": float(implied_low_var_kl[flat_index].item()),
                "implied_weighted_kl_loss": float(
                    implied_weighted_kl_loss[flat_index].item()
                ),
                "assistant_turn_start": not (
                    response_position > 0
                    and bool(mask[sample_index, response_position - 1])
                ),
                "context_start": context_start,
                "context_token_ids": responses[
                    sample_index, context_start:context_stop
                ].tolist(),
                "context_policy_mask": mask[
                    sample_index, context_start:context_stop
                ].int().tolist(),
            }
        )
    return metrics, tail


def write_vllm_ref_validation_report(
    metrics: dict[str, Any], tail: list[dict[str, Any]]
) -> Path | None:
    destination_value = os.environ.get("GIANT_RL_REF_LOGPROB_VALIDATION_PATH")
    if not destination_value:
        return None
    destination = Path(destination_value)
    report_tail = [dict(row) for row in tail]
    model_path = os.environ.get("GIANT_RL_LORA_BASE_MODEL")
    if model_path:
        try:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                local_files_only=True,
            )
            for row in report_tail:
                row["token_text"] = tokenizer.decode(
                    [row["token_id"]], skip_special_tokens=False
                )
                row["context_text"] = tokenizer.decode(
                    row["context_token_ids"], skip_special_tokens=False
                )
        except Exception as error:
            logger.warning("Could not decode ref validation tokens: %s", error)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            {"metrics": metrics, "top_tail_tokens": report_tail},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)
    return destination


def install_vllm_ref_log_prob(trainer_class: type[Any]) -> None:
    """Reuse injected vLLM base scores or validate them against PyTorch ref."""

    original = trainer_class._compute_ref_log_prob
    if getattr(original, _VLLM_REF_LOG_PROB_MARKER, False):
        return

    @wraps(original)
    def compute_ref_log_prob_with_vllm(self: Any, batch: DataProto) -> DataProto:
        mode = os.environ.get("GIANT_RL_REF_LOG_PROB_MODE", "pytorch")
        if mode == "pytorch":
            return original(self, batch)
        if mode not in {"validate", "vllm"}:
            raise RuntimeError(f"Unsupported GIANT_RL_REF_LOG_PROB_MODE={mode!r}")
        if "vllm_ref_log_prob" in batch.batch:
            vllm_ref = batch.batch.pop("vllm_ref_log_prob").float()
        else:
            rows = batch.non_tensor_batch.pop("vllm_ref_logprobs", None)
            if rows is None or any(row is None for row in rows):
                raise RuntimeError("Training batch lacks required vLLM ref log-probs")
            response_mask = batch.batch["response_mask"]
            vllm_ref = torch.zeros_like(response_mask, dtype=torch.float32)
            for sample_index, row in enumerate(rows):
                if len(row) > vllm_ref.shape[1]:
                    raise RuntimeError(
                        "vLLM ref log-probs exceed the response envelope"
                    )
                vllm_ref[sample_index, : len(row)] = torch.as_tensor(
                    row,
                    dtype=torch.float32,
                    device=vllm_ref.device,
                )
            if not torch.isfinite(
                vllm_ref.masked_select(response_mask.bool())
            ).all():
                raise RuntimeError("Non-finite vLLM ref log-prob on a policy token")
            logger.warning(
                "Recovered vLLM frozen-base reference log-probs from "
                "AgentLoop extra fields"
            )
        if mode == "vllm":
            logger.warning("Reusing vLLM frozen-base reference log-probs")
            return DataProto.from_tensordict(
                tu.get_tensordict({"ref_log_prob": vllm_ref})
            )

        pytorch_output = original(self, batch)
        pytorch_ref = pytorch_output.batch["ref_log_prob"]
        metrics, tail = vllm_ref_log_prob_validation(batch, pytorch_ref, vllm_ref)
        report_path = write_vllm_ref_validation_report(metrics, tail)
        logger.warning("vLLM/PyTorch ref log-prob validation: %s", metrics)
        logger.warning("vLLM/PyTorch ref top-20 report: %s", report_path)
        return pytorch_output

    setattr(compute_ref_log_prob_with_vllm, _VLLM_REF_LOG_PROB_MARKER, True)
    trainer_class._compute_ref_log_prob = compute_ref_log_prob_with_vllm



def _coerce_overlength_flags(values: Any, expected_size: int) -> np.ndarray:
    flags = np.asarray(values)
    if flags.ndim == 0:
        flags = flags.reshape(1)
    else:
        flags = flags.reshape(-1)
    if flags.size != expected_size:
        raise RuntimeError(
            "Overlength flags do not match the rollout batch: "
            f"flags={flags.size} batch={expected_size}"
        )
    if not all(isinstance(value, (bool, np.bool_)) for value in flags):
        raise TypeError("Every overlength flag must be boolean")
    return flags.astype(bool, copy=False)


def install_overlength_advantage_exclusion(
    module: Any = verl_ray_trainer,
) -> None:
    """Exclude exhausted overlength samples from GRPO group normalization."""

    original = module.compute_advantage
    if getattr(original, _OVERLENGTH_ADVANTAGE_MARKER, False):
        return

    @wraps(original)
    def compute_advantage_without_overlength(
        data: DataProto,
        adv_estimator: Any,
        gamma: float = 1.0,
        lam: float = 1.0,
        num_repeat: int = 1,
        norm_adv_by_std_in_grpo: bool = True,
        config: Any = None,
    ) -> DataProto:
        raw_flags = data.non_tensor_batch.get(
            "exclude_from_grpo_actor_update"
        )
        if raw_flags is None:
            raw_flags = data.non_tensor_batch.get("overlength")
        if raw_flags is None:
            return original(
                data,
                adv_estimator,
                gamma=gamma,
                lam=lam,
                num_repeat=num_repeat,
                norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                config=config,
            )
        flags = _coerce_overlength_flags(raw_flags, len(data))
        if not flags.any():
            return original(
                data,
                adv_estimator,
                gamma=gamma,
                lam=lam,
                num_repeat=num_repeat,
                norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                config=config,
            )

        if int(os.environ.get("GIANT_RL_NUM_GPUS", "1")) > 1:
            raise RuntimeError(
                "Multi-GPU Stage-RL profile cannot safely dispatch exhausted "
                "overlength trajectories; no actor update was attempted"
            )

        estimator_name = str(getattr(adv_estimator, "value", adv_estimator)).lower()
        if estimator_name != "grpo":
            raise NotImplementedError(
                "Overlength advantage exclusion is implemented only for GRPO, "
                f"not {adv_estimator!r}"
            )
        valid_indices = np.flatnonzero(~flags)
        if not valid_indices.size:
            raise RuntimeError(
                "All trajectories remained overlength after resampling; "
                "cannot compute a GRPO update"
            )
        if "response_mask" not in data.batch:
            data.batch["response_mask"] = module.compute_response_mask(data)

        valid_data = original(
            data.select_idxs(valid_indices),
            adv_estimator,
            gamma=gamma,
            lam=lam,
            num_repeat=num_repeat,
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
            config=config,
        )
        full_advantages = torch.zeros_like(data.batch["token_level_rewards"])
        full_returns = torch.zeros_like(data.batch["token_level_rewards"])
        tensor_indices = torch.as_tensor(
            valid_indices, dtype=torch.long, device=full_advantages.device
        )
        full_advantages.index_copy_(
            0, tensor_indices, valid_data.batch["advantages"]
        )
        full_returns.index_copy_(0, tensor_indices, valid_data.batch["returns"])
        data.batch["advantages"] = full_advantages
        data.batch["returns"] = full_returns
        logger.warning(
            "Excluded %d exhausted overlength trajectory(s) from GRPO "
            "advantage normalization; valid=%d total=%d",
            int(flags.sum()),
            int(valid_indices.size),
            len(data),
        )
        return data

    setattr(
        compute_advantage_without_overlength,
        _OVERLENGTH_ADVANTAGE_MARKER,
        True,
    )
    module.compute_advantage = compute_advantage_without_overlength


def install_overlength_actor_exclusion(
    worker_class: type[Any] = ActorRolloutRefWorker,
) -> None:
    """Physically remove exhausted overlength rows from the actor update."""

    original = worker_class.update_actor
    if getattr(original, _OVERLENGTH_ACTOR_MARKER, False):
        return

    @wraps(original)
    def update_actor_without_overlength(self: Any, data: Any) -> Any:
        raw_flags = tu.get(data, "exclude_from_grpo_actor_update", None)
        if raw_flags is None:
            raw_flags = tu.get(data, "overlength", None)
        if raw_flags is None:
            return original(self, data)
        batch_size = int(data.batch_size[0])
        flags = _coerce_overlength_flags(raw_flags, batch_size)
        if not flags.any():
            return original(self, data)

        valid_indices = np.flatnonzero(~flags).tolist()
        if not valid_indices:
            raise RuntimeError(
                "All trajectories remained overlength after resampling; "
                "actor update has no valid rows"
            )
        filtered = tu.index_select_tensor_dict(data, valid_indices)
        valid_count = len(valid_indices)
        # VeRL requires the worker batch to be divisible by its mini-batch size.
        # The trainer normally sets both to the original 8xN batch, so one
        # excluded row requires a new single-mini-batch size here.
        tu.assign_non_tensor(
            filtered,
            global_batch_size=valid_count,
            mini_batch_size=valid_count,
        )
        logger.warning(
            "Excluded %d exhausted overlength trajectory(s) from actor update; "
            "valid=%d total=%d",
            int(flags.sum()),
            valid_count,
            batch_size,
        )
        output = original(self, filtered)
        if output is not None:
            metrics = dict(tu.get(output, "metrics", {}))
            metrics["actor/overlength_rollouts_excluded"] = [float(flags.sum())]
            metrics["actor/update_rollouts"] = [float(valid_count)]
            tu.assign_non_tensor(output, metrics=metrics)
        return output

    setattr(update_actor_without_overlength, _OVERLENGTH_ACTOR_MARKER, True)
    worker_class.update_actor = update_actor_without_overlength


def install_pre_weight_wake_cache_cleanup(worker_class: type[Any]) -> None:
    """Clear inactive actor cache immediately before naive rollout weight wake."""

    original = worker_class.update_weights
    if getattr(original, _PATCH_MARKER, False):
        return

    @wraps(original)
    async def update_weights_with_cleanup(
        self: Any,
        global_steps: int | None = None,
        mode: str = "auto",
    ) -> Any:
        if _uses_naive_sync(self, mode):
            _clear_inactive_cuda_cache()
        return await original(self, global_steps=global_steps, mode=mode)

    setattr(update_weights_with_cleanup, _PATCH_MARKER, True)
    worker_class.update_weights = update_weights_with_cleanup


def install_post_checkpoint_lora_export(worker_class: type[Any]) -> None:
    """Export the rank-0 PEFT adapter after a complete actor checkpoint save."""

    original = worker_class.save_checkpoint
    if getattr(original, _LORA_EXPORT_MARKER, False):
        return

    @wraps(original)
    def save_checkpoint_with_lora_export(
        self: Any,
        local_path: str,
        hdfs_path: str | None = None,
        global_step: int = 0,
        max_ckpt_to_keep: int | None = None,
    ) -> Any:
        result = original(
            self,
            local_path,
            hdfs_path=hdfs_path,
            global_step=global_step,
            max_ckpt_to_keep=max_ckpt_to_keep,
        )
        export_root = os.environ.get("GIANT_RL_LORA_EXPORT_ROOT")
        if (
            export_root
            and torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        ):
            # Every rank reaches this only after writing its local shard. Rank 0
            # can then safely mmap all shards for lightweight LoRA extraction.
            torch.distributed.barrier()
        if export_root and int(getattr(self, "rank", 0)) == 0:
            base_model_path = os.environ.get("GIANT_RL_LORA_BASE_MODEL")
            if not base_model_path:
                raise RuntimeError(
                    "GIANT_RL_LORA_BASE_MODEL is required for LoRA export"
                )
            from stager.rl.lora_checkpoint import export_lora_from_fsdp_checkpoint

            adapter_path = export_lora_from_fsdp_checkpoint(
                local_path,
                export_root,
                base_model_path=base_model_path,
                global_step=global_step,
                lora_dropout=float(
                    os.environ.get("GIANT_RL_LORA_DROPOUT", "0.0")
                ),
            )
            logger.warning(
                "Exported lightweight PEFT LoRA checkpoint: %s", adapter_path
            )
        return result

    setattr(save_checkpoint_with_lora_export, _LORA_EXPORT_MARKER, True)
    worker_class.save_checkpoint = save_checkpoint_with_lora_export


install_overlength_advantage_exclusion()
install_overlength_actor_exclusion()
install_padding_aware_dynamic_batching()
install_old_log_prob_entropy_skip(FSDPEngineWithLMHead)
install_rollout_log_prob_validation()
install_vllm_ref_log_prob(RayPPOTrainer)
install_pre_weight_wake_cache_cleanup(ActorRolloutRefWorker)
install_post_checkpoint_lora_export(ActorRolloutRefWorker)

# Register the WSI agent loop and its worker hooks in VeRL processes.
from stager.rl import verl_agent_loop as _verl_agent_loop  # noqa: E402,F401
