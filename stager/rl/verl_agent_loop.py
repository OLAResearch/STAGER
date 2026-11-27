"""Thin VeRL AgentLoop adapter around the shared STAGER navigation runner.

STAGERAgent remains the single owner of navigation, crop/retry, context, and
force-answer semantics. VeRLGIANTProvider supplies current-policy generation
and records the exact policy/environment token trace required by GRPO.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any
from uuid import uuid4

import torch

from stager.agent.runner import AgentConfig, STAGERAgent
from stager.eval.answer_extraction import extract_label
from stager.llm.protocol import (
    BoundingBoxAction,
    FinalAnswerAction,
    RetrieveAction,
)
from stager.rl.audit_io import append_audit
from stager.rl.discovery_pool import build_discovery_candidate
from stager.rl.reward import compute_outcome_reward
from stager.rl.token_trace import validate_response_alignment
from stager.rl.verl_provider import VeRLGIANTProvider
from stager.slides.primitives import Size
from stager.slides.reader import WSIReader
from stager.retrieval.prior import DynamicRetrievalPrior

from verl.experimental.agent_loop.agent_loop import (
    AgentLoopBase,
    AgentLoopOutput,
    AgentLoopWorker,
    register,
)
from verl.utils.rollout_trace import rollout_trace_op

logger = logging.getLogger(__name__)


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in {"1", "true", "yes", "on"}


def _resolve_invalid_trajectory_resampling() -> bool:
    """Keep legacy whole-trajectory resampling unless explicitly disabled."""
    raw = os.environ.get("GIANT_RL_RESAMPLE_INVALID_TRAJECTORIES", "1")
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(
        "GIANT_RL_RESAMPLE_INVALID_TRAJECTORIES must be 0 or 1"
    )


def _resolve_rollout_weight_version(kwargs: dict[str, Any]) -> int | None:
    """Map a synchronous VeRL training step to its rollout model version."""

    raw_version = kwargs.get("global_steps")
    if raw_version is None:
        return None
    if isinstance(raw_version, bool):
        raise TypeError("rollout global_steps must be a non-negative integer")
    try:
        version = int(raw_version)
    except (TypeError, ValueError, OverflowError) as error:
        raise TypeError(
            "rollout global_steps must be a non-negative integer"
        ) from error
    if version < 0 or raw_version != version:
        raise ValueError("rollout global_steps must be a non-negative integer")
    # V1 increments the trainer step before sampling, while rollout weights are
    # synchronized at the end of the preceding step. The initial policy is
    # version 0; validation may also carry step 0.
    return max(version - 1, 0)


def _system_text(raw_prompt: list[dict[str, Any]]) -> str | None:
    if not raw_prompt:
        return None
    content = raw_prompt[0].get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(part.get("text", ""))
            for part in content
            if part.get("type") == "text"
        )
    return None


def _sampling_params_for_attempt(
    sampling_params: dict[str, Any],
    attempt: int,
    *,
    max_turn_tokens: int | None = None,
) -> dict[str, Any]:
    if attempt < 1:
        raise ValueError("sampling attempt must be at least 1")
    if max_turn_tokens is not None and max_turn_tokens < 1:
        raise ValueError("max_turn_tokens must be positive")
    attempt_params = dict(sampling_params)
    if max_turn_tokens is not None:
        configured_max = attempt_params.get("max_tokens")
        attempt_params["max_tokens"] = (
            min(int(configured_max), max_turn_tokens)
            if configured_max is not None
            else max_turn_tokens
        )
    seed = attempt_params.get("seed")
    if attempt > 1 and isinstance(seed, int) and not isinstance(seed, bool):
        attempt_params["seed"] = seed + attempt - 1
    return attempt_params


def _resolve_max_turn_tokens() -> int | None:
    env_name = "GIANT_RL_MAX_TURN_TOKENS"
    raw_max_turn_tokens = os.environ.get(env_name)
    if raw_max_turn_tokens is None:
        return None
    try:
        max_turn_tokens = int(raw_max_turn_tokens)
    except ValueError as error:
        raise ValueError(f"{env_name} must be a positive integer") from error
    if max_turn_tokens < 1:
        raise ValueError(f"{env_name} must be a positive integer")
    return max_turn_tokens


def _rollout_resample_reasons(
    *,
    overlength: bool,
    actor_update_mask_mode: str,
    target_action_response_span: tuple[int, int] | None,
    context_exhausted: bool = False,
    require_terminal_answer: bool = False,
    trajectory_complete: bool = True,
) -> list[str]:
    reasons = []
    if overlength:
        reasons.append("overlength")
    if context_exhausted:
        reasons.append("context_exhausted")
    if require_terminal_answer and not trajectory_complete:
        reasons.append("missing_final_answer")
    if (
        actor_update_mask_mode != "all_policy"
        and target_action_response_span is None
    ):
        reasons.append("missing_target_action")
    return reasons


def _target_response_mask(
    *,
    response_cutoff: int,
    target_span: tuple[int, int] | None,
    target_mask: list[int] | None,
    label: str,
) -> list[int]:
    if target_span is None or target_mask is None:
        raise RuntimeError(f"target {label} mask is unavailable")
    start, end = target_span
    if not 0 <= start <= end <= response_cutoff or len(target_mask) != end - start:
        raise RuntimeError(f"target {label} mask is misaligned")
    masked = [0] * response_cutoff
    masked[start:end] = target_mask
    return masked


def _bbox_from_region(region: Any, bounds: Size) -> dict[str, float]:
    return {
        "center_x": (region.x + region.width / 2) / bounds.width,
        "center_y": (region.y + region.height / 2) / bounds.height,
        "width": region.width / bounds.width,
        "height": region.height / bounds.height,
    }


def _compact_trajectory(trajectory: Any) -> list[dict[str, Any]]:
    compact: list[dict[str, Any]] = []
    for turn in trajectory.turns:
        action = turn.response.action
        if isinstance(action, BoundingBoxAction) and turn.region is not None:
            compact.append(
                {
                    "step": turn.step_index + 1,
                    "action_type": "crop",
                    "reasoning": turn.response.reasoning,
                    "region": {
                        "x": turn.region.x,
                        "y": turn.region.y,
                        "width": turn.region.width,
                        "height": turn.region.height,
                    },
                }
            )
        elif isinstance(action, FinalAnswerAction):
            compact.append(
                {
                    "step": turn.step_index + 1,
                    "action_type": "answer",
                    "reasoning": turn.response.reasoning,
                    "answer": action.answer_text,
                }
            )
        elif isinstance(action, RetrieveAction) and turn.region is not None:
            compact.append(
                {
                    "step": turn.step_index + 1,
                    "action_type": "retrieve",
                    "reasoning": turn.response.reasoning,
                    "evidence_need": turn.response.evidence_need,
                    "region": {
                        "x": turn.region.x,
                        "y": turn.region.y,
                        "width": turn.region.width,
                        "height": turn.region.height,
                    },
                }
            )
    return compact


def _first_executed_crop_region(trajectory: Any) -> Any | None:
    for turn in trajectory.turns:
        if isinstance(turn.response.action, BoundingBoxAction):
            return turn.region
    return None


def _has_terminal_answer(result: Any) -> bool:
    """Return whether a runner result completed with an executed answer turn."""
    if result is None or not result.success or not result.trajectory.turns:
        return False
    return isinstance(
        result.trajectory.turns[-1].response.action, FinalAnswerAction
    )


@register("giant_wsi_stage_rl")
class GiantWSIStageRLAgentLoop(AgentLoopBase):
    """Run shared GIANT navigation with VeRL policy-token tracing."""

    def __init__(
        self,
        *args: Any,
        max_steps: int = 20,
        max_retries: int = 3,
        max_overlength_samples: int = 3,
        target_image_size: int = 1000,
        reasoning_only: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.max_steps = max_steps
        self.max_retries = max_retries
        if max_overlength_samples < 1:
            raise ValueError("max_overlength_samples must be at least 1")
        self.max_overlength_samples = max_overlength_samples
        self.resample_invalid_trajectories = (
            _resolve_invalid_trajectory_resampling()
        )
        self.target_image_size = target_image_size
        self.reasoning_only = reasoning_only
        self.response_length = self.rollout_config.response_length
        self.model_context_length = (
            self.rollout_config.max_model_len or self.response_length
        )
        self.reasoning_only_retrieval_prior = None
        if self.reasoning_only:
            cache_root = os.environ.get("GIANT_RL_RETRIEVAL_CACHE_ROOT")
            if not cache_root:
                raise ValueError(
                    "GIANT_RL_RETRIEVAL_CACHE_ROOT is required for reasoning_only"
                )
            retrieval_device = os.environ.get(
                "GIANT_RL_RETRIEVAL_DEVICE", "cpu"
            )
            if retrieval_device != "cpu":
                raise ValueError(
                    "reasoning-only retrieval encoder must run on CPU"
                )
            encoder_name = os.environ.get(
                "GIANT_RL_RETRIEVAL_ENCODER", "conch"
            )
            model_name = os.environ.get(
                "GIANT_RL_RETRIEVAL_MODEL", "hf_hub:MahmoodLab/conch"
            )
            self.reasoning_only_retrieval_prior = DynamicRetrievalPrior(
                cache_root=cache_root,
                encoder_name=encoder_name,
                model_name=model_name,
                device=retrieval_device,
                top_k=int(os.environ.get("GIANT_RL_RETRIEVAL_TOP_K", "25")),
            )

    @rollout_trace_op
    async def run(
        self,
        sampling_params: dict[str, Any],
        **kwargs: Any,
    ) -> AgentLoopOutput:
        question = str(kwargs["question"])
        wsi_path = str(kwargs["wsi_path"])
        subset = str(kwargs["subset"])
        truth_label = int(kwargs["truth_label"])
        references = list(kwargs.get("successful_crop_references", []))
        case_key = kwargs.get("case_key") or [
            subset,
            str(kwargs["manifest_case_id"]),
        ]
        raw_prompt = list(kwargs.get("raw_prompt", []))
        expected_dimensions = (
            int(kwargs["slide_width"]),
            int(kwargs["slide_height"]),
        )
        if self.reasoning_only:
            if self.reasoning_only_retrieval_prior is None:
                raise RuntimeError("reasoning-only retrieval prior is unavailable")
            row_cache_root = Path(str(kwargs["retrieval_cache_root"])).resolve()
            env_cache_root = Path(
                os.environ["GIANT_RL_RETRIEVAL_CACHE_ROOT"]
            ).resolve()
            if row_cache_root != env_cache_root:
                raise ValueError(
                    "reasoning-only row and runtime retrieval cache roots differ"
                )
            if (
                str(kwargs["retrieval_encoder_name"])
                != self.reasoning_only_retrieval_prior.encoder_name
            ):
                raise ValueError(
                    "reasoning-only row and runtime retrieval encoders differ"
                )
            if (
                str(kwargs["retrieval_model_name"])
                != self.reasoning_only_retrieval_prior.model_name
            ):
                raise ValueError(
                    "reasoning-only row and runtime retrieval models differ"
                )
        max_turn_tokens = _resolve_max_turn_tokens()

        actor_update_mask_mode = os.environ.get(
            "GIANT_RL_ACTOR_UPDATE_MASK_MODE",
            (
                "first_action_all"
                if _env_flag("GIANT_RL_FIRST_ACTION_ONLY_ACTOR_UPDATE")
                else "all_policy"
            ),
        )
        v7_enabled = actor_update_mask_mode in {
            "full_trajectory_reasoning_action_type",
            "full_trajectory_reasoning_action_type_xy",
            "full_trajectory_full_content",
        }
        first_action_only_mask_modes = {
            "first_action_all",
            "target_content_mask_reasoning",
            "target_center_coordinates",
        }
        if actor_update_mask_mode not in {
            "all_policy",
            "full_trajectory_reasoning_action_type",
            "full_trajectory_reasoning_action_type_xy",
            "full_trajectory_full_content",
            *first_action_only_mask_modes,
        }:
            raise ValueError(
                f"unsupported actor update mask mode: {actor_update_mask_mode}"
            )

        sampling_attempts: list[dict[str, Any]] = []
        provider: VeRLGIANTProvider
        result = None
        rollout_error: dict[str, str] | None = None
        request_id = ""
        trajectory_complete = False
        for sample_attempt in range(1, self.max_overlength_samples + 1):
            request_id = uuid4().hex
            attempt_sampling_params = _sampling_params_for_attempt(
                sampling_params,
                sample_attempt,
                max_turn_tokens=max_turn_tokens,
            )

            provider = VeRLGIANTProvider(
                server_manager=self.server_manager,
                tokenizer=self.tokenizer,
                apply_chat_template=getattr(
                    self, "apply_chat_template", None
                ),
                continuous_token_builder=getattr(
                    self, "continuous_token_builder", None
                ),
                sampling_params=attempt_sampling_params,
                request_id=request_id,
                model_context_length=self.model_context_length,
                target_image_size=self.target_image_size,
                response_token_limit=self.response_length,
                mm_processor_kwargs=self.mm_processor_kwargs,
                actor_update_mask_mode=actor_update_mask_mode,
                require_evidence_need=self.reasoning_only,
                reasoning_only=self.reasoning_only,
                truncate_trailing_json=_env_flag(
                    "GIANT_RL_TRUNCATE_TRAILING_JSON"
                ),
            )
            agent = STAGERAgent(
                wsi_path=wsi_path,
                question=question,
                llm_provider=provider,
                config=AgentConfig(
                    max_steps=self.max_steps,
                    max_retries=self.max_retries,
                    force_answer_retries=self.max_retries,
                    strict_font_check=False,
                    system_prompt=_system_text(raw_prompt),
                    enforce_fixed_iterations=False,
                    coord_mode="center_ratio",
                    crop_mode="flex_pixel",
                    history_mode="full",
                    retrieval_prior=self.reasoning_only_retrieval_prior,
                    reasoning_only=self.reasoning_only,
                ),
                retrieval_question=(
                    str(kwargs["retrieval_question"])
                    if self.reasoning_only
                    else None
                ),
            )

            result = None
            rollout_error = None
            try:
                # Preserve the original fail-before-sampling provenance check.
                with WSIReader(wsi_path) as reader:
                    metadata = reader.get_metadata()
                    live_dimensions = (metadata.width, metadata.height)
                if live_dimensions != expected_dimensions:
                    raise ValueError(
                        f"live WSI dimensions {live_dimensions} != audited "
                        f"{expected_dimensions}"
                    )
                result = await agent.run()
                rollout_error = provider.rollout_error
                if (
                    rollout_error is None
                    and not result.success
                    and (result.error_message or "").startswith("Agent failed:")
                ):
                    rollout_error = {
                        "type": "AgentRunError",
                        "message": (result.error_message or "")[:1000],
                    }
            except Exception as error:
                logger.exception("GIANT VeRL rollout failed for %s", case_key)
                rollout_error = {
                    "type": type(error).__name__,
                    "message": str(error)[:1000],
                }
                if "context" in str(error).lower():
                    provider.context_exhausted = True

            trajectory_complete = _has_terminal_answer(result)
            attempt_overlength = len(provider.response_ids) >= self.response_length
            resample_reasons = _rollout_resample_reasons(
                overlength=attempt_overlength,
                actor_update_mask_mode=actor_update_mask_mode,
                target_action_response_span=provider.target_action_response_span,
                context_exhausted=provider.context_exhausted,
                require_terminal_answer=v7_enabled,
                trajectory_complete=trajectory_complete,
            )
            sampling_attempts.append(
                {
                    "attempt": sample_attempt,
                    "request_id": request_id,
                    "response_tokens": len(provider.response_ids),
                    "overlength": attempt_overlength,
                    "missing_target_action": (
                        provider.target_action_response_span is None
                    ),
                    "resample_reasons": resample_reasons,
                    "context_exhausted": provider.context_exhausted,
                    "rollout_error": rollout_error,
                    "v8_state_scoring_error": None,
                    "v8_credit_complete": False,
                    "seed": attempt_sampling_params.get("seed"),
                    "max_turn_tokens": attempt_sampling_params.get("max_tokens"),
                }
            )
            if (
                not resample_reasons
                or not self.resample_invalid_trajectories
                or sample_attempt == self.max_overlength_samples
            ):
                break
            logger.warning(
                "Discarding trajectory and resampling %s: attempt=%d/%d "
                "reasons=%s response_tokens=%d global_limit=%d",
                case_key,
                sample_attempt,
                self.max_overlength_samples,
                ",".join(resample_reasons),
                len(provider.response_ids),
                self.response_length,
            )

        retained_invalid_trajectory = bool(
            resample_reasons and not self.resample_invalid_trajectories
        )
        if v7_enabled and resample_reasons and not retained_invalid_trajectory:
            requirement = (
                "Full-trajectory GRPO requires every rollout in a group "
                "to be an accepted complete trajectory"
            )
            raise RuntimeError(
                f"{requirement}; rollout remained invalid after "
                f"{self.max_overlength_samples} attempts: "
                f"{','.join(resample_reasons)}"
            )

        if (
            actor_update_mask_mode in first_action_only_mask_modes
            and provider.target_action_response_span is None
        ):
            raise RuntimeError(
                "target action response span is unavailable after "
                f"{self.max_overlength_samples} rollout attempts"
            )

        trajectory = result.trajectory if result is not None else None
        final_answer = result.answer if result is not None else ""
        compact_trajectory = (
            _compact_trajectory(trajectory)
            if trajectory is not None
            else []
        )
        if trajectory is not None and provider.first_action_type == "crop":
            first_region = _first_executed_crop_region(trajectory)
        else:
            first_region = None

        predicted_label = extract_label(
            final_answer,
            benchmark_name=subset,
            options=kwargs.get("options"),
        ).label
        final_success = (
            predicted_label == truth_label and not retained_invalid_trajectory
        )
        predicted_bbox = (
            _bbox_from_region(
                first_region,
                Size(width=expected_dimensions[0], height=expected_dimensions[1]),
            )
            if first_region is not None
            else None
        )
        reward = compute_outcome_reward(
            final_success=final_success,
            first_action_type=provider.first_action_type,
        )

        response_ids = provider.response_ids
        overlength = len(response_ids) >= self.response_length
        ref_log_prob_mode = os.environ.get("GIANT_RL_REF_LOG_PROB_MODE", "pytorch")
        vllm_ref_logprobs = None
        ref_logprob_skipped_overlength = (
            overlength and ref_log_prob_mode in {"validate", "vllm"}
        )
        if ref_logprob_skipped_overlength:
            # This row is removed before GRPO normalization and actor update.
            # Avoid scoring a sequence that may already exceed max_model_len.
            vllm_ref_logprobs = [0.0] * len(response_ids)
        elif ref_log_prob_mode in {"validate", "vllm"}:
            vllm_ref_logprobs = await provider.compute_base_ref_logprobs()
        validate_response_alignment(response_ids, provider.response_mask)
        response_cutoff, kept_images = provider.multimodal_response_prefix(
            self.response_length
        )
        trajectory_truncated = response_cutoff < len(response_ids)
        if actor_update_mask_mode in first_action_only_mask_modes:
            target_span = provider.target_action_response_span
            if target_span is None:
                raise RuntimeError("target action response span is unavailable")
            response_cutoff, kept_images = provider.multimodal_response_prefix(
                min(response_cutoff, target_span[1])
            )
        actor_update_truncated = response_cutoff < len(response_ids)
        kept_ids = response_ids[:response_cutoff]
        kept_mask = provider.response_mask[:response_cutoff]
        if actor_update_mask_mode == "target_content_mask_reasoning":
            kept_mask = _target_response_mask(
                response_cutoff=response_cutoff,
                target_span=provider.target_action_response_span,
                target_mask=provider.target_content_mask_reasoning,
                label="reasoning",
            )
        elif actor_update_mask_mode == "target_center_coordinates":
            kept_mask = _target_response_mask(
                response_cutoff=response_cutoff,
                target_span=provider.target_action_response_span,
                target_mask=provider.target_center_coordinates,
                label="center-coordinate",
            )
        elif actor_update_mask_mode in {
            "full_trajectory_reasoning_action_type",
            "full_trajectory_reasoning_action_type_xy",
            "full_trajectory_full_content",
        }:
            kept_mask = provider.full_trajectory_reasoning_action_type_mask[
                :response_cutoff
            ]
            if len(kept_mask) != response_cutoff or not any(kept_mask):
                raise RuntimeError(
                    "Stage RL v7 full-trajectory actor mask is empty or misaligned"
                )
        kept_logprobs = (
            provider.response_logprobs[:response_cutoff]
            if provider.saw_logprobs
            else None
        )
        if sampling_params.get("logprobs", False) and kept_logprobs is None:
            raise RuntimeError(
                "Rollout log-probs are required for old-log-prob bypass"
            )

        audit = {
            **reward,
            "request_id": request_id,
            "case_key": "/".join(map(str, case_key)),
            "final_success": final_success,
            "final_answer": final_answer,
            "truth_label": truth_label,
            "predicted_label": predicted_label,
            "first_region": (
                {
                    "x": first_region.x,
                    "y": first_region.y,
                    "width": first_region.width,
                    "height": first_region.height,
                }
                if first_region is not None
                else None
            ),
            "predicted_first_bbox": predicted_bbox,
            "trajectory": compact_trajectory,
            "per_turn_token_profile": [
                dict(turn) for turn in provider.per_turn
            ],
            "policy_tokens": sum(
                item["policy_tokens"] for item in provider.per_turn
            ),
            "environment_tokens": provider.environment_tokens,
            "trajectory_tokens": len(provider.prompt_ids) + len(response_ids),
            "mm_processor_kwargs": provider.mm_processor_kwargs,
            "context_utilization": (
                (len(provider.prompt_ids) + len(response_ids))
                / self.model_context_length
            ),
            "context_exhausted": provider.context_exhausted,
            "truncated": trajectory_truncated,
            "actor_update_truncated": actor_update_truncated,
            "trajectory_complete": trajectory_complete,
            "first_action_only_actor_update": (
                actor_update_mask_mode in first_action_only_mask_modes
            ),
            "full_trajectory_actor_update": v7_enabled,
            "actor_update_mask_mode": actor_update_mask_mode,
            # Keep legacy audit keys for consumers of saved rollout records.
            "v8_enabled": False,
            "v9_enabled": False,
            "v10_enabled": False,
            **({"reasoning_only": True} if self.reasoning_only else {}),
            "v8_credit_mode": None,
            "v8_reasoning_loss_weight": None,
            "v8_reasoning_mask_tokens": 0,
            "v8_action_type_mask_tokens": 0,
            "v8_policy_loss_weight_sum": 0.0,
            "v5_branch": None,
            "v5_type_target": False,
            "v5_geo_target": False,
            "v5_type_group_id": None,
            "v5_geo_group_id": None,
            "teacher_step_idx": None,
            "actor_update_response_tokens": len(kept_ids),
            "actor_update_policy_tokens": sum(kept_mask),
            "actor_update_turns": sum(
                bool(item.get("actor_update_mask_tokens"))
                for item in provider.per_turn
            ),
            "overlength": overlength,
            "exclude_from_grpo_actor_update": bool(
                overlength and self.resample_invalid_trajectories
            ),
            "invalid_trajectory_resampling": (
                self.resample_invalid_trajectories
            ),
            "retained_invalid_trajectory": retained_invalid_trajectory,
            "retained_invalid_reasons": (
                resample_reasons if retained_invalid_trajectory else []
            ),
            "ref_logprob_skipped_overlength": ref_logprob_skipped_overlength,
            "overlength_resample_count": len(sampling_attempts) - 1,
            "sampling_attempts": sampling_attempts,
            "force_answer": provider.force_answer_used,
            "invalid_generations": provider.invalid_generations,
            "rollout_error": rollout_error,
            "v8_state_scoring_error": None,
            "v8_state_scores": [],
            "v8_forced_answer_text": None,
            "v8_gt_answer_content": None,
            "v8_gt_answer_token_start": None,
            "v8_gt_answer_token_end": None,
            "v8_gt_answer_token_count": 0,
            "crop_reference_count": len(references),
            "has_direct_answer_success": bool(
                kwargs.get("has_direct_answer_success", False)
            ),
            "initial_policy_id": os.environ.get("GIANT_RL_INITIAL_POLICY_ID"),
            "rollout_context": {
                key: value
                for key in (
                    "global_step",
                    "rollout_index",
                    "group_index",
                    "data_id",
                    "uid",
                )
                if isinstance(
                    (value := kwargs.get(key)),
                    (str, int, float, bool),
                )
            },
            "turn_scores": [],
            "tool_rewards": [],
        }
        rollout_weight_version = _resolve_rollout_weight_version(kwargs)
        if rollout_weight_version is not None:
            # VeRL V1 expects these tags for off-policy staleness metrics. This
            # trainer is synchronous, so one trajectory cannot span versions.
            audit["min_global_steps"] = rollout_weight_version
            audit["max_global_steps"] = rollout_weight_version
        if actor_update_mask_mode == "target_center_coordinates":
            selected_indices = [
                index for index, keep in enumerate(kept_mask) if keep
            ]
            audit["actor_update_mask_token_indices"] = selected_indices
            audit["actor_update_mask_selected_text"] = self.tokenizer.decode(
                [kept_ids[index] for index in selected_indices],
                skip_special_tokens=True,
            )
        sampling_provenance = {
            key: attempt_sampling_params.get(key)
            for key in ("temperature", "top_p", "top_k", "seed")
            if sampling_params.get(key) is not None
        }
        if "seed" not in sampling_provenance and os.environ.get("GIANT_RL_SEED"):
            sampling_provenance["seed"] = int(os.environ["GIANT_RL_SEED"])
        audit["discovery_candidate"] = build_discovery_candidate(
            audit,
            subset=subset,
            manifest_case_id=str(kwargs["manifest_case_id"]),
            slide_width=expected_dimensions[0],
            slide_height=expected_dimensions[1],
            run_id=os.environ.get("GIANT_RL_RUN_ID", "unknown-run"),
            request_id=request_id,
            policy_id=os.environ.get("GIANT_RL_POLICY_ID", "unknown-policy"),
            sampling=sampling_provenance,
        )
        audit_dir = os.environ.get("GIANT_RL_ROLLOUT_AUDIT_DIR")
        if audit_dir:
            append_audit(Path(audit_dir), audit)
        if vllm_ref_logprobs is not None:
            audit["vllm_ref_logprobs"] = vllm_ref_logprobs[:response_cutoff]
        return AgentLoopOutput(
            prompt_ids=provider.prompt_ids,
            response_ids=kept_ids,
            response_mask=kept_mask,
            response_logprobs=kept_logprobs,
            multi_modal_data={"images": kept_images},
            mm_processor_kwargs=provider.mm_processor_kwargs,
            reward_score=reward["reward_total"],
            num_turns=provider.assistant_turns + len(compact_trajectory) + 1,
            metrics=provider.metrics,
            extra_fields=audit,
        )


_REF_POSTPROCESS_MARKER = "_giant_vllm_ref_logprob_postprocess"


def install_vllm_ref_logprob_postprocess(agent_loop_class: type[Any]) -> None:
    """Move per-trajectory vLLM ref scores into the padded training batch."""

    original = getattr(agent_loop_class, "_postprocess", None)
    if original is None:
        raise RuntimeError(
            f"{agent_loop_class.__name__} has no VeRL _postprocess hook"
        )
    if getattr(original, _REF_POSTPROCESS_MARKER, False):
        return

    def postprocess_with_vllm_ref(
        self: Any, inputs: list[Any], *args: Any, **kwargs: Any
    ) -> Any:
        data = original(self, inputs, *args, **kwargs)
        rows = [item.extra_fields.pop("vllm_ref_logprobs", None) for item in inputs]
        if hasattr(data, "non_tensor_batch"):
            # The tensor copy below is authoritative; do not carry a second,
            # potentially very large Python-list copy through every worker.
            data.non_tensor_batch.pop("vllm_ref_logprobs", None)
        if not any(row is not None for row in rows):
            return data
        if not all(row is not None for row in rows):
            raise RuntimeError("vLLM ref log-probs are missing for part of the batch")

        response_mask = data.batch["response_mask"]
        padded = torch.zeros_like(response_mask, dtype=torch.float32)
        for sample_index, row in enumerate(rows):
            if len(row) > padded.shape[1]:
                raise RuntimeError("vLLM ref log-probs exceed the response envelope")
            padded[sample_index, : len(row)] = torch.tensor(row, dtype=torch.float32)
        if not torch.isfinite(padded.masked_select(response_mask.bool())).all():
            raise RuntimeError("Non-finite vLLM ref log-prob on a policy token")
        data.batch["vllm_ref_log_prob"] = padded
        return data

    setattr(postprocess_with_vllm_ref, _REF_POSTPROCESS_MARKER, True)
    agent_loop_class._postprocess = postprocess_with_vllm_ref


install_vllm_ref_logprob_postprocess(AgentLoopWorker)
