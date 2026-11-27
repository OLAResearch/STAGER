"""Item execution utilities for benchmark evaluation (Spec-10)."""

from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from stager.agent.runner import AgentConfig, RunResult, STAGERAgent
from stager.datasets.schemas import BenchmarkItem, BenchmarkResult
from stager.eval.answer_extraction import (
    extract_label,
    extract_recoverable_json_label,
)
from stager.eval.persistence import ResultsPersistence
from stager.utils.logging import get_logger

if TYPE_CHECKING:
    from stager.agent.trajectory import Turn
    from stager.baselines.image_answer import BaselineRequest
    from stager.eval.runner import EvaluationConfig
    from stager.slides.primitives import Region
    from stager.llm.protocol import LLMProvider
    from stager.retrieval.prior import RetrievalPriorProtocol

logger = get_logger(__name__)


def _configure_provider_for_benchmark(
    provider: LLMProvider,
    benchmark_name: str,
) -> None:
    """Apply provider-specific benchmark output schema choices."""
    get_provider_name = getattr(provider, "get_provider_name", None)
    provider_name = get_provider_name() if callable(get_provider_name) else None
    is_qwen = provider_name == "qwen"
    is_panda = benchmark_name.lower() == "panda"
    if is_qwen and is_panda:
        setattr(provider, "answer_schema_variant", "panda")
    elif is_qwen and hasattr(provider, "answer_schema_variant"):
        numeric_choice_schema = os.environ.get(
            "QWEN_NUMERIC_CHOICE_ANSWER_SCHEMA", ""
        ).strip().lower() in {"1", "true", "yes", "on"}
        setattr(
            provider,
            "answer_schema_variant",
            "numeric_choice" if numeric_choice_schema else None,
        )

    if is_qwen and hasattr(provider, "disable_structured_output"):
        setattr(provider, "disable_structured_output", False)


@dataclass(frozen=True)
class _ItemRunState:
    predictions: list[str]
    labels: list[int | None]
    total_cost: float
    total_tokens: int
    last_trajectory_path: str
    per_run_errors: list[str | None]


@dataclass
class ItemExecutor:
    """Execute benchmark modes, including GIANT retrieval for individual items."""

    llm_provider: LLMProvider
    config: EvaluationConfig
    persistence: ResultsPersistence
    retrieval_prior: RetrievalPriorProtocol | None = None

    async def run_single_item(self, item: BenchmarkItem) -> BenchmarkResult:
        """Run a single benchmark item (mode-aware)."""
        try:
            if self.config.mode in {
                "giant",
                "giant_reasoning_only",
                "giant_reasoning_only_fixed_evidence",
            }:
                return await self._run_item_giant(item)
            if self.config.mode == "thumbnail":
                return await self._run_item_thumbnail(item)
            if self.config.mode == "patch":
                return await self._run_item_patch(item)
            if self.config.mode == "patch_vote":
                return await self._run_item_patch_vote(item)
            raise ValueError(f"Unknown evaluation mode: {self.config.mode!r}")

        except Exception as e:
            logger.exception("Error running item %s", item.benchmark_id)
            return BenchmarkResult(
                item_id=item.benchmark_id,
                prediction="",
                predicted_label=None,
                truth_label=item.truth_label,
                correct=False,
                trajectory_file="",
                error=str(e),
            )

    def _build_item_result(
        self,
        *,
        item: BenchmarkItem,
        state: _ItemRunState,
    ) -> BenchmarkResult:
        final_prediction, final_label = self._select_majority_prediction(
            predictions=state.predictions,
            labels=state.labels,
        )
        correct = final_label == item.truth_label
        error = None
        if final_label is None:
            error = next((e for e in state.per_run_errors if e), None)

        return BenchmarkResult(
            item_id=item.benchmark_id,
            prediction=final_prediction,
            predicted_label=final_label,
            truth_label=item.truth_label,
            correct=correct,
            cost_usd=state.total_cost,
            total_tokens=state.total_tokens,
            trajectory_file=state.last_trajectory_path,
            error=error,
        )

    async def _run_item_giant(self, item: BenchmarkItem) -> BenchmarkResult:
        _configure_provider_for_benchmark(
            self.llm_provider,
            item.benchmark_name,
        )

        agent_config = AgentConfig(
            max_steps=self.config.max_steps,
            strict_font_check=self.config.strict_font_check,
            enforce_fixed_iterations=self.config.enforce_fixed_iterations,
            coord_mode=self.config.coord_mode,
            crop_mode=self.config.crop_mode,
            history_mode=self.config.history_mode,
            retrieval_prior=self.retrieval_prior,
            reasoning_only=(
                self.config.mode
                in {
                    "giant_reasoning_only",
                    "giant_reasoning_only_fixed_evidence",
                }
            ),
            fixed_evidence_k=self.config.fixed_evidence_k,
        )

        predictions: list[str] = []
        labels: list[int | None] = []
        per_run_errors: list[str | None] = []
        total_cost = 0.0
        total_tokens = 0
        last_trajectory_path = ""

        for run_idx in range(self.config.runs_per_item):
            agent = STAGERAgent(
                wsi_path=item.wsi_path,
                question=item.prompt,
                llm_provider=self.llm_provider,
                config=agent_config,
                retrieval_question=(
                    item.question_stem
                    if self.config.mode
                    in {
                        "giant_reasoning_only",
                        "giant_reasoning_only_fixed_evidence",
                    }
                    else None
                ),
            )

            run_result = await agent.run()
            per_run_errors.append(run_result.error_message)

            prediction_text = run_result.answer
            predictions.append(prediction_text)
            total_cost += run_result.total_cost
            total_tokens += run_result.total_tokens

            if run_result.success:
                extracted = extract_label(
                    prediction_text,
                    benchmark_name=item.benchmark_name,
                    options=item.options,
                )
            else:
                extracted = extract_recoverable_json_label(
                    prediction_text,
                    benchmark_name=item.benchmark_name,
                    options=item.options,
                )
                if extracted.label is not None:
                    logger.warning(
                        "Recovered label %s from failed GIANT run for item %s",
                        extracted.label,
                        item.benchmark_id,
                    )
            labels.append(extracted.label)

            if self.config.save_trajectories:
                last_trajectory_path = self.persistence.save_trajectory(
                    run_result=run_result,
                    item_id=item.benchmark_id,
                    run_idx=run_idx,
                )

        state = _ItemRunState(
            predictions=predictions,
            labels=labels,
            total_cost=total_cost,
            total_tokens=total_tokens,
            last_trajectory_path=last_trajectory_path,
            per_run_errors=per_run_errors,
        )
        return self._build_item_result(item=item, state=state)

    async def _run_item_thumbnail(self, item: BenchmarkItem) -> BenchmarkResult:
        from stager.baselines.image_answer import (  # noqa: PLC0415
            BaselineRequest,
            encode_image_to_base64,
            run_baseline_answer,
        )
        from stager.slides.reader import WSIReader  # noqa: PLC0415

        with WSIReader(item.wsi_path) as reader:
            thumbnail = reader.get_thumbnail((1024, 1024))

        image_b64, media_type = encode_image_to_base64(thumbnail)
        request = BaselineRequest(
            wsi_path=Path(item.wsi_path),
            question=item.prompt,
            image_base64=image_b64,
            media_type=media_type,
            context_note="This is a whole-slide thumbnail (no navigation).",
        )

        predictions: list[str] = []
        labels: list[int | None] = []
        per_run_errors: list[str | None] = []
        total_cost = 0.0
        total_tokens = 0
        last_trajectory_path = ""

        for run_idx in range(self.config.runs_per_item):
            run_result: RunResult = await run_baseline_answer(
                llm_provider=self.llm_provider,
                request=request,
            )
            per_run_errors.append(run_result.error_message)

            predictions.append(run_result.answer)
            total_cost += run_result.total_cost
            total_tokens += run_result.total_tokens

            if run_result.success:
                extracted = extract_label(
                    run_result.answer,
                    benchmark_name=item.benchmark_name,
                    options=item.options,
                )
                labels.append(extracted.label)
            else:
                labels.append(None)

            if self.config.save_trajectories:
                last_trajectory_path = self.persistence.save_trajectory(
                    run_result=run_result,
                    item_id=item.benchmark_id,
                    run_idx=run_idx,
                )

        state = _ItemRunState(
            predictions=predictions,
            labels=labels,
            total_cost=total_cost,
            total_tokens=total_tokens,
            last_trajectory_path=last_trajectory_path,
            per_run_errors=per_run_errors,
        )
        return self._build_item_result(item=item, state=state)

    async def _run_item_patch(self, item: BenchmarkItem) -> BenchmarkResult:
        from stager.config import settings  # noqa: PLC0415
        from stager.baselines.image_answer import (  # noqa: PLC0415
            BaselineRequest,
            encode_image_to_base64,
            make_patch_collage,
            run_baseline_answer,
        )
        from stager.vision import (  # noqa: PLC0415
            TissueSegmentor,
            sample_patches,
        )
        from stager.slides.reader import WSIReader  # noqa: PLC0415

        patch_count = settings.PATCH_COUNT
        patch_size = settings.PATCH_SIZE
        base_seed = 42

        requests: list[BaselineRequest] = []
        with WSIReader(item.wsi_path) as reader:
            meta = reader.get_metadata()
            thumbnail = reader.get_thumbnail((2048, 2048))

            mask = TissueSegmentor().segment(thumbnail)

            for run_idx in range(self.config.runs_per_item):
                regions = sample_patches(
                    mask,
                    meta,
                    n_patches=patch_count,
                    patch_size=patch_size,
                    seed=base_seed + run_idx,
                )
                patch_images = [
                    reader.read_region((r.x, r.y), 0, (r.width, r.height))
                    for r in regions
                ]
                collage = make_patch_collage(patch_images, patch_size=patch_size)
                image_b64, media_type = encode_image_to_base64(collage)
                requests.append(
                    BaselineRequest(
                        wsi_path=Path(item.wsi_path),
                        question=item.prompt,
                        image_base64=image_b64,
                        media_type=media_type,
                        context_note=(
                            f"This image is a montage of {patch_count} random "
                            f"{patch_size}x{patch_size} tissue patches sampled from "
                            "the slide."
                        ),
                    )
                )

        predictions: list[str] = []
        labels: list[int | None] = []
        per_run_errors: list[str | None] = []
        total_cost = 0.0
        total_tokens = 0
        last_trajectory_path = ""

        for run_idx, request in enumerate(requests):
            run_result: RunResult = await run_baseline_answer(
                llm_provider=self.llm_provider,
                request=request,
            )
            per_run_errors.append(run_result.error_message)

            predictions.append(run_result.answer)
            total_cost += run_result.total_cost
            total_tokens += run_result.total_tokens

            if run_result.success:
                extracted = extract_label(
                    run_result.answer,
                    benchmark_name=item.benchmark_name,
                    options=item.options,
                )
                labels.append(extracted.label)
            else:
                labels.append(None)

            if self.config.save_trajectories:
                last_trajectory_path = self.persistence.save_trajectory(
                    run_result=run_result,
                    item_id=item.benchmark_id,
                    run_idx=run_idx,
                )

        state = _ItemRunState(
            predictions=predictions,
            labels=labels,
            total_cost=total_cost,
            total_tokens=total_tokens,
            last_trajectory_path=last_trajectory_path,
            per_run_errors=per_run_errors,
        )
        return self._build_item_result(item=item, state=state)

    async def _run_patch_vote_single_run(
        self,
        *,
        item: BenchmarkItem,
        regions: list[Region],
        patch_requests: list[BaselineRequest],
    ) -> tuple[str, int | None, float, int, str | None, list[Turn]]:
        from stager.agent.trajectory import Turn  # noqa: PLC0415
        from stager.baselines.image_answer import run_baseline_answer  # noqa: PLC0415

        patch_predictions: list[str] = []
        patch_labels: list[int | None] = []
        patch_errors: list[str | None] = []
        patch_turns: list[Turn] = []
        run_cost = 0.0
        run_tokens = 0

        for patch_idx, request in enumerate(patch_requests):
            patch_result: RunResult = await run_baseline_answer(
                llm_provider=self.llm_provider,
                request=request,
            )
            patch_errors.append(patch_result.error_message)
            patch_predictions.append(patch_result.answer)
            run_cost += patch_result.total_cost
            run_tokens += patch_result.total_tokens

            if patch_result.success:
                extracted = extract_label(
                    patch_result.answer,
                    benchmark_name=item.benchmark_name,
                    options=item.options,
                )
                patch_labels.append(extracted.label)
            else:
                patch_labels.append(None)

            if patch_result.trajectory.turns:
                patch_turns.append(
                    Turn(
                        step_index=len(patch_turns),
                        image_base64=request.image_base64,
                        response=patch_result.trajectory.turns[0].response,
                        region=regions[patch_idx],
                    )
                )

        final_prediction, final_label = self._select_majority_prediction(
            predictions=patch_predictions,
            labels=patch_labels,
        )
        run_error = next((e for e in patch_errors if e), None)
        return (
            final_prediction,
            final_label,
            run_cost,
            run_tokens,
            run_error,
            patch_turns,
        )

    async def _run_item_patch_vote(self, item: BenchmarkItem) -> BenchmarkResult:
        """Run patch baseline with per-patch majority vote (paper-fidelity)."""
        from stager.agent.trajectory import Trajectory  # noqa: PLC0415
        from stager.config import settings  # noqa: PLC0415
        from stager.baselines.image_answer import (  # noqa: PLC0415
            BaselineRequest,
            encode_image_to_base64,
        )
        from stager.vision import (  # noqa: PLC0415
            TissueSegmentor,
            sample_patches,
        )
        from stager.slides.reader import WSIReader  # noqa: PLC0415

        patch_count = settings.PATCH_COUNT
        patch_size = settings.PATCH_SIZE
        base_seed = 42

        prepared_runs: list[tuple[list[Region], list[BaselineRequest]]] = []
        with WSIReader(item.wsi_path) as reader:
            meta = reader.get_metadata()
            thumbnail = reader.get_thumbnail((2048, 2048))

            mask = TissueSegmentor().segment(thumbnail)

            for run_idx in range(self.config.runs_per_item):
                regions = sample_patches(
                    mask,
                    meta,
                    n_patches=patch_count,
                    patch_size=patch_size,
                    seed=base_seed + run_idx,
                )
                patch_images = [
                    reader.read_region((r.x, r.y), 0, (r.width, r.height))
                    for r in regions
                ]

                patch_requests: list[BaselineRequest] = []
                for patch_idx, patch in enumerate(patch_images):
                    image_b64, media_type = encode_image_to_base64(patch)
                    patch_requests.append(
                        BaselineRequest(
                            wsi_path=Path(item.wsi_path),
                            question=item.prompt,
                            image_base64=image_b64,
                            media_type=media_type,
                            context_note=(
                                f"This image is patch {patch_idx + 1} of "
                                f"{patch_count} random {patch_size}x{patch_size} "
                                "tissue patches sampled from the slide."
                            ),
                        )
                    )

                prepared_runs.append((regions, patch_requests))

        predictions: list[str] = []
        labels: list[int | None] = []
        per_run_errors: list[str | None] = []
        total_cost = 0.0
        total_tokens = 0
        last_trajectory_path = ""

        for run_idx, (regions, patch_requests) in enumerate(prepared_runs):
            (
                final_prediction,
                final_label,
                run_cost,
                run_tokens,
                run_error,
                patch_turns,
            ) = await self._run_patch_vote_single_run(
                item=item,
                regions=regions,
                patch_requests=patch_requests,
            )

            predictions.append(final_prediction)
            labels.append(final_label)
            per_run_errors.append(run_error)
            total_cost += run_cost
            total_tokens += run_tokens

            if self.config.save_trajectories:
                trajectory = Trajectory(
                    wsi_path=str(item.wsi_path),
                    question=item.prompt,
                    turns=patch_turns,
                    final_answer=final_prediction,
                )
                aggregated_run = RunResult(
                    answer=final_prediction,
                    trajectory=trajectory,
                    total_tokens=run_tokens,
                    total_cost=run_cost,
                    success=final_label is not None,
                    error_message=run_error if final_label is None else None,
                )
                last_trajectory_path = self.persistence.save_trajectory(
                    run_result=aggregated_run,
                    item_id=item.benchmark_id,
                    run_idx=run_idx,
                )

        state = _ItemRunState(
            predictions=predictions,
            labels=labels,
            total_cost=total_cost,
            total_tokens=total_tokens,
            last_trajectory_path=last_trajectory_path,
            per_run_errors=per_run_errors,
        )
        return self._build_item_result(item=item, state=state)

    @staticmethod
    def _majority_vote(predictions: list[str]) -> str:
        counts = Counter(predictions)
        return counts.most_common(1)[0][0]

    @classmethod
    def _select_majority_prediction(
        cls,
        *,
        predictions: list[str],
        labels: list[int | None],
    ) -> tuple[str, int | None]:
        if len(predictions) != len(labels):
            raise ValueError("predictions and labels must have the same length")
        if not predictions:
            raise ValueError("predictions must not be empty")

        if len(predictions) == 1:
            return predictions[0], labels[0]

        valid_labels = [label for label in labels if label is not None]
        if valid_labels:
            counts: Counter[int] = Counter(valid_labels)
            max_count = max(counts.values())
            winners = {label for label, count in counts.items() if count == max_count}

            winning_label: int = next(label for label in labels if label in winners)

            winning_prediction = next(
                pred
                for pred, label in zip(predictions, labels, strict=True)
                if label == winning_label
            )
            return winning_prediction, winning_label

        return cls._majority_vote(predictions), None
