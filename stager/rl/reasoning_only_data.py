"""Build cache-complete train rows for reasoning-only STAGER GRPO."""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path
from typing import Any

from stager.datasets.multipathqa import (
    manifest_items_by_benchmark_id,
)
from stager.eval.loader import BenchmarkItemLoader
from stager.eval.wsi_resolver import WSIPathResolver
from stager.prompts.builder import PromptBuilder
from stager.retrieval.cache import RetrievalCacheError, load_retrieval_cache
from stager.slides.reader import WSIReader

SUBSETS = ("gtex", "panda", "tcga", "tcga_expert_vqa", "tcga_slidebench")
EXPECTED_SOURCE_TRAIN_CASES = 698
EXPECTED_TRAIN_CASES = 693
EXPECTED_EXCLUDED_WSI_FILENAMES = {
    "GTEX-WFON-1326.svs",
    "GTEX-VJYA-1226.svs",
    "GTEX-PVOW-0426.svs",
    "GTEX-PLZ5-0226.svs",
    "65f6854bc7b6c9e360645a242afaff3d.tiff",
}


def calibration_cases(
    rows: list[dict[str, Any]], *, seed: int = 42, count: int = 8
) -> list[dict[str, Any]]:
    """Select a deterministic calibration set covering all five subsets."""
    if count < len(SUBSETS):
        raise ValueError("calibration set must cover all five subsets")
    base, extra = divmod(count, len(SUBSETS))
    selected: list[dict[str, Any]] = []
    for index, subset in enumerate(SUBSETS):
        candidates = [row for row in rows if row["subset"] == subset]
        # Keep the original salt to select the paper calibration cases.
        random.Random(f"{seed}:{subset}:opd-v1").shuffle(candidates)
        take = base + int(index < extra)
        if len(candidates) < take:
            raise ValueError(
                f"subset {subset} has only {len(candidates)} calibration candidates"
            )
        selected.extend(candidates[:take])
    return selected

def _message_text(message: Any) -> str:
    return "".join(
        part.text or "" for part in message.content if part.type == "text"
    )


def initial_prompt(
    question: str, *, max_steps: int, retrieval_encoder_name: str
) -> list[dict[str, str]]:
    """Build the exact first-turn text used by GIANT reasoning-only mode."""
    builder = PromptBuilder(
        retrieval_encoder_name=retrieval_encoder_name,
        reasoning_only=True,
    )
    system = builder.build_system_message()
    user = builder.build_user_message(
        question=question,
        step=1,
        max_steps=max_steps,
        context_images=[],
    )
    return [
        {"role": "system", "content": _message_text(system)},
        {"role": "user", "content": _message_text(user)},
    ]


def build_reasoning_only_pool(
    *,
    manifest_csv: Path,
    multipathqa_csv: Path,
    wsi_root: Path,
    retrieval_cache_root: Path,
    retrieval_encoder_name: str = "conch",
    retrieval_model_name: str = "hf_hub:MahmoodLab/conch",
    max_steps: int = 20,
    validate_cache_content: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Return valid train cases with a complete matching retrieval cache."""
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    if retrieval_encoder_name not in {"plip", "conch"}:
        raise ValueError("retrieval_encoder_name must be plip or conch")

    manifests = manifest_items_by_benchmark_id(
        manifest_csv,
        multipathqa_csv,
        trajectory_id_mode="manifest_case_id",
    )
    resolver = WSIPathResolver(wsi_root)
    rows: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    source_train_cases = 0
    subset_counts: Counter[str] = Counter()
    exclusion_counts: Counter[str] = Counter()
    excluded_subset_counts: Counter[str] = Counter()

    for (subset, manifest_case_id), manifest in sorted(manifests.items()):
        if manifest.get("split") != "train":
            continue
        if str(manifest.get("is_valid", "True")).lower() != "true":
            continue
        source_train_cases += 1
        options = BenchmarkItemLoader.parse_options(manifest.get("options", ""))
        raw_question = str(manifest["question"])
        question = (
            BenchmarkItemLoader.inject_options(raw_question, options)
            if options
            else raw_question
        )
        retrieval_question = BenchmarkItemLoader.question_stem(raw_question)
        truth_label = BenchmarkItemLoader.parse_truth_label(
            str(manifest["answer"]),
            str(manifest["benchmark_name"]),
            options or None,
        )
        wsi_path = resolver.resolve(
            str(manifest["wsi_filename"]),
            str(manifest["benchmark_name"]),
            file_id=manifest.get("raw_file_id") or None,
        )
        try:
            load_retrieval_cache(
                retrieval_cache_root,
                wsi_path,
                encoder_name=retrieval_encoder_name,
                model_name=retrieval_model_name,
                validate_source_fingerprint=validate_cache_content,
            )
            with WSIReader(wsi_path) as reader:
                slide_metadata = reader.get_metadata()
            cache = load_retrieval_cache(
                retrieval_cache_root,
                wsi_path,
                slide_metadata=slide_metadata,
                encoder_name=retrieval_encoder_name,
                model_name=retrieval_model_name,
                validate_source_fingerprint=validate_cache_content,
            )
        except (FileNotFoundError, OSError, RetrievalCacheError) as error:
            reason = type(error).__name__
            exclusion_counts[reason] += 1
            excluded_subset_counts[subset] += 1
            excluded.append(
                {
                    "case_key": [subset, manifest_case_id],
                    "subset": subset,
                    "manifest_case_id": manifest_case_id,
                    "wsi_filename": str(manifest["wsi_filename"]),
                    "reason": reason,
                    "detail": str(error),
                }
            )
            continue

        case_key = [subset, manifest_case_id]
        rows.append(
            {
                "id": f"{subset}_{manifest_case_id}_reasoning_only_grpo",
                "case_key": case_key,
                "subset": subset,
                "manifest_case_id": manifest_case_id,
                "split": "train",
                "question": question,
                "retrieval_question": retrieval_question,
                "options": options or None,
                "truth_label": truth_label,
                "wsi_path": str(wsi_path),
                "wsi_filename": str(manifest["wsi_filename"]),
                "slide_width": int(slide_metadata.width),
                "slide_height": int(slide_metadata.height),
                "retrieval_cache_root": str(retrieval_cache_root),
                "retrieval_cache_format": int(cache.metadata.format_version),
                "retrieval_encoder_name": str(cache.metadata.encoder_name),
                "retrieval_model_name": str(cache.metadata.resolved_model_name),
                "successful_crop_references": [],
                "has_direct_answer_success": False,
                "agent_name": "giant_wsi_reasoning_only",
                "prompt": initial_prompt(
                    question,
                    max_steps=max_steps,
                    retrieval_encoder_name=retrieval_encoder_name,
                ),
                "data_source": "giant_reasoning_only_grpo_v1",
                "reward_model": {"style": "rule", "ground_truth": truth_label},
                "extra_info": {
                    "case_key": case_key,
                    "retrieval_cache_root": str(retrieval_cache_root),
                    "retrieval_cache_format": int(cache.metadata.format_version),
                    "retrieval_encoder_name": str(cache.metadata.encoder_name),
                    "retrieval_model_name": str(cache.metadata.resolved_model_name),
                },
            }
        )
        subset_counts[subset] += 1

    rows.sort(key=lambda row: tuple(map(str, row["case_key"])))
    excluded.sort(key=lambda row: tuple(map(str, row["case_key"])))
    summary = {
        "source_train_cases": source_train_cases,
        "training_cases": len(rows),
        "excluded_cases": len(excluded),
        "cases_by_subset": dict(sorted(subset_counts.items())),
        "exclusions_by_reason": dict(sorted(exclusion_counts.items())),
        "exclusions_by_subset": dict(sorted(excluded_subset_counts.items())),
        "group_key": ["subset", "manifest_case_id"],
        "eligibility": (
            "valid train case with a complete matching retrieval cache"
        ),
        "retrieval_cache_root": str(retrieval_cache_root),
        "retrieval_encoder_name": retrieval_encoder_name,
        "retrieval_model_name": retrieval_model_name,
        "max_steps": max_steps,
        "reference_trajectory_required": False,
        "reward": "binary exact final-answer correctness",
        "actor_update_mask": "full_trajectory_full_content",
        "excluded_wsi_filenames": [row["wsi_filename"] for row in excluded],
    }
    return rows, excluded, summary
