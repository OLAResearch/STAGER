"""Convert reasoning-only teacher trajectories into step-level SFT samples."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from stager.datasets.trajectories.student_state_teacher_sft import (
    export_student_states,
    read_jsonl,
    split_training_samples,
    teacher_completion,
    write_json_atomic,
    write_jsonl_atomic,
)
from stager.llm.protocol import StepResponse


def _case_key(sample: dict[str, Any]) -> tuple[str, str]:
    metadata = sample.get("metadata") or {}
    benchmark_name = str(metadata.get("benchmark_name") or "").strip()
    case_id = str(metadata.get("case_id") or "").strip()
    if not benchmark_name or not case_id:
        raise ValueError(
            f"{sample.get('id')}: benchmark_name and case_id are required"
        )
    return benchmark_name, case_id


def teacher_trajectory_sample(state: dict[str, Any]) -> dict[str, Any]:
    """Use the saved teacher response as the target for its action-before state."""
    metadata = dict(state.get("metadata") or {})
    raw_response = metadata.pop("student_response", None)
    if raw_response is None:
        raise ValueError(f"{state.get('id')}: source trajectory response is missing")
    response = StepResponse.model_validate(raw_response)

    metadata["sft_sample_type"] = "teacher_trajectory_sft"
    metadata["teacher_model"] = metadata.pop("student_model", None)
    metadata["teacher_final_correct"] = metadata.pop(
        "student_final_correct", None
    )
    metadata["teacher_prediction"] = metadata.pop("student_prediction", None)
    metadata["teacher_response"] = response.model_dump(exclude_none=True)

    return {
        "id": state["id"],
        "prompt": state["prompt"],
        "completion": [
            {"role": "assistant", "content": teacher_completion(response)}
        ],
        "metadata": metadata,
    }


def _case_keys(rows: list[dict[str, Any]]) -> set[tuple[str, str]]:
    return {_case_key(row) for row in rows}


def split_by_reference_dataset(
    samples: list[dict[str, Any]],
    *,
    reference_train_jsonl: Path,
    reference_val_jsonl: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Optionally apply an existing case-disjoint split to another source."""
    train_keys = _case_keys(read_jsonl(reference_train_jsonl))
    val_keys = _case_keys(read_jsonl(reference_val_jsonl))
    overlap = train_keys & val_keys
    if overlap:
        raise ValueError(f"reference train/val cases overlap: {sorted(overlap)[:5]}")

    known_keys = train_keys | val_keys
    sample_keys = _case_keys(samples)
    unknown = sample_keys - known_keys
    if unknown:
        raise ValueError(
            "teacher trajectories contain cases absent from the reference split: "
            f"{sorted(unknown)[:5]}"
        )

    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    for sample in samples:
        key = _case_key(sample)
        (train if key in train_keys else val).append(sample)
    if not train or not val:
        raise ValueError("reference split produced an empty train or validation set")
    return train, val


def prepare_teacher_trajectory_dataset(
    input_path: Path,
    *,
    output_dir: Path,
    reference_dataset_dir: Path | None = None,
    val_fraction: float = 0.1,
    split_seed: int = 42,
    overwrite_images: bool = False,
    retrieval_encoder_name: str = "conch",
) -> dict[str, Any]:
    """Export no-error teacher trajectories and create a case-disjoint split."""
    output_dir = output_dir.resolve()
    states, export_stats = export_student_states(
        input_path,
        output_dir=output_dir,
        overwrite_images=overwrite_images,
        retrieval_encoder_name=retrieval_encoder_name,
    )
    samples = [teacher_trajectory_sample(state) for state in states]
    if not samples:
        raise ValueError(f"no valid teacher trajectory states found under {input_path}")

    if reference_dataset_dir is None:
        train, val = split_training_samples(
            samples,
            val_fraction=val_fraction,
            seed=split_seed,
        )
        split_method = "grouped_random"
        reference_dataset = None
    else:
        reference_dataset_dir = reference_dataset_dir.resolve()
        train, val = split_by_reference_dataset(
            samples,
            reference_train_jsonl=(
                reference_dataset_dir / "student_state_teacher_sft_train.jsonl"
            ),
            reference_val_jsonl=(
                reference_dataset_dir / "student_state_teacher_sft_val.jsonl"
            ),
        )
        split_method = "reference_student_state_case_split"
        reference_dataset = str(reference_dataset_dir)

    train_path = output_dir / "teacher_trajectory_sft_train.jsonl"
    val_path = output_dir / "teacher_trajectory_sft_val.jsonl"
    summary_path = output_dir / "teacher_trajectory_summary.json"
    write_jsonl_atomic(train_path, train)
    write_jsonl_atomic(val_path, val)

    train_keys = _case_keys(train)
    val_keys = _case_keys(val)
    summary: dict[str, Any] = {
        **export_stats,
        "successful_samples": len(samples),
        "missing_labels": 0,
        "omitted_failed_state_ids": [],
        "training_samples": len(train),
        "validation_samples": len(val),
        "training_cases": len(train_keys),
        "validation_cases": len(val_keys),
        "validation_fraction": len(val_keys) / (len(train_keys) + len(val_keys)),
        "split_seed": split_seed,
        "split_method": split_method,
        "reference_dataset_dir": reference_dataset,
        "training_jsonl": str(train_path),
        "validation_jsonl": str(val_path),
        "source_run": str(input_path.resolve()),
    }
    write_json_atomic(summary_path, summary)
    return summary
