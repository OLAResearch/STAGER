#!/usr/bin/env python3
"""Prepare cache-complete train data for reasoning-only STAGER GRPO."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from stager.datasets.trajectories.student_state_teacher_sft import write_jsonl_atomic
from stager.rl.reasoning_only_data import (
    EXPECTED_EXCLUDED_WSI_FILENAMES,
    EXPECTED_SOURCE_TRAIN_CASES,
    EXPECTED_TRAIN_CASES,
    build_reasoning_only_pool,
    calibration_cases,
)


def write_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/multipathqa/manifest_sft_split.csv"),
    )
    parser.add_argument(
        "--multipathqa-csv",
        type=Path,
        default=Path("data/multipathqa/MultiPathQA.csv"),
    )
    parser.add_argument(
        "--wsi-root",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--retrieval-cache-root",
        type=Path,
        required=True,
    )
    parser.add_argument("--retrieval-encoder", default="conch")
    parser.add_argument(
        "--retrieval-model", default="hf_hub:MahmoodLab/conch"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/trajectory_datasets/reasoning_only_grpo_v1"),
    )
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--calibration-cases", type=int, default=8)
    parser.add_argument("--skip-cache-fingerprint-validation", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.seed != 42 or args.calibration_cases != 8:
        raise ValueError("v1 fixes calibration to seed 42 and 8 cases")

    rows, excluded, summary = build_reasoning_only_pool(
        manifest_csv=args.manifest,
        multipathqa_csv=args.multipathqa_csv,
        wsi_root=args.wsi_root,
        retrieval_cache_root=args.retrieval_cache_root,
        retrieval_encoder_name=args.retrieval_encoder,
        retrieval_model_name=args.retrieval_model,
        max_steps=args.max_steps,
        validate_cache_content=not args.skip_cache_fingerprint_validation,
    )
    excluded_filenames = {row["wsi_filename"] for row in excluded}
    if summary["source_train_cases"] != EXPECTED_SOURCE_TRAIN_CASES:
        raise RuntimeError(
            f"expected {EXPECTED_SOURCE_TRAIN_CASES} source cases, "
            f"got {summary['source_train_cases']}"
        )
    if len(rows) != EXPECTED_TRAIN_CASES:
        raise RuntimeError(
            f"expected {EXPECTED_TRAIN_CASES} cache-complete cases, got {len(rows)}"
        )
    if excluded_filenames != EXPECTED_EXCLUDED_WSI_FILENAMES:
        raise RuntimeError(
            "reasoning-only exclusions differ from the audited cases: "
            f"{sorted(excluded_filenames)}"
        )

    calibration = calibration_cases(
        rows, seed=args.seed, count=args.calibration_cases
    )
    summary.update(
        calibration_cases=len(calibration),
        calibration_seed=args.seed,
        manifest_csv=str(args.manifest),
        multipathqa_csv=str(args.multipathqa_csv),
    )
    if args.dry_run:
        print(json.dumps(summary, indent=2, sort_keys=True))
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl_atomic(args.output_dir / "train.jsonl", rows)
    write_jsonl_atomic(args.output_dir / "excluded.jsonl", excluded)
    write_jsonl_atomic(args.output_dir / "calibration_seed42_8cases.jsonl", calibration)
    write_parquet(args.output_dir / "train.parquet", rows)
    write_parquet(
        args.output_dir / "calibration_seed42_8cases.parquet", calibration
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
