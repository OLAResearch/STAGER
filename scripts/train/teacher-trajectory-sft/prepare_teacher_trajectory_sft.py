#!/usr/bin/env python3
"""Prepare step-level SFT JSONL from a reasoning-only teacher rollout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from stager.datasets.trajectories.teacher_trajectory_sft import (
    prepare_teacher_trajectory_dataset,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--reference-dataset-dir", type=Path, default=None)
    parser.add_argument("--overwrite-images", action="store_true")
    parser.add_argument(
        "--retrieval-encoder", choices=("conch", "plip"), default="conch"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 < args.val_fraction < 1.0:
        raise SystemExit("--val-fraction must be between 0 and 1")
    summary = prepare_teacher_trajectory_dataset(
        args.input.resolve(),
        output_dir=args.output_dir,
        reference_dataset_dir=args.reference_dataset_dir,
        val_fraction=args.val_fraction,
        split_seed=args.split_seed,
        overwrite_images=args.overwrite_images,
        retrieval_encoder_name=args.retrieval_encoder,
    )
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
