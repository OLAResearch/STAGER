#!/usr/bin/env python3
"""Export Qwen student states and label each state once with a Qwen teacher."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from stager.datasets.trajectories.state_history import state_messages
from stager.datasets.trajectories.student_state_teacher_sft import (
    DEFAULT_ANNOTATION_INSTRUCTION,
    append_teacher_annotation,
    export_student_states,
    read_jsonl,
    split_training_samples,
    training_sample_from_label,
    write_json_atomic,
    write_jsonl_atomic,
)
from stager.llm.qwen_client import QwenProvider


DEFAULT_TEACHER_MODEL = "Qwen/Qwen3.5-35B-A3B"


def export_command(args: argparse.Namespace) -> None:
    states, stats = export_student_states(
        args.input,
        output_dir=args.output_dir,
        overwrite_images=args.overwrite_images,
        retrieval_encoder_name=args.retrieval_encoder,
    )
    states_path = args.output_dir.resolve() / "student_states.jsonl"
    write_jsonl_atomic(states_path, states)
    write_json_atomic(args.output_dir.resolve() / "export_summary.json", stats)
    print(json.dumps({**stats, "states_jsonl": str(states_path)}, sort_keys=True))


async def label_command_async(args: argparse.Namespace) -> None:
    states = read_jsonl(args.states_jsonl.resolve())
    if args.max_states is not None:
        states = states[: args.max_states]
    if not states:
        raise SystemExit(f"No states found in {args.states_jsonl}")

    output_dir = args.output_dir.resolve()
    label_dir = output_dir / "labels"
    error_dir = output_dir / "errors"
    model_io_dir = output_dir / "model_io" if args.log_model_io else None
    provider = QwenProvider(
        model=args.model,
        log_model_io=args.log_model_io,
        model_io_log_dir=str(model_io_dir) if model_io_dir is not None else None,
        require_evidence_need=True,
        reasoning_only=True,
    )

    trajectory_cache: dict[Path, Any] = {}
    counts = {
        "states": len(states),
        "labeled": 0,
        "skipped_existing": 0,
        "errors": 0,
    }
    for index, state in enumerate(states, start=1):
        state_id = str(state["id"])
        label_path = label_dir / f"{state_id}.json"
        if label_path.is_file() and not args.overwrite:
            counts["skipped_existing"] += 1
            continue

        metadata = state.get("metadata") or {}
        trajectory_path = Path(str(metadata["source_trajectory"])).resolve()
        trajectory = trajectory_cache.get(trajectory_path)
        if trajectory is None:
            from stager.agent.trajectory import Trajectory

            trajectory = Trajectory.model_validate_json(
                trajectory_path.read_text(encoding="utf-8")
            )
            trajectory_cache = {trajectory_path: trajectory}
        state_index = int(metadata["state_index"])
        max_steps = int(metadata["max_steps"])
        messages = state_messages(
            trajectory,
            state_index=state_index,
            max_steps=max_steps,
            retrieval_encoder_name=args.retrieval_encoder,
        )
        teacher_messages = append_teacher_annotation(
            messages,
            args.annotation_instruction,
        )
        provider.answer_schema_variant = (
            "panda" if metadata.get("benchmark_name") == "panda" else None
        )

        try:
            generated = await provider.generate_response(teacher_messages)
            sample = training_sample_from_label(
                state,
                response=generated.step_response,
                teacher_model=generated.model,
                usage=generated.usage.model_dump(),
                latency_ms=generated.latency_ms,
                annotation_instruction=args.annotation_instruction,
            )
            write_json_atomic(label_path, sample)
            error_path = error_dir / f"{state_id}.json"
            if error_path.exists():
                error_path.unlink()
            counts["labeled"] += 1
        except Exception as exc:
            counts["errors"] += 1
            write_json_atomic(
                error_dir / f"{state_id}.json",
                {
                    "id": state_id,
                    "state_index": state_index,
                    "source_trajectory": str(trajectory_path),
                    "type": type(exc).__name__,
                    "message": str(exc),
                },
            )
            print(
                json.dumps(
                    {"id": state_id, "status": "error", "error": str(exc)},
                    ensure_ascii=False,
                )
            )
        if index % args.progress_every == 0 or index == len(states):
            print(json.dumps({"progress": index, **counts}, sort_keys=True))

    samples: list[dict[str, Any]] = []
    missing_state_ids: list[str] = []
    for state in states:
        state_id = str(state["id"])
        label_path = label_dir / f"{state_id}.json"
        if not label_path.is_file():
            missing_state_ids.append(state_id)
            continue
        samples.append(json.loads(label_path.read_text(encoding="utf-8")))
    missing = len(missing_state_ids)

    all_path = output_dir / "student_state_teacher_sft_all.jsonl"
    write_jsonl_atomic(all_path, samples)
    summary: dict[str, Any] = {
        **counts,
        "successful_samples": len(samples),
        "missing_labels": missing,
        "teacher_model": args.model,
        "annotation_instruction": args.annotation_instruction,
        "all_jsonl": str(all_path),
    }
    if missing and not args.allow_missing_labels:
        write_json_atomic(output_dir / "label_summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
        raise SystemExit(
            f"Refusing to finalize train/val split: {missing} states lack labels"
        )

    if missing:
        summary.update(
            {
                "allow_missing_labels": True,
                "omitted_failed_state_ids": missing_state_ids,
            }
        )

    train_samples, val_samples = split_training_samples(
        samples,
        val_fraction=args.val_fraction,
        seed=args.split_seed,
    )
    train_path = output_dir / "student_state_teacher_sft_train.jsonl"
    val_path = output_dir / "student_state_teacher_sft_val.jsonl"
    write_jsonl_atomic(train_path, train_samples)
    write_jsonl_atomic(val_path, val_samples)
    summary.update(
        {
            "training_samples": len(train_samples),
            "validation_samples": len(val_samples),
            "validation_fraction": args.val_fraction,
            "split_seed": args.split_seed,
            "training_jsonl": str(train_path),
            "validation_jsonl": str(val_path),
        }
    )
    write_json_atomic(output_dir / "label_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))


def label_command(args: argparse.Namespace) -> None:
    asyncio.run(label_command_async(args))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    export_parser = subparsers.add_parser(
        "export",
        help="Export all no-error action-before states from completed trajectories.",
    )
    export_parser.add_argument("--input", type=Path, required=True)
    export_parser.add_argument("--output-dir", type=Path, required=True)
    export_parser.add_argument("--overwrite-images", action="store_true")
    export_parser.add_argument(
        "--retrieval-encoder", choices=("conch", "plip"), default="conch"
    )
    export_parser.set_defaults(func=export_command)

    label_parser = subparsers.add_parser(
        "label",
        help="Call the teacher once per state and build the SFT JSONL.",
    )
    label_parser.add_argument("--states-jsonl", type=Path, required=True)
    label_parser.add_argument("--output-dir", type=Path, required=True)
    label_parser.add_argument("--model", default=DEFAULT_TEACHER_MODEL)
    label_parser.add_argument("--val-fraction", type=float, default=0.1)
    label_parser.add_argument("--split-seed", type=int, default=42)
    label_parser.add_argument(
        "--retrieval-encoder", choices=("conch", "plip"), default="conch"
    )
    label_parser.add_argument(
        "--annotation-instruction",
        default=DEFAULT_ANNOTATION_INSTRUCTION,
    )
    label_parser.add_argument("--max-states", type=int, default=None)
    label_parser.add_argument("--progress-every", type=int, default=10)
    label_parser.add_argument("--overwrite", action="store_true")
    label_parser.add_argument("--log-model-io", action="store_true")
    label_parser.add_argument(
        "--allow-missing-labels",
        action="store_true",
        help="Build train/val splits from successful labels and audit omitted state IDs.",
    )
    label_parser.set_defaults(func=label_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if getattr(args, "max_states", None) is not None and args.max_states <= 0:
        raise SystemExit("--max-states must be positive")
    if getattr(args, "progress_every", 1) <= 0:
        raise SystemExit("--progress-every must be positive")
    val_fraction = getattr(args, "val_fraction", 0.1)
    if not 0.0 < val_fraction < 1.0:
        raise SystemExit("--val-fraction must be between 0 and 1")
    args.func(args)


if __name__ == "__main__":
    main()
