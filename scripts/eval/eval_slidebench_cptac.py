#!/usr/bin/env python3
"""Run and summarize STAGER evaluation on SlideBench-VQA-CPTAC."""

from __future__ import annotations

import argparse
import csv
import json
import random
import shlex
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from stager.datasets.slidebench_cptac import (
    SLIDEBENCH_CPTAC_BENCHMARK,
    SLIDEBENCH_CPTAC_TUMORS,
    convert_slidebench_vqa_rows,
    write_slidebench_vqa_eval_csv,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE_CSV = (
    REPO_ROOT / "data/slidebench_vqa_cptac/SlideBench-VQA-CPTAC.csv"
)
DEFAULT_WSI_ROOT = REPO_ROOT / "data/wsi"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "runs/slidebench_cptac_seed42"
BOOTSTRAP_REPLICATES = 1000
BOOTSTRAP_SEED = 42


def load_eval_metadata(csv_path: Path) -> dict[str, dict[str, str]]:
    with csv_path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    metadata: dict[str, dict[str, str]] = {}
    for row in rows:
        item_id = row.get("benchmark_id", "")
        if not item_id:
            raise ValueError(f"Missing benchmark_id in {csv_path}")
        if item_id in metadata:
            raise ValueError(f"Duplicate benchmark_id {item_id!r} in {csv_path}")
        metadata[item_id] = row
    if not metadata:
        raise ValueError(f"No benchmark rows in {csv_path}")
    return metadata


def load_result_rows(results_path: Path) -> list[dict[str, Any]]:
    data = json.loads(results_path.read_text(encoding="utf-8"))
    rows = data.get("results")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"No per-item results in {results_path}")
    return rows


def scored_entries(
    *,
    results_path: Path,
    benchmark_csv: Path,
) -> list[dict[str, Any]]:
    metadata = load_eval_metadata(benchmark_csv)
    entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    for result in load_result_rows(results_path):
        item_id = str(result.get("item_id") or "")
        if item_id not in metadata:
            raise ValueError(f"Unknown result item_id {item_id!r} in {results_path}")
        if item_id in seen:
            raise ValueError(f"Duplicate result item_id {item_id!r} in {results_path}")
        seen.add(item_id)
        truth = int(result["truth_label"])
        predicted = result.get("predicted_label")
        error = result.get("error")
        correct = error is None and predicted is not None and int(predicted) == truth
        meta = metadata[item_id]
        entries.append(
            {
                "item_id": item_id,
                "tumor": meta["tumor"],
                "case_prefix": meta["case_prefix"],
                "truth_label": truth,
                "predicted_label": predicted,
                "correct": bool(correct),
                "error": error,
                "extraction_failure": error is None and predicted is None,
            }
        )
    return entries


def cluster_bootstrap_accuracy(
    entries: list[dict[str, Any]],
    *,
    seed: int = BOOTSTRAP_SEED,
    n_replicates: int = BOOTSTRAP_REPLICATES,
) -> dict[str, float | int | str]:
    if not entries:
        raise ValueError("Cannot bootstrap empty results")
    by_case: dict[str, list[bool]] = defaultdict(list)
    for entry in entries:
        by_case[str(entry["case_prefix"])].append(bool(entry["correct"]))
    case_ids = sorted(by_case)
    rng = np.random.default_rng(seed)
    samples: list[float] = []
    for _ in range(n_replicates):
        sampled_case_indices = rng.integers(0, len(case_ids), size=len(case_ids))
        outcomes = [
            outcome
            for case_index in sampled_case_indices
            for outcome in by_case[case_ids[int(case_index)]]
        ]
        samples.append(float(np.mean(outcomes)))
    values = np.asarray(samples, dtype=float)
    return {
        "method": "case_prefix_cluster",
        "seed": seed,
        "n_replicates": n_replicates,
        "n_clusters": len(case_ids),
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)),
        "ci_lower": float(np.percentile(values, 2.5)),
        "ci_upper": float(np.percentile(values, 97.5)),
    }


def score_group(entries: list[dict[str, Any]], *, name: str) -> dict[str, Any]:
    if not entries:
        raise ValueError(f"No entries for group {name}")
    return {
        "group": name,
        "accuracy": sum(bool(entry["correct"]) for entry in entries) / len(entries),
        "n_total": len(entries),
        "n_correct": sum(bool(entry["correct"]) for entry in entries),
        "n_errors": sum(entry["error"] is not None for entry in entries),
        "n_extraction_failures": sum(
            bool(entry["extraction_failure"]) for entry in entries
        ),
        "bootstrap": cluster_bootstrap_accuracy(entries),
    }


def summarize_results(
    *,
    results_path: Path,
    benchmark_csv: Path,
    output_dir: Path,
) -> dict[str, Any]:
    entries = scored_entries(results_path=results_path, benchmark_csv=benchmark_csv)
    overall = score_group(entries, name="overall")
    per_tumor = [
        score_group(
            [entry for entry in entries if entry["tumor"] == tumor],
            name=tumor,
        )
        for tumor in SLIDEBENCH_CPTAC_TUMORS
        if any(entry["tumor"] == tumor for entry in entries)
    ]
    summary = {
        "benchmark": SLIDEBENCH_CPTAC_BENCHMARK,
        "results_path": str(results_path),
        "benchmark_csv": str(benchmark_csv),
        "overall": overall,
        "per_tumor": per_tumor,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "slidebench_cptac_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    with (output_dir / "slidebench_cptac_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        fieldnames = [
            "group",
            "accuracy",
            "n_total",
            "n_correct",
            "n_errors",
            "n_extraction_failures",
            "n_clusters",
            "bootstrap_mean",
            "bootstrap_std",
            "ci_lower",
            "ci_upper",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for group in [overall, *per_tumor]:
            bootstrap = group["bootstrap"]
            writer.writerow(
                {
                    **{key: group[key] for key in fieldnames[:6]},
                    "n_clusters": bootstrap["n_clusters"],
                    "bootstrap_mean": bootstrap["mean"],
                    "bootstrap_std": bootstrap["std"],
                    "ci_lower": bootstrap["ci_lower"],
                    "ci_upper": bootstrap["ci_upper"],
                }
            )
    return summary


def paired_cluster_bootstrap_delta(
    left: dict[str, dict[str, Any]],
    right: dict[str, dict[str, Any]],
    metadata: dict[str, dict[str, str]],
    *,
    seed: int = BOOTSTRAP_SEED,
    n_replicates: int = BOOTSTRAP_REPLICATES,
) -> dict[str, Any]:
    if set(left) != set(right):
        raise ValueError("Paired result sets have different item IDs")
    by_case: dict[str, list[float]] = defaultdict(list)
    for item_id in sorted(left):
        case_prefix = metadata[item_id]["case_prefix"]
        by_case[case_prefix].append(
            float(bool(right[item_id]["correct"])) - float(bool(left[item_id]["correct"]))
        )
    case_ids = sorted(by_case)
    point = float(np.mean([value for values in by_case.values() for value in values]))
    rng = np.random.default_rng(seed)
    samples: list[float] = []
    for _ in range(n_replicates):
        sampled_case_indices = rng.integers(0, len(case_ids), size=len(case_ids))
        deltas = [
            delta
            for case_index in sampled_case_indices
            for delta in by_case[case_ids[int(case_index)]]
        ]
        samples.append(float(np.mean(deltas)))
    values = np.asarray(samples, dtype=float)
    return {
        "method": "paired_case_prefix_cluster",
        "left_to_right_accuracy_delta": point,
        "seed": seed,
        "n_replicates": n_replicates,
        "n_clusters": len(case_ids),
        "bootstrap_mean": float(np.mean(values)),
        "bootstrap_std": float(np.std(values, ddof=1)),
        "ci_lower": float(np.percentile(values, 2.5)),
        "ci_upper": float(np.percentile(values, 97.5)),
    }


def compare_results(
    *,
    benchmark_csv: Path,
    base_results: Path,
    sft_results: Path,
    grpo_results: Path,
    output_dir: Path,
) -> dict[str, Any]:
    metadata = load_eval_metadata(benchmark_csv)

    def as_map(path: Path) -> dict[str, dict[str, Any]]:
        return {
            entry["item_id"]: entry
            for entry in scored_entries(results_path=path, benchmark_csv=benchmark_csv)
        }

    models = {
        "base": as_map(base_results),
        "student_state_sft": as_map(sft_results),
        "sft_grpo": as_map(grpo_results),
    }
    item_sets = [set(rows) for rows in models.values()]
    if not all(item_set == item_sets[0] for item_set in item_sets[1:]):
        raise ValueError("The three result files do not contain the same item IDs")

    comparisons = {
        "student_state_sft_minus_base": paired_cluster_bootstrap_delta(
            models["base"], models["student_state_sft"], metadata
        ),
        "sft_grpo_minus_student_state_sft": paired_cluster_bootstrap_delta(
            models["student_state_sft"], models["sft_grpo"], metadata
        ),
        "sft_grpo_minus_base": paired_cluster_bootstrap_delta(
            models["base"], models["sft_grpo"], metadata
        ),
    }
    summary = {
        "benchmark": SLIDEBENCH_CPTAC_BENCHMARK,
        "benchmark_csv": str(benchmark_csv),
        "n_items": len(item_sets[0]),
        "results": {
            "base": str(base_results),
            "student_state_sft": str(sft_results),
            "sft_grpo": str(grpo_results),
        },
        "accuracy": {
            name: sum(bool(row["correct"]) for row in rows.values()) / len(rows)
            for name, rows in models.items()
        },
        "paired_differences": comparisons,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "slidebench_cptac_seed42_comparison.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def select_rows(
    rows: list[dict[str, str]],
    *,
    sample_per_tumor: int | None,
    sample_seed: int,
    max_items: int | None,
) -> list[dict[str, str]]:
    if sample_per_tumor is not None and max_items is not None:
        raise ValueError("--sample-per-tumor and --max-items are mutually exclusive")
    if sample_per_tumor is not None:
        if sample_per_tumor < 1:
            raise ValueError("--sample-per-tumor must be positive")
        rng = random.Random(sample_seed)
        selected: list[dict[str, str]] = []
        for tumor in SLIDEBENCH_CPTAC_TUMORS:
            candidates = [row for row in rows if row["tumor"] == tumor]
            if sample_per_tumor > len(candidates):
                raise ValueError(
                    f"--sample-per-tumor={sample_per_tumor} exceeds {tumor} rows"
                )
            selected.extend(rng.sample(candidates, sample_per_tumor))
        return sorted(selected, key=lambda row: int(row["source_id"]))
    if max_items is not None:
        if max_items < 1:
            raise ValueError("--max-items must be positive")
        return rows[:max_items]
    return rows


def build_benchmark_command(
    args: argparse.Namespace,
    *,
    benchmark_csv: Path,
    results_dir: Path,
) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "stager.cli.main",
        "benchmark",
        SLIDEBENCH_CPTAC_BENCHMARK,
        "--provider",
        "qwen",
        "--model",
        args.model,
        "--csv-path",
        str(benchmark_csv),
        "--wsi-root",
        str(args.wsi_root),
        "--output-dir",
        str(results_dir),
        "--mode",
        "giant_reasoning_only",
        "--retrieval-cache-dir",
        str(args.retrieval_cache_dir),
        "--retrieval-encoder",
        "conch",
        "--retrieval-model",
        args.retrieval_model,
        "--retrieval-device",
        args.retrieval_device,
        "--concurrency",
        str(args.concurrency),
        "--max-steps",
        str(args.max_steps),
        "--runs",
        "1",
        "--coord-mode",
        "center_ratio",
        "--crop-mode",
        "flex_pixel",
        "--history-mode",
        "full",
        "--no-skip-missing",
        "--json",
        "-v",
    ]
    if args.resume:
        command.extend(["--resume", "--resume-run-id", args.run_name])
    else:
        command.append("--no-resume")
    if args.log_model_io:
        command.extend(
            [
                "--log-model-io",
                "--model-io-log-dir",
                str(args.output_root / args.run_name / "model_io"),
            ]
        )
    return command


def run_evaluation(args: argparse.Namespace) -> dict[str, Any] | None:
    run_dir = (args.output_root / args.run_name).resolve()
    benchmark_csv = run_dir / "inputs/slidebench_cptac.csv"
    results_dir = run_dir / "results"

    rows = convert_slidebench_vqa_rows(args.source_csv, wsi_root=args.wsi_root)
    rows = select_rows(
        rows,
        sample_per_tumor=args.sample_per_tumor,
        sample_seed=args.sample_seed,
        max_items=args.max_items,
    )
    write_slidebench_vqa_eval_csv(
        args.source_csv,
        benchmark_csv,
        rows=rows,
    )
    command = build_benchmark_command(
        args,
        benchmark_csv=benchmark_csv,
        results_dir=results_dir,
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "benchmark": SLIDEBENCH_CPTAC_BENCHMARK,
        "run_name": args.run_name,
        "n_items": len(rows),
        "source_csv": str(args.source_csv),
        "wsi_root": str(args.wsi_root),
        "retrieval_cache_dir": str(args.retrieval_cache_dir),
        "command": command,
    }
    (run_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(shlex.join(command))
    if args.dry_run:
        return None

    # The benchmark writes its pretty-printed JSON after the logs on stdout.
    summary_lines: list[str] = []
    with subprocess.Popen(command, cwd=REPO_ROOT, stdout=subprocess.PIPE, text=True) as process:
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            if line == "{\n":
                summary_lines = [line]
            elif summary_lines:
                summary_lines.append(line)
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)
    results_path = REPO_ROOT / json.loads("".join(summary_lines))["results_path"]
    if not results_path.is_file():
        raise FileNotFoundError(f"Expected results file not found: {results_path}")
    summary = summarize_results(
        results_path=results_path,
        benchmark_csv=benchmark_csv,
        output_dir=run_dir,
    )
    print(json.dumps(summary, indent=2))
    return summary


def add_common_summary_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--benchmark-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Prepare, run, and summarize one model.")
    run.add_argument("--source-csv", type=Path, default=DEFAULT_SOURCE_CSV)
    run.add_argument("--wsi-root", type=Path, default=DEFAULT_WSI_ROOT)
    run.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    run.add_argument("--run-name", required=True)
    run.add_argument("--model", default="Qwen/Qwen3.5-9B")
    run.add_argument("--retrieval-cache-dir", type=Path, required=True)
    run.add_argument("--retrieval-model", default="hf_hub:MahmoodLab/conch")
    run.add_argument("--retrieval-device", default="cpu")
    run.add_argument("--concurrency", type=int, default=1)
    run.add_argument("--max-steps", type=int, default=20)
    run.add_argument("--sample-per-tumor", type=int, default=None)
    run.add_argument("--sample-seed", type=int, default=42)
    run.add_argument("--max-items", type=int, default=None)
    run.add_argument(
        "--resume", action=argparse.BooleanOptionalAction, default=True
    )
    run.add_argument("--log-model-io", action="store_true")
    run.add_argument("--dry-run", action="store_true")

    summarize = sub.add_parser("summarize", help="Summarize an existing result.")
    add_common_summary_args(summarize)
    summarize.add_argument("--results-path", type=Path, required=True)

    compare = sub.add_parser(
        "compare", help="Compare seed-42 base, SFT, and SFT+GRPO results."
    )
    add_common_summary_args(compare)
    compare.add_argument("--base-results", type=Path, required=True)
    compare.add_argument("--sft-results", type=Path, required=True)
    compare.add_argument("--grpo-results", type=Path, required=True)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "run":
        run_evaluation(args)
    elif args.command == "summarize":
        summary = summarize_results(
            results_path=args.results_path,
            benchmark_csv=args.benchmark_csv,
            output_dir=args.output_dir,
        )
        print(json.dumps(summary, indent=2))
    else:
        summary = compare_results(
            benchmark_csv=args.benchmark_csv,
            base_results=args.base_results,
            sft_results=args.sft_results,
            grpo_results=args.grpo_results,
            output_dir=args.output_dir,
        )
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
