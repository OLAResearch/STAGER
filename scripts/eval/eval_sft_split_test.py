#!/usr/bin/env python3
"""Run and summarize SFT split evaluation over all MultiPathQA subsets."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from stager.eval.metrics import accuracy, balanced_accuracy, bootstrap_metric


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = REPO_ROOT / "data/multipathqa/manifest_sft_split.csv"
DEFAULT_MULTIPATHQA_CSV = REPO_ROOT / "data/multipathqa/MultiPathQA.csv"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "runs/sft_split_test"
DEFAULT_WSI_ROOT = REPO_ROOT / "data/wsi"
SUBSETS = ("gtex", "panda", "tcga", "tcga_slidebench", "tcga_expert_vqa")
EVALUATION_LABELS = ("eval", "val", "test")
SPLIT_CHOICES = ("train", *EVALUATION_LABELS, "val_test", "all")
METRIC_BY_SUBSET = {
    "gtex": "balanced_accuracy",
    "panda": "balanced_accuracy",
    "tcga": "balanced_accuracy",
    "tcga_slidebench": "accuracy",
    "tcga_expert_vqa": "accuracy",
}
MULTIPATHQA_COLUMNS = [
    "benchmark_name",
    "benchmark_id",
    "image_path",
    "answer",
    "options",
    "image_exists",
    "patch_exists",
    "is_valid",
    "metric_type",
    "file_id",
    "prompt",
]
MISSING_LABEL_SENTINEL = -1
BOOTSTRAP_REPLICATES = 1000
BOOTSTRAP_SEED = 42


@dataclass(frozen=True)
class SubsetRun:
    subset: str
    csv_path: Path
    output_dir: Path
    command: list[str]


@dataclass(frozen=True)
class ExistingResultSpec:
    subset: str
    path: Path


def is_true(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"true", "1", "yes"}


def metric_type_for_subset(subset: str) -> str:
    try:
        return METRIC_BY_SUBSET[subset]
    except KeyError as e:
        raise ValueError(f"Unsupported subset: {subset}") from e


def to_multipathqa_row(row: dict[str, str]) -> dict[str, str]:
    subset = row["benchmark_name"]
    return {
        "benchmark_name": subset,
        "benchmark_id": row["case_id"],
        "image_path": row["wsi_filename"],
        "answer": row["answer"],
        "options": row["options"],
        "image_exists": "True",
        "patch_exists": "True",
        "is_valid": row["is_valid"],
        "metric_type": metric_type_for_subset(subset),
        "file_id": row.get("slide_id") or row.get("wsi_filename", ""),
        "prompt": row["question"],
    }


def load_split_rows(manifest_path: Path, split: str) -> dict[str, list[dict[str, str]]]:
    with manifest_path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    if split == "all":
        selected_splits = {"train", *EVALUATION_LABELS}
    elif split in {"eval", "val_test"}:
        selected_splits = set(EVALUATION_LABELS)
    else:
        selected_splits = {split}
    grouped = {subset: [] for subset in SUBSETS}
    for row in rows:
        subset = row.get("benchmark_name", "")
        if row.get("split") not in selected_splits or subset not in grouped:
            continue
        if not is_true(row.get("is_valid")):
            continue
        grouped[subset].append(row)
    return grouped



def load_paper_eval_ids() -> dict[str, set[str]]:
    ids_by_subset: dict[str, set[str]] = {subset: set() for subset in SUBSETS}
    path = REPO_ROOT / "data/multipathqa/paper_split_ids.csv"
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["split"] == "eval":
                ids_by_subset[row["benchmark_name"]].add(row["case_id"])
    return ids_by_subset


def check_case_coverage(
    subset: str, ids: list[str], expected: set[str], *, source: Path
) -> None:
    found = set(ids)
    if found != expected or len(ids) != len(found):
        raise ValueError(
            f"{subset}: case coverage mismatch in {source}; "
            f"missing={sorted(expected - found)[:10]}, "
            f"unexpected={sorted(found - expected)[:10]}, "
            f"duplicate rows={len(ids) - len(found)}"
        )


def original_id_key_from_manifest(row: dict[str, str]) -> tuple[str, str, str, str, str]:
    return (
        row["benchmark_name"],
        row["slide_id"],
        row["question"],
        row["options"],
        row["answer"],
    )


def original_id_key_from_multipathqa(row: dict[str, str]) -> tuple[str, str, str, str, str]:
    return (
        row["benchmark_name"],
        Path(row["image_path"]).stem,
        row["prompt"],
        row["options"],
        row["answer"],
    )


def load_original_benchmark_ids(
    multipathqa_csv: Path,
) -> dict[tuple[str, str, str, str, str], str]:
    mapping: dict[tuple[str, str, str, str, str], str] = {}
    duplicates: list[tuple[str, str, str, str, str]] = []
    with multipathqa_csv.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            subset = row.get("benchmark_name", "")
            if subset not in SUBSETS:
                continue
            key = original_id_key_from_multipathqa(row)
            benchmark_id = row.get("benchmark_id")
            if not benchmark_id:
                continue
            if key in mapping and mapping[key] != benchmark_id:
                duplicates.append(key)
            mapping[key] = benchmark_id
    if duplicates:
        examples = ", ".join(str(key[:2]) for key in duplicates[:5])
        raise ValueError(f"Ambiguous MultiPathQA row mapping; examples: {examples}")
    return mapping


def original_ids_by_subset_for_split(
    *,
    manifest_path: Path,
    multipathqa_csv: Path,
    split: str,
) -> tuple[dict[str, set[str]], list[dict[str, Any]]]:
    grouped = load_split_rows(manifest_path, split)
    if split in {"eval", "val_test"}:
        for subset, expected in load_paper_eval_ids().items():
            check_case_coverage(
                subset, [row["case_id"] for row in grouped[subset]], expected,
                source=manifest_path,
            )
    original_ids = load_original_benchmark_ids(multipathqa_csv)
    ids_by_subset: dict[str, set[str]] = {}
    manifest_summary: list[dict[str, Any]] = []
    missing: list[str] = []

    for subset in SUBSETS:
        ids: set[str] = set()
        rows = grouped[subset]
        for row in rows:
            key = original_id_key_from_manifest(row)
            original_id = original_ids.get(key)
            if original_id is None:
                missing.append(f"{subset}:{row.get('case_id', '<unknown>')}")
                continue
            if original_id in ids and split in {"eval", "val_test"}:
                raise ValueError(f"{subset}: repeated original ID {original_id} in {manifest_path}")
            ids.add(original_id)
        ids_by_subset[subset] = ids
        manifest_summary.append(
            {
                "subset": subset,
                "split": split,
                "n_rows": len(rows),
                "n_original_benchmark_ids": len(ids),
            }
        )

    if missing:
        examples = ", ".join(missing[:10])
        raise ValueError(
            f"Could not map manifest {split} rows back to original MultiPathQA "
            f"benchmark_id values; examples: {examples}"
        )
    return ids_by_subset, manifest_summary


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_command(args: argparse.Namespace, subset: str, csv_path: Path, output_dir: Path) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "stager.cli.main",
        "benchmark",
        subset,
        "--provider",
        args.provider,
        "--model",
        args.model,
        "--csv-path",
        str(csv_path),
        "--wsi-root",
        str(args.wsi_root),
        "--output-dir",
        str(output_dir),
        "--concurrency",
        str(args.concurrency),
        "--max-steps",
        str(args.max_steps),
        "--runs",
        str(args.runs),
        "--coord-mode",
        args.coord_mode,
        "--crop-mode",
        args.crop_mode,
        "--history-mode",
        args.history_mode,
        "--skip-missing",
        "-v",
        "--json",
    ]
    if args.max_items:
        cmd.extend(["--max-items", str(args.max_items)])
    if args.mode != "giant":
        cmd.extend(["--mode", args.mode])
    if args.mode == "giant_reasoning_only_fixed_evidence":
        cmd.extend(["--fixed-evidence-k", str(args.fixed_evidence_k)])
    if args.mode in {
        "giant_reasoning_only",
        "giant_reasoning_only_fixed_evidence",
    }:
        if args.retrieval_cache_dir is None:
            raise ValueError(
                "--retrieval-cache-dir is required for retrieval modes"
            )
        cmd.extend(
            [
                "--retrieval-cache-dir",
                str(args.retrieval_cache_dir),
                "--retrieval-encoder",
                args.retrieval_encoder,
                "--retrieval-device",
                args.plip_device,
            ]
        )
        if args.plip_model is not None:
            cmd.extend(["--retrieval-model", args.plip_model])
    if args.resume:
        cmd.append("--resume")
    else:
        cmd.append("--no-resume")
    if args.resume_existing_checkpoints:
        if not args.resume:
            raise ValueError("--resume-existing-checkpoints requires --resume")
        checkpoints = sorted((output_dir / "checkpoints").glob("*.checkpoint.json"))
        if len(checkpoints) > 1:
            raise ValueError(
                f"{subset}: expected at most one existing checkpoint, found "
                f"{len(checkpoints)} in {output_dir / 'checkpoints'}"
            )
        if checkpoints:
            checkpoint = json.loads(checkpoints[0].read_text(encoding="utf-8"))
            run_id = checkpoint.get("run_id")
            if run_id != checkpoints[0].name.removesuffix(".checkpoint.json"):
                raise ValueError(f"{subset}: checkpoint filename/run_id mismatch")
            cmd.extend(["--resume-run-id", run_id])
    if args.log_model_io:
        cmd.append("--log-model-io")
        if args.model_io_log_dir is not None:
            cmd.extend(["--model-io-log-dir", str(args.model_io_log_dir)])
    return cmd


def prepare_subset_runs(
    args: argparse.Namespace,
    run_dir: Path,
    *,
    paper_ids: dict[str, set[str]] | None = None,
) -> list[SubsetRun]:
    grouped = load_split_rows(args.manifest, args.split)
    if paper_ids is not None:
        for subset, expected in paper_ids.items():
            check_case_coverage(
                subset, [row["case_id"] for row in grouped[subset]], expected,
                source=args.manifest,
            )
    if args.item_ids:
        if args.sample_items is not None:
            raise SystemExit("--item-ids and --sample-items are mutually exclusive")
        wanted: set[tuple[str, str]] = set()
        for value in args.item_ids.split(","):
            try:
                subset, case_id = value.strip().split(":", 1)
            except ValueError as e:
                raise SystemExit(
                    f"Invalid --item-ids entry {value!r}; expected subset:item_id"
                ) from e
            if subset not in SUBSETS or not case_id:
                raise SystemExit(
                    f"Invalid --item-ids entry {value!r}; expected subset:item_id"
                )
            wanted.add((subset, case_id))
        available = {
            (row["benchmark_name"], row["case_id"])
            for subset in SUBSETS
            for row in grouped[subset]
        }
        missing = sorted(wanted - available)
        if missing:
            raise SystemExit(f"--item-ids entries not found in split: {missing}")
        grouped = {
            subset: [
                row
                for row in grouped[subset]
                if (row["benchmark_name"], row["case_id"]) in wanted
            ]
            for subset in SUBSETS
        }
    if args.sample_items is not None:
        eligible_rows = [row for subset in SUBSETS for row in grouped[subset]]
        if args.sample_items <= 0:
            raise SystemExit("--sample-items must be positive")
        if args.sample_items > len(eligible_rows):
            raise SystemExit(
                f"--sample-items={args.sample_items} exceeds the "
                f"{len(eligible_rows)} eligible split={args.split} rows"
            )
        sampled_row_ids = {
            (row["benchmark_name"], row["case_id"])
            for row in random.Random(args.sample_seed).sample(
                eligible_rows, args.sample_items
            )
        }
        grouped = {
            subset: [
                row for row in grouped[subset] if (row["benchmark_name"], row["case_id"]) in sampled_row_ids
            ]
            for subset in SUBSETS
        }
    existing_results = (
        existing_results_by_subset(args.rerun_failed_from_run_dir)
        if args.rerun_failed_from_run_dir is not None
        else None
    )
    rerun_ids = (
        failed_ids_by_subset(
            existing_results,
            kind=args.rerun_failed_kind,
            skip_item_ids=parse_item_id_set(args.rerun_skip_item_ids),
        )
        if existing_results is not None
        else None
    )
    inputs_dir = run_dir / "inputs"
    results_dir = run_dir / "results"
    subset_runs: list[SubsetRun] = []

    manifest_summary: list[dict[str, Any]] = []
    for subset in SUBSETS:
        rows = grouped[subset]
        if args.max_items_per_subset is not None:
            rows = rows[: args.max_items_per_subset]
        if not rows and (args.sample_items is not None or args.item_ids):
            continue
        if not rows:
            raise SystemExit(f"No split={args.split} rows found for subset {subset!r}")
        multipathqa_rows = [to_multipathqa_row(row) for row in rows]
        n_manifest_rows = len(multipathqa_rows)
        if rerun_ids is not None:
            wanted = rerun_ids[subset]
            available = {str(row["benchmark_id"]) for row in multipathqa_rows}
            missing = sorted(wanted - available)
            if missing:
                raise SystemExit(
                    f"{subset}: {len(missing)} failed existing result id(s) "
                    f"not found in split manifest; examples={missing[:10]}"
                )
            multipathqa_rows = [
                row for row in multipathqa_rows if str(row["benchmark_id"]) in wanted
            ]
            if not multipathqa_rows:
                manifest_summary.append(
                    {
                        "subset": subset,
                        "split": args.split,
                        "n_rows": len(rows),
                        "n_manifest_rows": n_manifest_rows,
                        "n_rerun_rows": 0,
                        "csv_path": None,
                    }
                )
                continue
        csv_path = inputs_dir / f"{subset}_split_{args.split}.csv"
        output_dir = results_dir / subset
        write_csv(csv_path, multipathqa_rows, MULTIPATHQA_COLUMNS)
        command = build_command(args, subset, csv_path, output_dir)
        subset_runs.append(
            SubsetRun(
                subset=subset,
                csv_path=csv_path,
                output_dir=output_dir,
                command=command,
            )
        )
        manifest_summary.append(
            {
                "subset": subset,
                "split": args.split,
                "n_rows": len(rows),
                "n_manifest_rows": n_manifest_rows,
                "n_rerun_rows": len(multipathqa_rows)
                if rerun_ids is not None
                else None,
                "csv_path": str(csv_path),
            }
        )

    (run_dir / "manifest_summary.json").write_text(
        json.dumps(manifest_summary, indent=2), encoding="utf-8"
    )
    return subset_runs


def find_results_path(output_dir: Path, subset: str) -> Path:
    if output_dir.is_file():
        return output_dir
    candidates = sorted(output_dir.glob(f"{subset}_*_results.json"))
    if not candidates:
        candidates = sorted(output_dir.glob("*_results.json"))
    if not candidates:
        raise FileNotFoundError(f"No results JSON found in {output_dir}")
    if len(candidates) > 1:
        candidates.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return candidates[0]


def is_non_rerunnable_wsi_error(error: str) -> bool:
    return "Failed to open WSI" in error or "Unsupported or missing image file" in error


def parse_item_id_set(value: str | None) -> set[str]:
    if not value:
        return set()
    return {item.strip() for item in value.split(",") if item.strip()}


def should_rerun_result(row: dict[str, Any], kind: str = "all") -> bool:
    error = str(row.get("error") or "")
    prediction = row.get("prediction")
    if not error:
        return False
    if is_non_rerunnable_wsi_error(error):
        return False
    is_api_failure = "Qwen API call failed" in error or "Circuit breaker is open" in error
    if kind == "api":
        return is_api_failure
    if is_api_failure:
        return True
    if prediction == "":
        return True
    if "Failed to parse fallback StepResponse" in error:
        text = str(prediction or "")
        return (
            text.startswith("Reasoning:")
            or "Action:" in text
            or "width=0" in text
            or "height=0" in text
        )
    return False


def existing_results_by_subset(
    run_dir: Path,
) -> dict[str, tuple[Path, dict[str, Any]]]:
    results: dict[str, tuple[Path, dict[str, Any]]] = {}
    for subset in SUBSETS:
        subset_dir = run_dir / "results" / subset
        result_path = find_results_path(subset_dir, subset)
        results[subset] = (
            result_path,
            json.loads(result_path.read_text(encoding="utf-8")),
        )
    return results


def failed_ids_by_subset(
    existing_results: dict[str, tuple[Path, dict[str, Any]]],
    *,
    kind: str = "all",
    skip_item_ids: set[str] | None = None,
) -> dict[str, set[str]]:
    failed: dict[str, set[str]] = {}
    skip_item_ids = skip_item_ids or set()
    for subset, (_, data) in existing_results.items():
        failed[subset] = {
            str(row.get("item_id"))
            for row in data.get("results", [])
            if should_rerun_result(row, kind=kind)
            and str(row.get("item_id")) not in skip_item_ids
        }
    return failed


def merge_rerun_results(
    *,
    args: argparse.Namespace,
    run_dir: Path,
    subset_runs: list[SubsetRun],
    paper_ids: dict[str, set[str]] | None = None,
) -> dict[str, Any]:
    if args.rerun_failed_from_run_dir is None:
        raise ValueError("rerun_failed_from_run_dir is required")

    existing_results = existing_results_by_subset(args.rerun_failed_from_run_dir)
    run_by_subset = {item.subset: item for item in subset_runs}
    final_results_dir = run_dir / "results"
    final_results_dir.mkdir(parents=True, exist_ok=True)

    subset_summaries: list[dict[str, Any]] = []
    rerun_summary: list[dict[str, Any]] = []
    for subset in SUBSETS:
        old_result_path, old_data = existing_results[subset]
        old_rows = list(old_data.get("results") or [])
        if paper_ids is not None:
            check_case_coverage(
                subset, [str(row.get("item_id")) for row in old_rows], paper_ids[subset],
                source=old_result_path,
            )
        rerun_rows: list[dict[str, Any]] = []
        rerun_item = run_by_subset.get(subset)
        template: dict[str, Any] | None = None

        if rerun_item is not None:
            rerun_result_path = find_results_path(rerun_item.output_dir, subset)
            template = json.loads(rerun_result_path.read_text(encoding="utf-8"))
            rerun_rows = list(template.get("results") or [])

        skip_item_ids = parse_item_id_set(args.rerun_skip_item_ids)
        expected_rerun_ids = {
            str(row.get("item_id"))
            for row in old_rows
            if should_rerun_result(row, kind=args.rerun_failed_kind)
            and str(row.get("item_id")) not in skip_item_ids
        }
        found_rerun_ids = {str(row.get("item_id")) for row in rerun_rows}
        missing = sorted(expected_rerun_ids - found_rerun_ids)
        extra = sorted(found_rerun_ids - expected_rerun_ids)
        if missing or extra:
            raise RuntimeError(
                f"{subset}: rerun ids mismatch; "
                f"missing={missing[:10]} extra={extra[:10]}"
            )

        replacements = {str(row.get("item_id")): row for row in rerun_rows}
        merged_rows = [
            replacements.get(str(row.get("item_id")), row) for row in old_rows
        ]
        merged_data = dict(template or old_data)
        merged_data["run_id"] = f"{subset}_{run_dir.name}"
        merged_data["results"] = merged_rows
        merged_data["rerun_failed_from_run_dir"] = str(args.rerun_failed_from_run_dir)
        merged_data["rerun_replaced_item_ids"] = sorted(replacements)

        subset_dir = final_results_dir / subset
        subset_dir.mkdir(parents=True, exist_ok=True)
        final_path = subset_dir / f"{subset}_{run_dir.name}_results.json"
        merged_summary = score_subset_rows(
            rows=merged_rows,
            subset=subset,
            results_path=final_path,
            split=args.split,
        )
        merged_data["metrics"] = {
            "metric_type": merged_summary["metric_type"],
            "score": merged_summary["score"],
            "pooled_accuracy": merged_summary["pooled_accuracy"],
            "n_total": merged_summary["n_total"],
            "n_correct": merged_summary["n_correct"],
            "n_errors": merged_summary["n_errors"],
            "n_extraction_failures": merged_summary["n_extraction_failures"],
        }
        final_path.write_text(json.dumps(merged_data, indent=2), encoding="utf-8")
        subset_summaries.append(merged_summary)
        rerun_summary.append(
            {
                "subset": subset,
                "existing_results_path": str(old_result_path),
                "n_existing_rows": len(old_rows),
                "n_rerun_rows": len(rerun_rows),
                "rerun_item_ids": sorted(replacements),
            }
        )

    (run_dir / "rerun_failed_summary.json").write_text(
        json.dumps(rerun_summary, indent=2), encoding="utf-8"
    )
    return write_summary(run_dir, subset_summaries, split=args.split)


def score_subset_rows(
    *,
    rows: list[dict[str, Any]],
    subset: str,
    results_path: Path,
    split: str | None = None,
) -> dict[str, Any]:
    if not rows:
        raise ValueError(f"No per-item results in {results_path}")

    predictions: list[int] = []
    truths: list[int] = []
    n_correct = 0
    n_errors = 0
    n_extraction_failures = 0
    for item in rows:
        truth = int(item["truth_label"])
        if item.get("error") is not None:
            pred = MISSING_LABEL_SENTINEL
            n_errors += 1
        elif item.get("predicted_label") is None:
            pred = MISSING_LABEL_SENTINEL
            n_extraction_failures += 1
        else:
            pred = int(item["predicted_label"])
        predictions.append(pred)
        truths.append(truth)
        if pred == truth:
            n_correct += 1

    metric_type = metric_type_for_subset(subset)
    metric_fn = balanced_accuracy if metric_type == "balanced_accuracy" else accuracy
    score = metric_fn(predictions, truths)
    pooled = accuracy(predictions, truths)
    bootstrap = bootstrap_metric(
        predictions,
        truths,
        metric_fn,
        n_replicates=BOOTSTRAP_REPLICATES,
        seed=BOOTSTRAP_SEED,
    )
    summary = {
        "subset": subset,
        "metric_type": metric_type,
        "score": score,
        "pooled_accuracy": pooled,
        "n_total": len(rows),
        "n_correct": n_correct,
        "n_errors": n_errors,
        "n_extraction_failures": n_extraction_failures,
        "bootstrap_mean": bootstrap.mean,
        "bootstrap_std": bootstrap.std,
        "bootstrap_ci_lower": bootstrap.ci_lower,
        "bootstrap_ci_upper": bootstrap.ci_upper,
        "bootstrap_n_replicates": bootstrap.n_replicates,
        "results_path": str(results_path),
        "_predictions": predictions,
        "_truths": truths,
    }
    if split is not None:
        summary["split"] = split
    return summary


def score_subset(results_path: Path, subset: str) -> dict[str, Any]:
    data = json.loads(results_path.read_text(encoding="utf-8"))
    rows = data.get("results") or []
    return score_subset_rows(rows=rows, subset=subset, results_path=results_path)


def bootstrap_mixed_metrics(
    subset_summaries: list[dict[str, Any]],
) -> dict[str, Any]:
    """Bootstrap mixed metrics while preserving each subset's sample count."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    total = sum(item["n_total"] for item in subset_summaries)
    samples: dict[str, list[float]] = {
        "mixed_macro_score": [],
        "pooled_accuracy": [],
        "n_correct": [],
    }
    for _ in range(BOOTSTRAP_REPLICATES):
        subset_scores: list[float] = []
        correct = 0
        for item in subset_summaries:
            predictions = item["_predictions"]
            truths = item["_truths"]
            indices = rng.choice(len(truths), size=len(truths), replace=True)
            sampled_predictions = [predictions[index] for index in indices]
            sampled_truths = [truths[index] for index in indices]
            correct += sum(
                pred == truth
                for pred, truth in zip(sampled_predictions, sampled_truths, strict=True)
            )
            metric_fn = (
                balanced_accuracy
                if item["metric_type"] == "balanced_accuracy"
                else accuracy
            )
            subset_scores.append(metric_fn(sampled_predictions, sampled_truths))

        samples["mixed_macro_score"].append(
            sum(subset_scores) / len(subset_scores)
        )
        samples["pooled_accuracy"].append(correct / total)
        samples["n_correct"].append(float(correct))

    metrics: dict[str, Any] = {
        "method": "stratified_by_subset",
        "n_replicates": BOOTSTRAP_REPLICATES,
        "seed": BOOTSTRAP_SEED,
    }
    for name, values in samples.items():
        values_array = np.asarray(values, dtype=float)
        metrics[name] = {
            "mean": float(np.mean(values_array)),
            "std": float(np.std(values_array, ddof=1)),
            "ci_lower": float(np.percentile(values_array, 2.5)),
            "ci_upper": float(np.percentile(values_array, 97.5)),
        }
    return metrics


def write_summary(
    run_dir: Path,
    subset_summaries: list[dict[str, Any]],
    *,
    split: str,
) -> dict[str, Any]:
    mixed_macro_score = sum(item["score"] for item in subset_summaries) / len(
        subset_summaries
    )
    total = sum(item["n_total"] for item in subset_summaries)
    correct = sum(item["n_correct"] for item in subset_summaries)
    pooled_accuracy = correct / total
    bootstrap = bootstrap_mixed_metrics(subset_summaries)
    public_subset_summaries = [
        {key: value for key, value in item.items() if not key.startswith("_")}
        for item in subset_summaries
    ]
    summary = {
        "split": split,
        "mixed_macro_score": mixed_macro_score,
        "pooled_accuracy": pooled_accuracy,
        "n_total": total,
        "n_correct": correct,
        "bootstrap": bootstrap,
        "per_subset": public_subset_summaries,
    }
    summary_json_path = run_dir / f"mixed_{split}_summary.json"
    summary_csv_path = run_dir / f"mixed_{split}_summary.csv"
    summary_json_path.write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    with summary_csv_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "subset",
            "metric_type",
            "split",
            "score",
            "pooled_accuracy",
            "n_total",
            "n_correct",
            "n_errors",
            "n_extraction_failures",
            "bootstrap_mean",
            "bootstrap_std",
            "bootstrap_ci_lower",
            "bootstrap_ci_upper",
            "bootstrap_n_replicates",
            "results_path",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(public_subset_summaries)
        writer.writerow(
            {
                "subset": "MIXED",
                "metric_type": "macro_official",
                "split": split,
                "score": mixed_macro_score,
                "pooled_accuracy": pooled_accuracy,
                "n_total": total,
                "n_correct": correct,
                "n_errors": sum(item["n_errors"] for item in subset_summaries),
                "n_extraction_failures": sum(
                    item["n_extraction_failures"] for item in subset_summaries
                ),
                "results_path": str(summary_json_path),
            }
        )
    return summary


def qwen_env_for_subset(subset: str, model: str) -> dict[str, str]:
    # Preserve the paper evaluation settings for each supported model.
    # Preserve the paper's InternVL and Qwen 8B Instruct decoding settings.
    override = os.environ.get("QWEN_STRUCTURED_OUTPUT_OVERRIDE", "").strip().lower()
    if override:
        if override not in {"true", "false"}:
            raise ValueError(
                "QWEN_STRUCTURED_OUTPUT_OVERRIDE must be 'true' or 'false'"
            )
        structured_output = override == "true"
    else:
        structured_output = model != "OpenGVLab/InternVL3-38B"
        if model == "Qwen3-VL-8B-Instruct":
            structured_output = subset not in {"tcga", "gtex"}
    if not structured_output:
        return {
            "QWEN_USE_RESPONSE_FORMAT": "false",
            "QWEN_USE_GUIDED_JSON": "false",
        }
    return {
        "QWEN_USE_RESPONSE_FORMAT": "true",
        "QWEN_USE_GUIDED_JSON": "true",
    }


def run_command(
    command: list[str], *, subset: str, model: str, provider: str
) -> None:
    env = os.environ.copy()
    print("Running:", " ".join(command), flush=True)
    if provider == "qwen":
        env.update(qwen_env_for_subset(subset, model))
        print(
            "Qwen client config:",
            f"QWEN_USE_RESPONSE_FORMAT={env['QWEN_USE_RESPONSE_FORMAT']}",
            f"QWEN_USE_GUIDED_JSON={env['QWEN_USE_GUIDED_JSON']}",
            flush=True,
        )
    subprocess.run(command, check=True, env=env)



def parse_existing_result_specs(specs: list[str]) -> dict[str, Path]:
    parsed: dict[str, Path] = {}
    for spec in specs:
        if "=" not in spec:
            raise SystemExit(
                f"Invalid --existing-result {spec!r}; expected subset=/path"
            )
        subset, path_text = spec.split("=", 1)
        subset = subset.strip()
        if subset not in SUBSETS:
            raise SystemExit(
                f"Invalid existing-result subset {subset!r}; expected one of {SUBSETS}"
            )
        if subset in parsed:
            raise SystemExit(f"Duplicate --existing-result for subset {subset!r}")
        parsed[subset] = Path(path_text).expanduser()

    missing = [subset for subset in SUBSETS if subset not in parsed]
    if missing:
        raise SystemExit(
            "Missing --existing-result entries for subsets: " + ", ".join(missing)
        )
    return parsed


def summarize_existing_results(args: argparse.Namespace, run_dir: Path) -> dict[str, Any]:
    existing_specs = parse_existing_result_specs(args.existing_result)
    ids_by_subset, manifest_summary = original_ids_by_subset_for_split(
        manifest_path=args.manifest,
        multipathqa_csv=args.multipathqa_csv,
        split=args.split,
    )
    (run_dir / "manifest_summary.json").write_text(
        json.dumps(manifest_summary, indent=2), encoding="utf-8"
    )

    subset_summaries: list[dict[str, Any]] = []
    existing_summary: list[dict[str, Any]] = []
    for subset in SUBSETS:
        input_path = existing_specs[subset]
        results_path = find_results_path(input_path, subset)
        data = json.loads(results_path.read_text(encoding="utf-8"))
        all_rows = data.get("results") or []
        split_ids = ids_by_subset[subset]
        filtered_rows = [
            row for row in all_rows if str(row.get("item_id")) in split_ids
        ]
        found_ids = {str(row.get("item_id")) for row in filtered_rows}
        missing_ids = sorted(split_ids - found_ids)
        if args.split in {"eval", "val_test"}:
            check_case_coverage(
                subset, [str(row.get("item_id")) for row in filtered_rows], split_ids,
                source=results_path,
            )
        elif missing_ids:
            raise ValueError(
                f"{subset}: missing {len(missing_ids)} split-{args.split} item(s) in "
                f"{results_path}; examples: {missing_ids[:10]}"
            )
        subset_summaries.append(
            score_subset_rows(
                rows=filtered_rows,
                subset=subset,
                results_path=results_path,
                split=args.split,
            )
        )
        existing_summary.append(
            {
                "subset": subset,
                "input_path": str(input_path),
                "results_path": str(results_path),
                "n_original_results": len(all_rows),
                "split": args.split,
                "n_manifest_split_ids": len(split_ids),
                "n_filtered_results": len(filtered_rows),
            }
        )

    (run_dir / "existing_results_summary.json").write_text(
        json.dumps(existing_summary, indent=2), encoding="utf-8"
    )
    return write_summary(run_dir, subset_summaries, split=args.split)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run split eval over all five MultiPathQA subsets."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--multipathqa-csv", type=Path, default=DEFAULT_MULTIPATHQA_CSV)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--wsi-root", type=Path, default=DEFAULT_WSI_ROOT)
    parser.add_argument("--provider", choices=("qwen", "gemini"), default="qwen")
    parser.add_argument("--model", required=True, help="Model name.")
    parser.add_argument(
        "--split", choices=SPLIT_CHOICES, default="eval", metavar="{train,eval,all}"
    )
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--coord-mode", default="center_ratio")
    parser.add_argument("--crop-mode", default="flex_pixel")
    parser.add_argument("--history-mode", default="full")
    parser.add_argument(
        "--mode",
        metavar="MODE",
        help=(
            "Paper modes include giant_reasoning_only (semantic retrieval), "
            "giant_reasoning_only_fixed_evidence (fixed evidence), "
            "giant (coordinate cropping), and thumbnail (single overview)."
        ),
        choices=(
            "giant",
            "giant_reasoning_only",
            "giant_reasoning_only_fixed_evidence",
            "thumbnail",
        ),
        default="giant",
    )
    parser.add_argument("--fixed-evidence-k", type=int, default=5)
    parser.add_argument("--retrieval-cache-dir", type=Path, default=None)
    parser.add_argument(
        "--retrieval-encoder", choices=("plip", "conch"), default="plip"
    )
    parser.add_argument("--retrieval-model", "--plip-model", dest="plip_model")
    parser.add_argument(
        "--retrieval-device", "--plip-device", dest="plip_device", default="cpu"
    )
    parser.add_argument("--max-items", type=int, default=0)
    parser.add_argument("--max-items-per-subset", type=int, default=None)
    parser.add_argument(
        "--item-ids",
        default="",
        help="Comma-separated subset:item_id entries to evaluate.",
    )
    parser.add_argument(
        "--sample-items",
        type=int,
        default=None,
        help="Randomly sample this many rows across the selected split.",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=42,
        help="Seed used by --sample-items (default: 42).",
    )
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--resume-existing-checkpoints",
        action="store_true",
        help="Resume timestamped checkpoint IDs already in each subset output directory.",
    )
    parser.add_argument(
        "--sft-generic-crop-fallback",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Allow Qwen SFT eval to recover text crop(...) outputs across all "
            "subsets without changing ordinary benchmark defaults."
        ),
    )
    parser.add_argument("--log-model-io", action="store_true")
    parser.add_argument("--model-io-log-dir", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--summarize-existing-results",
        action="store_true",
        help="Only summarize existing benchmark results on the selected manifest split.",
    )
    parser.add_argument(
        "--rerun-failed-from-run-dir",
        type=Path,
        default=None,
        help=(
            "Only rerun infra/parse failed rows from an existing split eval run, "
            "then replace those rows and rescore the full run."
        ),
    )
    parser.add_argument(
        "--rerun-failed-kind",
        choices=["all", "api"],
        default="all",
        help=(
            "Filter rerun-failed rows. 'all' keeps the default infra/parse "
            "behavior; 'api' reruns only Qwen API/circuit-breaker failures."
        ),
    )
    parser.add_argument(
        "--rerun-skip-item-ids",
        default="",
        help="Comma-separated item_id values to intentionally skip in rerun-failed mode.",
    )
    parser.add_argument(
        "--existing-result",
        action="append",
        default=[],
        help="Existing result as subset=/path/to/result_dir_or_json.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_name = args.run_name or datetime.now().strftime(f"sft_split_{args.split}_%Y%m%d_%H%M%S")
    run_dir = (args.output_root / run_name).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    os.environ["QWEN_SFT_ALLOW_GENERIC_CROP_FALLBACK"] = (
        "1" if args.sft_generic_crop_fallback else "0"
    )

    if args.summarize_existing_results:
        summary = summarize_existing_results(args, run_dir)
        print(json.dumps(summary, indent=2))
        return

    full_paper_eval = (
        args.split in {"eval", "val_test"}
        and not args.max_items
        and args.max_items_per_subset is None
        and args.sample_items is None
        and not args.item_ids
    )
    paper_ids = load_paper_eval_ids() if full_paper_eval else None
    subset_runs = prepare_subset_runs(args, run_dir, paper_ids=paper_ids)
    commands_path = run_dir / "commands.json"
    commands_path.write_text(
        json.dumps(
            [
                {
                    "subset": item.subset,
                    "csv_path": str(item.csv_path),
                    "output_dir": str(item.output_dir),
                    "command": item.command,
                }
                for item in subset_runs
            ],
            indent=2,
        ),
        encoding="utf-8",
    )

    if args.dry_run:
        print(f"Dry run prepared inputs under: {run_dir}")
        print(f"Commands written to: {commands_path}")
        return

    for item in subset_runs:
        run_command(
            item.command,
            subset=item.subset,
            model=args.model,
            provider=args.provider,
        )

    if args.rerun_failed_from_run_dir is not None:
        summary = merge_rerun_results(
            args=args,
            run_dir=run_dir,
            subset_runs=subset_runs,
            paper_ids=paper_ids,
        )
        print(json.dumps(summary, indent=2))
        return

    subset_summaries = []
    for item in subset_runs:
        results_path = find_results_path(item.output_dir, item.subset)
        rows = json.loads(results_path.read_text(encoding="utf-8")).get("results") or []
        if paper_ids is not None:
            check_case_coverage(
                item.subset, [str(row.get("item_id")) for row in rows], paper_ids[item.subset],
                source=results_path,
            )
        subset_summaries.append(
            score_subset_rows(
                rows=rows,
                subset=item.subset,
                results_path=results_path,
                split=args.split,
            )
        )
    summary = write_summary(run_dir, subset_summaries, split=args.split)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
