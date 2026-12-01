from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from scripts.eval import eval_sft_split_test as split_eval
from scripts.eval.eval_sft_split_test import (
    load_split_rows,
    qwen_env_for_subset,
    score_subset_rows,
    write_summary,
)


@pytest.mark.parametrize("labels", [("eval", "eval"), ("val", "test")])
def test_load_split_rows_combined_selectors(tmp_path: Path, labels: tuple[str, str]) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "benchmark_name,split,is_valid,case_id\n"
        "gtex,train,True,train-1\n"
        f"gtex,{labels[0]},True,eval-1\n"
        f"gtex,{labels[1]},True,eval-2\n"
        f"gtex,{labels[1]},False,invalid-1\n",
        encoding="utf-8",
    )

    grouped = load_split_rows(manifest, "all")

    assert [row["case_id"] for row in grouped["gtex"]] == [
        "train-1",
        "eval-1",
        "eval-2",
    ]
    assert all(not rows for subset, rows in grouped.items() if subset != "gtex")
    assert [
        row["case_id"] for row in load_split_rows(manifest, "train")["gtex"]
    ] == ["train-1"]
    for selector in ("eval", "val_test"):
        assert [row["case_id"] for row in load_split_rows(manifest, selector)["gtex"]] == [
            "eval-1",
            "eval-2",
        ]


def test_qwen_structured_output_override_preserves_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("QWEN_STRUCTURED_OUTPUT_OVERRIDE", raising=False)
    assert qwen_env_for_subset("gtex", "OpenGVLab/InternVL3-38B") == {
        "QWEN_USE_RESPONSE_FORMAT": "false",
        "QWEN_USE_GUIDED_JSON": "false",
    }

    monkeypatch.setenv("QWEN_STRUCTURED_OUTPUT_OVERRIDE", "true")
    assert qwen_env_for_subset("gtex", "OpenGVLab/InternVL3-38B") == {
        "QWEN_USE_RESPONSE_FORMAT": "true",
        "QWEN_USE_GUIDED_JSON": "true",
    }


def test_mixed_summary_contains_deterministic_bootstrap(tmp_path: Path) -> None:
    subset_specs = {
        "gtex": ([0, 1, 1], [0, 1, 2]),
        "panda": ([0, 1, 0], [0, 1, 1]),
        "tcga": ([0, 0, 1], [0, 1, 1]),
        "tcga_slidebench": ([0, 1, 1], [0, 0, 1]),
        "tcga_expert_vqa": ([0, 1, 0], [0, 1, 1]),
    }
    subset_summaries = []
    for subset, (predictions, truths) in subset_specs.items():
        rows = [
            {"predicted_label": pred, "truth_label": truth, "error": None}
            for pred, truth in zip(predictions, truths, strict=True)
        ]
        subset_summaries.append(
            score_subset_rows(
                rows=rows,
                subset=subset,
                results_path=tmp_path / f"{subset}.json",
                split="val",
            )
        )

    (tmp_path / "first").mkdir()
    (tmp_path / "second").mkdir()
    first = write_summary(tmp_path / "first", subset_summaries, split="val")
    second = write_summary(tmp_path / "second", subset_summaries, split="val")

    assert first["bootstrap"] == second["bootstrap"]
    assert first["bootstrap"]["method"] == "stratified_by_subset"
    assert first["bootstrap"]["n_replicates"] == 1000
    assert first["bootstrap"]["seed"] == 42
    assert first["bootstrap"]["n_correct"]["mean"] == pytest.approx(
        first["bootstrap"]["pooled_accuracy"]["mean"] * first["n_total"]
    )
    assert all("bootstrap_std" in item for item in first["per_subset"])

    saved = json.loads((tmp_path / "first" / "mixed_val_summary.json").read_text())
    assert saved["mixed_macro_score"] == first["mixed_macro_score"]
    assert saved["pooled_accuracy"] == first["pooled_accuracy"]
    assert not any(
        key.startswith("_") for item in saved["per_subset"] for key in item
    )


@pytest.mark.parametrize("change", ["missing", "duplicate", "unexpected", "recorded_failure"])
def test_full_eval_summary_requires_fixed_case_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str,
) -> None:
    subset_runs = []
    for subset, ids in split_eval.load_paper_eval_ids().items():
        output_dir = tmp_path / "outputs" / subset
        output_dir.mkdir(parents=True)
        rows = [
            {"item_id": case_id, "truth_label": 1, "error": "WSI read failure"}
            for case_id in sorted(ids)
        ]
        if subset == "gtex":
            if change == "missing":
                rows.pop()
            elif change == "duplicate":
                rows[-1] = rows[0]
            elif change == "unexpected":
                rows[-1]["item_id"] = "unexpected"
        (output_dir / f"{subset}_test_results.json").write_text(json.dumps({"results": rows}))
        subset_runs.append(split_eval.SubsetRun(subset, tmp_path / "unused.csv", output_dir, []))

    monkeypatch.setattr(split_eval, "prepare_subset_runs", lambda *args, **kwargs: subset_runs)
    monkeypatch.setattr(split_eval, "run_command", lambda *args, **kwargs: None)
    monkeypatch.setenv("QWEN_SFT_ALLOW_GENERIC_CROP_FALLBACK", "0")
    monkeypatch.setattr(sys, "argv", [
        "eval_sft_split_test", "--model", "dummy", "--split", "eval",
        "--output-root", str(tmp_path), "--run-name", "eval",
    ])
    summary_path = tmp_path / "eval/mixed_eval_summary.json"

    if change == "recorded_failure":
        split_eval.main()
        summary = json.loads(summary_path.read_text())
        assert summary["n_total"] == 236
        assert summary["n_correct"] == 0
    else:
        with pytest.raises(ValueError, match="gtex: case coverage mismatch"):
            split_eval.main()
        assert not summary_path.exists()
