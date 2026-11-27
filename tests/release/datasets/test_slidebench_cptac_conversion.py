from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from stager.datasets.slidebench_cptac import (
    GIANT_EVAL_COLUMNS,
    case_prefix_for_slide,
    convert_slidebench_vqa_rows,
    write_slidebench_vqa_eval_csv,
)
from stager.eval.loader import BenchmarkItemLoader
from stager.eval.wsi_resolver import WSIPathResolver


def write_source_csv(path: Path) -> None:
    fieldnames = [
        "ID",
        "Slide",
        "Tumor",
        "Task",
        "Broad Category",
        "Narrow Category",
        "Question",
        "A",
        "B",
        "C",
        "D",
        "Answer",
        "Output",
    ]
    rows = [
        {
            "ID": "0",
            "Slide": "C3N-00432-22",
            "Tumor": "CM",
            "Question": "Which subtype is shown?",
            "A": "A type",
            "B": "B type",
            "C": "C type",
            "D": "D type",
            "Answer": "B",
            "Output": "D. D type",
        },
        {
            "ID": "1",
            "Slide": "C3N-00432-21",
            "Tumor": "CM",
            "Question": "Which other subtype is shown?",
            "A": "A type",
            "B": "B type",
            "C": "C type",
            "D": "D type",
            "Answer": "D",
            "Output": "A. A type",
        },
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_convert_slidebench_vqa_rows_uses_answer_not_output(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    wsi_root = tmp_path / "wsi"
    wsi_root.mkdir()
    write_source_csv(source)
    for slide in ("C3N-00432-22", "C3N-00432-21"):
        (wsi_root / f"{slide}.svs").write_bytes(b"svs")

    rows = convert_slidebench_vqa_rows(source, wsi_root=wsi_root)

    assert [row["benchmark_id"] for row in rows] == ["cptac_0", "cptac_1"]
    assert [row["answer"] for row in rows] == ["2", "4"]
    assert json.loads(rows[0]["options"]) == [
        "A type",
        "B type",
        "C type",
        "D type",
    ]
    assert rows[0]["case_prefix"] == rows[1]["case_prefix"] == "C3N-00432"
    assert case_prefix_for_slide("C3L-00081-21") == "C3L-00081"


def test_converted_csv_loads_as_slidebench_cptac_benchmark(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    wsi_root = tmp_path / "wsi"
    output = tmp_path / "eval.csv"
    wsi_root.mkdir()
    write_source_csv(source)
    for slide in ("C3N-00432-22", "C3N-00432-21"):
        (wsi_root / f"{slide}.svs").write_bytes(b"svs")

    write_slidebench_vqa_eval_csv(source, output, wsi_root=wsi_root)
    with output.open(newline="", encoding="utf-8") as f:
        assert csv.DictReader(f).fieldnames == list(GIANT_EVAL_COLUMNS)

    loader = BenchmarkItemLoader(
        csv_path=output,
        wsi_resolver=WSIPathResolver(wsi_root),
        benchmark_name="slidebench_cptac",
    )
    items = loader.load()

    assert len(items) == 2
    assert items[0].truth_label == 2
    assert items[0].options == ["A type", "B type", "C type", "D type"]
    assert "1. A type" in items[0].prompt


def test_conversion_fails_closed_on_missing_wsi(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    wsi_root = tmp_path / "wsi"
    wsi_root.mkdir()
    write_source_csv(source)

    with pytest.raises(FileNotFoundError, match="Missing 2 CPTAC WSI"):
        convert_slidebench_vqa_rows(source, wsi_root=wsi_root)
