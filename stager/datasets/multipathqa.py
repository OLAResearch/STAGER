"""Match MultiPathQA split entries to their original benchmark rows."""

from __future__ import annotations

import csv
from pathlib import Path


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def row_slide_id(row: dict[str, str]) -> str:
    if row.get("slide_id"):
        return row["slide_id"]
    image_path = row.get("image_path") or row.get("wsi_filename") or ""
    return Path(image_path).stem


def join_key(row: dict[str, str]) -> tuple[str, str, str, str, str]:
    question = row.get("question", row.get("prompt", ""))
    return (
        row["benchmark_name"],
        row_slide_id(row),
        question,
        row.get("options", ""),
        row.get("answer", ""),
    )


def raw_rows_by_join_key(multipathqa_csv: Path) -> dict[tuple[str, str, str, str, str], dict[str, str]]:
    rows_by_key: dict[tuple[str, str, str, str, str], dict[str, str]] = {}
    duplicates = set()
    for row in csv_rows(multipathqa_csv):
        key = join_key(row)
        if key in rows_by_key:
            duplicates.add(key)
        rows_by_key[key] = row
    if duplicates:
        examples = sorted(duplicates)[:3]
        raise ValueError(f"Raw MultiPathQA rows are not unique for join keys: {examples}")
    return rows_by_key


def manifest_items_by_benchmark_id(
    manifest: Path,
    multipathqa_csv: Path,
    *,
    trajectory_id_mode: str = "raw_benchmark_id",
) -> dict[tuple[str, str], dict[str, str]]:
    if trajectory_id_mode not in {"raw_benchmark_id", "manifest_case_id"}:
        raise ValueError(f"Unknown trajectory_id_mode: {trajectory_id_mode}")
    raw_by_key = raw_rows_by_join_key(multipathqa_csv)
    items: dict[tuple[str, str], dict[str, str]] = {}
    missing = []
    for row in csv_rows(manifest):
        if row.get("split") not in {"train", "val"}:
            continue
        key = join_key(row)
        raw_row = raw_by_key.get(key)
        if raw_row is None:
            missing.append(key)
            continue
        item = dict(row)
        item["benchmark_id"] = raw_row["benchmark_id"]
        item["raw_image_path"] = raw_row["image_path"]
        item["raw_file_id"] = raw_row.get("file_id", "")
        item["raw_prompt"] = raw_row.get("prompt", "")
        item["raw_answer"] = raw_row.get("answer", row.get("answer", ""))
        trajectory_id = (
            item["benchmark_id"]
            if trajectory_id_mode == "raw_benchmark_id"
            else item["case_id"]
        )
        key = (item["benchmark_name"], trajectory_id)
        if key in items:
            raise ValueError(
                f"Duplicate trajectory ID for {trajectory_id_mode}: {key}"
            )
        items[key] = item
    if missing:
        examples = missing[:3]
        raise ValueError(f"Could not join manifest rows to raw MultiPathQA rows: {examples}")
    return items
