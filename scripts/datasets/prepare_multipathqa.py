"""Rebuild the paper CSVs from the upstream MultiPathQA metadata and fixed IDs."""

import argparse
import csv
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SPLIT_IDS = REPO_ROOT / "data/multipathqa/paper_split_ids.csv"
SPLIT_COUNTS = {"train": 698, "eval": 236}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def benchmark_key(row: dict[str, str]) -> tuple[str, str]:
    return row["benchmark_name"], row["benchmark_id"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-csv", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    rows = read_csv(args.source_csv)
    split = read_csv(SPLIT_IDS)
    upstream = {benchmark_key(row): row for row in rows}
    expected_keys = {benchmark_key(row) for row in split}
    if len(rows) != len(upstream) or upstream.keys() != expected_keys:
        parser.error("source IDs do not match the paper split; use the pinned upstream revision")
    if Counter(row["split"] for row in split) != SPLIT_COUNTS:
        raise ValueError("Unexpected counts in the paper split")

    manifest = []
    for entry in split:
        row = upstream[benchmark_key(entry)]
        name = entry["benchmark_name"]
        # The paper's GTEx prompt removes trailing spaces from the upstream lines.
        if name == "gtex":
            row["prompt"] = "\n".join(line.rstrip(" ") for line in row["prompt"].split("\n"))
        slide_id = Path(row["image_path"]).stem
        filename = entry["wsi_filename"]
        if Path(filename).stem != slide_id:
            raise ValueError(f"Slide mismatch for {benchmark_key(entry)}")
        manifest.append(
            {
                "case_id": entry["case_id"],
                "benchmark_name": name,
                "source_dataset": "tcga" if name.startswith("tcga") else name,
                "split": entry["split"],
                "slide_id": slide_id,
                "wsi_filename": filename,
                "wsi_path": filename,
                "question": row["prompt"],
                "options": row["options"],
                "answer": row["answer"],
                "is_valid": row["is_valid"],
            }
        )

    evaluation = [
        {"protocol_id": f"{row['split']}:{row['benchmark_name']}:{row['case_id']}", **row}
        for row in manifest
        if row["split"] == "eval"
    ]
    output = args.output_dir
    if args.source_csv.resolve() == (output / "MultiPathQA.csv").resolve():
        parser.error("--output-dir must differ from the upstream CSV directory")
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "MultiPathQA.csv", rows)
    write_csv(output / "manifest_sft_split.csv", manifest)
    write_csv(output / "protocol_manifest_eval_236.csv", evaluation)


if __name__ == "__main__":
    main()
