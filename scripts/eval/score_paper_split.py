"""Score the 236-question MultiPathQA evaluation set using the paper case IDs."""

import argparse
import json
from pathlib import Path

from eval_sft_split_test import (
    DEFAULT_MANIFEST,
    SUBSETS,
    load_split_rows,
    score_subset_rows,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run_dirs",
        type=Path,
        nargs="+",
        help="One or more evaluation runs for the same policy, covering all 236 cases.",
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()

    expected = load_split_rows(args.manifest, "eval")
    scores = {}
    correct = 0
    total = 0
    for subset in SUBSETS:
        rows = []
        for run_dir in args.run_dirs:
            directory = run_dir / "results" / subset
            files = list(directory.glob("*_results.json"))
            if len(files) != 1:
                parser.error(f"{directory}: expected one result JSON, found {len(files)}")
            rows.extend(json.loads(files[0].read_text())["results"])

        ids = [str(row["item_id"]) for row in rows]
        expected_ids = {row["case_id"] for row in expected[subset]}
        if len(ids) != len(set(ids)) or set(ids) != expected_ids:
            parser.error(
                f"{subset}: duplicate IDs or incomplete match to the evaluation manifest"
            )
        result = score_subset_rows(rows=rows, subset=subset, results_path=args.run_dirs[0])
        scores[subset] = result["score"]
        correct += result["n_correct"]
        total += result["n_total"]

    summary = {
        "n_total": total,
        "n_correct": correct,
        "mixed_macro_score": sum(scores.values()) / len(scores),
        "pooled_accuracy": correct / total,
        "subset_scores": scores,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
