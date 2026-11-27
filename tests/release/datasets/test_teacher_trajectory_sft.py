import base64
import json
from pathlib import Path

from stager.datasets.trajectories.teacher_trajectory_sft import (
    prepare_teacher_trajectory_dataset,
)


IMAGE_BASE64 = base64.b64encode(
    base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8"
        "/x8AAwMCAO+/p9sAAAAASUVORK5CYII="
    )
).decode("ascii")


def _write_teacher_run(tmp_path: Path) -> Path:
    result_root = tmp_path / "teacher_run" / "results" / "gtex"
    trajectories = result_root / "trajectories"
    trajectories.mkdir(parents=True)
    rows = []
    for case_id, answer in (("train_case", "1"), ("val_case", "2")):
        trajectory = {
            "wsi_path": f"/wsi/{case_id}.svs",
            "question": "Question?\n1. A\n2. B",
            "retrieval_question": "Question?",
            "slide_width": 1000,
            "slide_height": 800,
            "thumbnail_base64": IMAGE_BASE64,
            "final_answer": answer,
            "turns": [
                {
                    "step_index": 0,
                    "image_base64": IMAGE_BASE64,
                    "response": {
                        "reasoning": f"Retrieve for {case_id}.",
                        "evidence_need": "Representative morphology",
                        "action": {"action_type": "retrieve"},
                    },
                    "region": {"x": 10, "y": 20, "width": 100, "height": 100},
                },
                {
                    "step_index": 1,
                    "image_base64": IMAGE_BASE64,
                    "response": {
                        "reasoning": f"Answer {answer}.",
                        "action": {"action_type": "answer", "answer_text": answer},
                    },
                    "region": {"x": 10, "y": 20, "width": 100, "height": 100},
                },
            ],
        }
        (trajectories / f"{case_id}_run0.json").write_text(
            json.dumps(trajectory), encoding="utf-8"
        )
        rows.append(
            {
                "item_id": case_id,
                "prediction": answer,
                "predicted_label": int(answer),
                "truth_label": 1,
                "correct": answer == "1",
                "error": None,
            }
        )
    (result_root / "gtex_results.json").write_text(
        json.dumps(
            {
                "benchmark_name": "gtex",
                "model_name": "Qwen/Qwen3.5-35B-A3B",
                "config": {"max_steps": 20},
                "results": rows,
            }
        ),
        encoding="utf-8",
    )
    return tmp_path / "teacher_run"


def _write_reference_dataset(tmp_path: Path) -> Path:
    root = tmp_path / "reference"
    root.mkdir()
    for split, case_id in (("train", "train_case"), ("val", "val_case")):
        path = root / f"student_state_teacher_sft_{split}.jsonl"
        path.write_text(
            json.dumps(
                {
                    "id": case_id,
                    "metadata": {
                        "benchmark_name": "gtex",
                        "case_id": case_id,
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )
    return root


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def test_prepare_uses_all_no_error_teacher_trajectories_with_grouped_split(
    tmp_path: Path,
) -> None:
    output = tmp_path / "output"
    summary = prepare_teacher_trajectory_dataset(
        _write_teacher_run(tmp_path) / "results",
        output_dir=output,
    )

    train = _read_jsonl(output / "teacher_trajectory_sft_train.jsonl")
    val = _read_jsonl(output / "teacher_trajectory_sft_val.jsonl")
    assert len(train) == len(val) == 2
    assert {row["metadata"]["case_id"] for row in train} == {"train_case"}
    assert {row["metadata"]["case_id"] for row in val} == {"val_case"}
    assert train[0]["completion"][0]["content"] == {
        "reasoning": "Retrieve for train_case.",
        "evidence_need": "Representative morphology",
        "action": {"action_type": "retrieve"},
    }
    assert train[1]["completion"][0]["content"]["action"] == {
        "action_type": "answer",
        "answer_text": "1",
    }
    assert train[0]["metadata"]["teacher_model"] == "Qwen/Qwen3.5-35B-A3B"
    assert train[0]["metadata"]["sft_sample_type"] == "teacher_trajectory_sft"
    assert "student_response" not in train[0]["metadata"]
    assert summary["training_samples"] == 2
    assert summary["validation_samples"] == 2
    assert summary["split_method"] == "grouped_random"
