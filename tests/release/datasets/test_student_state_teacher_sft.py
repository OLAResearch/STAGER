import base64
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from stager.datasets.trajectories.student_state_teacher_sft import (
    DEFAULT_ANNOTATION_INSTRUCTION,
    append_teacher_annotation,
    export_student_states,
    split_training_samples,
    teacher_completion,
    training_sample_from_label,
)
from stager.llm.protocol import (
    Message,
    MessageContent,
    RetrieveAction,
    StepResponse,
)


IMAGE_BASE64 = base64.b64encode(
    base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8"
        "/x8AAwMCAO+/p9sAAAAASUVORK5CYII="
    )
).decode("ascii")


def write_run(tmp_path: Path) -> Path:
    result_root = tmp_path / "results" / "gtex"
    trajectories = result_root / "trajectories"
    trajectories.mkdir(parents=True)

    base_trajectory = {
        "wsi_path": "/wsi/example.svs",
        "question": "Question?\n1. A\n2. B",
        "retrieval_question": "Question?",
        "slide_width": 1000,
        "slide_height": 800,
        "thumbnail_base64": IMAGE_BASE64,
        "final_answer": "2",
        "turns": [
            {
                "step_index": 0,
                "image_base64": IMAGE_BASE64,
                "response": {
                    "reasoning": "Need a diagnostic field.",
                    "evidence_need": "Representative tissue architecture",
                    "action": {"action_type": "retrieve"},
                },
                "region": {"x": 10, "y": 20, "width": 100, "height": 100},
            },
            {
                "step_index": 1,
                "image_base64": IMAGE_BASE64,
                "response": {
                    "reasoning": "The retrieved morphology supports B.",
                    "action": {"action_type": "answer", "answer_text": "2"},
                },
                "region": {"x": 10, "y": 20, "width": 100, "height": 100},
            },
        ],
    }
    (trajectories / "ok_run0.json").write_text(
        json.dumps(base_trajectory), encoding="utf-8"
    )
    (trajectories / "bad_run0.json").write_text(
        json.dumps({**base_trajectory, "final_answer": None}), encoding="utf-8"
    )
    result_data = {
        "benchmark_name": "gtex",
        "model_name": "Qwen/Qwen3.5-9B",
        "config": {"max_steps": 20},
        "results": [
            {
                "item_id": "ok",
                "prediction": "2",
                "predicted_label": 2,
                "truth_label": 2,
                "correct": True,
                "error": None,
            },
            {
                "item_id": "bad",
                "prediction": "",
                "predicted_label": None,
                "truth_label": 1,
                "correct": False,
                "error": "provider failure",
            },
        ],
    }
    (result_root / "gtex_results.json").write_text(
        json.dumps(result_data), encoding="utf-8"
    )
    return tmp_path / "results"


def test_export_keeps_all_states_only_from_no_error_results(tmp_path: Path) -> None:
    states, stats = export_student_states(
        write_run(tmp_path),
        output_dir=tmp_path / "dataset",
    )

    assert stats == {
        "trajectories_seen": 2,
        "trajectories_exported": 1,
        "trajectories_with_error": 1,
        "states_exported": 2,
    }
    assert [row["metadata"]["state_index"] for row in states] == [0, 1]
    assert all(row["metadata"]["case_id"] == "ok" for row in states)
    assert len(states[0]["prompt"]) == 2
    assert [message["role"] for message in states[1]["prompt"]] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert (
        DEFAULT_ANNOTATION_INSTRUCTION
        not in states[1]["prompt"][0]["content"]
    )
    assert '"evidence_need"' in states[0]["prompt"][0]["content"]
    for row in states:
        image_parts = [
            part
            for message in row["prompt"]
            if isinstance(message["content"], list)
            for part in message["content"]
            if part.get("type") == "image"
        ]
        assert image_parts
        assert all(Path(part["image"]).is_file() for part in image_parts)


def test_annotation_is_teacher_only_and_exact() -> None:
    messages = [
        Message(
            role="system",
            content=[MessageContent(type="text", text="baseline")],
        )
    ]

    annotated = append_teacher_annotation(messages)

    assert len(messages) == 1
    assert len(annotated) == 2
    assert annotated[-1].role == "system"
    assert annotated[-1].content[0].text == DEFAULT_ANNOTATION_INSTRUCTION


def test_teacher_training_sample_keeps_full_reasoning_only_response() -> None:
    response = StepResponse(
        reasoning="Independent visual reassessment.",
        evidence_need="Higher-power nuclear morphology",
        action=RetrieveAction(),
    )
    state = {
        "id": "state",
        "prompt": [{"role": "system", "content": "baseline"}],
        "metadata": {"state_index": 1},
    }

    content = teacher_completion(response)
    sample = training_sample_from_label(
        state,
        response=response,
        teacher_model="Qwen/Qwen3.5-35B-A3B",
        usage={"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
        latency_ms=4.0,
    )

    assert content == {
        "reasoning": "Independent visual reassessment.",
        "evidence_need": "Higher-power nuclear morphology",
        "action": {"action_type": "retrieve"},
    }
    assert sample["completion"][0]["content"] == content
    assert DEFAULT_ANNOTATION_INSTRUCTION not in json.dumps(sample["prompt"])
    assert (
        sample["metadata"]["teacher_annotation_instruction"]
        == DEFAULT_ANNOTATION_INSTRUCTION
    )


def load_teacher_sft_script():
    name = "train_teacher_sft_student_state_tests"
    path = Path("scripts/train/teacher-sft/train_teacher_sft.py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_full_content_serializer_retains_evidence_need() -> None:
    pytest.importorskip("torch", reason="SFT trainer requires PyTorch")
    trainer = load_teacher_sft_script()
    sample = {
        "id": "state",
        "completion": [
            {
                "role": "assistant",
                "content": {
                    "reasoning": "reason",
                    "evidence_need": "evidence",
                    "action": {"action_type": "retrieve"},
                },
            }
        ],
    }

    target, prefix, action, reasoning_start, reasoning_end = (
        trainer.serialized_completion_parts(sample)
    )

    assert target == (
        '{"reasoning":"reason","evidence_need":"evidence",'
        '"action":{"action_type":"retrieve"}}'
    )
    assert prefix.endswith('"action":')
    assert action == '{"action_type":"retrieve"}'
    assert target[reasoning_start:reasoning_end] == '"reason"'


def test_train_val_split_is_case_disjoint_and_deterministic() -> None:
    samples = [
        {
            "id": f"case-{case}-state-{state}",
            "metadata": {
                "benchmark_name": "gtex",
                "case_id": f"case-{case}",
            },
        }
        for case in range(4)
        for state in range(2)
    ]

    first = split_training_samples(samples, val_fraction=0.25, seed=42)
    second = split_training_samples(samples, val_fraction=0.25, seed=42)

    assert first == second
    train_samples, val_samples = first
    train_cases = {row["metadata"]["case_id"] for row in train_samples}
    val_cases = {row["metadata"]["case_id"] for row in val_samples}
    assert train_cases.isdisjoint(val_cases)
    assert len(train_cases) == 3
    assert len(val_cases) == 1
    assert sorted(row["id"] for row in train_samples + val_samples) == sorted(
        row["id"] for row in samples
    )
