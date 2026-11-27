"""Student-state export and teacher-label helpers for reasoning-only SFT.

The exporter reconstructs the exact action-before prompt for every valid turn
in a saved giant_reasoning_only trajectory. Teacher labeling is deliberately
one-step only: a teacher proposes a response for the saved state, but the
response is never executed and no retrieval backend is invoked.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable

from stager.datasets.trajectories.state_history import (
    messages_for_training,
    state_messages,
)
from stager.datasets.trajectories.trajectory_steps import (
    case_id_from_trajectory,
    run_id_from_trajectory,
    save_base64_image,
    trajectory_paths,
)

if TYPE_CHECKING:
    from stager.llm.protocol import Message, StepResponse


DEFAULT_ANNOTATION_INSTRUCTION = (
    "Prior assistant reasoning may contain incorrect observations or unsupported "
    "hypotheses. Treat retrieved images as primary evidence. Reassess the "
    "available visual evidence independently, and do not assume previous "
    "diagnostic interpretations are correct."
)


def compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def reasoning_only_schema_instruction(benchmark_name: str | None) -> str:
    from stager.llm.schemas import step_response_json_schema_openai

    schema = step_response_json_schema_openai(
        reasoning_only=True,
        include_evidence_need=True,
        answer_schema_variant="panda" if benchmark_name == "panda" else None,
    )
    return (
        "Return ONLY one JSON object that matches this schema. "
        "Do not wrap it in Markdown or add extra text.\n"
        + json.dumps(schema, ensure_ascii=False)
    )


def append_teacher_annotation(
    messages: Iterable[Message],
    instruction: str = DEFAULT_ANNOTATION_INSTRUCTION,
) -> list[Message]:
    """Append a teacher-only system instruction without changing saved prompts."""
    from stager.llm.protocol import Message, MessageContent

    annotation = instruction.strip()
    if not annotation:
        raise ValueError("teacher annotation instruction must be non-empty")
    return [
        *messages,
        Message(
            role="system",
            content=[MessageContent(type="text", text=annotation)],
        ),
    ]


def message_image_payloads(messages: Iterable[Message]) -> list[str]:
    payloads: list[str] = []
    for message in messages:
        for part in message.content:
            if part.type != "image":
                continue
            if not part.image_base64:
                raise ValueError("state message contains an empty image")
            payloads.append(part.image_base64)
    return payloads


def stable_state_id(
    trajectory_path: Path,
    *,
    benchmark_name: str,
    case_id: str,
    run_id: str,
    state_index: int,
) -> str:
    source = hashlib.sha256(
        str(trajectory_path.resolve()).encode("utf-8")
    ).hexdigest()[:10]
    raw = f"{benchmark_name}_{case_id}_run{run_id}_state{state_index:02d}_{source}"
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in raw)


def _result_record_for_trajectory(
    trajectory_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    result_root = trajectory_path.parent.parent
    case_id = case_id_from_trajectory(trajectory_path)
    result_files = sorted(result_root.glob("*_results.json"))
    if not result_files:
        raise FileNotFoundError(
            f"no completed result JSON found beside {trajectory_path}"
        )

    matches: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for result_path in result_files:
        result_data = json.loads(result_path.read_text(encoding="utf-8"))
        for row in result_data.get("results", []) or []:
            if isinstance(row, dict) and str(row.get("item_id")) == case_id:
                matches.append((result_data, row))
    if len(matches) != 1:
        raise ValueError(
            f"expected one completed result for {trajectory_path}, "
            f"found {len(matches)}"
        )
    return matches[0]


def export_student_states(
    input_path: Path,
    *,
    output_dir: Path,
    overwrite_images: bool = False,
    retrieval_encoder_name: str = "conch",
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Export all action-before states from result rows whose error is empty."""
    output_dir = output_dir.resolve()
    image_root = output_dir / "prompt_images"
    states: list[dict[str, Any]] = []
    stats = {
        "trajectories_seen": 0,
        "trajectories_exported": 0,
        "trajectories_with_error": 0,
        "states_exported": 0,
    }

    for trajectory_path in trajectory_paths(input_path.resolve()):
        stats["trajectories_seen"] += 1
        result_data, result_row = _result_record_for_trajectory(trajectory_path)
        if result_row.get("error") not in {None, ""}:
            stats["trajectories_with_error"] += 1
            continue

        from stager.agent.trajectory import Trajectory

        trajectory = Trajectory.model_validate_json(
            trajectory_path.read_text(encoding="utf-8")
        )
        benchmark_name = str(
            result_data.get("benchmark_name")
            or trajectory_path.parent.parent.name
        )
        max_steps = int(
            (result_data.get("config") or {}).get("max_steps")
            or len(trajectory.turns)
            or 1
        )
        case_id = case_id_from_trajectory(trajectory_path)
        run_id = run_id_from_trajectory(trajectory_path)

        for state_index, turn in enumerate(trajectory.turns):
            messages = state_messages(
                trajectory,
                state_index=state_index,
                max_steps=max_steps,
                retrieval_encoder_name=retrieval_encoder_name,
            )
            image_paths: list[Path] = []
            for payload in message_image_payloads(messages):
                digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
                image_path = image_root / f"{digest}.png"
                save_base64_image(
                    payload,
                    image_path,
                    overwrite=overwrite_images,
                )
                image_paths.append(image_path.resolve())

            state_id = stable_state_id(
                trajectory_path,
                benchmark_name=benchmark_name,
                case_id=case_id,
                run_id=run_id,
                state_index=state_index,
            )
            states.append(
                {
                    "id": state_id,
                    "prompt": messages_for_training(
                        messages,
                        image_paths=image_paths,
                        system_suffix=reasoning_only_schema_instruction(
                            benchmark_name
                        ),
                    ),
                    "metadata": {
                        "sft_sample_type": "student_state_teacher_sft",
                        "source_trajectory": str(trajectory_path.resolve()),
                        "benchmark_name": benchmark_name,
                        "case_id": case_id,
                        "run_id": run_id,
                        "state_index": state_index,
                        "max_steps": max_steps,
                        "student_model": result_data.get("model_name"),
                        "student_final_correct": result_row.get("correct"),
                        "student_prediction": result_row.get("prediction"),
                        "predicted_label": result_row.get("predicted_label"),
                        "truth_label": result_row.get("truth_label"),
                        "student_response": turn.response.model_dump(
                            exclude_none=True
                        ),
                        "conversion_valid": True,
                    },
                }
            )
        stats["trajectories_exported"] += 1

    stats["states_exported"] = len(states)
    return states, stats


def teacher_completion(response: StepResponse) -> dict[str, Any]:
    """Return a full reasoning-only completion suitable for full-content SFT."""
    content: dict[str, Any] = {"reasoning": response.reasoning}
    if response.evidence_need is not None:
        content["evidence_need"] = response.evidence_need
    content["action"] = response.action.model_dump(exclude_none=True)
    return content


def training_sample_from_label(
    state: dict[str, Any],
    *,
    response: StepResponse,
    teacher_model: str,
    usage: dict[str, Any],
    latency_ms: float,
    annotation_instruction: str = DEFAULT_ANNOTATION_INSTRUCTION,
) -> dict[str, Any]:
    metadata = dict(state.get("metadata") or {})
    metadata.update(
        {
            "teacher_model": teacher_model,
            "teacher_usage": usage,
            "teacher_latency_ms": latency_ms,
            "teacher_annotation_instruction": annotation_instruction,
            "teacher_label_valid": True,
        }
    )
    return {
        "id": state["id"],
        "prompt": state["prompt"],
        "completion": [
            {"role": "assistant", "content": teacher_completion(response)}
        ],
        "metadata": metadata,
    }


def split_training_samples(
    samples: list[dict[str, Any]],
    *,
    val_fraction: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split by benchmark/case so states from one case cannot leak."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")
    by_case: dict[tuple[str, str], list[int]] = {}
    for index, sample in enumerate(samples):
        metadata = sample.get("metadata") or {}
        benchmark_name = str(metadata.get("benchmark_name") or "").strip()
        case_id = str(metadata.get("case_id") or "").strip()
        if not benchmark_name or not case_id:
            sample_id = sample.get("id")
            raise ValueError(
                f"{sample_id}: benchmark_name and case_id are required"
            )
        by_case.setdefault((benchmark_name, case_id), []).append(index)
    case_keys = sorted(by_case)
    if len(case_keys) < 2:
        raise ValueError("train/validation split requires at least two cases")
    random.Random(seed).shuffle(case_keys)
    val_case_count = max(1, round(len(case_keys) * val_fraction))
    val_case_count = min(val_case_count, len(case_keys) - 1)
    val_cases = set(case_keys[:val_case_count])
    train_samples: list[dict[str, Any]] = []
    val_samples: list[dict[str, Any]] = []
    for sample in samples:
        metadata = sample["metadata"]
        key = (str(metadata["benchmark_name"]), str(metadata["case_id"]))
        (val_samples if key in val_cases else train_samples).append(sample)
    return train_samples, val_samples


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_jsonl_atomic(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(compact_json(row) + "\n")
    temporary.replace(path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path}:{line_number}: invalid JSON: {exc}"
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(
                    f"{path}:{line_number}: expected a JSON object"
                )
            rows.append(row)
    return rows
