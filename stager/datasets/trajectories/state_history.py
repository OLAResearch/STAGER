"""Rebuild saved pre-action states and serialize their messages for SFT."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from stager.agent.trajectory import Trajectory
    from stager.llm.protocol import Message


def messages_for_training(
    messages: Iterable[Message],
    *,
    image_paths: Iterable[Path],
    system_suffix: str | None = None,
) -> list[dict[str, Any]]:
    """Replace in-memory base64 images with stable paths for JSONL training."""
    paths = iter(image_paths)
    output: list[dict[str, Any]] = []
    for message in messages:
        if len(message.content) == 1 and message.content[0].type == "text":
            text = message.content[0].text or ""
            if message.role == "system" and system_suffix:
                text = f"{text}\n\n{system_suffix}"
            output.append({"role": message.role, "content": text})
            continue
        content: list[dict[str, Any]] = []
        for part in message.content:
            if part.type == "text":
                content.append({"type": "text", "text": part.text or ""})
            elif part.type == "image":
                try:
                    image_path = next(paths)
                except StopIteration as exc:
                    raise ValueError("fewer image paths than message images") from exc
                content.append({"type": "image", "image": str(image_path)})
        output.append({"role": message.role, "content": content})
    try:
        next(paths)
    except StopIteration:
        return output
    raise ValueError("more image paths than message images")


def state_messages(
    trajectory: Trajectory,
    *,
    state_index: int,
    max_steps: int,
    retrieval_encoder_name: str = "conch",
) -> list[Message]:
    """Rebuild the exact action-before state for one saved trajectory turn."""
    from stager.agent.context import ContextManager

    if trajectory.thumbnail_base64 is None:
        raise ValueError("trajectory is missing thumbnail_base64")
    if state_index < 0 or state_index >= len(trajectory.turns):
        raise IndexError("state_index is outside the saved trajectory")
    context = ContextManager(
        wsi_path=trajectory.wsi_path,
        question=trajectory.question,
        max_steps=max_steps,
        retrieval_question=trajectory.retrieval_question,
        retrieval_encoder_name=retrieval_encoder_name,
        reasoning_only=True,
    )
    context.trajectory = trajectory.model_copy(deep=True)
    context.trajectory.turns = context.trajectory.turns[:state_index]
    context.trajectory.final_answer = None
    return context.get_messages(trajectory.thumbnail_base64)
