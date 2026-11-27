"""VeRL-backed STAGER LLM provider with token-level rollout tracing.

The normal :class:`stager.agent.runner.STAGERAgent` owns navigation semantics.
This adapter only bridges its message-based provider API to VeRL's token-based
server manager and records the policy/environment token boundary required by
GRPO.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from functools import partial
import json
import math
import re
from time import monotonic
from typing import Any

from PIL import Image

from stager.llm.protocol import (
    BoundingBoxAction,
    ConchAction,
    FinalAnswerAction,
    LLMParseError,
    LLMResponse,
    Message,
    RetrieveAction,
    TokenUsage,
)
from stager.llm.qwen_client import _json_instruction, _parse_qwen_step_response



def _token_range_overlapping_text_span(
    tokenizer: Any,
    token_ids: list[int],
    text: str,
    *,
    char_start: int,
    char_end: int,
    label: str,
) -> tuple[int, int]:
    """Map one character span onto complete original vLLM tokens."""

    def decoded_prefix(token_count: int) -> str:
        return tokenizer.decode(
            token_ids[:token_count], skip_special_tokens=True
        )

    def first_prefix_reaching(char_offset: int) -> tuple[int, bool]:
        low, high = 0, len(token_ids)
        while low < high:
            middle = (low + high) // 2
            if len(decoded_prefix(middle)) < char_offset:
                low = middle + 1
            else:
                high = middle
        prefix = decoded_prefix(low)
        previous = decoded_prefix(max(0, low - 1))
        if (
            len(prefix) < char_offset
            or len(previous) >= char_offset
            or not text.startswith(previous)
            or not text.startswith(prefix)
        ):
            raise RuntimeError(
                f"generated response cannot be aligned for {label} mask"
            )
        return low, len(prefix) == char_offset

    if not 0 <= char_start <= char_end <= len(text):
        raise RuntimeError(f"generated response {label} mask has invalid bounds")
    start_after, start_is_boundary = first_prefix_reaching(char_start)
    end_after, _ = first_prefix_reaching(char_end)
    token_start = start_after if start_is_boundary else max(0, start_after - 1)
    if end_after < token_start:
        raise RuntimeError(f"generated response {label} mask has invalid bounds")
    return token_start, end_after


def content_mask_reasoning_tokens(
    tokenizer: Any, token_ids: list[int], text: str
) -> list[int]:
    """Mask only the JSON reasoning string value, matching SFT semantics."""
    match = re.search(r"[\"]reasoning[\"]\s*:\s*", text)
    if match is None:
        raise ValueError("generated StepResponse lacks a reasoning field")
    value_start = match.end()
    while value_start < len(text) and text[value_start].isspace():
        value_start += 1
    value, value_end = json.JSONDecoder().raw_decode(text, value_start)
    if not isinstance(value, str) or text[value_start:value_start + 1] != "\"":
        raise ValueError("generated reasoning value must be a JSON string")

    inner_start = value_start + 1
    inner_end = value_end - 1
    reasoning_token_start, reasoning_token_end = (
        _token_range_overlapping_text_span(
            tokenizer,
            token_ids,
            text,
            char_start=inner_start,
            char_end=inner_end,
            label="reasoning",
        )
    )
    mask = [1] * len(token_ids)
    mask[reasoning_token_start:reasoning_token_end] = [0] * (
        reasoning_token_end - reasoning_token_start
    )
    return mask


def reasoning_member_mask_tokens(
    tokenizer: Any, token_ids: list[int], text: str
) -> list[int]:
    """Keep the complete top-level reasoning JSON member."""
    matches = list(
        re.finditer(r"(?<!\\)\"reasoning\"\s*:\s*", text)
    )
    if len(matches) != 1:
        raise ValueError(
            "generated StepResponse must contain exactly one reasoning field"
        )
    match = matches[0]
    value, value_end = json.JSONDecoder().raw_decode(text, match.end())
    if not isinstance(value, str) or text[match.end() : match.end() + 1] != "\"":
        raise ValueError("generated reasoning value must be a JSON string")
    token_start, token_end = _token_range_overlapping_text_span(
        tokenizer,
        token_ids,
        text,
        char_start=match.start(),
        char_end=value_end,
        label="reasoning member",
    )
    mask = [0] * len(token_ids)
    mask[token_start:token_end] = [1] * (token_end - token_start)
    return mask


def truncate_after_first_json_object(
    tokenizer: Any, token_ids: list[int], text: str
) -> tuple[list[int], str, int]:
    """Drop non-whitespace generation after the first complete JSON object.

    Some model chat templates emit channel-closing tokens and then begin a
    second response after an already valid StepResponse.  The normal client
    accepts the first JSON object, but GRPO must also keep response tokens and
    log-probs aligned with the object used for training.
    """
    leading_ws = len(text) - len(text.lstrip())
    try:
        _, json_end = json.JSONDecoder().raw_decode(text, idx=leading_ws)
    except json.JSONDecodeError:
        return token_ids, text, 0
    if not text[json_end:].strip():
        return token_ids, text, 0

    _, token_end = _token_range_overlapping_text_span(
        tokenizer,
        token_ids,
        text,
        char_start=json_end,
        char_end=json_end,
        label="first JSON object",
    )
    trimmed_ids = token_ids[:token_end]
    trimmed_text = tokenizer.decode(trimmed_ids, skip_special_tokens=True)
    trimmed_leading_ws = len(trimmed_text) - len(trimmed_text.lstrip())
    try:
        _, trimmed_json_end = json.JSONDecoder().raw_decode(
            trimmed_text, idx=trimmed_leading_ws
        )
    except json.JSONDecodeError as error:
        raise RuntimeError(
            "first JSON object token boundary is not independently parseable"
        ) from error
    if trimmed_text[trimmed_json_end:].strip():
        raise RuntimeError(
            "first JSON object boundary crosses a token with trailing text"
        )
    return trimmed_ids, trimmed_text, len(token_ids) - len(trimmed_ids)


def reasoning_action_type_masks_tokens(
    tokenizer: Any, token_ids: list[int], text: str
) -> tuple[list[int], list[int], list[int]]:
    """Return disjoint reasoning/action masks and their union.

    A tokenizer token that overlaps both character spans is assigned to the
    action channel, so a token contributes to only one channel.
    """
    raw_reasoning_mask = reasoning_member_mask_tokens(tokenizer, token_ids, text)
    action_mask = action_type_mask_tokens(tokenizer, token_ids, text)
    reasoning_mask = [
        int(reasoning_keep and not action_keep)
        for reasoning_keep, action_keep in zip(
            raw_reasoning_mask, action_mask, strict=True
        )
    ]
    union_mask = [
        int(reasoning_keep or action_keep)
        for reasoning_keep, action_keep in zip(
            reasoning_mask, action_mask, strict=True
        )
    ]
    return reasoning_mask, action_mask, union_mask


def center_coordinate_mask_tokens(
    tokenizer: Any, token_ids: list[int], text: str
) -> list[int]:
    """Keep complete center-x/y JSON members on original vLLM tokens."""
    action_match = re.search(r'(?<!\\)"action"\s*:\s*\{', text)
    if action_match is None:
        raise ValueError("generated StepResponse lacks an action object")

    mask = [0] * len(token_ids)
    for field in ("center_x_ratio", "center_y_ratio"):
        matches = list(
            re.finditer(
                rf'(?<!\\)"{field}"\s*:\s*',
                text[action_match.end() :],
            )
        )
        if len(matches) != 1:
            raise ValueError(
                f"generated crop action must contain exactly one {field} field"
            )
        match = matches[0]
        member_start = action_match.end() + match.start()
        value_start = action_match.end() + match.end()
        value, value_end = json.JSONDecoder().raw_decode(text, value_start)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"generated crop {field} value must be numeric")
        token_start, token_end = _token_range_overlapping_text_span(
            tokenizer,
            token_ids,
            text,
            char_start=member_start,
            char_end=value_end,
            label="center coordinate",
        )
        mask[token_start:token_end] = [1] * (token_end - token_start)
    return mask


def action_type_mask_tokens(
    tokenizer: Any, token_ids: list[int], text: str
) -> list[int]:
    """Keep the complete action-type JSON member on original vLLM tokens."""
    action_match = re.search(r'(?<!\\)"action"\s*:\s*\{', text)
    if action_match is None:
        raise ValueError("generated StepResponse lacks an action object")
    matches = list(
        re.finditer(
            r'(?<!\\)"action_type"\s*:\s*',
            text[action_match.end() :],
        )
    )
    if len(matches) != 1:
        raise ValueError(
            "generated action must contain exactly one action_type field"
        )
    match = matches[0]
    member_start = action_match.end() + match.start()
    value_start = action_match.end() + match.end()
    value, value_end = json.JSONDecoder().raw_decode(text, value_start)
    if value not in {"crop", "retrieve", "answer"}:
        raise ValueError("generated action_type must be crop, retrieve, or answer")
    token_start, token_end = _token_range_overlapping_text_span(
        tokenizer,
        token_ids,
        text,
        char_start=member_start,
        char_end=value_end,
        label="action type",
    )
    mask = [0] * len(token_ids)
    mask[token_start:token_end] = [1] * (token_end - token_start)
    return mask


def pil_from_base64(value: str) -> Image.Image:
    """Decode one GIANT JPEG observation into an owned RGB image."""
    import base64
    from io import BytesIO

    return Image.open(BytesIO(base64.b64decode(value))).convert("RGB")


def message_for_verl(message: Message) -> dict[str, Any]:
    """Convert a GIANT message while leaving image payloads out-of-band."""
    content: list[dict[str, Any]] = []
    for part in message.content:
        if part.type == "image":
            content.append({"type": "image"})
        else:
            content.append({"type": "text", "text": part.text or ""})
    return {"role": message.role, "content": content}


def _messages_for_verl(
    messages: list[Message], *, reasoning_only: bool = False
) -> list[dict[str, Any]]:
    """Render GIANT messages and restore Qwen JSON contract when needed."""
    rendered = [message_for_verl(message) for message in messages]
    if not reasoning_only:
        return rendered

    instruction = _json_instruction(
        include_evidence_need=True,
        reasoning_only=True,
    )
    system = next(
        (message for message in rendered if message["role"] == "system"),
        None,
    )
    if system is None:
        rendered.insert(
            0,
            {
                "role": "system",
                "content": [{"type": "text", "text": instruction}],
            },
        )
        return rendered

    text_parts = [
        part for part in system["content"] if part.get("type") == "text"
    ]
    if text_parts:
        previous_text = str(text_parts[-1].get("text", ""))
        text_parts[-1]["text"] = f"{previous_text}\n\n{instruction}"
    else:
        system["content"].append({"type": "text", "text": instruction})
    return rendered


def _message_images(message: Message) -> list[Image.Image]:
    return [
        pil_from_base64(part.image_base64)
        for part in message.content
        if part.type == "image" and part.image_base64 is not None
    ]


def _message_text(message: Message) -> str:
    return "\n".join(
        part.text or "" for part in message.content if part.type == "text"
    )


@dataclass(frozen=True)
class ImageTokenBlock:
    """Map one input image to its complete token block in the trajectory."""

    image_index: int
    token_start: int
    token_end: int


class VeRLGIANTProvider:
    """Run GIANT provider calls through VeRL and retain one GRPO trajectory."""

    def __init__(
        self,
        *,
        server_manager: Any,
        tokenizer: Any,
        apply_chat_template: Any | None,
        sampling_params: dict[str, Any],
        request_id: str,
        model_context_length: int,
        target_image_size: int,
        continuous_token_builder: Any | None = None,
        response_token_limit: int | None = None,
        mm_processor_kwargs: dict[str, Any] | None = None,
        model_name: str = "stage11-merged-rl-lora",
        actor_update_mask_mode: str = "target_content_mask_reasoning",
        require_evidence_need: bool = False,
        reasoning_only: bool = False,
        truncate_trailing_json: bool = False,
    ) -> None:
        self.server_manager = server_manager
        self.tokenizer = tokenizer
        self.apply_chat_template = apply_chat_template
        self.continuous_token_builder = continuous_token_builder
        if apply_chat_template is None and continuous_token_builder is None:
            raise ValueError(
                "either apply_chat_template or continuous_token_builder is required"
            )
        self.sampling_params = dict(sampling_params)
        self.request_id = request_id
        self.model_context_length = model_context_length
        self.target_image_size = target_image_size
        self.mm_processor_kwargs = dict(mm_processor_kwargs or {})
        if response_token_limit is not None and response_token_limit < 1:
            raise ValueError("response_token_limit must be positive")
        self.response_token_limit = response_token_limit
        self.model_name = model_name
        self.actor_update_mask_mode = actor_update_mask_mode
        self.require_evidence_need = require_evidence_need
        self.reasoning_only = reasoning_only
        self.truncate_trailing_json = truncate_trailing_json

        self.prompt_ids: list[int] = []
        self.sequence_ids: list[int] = []
        self.response_mask: list[int] = []
        self.response_logprobs: list[float] = []
        self.all_images: list[Image.Image] = []
        self.image_token_blocks: list[ImageTokenBlock] = []
        self.per_turn: list[dict[str, Any]] = []
        self.environment_tokens = 0
        self.invalid_generations = 0
        self.assistant_turns = 0
        self.first_action_type = "invalid"
        self.target_action_response_span: tuple[int, int] | None = None
        self.target_content_mask_reasoning: list[int] | None = None
        self.target_center_coordinates: list[int] | None = None
        self.full_trajectory_reasoning_action_type_mask: list[int] = []
        self.full_trajectory_reasoning_mask: list[int] = []
        self.full_trajectory_center_coordinate_mask: list[int] = []
        self.full_trajectory_policy_loss_weights: list[float] = []
        self.context_exhausted = False
        self.force_answer_used = False
        self.saw_logprobs = False
        self.rollout_error: dict[str, str] | None = None
        self.metrics: dict[str, Any] = {
            "generate_sequences": 0.0,
            "num_preempted": 0,
            "trailing_json_tokens_trimmed": 0,
        }
        self._pending_feedback: Message | None = None
        self._continuous_messages: list[dict[str, Any]] = []
        self._pending_v7_crop_mask: tuple[
            int, int, list[int], list[int], list[int], list[float], int
        ] | None = None

    def get_provider_name(self) -> str:
        return "qwen"

    def get_model_name(self) -> str:
        return self.model_name

    def get_target_size(self) -> int:
        return self.target_image_size

    @property
    def response_ids(self) -> list[int]:
        return self.sequence_ids[len(self.prompt_ids) :]


    def _image_special_token_ids(
        self, sequence_ids: list[int]
    ) -> tuple[str, tuple[int, int, int]]:
        """Resolve the image-block protocol used by one rendered sequence."""

        def token_id(token: str) -> int | None:
            tokenizer = self.tokenizer
            seen: set[int] = set()
            while tokenizer is not None and id(tokenizer) not in seen:
                seen.add(id(tokenizer))
                convert = getattr(tokenizer, "convert_tokens_to_ids", None)
                if callable(convert):
                    try:
                        value = convert(token)
                    except (KeyError, TypeError, ValueError):
                        value = None
                    if isinstance(value, int) and not isinstance(value, bool):
                        return value
                encode = getattr(tokenizer, "encode", None)
                if callable(encode):
                    try:
                        encoded = encode(token, add_special_tokens=False)
                    except (KeyError, TypeError, ValueError):
                        encoded = None
                    if hasattr(encoded, "tolist"):
                        encoded = encoded.tolist()
                    if (
                        isinstance(encoded, (list, tuple))
                        and len(encoded) == 1
                        and isinstance(encoded[0], int)
                        and not isinstance(encoded[0], bool)
                    ):
                        return encoded[0]
                tokenizer = getattr(tokenizer, "tokenizer", None)
            return None

        token_profiles = (
            (
                "Qwen",
                ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>"),
            ),
            ("InternVL", ("<img>", "<IMG_CONTEXT>", "</img>")),
        )
        sequence_token_ids = set(sequence_ids)
        matches: list[tuple[str, tuple[int, int, int]]] = []
        for profile_name, tokens in token_profiles:
            token_ids = tuple(token_id(token) for token in tokens)
            if (
                len(token_ids) == 3
                and len(set(token_ids)) == 3
                and all(isinstance(token_id, int) for token_id in token_ids)
                and all(token_id in sequence_token_ids for token_id in token_ids)
            ):
                matches.append((profile_name, token_ids))
        if len(matches) != 1:
            matched_names = [name for name, _ in matches]
            raise RuntimeError(
                "Rendered sequence must contain exactly one supported image-token "
                "protocol (Qwen or InternVL); "
                f"matched={matched_names}"
            )
        return matches[0]

    def _register_image_token_blocks(
        self,
        token_ids: list[int],
        images: list[Image.Image],
        *,
        sequence_offset: int,
    ) -> None:
        """Associate ordered images with complete provider image-token blocks."""

        if not images:
            return
        profile_name, special_token_ids = self._image_special_token_ids(token_ids)
        vision_start, image_pad, vision_end = special_token_ids
        spans: list[tuple[int, int]] = []
        block_start: int | None = None
        block_has_image_pad = False
        for index, token_id in enumerate(token_ids):
            if token_id == vision_start:
                if block_start is not None:
                    raise RuntimeError(
                        f"Nested {profile_name} image token blocks are unsupported"
                    )
                block_start = index
                block_has_image_pad = False
            elif token_id == image_pad:
                if block_start is None:
                    raise RuntimeError(
                        f"{profile_name} image token appears outside an image block"
                    )
                block_has_image_pad = True
            elif token_id == vision_end and block_start is not None:
                if block_has_image_pad:
                    spans.append((block_start, index + 1))
                block_start = None
                block_has_image_pad = False
        if block_start is not None:
            raise RuntimeError(f"Unterminated {profile_name} image token block")
        if len(spans) != len(images):
            raise RuntimeError(
                "Image/token-block count mismatch while tracing trajectory: "
                f"images={len(images)} blocks={len(spans)}"
            )

        first_image_index = len(self.all_images)
        self.image_token_blocks.extend(
            ImageTokenBlock(
                image_index=first_image_index + image_offset,
                token_start=sequence_offset + block_start,
                token_end=sequence_offset + block_end,
            )
            for image_offset, (block_start, block_end) in enumerate(spans)
        )

    def multimodal_response_prefix(
        self, max_response_tokens: int
    ) -> tuple[int, list[Image.Image]]:
        """Return a response cutoff and images with only complete vision blocks."""

        if max_response_tokens < 0:
            raise ValueError("max_response_tokens must be non-negative")
        response_cutoff = min(len(self.response_ids), int(max_response_tokens))
        sequence_cutoff = len(self.prompt_ids) + response_cutoff
        for block in self.image_token_blocks:
            if block.token_start < sequence_cutoff < block.token_end:
                sequence_cutoff = block.token_start
                response_cutoff = sequence_cutoff - len(self.prompt_ids)
                break

        mapped_indices = [block.image_index for block in self.image_token_blocks]
        if mapped_indices != list(range(len(self.all_images))):
            raise RuntimeError(
                "Trajectory image/token-block mapping is incomplete or out of order"
            )
        kept_images = [
            self.all_images[block.image_index]
            for block in self.image_token_blocks
            if block.token_end <= sequence_cutoff
        ]
        return response_cutoff, kept_images

    async def compute_base_ref_logprobs(self) -> list[float]:
        """Score the completed trajectory with vLLM's frozen no-LoRA base."""

        response_ids = self.response_ids
        if not response_ids:
            raise RuntimeError("Cannot score an empty trajectory response")
        if len(self.sequence_ids) >= self.model_context_length:
            raise RuntimeError(
                "vLLM ref scoring needs one token of context headroom: "
                f"trajectory={len(self.sequence_ids)} limit={self.model_context_length}"
            )

        output = await self.server_manager.generate(
            request_id=f"{self.request_id}-ref",
            prompt_ids=self.sequence_ids,
            sampling_params={"temperature": 0.0, "max_tokens": 1, "prompt_logprobs": 0},
            image_data=self.all_images,
            video_data=None,
            audio_data=None,
            mm_processor_kwargs=self.mm_processor_kwargs,
            use_lora=False,
        )
        extra_fields = output.extra_fields or {}
        raw_logprobs = extra_fields.get("prompt_logprobs")
        scored_ids = extra_fields.get("prompt_ids")
        if raw_logprobs is None or scored_ids is None:
            raise RuntimeError("vLLM base ref scoring did not return prompt log-probs")
        if len(raw_logprobs) != len(self.sequence_ids) or len(scored_ids) != len(self.sequence_ids):
            raise RuntimeError("vLLM base ref scoring returned an incomplete prompt")

        # VeRL shifts prompt log-probs left: entry i scores token i+1,
        # followed by one dummy entry. prompt_logprobs=0 returns singleton rows.
        flattened_logprobs = [float(row[0]) for row in raw_logprobs]
        flattened_ids = [int(row[0]) for row in scored_ids]
        if flattened_ids[:-1] != self.sequence_ids[1:]:
            raise RuntimeError("vLLM base ref prompt-token alignment failed")

        response_start = len(self.prompt_ids) - 1
        response_logprobs = flattened_logprobs[response_start : response_start + len(response_ids)]
        if len(response_logprobs) != len(response_ids):
            raise RuntimeError("vLLM base ref response log-probs are incomplete")
        if not all(math.isfinite(value) for value in response_logprobs):
            raise RuntimeError("vLLM base ref returned a non-finite log-prob")
        return response_logprobs

    async def _run_continuous_token(
        self, method_name: str, *args: Any, **kwargs: Any
    ) -> Any:
        builder = self.continuous_token_builder
        if builder is None:
            raise RuntimeError("continuous-token builder is unavailable")
        method = getattr(builder, method_name)
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None, partial(method, *args, **kwargs)
        )

    async def _render_initial_prompt(
        self, rendered_messages: list[dict[str, Any]], images: list[Image.Image]
    ) -> list[int]:
        if self.continuous_token_builder is not None:
            return list(
                await self._run_continuous_token(
                    "build_initial_tokens",
                    rendered_messages,
                    images=images or None,
                )
            )
        if self.apply_chat_template is None:
            raise RuntimeError("chat-template renderer is unavailable")
        return list(
            await self.apply_chat_template(
                rendered_messages,
                images=images or None,
                mm_processor_kwargs=self.mm_processor_kwargs,
            )
        )

    @staticmethod
    def _align_auxiliary_metadata(
        values: list[Any], merge_result: Any, fill_value: Any
    ) -> list[Any]:
        removed = int(merge_result.removed_prefix_token_count)
        if removed > len(values):
            raise RuntimeError(
                "continuous-token merge removed tokens outside response metadata"
            )
        aligned = list(values[:-removed] if removed else values)
        added = len(merge_result.inserted_token_ids) + int(
            merge_result.appended_token_count
        )
        aligned.extend([fill_value] * added)
        return aligned

    async def _initialize_prompt(self, messages: list[Message]) -> None:
        images = [image for message in messages for image in _message_images(message)]
        rendered_messages = _messages_for_verl(
            messages,
            reasoning_only=self.reasoning_only,
        )
        prompt_ids = await self._render_initial_prompt(
            rendered_messages, images
        )
        self._continuous_messages = rendered_messages
        self._register_image_token_blocks(prompt_ids, images, sequence_offset=0)
        self.all_images.extend(images)
        self.prompt_ids = prompt_ids
        self.sequence_ids = list(self.prompt_ids)

    def _commit_v7_turn_mask(
        self,
        *,
        response_start: int,
        response_end: int,
        mask: list[int],
        reasoning_mask: list[int],
        coordinate_mask: list[int],
        loss_weights: list[float],
        turn_index: int,
    ) -> None:
        turn_length = response_end - response_start
        if not (
            len(mask)
            == len(reasoning_mask)
            == len(coordinate_mask)
            == len(loss_weights)
            == turn_length
        ):
            raise RuntimeError("Stage RL v7 turn mask is misaligned")
        if any(
            reasoning and not keep
            for reasoning, keep in zip(reasoning_mask, mask, strict=True)
        ):
            raise RuntimeError("Reasoning mask is outside actor mask")
        self.full_trajectory_reasoning_action_type_mask[
            response_start:response_end
        ] = mask
        self.full_trajectory_reasoning_mask[
            response_start:response_end
        ] = reasoning_mask
        self.full_trajectory_center_coordinate_mask[
            response_start:response_end
        ] = coordinate_mask
        self.full_trajectory_policy_loss_weights[
            response_start:response_end
        ] = loss_weights
        self.per_turn[turn_index]["valid_action"] = True
        self.per_turn[turn_index]["actor_update_mask_tokens"] = sum(mask)
        self.per_turn[turn_index]["reasoning_mask_tokens"] = sum(reasoning_mask)
        self.per_turn[turn_index]["action_type_mask_tokens"] = sum(mask) - sum(
            reasoning_mask
        )
        self.per_turn[turn_index]["coordinate_mask_tokens"] = sum(coordinate_mask)
        self.per_turn[turn_index]["policy_loss_weight_sum"] = sum(loss_weights)

    async def _append_environment_message(self, message: Message) -> None:
        images = _message_images(message)
        if self.continuous_token_builder is not None:
            previous_messages = list(self._continuous_messages)
            updated_messages = [
                *previous_messages, message_for_verl(message)
            ]
            merge_result = await self._run_continuous_token(
                "merge_context_tokens",
                previous_messages,
                updated_messages,
                self.sequence_ids,
                images=[*self.all_images, *images] or None,
            )
            appended_count = int(merge_result.appended_token_count)
            appended_ids = (
                list(merge_result.token_ids[-appended_count:])
                if appended_count
                else []
            )
            self._register_image_token_blocks(
                appended_ids,
                images,
                sequence_offset=len(merge_result.token_ids) - appended_count,
            )
            self.sequence_ids = list(merge_result.token_ids)
            aligned_mask, aligned_logprobs = (
                self.continuous_token_builder.align_response_metadata(
                    merge_result,
                    self.response_mask,
                    self.response_logprobs,
                )
            )
            self.response_mask = aligned_mask
            self.response_logprobs = aligned_logprobs or []
            self.full_trajectory_reasoning_action_type_mask = (
                self._align_auxiliary_metadata(
                    self.full_trajectory_reasoning_action_type_mask,
                    merge_result,
                    0,
                )
            )
            self.full_trajectory_reasoning_mask = (
                self._align_auxiliary_metadata(
                    self.full_trajectory_reasoning_mask, merge_result, 0
                )
            )
            self.full_trajectory_center_coordinate_mask = (
                self._align_auxiliary_metadata(
                    self.full_trajectory_center_coordinate_mask,
                    merge_result,
                    0,
                )
            )
            self.full_trajectory_policy_loss_weights = (
                self._align_auxiliary_metadata(
                    self.full_trajectory_policy_loss_weights,
                    merge_result,
                    0.0,
                )
            )
            self._continuous_messages = updated_messages
            env_token_count = (
                len(merge_result.inserted_token_ids) + appended_count
            )
        else:
            if self.apply_chat_template is None:
                raise RuntimeError("chat-template renderer is unavailable")
            env_ids = list(
                await self.apply_chat_template(
                    [message_for_verl(message)],
                    images=images or None,
                    mm_processor_kwargs=self.mm_processor_kwargs,
                    remove_system_prompt=True,
                )
            )
            self._register_image_token_blocks(
                env_ids, images, sequence_offset=len(self.sequence_ids)
            )
            self.sequence_ids.extend(env_ids)
            self.response_mask.extend([0] * len(env_ids))
            self.full_trajectory_reasoning_action_type_mask.extend(
                [0] * len(env_ids)
            )
            self.full_trajectory_reasoning_mask.extend([0] * len(env_ids))
            self.full_trajectory_center_coordinate_mask.extend(
                [0] * len(env_ids)
            )
            self.full_trajectory_policy_loss_weights.extend(
                [0.0] * len(env_ids)
            )
            self.response_logprobs.extend([0.0] * len(env_ids))
            env_token_count = len(env_ids)
        self.all_images.extend(images)
        self.environment_tokens += env_token_count
        if self.per_turn:
            self.per_turn[-1]["environment_tokens"] += env_token_count

        text = _message_text(message)
        invalid_crop_feedback = "Your crop coordinates were invalid" in text
        if self._pending_v7_crop_mask is not None:
            (
                response_start,
                response_end,
                mask,
                reasoning_mask,
                coordinate_mask,
                loss_weights,
                turn_index,
            ) = self._pending_v7_crop_mask
            self._pending_v7_crop_mask = None
            if invalid_crop_feedback:
                self.per_turn[turn_index]["valid_action"] = False
                self.per_turn[turn_index]["actor_update_mask_tokens"] = 0
            else:
                self._commit_v7_turn_mask(
                    response_start=response_start,
                    response_end=response_end,
                    mask=mask,
                    reasoning_mask=reasoning_mask,
                    coordinate_mask=coordinate_mask,
                    loss_weights=loss_weights,
                    turn_index=turn_index,
                )
        if "You have reached the maximum number of navigation steps" in text:
            self.force_answer_used = True
        if "Your crop coordinates were invalid" in text:
            self.invalid_generations += 1

    def _set_parse_feedback(
        self, error: Exception, *, require_crop: bool = False
    ) -> None:
        from stager.llm.protocol import MessageContent

        if self.reasoning_only:
            action_instruction = (
                "using action_type='retrieve' or action_type='answer'."
            )
        else:
            action_instruction = (
                "using action_type='crop'."
                if require_crop
                else "using action_type='crop' or action_type='answer'."
            )
        self._pending_feedback = Message(
            role="user",
            content=[
                MessageContent(
                    type="text",
                    text=(
                        "Your response could not be parsed as the required JSON "
                        f"StepResponse: {error}. Return only one valid JSON object "
                        f"{action_instruction}"
                    ),
                )
            ],
        )

    async def generate_response(self, messages: list[Message]) -> LLMResponse:
        """Generate one policy turn for the shared GIANT navigation runner."""
        navigation_step = 1 + sum(
            message.role == "assistant" for message in messages
        )
        if not self.prompt_ids:
            await self._initialize_prompt(messages)
        else:
            environment_message = self._pending_feedback or messages[-1]
            self._pending_feedback = None
            if environment_message.role != "user":
                raise ValueError("GIANT VeRL continuation must end with a user message")
            await self._append_environment_message(environment_message)

        current_context_tokens = len(self.sequence_ids)
        if current_context_tokens >= self.model_context_length:
            self.context_exhausted = True
            raise RuntimeError(
                "GIANT VeRL trajectory exhausted the model context before generation"
            )

        request_sampling_params = dict(self.sampling_params)
        started = monotonic()
        response_start = len(self.response_ids)
        try:
            output = await self.server_manager.generate(
                request_id=self.request_id,
                prompt_ids=self.sequence_ids,
                sampling_params=request_sampling_params,
                image_data=self.all_images,
                video_data=None,
                audio_data=None,
                mm_processor_kwargs=self.mm_processor_kwargs,
            )
        except Exception as error:
            self.rollout_error = {
                "type": type(error).__name__,
                "message": str(error)[:1000],
            }
            raise

        token_ids = list(output.token_ids)
        output_logprobs = output.log_probs
        logprobs_required = bool(self.sampling_params.get("logprobs", False))
        if output_logprobs is not None:
            if len(output_logprobs) != len(token_ids):
                raise RuntimeError(
                    "vLLM returned misaligned rollout log-probs: "
                    f"{len(output_logprobs)} log-probs for {len(token_ids)} tokens"
                )
            if not all(math.isfinite(float(value)) for value in output_logprobs):
                raise RuntimeError("vLLM returned a non-finite rollout log-prob")
        elif logprobs_required:
            raise RuntimeError(
                "vLLM rollout log-probs were requested but not returned; "
                "old-log-prob bypass cannot continue safely"
            )

        text = self.tokenizer.decode(token_ids, skip_special_tokens=True)
        trailing_json_tokens_trimmed = 0
        if self.truncate_trailing_json:
            token_ids, text, trailing_json_tokens_trimmed = (
                truncate_after_first_json_object(self.tokenizer, token_ids, text)
            )
            if output_logprobs is not None:
                output_logprobs = output_logprobs[: len(token_ids)]

        self.sequence_ids.extend(token_ids)
        self.response_mask.extend([1] * len(token_ids))
        self.full_trajectory_reasoning_action_type_mask.extend(
            [0] * len(token_ids)
        )
        self.full_trajectory_reasoning_mask.extend([0] * len(token_ids))
        self.full_trajectory_center_coordinate_mask.extend([0] * len(token_ids))
        self.full_trajectory_policy_loss_weights.extend([0.0] * len(token_ids))
        if output_logprobs is not None:
            self.response_logprobs.extend(float(value) for value in output_logprobs)
            self.saw_logprobs = True
        else:
            self.response_logprobs.extend([0.0] * len(token_ids))
        self.assistant_turns += 1
        self.metrics["generate_sequences"] += 1.0
        self.metrics["num_preempted"] += output.num_preempted or 0
        self.metrics["trailing_json_tokens_trimmed"] += (
            trailing_json_tokens_trimmed
        )
        self.per_turn.append(
            {
                "assistant_turn": self.assistant_turns,
                "navigation_step": navigation_step,
                "policy_tokens": len(token_ids),
                "response_start": response_start,
                "response_end": response_start + len(token_ids),
                "valid_action": False,
                "action_type": "invalid",
                "actor_update_mask_tokens": 0,
                "reasoning_mask_tokens": 0,
                "action_type_mask_tokens": 0,
                "coordinate_mask_tokens": 0,
                "policy_loss_weight_sum": 0.0,
                "context_tokens_before": current_context_tokens,
                "context_utilization": (
                    current_context_tokens / self.model_context_length
                ),
                "force_answer": self.force_answer_used,
                "environment_tokens": 0,
                "trailing_json_tokens_trimmed": trailing_json_tokens_trimmed,
            }
        )


        if (
            self.response_token_limit is not None
            and len(self.response_ids) >= self.response_token_limit
        ):
            message = (
                "Trajectory reached the global response-token limit: "
                f"tokens={len(self.response_ids)} "
                f"limit={self.response_token_limit}"
            )
            self.rollout_error = {
                "type": "OverlengthTrajectoryError",
                "message": message,
            }
            raise RuntimeError(message)

        if self.continuous_token_builder is not None:
            self._continuous_messages.append(
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": text}],
                }
            )
        usage = TokenUsage(
            prompt_tokens=current_context_tokens,
            completion_tokens=len(token_ids),
            total_tokens=current_context_tokens + len(token_ids),
            cost_usd=0,
        )
        try:
            step_response = _parse_qwen_step_response(
                output_text=text,
                model=self.model_name,
                token_usage=usage,
                allow_text_fallback=not self.reasoning_only,
                allow_generic_crop_fallback=False,
                require_evidence_need=self.require_evidence_need,
                reasoning_only=self.reasoning_only,
            )
        except LLMParseError as error:
            self.invalid_generations += 1
            self._set_parse_feedback(error)
            raise

        action = step_response.action
        if isinstance(action, ConchAction):
            self.invalid_generations += 1
            error = LLMParseError(
                "action_type='conch' is not part of the Stage RL action space",
                raw_output=text,
                provider="qwen",
                model=self.model_name,
                usage=usage,
            )
            self._set_parse_feedback(error)
            raise error

        if self.first_action_type == "invalid":
            target_action_type = "invalid"
            if isinstance(action, BoundingBoxAction):
                target_action_type = "crop"
            elif isinstance(action, RetrieveAction):
                target_action_type = "retrieve"
            elif isinstance(action, FinalAnswerAction):
                target_action_type = "answer"
            if (
                target_action_type == "answer"
                and self.actor_update_mask_mode == "target_center_coordinates"
            ):
                self.invalid_generations += 1
                error = LLMParseError(
                    "the initial Stage RL v4 action must be action_type='crop'",
                    raw_output=text,
                    provider="qwen",
                    model=self.model_name,
                    usage=usage,
                )
                self._set_parse_feedback(error, require_crop=True)
                raise error
            if target_action_type != "invalid":
                target_content_mask_reasoning = (
                    content_mask_reasoning_tokens(self.tokenizer, token_ids, text)
                    if callable(self.tokenizer)
                    else [1] * len(token_ids)
                )
                target_center_coordinates = None
                if (
                    self.actor_update_mask_mode == "target_center_coordinates"
                    and target_action_type == "crop"
                ):
                    target_center_coordinates = center_coordinate_mask_tokens(
                        self.tokenizer, token_ids, text
                    )
                self.first_action_type = target_action_type
                self.target_action_response_span = (
                    response_start, response_start + len(token_ids)
                )
                self.target_content_mask_reasoning = target_content_mask_reasoning
                self.target_center_coordinates = target_center_coordinates
                self.per_turn[-1]["valid_action"] = True

        if self.actor_update_mask_mode in {
            "full_trajectory_reasoning_action_type",
            "full_trajectory_reasoning_action_type_xy",
            "full_trajectory_full_content",
        }:
            reasoning_mask, action_mask, full_turn_mask = (
                reasoning_action_type_masks_tokens(
                    self.tokenizer, token_ids, text
                )
            )
            coordinate_mask = (
                center_coordinate_mask_tokens(self.tokenizer, token_ids, text)
                if isinstance(action, BoundingBoxAction)
                and self.actor_update_mask_mode
                == "full_trajectory_reasoning_action_type_xy"
                else [0] * len(token_ids)
            )
            if self.actor_update_mask_mode == "full_trajectory_full_content":
                full_turn_mask = [1] * len(token_ids)
            loss_weights = [
                1.0
                if action_keep
                else 1.0
                if reasoning_keep
                else 0.0
                for reasoning_keep, action_keep in zip(
                    reasoning_mask, action_mask, strict=True
                )
            ]
            if self.actor_update_mask_mode == "full_trajectory_full_content":
                loss_weights = [1.0] * len(token_ids)
            response_end = response_start + len(token_ids)
            turn_index = len(self.per_turn) - 1
            self.per_turn[turn_index]["action_type"] = action.action_type
            if isinstance(action, BoundingBoxAction):
                self._pending_v7_crop_mask = (
                    response_start,
                    response_end,
                    full_turn_mask,
                    reasoning_mask,
                    coordinate_mask,
                    loss_weights,
                    turn_index,
                )
                self.per_turn[turn_index]["valid_action"] = False
                self.per_turn[turn_index]["actor_update_mask_tokens"] = 0
            else:
                self._commit_v7_turn_mask(
                    response_start=response_start,
                    response_end=response_end,
                    mask=full_turn_mask,
                    reasoning_mask=reasoning_mask,
                    coordinate_mask=coordinate_mask,
                    loss_weights=loss_weights,
                    turn_index=turn_index,
                )

        return LLMResponse(
            step_response=step_response,
            usage=usage,
            model=self.model_name,
            latency_ms=max(0.0, (monotonic() - started) * 1000),
        )
