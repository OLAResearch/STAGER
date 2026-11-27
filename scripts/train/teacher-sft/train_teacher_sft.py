#!/usr/bin/env python3
"""LoRA SFT on teacher completions for TT and student-state supervision."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image
import torch.nn.functional as F
from torch.utils.data import Dataset


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "runs/sft"
DEFAULT_LORA_TARGETS = (
    "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
)
IGNORE_INDEX = -100


def compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def normalize_message(message: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(message)
    if normalized.get("role") == "assistant" and isinstance(
        normalized.get("content"), dict
    ):
        normalized["content"] = compact_json(normalized["content"])
    return normalized


def normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [normalize_message(message) for message in messages]


def completion_content(sample: dict[str, Any]) -> dict[str, Any]:
    completion = sample.get("completion")
    if not isinstance(completion, list) or len(completion) != 1:
        raise ValueError(f"{sample.get('id')}: completion must be a one-message list")
    message = completion[0]
    if message.get("role") != "assistant":
        raise ValueError(f"{sample.get('id')}: completion role must be assistant")
    content = message.get("content")
    if not isinstance(content, dict):
        raise ValueError(f"{sample.get('id')}: completion content must be an object")
    if not isinstance(content.get("action"), dict):
        raise ValueError(f"{sample.get('id')}: completion content.action is required")
    return content


def serialized_completion_parts(sample: dict[str, Any]) -> tuple[str, str, str, int, int]:
    content = completion_content(sample)
    target = {
        "reasoning": "" if content.get("reasoning") is None else str(content["reasoning"]),
    }
    if "evidence_need" in content:
        target["evidence_need"] = content["evidence_need"]
    target["action"] = content["action"]
    action_text = compact_json(target["action"])
    target_text = compact_json(target)
    action_start = target_text.find(action_text)
    if action_start < 0:
        raise ValueError(f"{sample.get('id')}: could not locate action JSON in target")
    reasoning_prefix = target_text[:action_start]
    reasoning_key = '{"reasoning":'
    if not target_text.startswith(reasoning_key):
        raise ValueError(f"{sample.get('id')}: target JSON has unexpected prefix")
    reasoning_value_start = len(reasoning_key)
    decoder = json.JSONDecoder()
    _, reasoning_value_end = decoder.raw_decode(target_text, reasoning_value_start)
    if reasoning_value_end < reasoning_value_start:
        raise ValueError(f"{sample.get('id')}: could not locate reasoning value span")
    return (
        target_text,
        reasoning_prefix,
        action_text,
        reasoning_value_start,
        reasoning_value_end,
    )


MASKED_ACTION_VALUE_FIELDS = frozenset(
    {
        "center_x_ratio",
        "center_y_ratio",
        "width",
        "height",
        "answer_text",
        "hypotheses",
    }
)


def masked_action_value_spans(sample: dict[str, Any]) -> list[tuple[int, int]]:
    """Return target-text spans for policy values excluded from SFT loss."""
    _, reasoning_prefix, action_text, _, _ = serialized_completion_parts(sample)
    decoder = json.JSONDecoder()
    sample_id = sample.get("id")
    spans: list[tuple[int, int]] = []
    position = 1
    while position < len(action_text) - 1:
        key, key_end = decoder.raw_decode(action_text, position)
        if not isinstance(key, str) or key_end >= len(action_text):
            raise ValueError(f"{sample_id}: invalid action JSON member")
        if action_text[key_end] != ":":
            raise ValueError(f"{sample_id}: invalid action JSON separator")
        value_start = key_end + 1
        value, value_end = decoder.raw_decode(action_text, value_start)
        if key in MASKED_ACTION_VALUE_FIELDS:
            masked_start = value_start + 1 if isinstance(value, str) else value_start
            masked_end = value_end - 1 if isinstance(value, str) else value_end
            if masked_end > masked_start:
                action_offset = len(reasoning_prefix)
                spans.append(
                    (action_offset + masked_start, action_offset + masked_end)
                )
        position = value_end
        if action_text[position] == "}":
            break
        if action_text[position] != ",":
            raise ValueError(f"{sample_id}: invalid action JSON delimiter")
        position += 1
    return spans


def action_type_value_span(sample: dict[str, Any]) -> tuple[int, int]:
    """Return the target-text span containing only the action-type value."""
    _, reasoning_prefix, action_text, _, _ = serialized_completion_parts(sample)
    decoder = json.JSONDecoder()
    sample_id = sample.get("id")
    position = 1
    while position < len(action_text) - 1:
        key, key_end = decoder.raw_decode(action_text, position)
        if not isinstance(key, str) or key_end >= len(action_text):
            raise ValueError(f"{sample_id}: invalid action JSON member")
        if action_text[key_end] != ":":
            raise ValueError(f"{sample_id}: invalid action JSON separator")
        value_start = key_end + 1
        value, value_end = decoder.raw_decode(action_text, value_start)
        if key == "action_type":
            if not isinstance(value, str) or not value:
                raise ValueError(f"{sample_id}: invalid action_type value")
            action_offset = len(reasoning_prefix)
            return (
                action_offset + value_start + 1,
                action_offset + value_end - 1,
            )
        position = value_end
        if action_text[position] == "}":
            break
        if action_text[position] != ",":
            raise ValueError(f"{sample_id}: invalid action JSON delimiter")
        position += 1
    raise ValueError(f"{sample_id}: action JSON lacks action_type")


def iter_image_paths(messages: list[dict[str, Any]]) -> list[Path]:
    paths: list[Path] = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "image" and item.get("image"):
                paths.append(Path(str(item["image"])))
    return paths


def select_image_occurrences(
    messages: list[dict[str, Any]],
    max_images_per_sample: int | None,
) -> set[int] | None:
    image_count = len(iter_image_paths(messages))
    if max_images_per_sample is None or image_count <= max_images_per_sample:
        return None
    if max_images_per_sample <= 0:
        raise ValueError("--max-images-per-sample must be positive when set")
    if image_count >= 2 and max_images_per_sample < 2:
        raise ValueError(
            "--max-images-per-sample must be at least 2 for samples with multiple "
            "images so thumbnail and current crop can both be retained"
        )

    keep = {0, image_count - 1}
    remaining_slots = max_images_per_sample - len(keep)
    for occurrence in range(image_count - 2, 0, -1):
        if remaining_slots <= 0:
            break
        keep.add(occurrence)
        remaining_slots -= 1
    return keep


def prune_prompt_images(
    messages: list[dict[str, Any]],
    max_images_per_sample: int | None,
) -> list[dict[str, Any]]:
    keep = select_image_occurrences(messages, max_images_per_sample)
    if keep is None:
        return messages

    occurrence = 0
    pruned: list[dict[str, Any]] = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            pruned.append(message)
            continue

        new_content: list[Any] = []
        for item in content:
            if (
                isinstance(item, dict)
                and item.get("type") == "image"
                and item.get("image")
            ):
                if occurrence in keep:
                    new_content.append(item)
                occurrence += 1
            else:
                new_content.append(item)

        new_message = dict(message)
        new_message["content"] = new_content
        pruned.append(new_message)
    return pruned


def validate_sample(sample: dict[str, Any], *, require_images: bool = True) -> None:
    sample_id = sample.get("id", "<unknown>")
    prompt = sample.get("prompt")
    if not isinstance(prompt, list) or not prompt:
        raise ValueError(f"{sample_id}: prompt must be a non-empty message list")
    for message in prompt:
        if not isinstance(message, dict) or "role" not in message:
            raise ValueError(f"{sample_id}: prompt contains invalid message")
    completion_content(sample)
    image_paths = iter_image_paths(prompt)
    if require_images and not image_paths:
        raise ValueError(f"{sample_id}: prompt has no images")


def load_image(path: Path) -> Image.Image:
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    with Image.open(path) as image:
        return image.convert("RGB")


class StepJsonlDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        path: Path,
        *,
        max_samples: int | None = None,
        require_images: bool = True,
    ) -> None:
        self.path = path
        self.samples: list[dict[str, Any]] = []
        with path.open(encoding="utf-8") as f:
            for line_number, line in enumerate(f, start=1):
                if max_samples is not None and len(self.samples) >= max_samples:
                    break
                if not line.strip():
                    continue
                try:
                    sample = json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f"{path}:{line_number}: invalid JSON: {e}") from e
                validate_sample(sample, require_images=require_images)
                self.samples.append(sample)
        if not self.samples:
            raise ValueError(f"No samples loaded from {path}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.samples[index]


class DatasetLossWeightView(Dataset[dict[str, Any]]):
    """Attach a source label and loss multiplier without mutating input rows."""

    def __init__(
        self,
        dataset: Dataset[dict[str, Any]],
        *,
        source: str,
        loss_weight: float,
    ) -> None:
        if loss_weight <= 0:
            raise ValueError("Dataset loss weight must be positive")
        self.dataset = dataset
        self.source = source
        self.loss_weight = loss_weight

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = dict(self.dataset[index])
        sample["_dataset_source"] = self.source
        sample["_dataset_loss_weight"] = self.loss_weight
        return sample


@dataclass
class QwenActionOnlyCollator:
    processor: Any
    max_length: int | None = None
    debug_mask: int = 0
    max_images_per_sample: int | None = None
    loss_mask_mode: str = "action_only"
    answer_loss_weight: float = 1.0
    force_answer_loss_weight: float = 1.0
    action_type_loss_weight: float = 1.0
    force_answer_action_type_loss_weight: float | None = None

    def __post_init__(self) -> None:
        tokenizer = self.processor.tokenizer
        tokenizer.padding_side = "right"
        if tokenizer.pad_token_id is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        self._debug_seen = 0

    def _prefix_token_count(self, text: str, images: list[Image.Image]) -> int:
        prefix_kwargs: dict[str, Any] = {
            "text": [text],
            "return_tensors": "pt",
            "add_special_tokens": False,
        }
        if images:
            prefix_kwargs["images"] = images
        prefix_batch = self.processor(**prefix_kwargs)
        prefix_attention = prefix_batch.get("attention_mask")
        if prefix_attention is None:
            return int(prefix_batch["input_ids"].shape[1])
        return int(prefix_attention[0].sum().item())

    def _prefix_token_cutoff(self, text: str, images: list[Image.Image]) -> int:
        return max(0, self._prefix_token_count(text, images) - 1)

    def _render_sample(
        self,
        sample: dict[str, Any],
    ) -> tuple[str, list[tuple[int, int | None]], list[Image.Image]]:
        prompt = prune_prompt_images(
            normalize_messages(sample["prompt"]),
            self.max_images_per_sample,
        )
        (
            target_text,
            reasoning_prefix,
            action_text,
            reasoning_value_start,
            reasoning_value_end,
        ) = serialized_completion_parts(sample)
        assistant = {"role": "assistant", "content": target_text}

        prompt_prefix = self.processor.apply_chat_template(
            prompt,
            tokenize=False,
            add_generation_prompt=True,
        )
        full_text = self.processor.apply_chat_template(
            prompt + [assistant],
            tokenize=False,
            add_generation_prompt=False,
        )
        if not full_text.startswith(prompt_prefix):
            # Some templates (Gemma 4) add a generation-only thinking header.
            # For teacher-forced SFT, mask through the actual assistant content.
            prompt_text = self.processor.apply_chat_template(
                prompt,
                tokenize=False,
                add_generation_prompt=False,
            )
            target_start = full_text.find(target_text, len(prompt_text))
            if not full_text.startswith(prompt_text) or target_start < 0:
                raise ValueError(
                    f"{sample.get('id')}: rendered full chat does not start with prompt"
                )
            full_text = prompt_prefix + full_text[target_start:]

        images = [load_image(path) for path in iter_image_paths(prompt)]
        if self.loss_mask_mode == "action_only":
            supervised_prefix = prompt_prefix + reasoning_prefix
            spans = [(self._prefix_token_cutoff(supervised_prefix, images), None)]
        elif self.loss_mask_mode in {"full_content", "reasoning_action_type"}:
            spans = [(self._prefix_token_cutoff(prompt_prefix, images), None)]
        elif self.loss_mask_mode == "content_mask_reasoning":
            reasoning_open_quote_end = reasoning_value_start + 1
            reasoning_start_text = prompt_prefix + target_text[:reasoning_open_quote_end]
            reasoning_end_text = prompt_prefix + target_text[:reasoning_value_end]
            spans = [
                (
                    self._prefix_token_cutoff(prompt_prefix, images),
                    self._prefix_token_count(reasoning_start_text, images),
                ),
                (
                    self._prefix_token_count(reasoning_end_text, images),
                    None,
                ),
            ]
        elif self.loss_mask_mode == "content_mask_action":
            action_start = len(reasoning_prefix)
            action_inner_start = action_start + 1
            action_inner_end = action_start + len(action_text) - 1
            action_start_text = prompt_prefix + target_text[:action_inner_start]
            action_end_text = prompt_prefix + target_text[:action_inner_end]
            spans = [
                (
                    self._prefix_token_cutoff(prompt_prefix, images),
                    self._prefix_token_cutoff(action_start_text, images),
                ),
                (
                    self._prefix_token_count(action_end_text, images),
                    None,
                ),
            ]
        else:
            raise ValueError(f"Unknown loss_mask_mode: {self.loss_mask_mode}")

        return full_text, spans, images

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        texts: list[str] = []
        supervised_spans_by_row: list[list[tuple[int, int | None]]] = []
        masked_text_spans_by_row: list[list[tuple[int, int]]] = []
        action_type_text_spans_by_row: list[list[tuple[int, int]]] = []
        sample_loss_weights: list[float] = []
        flat_images: list[Image.Image] = []

        for sample in features:
            full_text, supervised_spans, images = self._render_sample(sample)
            texts.append(full_text)
            supervised_spans_by_row.append(supervised_spans)
            masked_text_spans: list[tuple[int, int]] = []
            action_type_text_spans: list[tuple[int, int]] = []
            if (
                self.loss_mask_mode == "reasoning_action_type"
                or self.action_type_loss_weight != 1.0
                or (
                    self.force_answer_action_type_loss_weight is not None
                    and is_force_answer_sample(sample)
                )
            ):
                target_text = serialized_completion_parts(sample)[0]
                target_start = full_text.rfind(target_text)
                if target_start < 0:
                    raise ValueError(
                        f"{sample.get('id')}: rendered chat lacks completion target"
                    )
                if self.loss_mask_mode == "reasoning_action_type":
                    masked_text_spans = [
                        (target_start + start, target_start + end)
                        for start, end in masked_action_value_spans(sample)
                    ]
                if self.action_type_loss_weight != 1.0 or (
                    self.force_answer_action_type_loss_weight is not None
                    and is_force_answer_sample(sample)
                ):
                    start, end = action_type_value_span(sample)
                    action_type_text_spans = [
                        (target_start + start, target_start + end)
                    ]
            masked_text_spans_by_row.append(masked_text_spans)
            action_type_text_spans_by_row.append(action_type_text_spans)
            sample_loss_weights.append(
                sample_token_loss_weight(
                    sample,
                    answer_loss_weight=self.answer_loss_weight,
                    force_answer_loss_weight=self.force_answer_loss_weight,
                )
            )
            flat_images.extend(images)

        processor_kwargs: dict[str, Any] = {
            "text": texts,
            "padding": True,
            "return_tensors": "pt",
            "add_special_tokens": False,
        }
        if self.max_length is not None:
            processor_kwargs["truncation"] = True
            processor_kwargs["max_length"] = self.max_length
        if flat_images:
            processor_kwargs["images"] = flat_images
        if (
            self.loss_mask_mode == "reasoning_action_type"
            or self.action_type_loss_weight != 1.0
            or self.force_answer_action_type_loss_weight is not None
        ):
            processor_kwargs["return_offsets_mapping"] = True

        batch = self.processor(**processor_kwargs)
        offset_mapping = batch.pop("offset_mapping", None)
        input_ids = batch["input_ids"]
        labels = torch.full_like(input_ids, IGNORE_INDEX)
        loss_weights = None
        if (
            self.answer_loss_weight != 1.0
            or self.force_answer_loss_weight != 1.0
            or self.action_type_loss_weight != 1.0
            or self.force_answer_action_type_loss_weight is not None
            or any(weight != 1.0 for weight in sample_loss_weights)
        ):
            loss_weights = torch.zeros(input_ids.shape, dtype=torch.float32)
        attention_mask = batch.get("attention_mask")
        if attention_mask is None:
            attention_mask = torch.ones_like(labels)

        for row, supervised_spans in enumerate(supervised_spans_by_row):
            seq_len = int(attention_mask[row].sum().item())
            masked_text_spans = masked_text_spans_by_row[row]
            action_type_text_spans = action_type_text_spans_by_row[row]
            row_offsets = None
            completion_offset = 0
            if masked_text_spans or action_type_text_spans:
                if offset_mapping is None:
                    raise ValueError(
                        "Processor must return offset_mapping for "
                        f"{self.loss_mask_mode} loss masking"
                    )
                row_offsets = offset_mapping[row]
                # Qwen expands prompt image placeholders before tokenization, so
                # offsets after the final image are shifted by the expansion size.
                expanded_text_length = int(row_offsets[:, 1].max().item())
                completion_offset = expanded_text_length - len(texts[row])
            for start, end in supervised_spans:
                bounded_start = min(max(start, 0), seq_len)
                bounded_end = seq_len if end is None else min(max(end, 0), seq_len)
                if bounded_end > bounded_start:
                    labels[row, bounded_start:bounded_end] = input_ids[
                        row, bounded_start:bounded_end
                    ]
                    if loss_weights is not None:
                        loss_weights[row, bounded_start:bounded_end] = (
                            sample_loss_weights[row]
                        )
            if masked_text_spans:
                masked = torch.zeros(input_ids.shape[1], dtype=torch.bool)
                for char_start, char_end in masked_text_spans:
                    adjusted_start = char_start + completion_offset
                    adjusted_end = char_end + completion_offset
                    masked |= (row_offsets[:, 1] > adjusted_start) & (
                        row_offsets[:, 0] < adjusted_end
                    )
                labels[row, masked] = IGNORE_INDEX
                if loss_weights is not None:
                    loss_weights[row, masked] = 0.0
            if action_type_text_spans:
                assert row_offsets is not None and loss_weights is not None
                action_type_tokens = torch.zeros(
                    input_ids.shape[1], dtype=torch.bool
                )
                for char_start, char_end in action_type_text_spans:
                    adjusted_start = char_start + completion_offset
                    adjusted_end = char_end + completion_offset
                    action_type_tokens |= (
                        (row_offsets[:, 1] > adjusted_start)
                        & (row_offsets[:, 0] < adjusted_end)
                    )
                action_type_tokens &= labels[row] != IGNORE_INDEX
                if (
                    self.force_answer_action_type_loss_weight is not None
                    and is_force_answer_sample(features[row])
                ):
                    loss_weights[row, action_type_tokens] = (
                        self.force_answer_action_type_loss_weight
                    )
                else:
                    loss_weights[row, action_type_tokens] *= (
                        self.action_type_loss_weight
                    )
            labels[row, attention_mask[row] == 0] = IGNORE_INDEX
            if loss_weights is not None:
                loss_weights[row, labels[row] == IGNORE_INDEX] = 0.0
            if not torch.any(labels[row] != IGNORE_INDEX):
                raise ValueError(f"{features[row].get('id')}: no supervised tokens remain")
            if self._debug_seen < self.debug_mask:
                supervised_ids = labels[row][labels[row] != IGNORE_INDEX].tolist()
                decoded = self.processor.tokenizer.decode(
                    supervised_ids,
                    skip_special_tokens=False,
                )
                print(f"\n[debug-mask] {features[row].get('id')}")
                print(decoded)
                self._debug_seen += 1

        batch["labels"] = labels
        if loss_weights is not None:
            batch["loss_weights"] = loss_weights
        return batch


def is_force_answer_sample(sample: dict[str, Any]) -> bool:
    metadata = sample.get("metadata") or {}
    return metadata.get("sft_sample_type") == "force_answer"


def sample_token_loss_weight(
    sample: dict[str, Any],
    *,
    answer_loss_weight: float,
    force_answer_loss_weight: float,
) -> float:
    action_weight = (
        answer_loss_weight if completion_action_type(sample) == "answer" else 1.0
    )
    if is_force_answer_sample(sample) and force_answer_loss_weight != 1.0:
        action_weight = force_answer_loss_weight
    return float(sample.get("_dataset_loss_weight", 1.0)) * action_weight


def completion_action_type(sample: dict[str, Any]) -> str | None:
    action = completion_content(sample).get("action") or {}
    if not isinstance(action, dict):
        return None
    action_type = action.get("action_type")
    return str(action_type) if action_type is not None else None


def ensure_distutils_compat() -> None:
    try:
        import distutils.ccompiler  # noqa: F401
    except ModuleNotFoundError:
        try:
            import setuptools._distutils as setuptools_distutils
        except ImportError as e:
            raise SystemExit(
                "distutils is unavailable and setuptools._distutils could not be imported. "
                "Install setuptools or use a Python environment that provides distutils."
            ) from e
        sys.modules.setdefault("distutils", setuptools_distutils)


def import_transformers() -> Any:
    ensure_distutils_compat()
    try:
        import transformers
    except ImportError as e:
        raise SystemExit(
            "transformers is required. Activate the training environment first."
        ) from e
    return transformers


def import_peft() -> tuple[Any, Any, Any, Any, Any]:
    try:
        from peft import (
            LoraConfig,
            PeftModel,
            TaskType,
            get_peft_model,
            prepare_model_for_kbit_training,
        )
    except ImportError as e:
        raise SystemExit(
            "peft is required for LoRA training. Install/activate PEFT first."
        ) from e
    return LoraConfig, PeftModel, TaskType, get_peft_model, prepare_model_for_kbit_training


def model_class(transformers: Any) -> Any:
    for name in ("AutoModelForImageTextToText", "AutoModelForVision2Seq"):
        cls = getattr(transformers, name, None)
        if cls is not None:
            return cls
    return transformers.AutoModelForCausalLM


def quantization_config(args: argparse.Namespace, transformers: Any) -> Any | None:
    if args.quantization == "none":
        return None
    try:
        import bitsandbytes  # noqa: F401
    except ImportError as e:
        raise SystemExit(
            "--quantization 4bit requested, but bitsandbytes is not importable. "
            "Use the default bf16 LoRA path or install a compatible bitsandbytes build."
        ) from e
    bnb_config_cls = getattr(transformers, "BitsAndBytesConfig", None)
    if bnb_config_cls is None:
        raise SystemExit("transformers.BitsAndBytesConfig is unavailable.")
    return bnb_config_cls(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )


def processor_kwargs(args: argparse.Namespace | None = None) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if args is not None:
        if args.min_pixels is not None:
            kwargs["min_pixels"] = args.min_pixels
        if args.max_pixels is not None:
            kwargs["max_pixels"] = args.max_pixels
    return kwargs


def load_processor(model_path: Path, args: argparse.Namespace | None = None) -> Any:
    transformers = import_transformers()
    return transformers.AutoProcessor.from_pretrained(
        str(model_path),
        trust_remote_code=True,
        local_files_only=True,
        **processor_kwargs(args),
    )


def load_model_and_processor(args: argparse.Namespace) -> tuple[Any, Any]:
    transformers = import_transformers()
    (
        LoraConfig,
        PeftModel,
        TaskType,
        get_peft_model,
        prepare_model_for_kbit_training,
    ) = import_peft()

    processor = transformers.AutoProcessor.from_pretrained(
        str(args.model_path),
        trust_remote_code=True,
        local_files_only=not args.allow_remote_code_download,
        **processor_kwargs(args),
    )
    qconfig = quantization_config(args, transformers)
    cls = model_class(transformers)
    model_kwargs: dict[str, Any] = {}
    if args.attn_implementation is not None:
        model_kwargs["attn_implementation"] = args.attn_implementation
    model = cls.from_pretrained(
        str(args.model_path),
        trust_remote_code=True,
        local_files_only=not args.allow_remote_code_download,
        torch_dtype=torch.bfloat16,
        device_map=None if args.device_map == "none" else args.device_map,
        quantization_config=qconfig,
        **model_kwargs,
    )

    if args.gradient_checkpointing:
        checkpoint_kwargs = {
            "use_reentrant": args.gradient_checkpointing_use_reentrant
        }
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs=checkpoint_kwargs
            )
        except TypeError:
            model.gradient_checkpointing_enable()
        if hasattr(model, "config"):
            model.config.use_cache = False

    if qconfig is not None:
        model = prepare_model_for_kbit_training(model)

    if args.init_adapter_checkpoint is not None:
        model = PeftModel.from_pretrained(
            model,
            str(args.init_adapter_checkpoint),
            is_trainable=True,
        )
    else:
        target_modules: str | list[str]
        if args.lora_target_modules_regex:
            target_modules = args.lora_target_modules_regex
        else:
            target_modules = [
                name.strip() for name in args.lora_target_modules.split(",")
            ]
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            target_modules=target_modules,
        )
        model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model, processor


def weighted_trainer_class(transformers: Any) -> Any:
    class WeightedLossTrainer(transformers.Trainer):
        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            **_: Any,
        ) -> Any:
            loss_weights = inputs.pop("loss_weights", None)
            labels = inputs.get("labels")
            outputs = model(**inputs)
            token_loss = None
            shift_labels = None
            shift_weights = None
            if labels is not None and loss_weights is not None:
                shift_logits = outputs.logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                token_loss = F.cross_entropy(
                    shift_logits.float().view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=IGNORE_INDEX,
                    reduction="none",
                ).view_as(shift_labels)
            if loss_weights is None or labels is None:
                loss = outputs.loss
            else:
                assert token_loss is not None and shift_labels is not None
                shift_weights = loss_weights[..., 1:].to(
                    outputs.logits.device
                ).contiguous()
                active_weights = shift_weights * (shift_labels != IGNORE_INDEX).float()
                supervised_count = (shift_labels != IGNORE_INDEX).float().sum()
                loss = (token_loss * active_weights).sum() / supervised_count.clamp_min(1.0)

            return (loss, outputs) if return_outputs else loss

    return WeightedLossTrainer


def training_args(args: argparse.Namespace) -> Any:
    transformers = import_transformers()
    kwargs = {
        "output_dir": str(args.output_dir),
        "overwrite_output_dir": args.overwrite_output_dir,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "per_device_eval_batch_size": args.per_device_eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "num_train_epochs": args.num_train_epochs,
        "max_steps": args.max_steps,
        "warmup_ratio": args.warmup_ratio,
        "lr_scheduler_type": args.lr_scheduler_type,
        "logging_steps": args.logging_steps,
        "eval_strategy": "steps",
        "eval_steps": args.eval_steps,
        "save_strategy": "steps",
        "save_steps": args.save_steps,
        "save_total_limit": args.save_total_limit,
        "bf16": True,
        "fp16": False,
        "gradient_checkpointing": args.gradient_checkpointing,
        "remove_unused_columns": False,
        "report_to": args.report_to,
        "dataloader_num_workers": args.dataloader_num_workers,
        "load_best_model_at_end": False,
        "seed": args.seed,
        "data_seed": args.seed,
    }
    if args.ddp_find_unused_parameters is not None:
        kwargs["ddp_find_unused_parameters"] = args.ddp_find_unused_parameters
    signature = inspect.signature(transformers.TrainingArguments)
    supported = set(signature.parameters)
    if "eval_strategy" not in supported and "evaluation_strategy" in supported:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
    kwargs = {key: value for key, value in kwargs.items() if key in supported}
    return transformers.TrainingArguments(**kwargs)


def build_train_dataset(args: argparse.Namespace) -> Dataset[dict[str, Any]]:
    dataset = StepJsonlDataset(args.train_jsonl, max_samples=args.max_samples)
    return DatasetLossWeightView(
        dataset, source="original", loss_weight=args.original_loss_weight
    )


def dry_run_collator(args: argparse.Namespace) -> None:
    processor = load_processor(args.model_path, args)
    dataset = build_train_dataset(args)
    collator = QwenActionOnlyCollator(
        processor=processor,
        max_length=args.max_length,
        debug_mask=args.debug_mask or len(dataset),
        max_images_per_sample=args.max_images_per_sample,
        loss_mask_mode=args.loss_mask_mode,
        answer_loss_weight=args.answer_loss_weight,
        force_answer_loss_weight=args.force_answer_loss_weight,
        action_type_loss_weight=args.action_type_loss_weight,
        force_answer_action_type_loss_weight=(
            args.force_answer_action_type_loss_weight
        ),
    )
    batch = collator([dataset[i] for i in range(len(dataset))])
    supervised = (batch["labels"] != IGNORE_INDEX).sum(dim=1).tolist()
    print(f"dry-run samples={len(dataset)} supervised_tokens={supervised}")


def train(args: argparse.Namespace) -> None:
    model, processor = load_model_and_processor(args)
    train_dataset = build_train_dataset(args)
    eval_dataset = StepJsonlDataset(args.val_jsonl, max_samples=args.max_eval_samples)
    collator = QwenActionOnlyCollator(
        processor=processor,
        max_length=args.max_length,
        debug_mask=args.debug_mask,
        max_images_per_sample=args.max_images_per_sample,
        loss_mask_mode=args.loss_mask_mode,
        answer_loss_weight=args.answer_loss_weight,
        force_answer_loss_weight=args.force_answer_loss_weight,
        action_type_loss_weight=args.action_type_loss_weight,
        force_answer_action_type_loss_weight=(
            args.force_answer_action_type_loss_weight
        ),
    )

    transformers = import_transformers()
    trainer_kwargs = {
        "model": model,
        "args": training_args(args),
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "data_collator": collator,
    }
    import inspect

    if "processing_class" in inspect.signature(transformers.Trainer).parameters:
        trainer_kwargs["processing_class"] = processor
    else:
        trainer_kwargs["tokenizer"] = processor.tokenizer
    use_weighted_loss = (
        args.answer_loss_weight != 1.0
        or args.force_answer_loss_weight != 1.0
        or args.action_type_loss_weight != 1.0
        or args.force_answer_action_type_loss_weight is not None
        or args.original_loss_weight != 1.0
    )
    trainer_cls = (
        weighted_trainer_class(transformers) if use_weighted_loss else transformers.Trainer
    )
    trainer = trainer_cls(**trainer_kwargs)
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    last_eval_step = max(
        (
            entry.get("step", -1)
            for entry in trainer.state.log_history
            if "eval_loss" in entry
        ),
        default=-1,
    )
    if last_eval_step != trainer.state.global_step:
        trainer.evaluate()
    trainer.save_model(str(args.output_dir))
    trainer.save_state()
    processor.save_pretrained(str(args.output_dir))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LoRA/QLoRA teacher SFT for Qwen3-VL GIANT step JSONL."
    )
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--dataset-mode", choices=["original"], default="original")
    parser.add_argument(
        "--original-loss-weight",
        "--original-data-weight",
        dest="original_loss_weight",
        type=float,
        default=1.0,
    )
    parser.add_argument("--val-jsonl", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--overwrite-output-dir", action="store_true")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--min-pixels", type=int, default=None, help="Optional Qwen-VL image min_pixels passed to AutoProcessor.")
    parser.add_argument("--max-pixels", type=int, default=None, help="Optional Qwen-VL image max_pixels passed to AutoProcessor.")
    parser.add_argument("--max-images-per-sample", type=int, default=None, help="Optional cap on prompt images; keeps thumbnail, current crop, and most recent previous crops.")
    parser.add_argument(
        "--loss-mask-mode",
        choices=[
            "action_only",
            "full_content",
            "content_mask_reasoning",
            "content_mask_action",
            "reasoning_action_type",
        ],
        default="action_only",
    )
    parser.add_argument("--answer-loss-weight", type=float, default=1.0, help="Multiply supervised token loss for samples whose target action_type is answer.")
    parser.add_argument("--force-answer-loss-weight", type=float, default=1.0, help="Multiply supervised token loss for synthetic force-answer samples only.")
    parser.add_argument(
        "--action-type-loss-weight",
        type=float,
        default=1.0,
        help=(
            "Multiply loss only for supervised crop/answer/conch "
            "action_type value tokens."
        ),
    )
    parser.add_argument(
        "--force-answer-action-type-loss-weight",
        type=float,
        default=None,
        help=(
            "Set the final absolute loss weight for supervised action_type value "
            "tokens in synthetic force-answer samples only. When omitted, the "
            "existing force-answer and action-type weights continue to multiply."
        ),
    )
    parser.add_argument("--dry-run-collator", action="store_true")
    parser.add_argument("--debug-mask", type=int, default=0)
    parser.add_argument("--quantization", choices=["none", "4bit"], default="none")
    parser.add_argument("--allow-remote-code-download", action="store_true")
    parser.add_argument("--device-map", default="none", help="Use none for Trainer-managed single-GPU placement, or auto for HF device_map.")
    parser.add_argument(
        "--attn-implementation",
        default=None,
        help="Optional Transformers attention backend, for example flash_attention_2.",
    )
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gradient-checkpointing-use-reentrant", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ddp-find-unused-parameters", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--lr-scheduler-type", choices=["linear", "cosine"], default="cosine")
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--eval-steps", type=int, default=25)
    parser.add_argument("--save-steps", type=int, default=25)
    parser.add_argument("--save-total-limit", type=int, default=10)
    parser.add_argument("--dataloader-num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report-to", default="none")
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument(
        "--init-adapter-checkpoint",
        type=Path,
        default=None,
        help="Initialize a fresh run from an existing LoRA adapter.",
    )
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-target-modules", default=DEFAULT_LORA_TARGETS)
    parser.add_argument(
        "--lora-target-modules-regex",
        default=None,
        help=(
            "Optional PEFT target-module regex. When set, it overrides "
            "--lora-target-modules."
        ),
    )
    args = parser.parse_args()
    args.train_jsonl = args.train_jsonl.resolve()
    args.val_jsonl = args.val_jsonl.resolve()
    args.model_path = args.model_path.resolve()
    if args.init_adapter_checkpoint is not None:
        args.init_adapter_checkpoint = args.init_adapter_checkpoint.resolve()
    if not args.output_dir.is_absolute():
        args.output_dir = (REPO_ROOT / args.output_dir).resolve()
    if args.answer_loss_weight <= 0:
        raise SystemExit("--answer-loss-weight must be positive")
    if args.force_answer_loss_weight <= 0:
        raise SystemExit("--force-answer-loss-weight must be positive")
    if args.action_type_loss_weight <= 0:
        raise SystemExit("--action-type-loss-weight must be positive")
    if (
        args.force_answer_action_type_loss_weight is not None
        and args.force_answer_action_type_loss_weight <= 0
    ):
        raise SystemExit(
            "--force-answer-action-type-loss-weight must be positive"
        )
    if args.original_loss_weight <= 0:
        raise SystemExit("--original-loss-weight must be positive")
    if args.init_adapter_checkpoint is not None and args.resume_from_checkpoint:
        raise SystemExit(
            "--init-adapter-checkpoint and --resume-from-checkpoint are mutually exclusive"
        )
    if args.init_adapter_checkpoint is not None:
        adapter_config = args.init_adapter_checkpoint / "adapter_config.json"
        if not adapter_config.is_file():
            raise SystemExit(f"LoRA adapter_config.json not found: {adapter_config}")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    return args


def main() -> None:
    args = parse_args()
    transformers = import_transformers()
    transformers.set_seed(args.seed)
    if args.dry_run_collator:
        dry_run_collator(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
