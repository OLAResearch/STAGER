#!/usr/bin/env python3
"""Merge a PEFT LoRA checkpoint into a full HF model for vLLM eval."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import torch


def import_transformers() -> Any:
    try:
        import transformers
    except ImportError as e:
        raise SystemExit(
            "transformers is required. Install it in the merge environment."
        ) from e
    return transformers


def import_peft() -> Any:
    try:
        from peft import PeftModel
    except ImportError as e:
        raise SystemExit(
            "peft is required to merge LoRA checkpoints. Activate the project "
            "environment first."
        ) from e
    return PeftModel


def save_pretrained_without_optional_parallel_unwrap(model: Any, output_dir: Path) -> None:
    """Save a plain merged model without importing optional parallel backends."""
    try:
        import transformers.modeling_utils as modeling_utils
    except ImportError:
        model.save_pretrained(str(output_dir), safe_serialization=True)
        return

    original_unwrap_model = modeling_utils.unwrap_model
    modeling_utils.unwrap_model = lambda wrapped_model, *args, **kwargs: wrapped_model
    try:
        model.save_pretrained(str(output_dir), safe_serialization=True)
    finally:
        modeling_utils.unwrap_model = original_unwrap_model


def model_class(transformers: Any) -> Any:
    for name in ("AutoModelForImageTextToText", "AutoModelForVision2Seq"):
        cls = getattr(transformers, name, None)
        if cls is not None:
            return cls
    return transformers.AutoModelForCausalLM


def load_adapter_config(adapter_checkpoint: Path) -> dict[str, Any]:
    config_path = adapter_checkpoint / "adapter_config.json"
    if not config_path.exists():
        raise SystemExit(f"Missing adapter_config.json: {config_path}")
    return json.loads(config_path.read_text(encoding="utf-8"))


def copy_base_model_configs(base_model: Path, output_dir: Path) -> None:
    """Preserve the source model schema across Transformers export versions."""
    for filename in ("config.json", "generation_config.json"):
        source = base_model / filename
        if not source.exists():
            if filename == "config.json":
                raise FileNotFoundError(f"Missing base model config: {source}")
            continue
        destination = output_dir / filename
        temporary = destination.with_name(f".{filename}.tmp")
        shutil.copyfile(source, temporary)
        temporary.replace(destination)


def normalize_saved_tokenizer_config(output_dir: Path) -> bool:
    """Migrate legacy Processor.save_pretrained special-token schema."""
    config_path = output_dir / "tokenizer_config.json"
    if not config_path.exists():
        return False
    config = json.loads(config_path.read_text(encoding="utf-8"))
    extra_tokens = config.get("extra_special_tokens")
    if not isinstance(extra_tokens, list):
        return False
    existing = config.get("additional_special_tokens")
    if existing is not None and existing != extra_tokens:
        raise ValueError(
            "tokenizer config has conflicting extra_special_tokens and "
            "additional_special_tokens"
        )
    config["additional_special_tokens"] = extra_tokens
    config["extra_special_tokens"] = {}
    temporary = config_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(config_path)
    return True


def output_looks_complete(output_dir: Path) -> bool:
    if not output_dir.exists():
        return False
    has_config = (output_dir / "config.json").exists()
    has_weights = any(output_dir.glob("*.safetensors")) or any(
        output_dir.glob("pytorch_model*.bin")
    )
    return has_config and has_weights


def parse_dtype(value: str) -> torch.dtype:
    if value == "auto":
        return torch.bfloat16
    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    try:
        return mapping[value]
    except KeyError as e:
        raise SystemExit(f"Unsupported --torch-dtype: {value}") from e


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge a PEFT LoRA checkpoint into a full HF model directory."
    )
    parser.add_argument(
        "--adapter-checkpoint",
        type=Path,
        required=True,
        help="Path to a PEFT LoRA checkpoint directory, e.g. checkpoint-50.",
    )
    parser.add_argument(
        "--base-model",
        type=Path,
        default=None,
        help="Optional base model path. Defaults to adapter_config base_model_name_or_path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for the merged full HF model.",
    )
    parser.add_argument(
        "--torch-dtype",
        choices=["auto", "bfloat16", "float16", "float32"],
        default="bfloat16",
    )
    parser.add_argument(
        "--device-map",
        default="auto",
        help="HF device_map for loading the base model. Use 'cpu' for CPU merge.",
    )
    parser.add_argument(
        "--allow-remote-code-download",
        action="store_true",
        help="Allow transformers to fetch remote code/files if not cached locally.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite an existing output directory.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    adapter_checkpoint = args.adapter_checkpoint.resolve()
    output_dir = args.output_dir.resolve()

    if output_looks_complete(output_dir) and not args.overwrite:
        print(f"Merged model already exists, skipping: {output_dir}")
        return

    if output_dir.exists():
        if not args.overwrite:
            raise SystemExit(
                f"Output directory exists but does not look complete: {output_dir}. "
                "Use --overwrite to rebuild it."
            )
        shutil.rmtree(output_dir)

    adapter_config = load_adapter_config(adapter_checkpoint)
    base_model = args.base_model
    if base_model is None:
        base_model_value = adapter_config.get("base_model_name_or_path")
        if not base_model_value:
            raise SystemExit(
                "adapter_config.json does not contain base_model_name_or_path; "
                "pass --base-model explicitly."
            )
        base_model = Path(str(base_model_value))
    base_model = base_model.resolve()

    print(f"Loading base model: {base_model}")
    print(f"Loading adapter: {adapter_checkpoint}")
    print(f"Writing merged model: {output_dir}")

    transformers = import_transformers()
    PeftModel = import_peft()
    cls = model_class(transformers)
    local_files_only = not args.allow_remote_code_download
    dtype = parse_dtype(args.torch_dtype)
    device_map = None if args.device_map == "none" else args.device_map

    processor = transformers.AutoProcessor.from_pretrained(
        str(base_model),
        trust_remote_code=True,
        local_files_only=local_files_only,
    )
    base = cls.from_pretrained(
        str(base_model),
        trust_remote_code=True,
        local_files_only=local_files_only,
        torch_dtype=dtype,
        device_map=device_map,
    )
    model = PeftModel.from_pretrained(
        base,
        str(adapter_checkpoint),
        local_files_only=local_files_only,
    )
    merged = model.merge_and_unload()
    output_dir.mkdir(parents=True, exist_ok=True)
    save_pretrained_without_optional_parallel_unwrap(merged, output_dir)
    processor.save_pretrained(str(output_dir))
    copy_base_model_configs(base_model, output_dir)
    if normalize_saved_tokenizer_config(output_dir):
        print("Normalized legacy tokenizer special-token schema")
    print(f"Merged model saved: {output_dir}")


if __name__ == "__main__":
    main()
