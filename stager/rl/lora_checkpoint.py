"""Export and label lightweight PEFT adapters from VeRL FSDP checkpoints."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any

import torch

try:
    from torch.distributed.tensor import DTensor
except ImportError:  # pragma: no cover - torch < 2.5 compatibility
    from torch.distributed._tensor import DTensor
from peft import LoraConfig, PeftConfig
from safetensors import safe_open
from safetensors.torch import save_file


_LORA_KEY = re.compile(r"^(?P<module>.+)\.lora_(?P<side>A|B)\.default\.weight$")


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def _adapter_key(checkpoint_key: str) -> str | None:
    match = _LORA_KEY.fullmatch(checkpoint_key)
    if match is None:
        return None
    return f"{match.group('module')}.lora_{match.group('side')}.weight"


def validate_lora_artifact(path: str | Path) -> dict[str, Any]:
    """Validate the files and paired A/B tensor keys of one exported adapter."""

    adapter_dir = Path(path)
    config_path = adapter_dir / "adapter_config.json"
    model_path = adapter_dir / "adapter_model.safetensors"
    manifest_path = adapter_dir / "export_manifest.json"
    for required in (config_path, model_path, manifest_path):
        if not required.is_file():
            raise FileNotFoundError(f"Incomplete LoRA artifact; missing {required}")

    config = PeftConfig.from_pretrained(adapter_dir)
    if str(config.peft_type).upper().split(".")[-1] != "LORA":
        raise ValueError(f"Expected a LoRA PEFT config: {config_path}")

    with safe_open(model_path, framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
    a_modules = {
        key.removesuffix(".lora_A.weight")
        for key in keys
        if key.endswith(".lora_A.weight")
    }
    b_modules = {
        key.removesuffix(".lora_B.weight")
        for key in keys
        if key.endswith(".lora_B.weight")
    }
    if not keys or a_modules != b_modules:
        raise ValueError("Exported LoRA tensor keys do not contain complete A/B pairs")

    manifest = _read_json(manifest_path)
    if manifest.get("tensor_count") != len(keys):
        raise ValueError("LoRA export manifest tensor_count does not match safetensors")
    return manifest


def _merge_lora_tensor_shards(
    values: list[torch.Tensor], checkpoint_key: str
) -> torch.Tensor:
    """Reconstruct one LoRA tensor from VeRL FSDP state-dict shards."""

    if not values:
        raise ValueError(f"No FSDP shards found for LoRA tensor: {checkpoint_key}")
    first = values[0]
    if isinstance(first, DTensor):
        if not all(isinstance(value, DTensor) for value in values):
            raise TypeError(
                f"Mixed DTensor/plain shards for LoRA tensor: {checkpoint_key}"
            )
        placements = tuple(first.placements)
        mesh_names = getattr(first.device_mesh, "mesh_dim_names", None)
        if mesh_names:
            placements = tuple(
                placement
                for name, placement in zip(mesh_names, placements, strict=True)
                if name not in {"dp", "ddp"}
            )
        if len(placements) != 1:
            raise NotImplementedError(
                f"Unsupported FSDP placement for LoRA tensor {checkpoint_key}: "
                f"{placements}"
            )
        if any(
            tuple(value.placements) != tuple(first.placements) for value in values
        ):
            raise ValueError(
                f"Inconsistent FSDP placements for LoRA tensor: {checkpoint_key}"
            )
        placement = placements[0]
        local_tensors = [value._local_tensor for value in values]
        if placement.is_replicate():
            merged = local_tensors[0]
        elif placement.is_shard():
            merged = torch.cat(local_tensors, dim=placement.dim)
        else:
            raise NotImplementedError(
                f"Unsupported FSDP placement for LoRA tensor {checkpoint_key}: "
                f"{placement}"
            )
    else:
        if not all(isinstance(value, torch.Tensor) for value in values):
            raise TypeError(f"LoRA state is not a tensor: {checkpoint_key}")
        merged = values[0] if len(values) == 1 else torch.cat(values, dim=0)
    return merged.detach().cpu().contiguous()


def export_lora_from_fsdp_checkpoint(
    actor_checkpoint: str | Path,
    export_root: str | Path,
    *,
    base_model_path: str,
    global_step: int,
    lora_dropout: float = 0.0,
) -> Path:
    """Export a PEFT adapter from one or more VeRL FSDP actor shards.

    Model files are memory mapped and only LoRA tensors are materialized. This
    avoids reconstructing or writing the frozen base model for multi-rank runs.
    """

    actor_dir = Path(actor_checkpoint)
    fsdp_config = _read_json(actor_dir / "fsdp_config.json")
    world_size = int(fsdp_config.get("world_size", 0))
    if world_size < 1:
        raise ValueError(f"Invalid FSDP world_size={world_size} in {actor_dir}")

    source_models = [
        actor_dir / f"model_world_size_{world_size}_rank_{rank}.pt"
        for rank in range(world_size)
    ]
    meta_path = actor_dir / "lora_train_meta.json"
    missing = [path for path in [*source_models, meta_path] if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Actor checkpoint lacks FSDP shard(s) or LoRA metadata: "
            + ", ".join(map(str, missing))
        )
    train_meta = _read_json(meta_path)

    export_root_path = Path(export_root)
    destination = export_root_path / f"global_step_{int(global_step)}"
    if destination.exists():
        manifest = validate_lora_artifact(destination)
        if int(manifest.get("global_step", -1)) != int(global_step):
            raise ValueError(
                f"Existing adapter has the wrong global step: {destination}"
            )
        return destination

    export_root_path.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".global_step_{global_step}.", dir=export_root_path)
    )
    try:
        # These are trusted checkpoints produced by this run. mmap keeps the
        # frozen base tensors file-backed while the small LoRA tensors are read.
        states = [
            torch.load(path, map_location="cpu", mmap=True, weights_only=False)
            for path in source_models
        ]
        adapter_state: dict[str, torch.Tensor] = {}
        target_modules: set[str] = set()
        for checkpoint_key in states[0]:
            adapter_key = _adapter_key(checkpoint_key)
            if adapter_key is None:
                continue
            try:
                values = [state[checkpoint_key] for state in states]
            except KeyError as error:
                raise KeyError(
                    f"FSDP shard is missing LoRA tensor: {checkpoint_key}"
                ) from error
            adapter_state[adapter_key] = _merge_lora_tensor_shards(
                values, checkpoint_key
            )
            target_modules.add(
                checkpoint_key.split(".lora_", 1)[0].rsplit(".", 1)[-1]
            )

        if not adapter_state:
            raise ValueError(
                f"No default-adapter LoRA tensors found in {source_models}"
            )

        a_modules = {
            key.removesuffix(".lora_A.weight")
            for key in adapter_state
            if key.endswith(".lora_A.weight")
        }
        b_modules = {
            key.removesuffix(".lora_B.weight")
            for key in adapter_state
            if key.endswith(".lora_B.weight")
        }
        if a_modules != b_modules:
            raise ValueError("FSDP checkpoint has incomplete LoRA A/B tensor pairs")
        expected_rank = int(train_meta["r"])
        for module in sorted(a_modules):
            lora_a = adapter_state[f"{module}.lora_A.weight"]
            lora_b = adapter_state[f"{module}.lora_B.weight"]
            if (
                lora_a.ndim != 2
                or lora_b.ndim != 2
                or lora_a.shape[0] != expected_rank
                or lora_b.shape[1] != expected_rank
            ):
                raise ValueError(
                    f"Reconstructed LoRA rank mismatch for {module}: "
                    f"A={tuple(lora_a.shape)}, B={tuple(lora_b.shape)}, "
                    f"expected rank={expected_rank}"
                )

        config = LoraConfig(
            r=expected_rank,
            lora_alpha=int(train_meta["lora_alpha"]),
            lora_dropout=float(lora_dropout),
            target_modules=sorted(target_modules),
            bias="none",
            task_type=str(train_meta.get("task_type", "CAUSAL_LM")),
            inference_mode=True,
        )
        config.base_model_name_or_path = str(base_model_path)
        config.save_pretrained(temporary)
        save_file(
            adapter_state,
            temporary / "adapter_model.safetensors",
            metadata={"format": "pt"},
        )

        dtype_counts: dict[str, int] = {}
        for tensor in adapter_state.values():
            dtype = str(tensor.dtype)
            dtype_counts[dtype] = dtype_counts.get(dtype, 0) + 1
        manifest = {
            "format": "peft_lora",
            "global_step": int(global_step),
            "base_model_name_or_path": str(base_model_path),
            "source_actor_checkpoint": str(actor_dir.resolve()),
            "source_model_files": [path.name for path in source_models],
            "source_model_size_bytes": sum(
                path.stat().st_size for path in source_models
            ),
            "tensor_count": len(adapter_state),
            "parameter_count": sum(
                tensor.numel() for tensor in adapter_state.values()
            ),
            "tensor_bytes": sum(
                tensor.numel() * tensor.element_size()
                for tensor in adapter_state.values()
            ),
            "dtype_tensor_counts": dtype_counts,
            "target_modules": sorted(target_modules),
            "world_size": world_size,
        }
        if world_size == 1:
            manifest["source_model_file"] = source_models[0].name
        _atomic_json(temporary / "export_manifest.json", manifest)
        validate_lora_artifact(temporary)
        os.rename(temporary, destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    finally:
        if "states" in locals():
            del states

    return destination
