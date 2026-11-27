"""Offline WSI patch extraction and retrieval image-feature caching."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from threading import Lock, local
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
from tqdm import tqdm

from stager.retrieval.cache import (
    BBOXES_FILENAME,
    CACHE_FORMAT_VERSION,
    EMBEDDINGS_FILENAME,
    METADATA_FILENAME,
    RetrievalCacheError,
    RetrievalCacheMetadata,
    cache_directory,
    load_retrieval_cache,
)
from stager.retrieval.clam_coordinates import (
    CLAM_COORDINATE_METHOD,
    CLAM_USE_PADDING,
    generate_clam_patch_regions,
)
from stager.retrieval.encoder import create_retrieval_encoder
from stager.slides.exceptions import WSIError
from stager.slides.primitives import Region
from stager.slides.reader import SUPPORTED_EXTENSIONS, WSIReader
from stager.slides.types import WSIMetadata

DEFAULT_PATCH_SIZE = 4096
DEFAULT_STRIDE = 4096


class OfflineImageEncoder(Protocol):
    encoder_name: str
    model_name: str

    def preprocess_image(self, image: Any) -> Any: ...

    def encode_preprocessed_images(
        self, tensors: list[Any]
    ) -> npt.NDArray[np.float32]: ...


def discover_wsi_paths(input_path: str | Path) -> list[Path]:
    """Discover one WSI or recursively enumerate a directory."""
    path = Path(input_path)
    if path.is_file():
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported WSI extension: {path.suffix}")
        return [path.resolve()]
    if not path.is_dir():
        raise ValueError(f"Input path does not exist: {path}")
    paths = sorted(
        candidate.resolve()
        for candidate in path.rglob("*")
        if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not paths:
        raise ValueError(f"No supported WSI files found under {path}")
    stems: dict[str, Path] = {}
    for candidate in paths:
        previous = stems.get(candidate.stem)
        if previous is not None:
            raise ValueError(
                "Duplicate slide stem would collide in the retrieval cache: "
                f"{previous} and {candidate}"
            )
        stems[candidate.stem] = candidate
    return paths


class NoTissuePatchesError(RetrievalCacheError):
    """Raised when CLAM produces no patch coordinates for one slide."""


def _expected_metadata(
    *,
    wsi_path: Path,
    slide_metadata: WSIMetadata,
    encoder_name: str,
    model_name: str,
    patch_size: int,
    stride: int,
    segmentation_level: int,
    segmentation_downsample: tuple[float, float],
    embedding_shape: tuple[int, int],
    bbox_shape: tuple[int, int],
) -> RetrievalCacheMetadata:
    stat = wsi_path.stat()
    return RetrievalCacheMetadata(
        format_version=CACHE_FORMAT_VERSION,
        complete=True,
        slide_name=wsi_path.name,
        source_size=stat.st_size,
        source_mtime_ns=stat.st_mtime_ns,
        slide_width=slide_metadata.width,
        slide_height=slide_metadata.height,
        patch_size=patch_size,
        stride=stride,
        coordinate_method=CLAM_COORDINATE_METHOD,
        segmentation_level=segmentation_level,
        segmentation_downsample=segmentation_downsample,
        use_padding=CLAM_USE_PADDING,
        encoder_name=encoder_name,
        model_name=model_name,
        embedding_dtype="float32",
        embedding_shape=embedding_shape,
        bbox_dtype="int64",
        bbox_shape=bbox_shape,
    )


def _cache_matches_request(
    *,
    output_dir: Path,
    wsi_path: Path,
    slide_metadata: WSIMetadata,
    encoder_name: str,
    model_name: str,
    patch_size: int,
    stride: int,
) -> bool:
    try:
        cache = load_retrieval_cache(
            output_dir,
            wsi_path,
            slide_metadata=slide_metadata,
            encoder_name=encoder_name,
            model_name=model_name,
        )
    except (RetrievalCacheError, OSError):
        return False
    metadata = cache.metadata
    return (
        metadata.patch_size == patch_size
        and metadata.stride == stride
        and metadata.coordinate_method == CLAM_COORDINATE_METHOD
        and metadata.use_padding is CLAM_USE_PADDING
    )


def _prefetch_preprocessed_tensors(  # noqa: PLR0913
    slide_path: Path,
    regions: list[Region],
    encoder: OfflineImageEncoder,
    *,
    num_workers: int,
    batch_size: int,
    prefetch_batches: int,
) -> Iterator[Any]:
    """Read and preprocess patches concurrently with bounded ordered output."""
    worker_state = local()
    readers: list[WSIReader] = []
    readers_lock = Lock()

    def load_region(region: Region) -> Any:
        reader = getattr(worker_state, "reader", None)
        if reader is None:
            reader = WSIReader(slide_path)
            worker_state.reader = reader
            with readers_lock:
                readers.append(reader)
        patch = reader.read_region(
            (region.x, region.y),
            level=0,
            size=(region.width, region.height),
        )
        return encoder.preprocess_image(patch)

    region_iterator = iter(regions)
    max_pending = max(num_workers, batch_size * prefetch_batches)
    pending: deque[Future[Any]] = deque()
    try:
        with ThreadPoolExecutor(
            max_workers=num_workers,
            thread_name_prefix="retrieval-patch",
        ) as executor:
            for _ in range(max_pending):
                region = next(region_iterator, None)
                if region is None:
                    break
                pending.append(executor.submit(load_region, region))

            while pending:
                yield pending.popleft().result()
                region = next(region_iterator, None)
                if region is not None:
                    pending.append(executor.submit(load_region, region))
    finally:
        for reader in readers:
            reader.close()


def preprocess_slide(  # noqa: PLR0913
    wsi_path: str | Path,
    *,
    output_dir: str | Path,
    encoder: OfflineImageEncoder,
    batch_size: int = 256,
    patch_size: int = DEFAULT_PATCH_SIZE,
    stride: int = DEFAULT_STRIDE,
    num_workers: int = 0,
    prefetch_batches: int = 2,
    overwrite: bool = False,
) -> Path:
    """Precompute normalized retrieval embeddings and aligned bboxes for one WSI."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if num_workers < 0:
        raise ValueError("num_workers must be non-negative")
    if prefetch_batches <= 0:
        raise ValueError("prefetch_batches must be positive")
    slide_path = Path(wsi_path).resolve()
    cache_root = Path(output_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    target = cache_directory(cache_root, slide_path)

    with WSIReader(slide_path) as reader:
        metadata = reader.get_metadata()
        if target.exists() and not overwrite:
            if _cache_matches_request(
                output_dir=cache_root,
                wsi_path=slide_path,
                slide_metadata=metadata,
                encoder_name=encoder.encoder_name,
                model_name=encoder.model_name,
                patch_size=patch_size,
                stride=stride,
            ):
                return target
            raise RetrievalCacheError(
                f"Retrieval cache already exists but does not match: {target}. "
                "Use --overwrite to rebuild it."
            )

        coordinate_result = generate_clam_patch_regions(
            reader,
            metadata,
            patch_size=patch_size,
            stride=stride,
        )
        regions = list(coordinate_result.regions)
        if not regions:
            raise NoTissuePatchesError(
                f"No CLAM tissue patches found for {slide_path}"
            )

        embedding_batches: list[npt.NDArray[np.float32]] = []
        tensor_batch: list[Any] = []
        if num_workers:
            tensors = _prefetch_preprocessed_tensors(
                slide_path,
                regions,
                encoder,
                num_workers=num_workers,
                batch_size=batch_size,
                prefetch_batches=prefetch_batches,
            )
        else:
            tensors = (
                encoder.preprocess_image(
                    reader.read_region(
                        (region.x, region.y),
                        level=0,
                        size=(region.width, region.height),
                    )
                )
                for region in regions
            )
        try:
            for tensor in tqdm(
                tensors,
                total=len(regions),
                desc=slide_path.stem,
                unit="patch",
            ):
                tensor_batch.append(tensor)
                if len(tensor_batch) == batch_size:
                    embedding_batches.append(
                        np.asarray(
                            encoder.encode_preprocessed_images(tensor_batch),
                            dtype=np.float32,
                        )
                    )
                    tensor_batch.clear()
        finally:
            close_tensors = getattr(tensors, "close", None)
            if close_tensors is not None:
                close_tensors()
        if tensor_batch:
            embedding_batches.append(
                np.asarray(
                    encoder.encode_preprocessed_images(tensor_batch),
                    dtype=np.float32,
                )
            )

    embeddings = np.concatenate(embedding_batches, axis=0).astype(np.float32)
    bboxes = np.asarray(
        [[r.x, r.y, r.width, r.height] for r in regions], dtype=np.int64
    )
    if embeddings.ndim != 2 or embeddings.shape[0] != len(regions):
        raise RetrievalCacheError(
            "retrieval encoder returned an unexpected embedding shape"
        )
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if np.any(~np.isfinite(norms)) or np.any(norms <= 0.0):
        raise RetrievalCacheError(
            "retrieval encoder returned invalid image embeddings"
        )
    embeddings = np.asarray(embeddings / norms, dtype=np.float32)
    cache_metadata = _expected_metadata(
        wsi_path=slide_path,
        slide_metadata=metadata,
        encoder_name=encoder.encoder_name,
        model_name=encoder.model_name,
        patch_size=patch_size,
        stride=stride,
        segmentation_level=coordinate_result.segmentation_level,
        segmentation_downsample=coordinate_result.segmentation_downsample,
        embedding_shape=embeddings.shape,
        bbox_shape=bboxes.shape,
    )

    temp_dir = Path(tempfile.mkdtemp(prefix=f".{slide_path.stem}.", dir=cache_root))
    try:
        np.save(temp_dir / EMBEDDINGS_FILENAME, embeddings, allow_pickle=False)
        np.save(temp_dir / BBOXES_FILENAME, bboxes, allow_pickle=False)
        (temp_dir / METADATA_FILENAME).write_text(
            json.dumps(cache_metadata.model_dump(mode="json"), indent=2),
            encoding="utf-8",
        )
        if target.exists():
            shutil.rmtree(target)
        os.replace(temp_dir, target)
    except Exception:
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        raise
    return target


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Precompute 4096x4096 tissue-patch retrieval embeddings for GIANT"
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--encoder", choices=("plip", "conch"), default="plip")
    parser.add_argument("--model", default=None)
    parser.add_argument(
        "--plip-model",
        default=None,
        help="Legacy alias for --model when --encoder=plip",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--prefetch-batches", type=int, default=2)
    parser.add_argument("--patch-size", type=int, default=DEFAULT_PATCH_SIZE)
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--skip-unreadable",
        action="store_true",
        help="Log and skip slides that cannot be opened or read",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    paths = discover_wsi_paths(args.input)
    if args.model is not None and args.plip_model is not None:
        raise ValueError("Use only one of --model and --plip-model")
    if args.encoder != "plip" and args.plip_model is not None:
        raise ValueError("--plip-model can only be used with --encoder=plip")
    encoder = create_retrieval_encoder(
        args.encoder,
        args.model or args.plip_model,
        device=args.device,
    )
    completed = 0
    no_tissue: list[Path] = []
    unreadable: list[tuple[Path, str]] = []
    for path in paths:
        try:
            target = preprocess_slide(
                path,
                output_dir=args.output_dir,
                encoder=encoder,
                batch_size=args.batch_size,
                patch_size=args.patch_size,
                stride=args.stride,
                num_workers=args.num_workers,
                prefetch_batches=args.prefetch_batches,
                overwrite=args.overwrite,
            )
        except NoTissuePatchesError as exc:
            no_tissue.append(path)
            print(f"Skipped {path.name}: {exc}", file=sys.stderr)
            continue
        except WSIError as exc:
            if not args.skip_unreadable:
                raise
            unreadable.append((path, str(exc)))
            print(f"Skipped unreadable {path.name}: {exc}", file=sys.stderr)
            continue
        completed += 1
        print(f"Cached {path.name}: {target}")
    print(
        f"Finished: {completed} cached, "
        f"{len(no_tissue)} skipped with no CLAM patches, "
        f"{len(unreadable)} skipped as unreadable"
    )
    if unreadable:
        print("Unreadable slides:", file=sys.stderr)
        for path, error in unreadable:
            print(f"  {path}: {error}", file=sys.stderr)



if __name__ == "__main__":
    main()
