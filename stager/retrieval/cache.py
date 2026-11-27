"""Safe, versioned storage for per-slide retrieval features."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, Field, model_validator

from stager.slides.types import WSIMetadata

CACHE_FORMAT_VERSION = 2
EMBEDDINGS_FILENAME = "embeddings.npy"
BBOXES_FILENAME = "bboxes.npy"
METADATA_FILENAME = "metadata.json"


class RetrievalCacheError(RuntimeError):
    """Raised when a retrieval cache is missing, stale, or invalid."""


class RetrievalCacheMetadata(BaseModel):
    """Self-describing metadata stored alongside numpy arrays."""

    format_version: int = CACHE_FORMAT_VERSION
    complete: bool = True
    slide_name: str
    source_size: int = Field(ge=0)
    source_mtime_ns: int = Field(ge=0)
    slide_width: int = Field(gt=0)
    slide_height: int = Field(gt=0)
    patch_size: int = Field(gt=0)
    stride: int = Field(gt=0)
    coordinate_method: str
    segmentation_level: int = Field(ge=0)
    segmentation_downsample: tuple[float, float]
    use_padding: bool
    encoder_name: str = "plip"
    model_name: str | None = None
    plip_model: str | None = None
    embedding_dtype: str
    embedding_shape: tuple[int, int]
    bbox_dtype: str
    bbox_shape: tuple[int, int]

    @model_validator(mode="after")
    def _validate_encoder_model(self) -> RetrievalCacheMetadata:
        if self.model_name is None and self.plip_model is None:
            raise ValueError("retrieval encoder model name is required")
        return self

    @property
    def resolved_model_name(self) -> str:
        """Return the generic model name, including legacy PLIP caches."""
        return self.model_name or self.plip_model or ""


@dataclass(frozen=True)
class SlideRetrievalCache:
    """Memory-mapped embeddings and aligned Level-0 bounding boxes."""

    metadata: RetrievalCacheMetadata
    embeddings: npt.NDArray[np.float32]
    bboxes: npt.NDArray[np.int64]


def cache_directory(cache_root: str | Path, wsi_path: str | Path) -> Path:
    """Resolve the per-slide cache directory using the slide stem."""
    return Path(cache_root) / Path(wsi_path).stem


def _read_metadata(path: Path) -> RetrievalCacheMetadata:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return RetrievalCacheMetadata.model_validate(raw)
    except Exception as exc:
        raise RetrievalCacheError(
            f"Invalid retrieval metadata at {path}: {exc}"
        ) from exc


def load_retrieval_cache(
    cache_root: str | Path,
    wsi_path: str | Path,
    *,
    slide_metadata: WSIMetadata | None = None,
    encoder_name: str | None = None,
    model_name: str | None = None,
    plip_model: str | None = None,
    validate_source_fingerprint: bool = True,
) -> SlideRetrievalCache:
    """Load and validate a slide cache without enabling pickle."""
    slide_path = Path(wsi_path)
    directory = cache_directory(cache_root, slide_path)
    metadata_path = directory / METADATA_FILENAME
    embeddings_path = directory / EMBEDDINGS_FILENAME
    bboxes_path = directory / BBOXES_FILENAME

    for path in (metadata_path, embeddings_path, bboxes_path):
        if not path.is_file():
            raise RetrievalCacheError(f"Retrieval cache file is missing: {path}")

    metadata = _read_metadata(metadata_path)
    if metadata.format_version != CACHE_FORMAT_VERSION or not metadata.complete:
        raise RetrievalCacheError(
            f"Unsupported or incomplete retrieval cache at {directory}"
        )
    if metadata.slide_name != slide_path.name:
        raise RetrievalCacheError(
            f"Retrieval cache slide mismatch: expected {slide_path.name!r}, "
            f"found {metadata.slide_name!r}"
        )
    expected_encoder = encoder_name or ("plip" if plip_model is not None else None)
    expected_model = model_name or plip_model
    if expected_encoder is not None and metadata.encoder_name != expected_encoder:
        raise RetrievalCacheError(
            "Retrieval cache encoder mismatch: "
            f"expected {expected_encoder!r}, found {metadata.encoder_name!r}"
        )
    if (
        expected_model is not None
        and metadata.resolved_model_name != str(expected_model)
    ):
        raise RetrievalCacheError(
            "Retrieval cache model mismatch: "
            f"expected {expected_model!r}, found {metadata.resolved_model_name!r}"
        )
    if slide_metadata is not None and (
        metadata.slide_width != slide_metadata.width
        or metadata.slide_height != slide_metadata.height
    ):
        raise RetrievalCacheError(
            "Retrieval cache slide dimensions do not match the current WSI"
        )
    if validate_source_fingerprint:
        stat = slide_path.stat()
        if (
            metadata.source_size != stat.st_size
            or metadata.source_mtime_ns != stat.st_mtime_ns
        ):
            raise RetrievalCacheError(
                "Retrieval cache is stale: WSI size or modification time changed"
            )

    try:
        embeddings = np.load(embeddings_path, mmap_mode="r", allow_pickle=False)
        bboxes = np.load(bboxes_path, mmap_mode="r", allow_pickle=False)
    except Exception as exc:
        raise RetrievalCacheError(
            f"Unable to load retrieval arrays from {directory}: {exc}"
        ) from exc

    if embeddings.shape != metadata.embedding_shape or embeddings.ndim != 2:
        raise RetrievalCacheError("Retrieval embedding shape does not match metadata")
    if bboxes.shape != metadata.bbox_shape or bboxes.ndim != 2 or bboxes.shape[1] != 4:
        raise RetrievalCacheError("Retrieval bbox shape does not match metadata")
    if embeddings.shape[0] != bboxes.shape[0]:
        raise RetrievalCacheError("Retrieval embeddings and bboxes are not aligned")
    if (
        str(embeddings.dtype) != metadata.embedding_dtype
        or embeddings.dtype != np.float32
    ):
        raise RetrievalCacheError("Retrieval embeddings must be float32")
    if str(bboxes.dtype) != metadata.bbox_dtype or bboxes.dtype != np.int64:
        raise RetrievalCacheError("Retrieval bboxes must be int64")
    if embeddings.shape[0] == 0:
        raise RetrievalCacheError("Retrieval cache contains no patches")
    if not np.isfinite(embeddings).all():
        raise RetrievalCacheError("Retrieval embeddings contain non-finite values")

    if slide_metadata is not None:
        x, y, width, height = (bboxes[:, i] for i in range(4))
        invalid_bounds = (
            np.any(x < 0)
            or np.any(y < 0)
            or np.any(width != metadata.patch_size)
            or np.any(height != metadata.patch_size)
            or np.any(x >= slide_metadata.width)
            or np.any(y >= slide_metadata.height)
        )
        if not metadata.use_padding:
            invalid_bounds = (
                invalid_bounds
                or np.any(x + width > slide_metadata.width)
                or np.any(y + height > slide_metadata.height)
            )
        if invalid_bounds:
            raise RetrievalCacheError("Retrieval cache contains out-of-bounds bboxes")

    return SlideRetrievalCache(
        metadata=metadata,
        embeddings=embeddings,
        bboxes=bboxes,
    )
