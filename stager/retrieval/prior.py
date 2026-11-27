"""Dynamic cosine-similarity retrieval over cached image features."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from stager.retrieval.cache import RetrievalCacheError, load_retrieval_cache
from stager.retrieval.encoder import (
    RetrievalEncoder,
    RetrievalEncoderName,
    create_retrieval_encoder,
    default_retrieval_model,
)
from stager.slides.primitives import Region
from stager.slides.types import WSIMetadata


@dataclass(frozen=True)
class RetrievalProposal:
    """One ranked retrieval proposal in Level-0 coordinates."""

    rank: int
    score: float
    region: Region


class RetrievalSessionProtocol(Protocol):
    def retrieve(self, query: str) -> list[RetrievalProposal]: ...


class RetrievalPriorProtocol(Protocol):
    def prepare_slide(
        self, wsi_path: str | Path, metadata: WSIMetadata
    ) -> RetrievalSessionProtocol: ...


@dataclass
class _SlideRetrievalSession:
    encoder: RetrievalEncoder
    embeddings: np.ndarray
    bboxes: np.ndarray
    top_k: int

    def retrieve(self, query: str) -> list[RetrievalProposal]:
        text_embedding = np.asarray(self.encoder.encode_text(query), dtype=np.float32)
        if (
            text_embedding.ndim != 1
            or text_embedding.shape[0] != self.embeddings.shape[1]
        ):
            raise RetrievalCacheError(
                "Text embedding dimension does not match cached image embeddings"
            )
        norm = float(np.linalg.norm(text_embedding))
        if not np.isfinite(norm) or norm <= 0.0:
            raise RetrievalCacheError("Text encoder returned an invalid embedding")
        normalized_text = text_embedding / norm
        image_norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        if np.any(image_norms <= 0.0):
            raise RetrievalCacheError("Retrieval cache contains zero-norm embeddings")
        similarities = (self.embeddings / image_norms) @ normalized_text
        # Stable sorting makes equal scores deterministic in cache order.
        effective_k = min(self.top_k, len(similarities))
        indices = np.argsort(-similarities, kind="stable")[:effective_k]
        proposals: list[RetrievalProposal] = []
        for rank, index in enumerate(indices, start=1):
            x, y, width, height = (int(value) for value in self.bboxes[index])
            proposals.append(
                RetrievalProposal(
                    rank=rank,
                    score=float(similarities[index]),
                    region=Region(x=x, y=y, width=width, height=height),
                )
            )
        return proposals


class DynamicRetrievalPrior:
    """Shared text encoder plus per-slide image-feature cache loader."""

    def __init__(
        self,
        *,
        cache_root: str | Path,
        plip_model: str | None = None,
        device: str = "cpu",
        top_k: int = 25,
        encoder: RetrievalEncoder | None = None,
        encoder_name: RetrievalEncoderName = "plip",
        model_name: str | None = None,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        self.cache_root = Path(cache_root)
        self.encoder_name = encoder_name
        self.model_name = str(
            model_name or plip_model or default_retrieval_model(encoder_name)
        )
        # Kept for callers that still inspect the legacy attribute.
        self.plip_model = self.model_name
        self.top_k = top_k
        self.encoder = encoder or create_retrieval_encoder(
            encoder_name,
            self.model_name,
            device=device,
        )

    def prepare_slide(
        self, wsi_path: str | Path, metadata: WSIMetadata
    ) -> RetrievalSessionProtocol:
        cache = load_retrieval_cache(
            self.cache_root,
            wsi_path,
            slide_metadata=metadata,
            encoder_name=self.encoder_name,
            model_name=self.model_name,
        )
        return _SlideRetrievalSession(
            encoder=self.encoder,
            embeddings=cache.embeddings,
            bboxes=cache.bboxes,
            top_k=self.top_k,
        )
