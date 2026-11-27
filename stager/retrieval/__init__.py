"""Semantic retrieval cache, encoders, and navigation guidance for STAGER."""

from stager.retrieval.cache import (
    CACHE_FORMAT_VERSION,
    RetrievalCacheError,
    RetrievalCacheMetadata,
    SlideRetrievalCache,
    load_retrieval_cache,
)
from stager.retrieval.overlay import RetrievalOverlayRenderer
from stager.retrieval.prior import (
    DynamicRetrievalPrior,
    RetrievalPriorProtocol,
    RetrievalProposal,
    RetrievalSessionProtocol,
)
from stager.retrieval.query import build_evidence_retrieval_query, build_retrieval_query

__all__ = [
    "CACHE_FORMAT_VERSION",
    "DynamicRetrievalPrior",
    "RetrievalCacheError",
    "RetrievalCacheMetadata",
    "RetrievalOverlayRenderer",
    "RetrievalPriorProtocol",
    "RetrievalProposal",
    "RetrievalSessionProtocol",
    "SlideRetrievalCache",
    "build_retrieval_query",
    "build_evidence_retrieval_query",
    "load_retrieval_cache",
]
