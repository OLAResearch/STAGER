"""Small invariants shared by live and mocked multi-turn rollouts."""

from __future__ import annotations

from collections.abc import Sequence


def validate_response_alignment(response_ids: Sequence[int], response_mask: Sequence[int]) -> None:
    if len(response_ids) != len(response_mask):
        raise ValueError("response token IDs and policy/environment mask are misaligned")
    if any(value not in (0, 1) for value in response_mask):
        raise ValueError("response_mask values must be 0 (environment) or 1 (policy)")
