"""Padding-aware microbatch partitioning for padded transformer inputs."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class PaddedMicrobatchStats:
    sample_count: int
    microbatch_count: int
    actual_tokens: int
    padded_tokens: int
    max_padded_tokens: int
    min_batch_size: int
    max_batch_size: int
    oversize_singletons: int

    @property
    def padding_utilization(self) -> float:
        return self.actual_tokens / self.padded_tokens if self.padded_tokens else 1.0


def _length_bucket(length: int) -> int:
    """Return a power-of-two bucket identifier for a positive length."""

    if length <= 0:
        raise ValueError(f"sequence lengths must be positive, got {length}")
    return (length - 1).bit_length()


def _summarize_partitions(
    lengths: Sequence[int],
    partitions: Sequence[Sequence[int]],
    padded_token_budget: int,
) -> PaddedMicrobatchStats:
    padded_costs = [
        len(group) * max(lengths[index] for index in group) for group in partitions
    ]
    batch_sizes = [len(group) for group in partitions]
    return PaddedMicrobatchStats(
        sample_count=len(lengths),
        microbatch_count=len(partitions),
        actual_tokens=sum(lengths),
        padded_tokens=sum(padded_costs),
        max_padded_tokens=max(padded_costs),
        min_batch_size=min(batch_sizes),
        max_batch_size=max(batch_sizes),
        oversize_singletons=sum(
            1
            for group in partitions
            if len(group) == 1 and lengths[group[0]] > padded_token_budget
        ),
    )


def partition_by_padded_tokens(
    sequence_lengths: Sequence[int], padded_token_budget: int
) -> tuple[list[list[int]], PaddedMicrobatchStats]:
    """Partition samples while bounding ``batch_size * local_max_length``.

    Samples are first separated into power-of-two length buckets, then packed in
    descending length order. A sequence longer than the budget is retained as an
    explicit singleton so trajectory semantics are never changed.
    """

    if padded_token_budget <= 0:
        raise ValueError("padded_token_budget must be positive")
    lengths = [int(length) for length in sequence_lengths]
    if not lengths:
        raise ValueError("sequence_lengths must not be empty")

    buckets: dict[int, list[int]] = defaultdict(list)
    for index, length in enumerate(lengths):
        buckets[_length_bucket(length)].append(index)

    partitions: list[list[int]] = []
    for bucket in sorted(buckets, reverse=True):
        remaining = sorted(buckets[bucket], key=lambda index: (-lengths[index], index))
        offset = 0
        while offset < len(remaining):
            first_index = remaining[offset]
            longest = lengths[first_index]
            if longest > padded_token_budget:
                group_size = 1
            else:
                group_size = max(1, padded_token_budget // longest)
            partition = remaining[offset : offset + group_size]
            partitions.append(partition)
            offset += len(partition)

    stats = _summarize_partitions(lengths, partitions, padded_token_budget)
    return partitions, stats


def partition_by_padded_tokens_dp(
    sequence_lengths: Sequence[int],
    padded_token_budget: int,
    *,
    soft_token_target: int | None = None,
    min_padding_utilization: float = 0.8,
    target_count: int | None = None,
) -> tuple[list[list[int]], PaddedMicrobatchStats]:
    """Optimally partition length-sorted samples into contiguous groups.

    The primary objective is the fewest groups that fit the soft target while
    preserving a minimum global padding utilization. For an explicitly requested
    group count, the dynamic program instead minimizes total padded tokens. The
    hard budget still controls oversize reporting; samples longer than the soft
    target are retained as singletons.

    Sorting by ``(-length, original_index)`` and using contiguous groups keeps
    similarly sized samples together without the discontinuities introduced by
    fixed power-of-two bucket boundaries.
    """

    if padded_token_budget <= 0:
        raise ValueError("padded_token_budget must be positive")
    packing_target = (
        padded_token_budget
        if soft_token_target is None
        else int(soft_token_target)
    )
    if packing_target <= 0:
        raise ValueError("soft_token_target must be positive")
    if packing_target > padded_token_budget:
        raise ValueError(
            "soft_token_target cannot exceed padded_token_budget: "
            f"{packing_target} > {padded_token_budget}"
        )
    if not 0 < min_padding_utilization <= 1:
        raise ValueError("min_padding_utilization must be in (0, 1]")

    lengths = [int(length) for length in sequence_lengths]
    if not lengths:
        raise ValueError("sequence_lengths must not be empty")
    if any(length <= 0 for length in lengths):
        invalid = next(length for length in lengths if length <= 0)
        raise ValueError(f"sequence lengths must be positive, got {invalid}")
    if target_count is not None and not 1 <= target_count <= len(lengths):
        raise ValueError(
            f"target_count must be between 1 and {len(lengths)}, "
            f"got {target_count}"
        )

    ordered = sorted(
        range(len(lengths)), key=lambda index: (-lengths[index], index)
    )
    sample_count = len(ordered)
    # best[group_count][end] = (total padded tokens, group end offsets).
    best: list[dict[int, tuple[int, tuple[int, ...]]]] = [
        {} for _ in range(sample_count + 1)
    ]
    best[0][0] = (0, ())
    for group_count in range(1, sample_count + 1):
        for end in range(group_count, sample_count + 1):
            winner: tuple[int, tuple[int, ...]] | None = None
            for start in range(group_count - 1, end):
                previous = best[group_count - 1].get(start)
                if previous is None:
                    continue
                longest = lengths[ordered[start]]
                group_size = end - start
                padded_cost = group_size * longest
                if longest > packing_target:
                    feasible = group_size == 1
                else:
                    feasible = padded_cost <= packing_target
                if not feasible:
                    continue
                candidate = (
                    previous[0] + padded_cost,
                    previous[1] + (end,),
                )
                if winner is None or candidate < winner:
                    winner = candidate
            if winner is not None:
                best[group_count][end] = winner

    actual_tokens = sum(lengths)

    def is_acceptable(group_count: int) -> bool:
        result = best[group_count].get(sample_count)
        return result is not None and (
            actual_tokens / result[0] >= min_padding_utilization
        )

    if target_count is None:
        selected_count = next(
            count
            for count in range(1, sample_count + 1)
            if is_acceptable(count)
        )
    else:
        selected_count = target_count
        if sample_count not in best[selected_count]:
            raise ValueError(
                f"cannot partition {sample_count} samples into "
                f"{selected_count} groups with soft target {packing_target}"
            )
        if not is_acceptable(selected_count):
            padded_tokens = best[selected_count][sample_count][0]
            raise ValueError(
                f"best {selected_count}-group partition has padding utilization "
                f"{actual_tokens / padded_tokens:.3f}, below required "
                f"{min_padding_utilization:.3f}"
            )

    boundaries = best[selected_count][sample_count][1]
    partitions: list[list[int]] = []
    start = 0
    for end in boundaries:
        partitions.append(ordered[start:end])
        start = end

    stats = _summarize_partitions(lengths, partitions, padded_token_budget)
    return partitions, stats


def split_partitions_to_count(
    sequence_lengths: Sequence[int],
    partitions: Sequence[Sequence[int]],
    target_count: int,
    padded_token_budget: int,
) -> tuple[list[list[int]], PaddedMicrobatchStats]:
    """Deterministically split partitions to align FSDP rank step counts.

    Splitting can only reduce a partition's padded cost, so an existing padded
    budget remains valid. The highest-cost splittable group is bisected first;
    ties preserve the original deterministic order.
    """

    lengths = [int(length) for length in sequence_lengths]
    groups = [list(group) for group in partitions]
    if padded_token_budget <= 0:
        raise ValueError("padded_token_budget must be positive")
    if not lengths:
        raise ValueError("sequence_lengths must not be empty")
    if not groups or any(not group for group in groups):
        raise ValueError("partitions must contain non-empty groups")
    flattened = [index for group in groups for index in group]
    if sorted(flattened) != list(range(len(lengths))):
        raise ValueError("partitions must cover every sample exactly once")
    if target_count < len(groups):
        raise ValueError(
            f"target_count must be at least {len(groups)}, got {target_count}"
        )
    if target_count > len(lengths):
        raise ValueError(
            f"target_count cannot exceed sample count {len(lengths)}, got {target_count}"
        )

    while len(groups) < target_count:
        candidates = [
            (
                len(group) * max(lengths[index] for index in group),
                len(group),
                -position,
                position,
            )
            for position, group in enumerate(groups)
            if len(group) > 1
        ]
        if not candidates:
            raise ValueError(
                f"cannot split {len(groups)} singleton partitions to {target_count}"
            )
        position = max(candidates)[-1]
        group = groups[position]
        midpoint = (len(group) + 1) // 2
        groups[position : position + 1] = [group[:midpoint], group[midpoint:]]

    stats = _summarize_partitions(lengths, groups, padded_token_budget)
    return groups, stats
