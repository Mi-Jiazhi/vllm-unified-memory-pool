# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Producer page-table rows sent with a request's final prefill chunk (§5.2).

The consumer can name a producer request only once its handoff leaves the
engine, which follows the step that runs its final prefill chunk. Rows (and
an export hold) carried by that step's connector metadata therefore reach
every producer worker before any consumer can use them, without the blocking
collective_rpc that would otherwise follow the handoff.
"""

import os
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

from vllm.logger import init_logger

logger = init_logger(__name__)

_STATS_LOG_INTERVAL = int(os.environ.get("UNIFIED_KV_EARLY_INSTALL_LOG_INTERVAL", "64"))
# BlockPool.null_block: what remove_skipped_blocks leaves behind.
_NULL_BLOCK_ID = 0

Rows = tuple[tuple[int, ...], ...]


def as_rows(block_ids: Sequence[Sequence[int]]) -> Rows:
    return tuple(
        group if isinstance(group, tuple) else tuple(group) for group in block_ids
    )


def permute_rows(
    rows: Rows, swaps_by_group: Mapping[int, tuple[Sequence[int], Sequence[int]]]
) -> Rows:
    """Apply a C4A permutation's per-group page transpositions to rows."""
    permuted = [list(row) for row in rows]
    for group_id, (swap_a, swap_b) in swaps_by_group.items():
        row = permuted[group_id]
        for a, b in zip(swap_a, swap_b, strict=True):
            row[int(a)], row[int(b)] = row[int(b)], row[int(a)]
    return tuple(tuple(row) for row in permuted)


@dataclass(frozen=True)
class EarlyInstall:
    """What the final-chunk step sent for one producer request."""

    prefill_request_id: int
    rows: Rows
    export_held: bool


def compare_early_rows(
    early: Rows, handoff: Rows, fetch_groups: Collection[int]
) -> str:
    """Classify a request's handoff rows against the rows sent early.

    The handoff frees the blocks its window caches no longer need, so their
    rows differ from the early ones where the handoff holds the null block.
    The copy engine resolves only ``fetch_groups``, which free nothing.

    Returns:
        ``"same"``; ``"trimmed"`` if the only differences are such freed
        blocks outside ``fetch_groups``; otherwise ``"mismatch"``.
    """
    if len(early) != len(handoff):
        return "mismatch"
    result = "same"
    for group_id, (early_row, handoff_row) in enumerate(
        zip(early, handoff, strict=True)
    ):
        if early_row == handoff_row:
            continue
        if group_id in fetch_groups or len(early_row) != len(handoff_row):
            return "mismatch"
        if any(
            sent != kept and kept != _NULL_BLOCK_ID
            for sent, kept in zip(early_row, handoff_row, strict=True)
        ):
            return "mismatch"
        result = "trimmed"
    return result


@dataclass
class EarlyInstallStats:
    """Process-wide counters for UNIFIED_KV_EARLY_PEER_FETCH_INSTALL."""

    queued: int = 0
    handoffs: int = 0
    trimmed: int = 0
    mismatches: int = 0
    # Held for an export the handoff did not queue (cancelled next step).
    export_held_unused: int = 0
    # Exported without an early hold (pushed with the blocking flush).
    export_unpredicted: int = 0
    discarded: int = 0
    fallback_flushes: int = 0

    def record_handoff(self, outcome: str) -> None:
        self.handoffs += 1
        if outcome == "trimmed":
            self.trimmed += 1
        elif outcome == "mismatch":
            self.mismatches += 1
        if _STATS_LOG_INTERVAL > 0 and self.handoffs % _STATS_LOG_INTERVAL == 0:
            self.log()

    def log(self) -> None:
        logger.info(
            "UKV early peer-fetch install: queued=%d handoffs=%d trimmed=%d "
            "mismatches=%d export_held_unused=%d export_unpredicted=%d "
            "discarded=%d fallback_flushes=%d",
            self.queued,
            self.handoffs,
            self.trimmed,
            self.mismatches,
            self.export_held_unused,
            self.export_unpredicted,
            self.discarded,
            self.fallback_flushes,
        )


EARLY_INSTALL_STATS = EarlyInstallStats()
