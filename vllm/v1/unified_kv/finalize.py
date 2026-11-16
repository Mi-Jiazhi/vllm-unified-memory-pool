# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stable producer prefixes: the points where an external store may copy them.

Under pool conservation a producer block is rewritten while its consumer
decodes (writeback swaps), so an export may only copy prompt KV while no
consumer can write it. That holds at the handoff, as long as the request's
owner binding stays unacknowledged (``export_gate`` withholds it until the
copy has read every page), and again once the consumer finished and the
restore committed: the request's prompt pages are back home, keyed, and
frozen until the producer frees the request. Neither copy needs invalidation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import BlockHash, KVCacheBlock
    from vllm.v1.request import Request
    from vllm.v1.unified_kv.handoff import UnifiedKVRequestHandoff


@dataclass(eq=False)
class UnifiedKVExportLease:
    """Blocks pinned for one export, held until the export stops reading them."""

    # Per group the block id of each page; a checkpoint tail's maps only the
    # pages it pinned.
    block_ids: tuple[list[int], ...] | tuple[dict[int, int], ...]
    # Selected pages served by a block outside the request's table (a warm
    # page released to the consumer whose keyed block survived).
    relocated_pages: int
    kv_cache_manager: KVCacheManager
    pins: list[tuple[BlockPool, KVCacheBlock]] = field(default_factory=list)
    # Pinned by pin_checkpoint_tails, whose pins are released separately.
    checkpoint: bool = False

    @property
    def num_pinned_blocks(self) -> int:
        return len(self.pins)

    def release(self) -> None:
        pins, self.pins = self.pins, []
        if not pins:
            return
        if self.checkpoint:
            self.kv_cache_manager.release_checkpoint_blocks(pins)
        else:
            self.kv_cache_manager.release_export_blocks(pins)


def _pin_export(
    kv_cache_manager: KVCacheManager,
    request: Request,
    num_tokens: int,
    page_masks: Sequence[Sequence[bool] | None],
    allow_missing: bool,
    co_owner: Request | None = None,
) -> UnifiedKVExportLease:
    block_ids, pins, relocated = kv_cache_manager.pin_export_blocks(
        request, num_tokens, page_masks, allow_missing, co_owner
    )
    return UnifiedKVExportLease(block_ids, relocated, kv_cache_manager, pins)


@dataclass(eq=False)
class UnifiedKVFinalizedPrefix:
    """A finished producer request whose prompt prefix is stable and keyed.

    Emitted when a conservation restore commits. The request keeps its blocks
    only until the consumer's terminal notification, so an exporter must
    :meth:`pin` in the scheduler step that delivers the event.
    """

    request: Request
    num_tokens: int
    kv_cache_manager: KVCacheManager
    # Prompt length whose replay the export serves: a replay hit stops before
    # the last prompt token, so windowed groups keep the tail of the boundary
    # below it. An exported generated prefix sets ``num_tokens + 1`` so longer
    # prompts hit at ``num_tokens`` itself.
    replay_tokens: int | None = None
    # The finished request a synthetic request shares its prompt pages with;
    # its blocks count as the exporter's own when pinning.
    co_owner: Request | None = None

    @property
    def request_id(self) -> str:
        return self.request.request_id

    @property
    def num_prompt_tokens(self) -> int:
        if self.replay_tokens is not None:
            return self.replay_tokens
        return self.request.num_prompt_tokens

    @property
    def block_hashes(self) -> list[BlockHash]:
        return self.request.block_hashes

    def pin(
        self,
        num_tokens: int,
        page_masks: Sequence[Sequence[bool] | None],
        allow_missing: bool = False,
    ) -> UnifiedKVExportLease:
        """Pin the pages ``page_masks`` selects below ``num_tokens``.

        With ``allow_missing``, pages that have no stable keyed block are
        skipped (their block id is 0) instead of failing the pin.

        Raises:
            ValueError: If a selected page has no stable keyed block and not
                ``allow_missing``.
        """
        if not 0 < num_tokens <= self.num_tokens:
            raise ValueError("beyond_finalized_prefix")
        return _pin_export(
            self.kv_cache_manager,
            self.request,
            num_tokens,
            page_masks,
            allow_missing,
            self.co_owner,
        )


@dataclass(eq=False)
class UnifiedKVHandoffPrefix:
    """A producer request's prompt at its handoff, before the consumer decodes.

    Emitted from the scheduler step that frees the request, after the
    connector built the handoff and before any consumer can name it. Warm
    releases free most pages right after the consumer's initial read, so an
    exporter must :meth:`pin` within that call, and must hold the request's
    owner binding until every rank's copy stopped reading.
    """

    request: Request
    num_tokens: int
    kv_cache_manager: KVCacheManager
    handoff: UnifiedKVRequestHandoff
    # First private C4A page index ``h`` when this request also has a deferred
    # C4A slot swap pending: pages ``>= h`` must be staged before the GPU swap.
    c4a_first_private_page: int | None = None

    @property
    def request_id(self) -> str:
        return self.request.request_id

    @property
    def num_prompt_tokens(self) -> int:
        return self.request.num_prompt_tokens

    @property
    def block_hashes(self) -> list[BlockHash]:
        return self.request.block_hashes

    def pin(
        self,
        num_tokens: int,
        page_masks: Sequence[Sequence[bool] | None],
        allow_missing: bool = False,
    ) -> UnifiedKVExportLease:
        """Same as :meth:`UnifiedKVFinalizedPrefix.pin`."""
        if not 0 < num_tokens <= self.num_tokens:
            raise ValueError("beyond_handoff_prefix")
        return _pin_export(
            self.kv_cache_manager, self.request, num_tokens, page_masks, allow_missing
        )


@dataclass(eq=False)
class UnifiedKVCheckpointTail:
    """The window and state tails of one prompt checkpoint, pinned in the step
    whose forward computes them.

    The window frees these blocks a chunk later, long before the handoff, but
    nothing on the producer rewrites them, so a store copy that reads after
    that forward needs no gate. Whoever takes the tail owns ``lease``.
    """

    request: Request
    # The checkpoint boundary, in tokens.
    segment: int
    lease: UnifiedKVExportLease
    # Selected pages that had no block to pin; the store copy lacks them.
    missing_pages: int = 0

    @property
    def request_id(self) -> str:
        return self.request.request_id

    @property
    def block_hashes(self) -> list[BlockHash]:
        return self.request.block_hashes
