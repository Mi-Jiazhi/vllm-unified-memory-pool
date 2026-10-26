# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Finalized producer prefixes: the stable point for external prefix exports.

Under pool conservation a producer block is rewritten while its consumer
decodes (writeback swaps), so an external store must not copy prompt KV
during or right after prefill. Once the consumer finishes and the restore
commits, the request's prompt pages are back home, keyed, and frozen until
the producer frees the request; exporting then needs no invalidation.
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


@dataclass(eq=False)
class UnifiedKVExportLease:
    """Blocks pinned for one export, held until the export stops reading them."""

    block_ids: tuple[list[int], ...]
    # Selected pages served by a block outside the request's table (a warm
    # page released to the consumer whose keyed block survived).
    relocated_pages: int
    kv_cache_manager: KVCacheManager
    pins: list[tuple[BlockPool, KVCacheBlock]] = field(default_factory=list)

    @property
    def num_pinned_blocks(self) -> int:
        return len(self.pins)

    def release(self) -> None:
        pins, self.pins = self.pins, []
        if pins:
            self.kv_cache_manager.release_export_blocks(pins)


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
        block_ids, pins, relocated = self.kv_cache_manager.pin_export_blocks(
            self.request, num_tokens, page_masks, allow_missing, self.co_owner
        )
        return UnifiedKVExportLease(block_ids, relocated, self.kv_cache_manager, pins)
