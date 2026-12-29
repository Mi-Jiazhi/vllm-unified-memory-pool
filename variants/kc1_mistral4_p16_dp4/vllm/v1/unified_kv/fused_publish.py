# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Fused miss chain of the sparse MLA split decode (UNIFIED_KV_FUSED_PUBLISH).

``detect_mark`` (csrc/unified_kv_detect) classifies a layer's selected tokens
and marks the pages it fetches in one launch; ``publish_and_map``
(csrc/unified_kv_peer_fetch) emits, publishes and maps them with one CTA per
request. Together they replace detect -> mark -> publish -> map with
byte-identical outputs.

The accumulators between the two kernels (page bitmap, row-mask accumulator,
selected counts, the publish ticket) are left clean by ``publish_and_map``,
so every layer of a device shares one set: consecutive layers are ordered on
the stream. The plan outputs a host consumer may read later stay per layer.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

FUSED_PUBLISH = os.environ.get("UNIFIED_KV_FUSED_PUBLISH", "1") == "1"
TOKEN_FUSED_PUBLISH = (
    FUSED_PUBLISH and os.environ.get("UNIFIED_KV_TOKEN_FUSED_PUBLISH", "1") == "1"
)
# Single-kernel cooperative detect + publish + O(1) map for page_block=16
# token-rows decode without grouping/widening (eliminates global bitmap &
# row_mask_acc traffic and fires Producer TMA ~15-20 us earlier).
DETECT_PUBLISH_MAP = (
    TOKEN_FUSED_PUBLISH and os.environ.get("UNIFIED_KV_DETECT_PUBLISH_MAP", "1") == "1"
)
# Debug: every N-th fused publish per layer also runs the four-kernel chain
# without the wire and counts mismatching outputs. Synchronizes the stream.
FUSED_PUBLISH_CHECK_EVERY = int(os.environ.get("UNIFIED_KV_FUSED_PUBLISH_CHECK", "0"))
# Launch the fused pair as the first nodes of the layer's segment graph
# instead of eagerly ahead of it (UNIFIED_KV_MLA_GRAPH_FRONT, needs the
# fused publish): the layer's GPU work becomes one graph launch.
GRAPH_FRONT = FUSED_PUBLISH and os.environ.get("UNIFIED_KV_MLA_GRAPH_FRONT", "0") == "1"
# The fused pair also produces the admission worker's page grouping (needs the
# fused publish), so the worker skips its own five grouping kernels.
FUSED_GROUPING = (
    FUSED_PUBLISH and os.environ.get("UNIFIED_KV_FUSED_GROUPING", "1") == "1"
)

_MAX_REQUESTS = 256
# ukv_publish_and_map_kernel assigns one 32-bit bitmap word per thread
# (kFusedPublishThreads = 512 -> 16384 pages).
_MAX_PAGE_STRIDE = 16384


def page_stride_for(max_pages: int) -> int | None:
    """Accumulator pages per request for a block table ``max_pages`` wide."""
    stride = max(32, -(-int(max_pages) // 32) * 32)
    return stride if stride <= _MAX_PAGE_STRIDE else None


class FusedPublishAccumulators:
    """One device's detect_mark -> publish_and_map accumulators."""

    def __init__(self, device: torch.device, page_stride: int) -> None:
        i32 = dict(dtype=torch.int32, device=device)
        self.page_stride = page_stride
        self.bitmap = torch.zeros((_MAX_REQUESTS, page_stride // 32), **i32)
        self.selected = torch.zeros((_MAX_REQUESTS, page_stride // 32), **i32)
        self.row_mask_acc = torch.zeros(
            (_MAX_REQUESTS, page_stride), dtype=torch.int64, device=device
        )
        self.selected_counts = torch.zeros((_MAX_REQUESTS, page_stride), **i32)
        self.sync = torch.zeros(1, **i32)

    def discard(self) -> None:
        """Clean up after a detect_mark whose publish_and_map never ran."""
        for tensor in (
            self.bitmap,
            self.selected,
            self.row_mask_acc,
            self.selected_counts,
            self.sync,
        ):
            tensor.zero_()


_accumulators: dict[tuple[torch.device, int], FusedPublishAccumulators] = {}


def fused_publish_accumulators(
    device: torch.device, page_stride: int
) -> FusedPublishAccumulators:
    key = (device, page_stride)
    acc = _accumulators.get(key)
    if acc is None:
        acc = FusedPublishAccumulators(device, page_stride)
        _accumulators[key] = acc
    return acc


@dataclass
class PublishReservation:
    """A layer's fused publish, set up before its detect.

    Every host-side precondition of the publish has passed and the fetch
    sequence is allocated; once ``marked``, the shared accumulators hold this
    layer's marks, so ``publish_and_map`` or :meth:`discard` must follow.
    """

    acc: FusedPublishAccumulators
    session: Any
    identity: Any
    fetch_seq: int
    layer_index: int
    num_requests: int
    token_to_request: torch.Tensor
    prefill_request_ids: torch.Tensor
    full_pages_per_request: int
    row_masks: bool
    flush_all: bool
    # Multi-producer fan-out (num_producers > 1): device tensor of per-request
    # producer slot indices [0, num_producers), plus per-producer session list.
    producer_slots: torch.Tensor | None = None
    multi_sessions: tuple[Any, ...] = ()
    multi_fetch_seqs: tuple[int, ...] = ()
    # GRAPH_FRONT: the publish is built as a FusedPublishLaunch for the
    # segment graph instead of launched by the provider.
    deferred: bool = False
    # FUSED_GROUPING: pages cap of the admission's packed grouping (0: none)
    # and whether it carries token counts.
    grouping_pages_cap: int = 0
    grouping_counts: bool = False
    # Optional active bitmap word bound per request (0: full page_stride / 32).
    active_words: int = 0
    # Route A: single-kernel cooperative detect+publish+O(1) map (p=16 fast path).
    detect_publish_map_args: dict[str, Any] | None = None
    marked: bool = False
    published: bool = False

    @property
    def counts(self) -> bool:
        """The selected counts accumulate (widening or grouping)."""
        return (
            self.row_masks and self.full_pages_per_request > 0
        ) or self.grouping_counts

    def mark_kwargs(self) -> dict:
        """``detect_mark``'s keyword arguments."""
        return {"selected": self.acc.selected} if self.grouping_pages_cap else {}

    def mark_args(self) -> tuple:
        """``detect_mark``'s arguments after the detect workspace."""
        return (
            self.token_to_request,
            self.num_requests,
            self.acc.page_stride,
            self.acc.bitmap,
            self.acc.row_mask_acc if self.row_masks else None,
            self.acc.selected_counts if self.counts else None,
            self.session.control_ptr,
            self.flush_all,
        )

    def discard(self) -> None:
        if self.marked and not self.published:
            self.acc.discard()
            self.marked = False


@dataclass
class FusedPublishLaunch:
    """A layer's publish_and_map, launched from its segment graph.

    ``launch`` issues it with this round's arguments; a replayed graph runs
    the arguments of its capture, so :meth:`before_replay` rewrites the
    per-round ones (``update``) on the instantiated graph first.
    """

    launch: Callable[[], None]
    # Persistent buffers and the scalars a capture bakes in.
    tensors: tuple[torch.Tensor, ...]
    scalars: tuple
    # (fetch_seq, staging_slot_base, max_miss_pages, page_ids_capacity,
    #  masks_ptr, whole_ptr, mask_capacity, packed_flag_len) of this round.
    update: tuple[int, ...]
    ext: Any
    reservation: PublishReservation
    # Token-addressed staging: (rows_ptr, max_staging_rows) for the two-node
    # (publish_and_group_token_rows + map_staging_token_indices_row) capture.
    token_rows_update: tuple[int, int] | None = None
    # Multi-producer fan-out: per-producer fetch_seq vector for replay update.
    multi_fetch_seqs: tuple[int, ...] = ()
    # Active bitmap word bound per request for replay update (0: full stride).
    active_words: int = 0
    # Single-kernel detect+publish+map (no separate map_node in the graph).
    single_node_dpm: bool = False
    # UNIFIED_KV_FUSED_PUBLISH_CHECK, run after the launch.
    check: Callable[[], None] | None = None

    def before_replay(self, graph: torch.cuda.CUDAGraph) -> None:
        node = getattr(graph, "_ukv_publish_node", None)
        if node is None:
            node = int(self.ext.fused_publish_node(graph.raw_cuda_graph()))
            if node == 0:
                raise RuntimeError("the segment graph has no publish_and_map node")
            graph._ukv_publish_node = node
        if self.token_rows_update is not None:
            map_node: int | None
            if self.single_node_dpm:
                map_node = 0
            else:
                map_node = getattr(graph, "_ukv_map_node", None)
                if map_node is None:
                    map_node = int(self.ext.fused_map_node(graph.raw_cuda_graph()))
                    if map_node == 0:
                        raise RuntimeError("the segment graph has no fused map node")
                    graph._ukv_map_node = map_node
            aw_kwargs = (
                {"active_words": self.active_words} if self.active_words > 0 else {}
            )
            self.ext.update_fused_publish(
                graph.raw_cuda_graph_exec(),
                node,
                *self.update,
                map_node,
                *self.token_rows_update,
                list(self.multi_fetch_seqs),
                **aw_kwargs,
            )
            return
        aw_kwargs = {"active_words": self.active_words} if self.active_words > 0 else {}
        self.ext.update_fused_publish(
            graph.raw_cuda_graph_exec(),
            node,
            *self.update,
            multi_fetch_seqs=list(self.multi_fetch_seqs),
            **aw_kwargs,
        )
