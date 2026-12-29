# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Token-granular miss buffer for partial-residency CSA decode.

Sparse decode reads a few hundred selected tokens per request and layer, and
most non-resident pages contribute only one or two of them. Fetching whole
pages for those tokens costs the producer copy time the decode step waits
for. The buffer keeps, per request and CSA layer, a small set of individual
tokens that recently missed; a token found there is read locally, and a page
is fetched only when one of its selected tokens is in neither the resident
pool nor the buffer. Prompt KV never changes after prefill, so the buffer is
a read-only cache: entries are overwritten without any writeback.

Storage: each request owns ``slots / page_size`` bundle blocks (allocated by
the scheduler with the warm pages). Because the bundle gives every CSA layer
the same physical blocks at the layer's own byte offset, buffer slot ``j`` of
any layer is token ``j % page`` of block ``blocks[j // page]`` in that layer's
KV view, so the ordinary local attention pass reads buffered tokens with no
kernel change.

Directory, per (buffer id, layer), ``slots`` entries:

* ``tags``: buffered logical compressed-token index, ``-1`` when empty;
* ``last``: the request's sequence length at the entry's latest hit or fill;
* ``score``: LRFU score as of ``last`` (``sum(decay ** (now - t))``).

Two device kernels (``csrc/unified_kv_detect``) maintain it inside the step:
the miss detect resolves buffered tokens to their slots and refreshes their
entries, and ``tokbuf_fill`` copies this step's still-missing tokens out of
the staging arena after the remote pass. :func:`reference_detect` and
:func:`reference_fill` define their semantics exactly. Under speculative
decoding a request has several consecutive rows: an entry they hit is
refreshed once, and one fill per request takes their missing tokens.

Fill placement (``fill_mode``) for every CSA layer but the last, which always
fills inline so no fill outlives its step:

* ``inline``: on the compute stream right after the layer's remote pass;
* ``stream``: on a side stream forked after the remote pass, overlapping the
  following o_proj/MoE; the next CSA layer joins it (:meth:`join_fill`)
  before its fetch can claim a staging partition;
* ``merged``: deferred into the next CSA layer's detect launch
  (:meth:`take_deferred_fill`); the staging partition it reads is reused only
  eight layers later.

Off-line placements run after the next layer's indexer has overwritten the
top-k buffer shared by all CSA layers, so detect also saves each layer's
still-missing token ids (:meth:`candidates`).
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

POLICY_LRU = 0
POLICY_LRFU = 1
POLICY_IDS = {"lru": POLICY_LRU, "lrfu": POLICY_LRFU}

# Per-layer device counters, in this order.
STAT_NAMES = (
    "remote_tokens",  # selected tokens on non-resident pages, before the buffer
    "hits",
    "inserts",
    "evictions",  # inserts that replaced a live entry
    "invalidations",  # entries dropped because their page became resident
    "dropped",  # missing tokens not buffered for lack of evictable entries
    "detect_rows",
    "fill_mismatch",  # rows whose remote index count disagreed with detect
)
NUM_STATS = len(STAT_NAMES)

# DeepSeek V4 fp8_ds_mla paged layout: per page, ``page_block`` value rows of
# 576 bytes (448 fp8 NoPE + 128 bf16 RoPE) followed by ``page_block`` 8-byte
# scale rows. DeepSeek V3.2 / GLM-5 store each token as one contiguous row
# (``scale_bytes == 0``); see :func:`row_layout_for_spec`.
VALUE_BYTES = 576
SCALE_BYTES = 8
TOKEN_BYTES = VALUE_BYTES + SCALE_BYTES

_LAYER_ORDINALS: dict[str, int] = {}
_TOKEN_BUFFER: TokenBuffer | None = None


def register_token_buffer_layer(layer_name: str) -> int:
    """Return the directory ordinal of a CSA layer, assigning it on first use.

    Layers register in model construction order (DeepSeek V4) or staging
    registration order (DeepSeek V3.2), both of which every rank shares.
    """
    return _LAYER_ORDINALS.setdefault(layer_name, len(_LAYER_ORDINALS))


def alias_token_buffer_layer(layer_name: str, anchor_layer_name: str) -> int:
    """Point a cross-layer KV-sharing layer at its anchor's directory ordinal.

    The two layers read the same physical KV rows, so one directory serves
    both and a fill for either warms the other.
    """
    ordinal = _LAYER_ORDINALS.get(anchor_layer_name)
    if ordinal is None:
        raise KeyError(
            f"anchor layer {anchor_layer_name!r} must register before "
            f"{layer_name!r} can alias its token buffer directory"
        )
    existing = _LAYER_ORDINALS.get(layer_name)
    if existing is not None and existing != ordinal:
        raise ValueError(
            f"layer {layer_name!r} already owns token buffer ordinal "
            f"{existing}, cannot alias to {ordinal}"
        )
    _LAYER_ORDINALS[layer_name] = ordinal
    return ordinal


def token_buffer_layer_ordinal(layer_name: str) -> int:
    """Directory ordinal of a registered layer, or -1."""
    return _LAYER_ORDINALS.get(layer_name, -1)


def num_token_buffer_layers() -> int:
    """Number of distinct directories, so aliased layers do not inflate it."""
    return len(set(_LAYER_ORDINALS.values()))


def row_layout_for_spec(spec) -> tuple[int, int] | None:
    """``(value_bytes, scale_bytes)`` of one partial layer's paged KV.

    ``scale_bytes > 0``: per page, the value rows of every token, then their
    scale rows (DeepSeek V4). ``0``: one contiguous row per token (DeepSeek
    V3.2, GLM-5). None when the fill kernel cannot copy the layer's tokens.
    """
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    if not isinstance(spec, MLAAttentionSpec) or spec.cache_dtype_str != "fp8_ds_mla":
        return None
    if spec.model_version == "deepseek_v4":
        return VALUE_BYTES, SCALE_BYTES
    if spec.model_version is None:
        return spec.real_page_size_bytes // spec.storage_block_size, 0
    return None


def token_buffer_row_layout(kv_cache_groups) -> tuple[int, int]:
    """The paged-row layout every partial-residency layer shares.

    Raises:
        ValueError: If there is no partial-residency layer, one of them has a
            layout the fill kernel cannot copy, or two of them differ.
    """
    from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs
    from vllm.v1.unified_kv.policy import transfer_mode_for_kv_cache_spec

    layouts: dict[tuple[int, int], str] = {}
    for group in kv_cache_groups:
        spec = group.kv_cache_spec
        layer_specs = (
            spec.kv_cache_specs
            if isinstance(spec, UniformTypeKVCacheSpecs)
            else dict.fromkeys(group.layer_names, spec)
        )
        for layer_name, layer_spec in layer_specs.items():
            if transfer_mode_for_kv_cache_spec(layer_spec) != "partial":
                continue
            layout = row_layout_for_spec(layer_spec)
            if layout is None:
                raise ValueError(
                    "the Unified KV token buffer cannot copy the KV cache of "
                    f"partial-residency layer {layer_name!r}."
                )
            layouts.setdefault(layout, layer_name)
    if not layouts:
        raise ValueError("the Unified KV token buffer found no partial layer.")
    if len(layouts) != 1:
        raise ValueError(
            "the Unified KV token buffer needs one KV row layout across the "
            f"partial-residency layers, got {sorted(layouts)}."
        )
    return next(iter(layouts))


def token_buffer_layer_names() -> list[str]:
    """Registered CSA layer names, in directory ordinal order."""
    return sorted(_LAYER_ORDINALS, key=_LAYER_ORDINALS.__getitem__)


def get_token_buffer() -> TokenBuffer | None:
    return _TOKEN_BUFFER


def set_token_buffer(buffer: TokenBuffer | None) -> None:
    global _TOKEN_BUFFER
    _TOKEN_BUFFER = buffer


def get_tokbuf_fill_hook() -> str:
    """Layer hook where side-stream ``tokbuf_fill`` is forked.

    ``post_moe`` (default): fork after the MoE op into the low-SM tail window
    (AllReduce2 + norm/quant), avoiding SM wave-splitting of o_proj and MoE.
    ``post_ar1``: fork right before the MoE op (after o_proj + AllReduce1).
    ``inline_pre``: legacy behavior, fork right after W_UV before o_proj.
    """
    return os.environ.get("UNIFIED_KV_TOKBUF_FILL_HOOK", "post_moe")


def _tokbuf_fill_priority() -> int:
    raw = os.environ.get("UNIFIED_KV_TOKBUF_FILL_PRIORITY", "0").strip().lower()
    least, greatest = torch.cuda.Stream.priority_range()
    if raw == "high":
        return greatest
    try:
        val = int(raw)
    except ValueError:
        return least
    return max(greatest, min(least, val))


def flush_deferred_tokbuf_fill(hook: str) -> None:
    """Flush a deferred side-stream tokbuf fill if ``hook`` is active."""
    tb = _TOKEN_BUFFER
    if (
        tb is not None
        and tb._deferred_fork_fill is not None
        and get_tokbuf_fill_hook() == hook
    ):
        tb.flush_deferred_fork_fill()


FILL_MODES = ("inline", "stream", "merged")


@dataclass(frozen=True)
class DeferredFill:
    """One layer's fill, held until the next CSA layer's detect launch."""

    launch_args: tuple  # tokbuf_fill arguments
    consumed_event: torch.cuda.Event | None

    @property
    def merged_args(self) -> tuple:
        """The fill-only arguments of ``detect_fill_tokbuf``.

        The step metadata and directory tensors come from the detect.
        """
        args = self.launch_args
        return (*args[0:5], args[7], args[8], args[17])

    def record_consumed(self) -> None:
        if self.consumed_event is not None:
            self.consumed_event.record(torch.cuda.current_stream())


@dataclass(frozen=True)
class TokenBufferTables:
    """Device tensors one detect/fill launch reads."""

    tags: torch.Tensor  # int32 [ids, layers, slots]
    last: torch.Tensor  # int32 [ids, layers, slots]
    score: torch.Tensor  # float32 [ids, layers, slots]
    blocks: torch.Tensor  # int32 [ids, slots // page_block]
    row_ids: torch.Tensor  # int32 [max_rows]; -1 = no buffer
    stats: torch.Tensor  # int64 [layers, NUM_STATS]
    slots: int
    page_block: int
    policy: int
    log2_decay: float
    value_bytes: int = VALUE_BYTES
    scale_bytes: int = SCALE_BYTES


class TokenBuffer:
    """Worker-side owner of the buffer directory and buffer-id lifecycle.

    A buffer id follows a request, not a persistent-batch row, so batch
    reordering never moves directory state; :meth:`sync_rows` publishes the
    row -> id map for the step's batch.
    """

    def __init__(
        self,
        *,
        slots: int,
        page_block: int,
        max_ids: int,
        max_rows: int,
        policy: str,
        decay: float,
        device: torch.device,
        min_batch: int = 0,
        fill_mode: str = "inline",
        value_bytes: int = VALUE_BYTES,
        scale_bytes: int = SCALE_BYTES,
    ) -> None:
        if slots <= 0 or slots % page_block != 0:
            raise ValueError(
                f"token buffer slots {slots} must be a positive multiple of "
                f"the page size {page_block}."
            )
        if policy not in POLICY_IDS:
            raise ValueError(f"unknown token buffer policy {policy!r}")
        if fill_mode not in FILL_MODES:
            raise ValueError(f"unknown token buffer fill mode {fill_mode!r}")
        # The fill copies value rows as 16-byte vectors, scale rows as 8-byte.
        if value_bytes <= 0 or value_bytes % 16 or scale_bytes < 0 or scale_bytes % 8:
            raise ValueError(
                f"token buffer row layout ({value_bytes}, {scale_bytes}) must "
                "have 16-byte value rows and 8-byte-multiple scale rows."
            )
        self.slots = slots
        self.page_block = page_block
        self.value_bytes = value_bytes
        self.scale_bytes = scale_bytes
        self.blocks_per_id = slots // page_block
        self.max_ids = max_ids
        self.max_rows = max_rows
        self.policy = POLICY_IDS[policy]
        self.decay = decay
        self.device = device
        self.min_batch = min_batch
        self.fill_mode = fill_mode
        self._free_ids = list(range(max_ids - 1, -1, -1))
        self._id_by_req: dict[str, int] = {}
        self._rows_key: tuple | None = None
        self._tables: TokenBufferTables | None = None
        self._exhausted_warned = False
        self._candidates: dict[tuple[int, int, int], torch.Tensor] = {}
        self._ext = None
        self._fill_stream: torch.cuda.Stream | None = None
        self._fork_event: torch.cuda.Event | None = None
        self._done_events: list[torch.cuda.Event] = []
        # (done event, launch arguments) of the newest forked fill. The
        # arguments stay referenced until the join so the caching allocator
        # cannot hand their memory to the current stream while the side
        # stream still reads it.
        self._pending_fill: tuple[torch.cuda.Event, tuple] | None = None
        self._deferred_fill: DeferredFill | None = None
        self._deferred_fork_fill: Callable[[], None] | None = None

    @property
    def num_layers(self) -> int:
        return num_token_buffer_layers()

    def active(self, num_decodes: int) -> bool:
        """Whether a decode step of this batch size looks up and fills.

        Detect and fill of one layer-step must agree: a fill after a detect
        that skipped lookups would buffer tokens the buffer already holds.
        """
        return num_decodes >= self.min_batch

    def tables(self) -> TokenBufferTables:
        if self._tables is None:
            num_layers = self.num_layers
            if num_layers == 0:
                raise RuntimeError("no CSA layer registered for the token buffer")
            shape = (self.max_ids, num_layers, self.slots)
            i32 = dict(dtype=torch.int32, device=self.device)
            self._tables = TokenBufferTables(
                tags=torch.full(shape, -1, **i32),
                last=torch.zeros(shape, **i32),
                score=torch.zeros(shape, dtype=torch.float32, device=self.device),
                blocks=torch.zeros((self.max_ids, self.blocks_per_id), **i32),
                row_ids=torch.full((self.max_rows,), -1, **i32),
                stats=torch.zeros(
                    (num_layers, NUM_STATS), dtype=torch.int64, device=self.device
                ),
                slots=self.slots,
                page_block=self.page_block,
                policy=self.policy,
                log2_decay=math.log2(self.decay),
                value_bytes=self.value_bytes,
                scale_bytes=self.scale_bytes,
            )
            logger.info(
                "Unified KV token buffer: %d slots x %d CSA layers x %d ids, "
                "policy=%s decay=%s rows=(%d, %d)",
                self.slots,
                num_layers,
                self.max_ids,
                "lrfu" if self.policy == POLICY_LRFU else "lru",
                self.decay,
                self.value_bytes,
                self.scale_bytes,
            )
        return self._tables

    def buffer_id(self, req_id: str) -> int | None:
        return self._id_by_req.get(req_id)

    def assign(self, req_id: str, block_ids: Sequence[int]) -> int | None:
        """Bind a request to a fresh buffer id backed by ``block_ids``.

        The directory reset is enqueued on the current stream, ahead of any
        detect that can read the id.
        """
        self.release(req_id)
        if len(block_ids) != self.blocks_per_id:
            raise ValueError(
                f"request {req_id!r} brought {len(block_ids)} token-buffer "
                f"blocks, expected {self.blocks_per_id}."
            )
        if not self._free_ids:
            if not self._exhausted_warned:
                self._exhausted_warned = True
                logger.warning(
                    "Unified KV token buffer ids exhausted (%d); request %s "
                    "runs without a buffer.",
                    self.max_ids,
                    req_id,
                )
            return None
        buffer_id = self._free_ids.pop()
        tables = self.tables()
        tables.blocks[buffer_id].copy_(
            torch.tensor(list(block_ids), dtype=torch.int32), non_blocking=True
        )
        tables.tags[buffer_id].fill_(-1)
        self._id_by_req[req_id] = buffer_id
        self._rows_key = None
        return buffer_id

    def release(self, req_id: str) -> None:
        buffer_id = self._id_by_req.pop(req_id, None)
        if buffer_id is not None:
            self._free_ids.append(buffer_id)
            self._rows_key = None

    def sync_rows(self, req_ids: Sequence[str | None]) -> None:
        """Publish the batch row -> buffer id map when the batch changed."""
        key = tuple(req_ids)
        if key == self._rows_key:
            return
        if self._tables is None and self.num_layers == 0:
            # Layers that register with their staging providers (DeepSeek
            # V3.2) are not there yet while a profiling KV cache is in use;
            # no detect reads the map before they are.
            return
        if len(key) > self.max_rows:
            raise ValueError(
                f"batch has {len(key)} rows, token buffer covers {self.max_rows}."
            )
        ids = [
            -1 if req_id is None else self._id_by_req.get(req_id, -1) for req_id in key
        ]
        ids.extend([-1] * (self.max_rows - len(ids)))
        self.tables().row_ids.copy_(
            torch.tensor(ids, dtype=torch.int32), non_blocking=True
        )
        self._rows_key = key

    def candidates(self, layer: int, rows: int, width: int) -> torch.Tensor:
        """Detect's per-layer copy of the token ids it left remote.

        Only columns detect marks remote are written; the fill reads no other.
        """
        key = (layer, rows, width)
        buffer = self._candidates.get(key)
        if buffer is None:
            buffer = torch.empty((rows, width), dtype=torch.int32, device=self.device)
            self._candidates[key] = buffer
        return buffer

    @property
    def saves_candidates(self) -> bool:
        return self.fill_mode != "inline"

    def _offline(self, layer: int) -> bool:
        # The last CSA layer fills inline: nothing after it in the step joins.
        return layer < self.num_layers - 1

    def forks_fill(self, layer: int) -> bool:
        """Whether ``layer``'s fill runs on the side stream."""
        return self.fill_mode == "stream" and self._offline(layer)

    def defers_fill(self, layer: int) -> bool:
        """Whether ``layer``'s fill rides on the next layer's detect launch."""
        return self.fill_mode == "merged" and self._offline(layer)

    def fork_handles(self, layer: int, ext) -> tuple[int, int, int]:
        """Raw (side stream, fork event, done event) handles for one fill."""
        if self._fill_stream is None:
            # Default normal/low priority (0) avoids preempting full-wave
            # GEMMs like o_proj; configurable via UNIFIED_KV_TOKBUF_FILL_PRIORITY.
            self._fill_stream = torch.cuda.Stream(
                device=self.device, priority=_tokbuf_fill_priority()
            )
            # Raw handles exist only once an event has been recorded.
            self._fork_event = torch.cuda.Event()
            self._fork_event.record(self._fill_stream)
            self._done_events = []
            for _ in range(self.num_layers):
                event = torch.cuda.Event()
                event.record(self._fill_stream)
                self._done_events.append(event)
            self._ext = ext
        assert self._fork_event is not None
        return (
            self._fill_stream.cuda_stream,
            self._fork_event.cuda_event,
            self._done_events[layer].cuda_event,
        )

    @property
    def fill_stream(self) -> torch.cuda.Stream | None:
        return self._fill_stream

    def defer_fork_fill(self, launch_fn: Callable[[], None]) -> None:
        """Hold a side-stream fill launch until a low-SM layer hook fires."""
        if self._deferred_fork_fill is not None:
            self.flush_deferred_fork_fill()
        self._deferred_fork_fill = launch_fn

    def flush_deferred_fork_fill(self) -> None:
        """Fork any deferred side-stream fill immediately."""
        fn = self._deferred_fork_fill
        if fn is not None:
            self._deferred_fork_fill = None
            fn()

    def discard_deferred_fork_fill(self) -> None:
        """Drop a deferred side-stream fill without launching (on fault/abort)."""
        self._deferred_fork_fill = None

    def fill_forked(self, layer: int, launch_args: tuple) -> None:
        """Record that ``layer``'s fill is in flight on the side stream.

        Fills serialize on the side stream, so the newest one covers all.
        """
        self._pending_fill = (self._done_events[layer], launch_args)

    def join_fill(self) -> None:
        """Order the current stream behind every fill forked so far."""
        self.flush_deferred_fork_fill()
        if self._pending_fill is None:
            return
        self._ext.wait_event(self._pending_fill[0].cuda_event)
        self._pending_fill = None

    def defer_fill(
        self, ext, launch_args: tuple, consumed_event: torch.cuda.Event | None
    ) -> None:
        """Hold one layer's fill (``tokbuf_fill`` arguments) for the next detect.

        ``consumed_event`` (the fetch's staging-consumed edge) is recorded
        when the fill is finally launched, because the fill reads staging.
        """
        assert self._deferred_fill is None, "a deferred fill was never launched"
        self._ext = ext
        self._deferred_fill = DeferredFill(launch_args, consumed_event)

    def take_deferred_fill(self) -> DeferredFill | None:
        deferred, self._deferred_fill = self._deferred_fill, None
        return deferred

    def drain_fill(self) -> None:
        """Order work queued next on the current stream after every fill.

        Joins a forked fill, or launches a deferred one inline.
        """
        self.join_fill()
        deferred = self.take_deferred_fill()
        if deferred is not None:
            self._ext.tokbuf_fill(*deferred.launch_args)
            deferred.record_consumed()

    def snapshot_stats(self) -> dict[str, list[int]]:
        """Per-layer counters (synchronizes the device)."""
        if self._tables is None:
            return {name: [] for name in STAT_NAMES}
        self.drain_fill()
        values = self._tables.stats.cpu().tolist()
        return {
            name: [row[index] for row in values]
            for index, name in enumerate(STAT_NAMES)
        }


# ---------------------------------------------------------------------------
# Reference semantics (CPU, numpy). The CUDA kernels must match these
# element for element; tests compare the two.
# ---------------------------------------------------------------------------


def _decayed(score: float, last: int, now: int, log2_decay: float) -> float:
    age = max(now - last, 0)
    return float(np.float32(score) * np.float32(2.0 ** (log2_decay * age)))


def reference_detect(
    topk: np.ndarray,  # int32 [rows, width]
    block_table: np.ndarray,  # int32 [reqs, pages]
    token_to_req: np.ndarray,  # int32 [rows]
    is_valid: np.ndarray,  # bool [rows]
    page_block: int,
    *,
    tags: np.ndarray | None = None,  # int32 [ids, layers, slots], mutated
    last: np.ndarray | None = None,
    score: np.ndarray | None = None,
    blocks: np.ndarray | None = None,  # int32 [ids, slots // page_block]
    row_ids: np.ndarray | None = None,  # int32 [reqs]
    seq_lens: np.ndarray | None = None,  # int32 [reqs]
    layer: int = 0,
    policy: int = POLICY_LRU,
    log2_decay: float = math.log2(0.7),
    stats: np.ndarray | None = None,  # int64 [layers, NUM_STATS], mutated
) -> dict[str, np.ndarray]:
    """Miss detect, compaction and slot resolution with buffer lookups."""
    rows, width = topk.shape
    max_pages = block_table.shape[1]
    out = {
        "page": np.full((rows, width), -1, np.int32),
        "local": np.full((rows, width), -1, np.int32),
        "remote": np.full((rows, width), -1, np.int32),
        "mask": np.zeros((rows, width), np.uint8),
        "global": np.full((rows, width), -1, np.int32),
        "lens": np.zeros(rows, np.int32),
    }
    use_buffer = tags is not None
    for row in range(rows):
        valid_row = bool(is_valid[row])
        req = int(token_to_req[row]) if valid_row else 0
        buffer_id = -1
        lookup: dict[int, int] = {}
        if use_buffer and valid_row:
            buffer_id = int(row_ids[req])
            if buffer_id >= 0:
                for slot, tag in enumerate(tags[buffer_id, layer]):
                    if tag >= 0:
                        lookup[int(tag)] = slot
                stats[layer, 6] += 1
        now = int(seq_lens[req]) if use_buffer and valid_row else 0
        kept: list[int] = []
        remote_count = 0
        hits = 0
        for col in range(width):
            t = int(topk[row, col])
            valid = valid_row and t >= 0
            page = t // page_block if valid else -1
            clamped = min(max(page, 0), max_pages - 1)
            block = int(block_table[req, clamped]) if valid else 0
            remote = valid and block < 0
            slot_id = -1
            if remote and buffer_id >= 0:
                remote_count += 1
                hit = lookup.get(t)
                if hit is not None:
                    hits += 1
                    remote = False
                    slot_id = (
                        int(blocks[buffer_id, hit // page_block]) * page_block
                        + hit % page_block
                    )
                    # Another row of the request may have hit it this step.
                    if (
                        policy == POLICY_LRFU
                        and int(last[buffer_id, layer, hit]) != now
                    ):
                        score[buffer_id, layer, hit] = np.float32(
                            _decayed(
                                float(score[buffer_id, layer, hit]),
                                int(last[buffer_id, layer, hit]),
                                now,
                                log2_decay,
                            )
                            + 1.0
                        )
                    last[buffer_id, layer, hit] = now
            out["page"][row, col] = page
            out["local"][row, col] = page if valid and not remote else -1
            out["remote"][row, col] = page if remote else -1
            out["mask"][row, col] = 1 if remote else 0
            if valid and not remote:
                kept.append(
                    slot_id if slot_id >= 0 else block * page_block + t % page_block
                )
        out["global"][row, : len(kept)] = kept
        out["lens"][row] = len(kept) if valid_row else 0
        if buffer_id >= 0:
            stats[layer, 0] += remote_count
            stats[layer, 1] += hits
    return out


def reference_fill(
    topk: np.ndarray,  # int32 [rows, width]
    is_remote: np.ndarray,  # uint8 [rows, width] (detect output)
    remote_indices: np.ndarray,  # int32 [rows, width] compacted staging slots
    remote_lens: np.ndarray,  # int32 [rows]
    block_table: np.ndarray,
    token_to_req: np.ndarray,
    is_valid: np.ndarray,
    page_block: int,
    *,
    tags: np.ndarray,
    last: np.ndarray,
    score: np.ndarray,
    blocks: np.ndarray,
    row_ids: np.ndarray,
    seq_lens: np.ndarray,
    layer: int,
    policy: int,
    log2_decay: float,
    stats: np.ndarray,
    staging_pages: np.ndarray | None = None,  # uint8 [pages, page_bytes]
    kv_pages: np.ndarray | None = None,  # uint8 [blocks, page_bytes], mutated
    value_bytes: int = VALUE_BYTES,
    scale_bytes: int = SCALE_BYTES,
) -> None:
    """Buffer this step's still-missing tokens from the staging arena.

    A request's rows (1 + k under speculative decoding) are consecutive and
    fill together: their still-missing tokens are taken in row, then column
    order, each once and at most ``min(slots, width)`` of them.
    """
    rows, width = topk.shape
    slots = tags.shape[2]
    cap = min(slots, width)
    # (page offset, bytes per token) of each region a token occupies.
    segments: tuple[tuple[int, int], ...] = ((0, value_bytes),)
    if scale_bytes > 0:
        segments += ((page_block * value_bytes, scale_bytes),)
    # token_to_req may cover only the leading rows; the rest are padding.
    mapped = min(rows, len(token_to_req))
    end = 0
    while end < mapped:
        start, req = end, int(token_to_req[end])
        while end < mapped and int(token_to_req[end]) == req:
            end += 1
        group = [row for row in range(start, end) if is_valid[row]]
        if not group:
            continue
        buffer_id = int(row_ids[req])
        if buffer_id < 0:
            continue
        now = int(seq_lens[req])
        tag = tags[buffer_id, layer]
        priority = np.empty(slots, np.float64)
        was_live = tag >= 0
        for slot in range(slots):
            t = int(tag[slot])
            if t >= 0 and int(block_table[req, t // page_block]) >= 0:
                tag[slot] = -1
                stats[layer, 4] += 1
                t = -1
            if t < 0:
                priority[slot] = -math.inf
            elif int(last[buffer_id, layer, slot]) == now:
                priority[slot] = math.inf
            elif policy == POLICY_LRU:
                priority[slot] = float(np.float32(last[buffer_id, layer, slot]))
            else:
                priority[slot] = _decayed(
                    float(score[buffer_id, layer, slot]),
                    int(last[buffer_id, layer, slot]),
                    now,
                    log2_decay,
                )
        # (token, staging slot); tokens past ``cap`` are dropped unseen.
        candidates: list[tuple[int, int]] = []
        seen: set[int] = set()
        overflow = 0
        for row in group:
            missing = [
                int(topk[row, col]) for col in range(width) if is_remote[row, col]
            ]
            if len(missing) != int(remote_lens[row]):
                stats[layer, 7] += 1
                continue
            for index, t in enumerate(missing):
                if t in seen:
                    continue
                if len(candidates) == cap:
                    overflow += 1
                    continue
                seen.add(t)
                candidates.append((t, int(remote_indices[row, index])))
        order = sorted(range(slots), key=lambda s: (priority[s], s))
        evictable = [s for s in order if priority[s] != math.inf]
        count = min(len(candidates), len(evictable))
        for index in range(count):
            slot = evictable[index]
            token, source = candidates[index]
            if was_live[slot] and tag[slot] >= 0:
                stats[layer, 3] += 1
            tag[slot] = token
            last[buffer_id, layer, slot] = now
            score[buffer_id, layer, slot] = 1.0
            if kv_pages is not None and staging_pages is not None:
                src_page, src_off = divmod(source, page_block)
                dst_page = int(blocks[buffer_id, slot // page_block])
                dst_off = slot % page_block
                for base, size in segments:
                    kv_pages[
                        dst_page, base + dst_off * size : base + (dst_off + 1) * size
                    ] = staging_pages[
                        src_page, base + src_off * size : base + (src_off + 1) * size
                    ]
        stats[layer, 2] += count
        stats[layer, 5] += len(candidates) - count + overflow
