# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Adapted from vllm-project/vllm-ascend
# (vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/).
"""Scheduler-side logic for MooncakeStoreConnector."""

import os
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import compress
from typing import TYPE_CHECKING, Any

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.coordinator import (  # noqa: E501
    _unwrap_spec,
    make_store_coordinator,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.data import (  # noqa: E501
    LoadSpec,
    MooncakeStoreConnectorMetadata,
    MooncakeStoreWorkerMetadata,
    ReqMeta,
    RequestTracker,
    SparseBlockHashes,
    SparsePageMask,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.worker import (  # noqa: E501
    LookupKeyClient,
)
from vllm.logger import init_logger
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.request import Request
from vllm.v1.unified_kv.config import get_unified_kv_config

if TYPE_CHECKING:
    from vllm.v1.unified_kv.finalize import (
        UnifiedKVCheckpointTail,
        UnifiedKVExportLease,
        UnifiedKVFinalizedPrefix,
        UnifiedKVHandoffPrefix,
    )

logger = init_logger(__name__)

# A handoff export's coverage record outlives a restore that never commits
# (failure, abort) only this long.
_HANDOFF_RECORD_TTL_S = 3600.0
# A checkpoint export normally finishes within seconds; one that holds its
# pins this long is leaked and gets force-released.
_CHECKPOINT_PIN_TTL_S = 300.0
_CHECKPOINT_MAX_ATTEMPTS = 3


@dataclass
class _Export:
    lease: "UnifiedKVExportLease"
    request_id: str
    num_tokens: int
    started: float
    # "handoff": the prompt at its handoff; "full": a finalized prefix;
    # "step": a checkpoint's window tails, in the step that computed them.
    phase: str = "full"
    finished_workers: int = 0
    failed: bool = False
    # A step export is retried with its pins held until it succeeds.
    req_meta: ReqMeta | None = None
    attempts: int = 1


@dataclass
class _CheckpointStats:
    """Per request, how its prompt checkpoints fared."""

    segments: int = 0
    written: int = 0
    failed: int = 0
    outstanding: int = 0
    finished: bool = False


def resolve_export_masks(
    wanted_masks: Sequence[Sequence[bool] | None],
    strict_masks: Sequence[Sequence[bool] | None],
    block_ids: Sequence[Sequence[int]],
) -> tuple[bool, tuple[list[bool] | None, ...], int, dict[int, int]]:
    """Shrink an export's masks to the pages its pin resolved.

    ``wanted_masks`` selected the pinned pages (None: all), ``strict_masks``
    the ones the export cannot do without; a 0 block id is unresolved.

    Returns:
        Whether every strict page resolved; per group the pages to store
        (None: all); how many wanted pages beyond the strict ones are
        dropped; and per group how many strict pages are missing.
    """
    page_masks: list[list[bool] | None] = []
    dropped = 0
    missing: dict[int, int] = {}
    for group_id, (wanted, strict, ids) in enumerate(
        zip(wanted_masks, strict_masks, block_ids, strict=True)
    ):
        num_pages = len(ids)
        if (wanted is not None and len(wanted) != num_pages) or (
            strict is not None and len(strict) != num_pages
        ):
            raise ValueError(f"export masks of group {group_id} do not match its pages")
        unresolved = ids.count(0)
        if not unresolved:
            page_masks.append(None if wanted is None else [True] * num_pages)
            continue
        wanted_lost = (
            unresolved if wanted is None else list(compress(ids, wanted)).count(0)
        )
        if strict is None:
            lost = unresolved
            wanted_strict_lost = wanted_lost
        else:
            lost = list(compress(ids, strict)).count(0)
            if wanted is None:
                wanted_strict_lost = lost
            else:
                strict_ids = compress(ids, strict)
                strict_wanted = compress(wanted, strict)
                wanted_strict_lost = list(compress(strict_ids, strict_wanted)).count(0)
        if lost:
            missing[group_id] = lost
        dropped += wanted_lost - wanted_strict_lost
        page_masks.append(list(map(bool, ids)))
    return not missing, tuple(page_masks), dropped, missing


def _format_missing(missing: dict[int, int]) -> str:
    return ",".join(f"{g}:{n}" for g, n in sorted(missing.items())) or "-"


def _new_req_prefill_tokens(request: NewRequestData) -> list[int]:
    """Tokens this prefill will compute KV for.

    Under the v2 model runner, resumed-from-preemption requests appear in
    ``scheduled_new_reqs`` with ``prefill_token_ids`` set to the request's full
    token list (prompt + previously-generated). For all other cases this falls
    back to the original prompt.
    """
    if request.prefill_token_ids is not None:
        return request.prefill_token_ids
    assert request.prompt_token_ids is not None
    return request.prompt_token_ids


class MooncakeStoreScheduler:
    """Scheduler-side component for MooncakeStoreConnector."""

    _min_producer_tail_tokens: int = 1
    _save_on_finalize: bool = False
    _pending_oob_loads: list[ReqMeta] | None = None
    _pending_handoff_exports: tuple[ReqMeta, ...] | list[ReqMeta] = ()
    _pending_exports: tuple[ReqMeta, ...] | list[ReqMeta] = ()
    _handoff_exports: dict[str, tuple[int, float]] = {}
    _checkpoint_stats: dict[str, Any] = {}

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
    ):
        assert vllm_config.kv_transfer_config is not None
        self.kv_role = vllm_config.kv_transfer_config.kv_role
        kvc_extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config
        unified_kv_config = get_unified_kv_config()
        self.load_async = kvc_extra_config.get("load_async", True)
        self.lookup_async = kvc_extra_config.get(
            "lookup_async", unified_kv_config.store_lookup_async
        )
        # Look each request up on arrival and keep the result until it is
        # admitted, so scheduling it neither waits for nor reissues a lookup.
        self.lookup_prefetch = kvc_extra_config.get(
            "lookup_prefetch", unified_kv_config.store_lookup_prefetch
        )
        self.client = LookupKeyClient(
            vllm_config,
            refresh_s=kvc_extra_config.get(
                "lookup_refresh_s", unified_kv_config.store_lookup_refresh_s
            ),
        )

        # Align with the engine's own scheduler_block_size and hash_block_size.
        self._block_size, self._hash_block_size = resolve_kv_cache_block_sizes(
            kv_cache_config, vllm_config
        )
        self._min_producer_tail_tokens = 1
        if unified_kv_config.enabled and self.kv_role != "kv_consumer":
            spec_cfg = vllm_config.speculative_config
            if spec_cfg is not None and spec_cfg.num_speculative_tokens:
                spec_rows = 2 if spec_cfg.parallel_drafting else 1
                self._min_producer_tail_tokens = (
                    1 + spec_rows * spec_cfg.num_speculative_tokens + 1
                )

        # Per-request state
        self.load_specs: dict[str, LoadSpec] = {}  # to be loaded
        self._request_trackers: dict[str, RequestTracker] = {}  # scheduled new requests
        self._unfinished_requests: dict[str, tuple[Request, tuple[list[int], ...]]] = {}
        self._unfinished_request_ids: set[str] = set()

        # save_on_finalize: never save while a request runs; store a producer
        # prefix only once it is finalized (UnifiedKVFinalizedPrefix), when no
        # writer can change its blocks any more.
        self._save_on_finalize = bool(kvc_extra_config.get("save_on_finalize", False))
        self._export_coord = (
            make_store_coordinator(
                vllm_config, kv_cache_config, self._block_size, self._hash_block_size
            )
            if self._save_on_finalize and self.kv_role != "kv_consumer"
            else None
        )
        self._num_workers = vllm_config.parallel_config.world_size
        self._export_tail_segments = int(
            kvc_extra_config.get(
                "export_tail_segments",
                unified_kv_config.store_export_tail_segments,
            )
        )
        self._exports: dict[str, _Export] = {}
        self._pending_exports: list[ReqMeta] = []
        # Handoff exports not yet sent to the workers, and per request the
        # boundary (and monotonic time) a handoff export queued for, which
        # its finalize then need not export again.
        self._pending_handoff_exports: list[ReqMeta] = []
        self._pending_oob_loads: list[ReqMeta] = []
        self._handoff_exports: dict[str, tuple[int, float]] = {}
        self._ext_loaded_tokens: dict[str, int] = {}
        self._next_handoff_sweep = 0.0
        self._checkpoint_stats: dict[str, _CheckpointStats] = {}
        self._next_checkpoint_sweep = 0.0

    def _lookup_tokens(self, request: Request) -> int:
        # Look up against the full prefill range, while leaving at least
        # ``_min_producer_tail_tokens`` uncomputed tokens on a producer handoff
        # request so prefetch() and lookup() probe the exact admissible prefix.
        params = getattr(request, "kv_transfer_params", None)
        min_tail = (
            self._min_producer_tail_tokens
            if self._min_producer_tail_tokens > 1
            and (params and params.get("do_remote_decode"))
            else 0
        )
        if request.num_tokens <= min_tail:
            return 0
        return (request.num_tokens - min_tail) // self._block_size * self._block_size

    def on_new_request(self, request: Request) -> None:
        from vllm.v1.unified_kv.import_handoff import is_unified_kv_import

        if not self.lookup_prefetch or is_unified_kv_import(
            getattr(request, "kv_transfer_params", None)
        ):
            return
        token_len = self._lookup_tokens(request)
        if token_len >= self._block_size:
            self.client.prefetch(request.request_id, token_len, request.block_hashes)

    def get_num_new_matched_tokens(
        self,
        request: Request,
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        """Check for external KV cache hit.

        Returns ``(None, False)`` when an async lookup is still in flight,
        signaling the scheduler to retry this request on a later step.
        """
        from vllm.v1.unified_kv.import_handoff import is_unified_kv_import

        if is_unified_kv_import(getattr(request, "kv_transfer_params", None)):
            return 0, False
        token_len = self._lookup_tokens(request)
        if token_len < self._block_size:
            return 0, False

        num_external_hit_tokens = self.client.lookup(
            request.request_id,
            token_len,
            request.block_hashes,
            non_block=self.lookup_async,
            keep=self.lookup_prefetch,
        )
        if num_external_hit_tokens is None:
            # Lookup not ready yet; scheduler will retry on a later step.
            return None, False

        params = getattr(request, "kv_transfer_params", None)
        min_tail = (
            self._min_producer_tail_tokens
            if (params and params.get("do_remote_decode"))
            else 1
        )
        if request.num_tokens - num_external_hit_tokens < min_tail:
            # Leave enough uncomputed prompt tokens so the producer's final
            # forward runs as a prefill row (recording warm top-k), aligned to
            # a block boundary so the recv-side load mask covers every chunk.
            num_external_hit_tokens = max(
                0,
                (request.num_tokens - min_tail) // self._block_size * self._block_size,
            )

        if num_external_hit_tokens < num_computed_tokens:
            need_to_allocate = 0
        else:
            need_to_allocate = num_external_hit_tokens - num_computed_tokens

        logger.debug(
            "Reqid: %s, Total tokens %d, kvpool hit tokens: %d, need to load: %d",
            request.request_id,
            request.num_tokens,
            num_external_hit_tokens,
            need_to_allocate,
        )

        min_load_tokens = int(
            os.environ.get("UNIFIED_KV_STORE_MIN_LOAD_TOKENS", "512")
        )
        if need_to_allocate <= 0 or (
            min_load_tokens > 0 and need_to_allocate < min_load_tokens
        ):
            if (
                num_external_hit_tokens > 0
                and os.environ.get("UNIFIED_KV_STORE_SKIP_L1_EXISTS", "1") != "0"
            ):
                skip_toks = (
                    min(num_computed_tokens, num_external_hit_tokens)
                    if need_to_allocate > 0
                    else num_external_hit_tokens
                )
                if skip_toks > 0:
                    self._ext_loaded_tokens[request.request_id] = skip_toks
            return 0, False

        self.load_specs[request.request_id] = LoadSpec(
            vllm_cached_tokens=num_computed_tokens,
            kvpool_cached_tokens=num_external_hit_tokens,
            can_load=False,
        )

        return need_to_allocate, self.load_async

    def update_state_after_alloc(
        self,
        request: Request,
        blocks: KVCacheBlocks,
        num_external_tokens: int,
    ):
        """Update state after block allocation."""
        if self.lookup_prefetch:
            self.client.discard(request.request_id)
        local_block_ids: tuple[list[int], ...] = ()
        if num_external_tokens > 0:
            local_block_ids = blocks.get_block_ids()

        self._unfinished_requests[request.request_id] = (request, local_block_ids)
        self._unfinished_request_ids.add(request.request_id)

        if request.request_id not in self.load_specs:
            return

        if num_external_tokens == 0:
            self.load_specs[request.request_id].can_load = False
            self._ext_loaded_tokens.pop(request.request_id, None)
            return

        assert (
            num_external_tokens > 0
            and num_external_tokens
            == self.load_specs[request.request_id].kvpool_cached_tokens
            - self.load_specs[request.request_id].vllm_cached_tokens
        ), (
            f"Mismatch in number of tokens: {num_external_tokens} vs "
            f"{self.load_specs[request.request_id].kvpool_cached_tokens} - "
            f"{self.load_specs[request.request_id].vllm_cached_tokens}"
            f" for request {request.request_id}"
        )

        self.load_specs[request.request_id].can_load = True
        self._ext_loaded_tokens[request.request_id] = self.load_specs[
            request.request_id
        ].kvpool_cached_tokens

    def _handoff_export_tokens(self, num_tokens: int) -> int:
        """Tokens a handoff export of ``num_tokens`` covers; 0 if none."""
        if self._export_coord is None:
            return 0
        lcm_block_size = self._export_coord.lcm_block_size
        return num_tokens // lcm_block_size * lcm_block_size

    def expects_unified_kv_handoff_export(self, num_tokens: int) -> bool:
        return self._handoff_export_tokens(num_tokens) > 0

    def on_unified_kv_handoff(self, prefix: "UnifiedKVHandoffPrefix") -> bool:
        """Pin a prompt at its handoff and queue its export.

        Returns whether an export was queued. The caller must then withhold
        the request's owner binding: until it is acknowledged no consumer
        writeback can rewrite the pinned pages, and the gate only lets it
        through once the copy stopped reading (see export_gate).
        """
        num_tokens = self._handoff_export_tokens(prefix.num_tokens)
        if num_tokens == 0:
            return False
        export_id = self._queue_export(prefix, num_tokens, "handoff")
        if export_id is None:
            return False
        self._handoff_exports[prefix.request_id] = (num_tokens, time.monotonic())
        return True

    def on_unified_kv_checkpoint_tail(self, tail: "UnifiedKVCheckpointTail") -> bool:
        """Queue the store copy of a checkpoint's pinned window tails.

        Takes ``tail.lease``: its pins are released only once every worker
        stored the pages, or after the last retry. The workers read after this
        step's forward (they wait on the step's event), which computes them.
        """
        if self._export_coord is None:
            return False
        request_id = tail.request_id
        stats = self._checkpoint_stats.setdefault(request_id, _CheckpointStats())
        stats.segments += 1
        lease = tail.lease
        if tail.missing_pages or not lease.pins:
            # A hit at the checkpoint needs each group's whole tail.
            lease.release()
            stats.failed += 1
            logger.warning(
                "Mooncake checkpoint skipped: request=%s segment=%d "
                "missing_pages=%d phase=step",
                request_id,
                tail.segment,
                tail.missing_pages,
            )
            return True
        hash_block_size = self._hash_block_size
        block_hashes = tail.block_hashes
        hashes = {}
        page_masks = []
        for group, block_ids in zip(
            self._export_coord.kv_cache_groups, lease.block_ids, strict=True
        ):
            block_size = group.kv_cache_spec.block_size
            page_masks.append(SparsePageMask(tail.segment // block_size, block_ids))
            for page in block_ids:
                index = (page + 1) * block_size // hash_block_size - 1
                hashes[index] = block_hashes[index]
        export_id = (
            f"ukv-export:{request_id}:ckpt{tail.segment}:{uuid.uuid4().hex[:12]}"
        )
        req_meta = ReqMeta(
            req_id=export_id,
            token_len_chunk=tail.segment,
            block_ids=lease.block_ids,  # type: ignore[arg-type]
            block_hashes=SparseBlockHashes(  # type: ignore[arg-type]
                tail.segment // hash_block_size, hashes
            ),
            can_save=True,
            is_last_chunk=True,
            num_prompt_tokens=tail.request.num_prompt_tokens,
            is_export=True,
            page_masks=tuple(page_masks),  # type: ignore[arg-type]
        )
        self._exports[export_id] = _Export(
            lease,
            request_id,
            tail.segment,
            time.monotonic(),
            "step",
            req_meta=req_meta,
        )
        stats.outstanding += 1
        self._pending_exports.append(req_meta)
        self._log_checkpoint_queued(request_id, tail.segment, req_meta, 1)
        return True

    @staticmethod
    def _log_checkpoint_queued(
        request_id: str, segment: int, req_meta: ReqMeta, attempt: int
    ) -> None:
        assert req_meta.page_masks is not None
        logger.info(
            "Mooncake checkpoint queued: request=%s segment=%d pages=%d "
            "attempt=%d phase=step",
            request_id,
            segment,
            sum(len(mask.pages) for mask in req_meta.page_masks),  # type: ignore[union-attr]
            attempt,
        )

    def _finish_checkpoint(self, export: _Export, written: bool) -> None:
        stats = self._checkpoint_stats.get(export.request_id)
        if stats is None:
            return
        stats.outstanding -= 1
        if written:
            stats.written += 1
        else:
            stats.failed += 1
        self._maybe_log_checkpoint_summary(export.request_id)

    def _maybe_log_checkpoint_summary(self, request_id: str) -> None:
        stats = self._checkpoint_stats.get(request_id)
        if stats is None or not stats.finished or stats.outstanding:
            return
        del self._checkpoint_stats[request_id]
        logger.info(
            "Mooncake checkpoint summary: request=%s segments=%d written=%d "
            "failed=%d phase=step",
            request_id,
            stats.segments,
            stats.written,
            stats.failed,
        )

    def _expire_checkpoint_exports(self, now: float) -> None:
        for export_id, export in list(self._exports.items()):
            if export.phase != "step" or now - export.started < _CHECKPOINT_PIN_TTL_S:
                continue
            del self._exports[export_id]
            export.lease.release()
            logger.error(
                "Mooncake checkpoint expired: request=%s segment=%d "
                "seconds=%.1f attempts=%d phase=step",
                export.request_id,
                export.num_tokens,
                now - export.started,
                export.attempts,
            )
            self._finish_checkpoint(export, written=False)

    def pop_pending_handoff_exports(self) -> list[ReqMeta] | None:
        """Drain the handoff exports queued since the last drain."""
        if not self._pending_handoff_exports:
            return None
        exports, self._pending_handoff_exports = self._pending_handoff_exports, []
        return exports

    def pop_pending_store_loads(self) -> list[ReqMeta] | None:
        """Drain the out-of-band store loads queued since the last drain."""
        pending = getattr(self, "_pending_oob_loads", None)
        if not pending:
            return None
        loads = list(pending)
        pending.clear()
        return loads

    def on_unified_kv_finalized(self, prefix: "UnifiedKVFinalizedPrefix") -> None:
        """Pin a finalized producer prefix and queue its export."""
        if self._export_coord is None:
            return
        lcm_block_size = self._export_coord.lcm_block_size
        num_tokens = prefix.num_tokens // lcm_block_size * lcm_block_size
        if num_tokens == 0:
            return
        covered = self._handoff_exports.pop(prefix.request_id, None)
        if covered is not None and covered[0] == num_tokens:
            logger.info(
                "Mooncake export skipped: request=%s tokens=%d "
                "reason=covered_at_handoff phase=finalize missing_by_group=-",
                prefix.request_id,
                num_tokens,
            )
            return
        self._queue_export(prefix, num_tokens, "full")

    def _queue_export(
        self,
        prefix: "UnifiedKVFinalizedPrefix | UnifiedKVHandoffPrefix",
        num_tokens: int,
        phase: str,
    ) -> str | None:
        """Pin ``prefix`` below ``num_tokens``; queue and return its export."""
        assert self._export_coord is not None
        # Strict: the replay boundary is the export's minimum usable unit;
        # a prefix whose replay tail is gone is dropped whole, as before.
        strict_masks = self._export_coord.replay_mask(
            num_tokens, prefix.num_prompt_tokens
        )
        # Best effort: also store the trailing checkpoint tails the retention
        # interval keeps locally, so a follow-up turn that diverges before
        # the replay boundary can still hit the last covered checkpoints.
        # Under pressure some tails are already evicted; pinning is
        # all-or-nothing, so requiring them would amplify a per-page
        # eviction rate into whole-export failures. Pin what survives and
        # shrink the export mask to the resolved pages instead. The tail set
        # is capped to the trailing segments: pins hold blocks until the
        # store copy finishes, and exporting every checkpoint under load
        # costs more pool residency than the reuse it recovers.
        wanted_masks = self._export_coord.tail_mask(
            num_tokens,
            prefix.num_prompt_tokens,
            self._export_tail_segments,
        )
        skip_below_token = 0
        ext_loaded_map = getattr(self, "_ext_loaded_tokens", None)
        if (
            phase == "handoff"
            and ext_loaded_map is not None
            and os.environ.get("UNIFIED_KV_STORE_SKIP_LOADED_PREFIX", "1") != "0"
        ):
            ext_loaded = ext_loaded_map.pop(prefix.request_id, 0)
            req_obj = getattr(prefix, "request", None)
            if ext_loaded > 0 and not getattr(req_obj, "_had_kv_load_failure", False):
                lcm = self._export_coord.lcm_block_size
                skip_below_token = min(num_tokens, (ext_loaded // lcm) * lcm)
        if skip_below_token > 0:
            trimmed_strict: list[list[bool] | None] = list(strict_masks)
            trimmed_wanted: list[list[bool] | None] = list(wanted_masks)
            for g_idx, group in enumerate(self._export_coord.kv_cache_groups):
                if strict_masks[g_idx] is not None:
                    # Leave bounded/windowed groups untouched.
                    continue
                bsize = _unwrap_spec(group.kv_cache_spec).block_size
                npages = num_tokens // bsize
                skip_pages = min(npages, skip_below_token // bsize)
                if skip_pages <= 0:
                    continue
                trimmed_strict[g_idx] = [False] * skip_pages + [True] * (
                    npages - skip_pages
                )
                w_mask = wanted_masks[g_idx]
                if w_mask is None:
                    trimmed_wanted[g_idx] = list(trimmed_strict[g_idx])  # type: ignore[arg-type]
                else:
                    trimmed_wanted[g_idx] = [False] * skip_pages + list(
                        w_mask[skip_pages:npages]
                    )
            strict_masks = tuple(trimmed_strict)
            wanted_masks = tuple(trimmed_wanted)
        try:
            lease = prefix.pin(num_tokens, wanted_masks, allow_missing=True)
        except ValueError as exc:
            self._log_skipped(prefix.request_id, num_tokens, str(exc), phase, {})
            return None
        if (
            phase == "handoff"
            and lease.num_pinned_blocks == 0
            and os.environ.get("UNIFIED_KV_STORE_SKIP_EMPTY_EXPORT", "1") != "0"
        ):
            lease.release()
            return None
        ok, masks, dropped_tails, missing = resolve_export_masks(
            wanted_masks, strict_masks, lease.block_ids
        )
        if not ok:
            lease.release()
            # The first missing group names the reason, as before; the
            # counts cover every group, since that one can mask the others.
            self._log_skipped(
                prefix.request_id,
                num_tokens,
                f"unpinnable_page:group={min(missing)}",
                phase,
                missing,
            )
            return None
        export_id = f"ukv-export:{prefix.request_id}:{uuid.uuid4().hex[:12]}"
        self._exports[export_id] = _Export(
            lease, prefix.request_id, num_tokens, time.monotonic(), phase
        )
        req_meta = ReqMeta(
            req_id=export_id,
            token_len_chunk=num_tokens,
            block_ids=lease.block_ids,
            block_hashes=list(prefix.block_hashes),
            can_save=True,
            is_last_chunk=True,
            num_prompt_tokens=prefix.num_prompt_tokens,
            is_export=True,
            page_masks=masks,
            handoff_of=prefix.request_id if phase == "handoff" else None,
        )
        if phase == "handoff":
            self._pending_handoff_exports.append(req_meta)
        else:
            self._pending_exports.append(req_meta)
        logger.info(
            "Mooncake export queued: request=%s export=%s tokens=%d "
            "skip_below=%d pinned_blocks=%d relocated_pages=%d dropped_tails=%d "
            "phase=%s",
            prefix.request_id,
            export_id,
            num_tokens,
            skip_below_token,
            lease.num_pinned_blocks,
            lease.relocated_pages,
            dropped_tails,
            phase,
        )
        return export_id

    @staticmethod
    def _log_skipped(
        request_id: str,
        num_tokens: int,
        reason: str,
        phase: str,
        missing: dict[int, int],
    ) -> None:
        logger.info(
            "Mooncake export skipped: request=%s tokens=%d reason=%s phase=%s "
            "missing_by_group=%s",
            request_id,
            num_tokens,
            reason,
            phase,
            _format_missing(missing),
        )

    def has_pending_exports(self) -> bool:
        return bool(self._exports)

    def update_connector_worker_meta(self, worker_meta: object | None) -> None:
        """Release an export's pins once every worker stopped reading them."""
        if not isinstance(worker_meta, MooncakeStoreWorkerMetadata):
            return
        for export_id in worker_meta.failed_exports:
            export = self._exports.get(export_id)
            if export is not None:
                export.failed = True
        for export_id, count in worker_meta.finished_exports.items():
            export = self._exports.get(export_id)
            if export is None:
                continue
            export.finished_workers += count
            if export.finished_workers < self._num_workers:
                continue
            if export.phase == "step":
                self._finish_step_export(export_id, export)
                continue
            del self._exports[export_id]
            export.lease.release()
            if export.failed:
                # Some key never reached the store: let the finalize export
                # the prefix again instead of trusting the handoff.
                if export.phase == "handoff":
                    self._handoff_exports.pop(export.request_id, None)
                logger.warning(
                    "Mooncake export incomplete: request=%s export=%s phase=%s",
                    export.request_id,
                    export_id,
                    export.phase,
                )
            logger.info(
                "Mooncake export done: request=%s export=%s tokens=%d "
                "seconds=%.3f phase=%s",
                export.request_id,
                export_id,
                export.num_tokens,
                time.monotonic() - export.started,
                export.phase,
            )

    def _finish_step_export(self, export_id: str, export: _Export) -> None:
        if export.failed and export.attempts < _CHECKPOINT_MAX_ATTEMPTS:
            # Keep the pins: once released, the window's freed blocks may be
            # reused, and nothing else can store this checkpoint.
            assert export.req_meta is not None
            export.attempts += 1
            export.finished_workers = 0
            export.failed = False
            self._pending_exports.append(export.req_meta)
            self._log_checkpoint_queued(
                export.request_id, export.num_tokens, export.req_meta, export.attempts
            )
            return
        del self._exports[export_id]
        export.lease.release()
        if export.failed:
            logger.error(
                "Mooncake checkpoint gave up: request=%s segment=%d attempts=%d "
                "phase=step",
                export.request_id,
                export.num_tokens,
                export.attempts,
            )
        else:
            logger.info(
                "Mooncake checkpoint done: request=%s segment=%d seconds=%.3f "
                "phase=step",
                export.request_id,
                export.num_tokens,
                time.monotonic() - export.started,
            )
        self._finish_checkpoint(export, written=not export.failed)

    def _skip_save_offset(self, req_id: str, request_obj: Any) -> int:
        if os.environ.get("UNIFIED_KV_STORE_SKIP_LOADED_PREFIX", "1") == "0":
            return 0
        if getattr(request_obj, "_had_kv_load_failure", False):
            return 0
        ext_loaded = self._ext_loaded_tokens.get(req_id, 0)
        if ext_loaded <= 0:
            return 0
        return (ext_loaded // self._block_size) * self._block_size

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        """Build connector metadata for this scheduler step."""
        force_skip_save = self.kv_role == "kv_consumer"
        skip_save = force_skip_save or self._save_on_finalize

        for finished_req_id in scheduler_output.finished_req_ids:
            self.client.discard(finished_req_id)
            self.load_specs.pop(finished_req_id, None)
            self._ext_loaded_tokens.pop(finished_req_id, None)
            self._request_trackers.pop(finished_req_id, None)
            self._unfinished_requests.pop(finished_req_id, None)
            self._unfinished_request_ids.discard(finished_req_id)

        preempted_ids = scheduler_output.preempted_req_ids or set()
        for req_id in preempted_ids:
            self.load_specs.pop(req_id, None)
            self._ext_loaded_tokens.pop(req_id, None)
            if request_tracker := self._request_trackers.get(req_id):
                request_tracker.reset()
            self._unfinished_requests.pop(req_id, None)

        meta = MooncakeStoreConnectorMetadata(
            self._unfinished_request_ids,
            preempted_ids,
        )

        # Handle new requests
        for request in scheduler_output.scheduled_new_reqs:
            load_spec = self.load_specs.pop(request.req_id, None)
            num_tokens_to_compute = (
                request.num_computed_tokens
                + scheduler_output.num_scheduled_tokens[request.req_id]
            )
            assert request.req_id in self._unfinished_requests
            request_tuple = self._unfinished_requests.get(request.req_id)
            request_real = request_tuple[0]  # type: ignore[index]

            if isinstance(request.block_ids, tuple):
                # Multi-group: preserve per-group structure.
                unfolded_block_ids = tuple(b.copy() for b in request.block_ids)
            else:
                # Single-group legacy: list[int] -> 1-tuple.
                unfolded_block_ids = (request.block_ids.copy(),)

            prefill_tokens = _new_req_prefill_tokens(request)
            request_tracker = RequestTracker(
                req_id=request.req_id,
                token_len=num_tokens_to_compute,
                allocated_block_ids=unfolded_block_ids,
                num_saved_tokens=0,
                token_ids=prefill_tokens[:num_tokens_to_compute],
                prefill_end_tokens=len(prefill_tokens),
            )
            self._request_trackers[request.req_id] = request_tracker

            last_chunk_tokens_num = (
                len(prefill_tokens) // self._block_size * self._block_size
            )

            req_meta = ReqMeta.from_request_tracker(
                request_tracker,
                self._block_size,
                load_spec=load_spec,
                skip_save=skip_save,
                block_hashes=request_real.block_hashes,
                is_last_chunk=(request_tracker.token_len >= last_chunk_tokens_num),
                save_start_offset=self._skip_save_offset(request.req_id, request_real),
            )
            if req_meta is not None:
                meta.add_request(req_meta)

        # Handle cached (running, or MRV1 resumed-from-preemption) requests
        cached_reqs = scheduler_output.scheduled_cached_reqs
        if not force_skip_save:
            for i, req_id in enumerate(cached_reqs.req_ids):
                new_block_ids = cached_reqs.new_block_ids[i]
                if not new_block_ids:
                    continue

                req_meta = None
                if req_id in cached_reqs.resumed_req_ids:
                    # Resumed after preemption
                    if isinstance(new_block_ids, tuple):
                        new_block_ids = tuple(b.copy() for b in new_block_ids)
                    else:
                        new_block_ids = (new_block_ids.copy(),)
                    load_spec = self.load_specs.pop(req_id, None)
                    request_tuple = self._unfinished_requests.get(req_id)
                    request_real = request_tuple[0]  # type: ignore[index]
                    num_tokens_to_compute = (
                        request_real.num_computed_tokens
                        + scheduler_output.num_scheduled_tokens[req_id]
                    )
                    # On resume, the request re-prefills prompt + previously
                    # generated tokens (all_token_ids).
                    prefill_tokens = list(request_real.all_token_ids)
                    request_tracker = RequestTracker(
                        req_id=req_id,
                        token_len=num_tokens_to_compute,
                        allocated_block_ids=new_block_ids,
                        num_saved_tokens=0,
                        token_ids=prefill_tokens[:num_tokens_to_compute].copy(),
                        prefill_end_tokens=len(prefill_tokens),
                    )
                    self._request_trackers[req_id] = request_tracker

                    last_chunk_tokens_num = (
                        len(prefill_tokens) // self._block_size * self._block_size
                    )
                    req_meta = ReqMeta.from_request_tracker(
                        request_tracker,
                        self._block_size,
                        load_spec=load_spec,
                        skip_save=skip_save,
                        block_hashes=request_real.block_hashes,
                        is_last_chunk=(
                            request_tracker.token_len >= last_chunk_tokens_num
                        ),
                        save_start_offset=self._skip_save_offset(req_id, request_real),
                    )
                else:
                    # Decode/chunked request
                    request_tracker = self._request_trackers[req_id]
                    num_new_tokens = scheduler_output.num_scheduled_tokens[req_id]
                    req_tuple = self._unfinished_requests.get(req_id)
                    if req_tuple:
                        unfinished_req = req_tuple[0]
                        num_current_tokens = request_tracker.token_len
                        new_token_ids = unfinished_req.all_token_ids[
                            num_current_tokens : num_current_tokens + num_new_tokens
                        ]
                        request_tracker.token_len += len(new_token_ids)
                    else:
                        raise ValueError(
                            f"Request {req_id} is not in _unfinished_requests"
                        )
                    num_computed_token = cached_reqs.num_computed_tokens[i]
                    # Use the tracker's snapshot of the prefill range so resumed
                    # requests keep saving past the original prompt boundary.
                    prefill_end = request_tracker.prefill_end_tokens
                    if num_computed_token >= prefill_end:
                        continue
                    request_tracker.update(new_block_ids)

                    last_chunk_tokens_num = (
                        prefill_end // self._block_size * self._block_size
                    )
                    req_meta = ReqMeta.from_request_tracker(
                        request_tracker,
                        self._block_size,
                        load_spec=None,
                        skip_save=skip_save,
                        block_hashes=unfinished_req.block_hashes,
                        is_last_chunk=(
                            request_tracker.token_len >= last_chunk_tokens_num
                        ),
                        save_start_offset=self._skip_save_offset(req_id, unfinished_req),
                    )

                if req_meta is not None:
                    meta.add_request(req_meta)

        # Handle requests with pending load specs not yet scheduled
        from vllm.v1.unified_kv import ctrl_channel

        oob_loads = ctrl_channel.cmd_channel_enabled()
        request_ids = [req.req_id for req in scheduler_output.scheduled_new_reqs]
        for request_id, (
            unfinished_req,
            block_ids,
        ) in self._unfinished_requests.items():
            if request_id not in request_ids and request_id not in cached_reqs.req_ids:
                load_spec = self.load_specs.pop(request_id, None)
                if not load_spec or not load_spec.can_load:
                    continue
                num_tokens_to_compute = load_spec.kvpool_cached_tokens
                request_tracker = RequestTracker(
                    req_id=request_id,
                    token_len=num_tokens_to_compute,
                    allocated_block_ids=block_ids,
                    num_saved_tokens=0,
                )
                self._request_trackers[request_id] = request_tracker
                req_meta = ReqMeta.from_request_tracker(
                    request_tracker,
                    self._block_size,
                    load_spec=load_spec,
                    skip_save=None,
                    block_hashes=unfinished_req.block_hashes,
                )
                if req_meta is not None:
                    if oob_loads:
                        if self._pending_oob_loads is None:
                            self._pending_oob_loads = []
                        self._pending_oob_loads.append(req_meta)
                    else:
                        meta.add_request(req_meta)

        # Handoff exports nobody submitted eagerly go with this step; their
        # gate holds stay EXPECTED until the workers start them.
        for req_meta in tuple(self._pending_handoff_exports) + tuple(
            self._pending_exports
        ):
            meta.add_request(req_meta)
        self._pending_handoff_exports = []
        self._pending_exports = []
        now = time.monotonic()
        if self._handoff_exports and now >= self._next_handoff_sweep:
            self._next_handoff_sweep = now + 60.0
            self._handoff_exports = {
                request_id: record
                for request_id, record in self._handoff_exports.items()
                if now - record[1] < _HANDOFF_RECORD_TTL_S
            }
        if self._checkpoint_stats and now >= self._next_checkpoint_sweep:
            self._next_checkpoint_sweep = now + 10.0
            self._expire_checkpoint_exports(now)
        return meta

    def request_finished(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        """Determine whether to delay freeing blocks for async save."""
        stats = self._checkpoint_stats.get(request.request_id)
        if stats is not None:
            stats.finished = True
            self._maybe_log_checkpoint_summary(request.request_id)
        if self.kv_role == "kv_consumer" or self._save_on_finalize:
            return False, None
        tracker = self._request_trackers.get(request.request_id)
        # Missing tracker can happen when the request is aborted before the
        # connector observes the normal finished lifecycle or is preempted
        # before finishing.
        if tracker is None or tracker.num_saved_tokens <= 0:
            return False, None
        total_blocks = sum(len(g) for g in block_ids)
        delay_free_blocks = total_blocks > 0
        if delay_free_blocks:
            logger.debug(
                "Delaying free of %d blocks for request %s",
                total_blocks,
                request.request_id,
            )
        return delay_free_blocks, None

    def reset_store(self) -> bool:
        """Trigger a global ``remove_all(force=True)`` on the Mooncake master.

        Routes through the existing LookupKey ZMQ admin channel to worker
        rank 0, which owns the ``MooncakeDistributedStore`` handle.

        Ordering assumption: caller (typically
        ``Scheduler.reset_connector_cache``, invoked via
        ``reset_prefix_cache(reset_connector=True)``) MUST ensure no
        in-flight Mooncake lookups or transfers. For RL workflows this is
        satisfied at the step boundary after weight updates and rollout
        drain. Violating this can allow stale KV to be served on the next
        request, defeating the hard-reset guarantee.

        Returns True on ACK from worker, False on NACK or RPC error.
        """
        try:
            ok = self.client.reset()
            if ok:
                logger.info("Mooncake store reset via remove_all succeeded.")
            else:
                logger.warning("Mooncake store reset returned NACK from worker.")
            return ok
        except Exception as e:
            logger.error("Mooncake reset_store RPC failed: %s", e)
            return False
