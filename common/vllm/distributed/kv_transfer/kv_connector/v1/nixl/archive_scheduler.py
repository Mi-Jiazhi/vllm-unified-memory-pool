# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler-owned archive transactions; timeouts never imply DMA retirement."""

from __future__ import annotations

import hashlib
import os
import sys
import time
import uuid
from collections import Counter, OrderedDict
from dataclasses import dataclass, field, fields
from math import lcm
from typing import TYPE_CHECKING, Any

import msgspec

from vllm.logger import init_logger
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.kv_cache_utils import get_request_block_hasher
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.request import Request, RequestStatus
from vllm.v1.unified_kv.archive import ArchiveGroupSpec, ArchivePlan, plan_archive_pages
from vllm.v1.unified_kv.config import get_unified_kv_config
from vllm.v1.unified_kv.finalize import UnifiedKVFinalizedPrefix
from vllm.v1.unified_kv.handoff import get_unified_kv_request_handoff

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler import (
        NixlBaseConnectorScheduler,
    )
    from vllm.v1.core.kv_cache_manager import KVCacheManager

logger = init_logger(__name__)


def archive_hash_fingerprint(vllm_config: VllmConfig) -> str | None:
    """Require reproducible native hash roots on both engines."""
    seed = os.environ.get("PYTHONHASHSEED")
    if seed is None or not seed.isdecimal() or not 0 <= int(seed) <= 4294967295:
        return None
    from vllm.version import __version__

    value = (
        "ukv-archive-hash-v1",
        __version__,
        tuple(sys.version_info[:3]),
        vllm_config.cache_config.prefix_caching_hash_algo,
        seed,
    )
    return hashlib.sha256(msgspec.msgpack.encode(value)).hexdigest()


def _by_stage(completed: list[dict[str, Any]]) -> dict[str, list[float]]:
    """Each worker stage's times across ranks, in first-reached order."""
    stages: dict[str, list[float]] = {}
    for payload in completed:
        raw = payload.get("stages")
        if type(raw) is dict:
            for stage, value in raw.items():
                stages.setdefault(stage, []).append(value)
    return dict(sorted(stages.items(), key=lambda item: min(item[1])))


def _common_plan(plan: ArchivePlan) -> tuple[Any, ...]:
    return tuple(
        getattr(plan, item.name)
        for item in fields(ArchivePlan)
        if item.name not in ("tp_rank", "pp_rank", "pages")
    )


@dataclass
class _Transaction:
    archive_id: str
    request_id: str
    producer: bool
    started: float
    plans: dict[int, ArchivePlan] = field(default_factory=dict)
    # The validated wire form each rank reported, re-sent with commands.
    wires: dict[int, dict[str, Any]] = field(default_factory=dict)
    events: dict[tuple[str, int], dict[str, Any]] = field(default_factory=dict)
    held: set[tuple[int | None, int]] = field(default_factory=set)
    spec: dict[str, Any] | None = None
    synthetic: Request | None = None
    targets: tuple[dict[str, Any], ...] = ()
    prepared: bool = False
    cancelled: bool = False
    reason: str = ""
    kind: str = "archive"
    # Restore with a store export: the synthetic request's boundary, replay
    # length and kind ("generated" or "repair"), and the blocks pinned as its
    # producer-side copy sources until the transaction ends.
    export: dict[str, Any] | None = None
    export_pins: list[Any] = field(default_factory=list)

    def wire_plans(self) -> dict[int, dict[str, Any]]:
        return {
            rank: self.wires[rank] if rank in self.wires else plan.to_wire()
            for rank, plan in self.plans.items()
        }


class NixlArchiveScheduler:
    def __init__(self, connector_scheduler: NixlBaseConnectorScheduler) -> None:
        self.owner = connector_scheduler
        self.cfg = get_unified_kv_config()
        self._archive_enabled = self.cfg.enabled and self.cfg.archive_enabled
        self._restore_enabled = self.cfg.enabled and self.cfg.apc_restore
        self._enabled = self._archive_enabled or self._restore_enabled
        self._manager: KVCacheManager | None = None
        self._requests: dict[str, Request] = {}
        self._reserved: int | dict[int | None, int] = 0
        self._transactions: dict[str, _Transaction] = {}
        self._commands: list[dict[str, Any]] = []
        self._events: list[dict[str, Any]] = []
        self._finalized: list[UnifiedKVFinalizedPrefix] = []
        self._free_after_dispatch: list[Request] = []
        self._tombstones: OrderedDict[str, tuple[bool, bytes]] = OrderedDict()
        # Unlike the bounded tombstones, this guard lives as long as its original
        # request. An evicted tombstone cannot resurrect a still-held request.
        self._seen_requests: dict[tuple[str, int, int], str] = {}
        parallel = self.owner.vllm_config.parallel_config
        self._tp_size = parallel.tensor_parallel_size
        self._pp_size = getattr(parallel, "pipeline_parallel_size", 1)
        # One block id spans every pipeline stage: a transaction takes a plan
        # and an event from every (pp, tp) worker, by its engine-wide rank.
        self._world_size = self._pp_size * self._tp_size
        self._fingerprint = (
            archive_hash_fingerprint(self.owner.vllm_config)
            if self._archive_enabled
            else None
        )
        # (Assistant, </think>): how a non-thinking chat prompt ends; () when
        # the tokenizer has no such tokens. Resolved on first use.
        self._chat_prompt_end: tuple[int, ...] | None = None

    @property
    def pending(self) -> bool:
        return bool(
            self._transactions
            or self._commands
            or self._events
            or self._free_after_dispatch
        )

    def update_events(self, events: tuple[dict, ...]) -> None:
        if self._enabled:
            self._events.extend(events)

    def take_commands(self) -> tuple[dict, ...]:
        commands = tuple(self._commands)
        self._commands.clear()
        return commands

    def advance(
        self,
        kv_cache_manager: KVCacheManager,
        requests: dict[str, Request],
        reserved_blocks: dict | int,
    ) -> None:
        if not self._enabled:
            return
        self._manager = kv_cache_manager
        self._requests = requests
        self._reserved = reserved_blocks
        self._free_synthetics(kv_cache_manager)
        for key in tuple(self._seen_requests):
            request = requests.get(key[0])
            if request is None or request.request_generation != key[1]:
                self._seen_requests.pop(key)
        events, self._events = self._events, []
        for event in events:
            self._receive(event)
        now = time.monotonic()
        for txn in tuple(self._transactions.values()):
            if now - txn.started >= (
                self.cfg.apc_restore_timeout_s
                if txn.kind == "restore"
                else self.cfg.archive_timeout_s
            ):
                self._cancel(txn, "timeout")
            self._advance_transaction(txn)

    def _free_synthetics(self, kv_cache_manager: KVCacheManager) -> None:
        # A synthetic's prompt pages copy blocks the original keeps cached.
        for synthetic in self._free_after_dispatch:
            kv_cache_manager.uncache_duplicate_blocks(synthetic.request_id)
            kv_cache_manager.free(synthetic)
        self._free_after_dispatch.clear()

    def _groups(self) -> tuple[ArchiveGroupSpec, ...]:
        result = []
        for group_id, group in enumerate(self.owner.kv_cache_config.kv_cache_groups):
            spec = group.kv_cache_spec
            specs = (
                tuple(spec.kv_cache_specs[name] for name in group.layer_names)
                if isinstance(spec, UniformTypeKVCacheSpecs)
                else (spec,)
            )
            supported = (
                FullAttentionSpec,
                MLAAttentionSpec,
                SlidingWindowSpec,
                SlidingWindowMLASpec,
            )
            if any(type(item) not in supported for item in specs):
                raise ValueError("unsupported_cache_spec")
            geometry = {
                (
                    item.block_size,
                    item.sliding_window
                    if isinstance(item, SlidingWindowSpec)
                    else None,
                )
                for item in specs
            }
            if len(geometry) != 1:
                raise ValueError("nonuniform_cache_group")
            block_size, window = geometry.pop()
            result.append(
                ArchiveGroupSpec(group_id, tuple(group.layer_names), block_size, window)
            )
        if not result:
            raise ValueError("no_cache_groups")
        return tuple(result)

    def _unsupported(self, request: Request, in_flight_ok: bool = False) -> str | None:
        assert self._manager is not None
        config = self.owner.vllm_config
        if config.speculative_config is not None or self._manager.use_eagle:
            return "speculative_decode"
        parallel = config.parallel_config
        if any(
            getattr(parallel, name, 1) != 1
            for name in (
                "decode_context_parallel_size",
                "prefill_context_parallel_size",
            )
        ):
            return "unsupported_parallelism"
        if request.lora_request is not None:
            return "lora_hash_metadata"
        if request.mm_features or request.prompt_embeds is not None:
            return "multimodal_hash_metadata"
        if request.prompt_token_ids is None or request.resumable:
            return "unsupported_request"
        if request.spec_token_ids or (
            request.num_output_placeholders and not in_flight_ok
        ):
            return "unresolved_tokens"
        return None

    def _physical_blocks(self, request_id: str) -> set[tuple[int | None, int]]:
        assert self._manager is not None
        rows = self._manager.get_blocks(request_id).blocks
        managers = self._manager.coordinator.single_type_managers
        return {
            (manager.block_pool.namespace_id, block.block_id)
            for manager, row in zip(managers, rows, strict=True)
            for block in row
            if not block.is_null and block.block_id > 0
        }

    def _within_budget(self, held: set[tuple[int | None, int]]) -> bool:
        all_held = set(held)
        for txn in self._transactions.values():
            all_held.update(txn.held)
        return len(all_held) <= self.cfg.archive_max_blocks

    def request_finished(self, request: Request, block_ids: Any) -> bool:
        if not self._enabled or self._manager is None or self.cfg.role != "consumer":
            return False
        for txn in self._transactions.values():
            if txn.request_id == request.request_id:
                return (
                    txn.spec is not None
                    and txn.spec["consumer_generation"] == request.request_generation
                )
        params = request.kv_transfer_params or {}
        if params.get("do_remote_decode") or request.status not in (
            RequestStatus.FINISHED_STOPPED,
            RequestStatus.FINISHED_LENGTH_CAPPED,
        ):
            return False
        if request.abort_immediately or params.get("do_remote_prefill"):
            return False
        reason = "archive_disabled"
        if self._archive_enabled:
            reason = self._start_archive(request, block_ids, params)
            if reason is None:
                return True
        if self._restore_enabled and params.get("apc_restore") is True:
            if self._restore_adds_nothing(request, params):
                self._log(None, "skipped", "prompt_exported", request.request_id)
                return False
            restore_reason = self._start_restore(request, block_ids, params)
            if restore_reason is None:
                return True
            reason = f"{reason}; restore: {restore_reason}"
        elif not self._archive_enabled:
            # Restore is on by default; a producer that does not serve it
            # gives nothing to attempt, hence nothing to log.
            return False
        self._log(None, "rejected", reason, request.request_id)
        return False

    def _inflight(self, kind: str) -> int:
        return sum(txn.kind == kind for txn in self._transactions.values())

    def _max_inflight(self, kind: str) -> int:
        if kind == "restore":
            return self.cfg.apc_restore_max_inflight
        return self.cfg.archive_max_inflight

    def _check_remote_identity(self, params: dict[str, Any]) -> None:
        if type(params.get("tp_size")) is not int or params["tp_size"] != self._tp_size:
            raise ValueError("unequal_tp")
        if params.get("pp_size", 1) != self._pp_size:
            raise ValueError("unequal_pp")
        for name in ("remote_request_id", "remote_engine_id"):
            if type(params.get(name)) is not str or not params[name]:
                raise ValueError("missing_remote_identity")
        for name, minimum in (
            ("prefill_request_id", 1),
            ("request_generation", 0),
            ("remote_num_tokens", 1),
        ):
            if type(params.get(name)) is not int or params[name] < minimum:
                raise ValueError("missing_remote_identity")

    def _layer_block_sizes(self, layer_names: set[str]) -> dict[str, int]:
        sizes = {}
        for group in self.owner.kv_cache_config.kv_cache_groups:
            spec = group.kv_cache_spec
            for name in group.layer_names:
                if name in layer_names:
                    item = (
                        spec.kv_cache_specs[name]
                        if isinstance(spec, UniformTypeKVCacheSpecs)
                        else spec
                    )
                    sizes[name] = item.block_size
        if set(sizes) != layer_names:
            raise ValueError("unknown_restore_layer")
        return dict(sorted(sizes.items()))

    def _start_restore(
        self, request: Request, block_ids: Any, params: dict[str, Any]
    ) -> str | None:
        """Hold a finished request until the producer re-homes its pages.

        Returns:
            None if a restore transaction started, else the rejection reason.
        """
        assert self._manager is not None
        if self._inflight("restore") >= self._max_inflight("restore"):
            return "inflight_budget"
        try:
            handoff = get_unified_kv_request_handoff(
                params, request_id=request.request_id
            )
            layers = {
                name
                for name, mode in (
                    handoff.transfer_mode_by_layer.items() if handoff else ()
                )
                if mode == "partial"
            }
            if not layers:
                raise ValueError("not_partial_demand")
            self._check_remote_identity(params)
            rows = self._manager.get_block_ids(request.request_id)
            if tuple(map(tuple, rows)) != tuple(map(tuple, block_ids)):
                raise ValueError("stale_scheduler_blocks")
            block_sizes = self._layer_block_sizes(layers)
        except (ValueError, TypeError, KeyError) as exc:
            return str(exc)
        archive_id = f"{self.owner.engine_id}:{uuid.uuid4().hex}"
        export = self._export_fields(request, params, set(block_sizes))
        spec = dict(
            kind="restore",
            archive_id=archive_id,
            producer_request_id=params["remote_request_id"],
            consumer_request_id=request.request_id,
            prefill_request_id=params["prefill_request_id"],
            request_generation=params["request_generation"],
            consumer_generation=request.request_generation,
            handoff_epoch=handoff.handoff_epoch,
            producer_engine_id=params["remote_engine_id"],
            consumer_engine_id=self.owner.engine_id,
            tp_size=self._tp_size,
            num_prompt_tokens=request.num_prompt_tokens,
            num_tokens=request.num_prompt_tokens,
            token_ids=(),
            block_hashes=(),
            hash_block_size=1,
            hash_fingerprint="restore",
            group_layers=(),
            restore_layers=block_sizes,
            scheduler_blocks=tuple(map(tuple, rows)),
        )
        spec.update(export)
        txn = _Transaction(
            archive_id,
            request.request_id,
            False,
            time.monotonic(),
            spec=spec,
            kind="restore",
        )
        self._transactions[archive_id] = txn
        self._commands.append(
            dict(
                kind="freeze",
                archive_id=archive_id,
                request_id=txn.request_id,
                spec=spec,
            )
        )
        self._log(txn, "freezing")
        return None

    def _export_fields(
        self, request: Request, params: dict[str, Any], restore_layers: set[str]
    ) -> dict[str, Any]:
        """Restore spec fields for a producer that exports to a store.

        The consumer then offers every page it holds that an exported prefix
        needs (once per layer group where the restore covers none of its
        layers), and, when the generated tokens are worth storing, extends
        the plan to their last aligned boundary (``num_tokens``) with the
        tokens past the prompt.
        """
        groups = self._export_groups(params)
        if groups is None:
            return {}
        alignment = self._export_alignment(groups)
        fields_ = dict(
            export=True,
            groups=tuple(
                dict(
                    group_id=group.group_id,
                    layer_names=group.layer_names,
                    block_size=group.block_size,
                    sliding_window=group.sliding_window,
                )
                for group in groups
            ),
            scheduler_block_size=alignment,
            group_layers=tuple(
                group.layer_names
                for group in groups
                if len(group.layer_names) > 1
                and not restore_layers.intersection(group.layer_names)
            ),
        )
        boundary = self._generated_boundary(request, params, alignment)
        if boundary:
            fields_.update(
                num_tokens=boundary,
                token_ids=tuple(
                    request.all_token_ids[request.num_prompt_tokens : boundary]
                ),
            )
        return fields_

    def _export_groups(
        self, params: dict[str, Any]
    ) -> tuple[ArchiveGroupSpec, ...] | None:
        """The cache groups a restore would export, or None without an export."""
        if not (self.cfg.store_export and params.get("ukv_export") is True):
            return None
        try:
            return self._groups()
        except ValueError:
            return None

    def _export_alignment(self, groups: tuple[ArchiveGroupSpec, ...]) -> int:
        assert self._manager is not None
        return lcm(
            self._manager.coordinator.scheduler_block_size,
            self._manager.coordinator.block_pool.hash_block_size,
            *(group.block_size for group in groups),
        )

    def _generated_boundary(
        self, request: Request, params: dict[str, Any], alignment: int
    ) -> int:
        """The aligned boundary past the prompt an export extends to, else 0."""
        assert self._manager is not None
        # Under async scheduling the finished request's discarded next step is
        # still in flight. It writes the last sampled token's KV steps before
        # the restore's writes go out, and the window tails kept for the export
        # follow the same count.
        boundary = (
            min(
                request.num_computed_tokens,
                request.num_tokens,
                self._manager.max_model_len,
            )
            // alignment
            * alignment
        )
        if (
            boundary > request.num_prompt_tokens
            and self._unsupported(request, in_flight_ok=True) is None
            and self._stores_generated(request, params)
        ):
            return boundary
        return 0

    def _restore_adds_nothing(self, request: Request, params: dict[str, Any]) -> bool:
        """Whether the producer already stored all a restore would offer it.

        The producer exported the prompt at its handoff and the export would
        not extend past the prompt. Re-homing the prompt pages would only serve
        the producer's own prefix cache, which under pool conservation keeps
        little of a prompt for long.
        """
        if params.get("ukv_prompt_exported") is not True:
            return False
        groups = self._export_groups(params)
        return groups is None or not self._generated_boundary(
            request, params, self._export_alignment(groups)
        )

    def _stores_generated(self, request: Request, params: dict[str, Any]) -> bool:
        """Whether a later prompt is likely to repeat this request's output.

        Thinking-mode templates drop past reasoning from the next turn, so the
        generated tokens only recur for chat-mode turns and tool-calling
        conversations; the proxy, which sees the messages, says which.
        """
        mode = self.cfg.store_generated
        if mode != "auto":
            return mode == "1"
        flag = params.get("ukv_store_generated")
        if type(flag) is bool:
            return flag
        if self._chat_prompt_end is None:
            self._chat_prompt_end = ()
            try:
                from vllm.tokenizers import cached_tokenizer_from_config

                tokenizer = cached_tokenizer_from_config(
                    self.owner.vllm_config.model_config
                )
                ids = tuple(
                    tokenizer.convert_tokens_to_ids(token)
                    for token in ("<｜Assistant｜>", "</think>")
                )
                if all(type(i) is int and i >= 0 for i in ids):
                    self._chat_prompt_end = ids
            except Exception:
                logger.warning(
                    "No chat-mode prompt marker; generated tokens are kept "
                    "only for requests flagged ukv_store_generated"
                )
        end = self._chat_prompt_end
        return bool(end) and tuple(request.prompt_token_ids[-len(end) :]) == end

    def _start_archive(
        self, request: Request, block_ids: Any, params: dict[str, Any]
    ) -> str | None:
        """Start a generated-token archive; return the rejection reason if not."""
        assert self._manager is not None
        reason = self._unsupported(request)
        if reason is None and self._pp_size > 1:
            # Each stage's workers would find their own generated boundary
            # from their own layers; nothing makes the stages agree on one.
            reason = "pipeline_parallel_archive"
        if reason is None and self._fingerprint is None:
            reason = "unfixed_hash_seed"
        if reason is None and self._inflight("archive") >= self._max_inflight(
            "archive"
        ):
            reason = "inflight_budget"
        if reason is not None:
            return reason
        try:
            handoff = get_unified_kv_request_handoff(
                params, request_id=request.request_id
            )
            if handoff is None or (
                "partial" not in handoff.transfer_mode_by_layer.values()
            ):
                raise ValueError("not_partial_demand")
            self._check_remote_identity(params)
            groups = self._groups()
            hash_size = self._manager.coordinator.block_pool.hash_block_size
            scheduler_size = lcm(
                self._manager.coordinator.scheduler_block_size, hash_size
            )
            computed = request.num_computed_tokens
            alignment = lcm(hash_size, scheduler_size, *(g.block_size for g in groups))
            if (
                computed > request.num_tokens
                or computed > self._manager.max_model_len
                or computed // alignment * alignment <= request.num_prompt_tokens
            ):
                raise ValueError("no_generated_boundary")
            hashes = tuple(request.block_hashes[: computed // hash_size])
            if len(hashes) != computed // hash_size or any(
                type(value) is not bytes or not value for value in hashes
            ):
                raise ValueError("incomplete_hash_chain")
            rows = self._manager.get_block_ids(request.request_id)
            if tuple(map(tuple, rows)) != tuple(map(tuple, block_ids)):
                raise ValueError("stale_scheduler_blocks")
            held = self._physical_blocks(request.request_id)
            if not held or not self._within_budget(held):
                raise ValueError("pin_budget")
        except (ValueError, TypeError, KeyError) as exc:
            return str(exc)
        archive_id = f"{self.owner.engine_id}:{uuid.uuid4().hex}"
        spec = dict(
            kind="archive",
            archive_id=archive_id,
            producer_request_id=params["remote_request_id"],
            consumer_request_id=request.request_id,
            prefill_request_id=params["prefill_request_id"],
            request_generation=params["request_generation"],
            consumer_generation=request.request_generation,
            handoff_epoch=handoff.handoff_epoch,
            producer_engine_id=params["remote_engine_id"],
            consumer_engine_id=self.owner.engine_id,
            tp_size=self._tp_size,
            num_prompt_tokens=request.num_prompt_tokens,
            token_ids=tuple(request.all_token_ids[:computed]),
            block_hashes=hashes,
            hash_block_size=hash_size,
            hash_fingerprint=self._fingerprint,
            group_layers=(),
            computed_tokens=computed,
            scheduler_block_size=alignment,
            use_eagle=False,
            groups=tuple(
                dict(
                    group_id=g.group_id,
                    layer_names=g.layer_names,
                    block_size=g.block_size,
                    sliding_window=g.sliding_window,
                )
                for g in groups
            ),
            scheduler_blocks=tuple(map(tuple, rows)),
            producer_computed_tokens=params["remote_num_tokens"],
        )
        txn = _Transaction(
            archive_id,
            request.request_id,
            False,
            time.monotonic(),
            held=held,
            spec=spec,
        )
        self._transactions[archive_id] = txn
        self._commands.append(
            dict(
                kind="freeze",
                archive_id=archive_id,
                request_id=txn.request_id,
                spec=spec,
            )
        )
        self._log(txn, "freezing")
        return None

    def _receive(self, event: dict[str, Any]) -> None:
        if type(event) is not dict:
            return
        archive_id, rank, kind = (
            event.get(key) for key in ("archive_id", "rank", "kind")
        )
        if type(archive_id) is not str or not archive_id:
            return
        txn = self._transactions.get(archive_id)
        if type(rank) is not int or not 0 <= rank < self._world_size:
            if txn is not None:
                self._cancel(txn, "invalid_rank")
            return
        payload = event.get("payload", {})
        if type(payload) is not dict or kind not in (
            "offer",
            "offered",
            "done",
            "drained",
            "retired",
            "failed",
        ):
            if txn is not None:
                self._cancel(txn, "invalid_event")
            return
        plan = None
        if kind in ("offer", "offered"):
            try:
                plan = ArchivePlan.from_wire(payload)
                if (plan.archive_id, plan.worker_rank, plan.tp_size) != (
                    archive_id,
                    rank,
                    self._tp_size,
                ) or plan.pp_rank >= self._pp_size:
                    raise ValueError("event_identity_mismatch")
            except (ValueError, TypeError) as exc:
                if txn is not None:
                    self._cancel(txn, str(exc))
                else:
                    self._commands.append(
                        dict(
                            kind="ack",
                            archive_id=archive_id,
                            committed=False,
                            plans={},
                            reason="invalid_plan",
                        )
                    )
                return
        if txn is None:
            if kind != "offer" or self.cfg.role != "producer":
                return
            assert plan is not None
            tombstone = self._tombstones.get(archive_id)
            if tombstone is not None:
                committed, digest = tombstone
                self._reply(
                    plan, committed and digest == self._digest(plan), "terminal"
                )
                return
            key = (
                plan.producer_request_id,
                plan.request_generation,
                plan.prefill_request_id,
            )
            if key in self._seen_requests:
                self._reply(plan, False, "retired_request_archive")
                return
            if self._inflight(plan.kind) >= self._max_inflight(plan.kind):
                self._reply(plan, False, "inflight_budget")
                self._remember(archive_id, False, plan)
                return
            txn = _Transaction(
                archive_id,
                plan.producer_request_id,
                True,
                time.monotonic(),
                kind=plan.kind,
            )
            self._transactions[archive_id] = txn
            self._seen_requests[key] = archive_id
        allowed = (
            ("offer", "done", "drained", "failed")
            if txn.producer
            else ("offered", "retired", "failed")
        )
        if kind not in allowed:
            self._cancel(txn, "wrong_side_event")
            return
        previous = txn.events.get((kind, rank))
        if previous is not None:
            if previous != payload:
                if plan is not None and txn.producer and not txn.prepared:
                    self._reply(plan, False, "conflicting_event")
                txn.events.pop((kind, rank))
                self._cancel(txn, "conflicting_event")
            return
        if plan is not None:
            if txn.plans and _common_plan(plan) != _common_plan(
                next(iter(txn.plans.values()))
            ):
                # Retain this rank's real routing identity for cancellation.
                # A conflicting plan must never be replaced with another rank's.
                if rank not in txn.plans:
                    txn.plans[rank] = plan
                self._cancel(txn, "rank_plan_mismatch")
                if not txn.producer or txn.prepared:
                    self._send_cancel(txn)
                return
            txn.plans[rank] = plan
            txn.wires[rank] = payload
            if not txn.producer:
                try:
                    self._validate_frozen(txn, plan)
                except ValueError as exc:
                    self._cancel(txn, str(exc))
                    return
            if txn.cancelled and (not txn.producer or txn.prepared):
                self._send_cancel(txn)
        if kind in ("done", "drained"):
            if rank not in txn.plans or (kind == "done" and not txn.prepared):
                self._cancel(txn, "completion_before_prepare")
                return
            expected_request = txn.plans[rank].producer_request_id
            if payload.get("request_id") != expected_request or payload.get(
                "success"
            ) is not (kind == "done"):
                self._cancel(txn, "completion_identity_mismatch")
                return
            if kind == "drained":
                self._cancel(txn, "remote_cancelled")
        if kind == "retired" and (
            payload.get("request_id") != txn.request_id
            or type(payload.get("committed")) is not bool
        ):
            self._cancel(txn, "retired_identity_mismatch")
            return
        if kind == "failed" and (
            payload.get("request_id") != txn.request_id
            or type(payload.get("reason")) is not str
            or type(payload.get("quarantined")) is not bool
        ):
            self._cancel(txn, "failed_identity_mismatch")
            return
        txn.events[(kind, rank)] = payload
        if kind == "failed":
            self._cancel(txn, payload["reason"])

    def _validate_frozen(self, txn: _Transaction, plan: ArchivePlan) -> None:
        assert txn.spec is not None
        spec = txn.spec
        if plan.kind == "restore":
            # Restore pages stay on the workers; the consumer worker plans
            # them from the frozen spec and checks their decode sources.
            if (
                plan.pages
                or spec["kind"] != "restore"
                or any(
                    item.name not in ("tp_rank", "pp_rank", "pages")
                    and getattr(plan, item.name) != spec[item.name]
                    for item in fields(ArchivePlan)
                )
            ):
                raise ValueError("frozen_identity_mismatch")
            return
        for item in fields(ArchivePlan):
            if (
                item.name
                not in (
                    "tp_rank",
                    "pp_rank",
                    "num_tokens",
                    "pages",
                    "token_ids",
                    "block_hashes",
                )
                and getattr(plan, item.name) != spec[item.name]
            ):
                raise ValueError("frozen_identity_mismatch")
        if (
            plan.num_tokens > spec["computed_tokens"]
            or plan.num_tokens <= spec["num_prompt_tokens"]
            or plan.token_ids != spec["token_ids"][: plan.num_tokens]
            or plan.block_hashes
            != spec["block_hashes"][: plan.num_tokens // plan.hash_block_size]
        ):
            raise ValueError("frozen_boundary_mismatch")
        groups = self._groups()
        self._required_pages(plan, groups)
        layer_groups = {name: g.group_id for g in groups for name in g.layer_names}
        held = [set(row) for row in spec["scheduler_blocks"]]
        for page in plan.pages:
            if page.source == "decode" and (
                page.block_id not in held[layer_groups[page.layer_name]]
            ):
                raise ValueError("decode_source_not_held")

    def _required_pages(
        self, plan: ArchivePlan, groups: tuple[ArchiveGroupSpec, ...]
    ) -> set[tuple[str, int]]:
        assert self._manager is not None
        # Occupancy-only rows derive the native required-page set. Their dummy
        # IDs are never used as transfer addresses or allocator targets.
        rows = tuple((1,) * (plan.num_tokens // group.block_size) for group in groups)
        boundary, pages = plan_archive_pages(
            groups=groups,
            decode_block_ids_by_group=rows,
            producer_block_ids_by_layer={},
            computed_tokens=plan.num_tokens,
            hash_tokens=plan.num_tokens,
            scheduler_block_size=lcm(
                self._manager.coordinator.scheduler_block_size, plan.hash_block_size
            ),
            min_tokens=plan.num_tokens - 1,
        )
        expected = {(page.layer_name, page.logical_page) for page in pages}
        actual = {(page.layer_name, page.logical_page) for page in plan.pages}
        if boundary != plan.num_tokens or expected != actual:
            raise ValueError("incomplete_page_coverage")
        physical = {
            (page.layer_name, page.source, page.block_id) for page in plan.pages
        }
        if len(physical) != len(plan.pages):
            raise ValueError("aliased_source_pages")
        return expected

    def _validate_producer(self, txn: _Transaction) -> Request:
        assert self._manager is not None
        plan = next(iter(txn.plans.values()))
        if not self.cfg.producer_apc or not self._manager.enable_caching:
            raise ValueError("producer_apc_disabled")
        if (
            plan.producer_engine_id != self.owner.engine_id
            or self._fingerprint is None
            or plan.hash_fingerprint != self._fingerprint
            or plan.hash_block_size
            != self._manager.coordinator.block_pool.hash_block_size
        ):
            raise ValueError("producer_hash_identity_mismatch")
        if not plan.num_prompt_tokens < plan.num_tokens <= self._manager.max_model_len:
            raise ValueError("invalid_archive_boundary")
        original = self._requests.get(plan.producer_request_id)
        if original is None or original.request_generation != plan.request_generation:
            raise ValueError("producer_request_retired")
        if (
            self.owner._prefill_request_ids.get(original.request_id)
            != plan.prefill_request_id
        ):
            raise ValueError("producer_prefill_id_retired")
        handoff = self.owner.get_unified_kv_producer_handoff(original.request_id)
        if handoff is None or (
            handoff.handoff_epoch != plan.handoff_epoch
            or handoff.request_generation != plan.request_generation
            or "partial" not in handoff.transfer_mode_by_layer.values()
        ):
            raise ValueError("producer_handoff_mismatch")
        reason = self._unsupported(original)
        if reason is not None:
            raise ValueError(reason)
        if (
            original.num_prompt_tokens != plan.num_prompt_tokens
            or tuple(original.prompt_token_ids)
            != plan.token_ids[: plan.num_prompt_tokens]
        ):
            raise ValueError("producer_prompt_mismatch")
        groups = self._groups()
        group_by_layer = {name: g for g in groups for name in g.layer_names}
        rows = self._manager.get_blocks(original.request_id).blocks
        held_by_group = [
            {
                block.block_id: block
                for block in row
                if not block.is_null and block.ref_cnt > 0
            }
            for row in rows
        ]
        original_refs = Counter(
            id(block) for row in rows for block in row if not block.is_null
        )
        # References queued for release belong to holders done with the block.
        pending = self._manager.block_pool.pending_free_refs
        for rank_plan in txn.plans.values():
            self._required_pages(rank_plan, groups)
            for page in rank_plan.pages:
                group = group_by_layer[page.layer_name]
                if page.source == "producer" and (
                    page.block_id not in held_by_group[group.group_id]
                    or (page.logical_page + 1) * group.block_size
                    > original.num_computed_tokens
                ):
                    raise ValueError("producer_source_not_held")
                if page.source == "producer":
                    block = held_by_group[group.group_id][page.block_id]
                    if (
                        block.ref_cnt - pending.get(id(block), 0)
                        != original_refs[id(block)]
                    ):
                        raise ValueError("producer_source_shared")
        synthetic = Request(
            request_id=f"ukv-archive:{txn.archive_id}:{uuid.uuid4().hex}",
            prompt_token_ids=list(plan.token_ids),
            sampling_params=SamplingParams(max_tokens=1),
            pooling_params=None,
            block_hasher=None,
            cache_salt=original.cache_salt,
        )
        hasher = get_request_block_hasher(
            plan.hash_block_size,
            get_hash_fn_by_name(
                self.owner.vllm_config.cache_config.prefix_caching_hash_algo
            ),
        )
        if tuple(hasher(synthetic)) != plan.block_hashes:
            raise ValueError("archive_hash_chain_mismatch")
        synthetic.block_hashes = list(plan.block_hashes)
        txn.held = self._physical_blocks(original.request_id)
        if not self._within_budget(txn.held):
            raise ValueError("pin_budget")
        return synthetic

    def _compatible_hit(self, plan: ArchivePlan) -> bool:
        assert self._manager is not None
        blocks, tokens = self._manager.coordinator.find_longest_cache_hit(
            list(plan.block_hashes), plan.num_tokens
        )
        groups = self._groups()
        if tokens != plan.num_tokens or len(blocks) != len(groups):
            return False
        layer_groups = {name: g.group_id for g in groups for name in g.layer_names}
        for page in plan.pages:
            row = blocks[layer_groups[page.layer_name]]
            if (
                page.logical_page >= len(row)
                or row[page.logical_page].is_null
                or row[page.logical_page].block_id <= 0
            ):
                return False
        bundles: dict[int, tuple[Any, ...]] = {}
        for manager, row in zip(
            self._manager.coordinator.single_type_managers, blocks, strict=True
        ):
            allocator = manager.bundle_allocator
            # External hits install per layer, so a hit row may legitimately
            # differ between siblings; the per-page checks above suffice.
            if allocator is None or getattr(allocator, "external_hits", False):
                continue
            live = tuple(block for block in row if not block.is_null)
            previous = bundles.setdefault(id(allocator), live)
            if len(previous) != len(live) or any(
                a is not b for a, b in zip(previous, live)
            ):
                return False
        return True

    def _allocate(self, txn: _Transaction, synthetic: Request) -> None:
        assert self._manager is not None
        plan = next(iter(txn.plans.values()))
        txn.synthetic = synthetic
        allocation = self._manager.allocate_slots(
            synthetic,
            num_new_tokens=0,
            num_external_computed_tokens=plan.num_tokens,
            delay_cache_blocks=True,
            reserved_blocks=self._reserved,
        )
        if allocation is None:
            raise ValueError("allocation_pressure")
        txn.held.update(self._physical_blocks(synthetic.request_id))
        if not self._within_budget(txn.held):
            raise ValueError("pin_budget")
        groups = self._groups()
        rows = self._manager.get_blocks(synthetic.request_id).blocks
        expected = {(page.layer_name, page.logical_page) for page in plan.pages}
        targets = []
        for group, row in zip(groups, rows, strict=True):
            end = plan.num_tokens // group.block_size
            if len(row) != end:
                raise ValueError("target_boundary_mismatch")
            for layer in group.layer_names:
                for logical_page, block in enumerate(row):
                    required = (layer, logical_page) in expected
                    live = not block.is_null and block.block_id > 0
                    # Do not publish hashes for non-null SWA heads we did not copy.
                    if required != live:
                        raise ValueError("uncopied_target_block")
                    if live:
                        targets.append(
                            dict(
                                layer_name=layer,
                                logical_page=logical_page,
                                block_id=block.block_id,
                            )
                        )
        txn.targets = tuple(targets)
        self._invalidate_copy_sources(txn)
        # Queuing prepare is the point after which remote writes may start.
        txn.prepared = True
        self._commands.append(
            dict(
                kind="prepare",
                archive_id=txn.archive_id,
                request_id=txn.request_id,
                plans=txn.wire_plans(),
                targets=txn.targets,
            )
        )
        self._log(txn, "prepared")

    def _invalidate_copy_sources(self, txn: _Transaction) -> None:
        assert self._manager is not None
        groups = self._groups()
        layer_groups = {
            name: group.group_id for group in groups for name in group.layer_names
        }
        rows = self._manager.get_blocks(txn.request_id).blocks
        by_group = [{block.block_id: block for block in row} for row in rows]
        managers = self._manager.coordinator.single_type_managers
        invalidated = set()
        for plan in txn.plans.values():
            for page in plan.pages:
                if page.source != "producer":
                    continue
                group_id = layer_groups[page.layer_name]
                pool = managers[group_id].block_pool
                block = by_group[group_id][page.block_id]
                key = (id(pool), id(block))
                if key not in invalidated:
                    # The native primitive removes every sibling/partial hash
                    # for this physical block, without releasing its references.
                    # Later admissions cannot share a source while copy is pending.
                    pool._maybe_evict_cached_block(block)
                    invalidated.add(key)

    def _advance_transaction(self, txn: _Transaction) -> None:
        assert self._manager is not None
        if not txn.producer:
            if self._all_ranks(txn, "retired"):
                outcomes = {
                    payload["committed"]
                    for (kind, _), payload in txn.events.items()
                    if kind == "retired"
                }
                committed = outcomes == {True} and not txn.cancelled
                self._commands.append(
                    dict(
                        kind="release",
                        archive_id=txn.archive_id,
                        request_id=txn.request_id,
                    )
                )
                self._finish(txn, committed)
            return
        if txn.cancelled:
            if not txn.prepared or self._all_ranks(txn, "drained"):
                if txn.synthetic is not None:
                    self._manager.free(txn.synthetic)
                    txn.synthetic = None
                self._ack(txn, False)
            return
        if txn.prepared:
            if self._all_ranks(txn, "done"):
                if txn.kind == "restore":
                    self._restore_keys(txn)
                else:
                    assert txn.synthetic is not None
                    self._manager.cache_blocks(
                        txn.synthetic, next(iter(txn.plans.values())).num_tokens
                    )
                    self._manager.free(txn.synthetic)
                    txn.synthetic = None
                self._ack(txn, True)
            return
        if len(txn.plans) != self._world_size:
            return
        try:
            if txn.kind == "restore":
                self._prepare_restore(txn)
                return
            synthetic = self._validate_producer(txn)
            if self._compatible_hit(next(iter(txn.plans.values()))):
                self._ack(txn, True, "deduplicated")
                return
            self._allocate(txn, synthetic)
        except (ValueError, TypeError, KeyError) as exc:
            self._cancel(txn, str(exc))
            self._advance_transaction(txn)

    def _all_ranks(self, txn: _Transaction, kind: str) -> bool:
        return all((kind, rank) in txn.events for rank in range(self._world_size))

    def _restore_original(self, plan: ArchivePlan) -> tuple[Request, Any]:
        original = self._requests.get(plan.producer_request_id)
        if original is None or original.request_generation != plan.request_generation:
            raise ValueError("producer_request_retired")
        if (
            self.owner._prefill_request_ids.get(original.request_id)
            != plan.prefill_request_id
        ):
            raise ValueError("producer_prefill_id_retired")
        handoff = self.owner.get_unified_kv_producer_handoff(original.request_id)
        if handoff is None or (
            handoff.handoff_epoch != plan.handoff_epoch
            or handoff.request_generation != plan.request_generation
        ):
            raise ValueError("producer_handoff_mismatch")
        if original.num_prompt_tokens != plan.num_prompt_tokens:
            raise ValueError("producer_prompt_mismatch")
        return original, handoff

    def _restore_groups(self, handoff: Any) -> dict[str, tuple[int, int]]:
        """Map each partial layer to its ``(group_id, block_size)``."""
        layers = {
            name
            for name, mode in handoff.transfer_mode_by_layer.items()
            if mode == "partial"
        }
        group_ids = {
            name: group_id
            for group_id, group in enumerate(self.owner.kv_cache_config.kv_cache_groups)
            for name in group.layer_names
        }
        return {
            name: (group_ids[name], size)
            for name, size in self._layer_block_sizes(layers).items()
        }

    def _prepare_restore(self, txn: _Transaction) -> None:
        """Send every rank the request's home rows and held blocks.

        Homes are this request's held blocks for full prompt pages; warm-
        released pages have no held block and are never restore targets.
        Each producer worker targets its own displaced pages at their homes
        and checks their sources against the held blocks, so per-page plans
        never pass through the scheduler.
        """
        assert self._manager is not None
        plan = next(iter(txn.plans.values()))
        if not (
            self._restore_enabled
            and self.cfg.producer_apc
            and self._manager.enable_caching
        ):
            raise ValueError("restore_disabled")
        if plan.producer_engine_id != self.owner.engine_id:
            raise ValueError("producer_identity_mismatch")
        original, handoff = self._restore_original(plan)
        rows = self._manager.get_blocks(original.request_id).blocks
        homes: dict[str, tuple[int, ...]] = {}
        held: dict[str, tuple[int, ...]] = {}
        for layer, (group_id, block_size) in self._restore_groups(handoff).items():
            row = rows[group_id]
            live = {
                block.block_id
                for block in row
                if not block.is_null and block.block_id > 0
            }
            held[layer] = tuple(sorted(live))
            homes[layer] = tuple(
                block.block_id if block.block_id in live else 0
                for block in row[: original.num_prompt_tokens // block_size]
            )
        export: dict[str, Any] = {}
        if self.cfg.store_export:
            try:
                export = self._prepare_export(txn, original, plan, set(homes))
            except (ValueError, TypeError, KeyError) as exc:
                self._drop_export(txn)
                logger.info(
                    "UKV export id=%s request=%s skipped: %s",
                    txn.archive_id,
                    txn.request_id,
                    exc,
                )
        # Queuing prepare is the point after which remote writes may start.
        txn.prepared = True
        self._commands.append(
            dict(
                kind="prepare",
                archive_id=txn.archive_id,
                request_id=txn.request_id,
                plans=txn.wire_plans(),
                homes=homes,
                held=held,
                **export,
            )
        )
        self._log(txn, "prepared")

    def _prepare_export(
        self,
        txn: _Transaction,
        original: Request,
        plan: ArchivePlan,
        restore_layers: set[str],
    ) -> dict[str, Any]:
        """Allocate the synthetic request an export needs; its copy plan.

        A consumer that kept a generated boundary extends the export to it
        ("generated"); otherwise a prompt whose pages cannot all be pinned
        any more is rebuilt ("repair"). With ``store_export_share`` (the
        default) and every prompt page still pinned, a generated export
        shares the original's pages below its replay boundary and gets fresh
        blocks only from there on; otherwise every page gets one. Workers
        fill each fresh page from where its bytes are:
        a restore layer's page from its engine row, another prompt page from
        the producer block in ``sources`` (pinned until the transaction ends),
        anything else from the consumer, which offered it.

        Returns:
            Prepare command fields ``targets`` and ``sources``, or nothing
            when the plain prompt export suffices.
        """
        assert self._manager is not None
        groups = self._groups()
        hash_size = self._manager.coordinator.block_pool.hash_block_size
        alignment = lcm(
            self._manager.coordinator.scheduler_block_size,
            hash_size,
            *(group.block_size for group in groups),
        )
        num_prompt = original.num_prompt_tokens
        if plan.num_tokens > num_prompt:
            if plan.num_tokens % alignment:
                raise ValueError("generated_tail_boundary")
            boundary = plan.num_tokens
            token_ids = tuple(original.prompt_token_ids) + plan.token_ids
            block_hashes, replay, kind = None, plan.num_tokens + 1, "generated"
        else:
            boundary = (num_prompt - 1) // alignment * alignment
            token_ids = tuple(original.prompt_token_ids[:boundary])
            block_hashes = tuple(original.block_hashes[: boundary // hash_size])
            replay, kind = num_prompt, "repair"
        if boundary <= 0:
            return {}
        # Producer-side sources: prompt pages of layers the restore does not
        # cover (window tails too, for a prompt boundary; the consumer only
        # keeps generated ones).
        masks = []
        for group, manager in zip(
            groups, self._manager.coordinator.single_type_managers, strict=True
        ):
            num_pages = boundary // group.block_size
            if restore_layers.intersection(group.layer_names):
                masks.append([False] * num_pages)
            elif group.sliding_window is None:
                full = min(num_pages, num_prompt // group.block_size)
                masks.append([page < full for page in range(num_pages)])
            elif kind == "repair":
                masks.append(self._replay_mask(manager, boundary, num_prompt))
            else:
                masks.append([False] * num_pages)
        source_ids, pins, _ = self._manager.pin_export_blocks(
            original, boundary, masks, allow_missing=True
        )
        txn.export_pins = pins
        unresolved = {
            group.group_id
            for group, mask, ids in zip(groups, masks, source_ids, strict=True)
            if any(selected and not block for selected, block in zip(mask, ids))
        }
        if kind == "repair":
            windowed = {g.group_id for g in groups if g.sliding_window is not None}
            if not unresolved:
                # Every page pins; the plain prompt export will do.
                self._drop_export(txn)
                return {}
            if unresolved & windowed:
                raise ValueError("repair_window_tail_lost")
        shared = (
            (num_prompt - 1) // alignment * alignment
            if kind == "generated" and not unresolved and self.cfg.store_export_share
            else 0
        )
        synthetic = Request(
            request_id=f"ukv-export:{txn.archive_id}",
            prompt_token_ids=list(token_ids),
            sampling_params=SamplingParams(max_tokens=1),
            pooling_params=None,
            block_hasher=None,
            cache_salt=original.cache_salt,
        )
        if block_hashes is None:
            # The prompt's chain is the original's; hash only what follows.
            known = min(len(original.block_hashes), num_prompt // hash_size)
            synthetic.block_hashes = list(original.block_hashes[:known])
            hasher = get_request_block_hasher(
                hash_size,
                get_hash_fn_by_name(
                    self.owner.vllm_config.cache_config.prefix_caching_hash_algo
                ),
            )
            synthetic.block_hashes.extend(hasher(synthetic))
        else:
            synthetic.block_hashes = list(block_hashes)
        from vllm.v1.core.kv_cache_manager import KVCacheBlocks

        managers = self._manager.coordinator.single_type_managers
        null = self._manager.coordinator.block_pool.null_block
        if (
            self._manager.allocate_slots(
                synthetic,
                num_new_tokens=0,
                num_new_computed_tokens=shared,
                new_computed_blocks=KVCacheBlocks(
                    tuple([null] * (shared // m.block_size) for m in managers)
                ),
                num_external_computed_tokens=boundary - shared,
                delay_cache_blocks=True,
                reserved_blocks=self._reserved,
            )
            is None
        ):
            raise ValueError("export_allocation_pressure")
        txn.synthetic = synthetic
        rows = self._manager.get_blocks(synthetic.request_id).blocks
        targets = []
        for group, row, manager in zip(groups, rows, managers, strict=True):
            if len(row) != boundary // group.block_size:
                raise ValueError("export_boundary_mismatch")
            required = (
                [True] * len(row)
                if group.sliding_window is None
                else self._replay_mask(manager, boundary, replay)
            )
            for page in range(shared // group.block_size, len(row)):
                block = row[page]
                live = not block.is_null and block.block_id > 0
                # A live block nothing fills would be keyed with stale bytes.
                if live != required[page]:
                    raise ValueError("export_uncopied_block")
                if live:
                    targets.extend(
                        dict(
                            layer_name=layer,
                            logical_page=page,
                            block_id=block.block_id,
                        )
                        for layer in group.layer_names
                    )
        txn.export = dict(kind=kind, boundary=boundary, replay=replay, shared=shared)
        return dict(
            targets=tuple(targets),
            sources={
                layer: tuple(ids)
                for group, ids in zip(groups, source_ids, strict=True)
                if any(ids)
                for layer in group.layer_names
            },
        )

    def _replay_mask(
        self, manager: Any, boundary: int, replay_tokens: int
    ) -> list[bool]:
        """Pages of a windowed group a hit at the replay boundary needs."""
        assert self._manager is not None
        spec = manager.kv_cache_spec
        if isinstance(spec, UniformTypeKVCacheSpecs):
            spec = next(iter(spec.kv_cache_specs.values()))
        num_pages = boundary // spec.block_size
        mask = manager.reachable_block_mask(
            start_block=0,
            end_block=num_pages,
            alignment_tokens=self._manager.coordinator.scheduler_block_size,
            kv_cache_spec=spec,
            use_eagle=False,
            retention_interval=0,
            num_prompt_tokens=replay_tokens,
        )
        return [True] * num_pages if mask is None else list(mask)

    def _drop_export(self, txn: _Transaction) -> None:
        assert self._manager is not None
        if txn.export_pins:
            self._manager.release_export_blocks(txn.export_pins)
            txn.export_pins = []
        if txn.synthetic is not None:
            self._manager.free(txn.synthetic)
            txn.synthetic = None
        txn.export = None

    def _restore_keys(self, txn: _Transaction) -> None:
        """Re-register the keys of every home block every rank now verified."""
        assert self._manager is not None
        plan = next(iter(txn.plans.values()))
        try:
            original, handoff = self._restore_original(plan)
        except ValueError as exc:
            self._drop_export(txn)
            self._log(txn, "unkeyed", str(exc))
            return
        group_ids = {group_id for group_id, _ in self._restore_groups(handoff).values()}
        restored = self._manager.restore_block_keys(original, sorted(group_ids))
        txn.reason = f"restored_keys={restored}"
        if not self._commit_export(txn, original) or txn.export["kind"] != "repair":
            self._finalized.append(
                UnifiedKVFinalizedPrefix(
                    original, original.num_prompt_tokens, self._manager
                )
            )

    def _commit_export(self, txn: _Transaction, original: Request) -> bool:
        """Key and offer the synthetic request if every rank filled it."""
        assert self._manager is not None
        synthetic, export = txn.synthetic, txn.export
        if synthetic is None or export is None:
            return False
        done = [payload for (kind, _), payload in txn.events.items() if kind == "done"]
        filled = all(payload.get("export_ok") is True for payload in done)
        if filled:
            self._manager.cache_blocks(synthetic, export["boundary"])
            self._finalized.append(
                UnifiedKVFinalizedPrefix(
                    synthetic,
                    export["boundary"],
                    self._manager,
                    replay_tokens=export["replay"],
                    co_owner=original if export["shared"] else None,
                )
            )
        # Exporters pin in the step that receives the event; free after it.
        self._free_after_dispatch.append(synthetic)
        txn.synthetic = None
        missing = next(
            (str(p["export_missing"]) for p in done if "export_missing" in p), "-"
        )
        txn.reason += f" export={export['kind']}:{export['boundary']}:" + (
            "filled" if filled else f"unfilled:{missing}"
        )
        return filled

    def take_finalized(self) -> tuple[UnifiedKVFinalizedPrefix, ...]:
        """Prefixes whose restore committed since the last call."""
        finalized = tuple(self._finalized)
        self._finalized.clear()
        return finalized

    def _cancel(self, txn: _Transaction, reason: str) -> None:
        if txn.cancelled:
            return
        txn.cancelled = True
        txn.reason = reason
        if not txn.producer or txn.prepared:
            self._send_cancel(txn)
        self._log(txn, "cancelling", reason)

    def _send_cancel(self, txn: _Transaction) -> None:
        command = dict(
            kind="cancel",
            archive_id=txn.archive_id,
            request_id=txn.request_id,
            plans=txn.wire_plans(),
            reason=txn.reason,
        )
        if txn.spec is not None:
            command["spec"] = txn.spec
        self._commands.append(command)

    def _ack(self, txn: _Transaction, committed: bool, reason: str = "") -> None:
        self._commands.append(
            dict(
                kind="ack",
                archive_id=txn.archive_id,
                plans=txn.wire_plans(),
                committed=committed,
                no_transfer=not txn.prepared,
                reason=reason or txn.reason,
            )
        )
        self._finish(txn, committed, reason)

    def _reply(self, plan: ArchivePlan, committed: bool, reason: str) -> None:
        self._commands.append(
            dict(
                kind="ack",
                archive_id=plan.archive_id,
                plans={plan.worker_rank: plan.to_wire()},
                committed=committed,
                no_transfer=True,
                reason=reason,
            )
        )

    @staticmethod
    def _digest(plan: ArchivePlan) -> bytes:
        return hashlib.sha256(msgspec.msgpack.encode(_common_plan(plan))).digest()

    def _remember(
        self, archive_id: str, committed: bool, plan: ArchivePlan | None
    ) -> None:
        self._tombstones[archive_id] = (committed, self._digest(plan) if plan else b"")
        self._tombstones.move_to_end(archive_id)
        while len(self._tombstones) > 128:
            self._tombstones.popitem(last=False)

    def _finish(self, txn: _Transaction, committed: bool, reason: str = "") -> None:
        if txn.export_pins:
            # Every rank finished (or drained) its copies from these sources.
            assert self._manager is not None
            self._manager.release_export_blocks(txn.export_pins)
            txn.export_pins = []
        self._log(txn, "committed" if committed else "rejected", reason or txn.reason)
        self._remember(txn.archive_id, committed, next(iter(txn.plans.values()), None))
        self._transactions.pop(txn.archive_id, None)

    def _log(
        self,
        txn: _Transaction | None,
        status: str,
        reason: str = "",
        request_id: str = "",
    ) -> None:
        plan = next(iter(txn.plans.values()), None) if txn else None
        completed = (
            [payload for (kind, _), payload in txn.events.items() if kind == "done"]
            if txn
            else []
        )
        pool = (
            self._manager.coordinator.block_pool if self._manager is not None else None
        )
        logger.info(
            "UKV archive id=%s kind=%s request=%s status=%s tokens=%d "
            "held_blocks=%d duration=%.6f write_bytes=%d local_copy_bytes=%d "
            "cached_blocks=%d quota_evictions=%d worker_s=%.6f stages_ms=%s "
            "reason=%s",
            txn.archive_id if txn else "-",
            txn.kind if txn else "-",
            txn.request_id if txn else request_id,
            status,
            plan.num_tokens if plan else 0,
            len(txn.held) if txn else 0,
            time.monotonic() - txn.started if txn else 0.0,
            sum(payload.get("write_bytes", 0) for payload in completed),
            sum(payload.get("local_copy_bytes", 0) for payload in completed),
            pool._cached_block_count_total() if pool is not None else 0,
            pool.prefix_cache_quota_evictions if pool is not None else 0,
            max((payload.get("duration_s", 0.0) for payload in completed), default=0),
            ",".join(
                f"{stage}:{max(times):.1f}"
                for stage, times in _by_stage(completed).items()
            )
            or "-",
            reason,
        )
