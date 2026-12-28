# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LEASH admission ledger for a Unified KV producer that lends its pool.

Per block pool j the producer keeps

    L(j) + R(j) + W(j) + S(j) <= C(j)

L: blocks still held by requests handed off to the consumer (lent), bounded
   by the lend budget x * C; a request's final prefill chunk waits until its
   long-range blocks fit that budget.
R: the full long-range blocks (plus window tails) of every admitted local
   request, reserved at admission (before an async load starts) and released
   at its handoff, preemption or abort.
W: a fixed workspace slice for the window / state slots of the in-flight
   chunks: token budget * pipeline depth * workspace blocks per token, at
   most ws_slice_max of the local budget; it caps the per-step token budget.
S: slack, slack_frac * C.

Enabled on a producer by UNIFIED_KV_LEASH_LEND_FRAC=x (0 < x < 1).
"""

import os
import time
from dataclasses import dataclass

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.block_pool import BlockPoolNamespace
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    CrossAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.request import Request

logger = init_logger(__name__)

PoolKey = int | None


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    return default if value in (None, "") else float(value)


def leash_lend_frac() -> float:
    return _env_float("UNIFIED_KV_LEASH_LEND_FRAC", 0.0)


def leash_eager_reclaim(ledger_enabled: bool) -> bool:
    value = os.environ.get("UNIFIED_KV_LEASH_EAGER_RECLAIM")
    if value in (None, ""):
        return ledger_enabled
    return value == "1"


@dataclass(frozen=True)
class _Group:
    pool: PoolKey
    block_size: int
    bundled: bool
    window_tokens: int | None


class LeashLedger:
    def __init__(
        self,
        coordinator,
        lend_frac: float,
        max_num_batched_tokens: int,
        pipeline_depth: int,
    ):
        if not 0.0 < lend_frac < 1.0:
            raise ValueError(f"UNIFIED_KV_LEASH_LEND_FRAC={lend_frac} not in (0, 1)")
        self.coordinator = coordinator
        self.lend_frac = lend_frac
        self.slack_frac = _env_float("UNIFIED_KV_LEASH_SLACK", 0.02)
        self.ws_slice_max = _env_float("UNIFIED_KV_LEASH_WS_SLICE_MAX", 0.5)
        self.refresh_s = _env_float("UNIFIED_KV_LEASH_LENT_REFRESH_S", 5.0)
        self.depth = max(1, pipeline_depth)

        groups: list[_Group] = []
        for manager in coordinator.single_type_managers:
            if isinstance(manager, CrossAttentionManager):
                continue
            pool = (
                manager.block_pool.namespace_id
                if isinstance(manager.block_pool, BlockPoolNamespace)
                else None
            )
            window = None
            if isinstance(manager, SlidingWindowManager):
                window = manager.sliding_window
            elif isinstance(manager, ChunkedLocalAttentionManager):
                window = manager.attention_chunk_size
            groups.append(
                _Group(
                    pool,
                    manager.block_size,
                    getattr(manager, "bundle_allocator", None) is not None,
                    window,
                )
            )
        self._groups = tuple(groups)
        pools = {g.pool for g in groups}
        self.capacity: dict[PoolKey, int] = {
            pool: (
                coordinator.block_pool
                if pool is None
                else coordinator.block_pool.get_namespace(pool)
            ).num_gpu_blocks
            - 1
            for pool in pools
        }

        # Workspace per in-flight token and the token budget the slice allows.
        probe = 1 << 16
        ws_per_tok = {
            pool: blocks / probe
            for pool, blocks in self._blocks(probe, workspace=True).items()
        }
        local = {
            pool: cap * (1.0 - lend_frac - self.slack_frac)
            for pool, cap in self.capacity.items()
        }
        budget = max_num_batched_tokens
        for pool, per_tok in ws_per_tok.items():
            if per_tok > 0:
                cap_tokens = self.ws_slice_max * local[pool] / (per_tok * self.depth)
                budget = min(budget, int(cap_tokens))
        self.token_budget = max(256, budget)
        self.workspace = {
            pool: blocks * self.depth
            for pool, blocks in self._blocks(self.token_budget, workspace=True).items()
        }
        self.local_budget = {
            pool: int(local[pool]) - self.workspace.get(pool, 0)
            for pool in self.capacity
        }
        self.lend_budget = {
            pool: int(cap * lend_frac) for pool, cap in self.capacity.items()
        }
        # Long-range blocks per prompt token of the tightest pool, to express
        # the headroom in tokens for the router.
        lr = self._blocks(probe, workspace=False)
        self._lr_per_tok = {pool: lr.get(pool, 0) / probe for pool in self.capacity}

        self.reserved: dict[str, dict[PoolKey, int]] = {}
        self.reserved_total: dict[PoolKey, int] = dict.fromkeys(self.capacity, 0)
        self.lent: dict[str, dict[PoolKey, int]] = {}
        self.lent_total: dict[PoolKey, int] = dict.fromkeys(self.capacity, 0)
        self._lent_refreshed = 0.0
        self.admit_blocked = 0
        self.lend_gated = 0
        logger.info(
            "LEASH ledger: lend_frac=%.3f capacity=%s lend_budget=%s "
            "local_budget=%s workspace=%s token_budget=%d (configured %d) "
            "lr_per_tok=%s ws_per_tok=%s",
            lend_frac,
            self.capacity,
            self.lend_budget,
            self.local_budget,
            self.workspace,
            self.token_budget,
            max_num_batched_tokens,
            self._lr_per_tok,
            ws_per_tok,
        )

    def _blocks(self, num_tokens: int, workspace: bool) -> dict[PoolKey, int]:
        """Blocks a fresh request of num_tokens needs in one class of groups.

        workspace=False: long-range groups for the whole sequence, plus each
        window group's tail. workspace=True: window groups for num_tokens.
        """
        out: dict[PoolKey, int] = {}
        bundled: dict[PoolKey, int] = {}
        for g in self._groups:
            if g.window_tokens is None:
                if workspace:
                    continue
                n = cdiv(num_tokens, g.block_size)
            elif workspace:
                n = cdiv(num_tokens, g.block_size)
            else:
                n = cdiv(min(g.window_tokens, num_tokens), g.block_size) + 1
            if g.bundled:
                bundled[g.pool] = max(bundled.get(g.pool, 0), n)
            else:
                out[g.pool] = out.get(g.pool, 0) + n
        for pool, n in bundled.items():
            out[pool] = out.get(pool, 0) + n
        return out

    def request_blocks(self, request: Request) -> dict[PoolKey, int]:
        return self._blocks(request.num_tokens, workspace=False)

    def has_reservation(self, request: Request) -> bool:
        return request.request_id in self.reserved

    def can_admit(self, request: Request) -> bool:
        need = self.request_blocks(request)
        fits = all(
            self.reserved_total[pool] + n <= self.local_budget[pool]
            for pool, n in need.items()
        )
        if not fits:
            self.admit_blocked += 1
        return fits

    def reserve(self, request: Request) -> None:
        if request.request_id in self.reserved:
            return
        need = self.request_blocks(request)
        self.reserved[request.request_id] = need
        for pool, n in need.items():
            self.reserved_total[pool] += n

    def release(self, request_id: str) -> None:
        need = self.reserved.pop(request_id, None)
        if need is None:
            return
        for pool, n in need.items():
            self.reserved_total[pool] -= n

    def lend_fits(self, request: Request) -> bool:
        self._maybe_refresh_lent()
        need = self.request_blocks(request)
        fits = all(
            self.lent_total[pool] + n <= self.lend_budget[pool]
            for pool, n in need.items()
        )
        if not fits:
            self.lend_gated += 1
        return fits

    def _held(self, request_id: str) -> dict[PoolKey, int]:
        held = self.coordinator.get_num_held_blocks_by_pool(request_id)
        return {pool: held.get(pool, 0) for pool in self.capacity}

    def add_lent(self, request_id: str) -> None:
        held = self._held(request_id)
        old = self.lent.get(request_id)
        if old is not None:
            for pool, n in old.items():
                self.lent_total[pool] -= n
        self.lent[request_id] = held
        for pool, n in held.items():
            self.lent_total[pool] += n

    def drop_lent(self, request_id: str) -> None:
        held = self.lent.pop(request_id, None)
        if held is None:
            return
        for pool, n in held.items():
            self.lent_total[pool] -= n

    def _maybe_refresh_lent(self) -> None:
        now = time.monotonic()
        if now - self._lent_refreshed < self.refresh_s:
            return
        self._lent_refreshed = now
        total: dict[PoolKey, int] = dict.fromkeys(self.capacity, 0)
        for request_id in self.lent:
            held = self._held(request_id)
            self.lent[request_id] = held
            for pool, n in held.items():
                total[pool] += n
        self.lent_total = total

    def stats(self, unadmitted_tokens: int) -> dict[str, float]:
        self._maybe_refresh_lent()
        headroom = min(
            (
                (self.local_budget[pool] - self.reserved_total[pool]) / per_tok
                for pool, per_tok in self._lr_per_tok.items()
                if per_tok > 0
            ),
            default=0.0,
        )
        return {
            "headroom_tokens": headroom,
            "unadmitted_tokens": float(unadmitted_tokens),
            "token_budget": float(self.token_budget),
            "capacity_blocks": float(sum(self.capacity.values())),
            "local_budget_blocks": float(sum(self.local_budget.values())),
            "lend_budget_blocks": float(sum(self.lend_budget.values())),
            "workspace_blocks": float(sum(self.workspace.values())),
            "reserved_blocks": float(sum(self.reserved_total.values())),
            "lent_blocks": float(sum(self.lent_total.values())),
            "reserved_requests": float(len(self.reserved)),
            "lent_requests": float(len(self.lent)),
            "admit_blocked_total": float(self.admit_blocked),
            "lend_gated_total": float(self.lend_gated),
        }
