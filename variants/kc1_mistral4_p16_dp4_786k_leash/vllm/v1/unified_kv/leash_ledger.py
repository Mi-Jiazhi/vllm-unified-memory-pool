# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LEASH per-pool capacity ledger and admission guard for Unified KV lenders.

Enforces the single-inequality contract per lender KV pool:
    L_committed + R_local + W + S <= C
where:
  - L_committed <= x * C: committed cold pages lent to paired Decode (from both
    direct local prefills and zero-token OOB imports stashed from Free Ps);
  - R_local: full-sequence long-range KV reserved by admitted local prefills
    from admission until handoff/warm-release frees the local blocks;
  - W <= 0.5 * (C - x*C - S): fixed workspace slice that caps the lender's
    effective per-step token budget;
  - S = slack_frac * C: safety slack (default 2%).
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

LEASH_REDIRECT_STOP_REASON = "ukv_leash_redirect"


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


class LeashLedger:
    """Hard capacity ledger for one Unified KV lender pool (one DP EngineCore)."""

    def __init__(
        self,
        total_blocks: int,
        base_token_budget: int,
        *,
        lend_frac: float,
        slack_frac: float = 0.02,
        ws_slice_max: float = 0.5,
        ws_blocks_per_token: float = 0.5,
        mla_block_size: int = 16,
        idx_block_size: int = 64,
        cold_frac: float = 0.88,
        redirect_on_reject: bool = True,
    ) -> None:
        self.total_blocks = max(1, int(total_blocks))
        self.base_token_budget = max(1, int(base_token_budget))
        self.lend_frac = max(0.0, min(0.95, float(lend_frac)))
        self.slack_frac = max(0.0, min(0.20, float(slack_frac)))
        self.ws_slice_max = max(0.05, min(0.80, float(ws_slice_max)))
        self.ws_blocks_per_token = max(0.05, float(ws_blocks_per_token))
        self.mla_block_size = max(1, int(mla_block_size))
        self.idx_block_size = max(1, int(idx_block_size))
        self.cold_frac = max(0.0, min(1.0, float(cold_frac)))
        self.redirect_on_reject = bool(redirect_on_reject)

        self.lend_budget = int(self.lend_frac * self.total_blocks)
        self.slack_blocks = int(self.slack_frac * self.total_blocks)
        self.local_budget = max(
            0, self.total_blocks - self.lend_budget - self.slack_blocks
        )
        full_ws = int(math.ceil(self.base_token_budget * self.ws_blocks_per_token))
        self.ws_blocks = min(
            full_ws, int(self.ws_slice_max * self.local_budget)
        )
        self.local_cap = max(0, self.local_budget - self.ws_blocks)
        if full_ws > 0 and self.ws_blocks < full_ws:
            scaled = int(self.base_token_budget * (self.ws_blocks / full_ws))
            self.effective_token_budget = max(256, (scaled // 64) * 64 or 256)
        else:
            self.effective_token_budget = self.base_token_budget

        # Per-request accounting maps (idempotent, zero drift).
        self._local_reserved: dict[str, int] = {}
        self._pending_local_cold: dict[str, int] = {}
        self._lent_committed: dict[str, int] = {}
        self._local_sum: int = 0
        self._pending_local_cold_sum: int = 0
        self._lent_sum: int = 0

        # Diagnostic counters.
        self.violations: int = 0
        self.redirects: int = 0
        self.local_admits: int = 0
        self.lent_admits: int = 0
        self.lent_rejects: int = 0
        self.peak_local: int = 0
        self.peak_lent: int = 0

        self._prom_gauges: dict[str, Any] = {}
        self._last_dump_t: float = 0.0
        self._dump_path: str = os.environ.get("UNIFIED_KV_LEASH_STATS_FILE", "")
        self._init_prometheus()
        self._publish_metrics(force=True)

        logger.info(
            "LEASH ledger active: C=%d lend_frac=%.2f lend_cap=%d "
            "local_budget=%d W=%d local_cap=%d slack=%d "
            "token_budget=%d->%d redirect=%s",
            self.total_blocks,
            self.lend_frac,
            self.lend_budget,
            self.local_budget,
            self.ws_blocks,
            self.local_cap,
            self.slack_blocks,
            self.base_token_budget,
            self.effective_token_budget,
            self.redirect_on_reject,
        )

    @classmethod
    def from_env(
        cls,
        total_blocks: int,
        base_token_budget: int,
        *,
        mla_block_size: int = 16,
        idx_block_size: int = 64,
        resident_ratio: float = 0.12,
    ) -> LeashLedger | None:
        lend_frac = _env_float("UNIFIED_KV_LEASH_LEND_FRAC", 0.0)
        if lend_frac <= 0.0:
            return None
        return cls(
            total_blocks=total_blocks,
            base_token_budget=base_token_budget,
            lend_frac=lend_frac,
            slack_frac=_env_float("UNIFIED_KV_LEASH_SLACK_FRAC", 0.02),
            ws_slice_max=_env_float("UNIFIED_KV_LEASH_WS_SLICE_MAX", 0.5),
            ws_blocks_per_token=_env_float("UNIFIED_KV_LEASH_WS_PER_TOK", 0.5),
            mla_block_size=mla_block_size,
            idx_block_size=idx_block_size,
            cold_frac=max(0.0, 1.0 - float(resident_ratio)),
            redirect_on_reject=_env_bool("UNIFIED_KV_LEASH_REDIRECT_ON_REJECT", True),
        )

    def _init_prometheus(self) -> None:
        try:
            from prometheus_client import REGISTRY, Gauge

            specs = (
                ("l_committed", "vllm:ukv_leash_l_committed_blocks", "LEASH committed lent blocks"),
                ("r_local", "vllm:ukv_leash_r_local_blocks", "LEASH reserved local blocks"),
                ("local_cap", "vllm:ukv_leash_local_cap_blocks", "LEASH local reservation cap blocks"),
                ("lend_cap", "vllm:ukv_leash_lend_cap_blocks", "LEASH lent budget cap blocks"),
                ("total", "vllm:ukv_leash_total_blocks", "LEASH total pool blocks"),
                ("ws", "vllm:ukv_leash_ws_blocks", "LEASH workspace slice blocks"),
                ("violations", "vllm:ukv_leash_violations_total", "LEASH ledger invariant violations"),
                ("redirects", "vllm:ukv_leash_redirects_total", "LEASH admission guard redirects"),
            )
            for key, name, desc in specs:
                existing = REGISTRY._names_to_collectors.get(name)
                if existing is not None:
                    self._prom_gauges[key] = existing
                else:
                    self._prom_gauges[key] = Gauge(name, desc)
        except Exception:
            self._prom_gauges = {}

    def _publish_metrics(self, force: bool = False) -> None:
        g = self._prom_gauges
        if g:
            try:
                g["l_committed"].set(self.l_committed)
                g["r_local"].set(self._local_sum)
                g["local_cap"].set(self.local_cap)
                g["lend_cap"].set(self.lend_budget)
                g["total"].set(self.total_blocks)
                g["ws"].set(self.ws_blocks)
                g["violations"].set(self.violations)
                g["redirects"].set(self.redirects)
            except Exception:
                pass
        if self._dump_path:
            now = time.monotonic()
            if force or (now - self._last_dump_t) >= 0.5:
                self._last_dump_t = now
                try:
                    tmp = f"{self._dump_path}.tmp"
                    with open(tmp, "w") as f:
                        json.dump(
                            {
                                "C": self.total_blocks,
                                "lend_frac": self.lend_frac,
                                "lend_cap": self.lend_budget,
                                "local_cap": self.local_cap,
                                "ws": self.ws_blocks,
                                "slack": self.slack_blocks,
                                "l_committed": self.l_committed,
                                "r_local": self._local_sum,
                                "peak_lent": self.peak_lent,
                                "peak_local": self.peak_local,
                                "violations": self.violations,
                                "redirects": self.redirects,
                                "local_admits": self.local_admits,
                                "lent_admits": self.lent_admits,
                                "lent_rejects": self.lent_rejects,
                            },
                            f,
                        )
                    os.replace(tmp, self._dump_path)
                except Exception:
                    pass

    def estimate_local_blocks(self, num_prompt_tokens: int) -> int:
        n = max(1, int(num_prompt_tokens))
        return math.ceil(n / self.mla_block_size) + math.ceil(n / self.idx_block_size)

    def estimate_cold_blocks(self, num_prompt_tokens: int) -> int:
        n = max(1, int(num_prompt_tokens))
        return int(math.ceil(self.cold_frac * math.ceil(n / self.mla_block_size)))

    @property
    def r_local(self) -> int:
        return self._local_sum

    @property
    def l_committed(self) -> int:
        return self._lent_sum + self._pending_local_cold_sum

    def _check_invariants(self) -> None:
        eff_lent = self._lent_sum + self._pending_local_cold_sum
        if (
            eff_lent > self.lend_budget
            or self._local_sum > self.local_cap
            or (
                eff_lent + self._local_sum + self.ws_blocks + self.slack_blocks
                > self.total_blocks
            )
        ):
            self.violations += 1
            logger.error(
                "LEASH invariant violation #%d: L=%d(+%d)/%d R=%d/%d W=%d S=%d C=%d",
                self.violations,
                self._lent_sum,
                self._pending_local_cold_sum,
                self.lend_budget,
                self._local_sum,
                self.local_cap,
                self.ws_blocks,
                self.slack_blocks,
                self.total_blocks,
            )

    def can_admit_local(self, req_id: str, num_prompt_tokens: int) -> bool:
        if req_id in self._local_reserved:
            return True
        need = self.estimate_local_blocks(num_prompt_tokens)
        cold = self.estimate_cold_blocks(num_prompt_tokens)
        eff_lent = self._lent_sum + self._pending_local_cold_sum
        return (
            (self._local_sum + need) <= self.local_cap
            and (eff_lent + cold) <= self.lend_budget
        )

    def try_admit_local(self, req_id: str, num_prompt_tokens: int) -> bool:
        if req_id in self._local_reserved:
            return True
        need = self.estimate_local_blocks(num_prompt_tokens)
        cold = self.estimate_cold_blocks(num_prompt_tokens)
        eff_lent = self._lent_sum + self._pending_local_cold_sum
        if (self._local_sum + need) > self.local_cap or (eff_lent + cold) > self.lend_budget:
            return False
        self._local_reserved[req_id] = need
        self._local_sum += need
        if req_id not in self._lent_committed and req_id not in self._pending_local_cold:
            self._pending_local_cold[req_id] = cold
            self._pending_local_cold_sum += cold
        self.local_admits += 1
        if self._local_sum > self.peak_local:
            self.peak_local = self._local_sum
        if self.l_committed > self.peak_lent:
            self.peak_lent = self.l_committed
        self._check_invariants()
        self._publish_metrics()
        return True

    def record_redirect(self) -> None:
        self.redirects += 1
        self._publish_metrics()

    def can_admit_lent(self, req_id: str, num_prompt_tokens: int) -> bool:
        if req_id in self._lent_committed or req_id in self._pending_local_cold:
            return True
        need = self.estimate_cold_blocks(num_prompt_tokens)
        return (self._lent_sum + self._pending_local_cold_sum + need) <= self.lend_budget

    def try_admit_lent(self, req_id: str, num_prompt_tokens: int) -> bool:
        if req_id in self._lent_committed:
            return True
        if req_id in self._pending_local_cold:
            cold = self._pending_local_cold.pop(req_id)
            self._pending_local_cold_sum = max(0, self._pending_local_cold_sum - cold)
            self._lent_committed[req_id] = cold
            self._lent_sum += cold
            self._publish_metrics()
            return True
        need = self.estimate_cold_blocks(num_prompt_tokens)
        if (self._lent_sum + self._pending_local_cold_sum + need) > self.lend_budget:
            self.lent_rejects += 1
            return False
        self._lent_committed[req_id] = need
        self._lent_sum += need
        self.lent_admits += 1
        if self.l_committed > self.peak_lent:
            self.peak_lent = self.l_committed
        self._check_invariants()
        self._publish_metrics()
        return True

    def transition_local_to_lent(self, req_id: str, num_prompt_tokens: int) -> None:
        """Convert a local prefill's reservation to a lent cold-page commitment."""
        prev_local = self._local_reserved.pop(req_id, 0)
        if prev_local:
            self._local_sum = max(0, self._local_sum - prev_local)
        prev_pending = self._pending_local_cold.pop(req_id, 0)
        if prev_pending:
            self._pending_local_cold_sum = max(0, self._pending_local_cold_sum - prev_pending)
        if req_id not in self._lent_committed:
            cold = prev_pending if prev_pending else self.estimate_cold_blocks(num_prompt_tokens)
            self._lent_committed[req_id] = cold
            self._lent_sum += cold
            self.lent_admits += 1
            if self.l_committed > self.peak_lent:
                self.peak_lent = self.l_committed
        self._check_invariants()
        self._publish_metrics()

    def release_local(self, req_id: str) -> None:
        changed = False
        prev = self._local_reserved.pop(req_id, 0)
        if prev:
            self._local_sum = max(0, self._local_sum - prev)
            changed = True
        prev_p = self._pending_local_cold.pop(req_id, 0)
        if prev_p:
            self._pending_local_cold_sum = max(0, self._pending_local_cold_sum - prev_p)
            changed = True
        if changed:
            self._publish_metrics()

    def release_all(self, req_id: str) -> None:
        changed = False
        prev_l = self._local_reserved.pop(req_id, 0)
        if prev_l:
            self._local_sum = max(0, self._local_sum - prev_l)
            changed = True
        prev_p = self._pending_local_cold.pop(req_id, 0)
        if prev_p:
            self._pending_local_cold_sum = max(0, self._pending_local_cold_sum - prev_p)
            changed = True
        prev_c = self._lent_committed.pop(req_id, 0)
        if prev_c:
            self._lent_sum = max(0, self._lent_sum - prev_c)
            changed = True
        if changed:
            self._publish_metrics()
