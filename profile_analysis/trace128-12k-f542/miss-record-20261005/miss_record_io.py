# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load one rank of a decode miss record (vllm/v1/unified_kv/miss_record.py).

A rank directory holds:

  meta.json          window steps (request ids, seq lens, timestamps), layers
  topk.npy           int32 [S, L, rows, 512] selector top-k (compressed tokens,
                     -1 = padding); rows past steps[s]["rows"] are unused
  remote.npy         uint8 same shape, 1 = entry's page was not resident
  token_to_req.npy   int32 [S, rows]
  native.bin         unified_kv_lru records: PLAN (planner) and RSVE (ledger)

Usage: ``rec = load_rank(path)``; ``rec.plans[(step, layer)]`` and
``rec.reserves[(step, layer)]``.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np

PLAN_MAGIC = 0x4E414C50
RESERVE_MAGIC = 0x45565352
SWAP_STATUS = ("reserved", "descriptor_busy", "descriptor_full", "no_scratch")


@dataclass
class PlanEntry:
    ordinal: int
    request_id: str
    generation: int
    access_step: int  # sequence length in tokens; unique per (request, step)
    prompt_len: int  # compressed tokens
    row_length: int  # logical pages in the block-table row
    selected: np.ndarray  # sorted distinct selected pages
    miss: np.ndarray  # sorted distinct non-resident selected pages (fetch CSR)
    remaps: np.ndarray  # [n, 4] victim, incoming, target_block, compact_slot
    fallback: np.ndarray  # misses served from staging only this step
    block_row: np.ndarray  # initial residency row, only on first sighting


@dataclass
class PlanRecord:
    step: int
    t_ns: int
    layer: str
    group_idx: int
    num_requests: int
    tokens_per_page: int
    entries: list[PlanEntry] = field(default_factory=list)


@dataclass
class ReservePlan:
    request_id: str
    producer_id: int
    # [n, 6] victim, incoming, target_block, staging_source_slot,
    # scratch_slot (-1 unless reserved), status (index into SWAP_STATUS)
    remaps: np.ndarray


@dataclass
class ReserveRecord:
    step: int
    t_ns: int
    ticket: int
    layer: str
    group_idx: int
    layer_index: int
    descriptor_slot: int
    writeback_seq: int
    required_fetch_seq: int
    staging_slot_base: int
    pending_before: int
    free_scratch_before: int
    max_pending: int
    entries_per_desc: int
    plans: list[ReservePlan] = field(default_factory=list)


class _Reader:
    def __init__(self, words: np.ndarray, pos: int) -> None:
        self.w, self.p = words, pos

    def i32(self) -> int:
        value = int(self.w[self.p])
        self.p += 1
        return value

    def i64(self) -> int:
        lo = int(self.w[self.p]) & 0xFFFFFFFF
        hi = int(self.w[self.p + 1])
        self.p += 2
        return (hi << 32) | lo

    def str(self) -> str:
        n = self.i32()
        nwords = (n + 3) // 4
        raw = self.w[self.p : self.p + nwords].tobytes()[:n]
        self.p += nwords
        return raw.decode()

    def list(self) -> np.ndarray:
        n = self.i32()
        out = self.w[self.p : self.p + n].copy()
        self.p += n
        return out

    def table(self, rows: int, cols: int) -> np.ndarray:
        out = self.w[self.p : self.p + rows * cols].reshape(rows, cols).copy()
        self.p += rows * cols
        return out


def _parse_plan(r: _Reader) -> PlanRecord:
    rec = PlanRecord(
        step=r.i64(), t_ns=r.i64(), layer=r.str(), group_idx=r.i32(),
        num_requests=r.i32(), tokens_per_page=r.i32(),
    )
    for _ in range(r.i32()):
        rec.entries.append(PlanEntry(
            ordinal=r.i32(), request_id=r.str(), generation=r.i64(),
            access_step=r.i64(), prompt_len=r.i64(), row_length=r.i32(),
            selected=r.list(), miss=r.list(), remaps=r.table(r.i32(), 4),
            fallback=r.list(), block_row=r.list(),
        ))
    return rec


def _parse_reserve(r: _Reader) -> ReserveRecord:
    rec = ReserveRecord(
        step=r.i64(), t_ns=r.i64(), ticket=r.i64(), layer=r.str(),
        group_idx=r.i32(), layer_index=r.i32(), descriptor_slot=r.i32(),
        writeback_seq=r.i64(), required_fetch_seq=r.i64(),
        staging_slot_base=r.i64(), pending_before=r.i32(),
        free_scratch_before=r.i32(), max_pending=r.i32(),
        entries_per_desc=r.i32(),
    )
    for _ in range(r.i32()):
        rid, producer = r.str(), r.i64()
        rec.plans.append(ReservePlan(rid, producer, r.table(r.i32(), 6)))
    return rec


def parse_native(path: str):
    """Returns (plans, reserves), each keyed by (step, layer)."""
    words = np.fromfile(path, dtype=np.int32)
    plans: dict[tuple[int, str], PlanRecord] = {}
    reserves: dict[tuple[int, str], ReserveRecord] = {}
    pos = 0
    while pos < words.size:
        magic, total, version = (int(x) for x in words[pos : pos + 3])
        if version != 1 or total < 3 or pos + total > words.size:
            raise ValueError(f"{path}: bad record header at word {pos}")
        reader = _Reader(words, pos + 3)
        if magic == PLAN_MAGIC:
            rec = _parse_plan(reader)
            store = plans
        elif magic == RESERVE_MAGIC:
            rec = _parse_reserve(reader)
            store = reserves
        else:
            raise ValueError(f"{path}: unknown record magic {magic:#x} at {pos}")
        if reader.p != pos + total:
            raise ValueError(f"{path}: record at word {pos} has trailing words")
        key = (rec.step, rec.layer)
        if key in store:
            raise ValueError(f"{path}: duplicate record for {key}")
        store[key] = rec
        pos += total
    return plans, reserves


@dataclass
class RankRecord:
    path: str
    meta: dict
    topk: np.ndarray
    remote: np.ndarray
    token_to_req: np.ndarray
    plans: dict
    reserves: dict

    @property
    def layers(self) -> list[str]:
        return self.meta["layers"]

    @property
    def steps(self) -> list[dict]:
        return self.meta["steps"]


def load_rank(path: str, mmap: bool = True) -> RankRecord:
    with open(os.path.join(path, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    mode = "r" if mmap else None
    native = os.path.join(path, "native.bin")
    plans, reserves = parse_native(native) if os.path.exists(native) else ({}, {})
    return RankRecord(
        path=path,
        meta=meta,
        topk=np.load(os.path.join(path, "topk.npy"), mmap_mode=mode),
        remote=np.load(os.path.join(path, "remote.npy"), mmap_mode=mode),
        token_to_req=np.load(os.path.join(path, "token_to_req.npy")),
        plans=plans,
        reserves=reserves,
    )
