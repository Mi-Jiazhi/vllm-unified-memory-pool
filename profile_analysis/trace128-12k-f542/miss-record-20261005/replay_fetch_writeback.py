# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay one rank of a decode miss record: peer fetches and writebacks only.

usage: replay_fetch_writeback.py RANK_DIR OUT_TSV [options]

No model runs. The production pieces are driven with the recorded inputs:

* prefill GPU (child process, like the MPS copy-engine child): the
  unified_kv_peer_fetch persistent kernel in conservation mode, with its
  writeback tail CTA. Every recorded request is installed with one row per
  CSA layer: producer-owned pages get a packed frame, pages resident on the
  decode side at their first recorded step are -2.
* decode GPU (this process): for every step and CSA layer in recorded order,
  build_and_publish_plan from the recorded top-k and remote flags into the
  recorded staging partition, the completion spin, then for the swaps the
  ledger reserved the unified_kv_lru backup/install copy kernel and the
  descriptor publish.

Ordering follows production: before a layer's fetch, that layer's previous
writeback must be acknowledged (the per-layer drain barrier) and the last
reader of the staging partition must be done. With --pace recorded (default)
each layer's fetch is issued at its recorded time (planner timestamp,
relative to the first layer of the window); --pace none issues back to back.

The decode-side model work, the prefill-side prefill kernels and the KV
handoff traffic that shared the GPUs and links in the real run are absent.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

# Production default under UNIFIED_KV=1 (vllm/env_override.py), for both
# processes; must be set before CUDA initializes.
os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "32")
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from miss_record_io import load_rank  # noqa: E402

PAYLOAD_BYTES = 9344
SLOT_BYTES = 9792
PAGE_TOKENS = 16
ROW_BYTES = 584
DESCRIPTOR_SLOTS = 24
SCRATCH_PAGES = 768
ENTRIES_PER_DESC = 32
SLOT_WAIT_ITERS = 20_000_000
COMPLETION_WAIT_ITERS = 200_000_000
ACK_TIMEOUT_S = 10.0

RING_DTYPE = np.dtype({
    "names": ["ready", "wb_seq", "completion", "fault", "detail"],
    "formats": ["<u4", "<u8", "<u8", "<i4", "<i4"],
    "offsets": [0, 16, 32, 40, 44],
    "itemsize": 1152,
})


def _peer_fetch_ext():
    import unified_kv_peer_fetch as ext

    return getattr(ext, "unified_kv_peer_fetch", ext)


# ---------------------------------------------------------------------------
# Prefill child
# ---------------------------------------------------------------------------


def _child_main(conn) -> None:
    setup = conn.recv()
    device = setup["prefill_device"]
    torch.cuda.set_device(device)
    ext = _peer_fetch_ext()
    pool_bytes = setup["frames"] * setup["frame_stride"]
    pool_ptr = ext.alloc_device(pool_bytes, device)
    # int32 word i of the pool holds i mod 2^31: any fetched page is checkable
    # from its frame and layer offset alone. Filled before the engine is
    # resident (no kernel may launch in this process afterwards).
    words = ext.view_bytes(pool_ptr, pool_bytes, device).view(torch.int32)
    chunk = 1 << 26
    for begin in range(0, words.numel(), chunk):
        end = min(begin + chunk, words.numel())
        pattern = torch.arange(begin, end, dtype=torch.int64, device=device)
        words[begin:end].copy_(pattern & 0x7FFFFFFF)
    torch.cuda.synchronize(device)
    opened = []

    def resolve(region):
        base = ext.open_region(region[0], 0, device)
        opened.append(base)
        return base + region[1]

    regions = {name: resolve(setup[name]) for name in
               ("control", "request", "staging", "descriptor", "scratch")}
    ext.prefill_start_worker(
        prefill_device=device,
        decode_device=setup["decode_device"],
        control_ptr=regions["control"],
        request_ptr=regions["request"],
        staging_ptr=regions["staging"],
        staging_bytes=setup["staging_bytes"],
        packed_ptr=pool_ptr,
        packed_bytes=pool_bytes,
        layer_offsets=setup["layer_offsets"],
        frame_stride_bytes=setup["frame_stride"],
        payload_bytes=PAYLOAD_BYTES,
        destination_slot_bytes=SLOT_BYTES,
        max_requests=256,
        max_pages_per_request=setup["max_pages_per_request"],
        use_tma=setup["use_tma"],
        copy_mode=setup["copy_mode"],
        persistent_ctas=setup["ctas"],
        conserve_pool=True,
        writeback_descriptor_ptr=regions["descriptor"],
        writeback_descriptor_bytes=DESCRIPTOR_SLOTS * ext.writeback_descriptor_bytes(),
        writeback_descriptor_slots=DESCRIPTOR_SLOTS,
        writeback_entries_per_descriptor=ENTRIES_PER_DESC,
        writeback_scratch_ptr=regions["scratch"],
        writeback_scratch_bytes=SCRATCH_PAGES * SLOT_BYTES,
        row_metadata_max_bytes=64 << 20,
        writeback_timing_capacity=setup["wb_timing_capacity"],
    )
    for producer_id, rows in setup["installs"]:
        ext.prefill_install_request(producer_id, torch.from_numpy(rows), 0)
    conn.send(("ready", ext.persistent_ctas()))
    while True:
        command = conn.recv()
        if command == "stop":
            ext.prefill_stop_worker()
            timing = ext.prefill_writeback_timing()
            ext.free_device(pool_ptr)
            for base in opened:
                ext.close_region(base)
            conn.send(("stopped", timing))
            return


# ---------------------------------------------------------------------------
# Decode side
# ---------------------------------------------------------------------------


class Replay:
    def __init__(self, args) -> None:
        self.args = args
        self.rec = load_rank(args.rank_dir, mmap=False)
        self.layers = self.rec.layers
        steps = self.rec.steps
        self.num_steps = min(args.steps or len(steps), len(steps))
        self.dec = args.decode_device
        self.ext = _peer_fetch_ext()
        import unified_kv_lru

        self.lru = unified_kv_lru
        if not hasattr(unified_kv_lru, "enqueue_writeback_copies"):
            raise RuntimeError(
                f"{unified_kv_lru.__file__} lacks the replay bindings; build "
                "csrc/unified_kv_lru from this tree and put it first on PYTHONPATH"
            )
        self._build_requests()
        self._build_schedule()

    # -- inputs ------------------------------------------------------------

    def _build_requests(self) -> None:
        """Producer ids, packed frames and initial rows, from first sightings."""
        rec = self.rec
        first: dict[str, dict[int, np.ndarray]] = {}
        prompt_pages: dict[str, int] = {}
        for (step, layer), plan in sorted(rec.plans.items()):
            l = self.layers.index(layer)
            for e in plan.entries:
                prompt_pages[e.request_id] = -(-e.prompt_len // PAGE_TOKENS)
                if e.block_row.size:
                    first.setdefault(e.request_id, {})[l] = e.block_row
        self.request_ids = sorted(prompt_pages)
        self.producer_id = {rid: i + 1 for i, rid in enumerate(self.request_ids)}
        self.installs = []
        frame = 0
        for rid in self.request_ids:
            pages = prompt_pages[rid]
            if len(first.get(rid, {})) != len(self.layers):
                raise RuntimeError(
                    f"request {rid} lacks a first-sighting row per layer")
            rows = np.empty((len(self.layers), pages), dtype=np.int32)
            for l in range(len(self.layers)):
                d_row = first[rid][l][:pages]
                rows[l] = np.where(d_row >= 0, -2, frame + np.arange(pages))
            self.installs.append((self.producer_id[rid], rows))
            frame += pages
        self.frames = frame
        self.max_pages = max(256, max(prompt_pages.values()))
        self.max_block = 1 + max(
            int(r.block_row.max()) for p in rec.plans.values() for r in p.entries
            if r.block_row.size
        )
        self.frame_base = {}
        frame = 0
        for rid in self.request_ids:
            self.frame_base[rid] = frame
            frame += prompt_pages[rid]

    def _build_schedule(self) -> None:
        rec = self.rec
        num_layers = len(self.layers)
        self.sched_ns = np.zeros((self.num_steps, num_layers), dtype=np.int64)
        self.pages = np.zeros((self.num_steps, num_layers), dtype=np.int64)
        self.base = np.zeros((self.num_steps, num_layers), dtype=np.int64)
        self.swaps: dict[tuple[int, int], list[tuple[int, ...]]] = {}
        for s in range(self.num_steps):
            for l, layer in enumerate(self.layers):
                plan, rsv = rec.plans[(s, layer)], rec.reserves[(s, layer)]
                self.sched_ns[s, l] = plan.t_ns
                self.pages[s, l] = sum(e.miss.size for e in plan.entries)
                self.base[s, l] = rsv.staging_slot_base
                chosen = []
                for p in rsv.plans:
                    for remap in p.remaps.tolist():
                        victim, incoming, target, source, _, status = remap
                        if status == 0:
                            chosen.append((self.producer_id[p.request_id], victim,
                                           incoming, target, source))
                if chosen:
                    self.swaps[(s, l)] = chosen
        self.sched_ns -= self.sched_ns[0, 0]
        partition = int(np.diff(np.unique(self.base)).min()) if np.unique(
            self.base).size > 1 else int(self.pages.max())
        self.staging_slots = int(self.base.max()) + max(
            partition, int(self.pages.max()))

    # -- devices -----------------------------------------------------------

    def _allocate(self) -> None:
        ext, dev = self.ext, self.dec
        torch.cuda.set_device(dev)
        self.control_ptr = ext.alloc_device(ext.control_bytes(), dev)
        self.request_ptr = ext.alloc_device(ext.request_bytes(), dev)
        self.staging_bytes = self.staging_slots * SLOT_BYTES
        self.staging_ptr = ext.alloc_device(self.staging_bytes, dev)
        desc_bytes = DESCRIPTOR_SLOTS * ext.writeback_descriptor_bytes()
        self.descriptor_ptr = ext.alloc_device(desc_bytes, dev)
        self.scratch_ptr = ext.alloc_device(SCRATCH_PAGES * SLOT_BYTES, dev)

        def page_view(ptr, pages):
            raw = ext.view_bytes(ptr, pages * SLOT_BYTES, dev)
            return raw.as_strided((pages, PAGE_TOKENS, ROW_BYTES),
                                  (SLOT_BYTES, ROW_BYTES, 1))

        self.staging = page_view(self.staging_ptr, self.staging_slots)
        self.scratch = page_view(self.scratch_ptr, SCRATCH_PAGES)
        stride = self.args.frame_stride
        self.decode_pool = torch.empty(self.max_block * stride, dtype=torch.uint8,
                                       device=dev)
        self.persistent = [
            self.decode_pool.as_strided((self.max_block, PAGE_TOKENS, ROW_BYTES),
                                        (stride, ROW_BYTES, 1), l * SLOT_BYTES)
            for l in range(len(self.layers))
        ]
        self.ring_dev = ext.view_bytes(self.descriptor_ptr, desc_bytes, dev)
        self.ring_host = torch.empty(desc_bytes, dtype=torch.uint8, pin_memory=True)
        self.ring = self.ring_host.numpy().view(RING_DTYPE)
        self.payloads = [torch.empty(1152, dtype=torch.uint8, pin_memory=True)
                         for _ in self.layers]
        # Recorded selector inputs, resident on the decode GPU for the whole run.
        self.topk = torch.from_numpy(self.rec.topk[: self.num_steps]).to(dev)
        self.remote = torch.from_numpy(self.rec.remote[: self.num_steps]).to(dev).view(
            torch.bool)
        self.token_to_req = torch.from_numpy(
            self.rec.token_to_req[: self.num_steps]).to(dev)
        self.valid = torch.ones(self.rec.meta["max_rows"], dtype=torch.bool, device=dev)
        ids = np.zeros((self.num_steps, self.rec.meta["max_rows"]), dtype=np.int64)
        for s, st in enumerate(self.rec.steps[: self.num_steps]):
            rows = st["rows"]
            ids[s, :rows] = [self.producer_id[r] for r in st["request_ids"][:rows]]
        self.prefill_ids = torch.from_numpy(ids).to(dev)
        torch.cuda.synchronize(dev)

    def _start_child(self):
        ext = self.ext
        context = mp.get_context("spawn")
        self.conn, child_conn = context.Pipe()
        self.child = context.Process(
            target=_child_main, args=(child_conn,), daemon=True)
        self.child.start()

        def region(ptr):
            handle, offset, _ = ext.export_region(ptr)
            return (handle, offset)

        self.conn.send({
            "prefill_device": self.args.prefill_device,
            "decode_device": self.dec,
            "frames": self.frames,
            "frame_stride": self.args.frame_stride,
            "layer_offsets": [l * SLOT_BYTES for l in range(len(self.layers))],
            "staging_bytes": self.staging_bytes,
            "max_pages_per_request": self.max_pages,
            "use_tma": bool(ext.has_tma()),
            "copy_mode": self.args.copy_mode,
            "ctas": self.args.ctas,
            "wb_timing_capacity": len(self.swaps) if self.args.wb_timing else 0,
            "installs": self.installs,
            "control": region(self.control_ptr),
            "request": region(self.request_ptr),
            "staging": region(self.staging_ptr),
            "descriptor": region(self.descriptor_ptr),
            "scratch": region(self.scratch_ptr),
        })
        if not self.conn.poll(600):
            raise TimeoutError("prefill child did not start")
        tag, ctas = self.conn.recv()
        assert tag == "ready", tag
        return ctas

    # -- writeback acknowledgements ------------------------------------------

    def _poll_ring(self) -> None:
        with torch.cuda.stream(self.poll_stream):
            self.ring_host.copy_(self.ring_dev, non_blocking=True)
        self.poll_stream.synchronize()
        now = time.perf_counter_ns()
        for l, pending in list(self.pending.items()):
            row = self.ring[l]
            if row["fault"] != 0:
                raise RuntimeError(f"writeback fault on layer slot {l}: "
                                   f"{int(row['fault'])}/{int(row['detail'])}")
            if row["ready"] == 0 and int(row["completion"]) == pending["wb_seq"]:
                pending["record"]["ack_ns"] = now
                self.free_scratch.extend(pending["scratch"])
                del self.pending[l]

    def _wait_ack(self, l: int) -> int:
        begin = time.perf_counter_ns()
        deadline = begin + int(ACK_TIMEOUT_S * 1e9)
        while l in self.pending:
            self._poll_ring()
            if time.perf_counter_ns() > deadline:
                raise TimeoutError(
                    f"writeback on layer slot {l} was never acknowledged")
        return time.perf_counter_ns() - begin

    # -- main loop -----------------------------------------------------------

    def run(self) -> dict:
        self._allocate()
        ctas = self._start_child()
        dev = self.dec
        self.main = torch.cuda.Stream(dev)
        self.wb_stream = torch.cuda.Stream(dev)
        self.poll_stream = torch.cuda.Stream(dev)
        self.pending: dict[int, dict] = {}
        self.free_scratch = list(range(SCRATCH_PAGES))
        self.verified = 0
        last_reader: dict[int, torch.cuda.Event] = {}
        records = []
        fetch_seq = wb_seq = 0
        timed = lambda: torch.cuda.Event(enable_timing=True)  # noqa: E731

        if self.args.start_at:
            time.sleep(max(0.0, self.args.start_at - time.time()))
        ref = timed()
        ref.record(self.main)
        ref.synchronize()
        t0 = time.perf_counter_ns()
        self.start_lag_ms = (time.time() - self.args.start_at) * 1e3 if (
            self.args.start_at) else None
        torch.cuda.set_stream(self.main)
        for s in range(self.num_steps):
            rows = self.rec.steps[s]["rows"]
            for l in range(len(self.layers)):
                barrier_ns = self._wait_ack(l)
                base = int(self.base[s, l])
                if base in last_reader:
                    self.main.wait_event(last_reader.pop(base))
                target = t0 + int(self.sched_ns[s, l])
                if self.args.pace == "recorded":
                    while time.perf_counter_ns() < target - 200_000:
                        if self.pending:
                            self._poll_ring()
                        else:
                            time.sleep(50e-6)
                    while time.perf_counter_ns() < target:
                        pass
                issue_ns = time.perf_counter_ns()
                fetch_seq += 1
                ev_pub, ev_land = timed(), timed()
                ev_pub.record(self.main)
                self.ext.build_and_publish_plan(
                    self.topk[s, l, :rows], self.remote[s, l, :rows], self.valid[:rows],
                    self.token_to_req[s, :rows], self.prefill_ids[s, :rows], rows,
                    PAGE_TOKENS, fetch_seq, l, self.control_ptr, self.request_ptr,
                    SLOT_WAIT_ITERS, 0, base,
                )
                self.ext.wait_completion_on_stream(
                    self.control_ptr, fetch_seq, COMPLETION_WAIT_ITERS,
                    self.main.cuda_stream,
                )
                ev_land.record(self.main)
                if self.args.verify and s == 0:
                    self._verify_fetch(l)
                record = {"step": s, "layer": l, "rows": rows,
                          "pages": int(self.pages[s, l]), "swaps": 0,
                          "sched_ns": int(self.sched_ns[s, l]),
                          "issue_ns": issue_ns - t0, "barrier_ns": barrier_ns,
                          "ev": [ev_pub, ev_land]}
                swaps = self.swaps.get((s, l)) if not self.args.no_writeback else None
                if swaps:
                    scratch = [self.free_scratch.pop() for _ in swaps]
                    ev_c0, ev_c1, ev_wb = timed(), timed(), timed()
                    self.wb_stream.wait_event(ev_land)
                    ev_c0.record(self.wb_stream)
                    self.lru.enqueue_writeback_copies(
                        self.scratch, scratch, self.persistent[l],
                        [w[3] for w in swaps], self.staging, [w[4] for w in swaps],
                        self.wb_stream.cuda_stream,
                    )
                    ev_c1.record(self.wb_stream)
                    wb_seq += 1
                    entries = torch.tensor(
                        [(pid, 0, victim, incoming, slot) for
                         (pid, victim, incoming, _, _), slot in zip(swaps, scratch)],
                        dtype=torch.int64,
                    )
                    self.lru.publish_writeback_descriptor(
                        self.descriptor_ptr, DESCRIPTOR_SLOTS, l, l, fetch_seq, wb_seq,
                        entries, self.payloads[l], self.wb_stream.cuda_stream,
                    )
                    ev_wb.record(self.wb_stream)
                    self.pending[l] = {"wb_seq": wb_seq, "scratch": scratch,
                                       "record": record}
                    last_reader[base] = ev_c1
                    record["swaps"] = len(swaps)
                    record["ev"] += [ev_c0, ev_c1, ev_wb]
                records.append(record)
                # Acks are host-observed, so their resolution is the polling
                # interval: poll once per layer as well as while pacing.
                if self.pending:
                    self._poll_ring()
        for l in list(self.pending):
            self._wait_ack(l)
        torch.cuda.synchronize(dev)
        wall_ns = time.perf_counter_ns() - t0
        state = self.ext.read_control(self.control_ptr)
        self.conn.send("stop")
        if not self.conn.poll(120):
            raise TimeoutError("prefill child did not stop")
        _, timing = self.conn.recv()
        self.child.join(60)
        if state[2] != 0:
            raise RuntimeError(f"peer fetch fault {state[2]}/{state[3]}")
        return self._finish(records, ref, t0, wall_ns, timing, ctas)

    def _verify_fetch(self, l: int) -> None:
        """Byte-check sampled staging pages of one step-0 fetch.

        Runs before the next fetch can reuse the partition, and step-0
        fetches precede the first writeback of their layer, so the source
        frames still hold the pool's word-index pattern.
        """
        self.main.synchronize()
        layer = self.layers[l]
        plan = self.rec.plans[(0, layer)]
        slot = int(self.base[0, l])
        pages = [(e.request_id, p)
                 for e in sorted(plan.entries, key=lambda e: e.ordinal)
                 for p in e.miss.tolist()]
        for i in range(0, len(pages), max(1, len(pages) // 8)):
            rid, page = pages[i]
            frame = self.frame_base[rid] + page
            first_word = (frame * self.args.frame_stride + l * SLOT_BYTES) // 4
            got = self.staging[slot + i].reshape(-1)[:PAYLOAD_BYTES].cpu()
            want = (torch.arange(first_word, first_word + PAYLOAD_BYTES // 4,
                                 dtype=torch.int64) & 0x7FFFFFFF).to(torch.int32)
            if not torch.equal(got.view(torch.int32), want):
                raise RuntimeError(f"step 0 {layer} staging page {i} ({rid}, "
                                   f"logical page {page}) does not match its frame")
            self.verified += 1

    def _finish(self, records, ref, t0, wall_ns, timing, ctas) -> dict:
        def at(ev):  # GPU event -> ns on the host clock, relative to t0
            return int(ref.elapsed_time(ev) * 1e6)

        rows = []
        for r in records:
            ev = r.pop("ev")
            r["fetch_start_ns"], r["fetch_land_ns"] = at(ev[0]), at(ev[1])
            if len(ev) == 5:
                r["copy_start_ns"], r["copy_end_ns"], r["wb_publish_ns"] = (
                    at(ev[2]), at(ev[3]), at(ev[4]))
            rows.append(r)
        for r in rows:
            ack = r.pop("ack_ns", None)
            r["wb_ack_ns"] = ack - t0 if ack else -1
        return {"rows": rows, "wall_ns": wall_ns, "timing": timing, "ctas": ctas,
                "verified": self.verified}


def write_outputs(result: dict, replay: Replay, out_tsv: str) -> None:
    cols = ("step", "layer", "layer_id", "rows", "pages", "swaps", "sched_ms",
            "issue_ms", "late_ms", "barrier_ms", "fetch_start_ms", "fetch_ms",
            "fetch_gbps", "wb_copy_ms", "wb_publish_ms", "wb_ack_ms")
    stats = {"fetch_ms": [], "fetch_gbps": [], "wb_copy_ms": [], "wb_ack_ms": [],
             "late_ms": [], "barrier_ms": []}
    with open(out_tsv, "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in result["rows"]:
            name = replay.layers[r["layer"]]
            fetch_ms = (r["fetch_land_ns"] - r["fetch_start_ns"]) / 1e6
            row = {
                "step": r["step"], "layer": name,
                "layer_id": int(name.split("layers.")[1].split(".")[0]),
                "rows": r["rows"], "pages": r["pages"], "swaps": r["swaps"],
                "sched_ms": r["sched_ns"] / 1e6, "issue_ms": r["issue_ns"] / 1e6,
                "late_ms": (r["issue_ns"] - r["sched_ns"]) / 1e6,
                "barrier_ms": r["barrier_ns"] / 1e6,
                "fetch_start_ms": r["fetch_start_ns"] / 1e6, "fetch_ms": fetch_ms,
                "fetch_gbps": r["pages"] * PAYLOAD_BYTES / fetch_ms / 1e6,
                "wb_copy_ms": -1.0, "wb_publish_ms": -1.0, "wb_ack_ms": -1.0,
            }
            if r["swaps"]:
                row["wb_copy_ms"] = (r["copy_end_ns"] - r["copy_start_ns"]) / 1e6
                row["wb_publish_ms"] = r["wb_publish_ns"] / 1e6
                if r["wb_ack_ns"] >= 0:
                    row["wb_ack_ms"] = (r["wb_ack_ns"] - r["wb_publish_ns"]) / 1e6
                    stats["wb_ack_ms"].append(row["wb_ack_ms"])
                stats["wb_copy_ms"].append(row["wb_copy_ms"])
            for key in ("fetch_ms", "fetch_gbps", "late_ms", "barrier_ms"):
                stats[key].append(row[key])
            f.write("\t".join(
                f"{row[c]:.4f}" if isinstance(row[c], float) else str(row[c])
                for c in cols) + "\n")
    timing = result["timing"]
    with open(out_tsv.replace(".tsv", "") + "_prefill_writeback.json", "w") as f:
        json.dump(timing, f)

    def pct(xs, q):
        return float(np.percentile(xs, q)) if xs else float("nan")

    steps = replay.num_steps
    fetch = np.array(stats["fetch_ms"]).reshape(steps, -1)
    print(f"replayed {steps} steps x {len(replay.layers)} layers on prefill GPU "
          f"{replay.args.prefill_device} -> decode GPU {replay.dec}, pace "
          f"{replay.args.pace}, copy mode {replay.args.copy_mode}, {result['ctas']} "
          f"CTAs, frame stride {replay.args.frame_stride}")
    wall_ms = result["wall_ns"] / 1e6
    print(f"  wall {wall_ms:.1f} ms ({wall_ms / steps:.2f} ms/step; recorded "
          f"window {replay.sched_ns[-1, -1] / 1e6:.1f} ms to the last layer)")
    if replay.start_lag_ms is not None:
        print(f"  started {replay.start_lag_ms:.2f} ms after --start-at")
    print(f"  fetch per layer: mean {fetch.mean():.3f} ms, p50 {np.median(fetch):.3f}, "
          f"p99 {pct(stats['fetch_ms'], 99):.3f}, max {fetch.max():.3f}; "
          f"{np.mean(stats['fetch_gbps']):.1f} GB/s mean; summed per step "
          f"{fetch.sum(axis=1).mean():.2f} ms")
    if stats["wb_copy_ms"]:
        copy_us = np.array(stats["wb_copy_ms"]) * 1e3
        acks = stats["wb_ack_ms"]
        print(f"  writeback copy kernel: mean {copy_us.mean():.1f} us, p99 "
              f"{np.percentile(copy_us, 99):.1f} us; ack after publish: p50 "
              f"{pct(acks, 50):.3f} ms, p99 {pct(acks, 99):.3f} ms "
              f"(host-polled, n={len(acks)})")
    if result["verified"]:
        print(f"  verify: {result['verified']} sampled step-0 staging pages match "
              "their packed frames")
    print(f"  issue lateness vs schedule: p50 {pct(stats['late_ms'], 50):.3f} ms, "
          f"p99 {pct(stats['late_ms'], 99):.3f} ms; drain-barrier wait p99 "
          f"{pct(stats['barrier_ms'], 99):.3f} ms")
    if timing.get("records"):
        cols_t = timing["columns"]
        rec_t = [dict(zip(cols_t, row)) for row in timing["records"]]
        phase = {k: np.array([r[k] for r in rec_t]) / 1e3 for k in
                 ("validation_ns", "copy_ns", "metadata_ns", "ack_ns")}
        total = np.array([r["done_ns"] - r["first_seen_ns"] for r in rec_t]) / 1e3
        print("  prefill writeback CTA per descriptor (us, mean): "
              + ", ".join(f"{k[:-3]} {v.mean():.1f}" for k, v in phase.items())
              + f", first_seen->done {total.mean():.1f} (n={len(rec_t)}, "
              f"dropped {timing.get('dropped')})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rank_dir")
    parser.add_argument("out_tsv")
    parser.add_argument("--prefill-device", type=int)
    parser.add_argument("--decode-device", type=int)
    parser.add_argument("--steps", type=int, default=0, help="0 = whole window")
    parser.add_argument("--pace", choices=("recorded", "none"), default="recorded")
    parser.add_argument("--copy-mode", type=int, default=6)
    parser.add_argument("--ctas", type=int, default=4)
    parser.add_argument("--frame-stride", type=int, default=21 * SLOT_BYTES,
                        help="prefill packed frame stride (bytes per block)")
    parser.add_argument("--no-writeback", action="store_true")
    parser.add_argument("--verify", action="store_true",
                        help="byte-check sampled step-0 pages (adds syncs)")
    parser.add_argument("--wb-timing", action="store_true",
                        help="record prefill writeback CTA phases; this swaps "
                        "in the engine's timing build, so it is not the "
                        "production kernel")
    parser.add_argument("--start-at", type=float, default=0.0,
                        help="wall-clock epoch to start at (multi-rank runs)")
    args = parser.parse_args()
    rank = json.load(open(os.path.join(args.rank_dir, "meta.json")))["rank"]
    if args.prefill_device is None:
        args.prefill_device = rank
    if args.decode_device is None:
        args.decode_device = rank + 4
    replay = Replay(args)
    result = replay.run()
    write_outputs(result, replay, args.out_tsv)


if __name__ == "__main__":
    main()
