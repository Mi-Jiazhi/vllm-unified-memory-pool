# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""In-kernel timing of ukv_wait_completion_in_graph_kernel (UKV_WAIT_KERNEL_TIMING).

A fake FetchControl/FetchRequest pair stands in for the producer: the test
releases ``completion_seq`` after a known host delay and checks the recorded
spin duration against that delay and against CUDA events bracketing the
launch on the same stream.
"""

import ctypes
import statistics
import time

import numpy as np
import pytest
import torch

ext = pytest.importorskip("unified_kv_peer_fetch")
if not hasattr(ext, "wait_timing_layout"):
    pytest.skip("peer-fetch build has no wait timing ring", allow_module_level=True)
if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)

from vllm.v1.unified_kv.wait_timing import RECORD_DTYPE, WaitTiming  # noqa: E402

# struct FetchRequest: four uint32, prefill_request_ids[UKV_MAX_BATCH_REQUESTS]
# (uint64), then request_page_offsets.
_PAGE_OFFSETS = 16 + 8 * int(ext.max_batch_requests())


_CUDART = ctypes.CDLL("libcudart.so")


class _Fake:
    """Device FetchControl/FetchRequest the test drives in place of a producer.

    Stores into the control block are async DMAs from pre-pinned words on a
    non-blocking stream: a kernel launch or a legacy-stream copy could queue
    behind the spin under test (see _FakeControlBlock in test_worker_lru_cpp).
    """

    def __init__(self, device):
        self.control = torch.zeros(32, dtype=torch.int32, device=device)
        self.request = torch.zeros(
            int(ext.request_bytes()) // 4, dtype=torch.int32, device=device
        )
        self.side = torch.cuda.Stream(device)
        self._words = torch.zeros(8, dtype=torch.int32).pin_memory()
        self._store(16, 0, slot=7)  # warm the DMA path on an unused word
        self.side.synchronize()

    def _store(self, word, value, slot):
        self._words[slot] = int(value)
        status = _CUDART.cudaMemcpyAsync(
            ctypes.c_void_p(int(self.control.data_ptr()) + 4 * word),
            ctypes.c_void_p(int(self._words.data_ptr()) + 4 * slot),
            ctypes.c_size_t(4),
            ctypes.c_int(1),  # cudaMemcpyHostToDevice
            ctypes.c_void_p(self.side.cuda_stream),
        )
        assert status == 0

    def describe(self, fetch_seq, layer_index, miss_pages):
        self.side.synchronize()
        words = self.request
        words[0] = fetch_seq
        words[1] = layer_index
        words[2] = 1  # request_count
        words[_PAGE_OFFSETS // 4 + 1] = miss_pages
        torch.accelerator.synchronize()

    def release(self, fetch_seq):
        self._store(1, fetch_seq, slot=0)  # completion_seq

    def fault(self, code):
        self._store(2, code, slot=1)  # fault_code

    def launch(self, timeout_iters=0):
        ext.wait_completion_stream(
            int(self.control.data_ptr()), int(self.request.data_ptr()), timeout_iters
        )


@pytest.fixture(scope="module")
def timing():
    device = torch.accelerator.current_device_index()
    return WaitTiming(ext, device), device


def _durations_us(records):
    return (records["end_ns"] - records["start_ns"]).astype(np.float64) / 1e3


def test_record_layout():
    capacity, record_bytes = ext.wait_timing_layout()
    assert record_bytes == RECORD_DTYPE.itemsize == 48
    assert capacity == 1 << 18


def test_pass_through_and_resolution(timing):
    wt, device = timing
    fake = _Fake(device)
    fake.describe(fetch_seq=0, layer_index=3, miss_pages=11)
    begin = wt.cursor()
    for _ in range(2000):
        fake.launch()
    torch.accelerator.synchronize()
    records, lost = wt.read(begin, wt.cursor())
    assert lost == 0 and records.size == 2000
    assert (records["outcome"] == 0).all()
    assert (records["layer_index"] == 3).all() and (records["miss_pages"] == 11).all()
    us = _durations_us(records)
    ns, counts = np.unique(records["end_ns"] - records["start_ns"], return_counts=True)
    stamps = np.unique(np.concatenate([records["start_ns"], records["end_ns"]]))
    cycles_ns = records["cycles"] / 1.98
    print(
        f"\npass-through: globaltimer durations (ns: count) "
        f"{dict(zip(ns.tolist(), counts.tolist()))}; distinct stamp step "
        f"{np.unique(np.diff(stamps))[:4].tolist()} ns; clock64 duration at "
        f"1.98 GHz mean {cycles_ns.mean():.0f} ns p50 {np.median(cycles_ns):.0f} ns"
    )
    assert us.max() < 20


@pytest.mark.parametrize("delay_ms", [0.5, 2.0, 10.0, 50.0])
def test_delayed_release_matches_delay_and_events(timing, delay_ms):
    wt, device = timing
    fake = _Fake(device)
    rows = []
    for rep in range(5):
        seq = 100 + rep
        fake.describe(fetch_seq=seq, layer_index=7, miss_pages=1234)
        begin = wt.cursor()
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        fake.launch()
        end.record()
        time.sleep(delay_ms / 1e3)
        fake.release(seq)
        end.synchronize()
        records, lost = wt.read(begin, wt.cursor())
        assert lost == 0 and records.size == 1
        record = records[0]
        assert record["outcome"] == 0 and record["fetch_seq"] == seq
        assert record["layer_index"] == 7 and record["miss_pages"] == 1234
        kernel_us = float(_durations_us(records)[0])
        event_us = start.elapsed_time(end) * 1e3
        ghz = record["cycles"] / (record["end_ns"] - record["start_ns"])
        rows.append((kernel_us, event_us, ghz))
    kernel = [r[0] for r in rows]
    gaps = [r[1] - r[0] for r in rows]
    print(
        f"\ndelay {delay_ms} ms: kernel us {[round(k, 1) for k in kernel]}, "
        f"event-kernel gap us {[round(g, 1) for g in gaps]}, "
        f"cycles/ns {statistics.fmean(r[2] for r in rows):.3f}"
    )
    for kernel_us, event_us, _ in rows:
        # Spin = host delay minus launch lead time plus release DMA latency;
        # sleep() overshoot and host scheduling widen the upper side.
        assert -100 < kernel_us - delay_ms * 1e3 < 300 + 0.03 * delay_ms * 1e3
        # The events bracket the kernel; the gap is launch/teardown plus a
        # ~0.05% rate difference between the event clock and %globaltimer.
        assert 0 <= event_us - kernel_us < 30 + 1e-3 * kernel_us


def test_graph_captured_before_enable_records_on_replay(timing):
    wt, device = timing
    fake = _Fake(device)
    fake.describe(fetch_seq=0, layer_index=5, miss_pages=0)
    ext.wait_timing_set_enabled(device, False)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream(device)
    with torch.cuda.stream(stream):
        fake.launch()  # warm-up outside capture
        stream.synchronize()
        with torch.cuda.graph(graph, stream=stream):
            fake.launch()
    torch.accelerator.synchronize()
    before = wt.cursor()
    for _ in range(10):
        graph.replay()
    torch.accelerator.synchronize()
    assert wt.cursor() == before, "disabled ring must not record"

    ext.wait_timing_set_enabled(device, True)
    fake.describe(fetch_seq=42, layer_index=5, miss_pages=9)
    begin = wt.cursor()
    graph.replay()
    time.sleep(0.005)
    fake.release(42)
    torch.accelerator.synchronize()
    records, lost = wt.read(begin, wt.cursor())
    assert lost == 0 and records.size == 1
    assert records[0]["fetch_seq"] == 42 and records[0]["miss_pages"] == 9
    us = float(_durations_us(records)[0])
    print(f"\ngraph replay after enable: spin {us:.1f} us for a 5 ms release")
    assert -100 < us - 5000 < 450


def test_fault_and_timeout_outcomes(timing):
    wt, device = timing
    fake = _Fake(device)
    fake.describe(fetch_seq=9, layer_index=1, miss_pages=0)
    begin = wt.cursor()
    fake.launch(timeout_iters=1000)
    torch.accelerator.synchronize()
    records, _ = wt.read(begin, wt.cursor())
    assert records.size == 1 and records[0]["outcome"] == 2
    assert int(fake.control[2].item()) != 0  # fault raised by the timeout

    fake = _Fake(device)
    fake.describe(fetch_seq=9, layer_index=1, miss_pages=0)
    fake.fault(4)
    torch.accelerator.synchronize()
    begin = wt.cursor()
    fake.launch()
    torch.accelerator.synchronize()
    records, _ = wt.read(begin, wt.cursor())
    assert records.size == 1 and records[0]["outcome"] == 1
