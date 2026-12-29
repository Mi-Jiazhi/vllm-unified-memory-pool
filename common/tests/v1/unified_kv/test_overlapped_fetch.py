# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Tests for the overlapped fire/wait fetch driver.

The point of step 10 is that the transfer overlaps compute. A test that only
checks "it ran" would pass just as well on the serial path, so the timing test
below measures a stand-in transfer against concurrent compute and asserts the
elapsed time is closer to the max of the two than to their sum.
"""

import pytest
import torch

from vllm.v1.unified_kv.overlapped_fetch import (
    FETCH_OK,
    FETCH_OVERFLOW,
    FETCH_TIMEOUT,
    FetchOutcome,
    OverlappedFetcher,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


class _FakeExt:
    """Records call order and the stream each call was issued on."""

    def __init__(self, *, miss_count: int = 4, sleep_cycles: int = 0):
        self.calls: list[tuple[str, int]] = []
        self._miss = miss_count
        self._sleep_cycles = sleep_cycles
        self._host_ptr: int | None = None

    def fetch_status_bytes(self) -> int:
        return 64

    def launch_fire(self, request_tag: int, stream: int) -> None:
        self.calls.append(("fire", stream))
        if self._sleep_cycles:
            # Stand in for the producer-side transfer: real device work on the
            # stream this was issued on, so concurrency is observable.
            torch.cuda._sleep(self._sleep_cycles)

    def launch_wait(self, request_tag: int, timeout_iters: int, stream: int) -> None:
        self.calls.append(("wait", stream))

    def copy_fetch_status_async(self, host_ptr: int, stream: int) -> None:
        self.calls.append(("status", stream))
        self._host_ptr = host_ptr

    def write_status(self, buf: torch.Tensor, error_code: int = FETCH_OK) -> None:
        buf[:16].view(torch.int32).copy_(
            torch.tensor([error_code, 7, self._miss, 3], dtype=torch.int32)
        )


def test_fire_uses_side_stream_not_current():
    """A fire issued on the current stream would serialize behind compute."""
    ext = _FakeExt()
    f = OverlappedFetcher(ext, torch.device("cuda"))
    main = torch.cuda.current_stream()

    f.fire(request_tag=1)
    kinds = [c[0] for c in ext.calls]
    streams = {c[0]: c[1] for c in ext.calls}
    assert kinds == ["fire"]
    assert streams["fire"] == f.side_stream.cuda_stream
    assert streams["fire"] != main.cuda_stream


def test_join_queues_wait_then_status_on_side_stream():
    ext = _FakeExt()
    f = OverlappedFetcher(ext, torch.device("cuda"))
    f.fire(request_tag=1)
    f.join(request_tag=1)

    assert [c[0] for c in ext.calls] == ["fire", "wait", "status"]
    # Status copy must be queued behind wait on the same stream, else it could
    # sample the record before the poll resolves.
    assert {c[1] for c in ext.calls} == {f.side_stream.cuda_stream}


def test_join_rejects_mismatched_tag():
    """Unpaired fire/join would join on a stale transfer."""
    ext = _FakeExt()
    f = OverlappedFetcher(ext, torch.device("cuda"))
    f.fire(request_tag=1)
    with pytest.raises(RuntimeError, match="must be paired"):
        f.join(request_tag=2)


def test_no_host_sync_between_fire_and_join():
    """The overlap dies if anything drains the stream mid-layer."""
    ext = _FakeExt(sleep_cycles=20_000_000)
    f = OverlappedFetcher(ext, torch.device("cuda"))
    f.fire(request_tag=1)
    # If fire had synchronized, the side stream would already be idle here.
    assert not f.side_stream.query(), "fire must not synchronize the side stream"
    f.join(request_tag=1)


def test_poll_outcome_is_non_blocking_and_decodes_status():
    ext = _FakeExt(miss_count=9)
    f = OverlappedFetcher(ext, torch.device("cuda"))
    f.fire(request_tag=1)
    f.join(request_tag=1)
    # The fake never really writes the buffer on device, so emulate the copy.
    ext.write_status(f._status_host, error_code=FETCH_OK)
    torch.cuda.synchronize()

    outcome = f.poll_outcome()
    assert outcome is not None
    assert outcome.ok and outcome.miss_count == 9
    # Consumed: a second poll must not re-report the same fetch.
    assert f.poll_outcome() is None


def test_poll_outcome_returns_none_while_in_flight():
    ext = _FakeExt(sleep_cycles=60_000_000)
    f = OverlappedFetcher(ext, torch.device("cuda"))
    f.fire(request_tag=1)
    # Event not recorded yet -> nothing to report, and no synchronization.
    assert f.poll_outcome() is None
    f.join(request_tag=1)


@pytest.mark.parametrize(
    "code,match",
    [(FETCH_TIMEOUT, "TIMEOUT"), (FETCH_OVERFLOW, "OVERFLOW")],
)
def test_outcome_raises_with_diagnostics(code, match):
    outcome = FetchOutcome(
        error_code=code, last_completed_tag=3, miss_count=5, poll_iters=1
    )
    assert not outcome.ok
    with pytest.raises(RuntimeError, match=match):
        outcome.raise_for_error(request_tag=9)
    # A successful outcome must not raise.
    FetchOutcome(FETCH_OK, 9, 5, 1).raise_for_error(request_tag=9)


def _sleep_cycles_for(target_ms: float, main: torch.cuda.Stream) -> int:
    """Calibrate torch.cuda._sleep cycles to a wall-clock duration.

    The cycle count is not proportional to time on this device (measured: 6e6
    cycles -> 4.5 ms, 24e6 -> 13.4 ms), so hardcoding a count makes the timing
    test meaningless -- it was silently comparing ~6 ms of work against a 19 ms
    threshold and would have passed even when fully serialized.
    """
    probe = 20_000_000
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record(main)
    torch.cuda._sleep(probe)
    end.record(main)
    torch.cuda.synchronize()
    per_cycle_ms = start.elapsed_time(end) / probe
    return max(int(target_ms / per_cycle_ms), 1_000_000)


def test_transfer_actually_overlaps_compute():
    """Timing check: elapsed must approach max(fetch, compute), not the sum.

    Guarded by a negative control in the same test: the identical work issued
    serially on one stream must exceed the threshold, proving the assertion can
    actually detect a loss of overlap.
    """
    main = torch.cuda.current_stream()
    torch.cuda._sleep(1_000_000)
    torch.cuda.synchronize()

    target_ms = 15.0
    cycles = _sleep_cycles_for(target_ms, main)

    def timed(body) -> float:
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record(main)
        body()
        end.record(main)
        torch.cuda.synchronize()
        return start.elapsed_time(end)

    # Negative control: both halves on the main stream (the serial path).
    serial = timed(lambda: (torch.cuda._sleep(cycles), torch.cuda._sleep(cycles)))

    # Overlapped: fetch stand-in on the side stream, compute on main.
    ext = _FakeExt(sleep_cycles=cycles)
    f = OverlappedFetcher(ext, torch.device("cuda"))

    def overlapped():
        f.fire(request_tag=1)
        torch.cuda._sleep(cycles)
        f.join(request_tag=1)

    elapsed = timed(overlapped)

    # The control must be near the sum, otherwise the measurement is too noisy
    # to conclude anything.
    assert serial > target_ms * 1.5, (
        f"negative control did not serialize ({serial:.2f} ms for 2x"
        f"{target_ms:.0f} ms); timing test cannot discriminate"
    )
    assert elapsed < serial * 0.75, (
        f"fetch did not overlap compute: {elapsed:.2f} ms vs serial {serial:.2f} ms"
    )
