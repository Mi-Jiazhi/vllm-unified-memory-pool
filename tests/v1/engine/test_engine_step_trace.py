# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from vllm.v1.engine import engine_step_trace

MARKS = ["input", "sched", "disp", "postdisp", "wait", "update", "flush", "out"]


def _iteration(start_ms: float, input_ms: float) -> list[tuple[str, float]]:
    """One busy-loop iteration: begin, then MARKS 1 ms apart after the input."""
    times = [start_ms, start_ms + input_ms]
    times += [times[-1] + 1 + i for i in range(len(MARKS) - 1)]
    return list(zip(["begin"] + MARKS, times))


def test_turnaround_quantiles_and_slow_iterations(monkeypatch, capsys):
    monkeypatch.setattr(engine_step_trace, "_WINDOW", 4)
    trace = engine_step_trace._Trace()
    events = []
    for start, input_ms in ((0, 1), (20, 1), (40, 7), (60, 1), (80, 1)):
        events += _iteration(start, input_ms)
    clock = iter(int(t * 1e6) for _, t in events)
    monkeypatch.setattr(engine_step_trace.time, "perf_counter_ns", lambda: next(clock))

    for name, _ in events:
        if name == "begin":
            trace.begin_iteration()
            if len(trace.iters) == 2:
                trace.count("adds", 2)
                trace.add("w.alloc", 4_000_000)
                trace.add("w.alloc", 6_000_000)
        else:
            trace.mark(name)

    out = capsys.readouterr().out
    # Turnarounds (disp minus the previous iteration's wait): 18, 24, 12 ms.
    assert "turnaround p50=18.000 p90=24.000 p99=24.000 max=24.000(n=3)" in out
    parts = out.strip().split(" | ")
    all_part, counts, slow, slow_counts, worst, worst_counts = parts[1:7]
    assert "loop>input=2.500 " in all_part
    assert "[w.alloc]=10.000(x0.25)" in all_part
    assert counts == "counts adds=0.500 n.w.alloc=0.500"
    assert slow.startswith("slow loop>input=7.000 ")
    assert "[w.alloc]=10.000" in slow
    assert slow_counts == "slow counts adds=2.000 n.w.alloc=2.000"
    assert worst.startswith("worst loop>input=7.000 ")
    assert worst_counts == "worst counts adds=2.000 n.w.alloc=2.000"


def test_span_is_inert_when_disabled(monkeypatch):
    monkeypatch.setattr(engine_step_trace, "ENABLED", False)
    with engine_step_trace.span("w.alloc"):
        pass
    assert engine_step_trace._trace.spans == {}
