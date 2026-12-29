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
        else:
            trace.mark(name)

    out = capsys.readouterr().out
    # Turnarounds (disp minus the previous iteration's wait): 18, 24, 12 ms.
    assert "turnaround p50=18.000 p90=24.000 p99=24.000 max=24.000(n=3)" in out
    all_part, counts, slow, slow_counts = out.split(" | ")[1:5]
    assert "loop>input=2.500 " in all_part
    assert slow.startswith("slow loop>input=7.000 ")
    assert counts == "counts adds=0.500"
    assert slow_counts.strip() == "slow counts adds=2.000"
