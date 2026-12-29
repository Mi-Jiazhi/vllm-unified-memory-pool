"""Usage: stage_busy.py NAME=RUN_DIR [...]: per PP stage (rank-0 worker), token steps in the
AIPerf window: execute_model time, GPU span, sample_tokens time, and gaps between steps."""
import glob
import sys

sys.path.insert(0, "/dockerdata/ukv3m/agentx_repro/diag_why")
sys.path.insert(0, "/dockerdata/agentx_repro/diag_why")
from analyze_probe import _jsonl  # noqa: E402
from load_idle import fmt, window  # noqa: E402

for arg in sys.argv[1:]:
    name, root = arg.split("=", 1)
    T0, T1 = window(root)
    print(f"== {name} window {T1 - T0:.0f} s")
    for host, lab in (("diag", "stage 0 (A)"), ("diag_b", "stage 1 (B)")):
        rows = sorted((r for r in _jsonl(sorted(glob.glob(f"{root}/{host}/exec_*.jsonl"))[0])
                       if r["tok"] > 0), key=lambda r: r["t"])
        win = [r for r in rows if T0 <= r["t"] <= T1]
        gaps = [max(0.0, b["t"] - (a["t"] + a["cpu_s"] + (a.get("samp_s") or 0)))
                for a, b in zip(rows, rows[1:]) if T0 <= b["t"] <= T1]
        print(f"  {lab}: token steps {len(win)}, exec {sum(r['cpu_s'] for r in win):.0f} s, "
              f"GPU span {sum((r.get('gpu_ms') or 0) for r in win) / 1e3:.0f} s, "
              f"exec - GPU {sum(r['cpu_s'] - (r.get('gpu_ms') or 0) / 1e3 for r in win):.0f} s, "
              f"sample_tokens {sum((r.get('samp_s') or 0) for r in win):.1f} s, "
              f"pp_wait {sum((r.get('pp_wait_s') or 0) for r in win):.1f} s, idle gaps {sum(gaps):.0f} s")
        print(f"    sample_tokens per step {fmt([(r.get('samp_s') or 0) for r in win], 3)}")
