# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Print per-batch metrics and rank0 step composition for sweep runs.

usage: summarize.py MODEL RUN_DIR [RUN_DIR ...]
"""

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from build_html import breakdown  # noqa: E402

model = sys.argv[1]
for run in map(Path, sys.argv[2:]):
    print(f"== {run.name}")
    for bs_dir in sorted(
        run.glob("bs*"), key=lambda p: (p.name == "bspeak", len(p.name), p.name)
    ):
        res = bs_dir / "result.json"
        m = json.loads(res.read_text()) if res.exists() else {}
        traces = sorted(bs_dir.glob("*tp0*.pt.trace.json.gz"))
        line = (
            f"{bs_dir.name:8s} run={m.get('running_at_profile', '?'):>5} "
            f"itl={m.get('itl_ms', 0):6.2f} tput={m.get('gen_tok_per_s', 0):7.0f} "
            f"kv={m.get('kv_usage_at_profile', 0) * 100:5.1f}% "
        )
        if traces and m:
            bd = breakdown(traces[0], model)
            spans = [s["span"] for s in bd["steps"]]
            s = bd["steps"][bd["timeline_step"]]
            top = sorted(s["cats"].items(), key=lambda x: -x[1])
            line += (
                f"step={statistics.median(spans) / 1000:6.2f} "
                f"busy={s['busy'] / s['span'] * 100:5.1f}% "
                f"host={s['idle_host'] / 1000:5.2f} "
                f"side={s['side_busy'] / 1000:5.2f} | "
                + " ".join(f"{c[:10]}={v / 1000:.2f}" for c, v in top[:8])
            )
        print(line)
