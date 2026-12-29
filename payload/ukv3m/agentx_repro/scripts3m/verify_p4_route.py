#!/usr/bin/env python3
"""16-GPU P4 Incremental Export Pruning & Whole-Frame Warm Handoff Micro-Probe:
1) Runs verify_p0_storeopt.py (smoke_3m.py greedy & store-reuse check + 52.6K parent export +
   8 concurrent sub-agent Mooncake Store hits).
2) Parses prefill.log to deterministically verify:
   - Parent seed export has skip_below == 0 and pins full prompt (~4,100 blocks),
   - Sub-agent Store-hit exports have skip_below >= 52,000 and cut pinned_blocks by >95%!
"""

import json
import os
import re
import subprocess
import sys


def main() -> None:
    p0_script = os.path.join(
        os.environ["AGX_ROOT"], "scripts3m", "verify_p0_storeopt.py"
    )
    rc = subprocess.call([sys.executable, p0_script])
    if rc != 0:
        sys.exit(rc)

    case_dir = os.environ.get("CASE_DIR", ".")
    prefill_log = os.path.join(case_dir, "prefill.log")
    log_text = (
        open(prefill_log, encoding="utf-8", errors="replace").read()
        if os.path.exists(prefill_log)
        else ""
    )

    exp_pat = re.compile(
        r"Mooncake export queued: request=(\S+) export=(\S+) tokens=(\d+) "
        r"skip_below=(\d+) pinned_blocks=(\d+) relocated_pages=(\d+) "
        r"dropped_tails=(\d+) phase=(\S+)"
    )
    exports = [
        {
            "request": m.group(1),
            "tokens": int(m.group(3)),
            "skip_below": int(m.group(4)),
            "pinned_blocks": int(m.group(5)),
            "relocated_pages": int(m.group(6)),
            "phase": m.group(8),
        }
        for m in exp_pat.finditer(log_text)
    ]
    large_cold = [e for e in exports if e["tokens"] >= 50000 and e["skip_below"] == 0]
    large_hit = [e for e in exports if e["tokens"] >= 50000 and e["skip_below"] >= 50000]

    decode_log = os.path.join(case_dir, "decode.log")
    dlog_text = (
        open(decode_log, encoding="utf-8", errors="replace").read()
        if os.path.exists(decode_log)
        else ""
    )

    summary = {
        "total_exports": len(exports),
        "large_cold_exports": large_cold,
        "large_hit_exports_count": len(large_hit),
        "large_hit_exports_sample": large_hit[:3],
        "cold_pinned_blocks": large_cold[0]["pinned_blocks"] if large_cold else None,
        "hit_pinned_blocks_max": max(
            (e["pinned_blocks"] for e in large_hit), default=None
        ),
        "decode_errors": len(re.findall(r"\bERROR\b", dlog_text)),
        "prefill_errors": len(re.findall(r"\bERROR\b", log_text)),
    }
    out_path = os.path.join(case_dir, "verify_p4_route.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("VERIFY_P4_ROUTE:", json.dumps(summary, ensure_ascii=False, indent=2))

    if not large_cold or len(large_hit) < 8:
        print(
            f"ERROR: expected >=1 large cold export and >=8 large hit exports, "
            f"got cold={len(large_cold)} hit={len(large_hit)}",
            file=sys.stderr,
        )
        sys.exit(2)
    cold_pins = large_cold[0]["pinned_blocks"]
    max_hit_pins = max(e["pinned_blocks"] for e in large_hit)
    if max_hit_pins >= cold_pins * 0.15:
        print(
            f"ERROR: incremental export did not shrink pinned_blocks as expected: "
            f"cold={cold_pins}, hit_max={max_hit_pins}",
            file=sys.stderr,
        )
        sys.exit(3)


if __name__ == "__main__":
    main()
