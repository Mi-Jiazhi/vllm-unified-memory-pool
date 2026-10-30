# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Merge per-GPU benchmark_moe.py --tune outputs into one config per shape.

usage: merge_tuned_moe.py OUT_DIR PART_DIR [PART_DIR ...]
"""

import collections
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
merged: dict[str, dict] = collections.defaultdict(dict)
for part in sys.argv[2:]:
    for f in Path(part).glob("E=*.json"):
        merged[f.name].update(json.loads(f.read_text()))
for name, cfg in merged.items():
    meta = {k: v for k, v in cfg.items() if not k.isdigit()}
    ordered = meta | {k: cfg[k] for k in sorted(filter(str.isdigit, cfg), key=int)}
    (out / name).write_text(json.dumps(ordered, indent=4) + "\n")
    print(name, list(ordered))
