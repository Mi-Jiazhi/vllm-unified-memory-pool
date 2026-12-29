"""Call tree under one EngineCore main-thread phase from a py-spy raw dump.

Usage: pyspy_tree.py PYSPY_RAW PHASE_FUNC [DEPTH] [MIN_PCT]
PHASE_FUNC is a function name such as "schedule" or "update_from_output" in
vllm/v1/core/sched/scheduler.py. Prints, below every frame of that function,
the inclusive share of main-thread samples per call path down to DEPTH
frames (diag sitecustomize wrappers are skipped), keeping paths >= MIN_PCT
of the phase.
"""

import collections
import re
import sys

raw, phase = sys.argv[1], sys.argv[2]
depth = int(sys.argv[3]) if len(sys.argv) > 3 else 4
min_pct = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0


def short(frame):
    m = re.match(r"(\S+) \((.*?):(\d+)\)", frame)
    if not m:
        return frame
    func, path = m.group(1), m.group(2)
    path = re.sub(r"^.*?/vllm/", "vllm/", path)
    path = re.sub(r"^.*/site-packages/", "", path)
    return f"{func} [{path.split('/')[-1]}]"


main_total = 0
phase_total = 0
tree = collections.Counter()
for line in open(raw, errors="replace"):
    stack, _, count = line.rstrip("\n").rpartition(" ")
    try:
        n = int(count)
    except ValueError:
        continue
    frames = stack.split(";")
    if not frames or "MainThread" not in frames[0]:
        continue
    main_total += n
    idx = next(
        (
            i
            for i, f in enumerate(frames)
            if f.startswith(f"{phase} ") and "sched/scheduler.py" in f
        ),
        None,
    )
    if idx is None:
        continue
    phase_total += n
    below = [short(f) for f in frames[idx + 1 :] if "sitecustomize" not in f]
    for d in range(1, min(depth, len(below)) + 1):
        tree[tuple(below[:d])] += n
    if not below:
        tree[("(self)",)] += n

print(f"{phase}(): {phase_total} of {main_total} main-thread samples "
      f"({100 * phase_total / max(1, main_total):.1f}%)")


def show(prefix):
    kids = sorted(
        (k for k in tree if len(k) == len(prefix) + 1 and k[: len(prefix)] == prefix),
        key=lambda k: -tree[k],
    )
    for k in kids:
        pct = 100 * tree[k] / max(1, phase_total)
        if pct < min_pct:
            continue
        print(f"{'  ' * len(prefix)}{pct:5.1f}%  {k[-1]}")
        show(k)


show(())
