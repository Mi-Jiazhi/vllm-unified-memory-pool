"""Time the producer scheduler's restore hop for four 44K-scale rank plans.

usage: bench_restore_scheduler.py   (reuses bench_restore_prepare's plan)

Covers what happens between the workers' offer events and the prepare
command: decoding each rank's wire plan, ``_prepare_restore``, and pickling
the command the way the executor broadcasts it.
"""

import os
import pickle
import runpy
import sys
import time
from dataclasses import replace
from types import SimpleNamespace

here = os.path.dirname(os.path.abspath(__file__))
sys.argv = [sys.argv[0]]
env = runpy.run_path(os.path.join(here, "bench_restore_prepare.py"))
plan, homes, LAYERS = env["plan"], env["homes"], env["LAYERS"]
ArchivePlan = env["ArchivePlan"]

from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (  # noqa: E402
    archive_scheduler as asch,
)

ranks = 4
plans = {rank: replace(plan, tp_rank=rank, tp_size=ranks) for rank in range(ranks)}
wires = {rank: p.to_wire() for rank, p in plans.items()}
blobs = {rank: pickle.dumps(w) for rank, w in wires.items()}

group_of = {layer: 1 + index for index, layer in enumerate(LAYERS)}
rows = [[]] + [
    [SimpleNamespace(block_id=b, is_null=False) for b in homes[layer]]
    for layer in LAYERS
]
controller = asch.NixlArchiveScheduler.__new__(asch.NixlArchiveScheduler)
controller.cfg = SimpleNamespace(producer_apc=True)
controller._restore_enabled = True
controller._commands = []
controller.owner = SimpleNamespace(engine_id="p")
controller._manager = SimpleNamespace(
    enable_caching=True, get_blocks=lambda request_id: SimpleNamespace(blocks=rows)
)
controller._restore_original = lambda p: (
    SimpleNamespace(request_id="prefill", num_prompt_tokens=p.num_prompt_tokens),
    None,
)
controller._restore_groups = lambda handoff: {
    layer: (group_of[layer], 64) for layer in LAYERS
}
controller._log = lambda *args, **kwargs: None


def timed(label, fn, repeat=3):
    best = float("inf")
    for _ in range(repeat):
        start = time.perf_counter()
        result = fn()
        best = min(best, time.perf_counter() - start)
    print(f"{label:<44} {1e3 * best:8.2f} ms")
    return result


timed("unpickle 4 worker offer events", lambda: [pickle.loads(b) for b in blobs.values()])
timed("from_wire x4 (scheduler _receive)", lambda: [ArchivePlan.from_wire(w) for w in wires.values()])


def prepare():
    controller._commands = []
    txn = asch._Transaction("a", "prefill", True, 0.0, kind="restore")
    txn.plans, txn.wires = dict(plans), dict(wires)
    controller._prepare_restore(txn)
    return controller._commands[-1]


command = timed("_prepare_restore", prepare)
blob = timed("pickle prepare command", lambda: pickle.dumps(command, protocol=5))
print(f"{'  command bytes':<44} {len(blob):8d}")
timed("unpickle prepare command (each worker)", lambda: pickle.loads(blob))
