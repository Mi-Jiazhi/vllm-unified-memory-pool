"""Time the producer-side restore prepare on one GPU with DSV4 C4A geometry.

usage: bench_restore_prepare.py [pages_per_layer] [producer_frac] [decode_frac]

Builds a fake producer worker over a real packed CUDA allocation (21 C4A
layers, 8640-byte slots in 216000-byte frames), a restore plan with the given
fractions of displaced pages, and runs ``NixlArchiveWorker._prepare`` exactly
as the engine does. Checks the homes end up holding their pages.
"""

import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.nixl import archive_worker as aw
from vllm.v1.unified_kv.archive import ArchivePage, ArchivePlan
from vllm.v1.unified_kv.pool_accounting import UKV_ROW_OWNED_BY_DECODE

PAGES = int(sys.argv[1]) if len(sys.argv) > 1 else 679
PRODUCER_FRAC = float(sys.argv[2]) if len(sys.argv) > 2 else 0.2
DECODE_FRAC = float(sys.argv[3]) if len(sys.argv) > 3 else 0.22
LAYERS = [f"model.layers.{i}.attn" for i in range(21)]
SLOT, FRAME, NUM_BLOCKS = 8640, 216000, 8192

rng = np.random.default_rng(0)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
storage = torch.zeros(NUM_BLOCKS * FRAME, dtype=torch.uint8, device=DEVICE)
regions, caches = {}, {}
for ordinal, layer in enumerate(LAYERS):
    offset = 1728 * 20 + ordinal * SLOT
    caches[layer] = storage.as_strided((NUM_BLOCKS, SLOT), (FRAME, 1), offset)
    regions[layer] = SimpleNamespace(
        layer_name=layer,
        region_ordinal=0,
        payload_bytes=SLOT,
        slot_bytes=SLOT,
        frame_stride_bytes=FRAME,
        layer_offset_bytes=offset,
        num_blocks=NUM_BLOCKS,
    )

homes_np = rng.choice(np.arange(1, NUM_BLOCKS), size=PAGES, replace=False)
homes = {layer: tuple(int(b) for b in homes_np) for layer in LAYERS}
rows, pages, targets = {}, [], []
expected = {}
for layer in LAYERS:
    order = rng.permutation(PAGES)
    n_prod = int(PAGES * PRODUCER_FRAC) // 2 * 2
    n_dec = int(PAGES * DECODE_FRAC)
    row = list(homes[layer])
    # Producer-displaced pages: pairwise swaps of homes within the layer.
    for a, b in zip(order[:n_prod:2], order[1:n_prod:2]):
        row[a], row[b] = homes[layer][b], homes[layer][a]
    for page in order[:n_prod]:
        pages.append(ArchivePage(layer, int(page), "producer", row[page]))
    for page in order[n_prod : n_prod + n_dec]:
        row[page] = UKV_ROW_OWNED_BY_DECODE
        pages.append(ArchivePage(layer, int(page), "decode", 7))
    rows[layer] = row
    for page in order[: n_prod + n_dec]:
        targets.append(
            {"layer_name": layer, "logical_page": int(page), "block_id": homes[layer][page]}
        )
    # Fill each page's current location with its logical page number.
    for page, block in enumerate(row):
        if block > 0:
            caches[layer][block].fill_(page % 251)
    expected[layer] = [p % 251 for p in range(PAGES)]

plan = ArchivePlan(
    archive_id="bench",
    producer_request_id="prefill",
    consumer_request_id="decode",
    prefill_request_id=7,
    request_generation=1,
    consumer_generation=1,
    handoff_epoch=1,
    producer_engine_id="p",
    consumer_engine_id="d",
    tp_size=1,
    tp_rank=0,
    num_tokens=PAGES * 64,
    num_prompt_tokens=PAGES * 64,
    token_ids=(),
    block_hashes=(),
    hash_block_size=1,
    hash_fingerprint="restore",
    pages=tuple(pages),
    kind="restore",
)
worker = SimpleNamespace(
    engine_id="p",
    tp_rank=0,
    world_size=1,
    device_kv_caches=caches,
    local_packed_layer_regions=regions,
    _remote_agents={"d": {0: "d"}},
    _peer_fetch_negotiator=SimpleNamespace(
        request_rows=lambda _: {layer: list(row) for layer, row in rows.items()}
    ),
)
archive = aw.NixlArchiveWorker.__new__(aw.NixlArchiveWorker)
archive.worker = worker
n_prod = sum(p.source == "producer" for p in pages)
n_dec = sum(p.source == "decode" for p in pages)
print(f"pages/layer={PAGES} producer={n_prod} decode={n_dec} total={len(pages)}")
if __name__ == "__main__":
    for trial in range(3):
        txn = aw._Transfer(plan, "producer")
        torch.cuda.synchronize()
        start = time.perf_counter()
        archive._prepare(txn, {0: targets}, homes)
        enqueued = time.perf_counter()
        torch.cuda.synchronize()
        done = time.perf_counter()
        print(
            f"trial {trial}: cpu={1e3 * (enqueued - start):.1f} ms "
            f"gpu_done={1e3 * (done - start):.1f} ms"
        )
        if trial == 0:
            bad = 0
            for page in pages:
                if page.source != "producer":
                    continue
                block = homes[page.layer_name][page.logical_page]
                value = caches[page.layer_name][block]
                want = page.logical_page % 251
                bad += int(not bool((value == want).all()))
            print("producer pages not at home after restore:", bad)
            # Re-run from the displaced layout each trial.
        for layer in LAYERS:
            for page, block in enumerate(rows[layer]):
                if block > 0:
                    caches[layer][block].fill_(page % 251)
