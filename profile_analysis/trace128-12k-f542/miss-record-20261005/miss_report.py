# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-step, per-CSA-layer miss rates and replay export from a miss record.

usage: miss_report.py RECORD_DIR OUT_DIR

For every rank under RECORD_DIR writes OUT_DIR/miss_rate_rank<r>.tsv and
OUT_DIR/replay_rank<r>.npz, prints a summary, checks that the token-level
record (top-k + remote flags) reproduces the planner's page lists, and
compares every rank against rank 0.

Miss rates:
  token: selected top-k entries whose page is not resident / valid entries
  page:  distinct non-resident pages / distinct selected pages, per request
         (what the peer fetch actually copies)
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from miss_record_io import SWAP_STATUS, load_rank  # noqa: E402

# One CSA storage page: 16 compressed tokens x 584 bytes (persistent cache
# shape [blocks, 16, 584]); the peer fetch and the writeback copy whole pages.
PAGE_BYTES = 16 * 584

COLUMNS = (
    "step", "layer", "layer_id", "requests", "sel_entries", "miss_entries",
    "token_miss_rate", "sel_pages", "miss_pages", "page_miss_rate",
    "plan_victims", "fallback_pages", *(f"swap_{s}" for s in SWAP_STATUS),
)


def _distinct_sorted(pages: np.ndarray) -> list[np.ndarray]:
    """Per row, the sorted distinct non-negative entries."""
    out = []
    for row in np.sort(pages, axis=1):
        row = row[row >= 0]
        if row.size:
            keep = np.ones(row.size, dtype=bool)
            keep[1:] = row[1:] != row[:-1]
            row = row[keep]
        out.append(row.astype(np.int32))
    return out


def _layer_id(name: str) -> int:
    return int(name.split("layers.")[1].split(".")[0])


def analyze_rank(rank_dir: str, out_dir: str) -> dict:
    rec = load_rank(rank_dir)
    rank = rec.meta["rank"]
    block = rec.meta["storage_block_size"]
    layers = rec.layers
    steps = rec.steps
    max_rows = rec.meta["max_rows"]
    num_steps, num_layers = len(steps), len(layers)

    # Per-step request lists are padded to the CUDA-graph batch with None.
    request_ids = sorted(
        {rid for st in steps for rid in st["request_ids"][: st["rows"]]}
    )
    req_index = {rid: i for i, rid in enumerate(request_ids)}
    row_request = np.full((num_steps, max_rows), -1, dtype=np.int32)
    row_seq_len = np.full((num_steps, max_rows), -1, dtype=np.int64)
    for s, st in enumerate(steps):
        rows = st["rows"]
        row_request[s, :rows] = [req_index[r] for r in st["request_ids"][:rows]]
        if st["seq_lens"]:
            row_seq_len[s, :rows] = st["seq_lens"][:rows]

    shape = (num_steps, num_layers, max_rows + 1)
    csr = {name: (np.zeros(shape, dtype=np.int64), []) for name in
           ("fetch", "sel", "miss_tok")}
    sizes = {name: 0 for name in csr}
    swaps = []
    wb_meta = np.full((num_steps, num_layers, 5), -1, dtype=np.int64)
    init_rows, init_index, init_size = [], [], 0

    def push(name, s, l, lists):
        offsets, chunks = csr[name]
        counts = np.zeros(max_rows, dtype=np.int64)
        for r, values in enumerate(lists):
            counts[r] = len(values)
            chunks.append(np.asarray(values, dtype=np.int32))
        offsets[s, l] = sizes[name] + np.concatenate(([0], np.cumsum(counts)))
        sizes[name] = int(offsets[s, l, -1])

    table, mismatched, missing = [], 0, 0
    for s, st in enumerate(steps):
        rows = st["rows"]
        assert st["num_tokens"] == rows, "truncated step; raise MAX_ROWS"
        for l, layer in enumerate(layers):
            if st["layer_t_ns"][l] is None:
                continue
            topk = np.asarray(rec.topk[s, l, :rows])
            remote = np.asarray(rec.remote[s, l, :rows]).astype(bool)
            valid = topk >= 0
            miss_mask = remote & valid
            pages = np.where(valid, topk // block, -1)
            sel_lists = _distinct_sorted(pages)
            miss_lists = _distinct_sorted(np.where(miss_mask, pages, -1))
            push("miss_tok", s, l, [t[m] for t, m in zip(topk, miss_mask)])

            plan = rec.plans.get((s, layer))
            plan_victims = fallback = 0
            if plan is None:
                missing += 1 if rec.plans else 0
            else:
                by_row = {e.ordinal: e for e in plan.entries}
                for r in range(rows):
                    e = by_row.get(r)
                    if (e is None or e.request_id != st["request_ids"][r]
                            or not np.array_equal(e.selected, sel_lists[r])
                            or not np.array_equal(e.miss, miss_lists[r])):
                        mismatched += 1
                for e in plan.entries:
                    plan_victims += len(e.remaps)
                    fallback += len(e.fallback)
                    if e.block_row.size:
                        init_index.append((req_index[e.request_id], l,
                                           init_size, e.block_row.size))
                        init_rows.append(e.block_row)
                        init_size += e.block_row.size
            push("fetch", s, l, miss_lists)
            push("sel", s, l, sel_lists)

            status = np.zeros(len(SWAP_STATUS), dtype=np.int64)
            rsv = rec.reserves.get((s, layer))
            if rsv is not None:
                wb_meta[s, l] = (rsv.descriptor_slot, rsv.writeback_seq,
                                 rsv.required_fetch_seq, rsv.staging_slot_base,
                                 rsv.layer_index)
                row_of = {rid: r for r, rid in enumerate(st["request_ids"])}
                for p in rsv.plans:
                    for v, inc, tgt, src, scr, stt in p.remaps.tolist():
                        status[stt] += 1
                        swaps.append((s, l, row_of[p.request_id], v, inc, tgt,
                                      src, scr, stt))

            sel_e, miss_e = int(valid.sum()), int(miss_mask.sum())
            sel_p = sum(x.size for x in sel_lists)
            miss_p = sum(x.size for x in miss_lists)
            table.append((
                st["step"], layer, _layer_id(layer), rows, sel_e, miss_e,
                miss_e / max(sel_e, 1), sel_p, miss_p, miss_p / max(sel_p, 1),
                plan_victims, fallback, *status.tolist(),
            ))

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"miss_rate_rank{rank}.tsv"), "w") as f:
        f.write("\t".join(COLUMNS) + "\n")
        for row in table:
            f.write("\t".join(
                f"{v:.4f}" if isinstance(v, float) else str(v) for v in row
            ) + "\n")

    def flat(name):
        chunks = csr[name][1]
        return np.concatenate(chunks) if chunks else np.zeros(0, np.int32)

    np.savez(
        os.path.join(out_dir, f"replay_rank{rank}.npz"),
        layers=np.array(layers), request_ids=np.array(request_ids),
        storage_block_size=block, step_t_ns=np.array([st["t_ns"] for st in steps]),
        step_rows=np.array([st["rows"] for st in steps]),
        row_request=row_request, row_seq_len=row_seq_len,
        fetch_offsets=csr["fetch"][0], fetch_pages=flat("fetch"),
        sel_offsets=csr["sel"][0], sel_pages=flat("sel"),
        miss_token_offsets=csr["miss_tok"][0], miss_tokens=flat("miss_tok"),
        swaps=np.array(swaps, dtype=np.int32).reshape(-1, 9),
        writeback=wb_meta,
        init_row_index=np.array(init_index, dtype=np.int64).reshape(-1, 4),
        init_rows=(np.concatenate(init_rows) if init_rows
                   else np.zeros(0, np.int32)),
    )
    return {"rank": rank, "table": table, "mismatched_rows": mismatched,
            "missing_plans": missing, "rec": rec}


def write_matrices(res: dict, out_dir: str) -> None:
    """Step x layer matrices of the token and page miss rates."""
    t = res["table"]
    col = {c: i for i, c in enumerate(COLUMNS)}
    layer_ids = sorted({r[col["layer_id"]] for r in t})
    for name in ("token_miss_rate", "page_miss_rate"):
        cells = {(r[0], r[col["layer_id"]]): r[col[name]] for r in t}
        path = os.path.join(out_dir, f"{name}_matrix_rank{res['rank']}.tsv")
        with open(path, "w") as f:
            f.write("step\t" + "\t".join(f"L{i}" for i in layer_ids) + "\tmean\n")
            for step in sorted({r[0] for r in t}):
                vals = [cells.get((step, i), float("nan")) for i in layer_ids]
                f.write(f"{step}\t" + "\t".join(f"{v:.4f}" for v in vals)
                        + f"\t{np.nanmean(vals):.4f}\n")


def summarize_volume(rank: int, out_dir: str, page_bytes: int) -> None:
    z = np.load(os.path.join(out_dir, f"replay_rank{rank}.npz"))
    swaps, fo = z["swaps"], z["fetch_offsets"]
    reserved = swaps[swaps[:, 8] == 0]
    num_steps = fo.shape[0]
    fetch = (fo[:, :, -1] - fo[:, :, 0]).sum(axis=1)
    fetch_mb = fetch.mean() * page_bytes / 1e6
    step_ms = np.median(np.diff(z["step_t_ns"])) / 1e6
    print(f"   fetched pages/step (all layers) mean {fetch.mean():.0f} "
          f"[{fetch.min()}, {fetch.max()}] = {fetch_mb:.0f} MB; "
          f"written-back pages/step {len(reserved) / num_steps:.0f} = "
          f"{len(reserved) / num_steps * page_bytes / 1e6:.1f} MB; median step "
          f"{step_ms:.1f} ms -> fetch {fetch_mb / step_ms:.1f} GB/s")
    rows = {}
    for s, l, r in reserved[:, :3].tolist():
        rows.setdefault((s, l), set()).add(r)
    counts = np.array([len(v) for v in rows.values()])
    highest = np.array([max(v) for v in rows.values()])
    got = {int(z["row_request"][s, r]) for s, _, r in reserved[:, :3].tolist()}
    print(f"   reserved swaps per layer-step go to {counts.mean():.1f} requests "
          f"(max {counts.max()}), highest batch row mean {highest.mean():.1f} "
          f"(max {highest.max()}); {len(got)} of {len(z['request_ids'])} requests "
          f"got any swap in the window")


def summarize(res: dict) -> None:
    t = res["table"]
    col = {c: i for i, c in enumerate(COLUMNS)}
    arr = lambda c: np.array([r[col[c]] for r in t], dtype=np.float64)  # noqa: E731
    tok, page = arr("token_miss_rate"), arr("page_miss_rate")
    print(f"== rank {res['rank']}: {len(t)} (step, layer) records, "
          f"{len({r[0] for r in t})} steps, requests/step "
          f"{int(arr('requests').min())}-{int(arr('requests').max())}")
    print(f"   token miss rate  mean {tok.mean():.4f}  p50 {np.median(tok):.4f}  "
          f"min {tok.min():.4f}  max {tok.max():.4f}")
    print(f"   page  miss rate  mean {page.mean():.4f}  p50 {np.median(page):.4f}  "
          f"min {page.min():.4f}  max {page.max():.4f}")
    print(f"   per layer-step: miss pages mean {arr('miss_pages').mean():.0f}, "
          f"plan victims mean {arr('plan_victims').mean():.0f}, "
          + ", ".join(f"{s} {arr(f'swap_{s}').mean():.1f}" for s in SWAP_STATUS))
    print(f"   token-vs-planner page list mismatches: {res['mismatched_rows']} rows; "
          f"layer records without a planner record: {res['missing_plans']}")
    print("   layer  token_miss  page_miss  miss_pages  swaps_reserved")
    layers = sorted({(r[2], r[1]) for r in t})
    for lid, name in layers:
        sel = [r for r in t if r[1] == name]
        print(f"   {lid:5d}  {np.mean([r[col['token_miss_rate']] for r in sel]):10.4f}"
              f"  {np.mean([r[col['page_miss_rate']] for r in sel]):9.4f}"
              f"  {np.mean([r[col['miss_pages']] for r in sel]):10.0f}"
              f"  {np.mean([r[col['swap_reserved']] for r in sel]):14.1f}")


def compare_ranks(base: dict, other: dict) -> str:
    """Order-independent: the selector's row order differs between ranks."""
    a, b = base["rec"], other["rec"]
    if len(a.steps) != len(b.steps):
        return f"step count differs ({len(a.steps)} vs {len(b.steps)})"
    same_ids = all(x["request_ids"] == y["request_ids"]
                   for x, y in zip(a.steps, b.steps))
    topk_rows = 0
    for s, st in enumerate(a.steps):
        n = st["rows"]
        sa = np.sort(np.asarray(a.topk[s, :, :n]), axis=-1)
        sb = np.sort(np.asarray(b.topk[s, :, :n]), axis=-1)
        topk_rows += int((sa != sb).any(axis=-1).sum())
    rows = miss_rows = miss_pages = plan_rows = swap_layers = 0
    for key, pa in a.plans.items():
        pb = {e.request_id: e for e in b.plans[key].entries}
        for e in pa.entries:
            f = pb[e.request_id]
            rows += 1
            if not np.array_equal(e.miss, f.miss):
                miss_rows += 1
                miss_pages += np.setxor1d(e.miss, f.miss).size
            plan_rows += not np.array_equal(e.remaps, f.remaps)

        def reserved(rec):
            return sorted((p.request_id, *x) for p in rec.reserves[key].plans
                          for x in p.remaps[p.remaps[:, 5] == 0, :3].tolist())

        swap_layers += reserved(a) != reserved(b)
    return (f"request ids equal {same_ids}; rows with a different top-k set "
            f"{topk_rows}; request-layer miss lists differing {miss_rows}/{rows} "
            f"(symmetric difference {miss_pages} pages); LRU plans differing "
            f"{plan_rows}/{rows}; layer-steps with different reserved swaps "
            f"{swap_layers}/{len(a.plans)}")


def main() -> None:
    record_dir, out_dir = sys.argv[1], sys.argv[2]
    ranks = sorted(d for d in os.listdir(record_dir) if d.startswith("rank"))
    results = [analyze_rank(os.path.join(record_dir, d), out_dir) for d in ranks]
    for res in results:
        summarize(res)
        write_matrices(res, out_dir)
        summarize_volume(res["rank"], out_dir, PAGE_BYTES)
    for res in results[1:]:
        print(f"== rank {res['rank']} vs rank {results[0]['rank']}: "
              + compare_ranks(results[0], res))


if __name__ == "__main__":
    main()
