#!/usr/bin/env python
"""Turn P/D recordings into the evaluation and holdout sets of the AKA operator.

Each recording is one ``pd_perf_sweep/run_pd_perf.sh`` run with
``UNIFIED_KV_MISS_RECORD_DIR`` (decode: per window, step, CSA layer and query
row the top-k compressed tokens and their remote flags) and
``UNIFIED_KV_PF_INSTALL_RECORD_DIR`` (prefill: the copy engine's pool geometry
and every request's per-layer block rows). Every recorded (step, layer) is
turned into the FetchRequest the decode side would publish by the production
plan builder (``build_and_publish_plan`` without a request block), with K = 4,
0 and -1 widening and the token-addressed ``staging_rows``.

Events: a window's first half of steps (8 steps x layers 0, 7, 14) is the
evaluation set; its second half (6 steps x layers 3, 10) is the holdout.

Usage:
    .venv/bin/python pd_dsv4_run/aka_mode9/build_dataset.py \
        --recording hot:12000:/dockerdata/perf_sweep/dsv4pro/runs/rec_hot_p12000_... \
        --out /dockerdata/aka-ops/data/ukv_rows_dsv4.npz \
        --holdout-out /dockerdata/aka-ops/data/ukv_rows_dsv4_holdout.npz
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

PAGE_ROWS = 16
TARGET_BS = {32, 48, 64, 80}
GUARD_BS = {1, 8, 16, 128}
WIDENINGS = {"4": 4, "0": 0, "m1": -1}
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def _uuid(request_id: str) -> str:
    match = UUID.search(request_id)
    if match is None:
        raise ValueError(f"request id without a uuid: {request_id!r}")
    return match.group(0)


def load_installs(run: Path, prefill_device: int):
    """Pool geometry and, per prefill_request_id, its install history."""
    record = run / "install_record"
    geometry = None
    installs: dict[int, list[tuple[float, list[list[int]]]]] = {}
    with open(record / f"p{prefill_device}.jsonl") as handle:
        for line in handle:
            msg = json.loads(line)
            if msg["cmd"] == "init" and geometry is None:
                geometry = msg
            elif msg["cmd"] == "install_request":
                rows = msg.get("block_rows_by_layer") or [msg["block_rows"]]
                installs.setdefault(int(msg["prefill_request_id"]), []).append(
                    (float(msg["t"]), rows)
                )
    ids = {}
    with open(record / "prefill_request_ids.jsonl") as handle:
        for line in handle:
            msg = json.loads(line)
            ids[_uuid(msg["request_id"])] = int(msg["prefill_request_id"])
    return geometry, installs, ids


def _geometry(init: dict) -> dict:
    layers = len(init["layer_offsets"])
    max_pages = int(init["max_pages_per_request"])
    chunk_bytes = max_pages * layers * 8
    chunks = 2048
    if int(init.get("row_metadata_max_bytes") or 0) > 0:
        chunks = min(chunks, int(init["row_metadata_max_bytes"]) // chunk_bytes)
    return {
        "frame_stride_bytes": int(init["frame_stride_bytes"]),
        "layer_offsets": [int(v) for v in init["layer_offsets"]],
        "packed_bytes": int(init["packed_bytes"]),
        "payload_bytes": int(init["payload_bytes"]),
        "destination_slot_bytes": int(init["destination_slot_bytes"]),
        "max_pages_per_request": max_pages,
        "num_layers": layers,
        "row_chunks": int(chunks),
        "staging_bytes": int(init["staging_bytes"]),
    }


def _event_stats(events: list[dict]) -> dict:
    """Per-event means of the K = 4 plan: pages, selected rows, whole pages."""
    pages, rows, whole = [], [], []
    for e in events:
        masks = e["widened"]["4"][0] & np.uint64(0xFFFF)
        bits = (masks[:, None] >> np.arange(PAGE_ROWS, dtype=np.uint64)) & np.uint64(1)
        pages.append(len(masks))
        rows.append(int(bits.sum()))
        whole.append(int((masks == np.uint64(0xFFFF)).sum()))
    return {
        "pages_mean": float(np.mean(pages)),
        "rows_mean": float(np.mean(rows)),
        "whole_pages_mean": float(np.mean(whole)),
    }


class Builder:
    def __init__(self, device: int) -> None:
        import unified_kv_peer_fetch as ext

        self.ext = ext
        self.device = torch.device("cuda", device)
        self.recordings: list[dict] = []
        self.requests: list[dict] = []  # per recording: prefill id -> index, rows
        self.sets = {"eval": self._empty(), "holdout": self._empty()}

    @staticmethod
    def _empty() -> dict:
        return {
            "events": [],
            "shapes": {},
        }

    def plan(self, topk, remote, token_to_request, ids, layer: int):
        ext = self.ext
        dev = self.device
        num_requests = len(ids)
        max_pages = max(1, int(topk.shape[0]) * int(topk.shape[1]))
        out = {}
        reference = None
        for name, k in WIDENINGS.items():
            masks = torch.zeros(max_pages, dtype=torch.int64, device=dev)
            whole = torch.zeros(max_pages, dtype=torch.uint8, device=dev)
            rows = torch.zeros(max_pages, dtype=torch.int32, device=dev)
            offsets, page_ids, total = ext.build_and_publish_plan(
                topk,
                remote,
                None,
                token_to_request,
                ids,
                num_requests,
                PAGE_ROWS,
                1,
                layer,
                row_masks_out=masks,
                full_pages_per_request=k,
                whole_pages_out=whole,
                staging_rows_out=rows,
                max_staging_rows=max_pages * PAGE_ROWS,
            )
            torch.cuda.synchronize(dev)
            n = int(total.item())
            plan = (
                offsets[: num_requests + 1].cpu().numpy().astype(np.int64),
                page_ids[:n].cpu().numpy().astype(np.uint32),
            )
            if reference is None:
                reference = plan
            elif not (
                np.array_equal(reference[0], plan[0])
                and np.array_equal(reference[1], plan[1])
            ):
                raise AssertionError("the compact page list depends on K")
            out[name] = (
                masks[:n].cpu().numpy().view(np.uint64).copy(),
                rows[:n].cpu().numpy().astype(np.uint32),
            )
        return reference, out

    def add_recording(self, policy: str, prompt: int, run: Path, rank: int) -> None:
        init, installs, uuid_to_prefill = load_installs(run, rank)
        if init is None:
            raise ValueError(f"{run}: no install_record init line")
        geometry = _geometry(init)
        rec_index = len(self.recordings)
        # A recording made with token-addressed staging (bs128 does not fit a
        # page-addressed arena) keeps its own name.
        name = f"{policy}_{prompt // 1000}k" + (
            "_tok" if init["staging_token_rows"] else ""
        )
        self.recordings.append(
            {
                "name": name,
                "policy": policy,
                "prompt": prompt,
                "run": str(run),
                "geometry": geometry,
            }
        )
        table = {"index": {}, "ids": [], "pages": [], "rows": []}
        self.requests.append(table)
        layers = geometry["num_layers"]

        def request_index(prefill_id: int, before: float) -> int | None:
            if prefill_id in table["index"]:
                return table["index"][prefill_id]
            history = installs.get(prefill_id)
            if not history:
                return None
            chosen = [rows for t, rows in history if t <= before] or [history[-1][1]]
            rows = chosen[-1]
            if len(rows) == 1 and layers > 1:
                rows = rows * layers
            if len(rows) != layers or len({len(r) for r in rows}) != 1:
                raise ValueError(
                    f"request {prefill_id}: rows do not cover {layers} layers"
                )
            index = len(table["ids"])
            table["index"][prefill_id] = index
            table["ids"].append(prefill_id)
            table["pages"].append(len(rows[0]))
            table["rows"].append(np.asarray(rows, dtype=np.int32))
            return index

        for window in sorted((run / "miss_record").glob(f"w*/rank{rank}")):
            meta = json.loads((window / "meta.json").read_text())
            bs = int(meta["min_bs"])
            role = "target" if bs in TARGET_BS else "guard" if bs in GUARD_BS else None
            if role is None:
                continue
            topk = np.load(window / "topk.npy", mmap_mode="r")
            remote = np.load(window / "remote.npy", mmap_mode="r")
            t2r = np.load(window / "token_to_req.npy", mmap_mode="r")
            steps = meta["steps"]
            n_steps = len(steps)
            half = n_steps // 2
            picks = {
                "eval": (np.linspace(0, half - 1, 8).round().astype(int), (0, 7, 14)),
                "holdout": (
                    np.linspace(half, n_steps - 1, 6).round().astype(int),
                    (3, 10),
                ),
            }
            for set_name, (step_ids, layer_ids) in picks.items():
                events = []
                for s in sorted(set(int(v) for v in step_ids)):
                    step = steps[s]
                    rows = int(step["rows"])
                    request_ids = [r for r in step["request_ids"] if r is not None]
                    wall = float(step["wall"])
                    prefill_ids = [uuid_to_prefill.get(_uuid(r)) for r in request_ids]
                    local = [
                        request_index(p, wall) if p is not None else None
                        for p in prefill_ids
                    ]
                    if any(v is None for v in local):
                        print(f"  skip {name} bs{bs} step {s}: uninstalled request")
                        continue
                    for layer in layer_ids:
                        if layer >= topk.shape[1]:
                            continue
                        dev = self.device
                        topk_t = torch.from_numpy(
                            np.ascontiguousarray(topk[s, layer, :rows])
                        ).to(dev)
                        remote_t = torch.from_numpy(
                            np.ascontiguousarray(remote[s, layer, :rows]).astype(bool)
                        ).to(dev)
                        t2r_t = torch.from_numpy(
                            np.ascontiguousarray(t2r[s, :rows])
                        ).to(dev)
                        ids_t = torch.tensor(prefill_ids, dtype=torch.int64, device=dev)
                        (offsets, pages), widened = self.plan(
                            topk_t, remote_t, t2r_t, ids_t, layer
                        )
                        events.append(
                            {
                                "recording": rec_index,
                                "layer": layer,
                                "requests": np.asarray(local, dtype=np.int32),
                                "req_pages": np.diff(offsets).astype(np.int32),
                                "pages": pages,
                                "widened": widened,
                                "bs": bs,
                                "step": s,
                            }
                        )
                if not events:
                    continue
                target = self.sets[set_name]
                first = len(target["events"])
                target["events"].extend(events)
                indices = list(range(first, first + len(events)))
                pages = [len(e["pages"]) for e in events]
                stats = _event_stats(events)
                for addressing in ("page", "token"):
                    sid = f"{name}_bs{bs}_{addressing}"
                    target["shapes"][sid] = {
                        "label": f"{policy} {prompt // 1000}k bs{bs} {addressing}",
                        "role": role,
                        "bs": bs,
                        "prompt": prompt,
                        "policy": policy,
                        "addressing": addressing,
                        "K": "4",
                        "recording": rec_index,
                        "events": indices,
                        **stats,
                    }
                print(
                    f"  {set_name:7s} {name} bs{bs}: {len(events)} events, "
                    + ", ".join(f"{k} {v:.1f}" for k, v in stats.items())
                )

    def write(self, set_name: str, out: Path) -> None:
        target = self.sets[set_name]
        events = target["events"]
        arrays: dict[str, np.ndarray] = {}
        for r, table in enumerate(self.requests):
            rows = table["rows"]
            begin = np.zeros(len(rows) + 1, dtype=np.int64)
            begin[1:] = np.cumsum([block.size for block in rows])
            arrays[f"r{r}_req_id"] = np.asarray(table["ids"], dtype=np.uint64)
            arrays[f"r{r}_req_pages"] = np.asarray(table["pages"], dtype=np.int32)
            arrays[f"r{r}_req_row_begin"] = begin
            arrays[f"r{r}_req_rows"] = (
                np.concatenate([block.reshape(-1) for block in rows])
                if rows
                else np.zeros(0, dtype=np.int32)
            )
        arrays["ev_recording"] = np.asarray(
            [e["recording"] for e in events], dtype=np.int32
        )
        arrays["ev_layer"] = np.asarray([e["layer"] for e in events], dtype=np.int32)
        arrays["ev_bs"] = np.asarray([e["bs"] for e in events], dtype=np.int32)
        arrays["ev_step"] = np.asarray([e["step"] for e in events], dtype=np.int32)
        arrays["ev_req_begin"] = np.concatenate(
            [[0], np.cumsum([len(e["requests"]) for e in events])]
        ).astype(np.int64)
        arrays["ev_req"] = np.concatenate([e["requests"] for e in events]).astype(
            np.int32
        )
        arrays["ev_req_pages"] = np.concatenate(
            [e["req_pages"] for e in events]
        ).astype(np.int32)
        arrays["ev_page_begin"] = np.concatenate(
            [[0], np.cumsum([len(e["pages"]) for e in events])]
        ).astype(np.int64)
        arrays["pg_logical"] = np.concatenate([e["pages"] for e in events]).astype(
            np.uint32
        )
        for k in WIDENINGS:
            arrays[f"pg_mask_k{k}"] = np.concatenate(
                [e["widened"][k][0] for e in events]
            ).astype(np.uint64)
            arrays[f"pg_rows_k{k}"] = np.concatenate(
                [e["widened"][k][1] for e in events]
            ).astype(np.uint32)
        arrays["shapes_json"] = np.asarray(json.dumps(target["shapes"]))
        arrays["recordings_json"] = np.asarray(json.dumps(self.recordings))
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **arrays)
        print(f"wrote {out}: {len(target['shapes'])} shapes, {len(events)} events")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recording",
        action="append",
        required=True,
        help="POLICY:PROMPT_TOKENS:RUN_DIR (repeatable)",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--holdout-out", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--rank", type=int, default=0)
    args = parser.parse_args()
    builder = Builder(args.device)
    for spec in args.recording:
        policy, prompt, run = spec.split(":", 2)
        print(f"recording {policy} {prompt}: {run}")
        builder.add_recording(policy, int(prompt), Path(run), args.rank)
    builder.write("eval", args.out)
    builder.write("holdout", args.holdout_out)


if __name__ == "__main__":
    main()
