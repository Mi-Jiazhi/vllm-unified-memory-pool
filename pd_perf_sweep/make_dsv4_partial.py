# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build a DeepSeek-V4 checkpoint view that keeps only the leading layers.

The full DeepSeek-V4-Pro does not fit a 4xH20 P/D role. For performance work
this view keeps ``layers.0 .. layers.{N-1}`` plus the embedding, final norm,
``hc_head`` and LM head, drops the MTP block, and sets ``num_hidden_layers=N``.
Shards are symlinked; a shard that mixes kept and dropped tensors is rewritten
with only the kept ones.

    make_dsv4_partial.py SRC_SNAPSHOT DST_DIR --num-layers 31
"""

from __future__ import annotations

import argparse
import json
import re
import struct
from pathlib import Path

LAYER_RE = re.compile(r"^(?:model\.)?layers\.(\d+)\.")


def read_header(path: Path) -> dict:
    with path.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return header


def keep_tensor(name: str, num_layers: int) -> bool:
    if name.startswith(("mtp.", "model.mtp.")):
        return False
    m = LAYER_RE.match(name)
    return m is None or int(m.group(1)) < num_layers


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    p.add_argument("--num-layers", type=int, required=True)
    args = p.parse_args()

    src, dst, n = args.src.resolve(), args.dst, args.num_layers
    config = json.loads((src / "config.json").read_text())
    total = config["num_hidden_layers"]
    if not 0 < n <= total:
        raise SystemExit(f"--num-layers must be in [1, {total}], got {n}")
    dst.mkdir(parents=True, exist_ok=True)

    for entry in src.iterdir():
        if entry.name.endswith(".safetensors") or entry.name in (
            "config.json",
            "model.safetensors.index.json",
        ):
            continue
        link = dst / entry.name
        if not link.exists():
            link.symlink_to(entry.resolve())

    weight_map: dict[str, str] = {}
    kept_bytes = 0
    for shard in sorted(src.glob("*.safetensors")):
        header = read_header(shard)
        kept = [k for k in header if keep_tensor(k, n)]
        if not kept:
            continue
        out = dst / shard.name
        if len(kept) == len(header):
            if not out.exists():
                out.symlink_to(shard.resolve())
        else:
            from safetensors import safe_open
            from safetensors.torch import save_file

            with safe_open(str(shard), framework="pt") as f:
                tensors = {k: f.get_tensor(k) for k in kept}
            if out.is_symlink():
                out.unlink()
            save_file(tensors, str(out), metadata={"format": "pt"})
            print(f"rewrote {shard.name}: kept {len(kept)}/{len(header)} tensors")
        for k in kept:
            weight_map[k] = shard.name
            start, end = header[k]["data_offsets"]
            kept_bytes += end - start

    config["num_hidden_layers"] = n
    (dst / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    index = {"metadata": {"total_size": kept_bytes}, "weight_map": weight_map}
    (dst / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    shards = len(set(weight_map.values()))
    print(
        f"{dst}: {n}/{total} layers, {len(weight_map)} tensors in {shards} "
        f"shards, {kept_bytes / 1e9:.1f} GB"
    )


if __name__ == "__main__":
    main()
