"""Assemble DeepSeek-V4-Pro b5968e91 + the DSpark draft module as one checkpoint.

DeepSeek-V4-Pro-DSpark (7c09739f) carries the same main weights as b5968e91
(spot-checked tensor bytes) re-sharded into 66 files; the draft module
(``mtp.*``) sits alone in its shards 64-66, and b5968e91's MTP-1 module sits
alone in its shard 64. So: link b5968e91 shards 1-63, add DSpark shards 64-66,
and write the DSpark config with an index pointing each tensor at those files.

Usage: make_merged_ckpt.py SNAPSHOT DSPARK_DIR OUT_DIR
"""

import json
import os
import shutil
import sys
from pathlib import Path

snap, dspark, out = (Path(a) for a in sys.argv[1:4])
local = json.loads((snap / "model.safetensors.index.json").read_text())["weight_map"]
ds = json.loads((dspark / "model.safetensors.index.json").read_text())
draft_files = {f"model-000{i}-of-00066.safetensors" for i in (64, 65, 66)}

weight_map = {}
for name, f in ds["weight_map"].items():
    if f in draft_files:
        weight_map[name] = f
    else:
        lf = local[name]
        assert lf != "model-00064-of-00064.safetensors", name
        weight_map[name] = lf
assert all(n.startswith("mtp.") for n, f in weight_map.items() if f in draft_files)
assert not any(n.startswith("mtp.") for n, f in weight_map.items() if f not in draft_files)

out.mkdir(parents=True, exist_ok=True)
for f in sorted(set(weight_map.values()) - draft_files):
    dst = out / f
    if not dst.exists():
        os.symlink(os.path.realpath(snap / f), dst)
for f in sorted(draft_files):
    dst = out / f
    if not dst.exists():
        try:
            os.link(dspark / f, dst)
        except OSError:
            shutil.copy2(dspark / f, dst)
for p in snap.iterdir():
    if p.name.endswith(".safetensors") or p.name in ("config.json", "model.safetensors.index.json"):
        continue
    dst = out / p.name
    if not dst.exists():
        os.symlink(os.path.realpath(p), dst)
shutil.copy2(dspark / "config.json", out / "config.json")
(out / "model.safetensors.index.json").write_text(
    json.dumps({"metadata": ds.get("metadata", {}), "weight_map": weight_map}, indent=2)
)
print(f"{out}: {len(weight_map)} tensors, {len(set(weight_map.values()))} shards")
