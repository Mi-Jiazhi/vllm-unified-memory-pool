#!/usr/bin/env python3
"""DeepSeek-V4-Pro-L6-from3 (b5968e91 checkpoint layers 3-8 renumbered 0-5)
plus b5968e91's MTP module (``mtp.0.*``, alone in shard 64) as one checkpoint.

Serve it with hf_overrides compress_ratios [128, 4, 128, 4, 128, 4, 0]: the MTP
layer sits at index num_hidden_layers and is sliding-window only, as layer 61
of the full model.

Usage: make_l6_mtp_ckpt.py L6_DIR SNAPSHOT OUT_DIR
"""

import json
import os
import sys
from pathlib import Path

l6, snap, out = (Path(a) for a in sys.argv[1:4])
INDEX = 'model.safetensors.index.json'
MTP_SHARD = 'model-00064-of-00064.safetensors'
l6_index = json.loads((l6 / INDEX).read_text())
weight_map = l6_index['weight_map']
mtp = {k: v for k, v in json.loads((snap / INDEX).read_text())['weight_map'].items() if k.startswith('mtp.')}
assert set(mtp.values()) == {MTP_SHARD}, set(mtp.values())
assert not any(k.startswith('mtp.') for k in weight_map)

out.mkdir(parents=True, exist_ok=True)
for p in l6.iterdir():
    dst = out / p.name
    if p.name != INDEX and not dst.exists():
        os.symlink(os.path.realpath(p), dst)
if not (out / MTP_SHARD).exists():
    os.symlink(os.path.realpath(snap / MTP_SHARD), out / MTP_SHARD)
(out / INDEX).write_text(json.dumps({'metadata': l6_index.get('metadata', {}),
                                     'weight_map': {**weight_map, **mtp}}, indent=2))
print(f'{out}: {len(weight_map)} + {len(mtp)} mtp tensors')
