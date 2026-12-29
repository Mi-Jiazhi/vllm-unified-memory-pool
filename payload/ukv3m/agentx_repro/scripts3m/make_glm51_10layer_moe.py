#!/usr/bin/env python3
"""Materialize a 10-layer pure-MoE real-weight GLM-5.1-FP8 checkpoint (layers 10..19 -> 0..9).

Uses raw byte-level safetensors header+payload copying (zero tensor deserialization,
preserves exact FP8/BF16/FP32 dtypes and shapes) with multi-threaded I/O.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import struct
import time
from collections import defaultdict
from pathlib import Path

SRC = Path(
    '/dockerdata/.cache/huggingface/hub/'
    'models--zai-org--GLM-5.1-FP8/snapshots/'
    'f396cf805182f4ca10fa675e1a99815b3ca384db'
)
DST = Path('/dockerdata/ukv3m/glm51_10layer_moe')


def rewrite_shard(src_shard: str, pairs: list[tuple[str, str]], dst_shard: str) -> tuple[str, int]:
    src_path = SRC / src_shard
    dst_path = DST / dst_shard
    with open(src_path, 'rb') as fin:
        hdr_len = struct.unpack('<Q', fin.read(8))[0]
        hdr = json.loads(fin.read(hdr_len).decode('utf-8'))
        data_base = 8 + hdr_len

        new_hdr: dict = {}
        if '__metadata__' in hdr:
            new_hdr['__metadata__'] = hdr['__metadata__']
        copy_plan: list[tuple[int, int]] = []
        cursor = 0
        for old_k, new_k in sorted(pairs, key=lambda x: x[1]):
            meta = hdr[old_k]
            s, e = meta['data_offsets']
            length = e - s
            new_hdr[new_k] = {
                'dtype': meta['dtype'],
                'shape': meta['shape'],
                'data_offsets': [cursor, cursor + length],
            }
            copy_plan.append((data_base + s, length))
            cursor += length

        hdr_bytes = json.dumps(new_hdr, separators=(',', ':')).encode('utf-8')
        pad = (8 - (len(hdr_bytes) % 8)) % 8
        hdr_bytes += b' ' * pad

        with open(dst_path, 'wb') as fout:
            fout.write(struct.pack('<Q', len(hdr_bytes)))
            fout.write(hdr_bytes)
            for off, length in copy_plan:
                fin.seek(off)
                rem = length
                while rem > 0:
                    chunk = fin.read(min(rem, 16 * 1024 * 1024))
                    if not chunk:
                        raise EOFError(f'Short read on {src_path}')
                    fout.write(chunk)
                    rem -= len(chunk)
    return dst_shard, cursor


def main() -> None:
    t0 = time.monotonic()
    if (DST / 'READY').exists():
        print(f'{DST} already READY', flush=True)
        return
    DST.mkdir(parents=True, exist_ok=True)

    # Copy/symlink small metadata & tokenizer files
    for p in SRC.iterdir():
        if p.name.endswith('.safetensors') or p.name in ('config.json', 'model.safetensors.index.json'):
            continue
        dst_p = DST / p.name
        if dst_p.exists() or dst_p.is_symlink():
            dst_p.unlink()
        os.symlink(str(p), str(dst_p))

    # Build modified config.json (10 consecutive real MoE layers: 10..19 -> 0..9)
    cfg = json.loads((SRC / 'config.json').read_text())
    cfg['num_hidden_layers'] = 10
    cfg['first_k_dense_replace'] = 0
    cfg['num_nextn_predict_layers'] = 0
    not_conv = ['lm_head', 'model.embed_tokens', 'model.norm']
    for i in range(10):
        not_conv.extend([
            f'model.layers.{i}.input_layernorm',
            f'model.layers.{i}.mlp.gate',
            f'model.layers.{i}.mlp.gate.e_score_correction_bias',
            f'model.layers.{i}.post_attention_layernorm',
            f'model.layers.{i}.self_attn.indexer.k_norm',
            f'model.layers.{i}.self_attn.indexer.k_norm.bias',
            f'model.layers.{i}.self_attn.indexers_proj',
            f'model.layers.{i}.self_attn.kv_a_layernorm',
            f'model.layers.{i}.self_attn.q_a_layernorm',
        ])
    cfg['quantization_config']['modules_to_not_convert'] = not_conv
    (DST / 'config.json').write_text(json.dumps(cfg, indent=2) + '\n')

    # Group keys by source shard
    idx = json.loads((SRC / 'model.safetensors.index.json').read_text())
    wm = idx['weight_map']
    keep_shards: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for k, sh in wm.items():
        if k in ('model.embed_tokens.weight', 'model.norm.weight', 'lm_head.weight'):
            keep_shards[sh].append((k, k))
        elif k.startswith('model.layers.'):
            parts = k.split('.')
            lid = int(parts[2])
            if 10 <= lid <= 19:
                new_k = f'model.layers.{lid - 10}.' + '.'.join(parts[3:])
                keep_shards[sh].append((k, new_k))

    shard_list = sorted(keep_shards.keys())
    n_shards = len(shard_list)
    new_wm: dict[str, str] = {}
    tasks: list[tuple[str, list[tuple[str, str]], str]] = []
    for i, src_sh in enumerate(shard_list, 1):
        dst_sh = f'model-{i:05d}-of-{n_shards:05d}.safetensors'
        pairs = keep_shards[src_sh]
        for _, new_k in pairs:
            new_wm[new_k] = dst_sh
        tasks.append((src_sh, pairs, dst_sh))

    total_bytes = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(rewrite_shard, s, p, d) for s, p, d in tasks]
        for f in concurrent.futures.as_completed(futs):
            _, nb = f.result()
            total_bytes += nb

    new_idx = {
        'metadata': {'total_size': total_bytes},
        'weight_map': new_wm,
    }
    (DST / 'model.safetensors.index.json').write_text(json.dumps(new_idx, indent=2) + '\n')
    (DST / 'READY').write_text(f'{total_bytes}\n')
    print(f'Built {DST}: {len(new_wm)} tensors, {total_bytes/1e9:.2f} GB in {time.monotonic()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
