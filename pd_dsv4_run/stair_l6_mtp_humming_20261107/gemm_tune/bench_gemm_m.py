#!/usr/bin/env python3
"""Decode GEMM time against M (tokens per step) for the per-rank DeepSeek-V4-Pro
shapes of a TP8 D, on one GPU.

FP8 block-scaled layers (1x128 activation groups, 128x128 weight blocks):
DeepGEMM fp8_gemm_nt (vLLM's path on SM90), vLLM's CUTLASS blockwise
cutlass_scaled_mm, and vLLM's Triton w8a8 block kernel over a config sweep.
BF16 layers: torch F.linear (cuBLASLt), the same with M padded up, and
DeepGEMM bf16_gemm_nt. Each time is the mean of 20 back-to-back calls replayed
from a CUDA graph (decode runs under full CUDA graphs).

Usage: bench_gemm_m.py OUT.json [--ms 48,56,...]
"""

import argparse
import json
import sys

import torch
import torch.nn.functional as F

import vllm.model_executor.layers.quantization.utils.fp8_utils as fp8_utils
from vllm import _custom_ops as ops
from vllm.third_party import deep_gemm as dg

FP8_SHAPES = {  # name: (N, K)
    'fused_wqa_wkv': (2048, 7168),
    'wq_b': (8192, 1536),
    'wo_b': (7168, 2048),
    'shared_w13': (768, 7168),
    'shared_w2': (7168, 384),
}
BF16_SHAPES = {
    'compressor_c4': (2048, 7168),
    'compressor_c128': (1024, 7168),
    'indexer_compressor': (512, 7168),
    'gate': (384, 7168),
    'weights_proj': (64, 7168),
    'lm_head': (16160, 7168),
}
TRITON_CONFIGS = [
    {'BLOCK_SIZE_M': bm, 'BLOCK_SIZE_N': bn, 'BLOCK_SIZE_K': 128, 'GROUP_SIZE_M': 1, 'num_warps': w, 'num_stages': s}
    for bm in (16, 32, 64) for bn in (64, 128) for w in (4,) for s in (3, 4)
]
REPS, ROUNDS = 20, 10


def graph_time_us(fn) -> float:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        with torch.cuda.graph(g, stream=s):
            for _ in range(REPS):
                fn()
    torch.cuda.synchronize()
    g.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(ROUNDS):
        g.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000 / (REPS * ROUNDS)


def fp8_inputs(m, n, k):
    x = torch.randn(m, k, device='cuda', dtype=torch.bfloat16)
    w = torch.randn(n, k, device='cuda', dtype=torch.bfloat16) / k ** 0.5
    a, sa = dg.per_token_cast_to_fp8(x, use_ue8m0=True)
    b, sb = dg.per_block_cast_to_fp8(w, use_ue8m0=True)
    return x, w, a, sa, b, sb


def bench_fp8(m, n, k):
    x, w, a, sa, b, sb = fp8_inputs(m, n, k)
    ref = x @ w.t()
    res = {}
    out = torch.empty(m, n, device='cuda', dtype=torch.bfloat16)
    sa_dg = dg.get_mn_major_tma_aligned_tensor(sa)
    res['deepgemm'] = graph_time_us(lambda: dg.fp8_gemm_nt((a, sa_dg), (b, sb), out))
    err = {'deepgemm': ((out.float() - ref.float()).norm() / ref.float().norm()).item()}
    # CUTLASS blockwise: column-major activation scales, (K/128, N/128) weight scales.
    sa_cm = sa.t().contiguous().t()
    try:
        c = ops.cutlass_scaled_mm(a, b.t(), out_dtype=torch.bfloat16, scale_a=sa_cm, scale_b=sb.t())
        res['cutlass'] = graph_time_us(
            lambda: ops.cutlass_scaled_mm(a, b.t(), out_dtype=torch.bfloat16, scale_a=sa_cm, scale_b=sb.t()))
        err['cutlass'] = ((c.float() - ref.float()).norm() / ref.float().norm()).item()
    except Exception as exc:  # noqa: BLE001
        res['cutlass'] = None
        err['cutlass'] = str(exc)[:120]
    best = None
    orig = fp8_utils.get_w8a8_block_fp8_configs
    for cfg in TRITON_CONFIGS:
        fp8_utils.get_w8a8_block_fp8_configs = lambda *args, cfg=cfg: {m: cfg}
        try:
            t = graph_time_us(lambda: fp8_utils.w8a8_triton_block_scaled_mm(a, b, sa, sb, [128, 128], torch.bfloat16))
        except Exception:  # noqa: BLE001
            continue
        if best is None or t < best[0]:
            best = (t, cfg)
    fp8_utils.get_w8a8_block_fp8_configs = orig
    res['triton_best'] = best[0] if best else None
    res['triton_cfg'] = best[1] if best else None
    res['err'] = err
    return res


def bench_bf16(m, n, k, pads):
    w = torch.randn(n, k, device='cuda', dtype=torch.bfloat16)
    res = {}
    x = torch.randn(m, k, device='cuda', dtype=torch.bfloat16)
    res['cublas'] = graph_time_us(lambda: F.linear(x, w))
    for p in pads:
        if p > m:
            xp = torch.randn(p, k, device='cuda', dtype=torch.bfloat16)
            res[f'cublas_pad{p}'] = graph_time_us(lambda xp=xp: F.linear(xp, w))
    out = torch.empty(m, n, device='cuda', dtype=torch.bfloat16)
    try:
        res['deepgemm_bf16'] = graph_time_us(lambda: dg.bf16_gemm_nt(x, w, out))
    except Exception as exc:  # noqa: BLE001
        res['deepgemm_bf16'] = None
        res['deepgemm_bf16_err'] = str(exc)[:120]
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--ms', default='48,56,60,64,68,72,76,80,88,96,112,128')
    args = ap.parse_args()
    ms = [int(v) for v in args.ms.split(',')]
    torch.manual_seed(0)
    result = {'device': torch.cuda.get_device_name(), 'fp8': {}, 'bf16': {}}
    for name, (n, k) in FP8_SHAPES.items():
        for m in ms:
            r = bench_fp8(m, n, k)
            result['fp8'].setdefault(name, {})[m] = r
            print(f"fp8 {name:14s} M={m:3d} dg={r['deepgemm']:7.2f} cutlass={r['cutlass'] or float('nan'):7.2f} "
                  f"triton={r['triton_best'] or float('nan'):7.2f} {r['triton_cfg']}", flush=True)
    for name, (n, k) in BF16_SHAPES.items():
        for m in ms:
            r = bench_bf16(m, n, k, pads=[64, 72, 80, 96, 128])
            result['bf16'].setdefault(name, {})[m] = r
            print(f'bf16 {name:18s} M={m:3d} ' + ' '.join(f'{key}={v:.2f}' for key, v in r.items()
                                                         if isinstance(v, float)), flush=True)
    json.dump(result, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    sys.exit(main())
