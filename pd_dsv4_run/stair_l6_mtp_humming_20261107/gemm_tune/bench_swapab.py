#!/usr/bin/env python3
"""DeepGEMM fp8_gemm_nt vs FlashInfer/TensorRT-LLM SM90 FP8 block-scale GEMM
(normal or swap-AB, chosen by FI_FP8_BS_SWAPAB_LO/HI) for the per-rank
DeepSeek-V4-Pro FP8 shapes of a TP8 D, against M.

Usage: FI_FP8_BS_SWAPAB_LO=32 FI_FP8_BS_SWAPAB_HI=4096 bench_swapab.py OUT.json
"""

import argparse
import json
import os
import sys

import torch

from bench_gemm_m import FP8_SHAPES, REPS, ROUNDS, fp8_inputs, graph_time_us
from fi_swapab import SwapABGemm
from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8
from vllm.third_party import deep_gemm as dg


def rel_err(out, ref):
    return ((out.float() - ref.float()).norm() / ref.float().norm()).item()


def cold_time_us(fn, b, sb) -> float:
    """Graph time of REPS calls, each against a different weight copy, so the
    copies (> 2x the 60 MB H20 L2) are read from HBM as in a real step."""
    copies = max(2, -(-(128 << 20) // b.numel()))
    ws = [(b.clone(), sb.clone()) for _ in range(copies)]
    calls = [lambda i=i: fn(*ws[i % copies]) for i in range(REPS)]
    for c in calls:
        c()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
        for c in calls:
            c()
    g.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(ROUNDS):
        g.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000 / (REPS * ROUNDS)


def bench_cold(fi, m, n, k):
    x, w, a, sa, b, sb = fp8_inputs(m, n, k)
    sa_dg = dg.get_mn_major_tma_aligned_tensor(sa)
    out = torch.empty(m, n, device='cuda', dtype=torch.bfloat16)
    return {
        'dg': cold_time_us(lambda bb, ss: dg.fp8_gemm_nt((a, sa_dg), (bb, ss), out), b, sb),
        'fi_w8a8': cold_time_us(lambda bb, ss: fi(a, bb, ss, x_scale=sa_dg, out=out), b, sb),
    }


def bench(fi, m, n, k):
    x, w, a, sa, b, sb = fp8_inputs(m, n, k)
    ref = x @ w.t()
    sa_dg = dg.get_mn_major_tma_aligned_tensor(sa)
    res, err = {}, {}
    out = torch.empty(m, n, device='cuda', dtype=torch.bfloat16)
    res['dg'] = graph_time_us(lambda: dg.fp8_gemm_nt((a, sa_dg), (b, sb), out))
    err['dg'] = rel_err(out, ref)
    dg_out = out.clone()
    res['quant'] = graph_time_us(lambda: per_token_group_quant_fp8(
        x, 128, column_major_scales=True, tma_aligned_scales=True, use_ue8m0=True))
    for tag, scale in (('mn_major', sa_dg), ('row_major', sa.contiguous())):
        o = torch.empty_like(out)
        fi(a, b, sb, x_scale=scale, out=o)
        torch.cuda.synchronize()
        err[f'fi_w8a8_{tag}'] = rel_err(o, ref)
    tag = min(('mn_major', 'row_major'), key=lambda t: err[f'fi_w8a8_{t}'])
    scale = sa_dg if tag == 'mn_major' else sa.contiguous()
    o = torch.empty_like(out)
    res['fi_w8a8'] = graph_time_us(lambda: fi(a, b, sb, x_scale=scale, out=o))
    res['fi_w8a8_scale_layout'] = tag
    err['fi_w8a8_vs_dg'] = rel_err(o, dg_out)
    o2 = torch.empty_like(out)
    res['fi_bf16in'] = graph_time_us(lambda: fi(x, b, sb, out=o2))
    err['fi_bf16in'] = rel_err(o2, ref)
    res['err'] = err
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--ms', default='32,48,56,64,65,68,72,76,80,88,96,104,112,120,128')
    ap.add_argument('--cold', action='store_true', help='HBM-resident weights, timing only')
    args = ap.parse_args()
    ms = [int(v) for v in args.ms.split(',')]
    torch.manual_seed(0)
    fi = SwapABGemm(max(ms), FP8_SHAPES.values())
    mode = {key: os.environ.get(key) for key in ('FI_FP8_BS_SWAPAB_LO', 'FI_FP8_BS_SWAPAB_HI')}
    result = {'device': torch.cuda.get_device_name(), 'mode': mode, 'cold': args.cold, 'fp8': {}}
    for name, (n, k) in FP8_SHAPES.items():
        for m in ms:
            if args.cold:
                r = bench_cold(fi, m, n, k)
                result['fp8'].setdefault(name, {})[m] = r
                print(f"{name:14s} M={m:3d} cold dg={r['dg']:6.2f} fi_w8a8={r['fi_w8a8']:6.2f}", flush=True)
                continue
            r = bench(fi, m, n, k)
            result['fp8'].setdefault(name, {})[m] = r
            e = r['err']
            print(f"{name:14s} M={m:3d} dg={r['dg']:6.2f} quant={r['quant']:5.2f} "
                  f"fi_w8a8={r['fi_w8a8']:6.2f}({r['fi_w8a8_scale_layout']}) fi_bf16in={r['fi_bf16in']:6.2f} "
                  f"| err dg={e['dg']:.4f} fi_w8a8={e['fi_w8a8_' + r['fi_w8a8_scale_layout']]:.4f} "
                  f"fi_bf16in={e['fi_bf16in']:.4f} fi_vs_dg={e['fi_w8a8_vs_dg']:.4f}", flush=True)
    json.dump(result, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    sys.exit(main())
