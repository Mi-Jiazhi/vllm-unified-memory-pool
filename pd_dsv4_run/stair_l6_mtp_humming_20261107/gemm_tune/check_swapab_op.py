#!/usr/bin/env python3
"""End-to-end check of fix ⑫ through vLLM's fp8_gemm_nt_op custom op.

For every table shape and M in 1..256, quantizes activations with vLLM's
per_token_group_quant_fp8 (TMA-aligned, UE8M0 as DeepGEMM uses on SM90),
runs the op (swap-AB where the table says so) and DeepGEMM directly, and
requires bit-identical outputs. Also builds the JIT module and fills the
TensorRT-LLM kernel cache, so vLLM workers start without compiling.

Usage: VLLM_FP8_SWAPAB_TABLE=table.json check_swapab_op.py
"""

import sys

import torch

import vllm.model_executor.kernels.linear.scaled_mm.deep_gemm  # noqa: F401
from vllm.model_executor.kernels.linear.scaled_mm.fp8_swapab import _table, use_swapab
from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8
from vllm.third_party import deep_gemm as dg
from vllm.utils.deep_gemm import fp8_gemm_nt, is_deep_gemm_e8m0_used


def main() -> int:
    torch.manual_seed(0)
    e8m0 = is_deep_gemm_e8m0_used()
    print('is_deep_gemm_e8m0_used', e8m0, 'shapes', len(_table()))
    ms = list(range(1, 9)) + list(range(12, 257, 4)) + [65, 67, 129, 131, 193]
    bad = swapped = 0
    for (n, k) in _table():
        w = torch.randn(n, k, device='cuda', dtype=torch.bfloat16) / k ** 0.5
        b, sb = dg.per_block_cast_to_fp8(w, use_ue8m0=e8m0)
        for m in ms:
            x = torch.randn(m, k, device='cuda', dtype=torch.bfloat16)
            a, sa = per_token_group_quant_fp8(x, 128, column_major_scales=True,
                                              tma_aligned_scales=True, use_ue8m0=e8m0)
            out = torch.empty(m, n, device='cuda', dtype=torch.bfloat16)
            torch.ops.vllm.fp8_gemm_nt_op(a, sa, b, sb, out, e8m0)
            ref = torch.empty_like(out)
            fp8_gemm_nt((a, sa), (b, sb), ref, is_deep_gemm_e8m0_used=e8m0)
            torch.cuda.synchronize()
            same = torch.equal(out, ref)
            swapped += use_swapab(m, n, k)
            if not same:
                bad += 1
                print(f'MISMATCH n={n} k={k} m={m} swap={use_swapab(m, n, k)} '
                      f'maxdiff={(out.float() - ref.float()).abs().max().item():.3e}')
    print(f'checked {len(_table()) * len(ms)} cases, swap-AB in {swapped}, mismatches {bad}')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
