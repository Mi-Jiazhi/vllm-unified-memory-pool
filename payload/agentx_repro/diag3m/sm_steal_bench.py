#!/usr/bin/env python3
"""Does a resident few-CTA kernel (like the Unified KV peer-fetch engine on P's
GPU) slow down SM-count-sized persistent GEMMs, and does sizing DeepGEMM to the
free SMs fix it? Runs on one idle GPU.

Kernels are warmed (JIT) before any resident kernel starts; while it runs no
device-wide synchronization happens, and it exits on its own after a bounded
number of polls in case the stop flag is never seen.
"""

import time

import torch
import triton
import triton.language as tl

from vllm.third_party.deep_gemm.utils.math import per_block_cast_to_fp8, per_token_cast_to_fp8
from vllm.utils import deep_gemm as vdg

MAX_POLLS = 20_000_000


@triton.jit
def _spin(flag_ptr, out_ptr, max_polls):
    count = 0
    while (tl.load(flag_ptr, volatile=True) == 0) & (count < max_polls):
        count += 1
    tl.store(out_ptr + tl.program_id(0), count)


def main():
    torch.manual_seed(0)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    m, n, k = 8192, 7168, 4096
    x = torch.randn(m, k, device='cuda', dtype=torch.bfloat16)
    w = torch.randn(n, k, device='cuda', dtype=torch.bfloat16)
    use_ue8m0 = vdg.is_deep_gemm_e8m0_used() if hasattr(vdg, 'is_deep_gemm_e8m0_used') else False
    a = per_token_cast_to_fp8(x, use_ue8m0=use_ue8m0)
    b = per_block_cast_to_fp8(w, use_ue8m0=use_ue8m0)
    d = torch.empty(m, n, device='cuda', dtype=torch.bfloat16)
    wt = w.t().contiguous()
    c = torch.empty(m, n, device='cuda', dtype=torch.bfloat16)
    flag = torch.zeros(1, device='cuda', dtype=torch.int32)
    out = torch.zeros(8, device='cuda', dtype=torch.int32)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]

    def deepgemm():
        vdg.fp8_gemm_nt(a, b, d)

    def cublas():
        torch.matmul(x, wt, out=c)

    # Warm every configuration (JIT) with nothing resident.
    for num_sms in (sms, sms - 2, sms - 4):
        vdg.set_num_sms(num_sms)
        for _ in range(3):
            deepgemm()
            cublas()
    torch.cuda.synchronize()

    side, stopper = torch.cuda.Stream(), torch.cuda.Stream()
    rows = []

    def run(label, spin_ctas, num_sms, iters=20):
        vdg.set_num_sms(num_sms)
        flag.zero_()
        torch.cuda.synchronize()
        if spin_ctas:
            with torch.cuda.stream(side):
                _spin[(spin_ctas,)](flag, out, MAX_POLLS, num_warps=32)
            time.sleep(0.2)
        events[0].record()
        for _ in range(iters):
            deepgemm()
        events[1].record()
        for _ in range(iters):
            cublas()
        events[2].record()
        events[2].synchronize()
        polls = None
        if spin_ctas:
            with torch.cuda.stream(stopper):
                flag.fill_(1)
            side.synchronize()
            polls = out[:spin_ctas].tolist()
        torch.cuda.synchronize()
        rows.append((label, events[0].elapsed_time(events[1]) / iters, events[1].elapsed_time(events[2]) / iters,
                     polls))

    run('baseline (nothing resident, 78 SMs)', 0, sms)
    run('4-CTA resident kernel, DeepGEMM 78 SMs', 4, sms)
    run('4-CTA resident kernel, DeepGEMM 74 SMs', 4, sms - 4)
    run('nothing resident, DeepGEMM 74 SMs', 0, sms - 4)
    run('1-CTA resident kernel, DeepGEMM 78 SMs', 1, sms)
    run('1-CTA resident kernel, DeepGEMM 76 SMs', 1, sms - 2)
    vdg.set_num_sms(sms)
    base_dg, base_cb = rows[0][1], rows[0][2]
    print(f'GPU {torch.cuda.get_device_name()} SMs={sms}; GEMM M={m} N={n} K={k}; ue8m0={use_ue8m0}')
    print(f'{"case":44s} {"DeepGEMM fp8 ms":>16s} {"x":>6s} {"cuBLAS bf16 ms":>15s} {"x":>6s}  resident polls (still spinning if < max)')
    for label, t_dg, t_cb, polls in rows:
        print(f'{label:44s} {t_dg:16.3f} {t_dg / base_dg:6.2f} {t_cb:15.3f} {t_cb / base_cb:6.2f}  {polls}')


if __name__ == '__main__':
    main()
