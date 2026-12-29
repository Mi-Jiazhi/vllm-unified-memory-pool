"""Diagnostics only: cuBLAS bf16 (8192x7168x4096) time vs cublasSetSmCountTarget
with and without a device-polling spinner (SPIN_CTAS CTAs, 200 KB smem)."""
import ctypes
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from smcut_micro import SPIN_CPP, SPIN_SRC  # noqa: E402
from torch.utils.cpp_extension import load_inline  # noqa: E402


def main():
    torch.cuda.set_device(0)
    spin = load_inline(name='smcut_spinner_dev', cpp_sources=SPIN_CPP, cuda_sources=SPIN_SRC,
                       functions=['spin_start', 'spin_stop'], verbose=False)
    lib = ctypes.CDLL('libcublas.so.13')
    x = torch.randn(8192, 4096, device='cuda', dtype=torch.bfloat16)
    wt = torch.randn(7168, 4096, device='cuda', dtype=torch.bfloat16).t()
    out = torch.empty(8192, 7168, device='cuda', dtype=torch.bfloat16)
    targets = [0, 74, 73, 72, 70, 68, 66, 64]

    def bench(target):
        handle = ctypes.c_void_p(torch.cuda.current_blas_handle())
        assert lib.cublasSetSmCountTarget(handle, ctypes.c_int(target)) == 0
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(3):
            torch.mm(x, wt, out=out)
        s.record()
        for _ in range(30):
            torch.mm(x, wt, out=out)
        e.record()
        e.synchronize()
        return round(s.elapsed_time(e) / 30, 3)

    for t in targets:
        bench(t)
    torch.cuda.synchronize()
    ctas = int(os.environ.get('SPIN_CTAS', '4'))
    base = {t: bench(t) for t in targets}
    assert spin.spin_start(ctas, 256, 200 * 1024) == 0
    spun = {t: bench(t) for t in targets}
    spin.spin_stop()
    for t in targets:
        print(json.dumps({'spin_ctas': ctas, 'target': t, 'alone': base[t], 'spinner': spun[t]}))


if __name__ == '__main__':
    main()
