# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Drop CPU activity from torch.profiler while a flag file exists.

CPU-op tracing costs microseconds per op on the host; decode paths that run
attention eagerly between graph pieces become host-bound under it. CUDA-only
traces keep kernels and CUDA runtime launch events (with correlation ids),
which is all step_breakdown.py needs besides step boundaries.

Install: copy into site-packages next to a .pth containing
``import perf_cuda_only_hook``; remove both afterwards.
"""

import os

FLAG = "/dockerdata/perf_sweep/CUDA_ONLY_PROFILER"

if os.path.exists(FLAG):
    import builtins

    _orig_import = builtins.__import__

    def _patch():
        import torch.profiler as tp

        if getattr(tp.profile, "_cuda_only_patched", False):
            return
        orig_init = tp.profile.__init__

        def init(self, *args, activities=None, **kwargs):
            if activities is not None:
                activities = [a for a in activities if a != tp.ProfilerActivity.CPU]
            orig_init(self, *args, activities=activities, **kwargs)

        tp.profile.__init__ = init
        tp.profile._cuda_only_patched = True

    def _import(name, *args, **kwargs):
        mod = _orig_import(name, *args, **kwargs)
        if name.startswith("vllm.profiler"):
            builtins.__import__ = _orig_import
            _patch()
        return mod

    builtins.__import__ = _import
