# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build script for the Unified KV worker placement host extension.

Host admission and writeback workers share this CUDA extension. The small
writeback publication kernel provides the system-scope release required by
the peer-fetch descriptor ABI in ../unified_kv_writeback.cuh.

Build with the repository-local interpreter::

    ../../.venv/bin/python setup.py build_ext --inplace
"""

import os

import setuptools
import torch
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

ABI = 1 if torch._C._GLIBCXX_USE_CXX11_ABI else 0

# Candidate locations of libnvtx3interop.so.1 (pip nvidia-nvtx package first,
# then the CUDA toolkit layout).
_NVTX_LIB_DIRS = [
    os.path.join(
        os.path.dirname(torch.__file__), "..", "nvidia", "nvtx", "lib"
    ),
    "/usr/local/cuda/targets/x86_64-linux/lib",
    "/usr/local/cuda/lib64",
]

CXX_FLAGS = [
    "-O3",
    "-std=c++17",
    "-DUSE_CUDA",
    f"-D_GLIBCXX_USE_CXX11_ABI={ABI}",
]
NVCC_FLAGS = [
    "-O3",
    "-std=c++17",
    "-DUSE_CUDA",
    f"-D_GLIBCXX_USE_CXX11_ABI={ABI}",
]

setuptools.setup(
    name="unified-kv-lru",
    version="0.1.0",
    description="Unified KV worker placement hot path (host C++)",
    packages=[],
    py_modules=[],
    python_requires=">=3.10",
    ext_modules=[
        CUDAExtension(
            name="unified_kv_lru",
            sources=[os.path.join(ROOT_DIR, "unified_kv_lru.cu")],
            depends=[os.path.join(ROOT_DIR, "..", "unified_kv_writeback.cuh")],
            extra_compile_args={"cxx": CXX_FLAGS, "nvcc": NVCC_FLAGS},
            # Link the NVTX3 interop shim so the weak nvtxRangePushA/Pop
            # markers in the admission thread resolve to real definitions at
            # link time. Without this the linker resolves the weak undefs to
            # 0 and dead-code-eliminates every guarded UKV_NVTX_* call.
            extra_link_args=[
                *next(
                    (
                        [
                            f"-L{d}",
                            "-Wl,--no-as-needed",
                            "-l:libnvtx3interop.so.1",
                            "-Wl,--as-needed",
                            f"-Wl,-rpath,{d}",
                        ]
                        for d in _NVTX_LIB_DIRS
                        if os.path.exists(os.path.join(d, "libnvtx3interop.so.1"))
                    ),
                    [],
                ),
            ],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
