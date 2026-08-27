# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build script for the Unified KV worker placement host extension.

The sources are host-only C++ (no device kernels); the file carries a .cu
suffix and builds as a CUDAExtension so the c10 CUDA runtime is linked and
the page grouping can issue pinned, stream-ordered D2H copies with a single
stream synchronization.

Build with the repository-local interpreter::

    ../../.vllm/bin/python setup.py build_ext --inplace
"""

import os

import setuptools
import torch
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

ABI = 1 if torch._C._GLIBCXX_USE_CXX11_ABI else 0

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
            extra_compile_args={"cxx": CXX_FLAGS, "nvcc": NVCC_FLAGS},
            extra_link_args=["-ldl"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
