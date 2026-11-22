# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build script for the Unified KV split-detect device extension.

One fused CUDA kernel replaces the host-side padded-replay preprocessing
(torch.cat/clone) plus the Triton detect-compact-global launch: the kernel
masks padding rows with is_valid and never reads token_to_req out of bounds,
so the Python call site is a single extension call with persistent output
workspaces.

Build with the repository-local interpreter::

    ../../.vllm/bin/python setup.py install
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
    f"-D_GLIBCXX_USE_CXX11_ABI={ABI}",
]
NVCC_FLAGS = [
    "-O3",
    "-std=c++17",
    "--expt-relaxed-constexpr",
    "-lineinfo",
    f"-D_GLIBCXX_USE_CXX11_ABI={ABI}",
]

setuptools.setup(
    name="unified-kv-detect",
    version="0.1.0",
    description="Unified KV split-attention detect/compact/resolve device kernel",
    packages=[],
    py_modules=[],
    python_requires=">=3.10",
    ext_modules=[
        CUDAExtension(
            name="unified_kv_detect",
            sources=[os.path.join(ROOT_DIR, "unified_kv_detect.cu")],
            include_dirs=[os.path.join(ROOT_DIR, "..", "libtorch_stable")],
            extra_compile_args={"cxx": CXX_FLAGS, "nvcc": NVCC_FLAGS},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
