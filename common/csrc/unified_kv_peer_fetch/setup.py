# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build script for the Unified KV compact miss-page peer fetch extension.

The TMA path is compiled only for sm_90+, so ``UKV_ENABLE_TMA`` is defined only
when at least one target architecture provides the bulk-tensor instructions.
Every other path is architecture independent. Writeback descriptor layout and
publication are shared with unified_kv_lru via ../unified_kv_writeback.cuh.

Build with the repository-local interpreter::

    ../../.venv/bin/python setup.py build_ext --inplace
"""

import os
import subprocess
import warnings

import setuptools
import torch
from packaging.version import Version, parse
from torch.utils.cpp_extension import CUDA_HOME, BuildExtension, CUDAExtension

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
SUPPORTED_ARCHS = {"8.0", "8.6", "8.7", "8.9", "9.0", "10.0"}
TMA_ARCH_PREFIXES = ("9.", "10.")

ABI = 1 if torch._C._GLIBCXX_USE_CXX11_ABI else 0

CXX_FLAGS = [
    "-g",
    "-O3",
    "-std=c++17",
    f"-D_GLIBCXX_USE_CXX11_ABI={ABI}",
]
NVCC_FLAGS = [
    "-O3",
    "-std=c++17",
    "--expt-relaxed-constexpr",
    "--expt-extended-lambda",
    "-lineinfo",
    f"-D_GLIBCXX_USE_CXX11_ABI={ABI}",
]

if CUDA_HOME is None:
    raise RuntimeError("Cannot find CUDA_HOME; CUDA is required for this build.")


def nvcc_version(cuda_dir: str) -> Version:
    output = subprocess.check_output(
        [os.path.join(cuda_dir, "bin", "nvcc"), "-V"], universal_newlines=True
    ).split()
    return parse(output[output.index("release") + 1].split(",")[0])


def target_architectures() -> set[str]:
    env_arch_list = os.environ.get("TORCH_CUDA_ARCH_LIST")
    if env_arch_list:
        requested = set(env_arch_list.replace(" ", ";").split(";"))
        valid = SUPPORTED_ARCHS | {f"{arch}+PTX" for arch in SUPPORTED_ARCHS}
        selected = requested & valid
        if not selected:
            raise RuntimeError(
                "None of the architectures in TORCH_CUDA_ARCH_LIST are "
                f"supported. Supported: {sorted(valid)}."
            )
        if requested - valid:
            warnings.warn(
                f"Excluding unsupported architectures {sorted(requested - valid)}.",
                stacklevel=2,
            )
        return selected

    detected = set()
    for device in range(torch.accelerator.device_count()):
        major, minor = torch.cuda.get_device_capability(device)
        if major < 8:
            raise RuntimeError(
                "Compute capability below 8.0 is not supported; found "
                f"{major}.{minor} on device {device}."
            )
        detected.add(f"{major}.{minor}")
    return detected or {"9.0"}


architectures = target_architectures()
cuda_version = nvcc_version(CUDA_HOME)
if cuda_version < Version("12.0"):
    raise RuntimeError(f"CUDA 12.0 or newer is required, found nvcc {cuda_version}.")

for capability in sorted(architectures):
    base = capability.removesuffix("+PTX")
    num = base.replace(".", "")
    NVCC_FLAGS += ["-gencode", f"arch=compute_{num},code=sm_{num}"]
    if capability.endswith("+PTX"):
        NVCC_FLAGS += ["-gencode", f"arch=compute_{num},code=compute_{num}"]

enable_tma = any(
    capability.startswith(TMA_ARCH_PREFIXES) for capability in architectures
)
if enable_tma:
    CXX_FLAGS.append("-DUKV_ENABLE_TMA")
    NVCC_FLAGS.append("-DUKV_ENABLE_TMA")
else:
    warnings.warn(
        "No sm_90+ target selected; building without the TMA copy path.",
        stacklevel=2,
    )

NVCC_FLAGS += ["--threads", str(min(os.cpu_count() or 1, 32))]

library_dirs = []
for candidate in (
    os.path.join(CUDA_HOME, "targets", "x86_64-linux", "lib", "stubs"),
    os.path.join(CUDA_HOME, "lib64", "stubs"),
    os.path.join(CUDA_HOME, "lib", "stubs"),
):
    if os.path.isdir(candidate):
        library_dirs.append(candidate)
        break

setuptools.setup(
    name="unified-kv-peer-fetch",
    version="0.1.0",
    description="Unified KV compact miss-page peer fetch (decode <-> prefill)",
    packages=[],
    py_modules=[],
    python_requires=">=3.10",
    ext_modules=[
        CUDAExtension(
            name="unified_kv_peer_fetch",
            sources=[os.path.join(ROOT_DIR, "unified_kv_peer_fetch.cu")],
            depends=[
                os.path.join(ROOT_DIR, "..", "unified_kv_writeback.cuh"),
                os.path.join(ROOT_DIR, "ukv_copy_candidate.cuh"),
                os.path.join(ROOT_DIR, "ukv_copy_candidate_rows.cuh"),
            ],
            libraries=["cuda"],
            library_dirs=library_dirs,
            extra_compile_args={"cxx": CXX_FLAGS, "nvcc": NVCC_FLAGS},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
