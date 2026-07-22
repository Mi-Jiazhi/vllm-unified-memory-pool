import os
import subprocess
import warnings
from typing import Set

import setuptools
import torch
from packaging.version import Version, parse
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
SUPPORTED_ARCHS = {"8.0", "8.6", "8.7", "8.9", "9.0"}

CXX_FLAGS = ["-g", "-O3", "-fopenmp", "-lgomp", "-std=c++17", "-DENABLE_BF16"]
NVCC_FLAGS = [
    "-O3",
    "-std=c++17",
    "-DENABLE_BF16",
    "-U__CUDA_NO_HALF_OPERATORS__",
    "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_BFLOAT16_OPERATORS__",
    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "-U__CUDA_NO_BFLOAT162_OPERATORS__",
    "-U__CUDA_NO_BFLOAT162_CONVERSIONS__",
    "--expt-relaxed-constexpr",
    "--expt-extended-lambda",
    "--use_fast_math",
    "-lineinfo",
]

ABI = 1 if torch._C._GLIBCXX_USE_CXX11_ABI else 0
CXX_FLAGS += [f"-D_GLIBCXX_USE_CXX11_ABI={ABI}"]
NVCC_FLAGS += [f"-D_GLIBCXX_USE_CXX11_ABI={ABI}"]

if CUDA_HOME is None:
    raise RuntimeError(
        "Cannot find CUDA_HOME. CUDA must be available to build the package."
    )


def get_nvcc_cuda_version(cuda_dir: str) -> Version:
    nvcc_output = subprocess.check_output(
        [os.path.join(cuda_dir, "bin", "nvcc"), "-V"],
        universal_newlines=True,
    )
    output = nvcc_output.split()
    release_idx = output.index("release") + 1
    return parse(output[release_idx].split(",")[0])


def get_torch_arch_list() -> Set[str]:
    env_arch_list = os.environ.get("TORCH_CUDA_ARCH_LIST")
    if env_arch_list is None:
        return set()
    torch_arch_list = set(env_arch_list.replace(" ", ";").split(";"))
    if not torch_arch_list:
        return set()
    valid_archs = SUPPORTED_ARCHS.union(
        {arch + "+PTX" for arch in SUPPORTED_ARCHS}
    )
    arch_list = torch_arch_list.intersection(valid_archs)
    if not arch_list:
        raise RuntimeError(
            "None of the CUDA architectures in TORCH_CUDA_ARCH_LIST are "
            f"supported. Supported architectures: {valid_archs}."
        )
    invalid_arch_list = torch_arch_list - valid_archs
    if invalid_arch_list:
        warnings.warn(
            f"Unsupported CUDA architectures {invalid_arch_list} are excluded. "
            f"Supported architectures: {valid_archs}.",
            stacklevel=2,
        )
    return arch_list


# Determine target compute capabilities
compute_capabilities = get_torch_arch_list()
if not compute_capabilities:
    for device_idx in range(torch.cuda.device_count()):
        major, minor = torch.cuda.get_device_capability(device_idx)
        if major < 8:
            raise RuntimeError(
                "GPUs with compute capability below 8.0 are not supported. "
                "LServe TMA Fetch requires Hopper (sm_90) for TMA instructions."
            )
        compute_capabilities.add(f"{major}.{minor}")

nvcc_cuda_version = get_nvcc_cuda_version(CUDA_HOME)
if not compute_capabilities:
    compute_capabilities = {"9.0"}

# TMA requires sm_90
if not any(cc.startswith("9.") for cc in compute_capabilities):
    warnings.warn(
        "LServe TMA Fetch requires sm_90 (Hopper). Adding sm_90 target.",
        stacklevel=2,
    )
    compute_capabilities.add("9.0")

if nvcc_cuda_version < Version("11.8"):
    raise RuntimeError(
        "CUDA 11.8 or higher is required for sm_90 support. "
        f"Found nvcc version: {nvcc_cuda_version}"
    )

for capability in compute_capabilities:
    num = capability[0] + capability[2]
    NVCC_FLAGS += ["-gencode", f"arch=compute_{num},code=sm_{num}"]
    if capability.endswith("+PTX"):
        NVCC_FLAGS += ["-gencode", f"arch=compute_{num},code=compute_{num}"]

if nvcc_cuda_version >= Version("11.2"):
    NVCC_FLAGS += ["--threads", str(min(os.cpu_count() or 1, 32))]

# Find libcuda.so stubs directory
cuda_stubs_dir = os.path.join(
    CUDA_HOME, "targets", "x86_64-linux", "lib", "stubs"
)
if not os.path.isdir(cuda_stubs_dir):
    cuda_stubs_dir = os.path.join(CUDA_HOME, "lib64", "stubs")
if not os.path.isdir(cuda_stubs_dir):
    cuda_stubs_dir = os.path.join(CUDA_HOME, "lib", "stubs")

library_dirs = []
if os.path.isdir(cuda_stubs_dir):
    library_dirs.append(cuda_stubs_dir)

lserve_tma_fetch_extension = CUDAExtension(
    name="lserve_tma_fetch",
    sources=[
        os.path.join(ROOT_DIR, "lserve_tma_fetch.cu"),
    ],
    libraries=["cuda"],
    library_dirs=library_dirs,
    extra_compile_args={
        "cxx": CXX_FLAGS,
        "nvcc": NVCC_FLAGS,
    },
)

setuptools.setup(
    name="lserve-tma-fetch",
    version="0.1.0",
    description="LServe TMA Fetch - GPU-native remote KV page fetch (Hopper sm_90)",
    packages=[],
    py_modules=[],
    python_requires=">=3.8",
    ext_modules=[lserve_tma_fetch_extension],
    cmdclass={"build_ext": BuildExtension},
)
