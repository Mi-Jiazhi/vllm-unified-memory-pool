import os
import subprocess
import warnings
from typing import Set

import setuptools
import torch
from packaging.version import Version, parse
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME

ROOT_DIR = os.path.dirname(__file__)
SUPPORTED_ARCHS = {"8.0", "8.6", "8.7", "8.9", "9.0"}

CXX_FLAGS = ["-g", "-O3", "-fopenmp", "-lgomp", "-std=c++17", "-DENABLE_BF16"]
NVCC_FLAGS = [
    "-O2",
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
]

ABI = 1 if torch._C._GLIBCXX_USE_CXX11_ABI else 0
CXX_FLAGS += [f"-D_GLIBCXX_USE_CXX11_ABI={ABI}"]
NVCC_FLAGS += [f"-D_GLIBCXX_USE_CXX11_ABI={ABI}"]

if CUDA_HOME is None:
    raise RuntimeError("Cannot find CUDA_HOME. CUDA must be available to build the package.")


def src(path: str) -> str:
    return os.path.join(ROOT_DIR, path)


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
    valid_archs = SUPPORTED_ARCHS.union({arch + "+PTX" for arch in SUPPORTED_ARCHS})
    arch_list = torch_arch_list.intersection(valid_archs)
    if not arch_list:
        raise RuntimeError(
            "None of the CUDA architectures in TORCH_CUDA_ARCH_LIST are supported. "
            f"Supported CUDA architectures are: {valid_archs}."
        )
    invalid_arch_list = torch_arch_list - valid_archs
    if invalid_arch_list:
        warnings.warn(
            f"Unsupported CUDA architectures {invalid_arch_list} are excluded. "
            f"Supported CUDA architectures are: {valid_archs}.",
            stacklevel=2,
        )
    return arch_list


compute_capabilities = get_torch_arch_list()
if not compute_capabilities:
    for device_idx in range(torch.cuda.device_count()):
        major, minor = torch.cuda.get_device_capability(device_idx)
        if major < 7:
            raise RuntimeError("GPUs with compute capability below 7.0 are not supported.")
        compute_capabilities.add(f"{major}.{minor}")

nvcc_cuda_version = get_nvcc_cuda_version(CUDA_HOME)
if not compute_capabilities:
    compute_capabilities = SUPPORTED_ARCHS.copy()
    if nvcc_cuda_version < Version("11.1"):
        compute_capabilities.remove("8.6")
    if nvcc_cuda_version < Version("11.8"):
        compute_capabilities.remove("8.9")
        compute_capabilities.remove("9.0")

if nvcc_cuda_version < Version("11.0"):
    raise RuntimeError("CUDA 11.0 or higher is required to build the package.")
if nvcc_cuda_version < Version("11.1"):
    if any(cc.startswith("8.6") for cc in compute_capabilities):
        raise RuntimeError("CUDA 11.1 or higher is required for compute capability 8.6.")
if nvcc_cuda_version < Version("11.8"):
    if any(cc.startswith("8.9") for cc in compute_capabilities):
        warnings.warn(
            "CUDA 11.8 or higher is required for compute capability 8.9. "
            "Targeting compute capability 8.0 instead.",
            stacklevel=2,
        )
        compute_capabilities = {
            cc for cc in compute_capabilities if not cc.startswith("8.9")
        }
        compute_capabilities.add("8.0+PTX")
    if any(cc.startswith("9.0") for cc in compute_capabilities):
        raise RuntimeError("CUDA 11.8 or higher is required for compute capability 9.0.")

for capability in compute_capabilities:
    num = capability[0] + capability[2]
    NVCC_FLAGS += ["-gencode", f"arch=compute_{num},code=sm_{num}"]
    if capability.endswith("+PTX"):
        NVCC_FLAGS += ["-gencode", f"arch=compute_{num},code=compute_{num}"]

if nvcc_cuda_version >= Version("11.2"):
    NVCC_FLAGS += ["--threads", str(min(os.cpu_count() or 1, 32))]

fine_grained_sparse_attention_extension = CUDAExtension(
    name="omniserve_backend.fused_attention_fine_grained_sparse",
    sources=[
        src("csrc/fused_attention/fused_attention_fine_grained/sparse_attention/fused_attention.cpp"),
        src("csrc/fused_attention/fused_attention_fine_grained/sparse_attention/decoderMaskedMultiheadAttention.cu"),
        src("csrc/fused_attention/fused_attention_fine_grained/fine_grained_common/update_kv_cache.cu"),
        src("csrc/fused_attention/common/input_metadata_helper.cu"),
    ],
    extra_compile_args={
        "cxx": CXX_FLAGS,
        "nvcc": NVCC_FLAGS,
    },
)

setuptools.setup(
    name="omniserve_backend_fine_grained_sparse_attention",
    version="0.1.0",
    packages=setuptools.find_packages(
        exclude=("benchmarks", "csrc", "docs", "examples", "tests")
    ),
    python_requires=">=3.8",
    ext_modules=[fine_grained_sparse_attention_extension],
    cmdclass={"build_ext": BuildExtension},
)
