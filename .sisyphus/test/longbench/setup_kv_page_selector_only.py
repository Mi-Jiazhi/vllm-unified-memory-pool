"""Build only the OmniServe KV page selector CUDA extension.

This helper avoids rebuilding unrelated OmniServe extensions while debugging
``omniserve_backend.fused_attention_selector``.
"""

import os
import subprocess
import warnings
from pathlib import Path
from typing import Set

import setuptools
import torch
from packaging.version import Version, parse
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME


def get_nvcc_cuda_version(cuda_dir: str) -> Version:
    """Return the CUDA toolkit version reported by nvcc."""
    nvcc_output = subprocess.check_output(
        [cuda_dir + "/bin/nvcc", "-V"],
        universal_newlines=True,
    )
    output = nvcc_output.split()
    release_idx = output.index("release") + 1
    return parse(output[release_idx].split(",")[0])


def get_torch_arch_list() -> Set[str]:
    """Parse and validate TORCH_CUDA_ARCH_LIST when the caller provides one."""
    env_arch_list = os.environ.get("TORCH_CUDA_ARCH_LIST")
    if env_arch_list is None:
        return set()

    torch_arch_list = set(env_arch_list.replace(" ", ";").split(";")) - {""}
    if not torch_arch_list:
        return set()

    valid_archs = SUPPORTED_ARCHS.union({arch + "+PTX" for arch in SUPPORTED_ARCHS})
    arch_list = torch_arch_list.intersection(valid_archs)
    if not arch_list:
        raise RuntimeError(
            "None of the CUDA architectures in `TORCH_CUDA_ARCH_LIST` env "
            f"variable ({env_arch_list}) is supported. "
            f"Supported CUDA architectures are: {valid_archs}."
        )

    invalid_archs = torch_arch_list - valid_archs
    if invalid_archs:
        warnings.warn(
            f"Unsupported CUDA architectures ({invalid_archs}) are excluded "
            "from the `TORCH_CUDA_ARCH_LIST` env variable "
            f"({env_arch_list}). Supported CUDA architectures are: {valid_archs}."
        )

    return arch_list


def source(path: str) -> str:
    """Resolve one extension source file under the OmniServe kernels tree."""
    return str(KERNELS_DIR / path)


REPO_ROOT = Path(__file__).resolve().parents[3]
KERNELS_DIR = REPO_ROOT / "Lserve" / "omniserve" / "kernels"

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
    "--threads=32",
]

ABI = 1 if torch._C._GLIBCXX_USE_CXX11_ABI else 0
CXX_FLAGS += [f"-D_GLIBCXX_USE_CXX11_ABI={ABI}"]
NVCC_FLAGS += [f"-D_GLIBCXX_USE_CXX11_ABI={ABI}"]

if CUDA_HOME is None:
    raise RuntimeError("Cannot find CUDA_HOME. CUDA must be available to build.")

compute_capabilities = get_torch_arch_list()
if not compute_capabilities:
    device_count = torch.cuda.device_count()
    for i in range(device_count):
        major, minor = torch.cuda.get_device_capability(i)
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
            "Targeting compute capability 8.0 instead."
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
    num_threads = min(os.cpu_count() or 1, 32)
    NVCC_FLAGS = [flag for flag in NVCC_FLAGS if not flag.startswith("--threads")]
    NVCC_FLAGS += ["--threads", str(num_threads)]

selector_extension = CUDAExtension(
    name="omniserve_backend.fused_attention_selector",
    sources=[
        source(
            "csrc/fused_attention/sparse_utils/KVPageSelector/"
            "fused_kv_page_selector.cpp"
        ),
        source(
            "csrc/fused_attention/sparse_utils/KVPageSelector/"
            "KVPageSelector.cu"
        ),
    ],
    extra_compile_args={
        "cxx": CXX_FLAGS,
        "nvcc": NVCC_FLAGS,
    },
)

setuptools.setup(
    name="omniserve_backend_kv_page_selector_only",
    version="0.0.0",
    ext_modules=[selector_extension],
    cmdclass={"build_ext": BuildExtension},
)
