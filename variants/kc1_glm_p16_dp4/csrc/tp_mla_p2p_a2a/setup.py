import os
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")

setup(
    name="_tp_mla_p2p_a2a",
    ext_modules=[
        CUDAExtension(
            name="_tp_mla_p2p_a2a",
            sources=["tp_mla_p2p_a2a.cu"],
            libraries=["cuda"],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": [
                    "-O3",
                    "-std=c++17",
                    "-gencode=arch=compute_90a,code=sm_90a",
                    "--use_fast_math",
                ],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
