# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-step dense FP8 block GEMM time of DeepSeek V3.2 (TP4) by backend.

Each (N, K) is weighted by its calls per decode step (61 MLA layers, 58 MoE
layers with a TP-sharded shared expert, 3 dense MLP layers); prints the
per-step sum for DeepGEMM, default-config Triton and CUTLASS at each M.

usage: dense_microbench.py OUT.json
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks/kernels/deepgemm"))
from benchmark_fp8_block_dense_gemm import benchmark_shape  # noqa: E402

SHAPES = [  # (name, N, K, calls per step)
    ("fused_qkv_a", 2112, 7168, 61),
    ("q_b", 6144, 1536, 61),
    ("indexer wq_b", 8192, 1536, 61),
    ("o_proj", 7168, 4096, 61),
    ("shared gate_up", 1024, 7168, 58),
    ("shared down", 7168, 512, 58),
    ("dense gate_up", 9216, 7168, 3),
    ("dense down", 7168, 4608, 3),
]
MS = [4, 8, 16, 32, 64, 96, 128]


def main() -> None:
    rows = []
    for m in MS:
        tot = {}
        for name, n, k, calls in SHAPES:
            r = benchmark_shape(m, n, k, warmup=50, repeat=2000)
            for impl, d in r["implementations"].items():
                tot[impl] = tot.get(impl, 0.0) + d["time_us"] * calls
            rows.append(
                {
                    "m": m,
                    "shape": name,
                    "n": n,
                    "k": k,
                    "calls": calls,
                    **{impl: d["time_us"] for impl, d in r["implementations"].items()},
                }
            )
        print(
            f"M={m:4d}  per-step ms: "
            + "  ".join(f"{impl} {v / 1000:.2f}" for impl, v in tot.items()),
            flush=True,
        )
    Path(sys.argv[1]).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
