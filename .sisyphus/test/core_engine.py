#!/usr/bin/env python3
"""Microbenchmark CTA wave quantization under a resident PK-like kernel.

This benchmark tests the mechanism suspected for LServe Unified KV slowdown:
a persistent kernel reserves a few SMs, while a target compute kernel launches
one heavy CTA per SM. On a 78-SM H20, a target grid of 78 CTAs is one wave
without PK, but becomes 74 + 4 CTAs when a PK-like kernel occupies 4 SMs.

The target kernel intentionally uses high dynamic shared memory so each CTA is
resident on at most one SM, matching the scheduling shape of the profiled
`nvjet_tst_*` kernels more closely than a plain torch.mm microbenchmark.

Example:
  python .sisyphus/test/tma_bench/run_pk_wave_quantization_bench.py \
    --device 0 \
    --target-grids 74 78 79 \
    --pk-blocks 4 \
    --target-smem-kib 220 \
    --pk-smem-kib 120
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


def build_extension(verbose: bool = False):
    this_dir = Path(__file__).resolve().parent
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0")
    return load(
        name="pk_wave_quantization_bench",
        sources=[str(this_dir / "pk_wave_quantization_bench.cu")],
        extra_cflags=["-O3"],
        extra_cuda_cflags=[
            "-O3",
            "--use_fast_math",
            "-lineinfo",
            "-gencode=arch=compute_90,code=sm_90",
        ],
        verbose=verbose,
    )


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def summarize(samples: list[float]) -> dict[str, float]:
    return {
        "median_ms": statistics.median(samples),
        "mean_ms": statistics.fmean(samples),
        "p90_ms": percentile(samples, 0.90),
        "min_ms": min(samples),
        "max_ms": max(samples),
    }


def time_target(
    mod,
    *,
    out: torch.Tensor,
    grid_blocks: int,
    threads: int,
    smem_bytes: int,
    iters: int,
    warmup: int,
    repeat: int,
    stream: torch.cuda.Stream,
) -> list[float]:
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            mod.launch_target(out, grid_blocks, threads, smem_bytes, iters)
    torch.cuda.synchronize(out.device)

    samples: list[float] = []
    for _ in range(repeat):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        while True:
            with torch.cuda.stream(stream):
                start.record()
                mod.launch_target(out, grid_blocks, threads, smem_bytes, iters)
                end.record()
        torch.cuda.synchronize(out.device)
        samples.append(float(start.elapsed_time(end)))
    return samples


def start_pk(
    mod,
    *,
    device: int,
    pk_blocks: int,
    pk_threads: int,
    pk_smem_bytes: int,
    pk_spin_iters: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.cuda.Stream]:
    stop = torch.zeros(1, dtype=torch.int32, device=f"cuda:{device}")
    heartbeat = torch.zeros(pk_blocks, dtype=torch.int64, device=f"cuda:{device}")
    pk_stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(pk_stream):
        mod.launch_pk(
            stop,
            heartbeat,
            pk_blocks,
            pk_threads,
            pk_smem_bytes,
            pk_spin_iters,
        )
    # Give the resident kernel time to start before target launches are timed.
    time.sleep(0.10)
    return stop, heartbeat, pk_stream


def stop_pk(stop: torch.Tensor) -> None:
    stop.fill_(1)
    torch.cuda.synchronize(stop.device)


def run_case(
    mod,
    *,
    label: str,
    grids: list[int],
    out: torch.Tensor,
    target_threads: int,
    target_smem_bytes: int,
    target_iters: int,
    warmup: int,
    repeat: int,
    stream: torch.cuda.Stream,
) -> dict[str, dict[str, float]]:
    results: dict[str, dict[str, float]] = {}
    for grid in grids:
        samples = time_target(
            mod,
            out=out,
            grid_blocks=grid,
            threads=target_threads,
            smem_bytes=target_smem_bytes,
            iters=target_iters,
            warmup=warmup,
            repeat=repeat,
            stream=stream,
        )
        results[str(grid)] = summarize(samples)
        print(
            f"{label:>6} grid={grid:>3} "
            f"median={results[str(grid)]['median_ms']:.3f} ms "
            f"mean={results[str(grid)]['mean_ms']:.3f} ms "
            f"p90={results[str(grid)]['p90_ms']:.3f} ms",
            flush=True,
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test grid-size wave quantization under a resident PK kernel."
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--target-grids", type=int, nargs="+", default=[74, 78, 79])
    parser.add_argument("--target-threads", type=int, default=384)
    parser.add_argument("--target-smem-kib", type=int, default=220)
    parser.add_argument("--target-iters", type=int, default=200000)
    parser.add_argument("--pk-blocks", type=int, default=4)
    parser.add_argument("--pk-threads", type=int, default=128)
    parser.add_argument(
        "--pk-smem-kib",
        type=int,
        default=120,
        help=(
            "Dynamic shared memory per PK block. Default is large enough to "
            "force one resident PK block per occupied SM; use 16 to mimic a "
            "lighter PK block."
        ),
    )
    parser.add_argument("--pk-spin-iters", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument("--json-output", type=Path, default=None)
    parser.add_argument("--verbose-build", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    if torch.cuda.device_count() <= args.device:
        raise RuntimeError(f"CUDA device {args.device} is not visible")
    major, minor = torch.cuda.get_device_capability(args.device)
    if major < 9:
        raise RuntimeError(
            f"This benchmark is intended for Hopper-class GPUs; got sm_{major}{minor}"
        )
    if args.target_threads != 384:
        raise ValueError("target kernel currently expects --target-threads=384")

    torch.cuda.set_device(args.device)
    mod = build_extension(verbose=args.verbose_build)
    sm_count = int(mod.get_sm_count(args.device))
    max_smem = int(mod.get_max_optin_shared_memory(args.device))
    target_smem_bytes = args.target_smem_kib * 1024
    pk_smem_bytes = args.pk_smem_kib * 1024
    if target_smem_bytes > max_smem:
        raise ValueError(
            f"target smem {target_smem_bytes} exceeds opt-in max {max_smem}"
        )
    if pk_smem_bytes > max_smem:
        raise ValueError(f"PK smem {pk_smem_bytes} exceeds opt-in max {max_smem}")

    max_grid = max(args.target_grids)
    out = torch.empty(max_grid, dtype=torch.int64, device=f"cuda:{args.device}")
    compute_stream = torch.cuda.Stream(device=args.device)

    print(
        json.dumps(
            {
                "device": args.device,
                "device_name": torch.cuda.get_device_name(args.device),
                "sm_count": sm_count,
                "max_optin_shared_memory_bytes": max_smem,
                "target_grids": args.target_grids,
                "target_threads": args.target_threads,
                "target_smem_bytes": target_smem_bytes,
                "target_iters": args.target_iters,
                "pk_blocks": args.pk_blocks,
                "pk_threads": args.pk_threads,
                "pk_smem_bytes": pk_smem_bytes,
                "pk_spin_iters": args.pk_spin_iters,
                "warmup": args.warmup,
                "repeat": args.repeat,
            },
            indent=2,
        ),
        flush=True,
    )

    results: dict[str, object] = {
        "metadata": {
            "device": args.device,
            "device_name": torch.cuda.get_device_name(args.device),
            "sm_count": sm_count,
            "max_optin_shared_memory_bytes": max_smem,
            "target_grids": args.target_grids,
            "target_threads": args.target_threads,
            "target_smem_bytes": target_smem_bytes,
            "target_iters": args.target_iters,
            "pk_blocks": args.pk_blocks,
            "pk_threads": args.pk_threads,
            "pk_smem_bytes": pk_smem_bytes,
            "pk_spin_iters": args.pk_spin_iters,
            "warmup": args.warmup,
            "repeat": args.repeat,
        }
    }

    print("\n== No resident PK ==", flush=True)
    results["no_pk"] = run_case(
        mod,
        label="no_pk",
        grids=args.target_grids,
        out=out,
        target_threads=args.target_threads,
        target_smem_bytes=target_smem_bytes,
        target_iters=args.target_iters,
        warmup=args.warmup,
        repeat=args.repeat,
        stream=compute_stream,
    )

    print("\n== Resident PK enabled ==", flush=True)
    stop, _heartbeat, _pk_stream = start_pk(
        mod,
        device=args.device,
        pk_blocks=args.pk_blocks,
        pk_threads=args.pk_threads,
        pk_smem_bytes=pk_smem_bytes,
        pk_spin_iters=args.pk_spin_iters,
    )
    try:
        results["with_pk"] = run_case(
            mod,
            label="withpk",
            grids=args.target_grids,
            out=out,
            target_threads=args.target_threads,
            target_smem_bytes=target_smem_bytes,
            target_iters=args.target_iters,
            warmup=args.warmup,
            repeat=args.repeat,
            stream=compute_stream,
        )
    finally:
        stop_pk(stop)

    print("\n== Ratios: with_pk / no_pk median ==", flush=True)
    ratios: dict[str, float] = {}
    for grid in args.target_grids:
        key = str(grid)
        no_pk = results["no_pk"][key]["median_ms"]  # type: ignore[index]
        with_pk = results["with_pk"][key]["median_ms"]  # type: ignore[index]
        ratio = float(with_pk) / float(no_pk)
        ratios[key] = ratio
        print(f"grid={grid:>3} ratio={ratio:.3f}", flush=True)
    results["median_ratios_with_pk_over_no_pk"] = ratios

    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nWrote JSON results to {args.json_output}", flush=True)


if __name__ == "__main__":
    main()
