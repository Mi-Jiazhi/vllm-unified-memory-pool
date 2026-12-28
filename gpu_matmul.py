#!/usr/bin/env python3
"""Continuously multiply two square matrices on each GPU assigned by torchrun."""

import argparse
import os
import random
import signal
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=8192, help="Matrix side length (default: 8192)")
    parser.add_argument("--local-rank", "--local_rank", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.size <= 0:
        parser.error("--size must be positive")

    import torch

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank or 0))
    visible_gpus = torch.cuda.device_count()
    if not 0 <= local_rank < visible_gpus:
        parser.error(f"rank {rank} needs CUDA device {local_rank}, but sees {visible_gpus} GPU(s)")

    stop_requested = False

    def request_stop(_signal_number, _frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    shape = (args.size, args.size)
    with torch.inference_mode():
        left = torch.randn(shape, device=device, dtype=torch.float16)
        right = torch.randn_like(left)
        output = torch.empty_like(left)
        print(f"[rank {rank}/{world_size}] {device}: FP16 {args.size} x {args.size}", flush=True)

        while not stop_requested:
            for _ in range(10000):
                torch.mm(left, right, out=output)
            # CUDA launches are asynchronous. Wait for all ten GEMMs before sleeping.
            torch.cuda.synchronize(device)
            if not stop_requested:
                time.sleep(random.uniform(0.1, 1))

    print(f"[rank {rank}/{world_size}] stopped", flush=True)


if __name__ == "__main__":
    main()
