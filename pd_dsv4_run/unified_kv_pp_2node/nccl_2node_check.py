"""Two-node NCCL self check: one process per node on GPU 0, all_reduce and send/recv of a 1 GiB bf16 tensor."""

import os
import socket
import time

import torch
import torch.distributed as dist

NUMEL = 512 * 1024 * 1024  # 1 GiB of bf16
ITERS = 10


def bench(name: str, fn, nbytes: int) -> None:
    fn()
    torch.cuda.synchronize()
    dist.barrier()
    t0 = time.perf_counter()
    for _ in range(ITERS):
        fn()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / ITERS
    print(f'[rank {dist.get_rank()}] {name}: {dt * 1e3:.1f} ms/iter, {nbytes / dt / 1e9:.2f} GB/s', flush=True)


def main() -> None:
    dist.init_process_group('nccl')
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', 0)))
    print(f'[rank {rank}] host={socket.gethostname()} world={world} dev={torch.cuda.get_device_name()}', flush=True)

    x = torch.full((NUMEL,), float(rank + 1), dtype=torch.bfloat16, device='cuda')
    ok = True

    def allreduce() -> None:
        x.fill_(rank + 1)
        dist.all_reduce(x)

    bench('all_reduce', allreduce, x.numel() * x.element_size())
    expect = sum(r + 1 for r in range(world))
    if not torch.all(x == expect).item():
        ok = False
        print(f'[rank {rank}] all_reduce MISMATCH: expected {expect}, got {x[:4].tolist()}', flush=True)

    buf = torch.empty_like(x)

    def sendrecv() -> None:
        if rank == 0:
            x.fill_(7)
            dist.send(x, dst=1)
        else:
            dist.recv(buf, src=0)

    bench('send/recv 0->1', sendrecv, x.numel() * x.element_size())
    if rank == 1 and not torch.all(buf == 7).item():
        ok = False
        print(f'[rank {rank}] send/recv MISMATCH: got {buf[:4].tolist()}', flush=True)

    flag = torch.tensor([1 if ok else 0], device='cuda')
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    print(f'[rank {rank}] RESULT {"PASS" if flag.item() == 1 else "FAIL"}', flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
