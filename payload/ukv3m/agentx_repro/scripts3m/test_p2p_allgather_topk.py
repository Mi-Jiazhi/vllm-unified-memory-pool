#!/usr/bin/env python3
"""4-GPU unit test & microbenchmark for Decode TP Batch-Split Indexer p2p_allgather_i32."""
from __future__ import annotations

import os
import sys
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


class _FakeTPGroup:
    def __init__(self, rank: int, world_size: int, cpu_group: dist.ProcessGroup):
        self.rank_in_group = rank
        self.world_size = world_size
        self.ranks = list(range(world_size))
        self.cpu_group = cpu_group

    def all_gather(self, tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
        out_list = [torch.empty_like(tensor) for _ in range(self.world_size)]
        dist.all_gather(out_list, tensor)
        return torch.cat(out_list, dim=dim)


def _worker(rank: int, world_size: int, port: int, nvls_mode: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["UNIFIED_KV_NVLS_TOPK_MULTIMEM"] = nvls_mode
    torch.cuda.set_device(rank)

    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    cpu_group = dist.new_group(ranks=list(range(world_size)), backend="gloo")
    tp_group = _FakeTPGroup(rank, world_size, cpu_group)

    from vllm.v1.unified_kv.nvls_p2p_bcast import (
        allgather_topk_with_fallback,
        compute_decode_tp_shard,
        ensure_nvls_p2p_bcast,
        p2p_allgather_topk,
        p2p_broadcast_topk,
    )

    chan = ensure_nvls_p2p_bcast(tp_group)
    assert chan is not None, f"rank {rank}: ensure_nvls_p2p_bcast returned None"
    assert hasattr(chan.ext, "p2p_allgather_i32"), "missing p2p_allgather_i32"
    if nvls_mode == "1":
        assert chan.mc_payload_ptr != 0 and chan.local_payload_ptr != 0, (
            f"rank {rank}: expected NVLS multicast pointers, got "
            f"mc={chan.mc_payload_ptr} local={chan.local_payload_ptr}"
        )
    else:
        assert chan.mc_payload_ptr == 0

    # 1. Exhaustive eager correctness sweep across bs x next_n (plus interleaved bcast)
    batch_sizes = [1, 2, 3, 4, 5, 7, 8, 12, 16, 24, 32, 48]
    next_ns = [1, 2, 3]
    topk = 2048

    for bs in batch_sizes:
        for next_n in next_ns:
            total_rows = bs * next_n
            # Deterministic reference tensor identical on all ranks
            ref = (
                torch.arange(total_rows * topk, dtype=torch.int32, device=f"cuda:{rank}")
                .view(total_rows, topk)
                + (bs * 1000 + next_n * 100)
            )
            req_start, req_end, active = compute_decode_tp_shard(
                bs, rank, world_size, min_reqs=2, enabled=True
            )
            buf = torch.full_like(ref, -777 - rank)
            if not active:
                # Test interleaved p2p_broadcast_topk on bs=1
                if rank == 0:
                    buf.copy_(ref)
                ok = p2p_broadcast_topk(buf, tp_group)
                assert ok, f"p2p_broadcast_topk failed at bs={bs}"
            else:
                tok_start = req_start * next_n
                tok_end = req_end * next_n
                local_rows = tok_end - tok_start
                if local_rows > 0:
                    buf[tok_start:tok_end].copy_(ref[tok_start:tok_end])
                ok = p2p_allgather_topk(
                    buf,
                    tok_start * topk,
                    local_rows * topk,
                    tp_group,
                    use_pdl=False,
                )
                assert ok, f"p2p_allgather_topk failed at bs={bs} next_n={next_n}"
            torch.cuda.synchronize()
            assert torch.equal(buf, ref), (
                f"MISMATCH nvls={nvls_mode} rank={rank} bs={bs} next_n={next_n} "
                f"active={active} shard=[{req_start},{req_end})"
            )

    # 2. Odd unaligned topk (tests scalar multimem.st / scalar recv path)
    for bs in [2, 5, 8]:
        topk_odd = 2049
        ref = torch.arange(bs * topk_odd, dtype=torch.int32, device=f"cuda:{rank}").view(
            bs, topk_odd
        )
        req_start, req_end, _ = compute_decode_tp_shard(
            bs, rank, world_size, min_reqs=2, enabled=True
        )
        buf = torch.full_like(ref, -999)
        if req_end > req_start:
            buf[req_start:req_end].copy_(ref[req_start:req_end])
        ok = p2p_allgather_topk(
            buf, req_start * topk_odd, (req_end - req_start) * topk_odd, tp_group
        )
        assert ok
        torch.cuda.synchronize()
        assert torch.equal(buf, ref), f"ODD TOPK MISMATCH rank={rank} bs={bs}"

    # 3. NCCL fallback path correctness (use_p2p=False)
    for bs in [2, 5, 8, 24]:
        for next_n in [1, 2]:
            total_rows = bs * next_n
            ref = torch.arange(
                total_rows * topk, dtype=torch.int32, device=f"cuda:{rank}"
            ).view(total_rows, topk)
            req_start, req_end, _ = compute_decode_tp_shard(
                bs, rank, world_size, min_reqs=2, enabled=True
            )
            buf = torch.full_like(ref, -555)
            tok_start, tok_end = req_start * next_n, req_end * next_n
            if tok_end > tok_start:
                buf[tok_start:tok_end].copy_(ref[tok_start:tok_end])
            allgather_topk_with_fallback(
                buf,
                batch_size=bs,
                next_n=next_n,
                req_start=req_start,
                req_end=req_end,
                tp_group=tp_group,
                use_p2p=False,
            )
            torch.cuda.synchronize()
            assert torch.equal(buf, ref), f"NCCL FALLBACK MISMATCH rank={rank} bs={bs}"

    # 4. CUDA Graph capture + 1000x replay + latency benchmark
    for bs, next_n in [(4, 1), (12, 1), (24, 1), (24, 2), (32, 1), (48, 1)]:
        total_rows = bs * next_n
        req_start, req_end, _ = compute_decode_tp_shard(
            bs, rank, world_size, min_reqs=2, enabled=True
        )
        tok_start = req_start * next_n
        tok_end = req_end * next_n
        local_rows = tok_end - tok_start

        buf = torch.zeros((total_rows, topk), dtype=torch.int32, device=f"cuda:{rank}")
        # Warmup outside capture
        for _ in range(8):
            p2p_allgather_topk(buf, tok_start * topk, local_rows * topk, tp_group)
        torch.cuda.synchronize()
        dist.barrier()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            ok = p2p_allgather_topk(
                buf, tok_start * topk, local_rows * topk, tp_group, use_pdl=False
            )
            assert ok

        # Verify correctness on 10 distinct data patterns replayed through graph
        for it in range(10):
            ref = (
                torch.arange(
                    total_rows * topk, dtype=torch.int32, device=f"cuda:{rank}"
                ).view(total_rows, topk)
                ^ (it * 0x12345 + bs * 17)
            )
            buf.fill_(-12345)
            if local_rows > 0:
                buf[tok_start:tok_end].copy_(ref[tok_start:tok_end])
            g.replay()
            torch.cuda.synchronize()
            assert torch.equal(buf, ref), (
                f"GRAPH MISMATCH nvls={nvls_mode} rank={rank} bs={bs} next_n={next_n} it={it}"
            )

        # 1000x replay timing (both per-replay and 61-calls-per-graph)
        iters = 1000
        dist.barrier()
        torch.cuda.synchronize()
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        for _ in range(iters):
            g.replay()
        end_ev.record()
        torch.cuda.synchronize()
        elapsed_us = start_ev.elapsed_time(end_ev) * 1000.0 / iters

        g61 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g61):
            for _ in range(61):
                p2p_allgather_topk(
                    buf, tok_start * topk, local_rows * topk, tp_group, use_pdl=False
                )
        dist.barrier()
        torch.cuda.synchronize()
        start_ev.record()
        for _ in range(20):
            g61.replay()
        end_ev.record()
        torch.cuda.synchronize()
        in_graph_us = start_ev.elapsed_time(end_ev) * 1000.0 / (20 * 61)
        dist.barrier()
        if rank == 0:
            kb = total_rows * topk * 4 / 1024.0
            print(
                f"[PASS nvls={nvls_mode}] graph 1000x bs={bs:2d} next_n={next_n} "
                f"(rows={total_rows:3d}, total={kb:6.1f} KB, local={local_rows:2d} rows): "
                f"single={elapsed_us:5.2f} us | in-61L-graph={in_graph_us:5.2f} us/layer "
                f"(61L={in_graph_us * 61 / 1000.0:.3f} ms)",
                flush=True,
            )

    dist.barrier()
    dist.destroy_process_group()


def main() -> None:
    world_size = 4
    for nvls_mode, port in [("1", 29611), ("0", 29612)]:
        print(f"=== Testing p2p_allgather_i32 (TP={world_size}, nvls_multimem={nvls_mode}) ===", flush=True)
        mp.spawn(_worker, args=(world_size, port, nvls_mode), nprocs=world_size, join=True)
    print("ALL TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
