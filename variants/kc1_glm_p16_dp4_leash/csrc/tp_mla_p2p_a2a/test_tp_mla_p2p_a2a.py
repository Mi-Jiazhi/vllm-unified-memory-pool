import math
import os
import sys
import torch
import torch.distributed as dist

sys.path.insert(0, "/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4")
import importlib.util

_SO_PATH = "/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4/vllm/v1/unified_kv/_tp_mla_p2p_a2a.so"
spec = importlib.util.spec_from_file_location("_tp_mla_p2p_a2a", _SO_PATH)
ext = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ext)

from vllm.v1.attention.ops.flashmla import flash_mla_with_kvcache, get_mla_metadata


def compute_shard_starts(T: int, world_size: int) -> list[int]:
    base, rem = divmod(T, world_size)
    starts = [0]
    cur = 0
    for r in range(world_size):
        cur += base + (1 if r < rem else 0)
        starts.append(cur)
    return starts


class P2pChannel:
    def __init__(self, group, device_idx: int, slot_stride_bytes: int = 10 * 1024 * 1024):
        self.group = group
        self.rank = dist.get_rank(group)
        self.world_size = dist.get_world_size(group)
        self.device = device_idx
        self.slot_stride_bytes = slot_stride_bytes

        ctrl_bytes = ext.control_bytes()
        buf_bytes = ext.num_slots() * slot_stride_bytes
        self.local_ctrl = ext.alloc_device(ctrl_bytes, device_idx)
        self.local_buf = ext.alloc_device(buf_bytes, device_idx)

        ctrl_h, ctrl_off, _ = ext.export_region(self.local_ctrl)
        buf_h, buf_off, _ = ext.export_region(self.local_buf)

        gathered = [None] * self.world_size
        dist.all_gather_object(gathered, (ctrl_h, ctrl_off, buf_h, buf_off), group=group)

        self.peer_ctrls = []
        self.peer_bufs = []
        for p in range(self.world_size):
            if p == self.rank:
                self.peer_ctrls.append(self.local_ctrl)
                self.peer_bufs.append(self.local_buf)
            else:
                c_h, c_off, b_h, b_off = gathered[p]
                self.peer_ctrls.append(ext.open_region(c_h, c_off, device_idx))
                self.peer_bufs.append(ext.open_region(b_h, b_off, device_idx))
        dist.barrier(group)

    def head_to_batch(self, src, dst, shard_starts, num_ctas=16):
        ext.p2p_mla_head_to_batch_bf16(
            src, dst, shard_starts, self.rank, self.world_size,
            self.local_ctrl, self.peer_ctrls,
            self.local_buf, self.peer_bufs,
            self.slot_stride_bytes, num_ctas,
        )

    def batch_to_head(self, src, dst, shard_starts, num_ctas=16):
        ext.p2p_mla_batch_to_head_bf16(
            src, dst, shard_starts, self.rank, self.world_size,
            self.local_ctrl, self.peer_ctrls,
            self.local_buf, self.peer_bufs,
            self.slot_stride_bytes, num_ctas,
        )

    def close(self):
        ext.free_device(self.local_ctrl)
        ext.free_device(self.local_buf)


def ref_head_to_batch(src, shard_starts, group):
    world_size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    T, H_local, D = src.shape
    send_splits = [shard_starts[p + 1] - shard_starts[p] for p in range(world_size)]
    T_r = send_splits[rank]
    recv_splits = [T_r] * world_size
    send_buf = src.contiguous()
    recv_buf = torch.empty((world_size * T_r, H_local, D), dtype=src.dtype, device=src.device)
    dist.all_to_all_single(recv_buf, send_buf, output_split_sizes=recv_splits, input_split_sizes=send_splits, group=group)
    # recv_buf is (world_size, T_r, H_local, D) -> transpose to (T_r, world_size, H_local, D)
    return recv_buf.view(world_size, T_r, H_local, D).transpose(0, 1).contiguous().view(T_r, world_size * H_local, D)


def ref_batch_to_head(src, shard_starts, H_local, group):
    world_size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    T = shard_starts[-1]
    T_r = shard_starts[rank + 1] - shard_starts[rank]
    D = src.shape[-1]
    send_buf = src.view(T_r, world_size, H_local, D).transpose(0, 1).contiguous().view(world_size * T_r, H_local, D)
    send_splits = [T_r] * world_size
    recv_splits = [shard_starts[p + 1] - shard_starts[p] for p in range(world_size)]
    recv_buf = torch.empty((T, H_local, D), dtype=src.dtype, device=src.device)
    dist.all_to_all_single(recv_buf, send_buf, output_split_sizes=recv_splits, input_split_sizes=send_splits, group=group)
    return recv_buf


def run_bitwise_tests(chan, rank, group_tag):
    device = torch.device(f"cuda:{chan.device}")
    torch.manual_seed(1234 + rank * 77)
    for H_local in [16, 32]:
        for D in [576, 512]:
            for strided in [False, True]:
                for T in [2, 3, 4, 5, 7, 8, 12, 16, 20, 24, 31, 32, 48, 64]:
                    starts = compute_shard_starts(T, chan.world_size)
                    T_r = starts[chan.rank + 1] - starts[chan.rank]
                    if strided:
                        full_src = torch.randn((T, 64, D), dtype=torch.bfloat16, device=device)
                        src = full_src[:, :H_local, :]
                        full_out = torch.zeros((T, 64, D), dtype=torch.bfloat16, device=device)
                        out_b2h = full_out[:, :H_local, :]
                    else:
                        src = torch.randn((T, H_local, D), dtype=torch.bfloat16, device=device)
                        out_b2h = torch.empty((T, H_local, D), dtype=torch.bfloat16, device=device)

                    dst_h2b = torch.empty((T_r, chan.world_size * H_local, D), dtype=torch.bfloat16, device=device)
                    chan.head_to_batch(src, dst_h2b, starts, num_ctas=16)
                    ref_h2b = ref_head_to_batch(src, starts, chan.group)
                    assert torch.equal(dst_h2b, ref_h2b), f"[{group_tag}] H2B mismatch T={T} H={H_local} D={D} strided={strided}"

                    chan.batch_to_head(dst_h2b, out_b2h, starts, num_ctas=16)
                    ref_b2h = ref_batch_to_head(ref_h2b, starts, H_local, chan.group)
                    assert torch.equal(out_b2h, ref_b2h), f"[{group_tag}] B2H mismatch T={T} H={H_local} D={D} strided={strided}"
                    assert torch.equal(out_b2h, src), f"[{group_tag}] roundtrip mismatch T={T}"
    torch.cuda.synchronize()
    dist.barrier(chan.group)
    if rank == 0:
        print(f"[PASS] Bitwise accuracy ({group_tag}): all T/H_local/D/strided = 0 ULP exact match!")


def run_cudagraph_stress(chan, rank, group_tag):
    device = torch.device(f"cuda:{chan.device}")
    T, H_local = 24, 16
    starts = compute_shard_starts(T, chan.world_size)
    T_r = starts[chan.rank + 1] - starts[chan.rank]
    q_in = torch.randn((T, H_local, 576), dtype=torch.bfloat16, device=device)
    q_sh = torch.empty((T_r, chan.world_size * H_local, 576), dtype=torch.bfloat16, device=device)
    o_out = torch.empty((T, H_local, 512), dtype=torch.bfloat16, device=device)

    ref_q = ref_head_to_batch(q_in, starts, chan.group)
    ref_o = ref_batch_to_head(ref_q[:, :, :512].contiguous(), starts, H_local, chan.group)

    # Warmup
    for _ in range(4):
        chan.head_to_batch(q_in, q_sh, starts, num_ctas=16)
        chan.batch_to_head(q_sh[:, :, :512].contiguous(), o_out, starts, num_ctas=16)
    torch.cuda.synchronize()
    dist.barrier(chan.group)

    o_sh = q_sh[:, :, :512].contiguous()
    # Capture 80 pairs = 160 kernel launches in ONE CUDA Graph
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(80):
            chan.head_to_batch(q_in, q_sh, starts, num_ctas=16)
            chan.batch_to_head(o_sh, o_out, starts, num_ctas=16)
    torch.cuda.synchronize()
    dist.barrier(chan.group)

    # Replay 2000 times -> 320,000 ring steps (80,000 ring wraps)
    o_sh.copy_(ref_q[:, :, :512])
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(2000):
        g.replay()
    end.record()
    torch.cuda.synchronize()
    dist.barrier(chan.group)

    assert torch.equal(q_sh, ref_q), f"[{group_tag}] Graph stress q_sh mismatch!"
    assert torch.equal(o_out, ref_o), f"[{group_tag}] Graph stress o_out mismatch!"
    avg_pair_us = start.elapsed_time(end) * 1000.0 / (2000 * 80)
    if rank == 0:
        print(f"[PASS] Full-Step CUDA Graph Stress ({group_tag}): 80 pairs x 2000 replays = 320k ops, bitwise exact, avg pair (H2B+B2H) = {avg_pair_us:.2f} us!")


def bench_cta_sweep(group, rank, device_idx, group_tag):
    device = torch.device(f"cuda:{device_idx}")
    if rank == 0:
        print(f"\n=== CTA Sweep Microbenchmark ({group_tag}, bf16 D=576 H2B / D=512 B2H) ===")
    for num_ctas in [4, 8, 16, 32]:
        chan = P2pChannel(group, device_idx)
        row_str = f"  CTAs={num_ctas:>2}:"
        for H_local, T in [(16, 16), (16, 32), (32, 16), (32, 32)]:
            starts = compute_shard_starts(T, chan.world_size)
            T_r = starts[chan.rank + 1] - starts[chan.rank]
            q_in = torch.randn((T, H_local, 576), dtype=torch.bfloat16, device=device)
            q_sh = torch.empty((T_r, chan.world_size * H_local, 576), dtype=torch.bfloat16, device=device)
            o_sh = torch.randn((T_r, chan.world_size * H_local, 512), dtype=torch.bfloat16, device=device)
            o_out = torch.empty((T, H_local, 512), dtype=torch.bfloat16, device=device)

            g_h = torch.cuda.CUDAGraph()
            g_b = torch.cuda.CUDAGraph()
            for _ in range(10):
                chan.head_to_batch(q_in, q_sh, starts, num_ctas=num_ctas)
                chan.batch_to_head(o_sh, o_out, starts, num_ctas=num_ctas)
            torch.cuda.synchronize()
            dist.barrier(group)

            with torch.cuda.graph(g_h):
                for _ in range(40):
                    chan.head_to_batch(q_in, q_sh, starts, num_ctas=num_ctas)
            with torch.cuda.graph(g_b):
                for _ in range(40):
                    chan.batch_to_head(o_sh, o_out, starts, num_ctas=num_ctas)
            torch.cuda.synchronize()
            dist.barrier(group)

            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(50):
                g_h.replay()
            e.record()
            torch.cuda.synchronize()
            us_h = s.elapsed_time(e) * 1000.0 / (50 * 40)

            dist.barrier(group)
            s.record()
            for _ in range(50):
                g_b.replay()
            e.record()
            torch.cuda.synchronize()
            us_b = s.elapsed_time(e) * 1000.0 / (50 * 40)
            row_str += f" | H={H_local},T={T}: {us_h:.2f}+{us_b:.2f}={us_h+us_b:.2f}us"
        if rank == 0:
            print(row_str)
        dist.barrier(group)
        chan.close()


def bench_e2e_layer(chan_tp4, chan_tp2, global_rank, device_idx, num_ctas=16):
    device = torch.device(f"cuda:{device_idx}")
    K, num_blocks, block_size, staging_blocks = 2048, 2048, 64, 256
    local_len, remote_len = 512, 1536
    local_cache = torch.randint(0, 64, (num_blocks, block_size, 1, 656), dtype=torch.uint8, device=device)
    staging = torch.randint(0, 64, (staging_blocks, block_size, 1, 656), dtype=torch.uint8, device=device)
    wait_buf = torch.tensor([1, 1, 0], dtype=torch.int32, device=device)
    wait = (wait_buf.data_ptr(), wait_buf.data_ptr() + 4, wait_buf.data_ptr() + 8, 1000000, 99)

    def _run_e2e(T, H_local, chan, h_q_sharded):
        starts = compute_shard_starts(T, chan.world_size) if chan is not None else [0, T]
        t_s = starts[chan.rank] if chan is not None else 0
        t_e = starts[chan.rank + 1] if chan is not None else T
        T_r = t_e - t_s

        q_full = torch.randn((T, 64, 576), dtype=torch.bfloat16, device=device)
        q_local = q_full[:, :H_local, :]
        out_full = torch.empty((T, 1, 64, 512), dtype=torch.bfloat16, device=device)
        out_local = out_full.squeeze(1)[:, :H_local, :]

        local_idx = torch.full((T, 1, K), -1, dtype=torch.int32, device=device)
        remote_idx = torch.full((T, 1, K), -1, dtype=torch.int32, device=device)
        local_idx[:, :, :local_len] = torch.randint(0, num_blocks * block_size, (T, 1, local_len), dtype=torch.int32, device=device)
        remote_idx[:, :, :remote_len] = torch.randint(0, staging_blocks * block_size, (T, 1, remote_len), dtype=torch.int32, device=device)
        local_lens = torch.full((T,), local_len, dtype=torch.int32, device=device)
        remote_lens = torch.full((T,), remote_len, dtype=torch.int32, device=device)

        if chan is None:
            meta = get_mla_metadata()[0]
            q4 = q_full.unsqueeze(1)
            flash_mla_with_kvcache(
                q=q4, k_cache=local_cache, block_table=None, cache_seqlens=None,
                head_dim_v=512, tile_scheduler_metadata=meta, is_fp8_kvcache=True,
                indices=local_idx, softmax_scale=576 ** -0.5, topk_length=None,
                extra_k_cache=staging, extra_indices_in_kvcache=remote_idx,
                extra_topk_length=remote_lens, out=out_full, extra_kv_wait=None,
            )
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(20):
                    flash_mla_with_kvcache(
                        q=q4, k_cache=local_cache, block_table=None, cache_seqlens=None,
                        head_dim_v=512, tile_scheduler_metadata=meta, is_fp8_kvcache=True,
                        indices=local_idx, softmax_scale=576 ** -0.5, topk_length=local_lens,
                        extra_k_cache=staging, extra_indices_in_kvcache=remote_idx,
                        extra_topk_length=remote_lens, out=out_full, extra_kv_wait=wait,
                    )
        else:
            q_sh = torch.empty((T_r, 1, h_q_sharded, 576), dtype=torch.bfloat16, device=device)
            o_sh = torch.empty((T_r, 1, h_q_sharded, 512), dtype=torch.bfloat16, device=device)
            meta = get_mla_metadata()[0]
            if T_r > 0:
                flash_mla_with_kvcache(
                    q=q_sh, k_cache=local_cache, block_table=None, cache_seqlens=None,
                    head_dim_v=512, tile_scheduler_metadata=meta, is_fp8_kvcache=True,
                    indices=local_idx[t_s:t_e], softmax_scale=576 ** -0.5, topk_length=None,
                    extra_k_cache=staging, extra_indices_in_kvcache=remote_idx[t_s:t_e],
                    extra_topk_length=remote_lens[t_s:t_e], out=o_sh, extra_kv_wait=None,
                )
            for _ in range(4):
                chan.head_to_batch(q_local, q_sh.squeeze(1), starts, num_ctas=num_ctas)
                if T_r > 0:
                    flash_mla_with_kvcache(
                        q=q_sh, k_cache=local_cache, block_table=None, cache_seqlens=None,
                        head_dim_v=512, tile_scheduler_metadata=meta, is_fp8_kvcache=True,
                        indices=local_idx[t_s:t_e], softmax_scale=576 ** -0.5, topk_length=local_lens[t_s:t_e],
                        extra_k_cache=staging, extra_indices_in_kvcache=remote_idx[t_s:t_e],
                        extra_topk_length=remote_lens[t_s:t_e], out=o_sh, extra_kv_wait=wait,
                    )
                chan.batch_to_head(o_sh.squeeze(1), out_local, starts, num_ctas=num_ctas)
            torch.cuda.synchronize()
            dist.barrier()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(20):
                    chan.head_to_batch(q_local, q_sh.squeeze(1), starts, num_ctas=num_ctas)
                    if T_r > 0:
                        flash_mla_with_kvcache(
                            q=q_sh, k_cache=local_cache, block_table=None, cache_seqlens=None,
                            head_dim_v=512, tile_scheduler_metadata=meta, is_fp8_kvcache=True,
                            indices=local_idx[t_s:t_e], softmax_scale=576 ** -0.5, topk_length=local_lens[t_s:t_e],
                            extra_k_cache=staging, extra_indices_in_kvcache=remote_idx[t_s:t_e],
                            extra_topk_length=remote_lens[t_s:t_e], out=o_sh, extra_kv_wait=wait,
                        )
                    chan.batch_to_head(o_sh.squeeze(1), out_local, starts, num_ctas=num_ctas)

        torch.cuda.synchronize()
        dist.barrier()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(20):
            g.replay()
        e.record()
        torch.cuda.synchronize()
        us = s.elapsed_time(e) * 1000.0 / (20 * 20)
        # Take max across all 4 ranks (wall-clock barrier time)
        t_val = torch.tensor([us], device=device)
        dist.all_reduce(t_val, op=dist.ReduceOp.MAX)
        return t_val.item()

    if global_rank == 0:
        print(f"\n=== End-to-End 4-GPU Attention Layer Bench (H2B + FlashMLA + B2H, CTAs={num_ctas}, local=512/remote=1536) ===")
        print(f"{'T':>4} | {'Base(T,64)':>10} | {'GLM TP4(T/4,64)':>15} {'net78L':>9} | {'DS PlanA(TP4,128)':>17} {'net61L':>9} | {'DS PlanB(TP2,64)':>16} {'net61L':>9}")
    for T in [4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 28, 32, 48, 64]:
        us_base = _run_e2e(T, 16, None, 64)
        us_glm = _run_e2e(T, 16, chan_tp4, 64)
        us_dsa = _run_e2e(T, 32, chan_tp4, 128)
        us_dsb = _run_e2e(T, 32, chan_tp2, 64)
        if global_rank == 0:
            d78 = (us_base - us_glm) * 78 / 1000.0
            d61a = (us_base - us_dsa) * 61 / 1000.0
            d61b = (us_base - us_dsb) * 61 / 1000.0
            print(f"{T:>4} | {us_base:>8.2f}us | {us_glm:>13.2f}us {d78:>+7.2f}ms | {us_dsa:>15.2f}us {d61a:>+7.2f}ms | {us_dsb:>14.2f}us {d61b:>+7.2f}ms")


def main():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    assert world_size == 4, "Run with torchrun --nproc_per_node=4"
    torch.cuda.set_device(rank)

    # Create 2x TP2 subgroups: (0,1) and (2,3)
    tp2_g0 = dist.new_group([0, 1])
    tp2_g1 = dist.new_group([2, 3])
    my_tp2 = tp2_g0 if rank < 2 else tp2_g1
    tp2_tag = "TP2(0,1)" if rank < 2 else "TP2(2,3)"

    # 1. Bitwise accuracy + CUDA Graph stress for TP4 and TP2
    chan_tp4 = P2pChannel(dist.group.WORLD, rank)
    chan_tp2 = P2pChannel(my_tp2, rank)

    run_bitwise_tests(chan_tp4, rank, "TP4")
    run_bitwise_tests(chan_tp2, dist.get_rank(my_tp2), tp2_tag)
    dist.barrier()

    run_cudagraph_stress(chan_tp4, rank, "TP4")
    run_cudagraph_stress(chan_tp2, dist.get_rank(my_tp2), tp2_tag)
    dist.barrier()

    # 2. CTA Sweep Microbenchmark
    bench_cta_sweep(dist.group.WORLD, rank, rank, "TP4")
    bench_cta_sweep(my_tp2, dist.get_rank(my_tp2), rank, tp2_tag)
    dist.barrier()

    # 3. End-to-End Layer Bench: Base vs GLM TP4 vs DS PlanA (TP4) vs DS PlanB (2xTP2)
    bench_e2e_layer(chan_tp4, chan_tp2, rank, rank, num_ctas=16)

    chan_tp4.close()
    chan_tp2.close()
    dist.destroy_process_group()
    if rank == 0:
        print("\n=== ALL STAGE 1 TESTS PASSED ===")


if __name__ == "__main__":
    main()
