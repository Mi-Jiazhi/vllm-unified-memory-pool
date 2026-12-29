import importlib.util
import sys
import torch
import torch.distributed as dist

sys.path.insert(0, "/dockerdata/ukv3m/agentx_repro/trees/kc1_glm_p16_dp4")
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


class P2p1HopChannel:
    def __init__(self, group, device_idx: int, cap_bytes: int = 12 * 1024 * 1024):
        self.group = group
        self.rank = dist.get_rank(group)
        self.world_size = dist.get_world_size(group)
        self.device = device_idx
        self.cap_bytes = cap_bytes

        self.local_ctrl = ext.alloc_device(ext.control_bytes(), device_idx)
        self.q_buf = ext.alloc_ipc_tensor(cap_bytes, device_idx)
        self.res_buf = ext.alloc_ipc_tensor(cap_bytes, device_idx)

        c_h, c_off, _ = ext.export_region(self.local_ctrl)
        q_h, q_off, _ = ext.export_region(self.q_buf.data_ptr())
        r_h, r_off, _ = ext.export_region(self.res_buf.data_ptr())

        gathered = [None] * self.world_size
        dist.all_gather_object(gathered, (c_h, c_off, q_h, q_off, r_h, r_off), group=group)

        self.peer_ctrls, self.peer_qs, self.peer_rs = [], [], []
        for p in range(self.world_size):
            if p == self.rank:
                self.peer_ctrls.append(self.local_ctrl)
                self.peer_qs.append(self.q_buf.data_ptr())
                self.peer_rs.append(self.res_buf.data_ptr())
            else:
                ch, co, qh, qo, rh, ro = gathered[p]
                self.peer_ctrls.append(ext.open_region(ch, co, device_idx))
                self.peer_qs.append(ext.open_region(qh, qo, device_idx))
                self.peer_rs.append(ext.open_region(rh, ro, device_idx))
        dist.barrier(group)

    def q_view(self, T_r: int, H_total: int, D: int = 576) -> torch.Tensor:
        return self.q_buf[: T_r * H_total * D * 2].view(torch.bfloat16).view(T_r, 1, H_total, D)

    def res_view(self, T: int, H_local: int, D: int = 512) -> torch.Tensor:
        return self.res_buf[: T * H_local * D * 2].view(torch.bfloat16).view(T, H_local, D)

    def head_to_batch(self, src, starts, num_ctas=16, use_pdl=True):
        ext.p2p_mla_head_to_batch_1hop_bf16(
            src, starts, self.rank, self.world_size,
            self.local_ctrl, self.peer_ctrls, self.peer_qs,
            self.cap_bytes, num_ctas, use_pdl,
        )

    def batch_to_head(self, src, H_local, D, starts, num_ctas=16, use_pdl=True):
        ext.p2p_mla_batch_to_head_1hop_bf16(
            src, H_local, D, starts, self.rank, self.world_size,
            self.local_ctrl, self.peer_ctrls, self.peer_rs,
            self.cap_bytes, num_ctas, use_pdl,
        )

    def close(self):
        ext.free_device(self.local_ctrl)


def ref_head_to_batch(src, shard_starts, group):
    world_size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    T, H_local, D = src.shape
    send_splits = [shard_starts[p + 1] - shard_starts[p] for p in range(world_size)]
    T_r = send_splits[rank]
    recv_splits = [T_r] * world_size
    recv_buf = torch.empty((world_size * T_r, H_local, D), dtype=src.dtype, device=src.device)
    dist.all_to_all_single(recv_buf, src.contiguous(), output_split_sizes=recv_splits, input_split_sizes=send_splits, group=group)
    return recv_buf.view(world_size, T_r, H_local, D).transpose(0, 1).contiguous().view(T_r, 1, world_size * H_local, D)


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


def main():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    tp2_g0 = dist.new_group([0, 1])
    tp2_g1 = dist.new_group([2, 3])
    my_tp2 = tp2_g0 if rank < 2 else tp2_g1
    tp2_tag = "TP2(0,1)" if rank < 2 else "TP2(2,3)"

    chan4 = P2p1HopChannel(dist.group.WORLD, rank)
    chan2 = P2p1HopChannel(my_tp2, rank)

    # 1. Bitwise accuracy for 1-hop (TP4 & TP2)
    for chan, tag in [(chan4, "TP4-1hop"), (chan2, f"{tp2_tag}-1hop")]:
        torch.manual_seed(999 + rank * 31)
        for H_local in [16, 32]:
            for D in [576, 512]:
                for strided in [False, True]:
                    for T in [2, 3, 4, 5, 7, 8, 12, 16, 20, 24, 31, 32, 48, 64]:
                        starts = compute_shard_starts(T, chan.world_size)
                        T_r = starts[chan.rank + 1] - starts[chan.rank]
                        if strided:
                            src = torch.randn((T, 64, D), dtype=torch.bfloat16, device=device)[:, :H_local, :]
                        else:
                            src = torch.randn((T, H_local, D), dtype=torch.bfloat16, device=device)
                        chan.head_to_batch(src, starts, num_ctas=16, use_pdl=True)
                        q_out = chan.q_view(T_r, chan.world_size * H_local, D)
                        ref_q = ref_head_to_batch(src, starts, chan.group)
                        assert torch.equal(q_out, ref_q), f"{tag} H2B mismatch T={T}"

                        chan.batch_to_head(q_out, H_local, D, starts, num_ctas=16, use_pdl=True)
                        r_out = chan.res_view(T, H_local, D)
                        assert torch.equal(r_out, src), f"{tag} B2H roundtrip mismatch T={T}"
        torch.cuda.synchronize()
        dist.barrier(chan.group)
        if chan.rank == 0:
            print(f"[PASS] 1-Hop Bitwise accuracy ({tag}): 0 ULP exact match!")

    # 2. Full-Step CUDA Graph Stress (80 pairs x 2000 replays = 320k ops)
    for chan, tag in [(chan4, "TP4-1hop"), (chan2, f"{tp2_tag}-1hop")]:
        T, H_local = 24, 16
        starts = compute_shard_starts(T, chan.world_size)
        T_r = starts[chan.rank + 1] - starts[chan.rank]
        q_in = torch.randn((T, H_local, 576), dtype=torch.bfloat16, device=device)
        ref_q = ref_head_to_batch(q_in, starts, chan.group)
        o_sh = ref_q[:, :, :, :512].contiguous()
        ref_o = ref_batch_to_head(o_sh, starts, H_local, chan.group)
        for _ in range(4):
            chan.head_to_batch(q_in, starts, num_ctas=16, use_pdl=True)
            chan.batch_to_head(o_sh, H_local, 512, starts, num_ctas=16, use_pdl=True)
        torch.cuda.synchronize()
        dist.barrier(chan.group)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(80):
                chan.head_to_batch(q_in, starts, num_ctas=16, use_pdl=True)
                chan.batch_to_head(o_sh, H_local, 512, starts, num_ctas=16, use_pdl=True)
        torch.cuda.synchronize()
        dist.barrier(chan.group)
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(2000):
            g.replay()
        e.record()
        torch.cuda.synchronize()
        dist.barrier(chan.group)
        assert torch.equal(chan.q_view(T_r, chan.world_size * H_local, 576), ref_q)
        assert torch.equal(chan.res_view(T, H_local, 512), ref_o)
        us_pair = s.elapsed_time(e) * 1000.0 / (2000 * 80)
        if chan.rank == 0:
            print(f"[PASS] 1-Hop Graph Stress ({tag}): 320k ops exact, avg H2B+B2H pair = {us_pair:.2f} us!")

    # 3. 1-Hop CTA + PDL Sweep
    for grp, tag in [(dist.group.WORLD, "TP4-1hop"), (my_tp2, "TP2-1hop")]:
        if rank == 0:
            print(f"\n=== 1-Hop Latency Sweep ({tag}) ===")
        for use_pdl in [False, True]:
            for num_ctas in [8, 16, 32, 64]:
                ch = P2p1HopChannel(grp, rank)
                row = f"  PDL={int(use_pdl)} CTAs={num_ctas:>2}:"
                for H_local, T in [(16, 16), (16, 32), (32, 16), (32, 32)]:
                    starts = compute_shard_starts(T, ch.world_size)
                    T_r = starts[ch.rank + 1] - starts[ch.rank]
                    q_in = torch.randn((T, H_local, 576), dtype=torch.bfloat16, device=device)
                    o_sh = torch.randn((T_r, 1, ch.world_size * H_local, 512), dtype=torch.bfloat16, device=device)
                    for _ in range(8):
                        ch.head_to_batch(q_in, starts, num_ctas=num_ctas, use_pdl=use_pdl)
                        ch.batch_to_head(o_sh, H_local, 512, starts, num_ctas=num_ctas, use_pdl=use_pdl)
                    torch.cuda.synchronize()
                    dist.barrier(grp)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        for _ in range(40):
                            ch.head_to_batch(q_in, starts, num_ctas=num_ctas, use_pdl=use_pdl)
                            ch.batch_to_head(o_sh, H_local, 512, starts, num_ctas=num_ctas, use_pdl=use_pdl)
                    torch.cuda.synchronize()
                    dist.barrier(grp)
                    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s.record()
                    for _ in range(50):
                        g.replay()
                    e.record()
                    torch.cuda.synchronize()
                    pair_us = s.elapsed_time(e) * 1000.0 / (50 * 40)
                    row += f" | H={H_local},T={T}: pair={pair_us:.2f}us ({pair_us/2:.2f}x2)"
                if rank == 0:
                    print(row)
                dist.barrier(grp)
                ch.close()

    # 4. E2E Layer Bench with 1-Hop + PDL (CTAs=16 vs CTAs=8)
    K, num_blocks, block_size, staging_blocks = 2048, 2048, 64, 256
    local_len, remote_len = 512, 1536
    local_cache = torch.randint(0, 64, (num_blocks, block_size, 1, 656), dtype=torch.uint8, device=device)
    staging = torch.randint(0, 64, (staging_blocks, block_size, 1, 656), dtype=torch.uint8, device=device)
    wait_buf = torch.tensor([1, 1, 0], dtype=torch.int32, device=device)
    wait = (wait_buf.data_ptr(), wait_buf.data_ptr() + 4, wait_buf.data_ptr() + 8, 1000000, 99)

    def _run_e2e_1hop(T, H_local, chan, h_q_sharded, num_ctas=16, use_pdl=True):
        starts = compute_shard_starts(T, chan.world_size) if chan is not None else [0, T]
        t_s = starts[chan.rank] if chan is not None else 0
        t_e = starts[chan.rank + 1] if chan is not None else T
        T_r = t_e - t_s

        q_full = torch.randn((T, 64, 576), dtype=torch.bfloat16, device=device)
        q_local = q_full[:, :H_local, :]
        out_full = torch.empty((T, 1, 64, 512), dtype=torch.bfloat16, device=device)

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
            q_sh = chan.q_view(T_r, h_q_sharded, 576)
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
                chan.head_to_batch(q_local, starts, num_ctas=num_ctas, use_pdl=use_pdl)
                if T_r > 0:
                    flash_mla_with_kvcache(
                        q=q_sh, k_cache=local_cache, block_table=None, cache_seqlens=None,
                        head_dim_v=512, tile_scheduler_metadata=meta, is_fp8_kvcache=True,
                        indices=local_idx[t_s:t_e], softmax_scale=576 ** -0.5, topk_length=local_lens[t_s:t_e],
                        extra_k_cache=staging, extra_indices_in_kvcache=remote_idx[t_s:t_e],
                        extra_topk_length=remote_lens[t_s:t_e], out=o_sh, extra_kv_wait=wait,
                    )
                chan.batch_to_head(o_sh, H_local, 512, starts, num_ctas=num_ctas, use_pdl=use_pdl)
            torch.cuda.synchronize()
            dist.barrier()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(20):
                    chan.head_to_batch(q_local, starts, num_ctas=num_ctas, use_pdl=use_pdl)
                    if T_r > 0:
                        flash_mla_with_kvcache(
                            q=q_sh, k_cache=local_cache, block_table=None, cache_seqlens=None,
                            head_dim_v=512, tile_scheduler_metadata=meta, is_fp8_kvcache=True,
                            indices=local_idx[t_s:t_e], softmax_scale=576 ** -0.5, topk_length=local_lens[t_s:t_e],
                            extra_k_cache=staging, extra_indices_in_kvcache=remote_idx[t_s:t_e],
                            extra_topk_length=remote_lens[t_s:t_e], out=o_sh, extra_kv_wait=wait,
                        )
                    chan.batch_to_head(o_sh, H_local, 512, starts, num_ctas=num_ctas, use_pdl=use_pdl)

        torch.cuda.synchronize()
        dist.barrier()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(20):
            g.replay()
        e.record()
        torch.cuda.synchronize()
        us = s.elapsed_time(e) * 1000.0 / (20 * 20)
        t_val = torch.tensor([us], device=device)
        dist.all_reduce(t_val, op=dist.ReduceOp.MAX)
        return t_val.item()

    if rank == 0:
        print("\n=== 1-Hop v2 + PDL End-to-End 4-GPU Attention Layer Bench (CTAs=32, local=512/remote=1536) ===")
        print(f"{'T':>4} | {'Base(T,64)':>10} | {'GLM TP4(T/4,64)':>15} {'net78L':>9} | {'DS PlanA(TP4,128)':>17} {'net61L':>9} | {'DS PlanB(TP2,64)':>16} {'net61L':>9}")
    for T in [4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 28, 32, 48, 64]:
        us_base = _run_e2e_1hop(T, 16, None, 64)
        us_glm = _run_e2e_1hop(T, 16, chan4, 64, num_ctas=32, use_pdl=True)
        us_dsa = _run_e2e_1hop(T, 32, chan4, 128, num_ctas=32, use_pdl=True)
        us_dsb = _run_e2e_1hop(T, 32, chan2, 64, num_ctas=32, use_pdl=True)
        if rank == 0:
            d78 = (us_base - us_glm) * 78 / 1000.0
            d61a = (us_base - us_dsa) * 61 / 1000.0
            d61b = (us_base - us_dsb) * 61 / 1000.0
            print(f"{T:>4} | {us_base:>8.2f}us | {us_glm:>13.2f}us {d78:>+7.2f}ms | {us_dsa:>15.2f}us {d61a:>+7.2f}ms | {us_dsb:>14.2f}us {d61b:>+7.2f}ms")

    chan4.close()
    chan2.close()
    dist.destroy_process_group()
    if rank == 0:
        print("\n=== ALL 1-HOP STAGE 1 TESTS PASSED ===")


if __name__ == "__main__":
    main()
