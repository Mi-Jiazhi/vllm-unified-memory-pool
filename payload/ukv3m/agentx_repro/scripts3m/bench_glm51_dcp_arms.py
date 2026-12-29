#!/usr/bin/env python3
"""
GLM-5.1-FP8 (78L, No-MTP, 72K cold prompt) 1P1D Fixed-BS Decode Benchmark for DCP Arms:
  5. dp2_tp4_dcp4_ep8: P=PP1x(DP8+EP8) -> D=PP1x(DP2xTP4+DCP4+EP8) (nostore, u=0.93)
  6. tp8_dcp8_ep8:     P=PP1x(DP8+EP8) -> D=PP1x(TP8+DCP8+EP8)     (nostore, u=0.93)

Strict parity with bench_glm51_tp8_vs_dp8_unified.py (same hisparse_pp_pull_tp_idx tree,
72,000-token unique cold prompts, No-MTP, humming 0.1.18, fp8_ds_mla, u=0.93, watermark=0.05,
5s stabilize + 20s measurement window, QA 19*27=513 + 4x10K needle gate).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, '/dockerdata/ukv3m/agentx_repro/scripts3m')
import bench_glm51_tp8_vs_dp8_unified as base


def launch_dcp_arm(
    arm: str,
    host_a: str,
    host_b: str,
    remote_log_dir: str,
    tag: str,
    d_util: float = 0.93,
    dcp_comm_backend: str = 'a2a',
    nccl_cumem: int = 0,
    no_direct_dcp: bool = False,
    no_extensible_kv: bool = False,
    no_breakable_cg: bool = False,
    max_cg_size: int = 64,
) -> tuple[str, str]:
    base.start_mooncake_store(host_a, host_b, remote_log_dir, pool_gb=600, tag=tag)

    no_proxy = f'127.0.0.1,localhost,{host_a},{host_b}'
    common_env = (
        f'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY '
        f'MC_INTRANODE_NVLINK MC_FORCE_MNNVL MC_FORCE_TCP VLLM_KV_CACHE_LAYOUT '
        f'VLLM_PREFIX_CACHE_RETENTION_INTERVAL VLLM_PORT '
        f'VLLM_INDEXER_TP_DECODE_BATCH_SPLIT VLLM_INDEXER_TP_DECODE_P2P_ALLGATHER; '
        f'export no_proxy="{no_proxy}" NO_PROXY="{no_proxy}"; '
        f'export PYTHONPATH="{base.HS_TREE}"; '
        f'export LD_LIBRARY_PATH="{base.HSRT}/lib${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}"; '
        f'export PATH="{base.HSRT}/gccshim:$PATH"; '
        f'export DG_JIT_CACHE_DIR="{base.HSRT}/dg_cache" DG_CACHE_DIR="{base.HSRT}/dg_cache"; '
        f'export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 '
        f'VLLM_SERVER_DEV_MODE=1 PYTHONHASHSEED=0 VLLM_ENGINE_READY_TIMEOUT_S=3600 '
        f'NCCL_SOCKET_IFNAME=bond1 GLOO_SOCKET_IFNAME=bond1 NCCL_IB_HCA=mlx5_bond '
        f'NCCL_IB_GID_INDEX=3 NCCL_CUMEM_ENABLE={nccl_cumem} VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0 '
        f'MOONCAKE_CONFIG_PATH=/tmp/mooncake_12n.json MC_MAX_MR_SIZE=1073741824 '
        f'VLLM_USE_V2_MODEL_RUNNER=1 VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1 '
        f'VLLM_HUMMING_INPUT_QUANT_CONFIG=\'{{"dtype":"float8e4m3","group_size":0}}\' '
        f'NIXL_BACKEND=UCX UCX_IB_GID_INDEX=3 UCX_IB_ROCE_REACHABILITY_MODE=all '
        f'UCX_NET_DEVICES={base.UCX_8NIC}; '
    )

    p_kv = (
        '{"kv_connector":"MultiConnector","kv_role":"kv_both","kv_connector_extra_config":'
        '{"connectors":[{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"},'
        '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}]}}'
    )

    # Prefill: identical to baseline_dp8_ep8 (P = PP1 x (DP8 + EP8), u=0.93)
    p_attn_cfg = '{"sparse_mla_prefill_workspace_factor":2}'
    p_cmd = (
        f'mkdir -p {remote_log_dir} && {common_env}'
        f'export VLLM_HOST_IP="{host_a}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_a}" '
        f'VLLM_NIXL_SIDE_CHANNEL_PORT=5559 '
        f'VLLM_HUMMING_MOE_GEMM_TYPE=auto VLLM_DP_PP_SYNC_BATCH_QUEUE=1; '
        f'(setsid nohup {base.HS_PY} -m vllm.entrypoints.cli.main serve "{base.MODEL_PATH}" '
        f'--served-model-name {base.SERVED} --trust-remote-code --reasoning-parser glm45 '
        f'--kv-cache-dtype fp8_ds_mla --max-model-len {base.MAX_LEN} --enable-chunked-prefill '
        f'--tensor-parallel-size 1 --data-parallel-size 8 --data-parallel-size-local 8 '
        f'--api-server-count 1 --enable-expert-parallel --no-async-scheduling '
        f'--seed 42 --no-enable-log-requests --host 0.0.0.0 --port 8100 '
        f'--max-num-batched-tokens 4096 --enable-prefix-caching --gpu-memory-utilization 0.93 '
        f'--max-num-seqs 128 --enforce-eager --moe-backend humming '
        f'--attention-config \'{p_attn_cfg}\' '
        f'--kv-transfer-config \'{p_kv}\' '
        f'> {remote_log_dir}/prefill.log 2>&1 < /dev/null &)'
    )
    base.ssh(host_a, p_cmd)

    # Decode: NixlConnector consumer (nostore, pure HBM)
    d_kv = json.dumps({
        'kv_connector': 'MultiConnector',
        'kv_role': 'kv_consumer',
        'kv_connector_extra_config': {
            'connectors': [
                {'kv_connector': 'NixlConnector', 'kv_role': 'kv_consumer'},
            ],
        },
    }, separators=(',', ':'))

    if arm == 'dp2_tp4_dcp4_ep8':
        cg_sizes = [s for s in [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64] if s <= max_cg_size]
        d_par_flags = (
            '--tensor-parallel-size 4 --decode-context-parallel-size 4 --cp-kv-cache-interleave-size 64 '
            f'--dcp-comm-backend {dcp_comm_backend} '
            '--data-parallel-size 2 --data-parallel-size-local 2 '
            '--api-server-count 1 --enable-expert-parallel'
        )
        d_port_env = ''
    elif arm == 'tp8_dcp8_ep8':
        cg_sizes = [s for s in [1, 2, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64] if s <= max_cg_size]
        d_par_flags = (
            '--tensor-parallel-size 8 --decode-context-parallel-size 8 '
            f'--dcp-comm-backend {dcp_comm_backend} '
            '--enable-expert-parallel'
        )
        d_port_env = 'VLLM_PORT=30000 '
    else:
        raise ValueError(f'Unknown arm: {arm}')

    d_comp = json.dumps({
        'mode': 0,
        'cudagraph_mode': 'FULL_DECODE_ONLY',
        'cudagraph_capture_sizes': cg_sizes,
    }, separators=(',', ':'))

    # Disable TP batch-split indexer under DCP (sequence is already sharded by DCP!)
    d_extra_env = ''
    if no_direct_dcp:
        d_extra_env += 'VLLM_USE_DIRECT_DCP_A2A=0 VLLM_USE_DIRECT_DCP_Q_GATHER=0 VLLM_USE_DIRECT_DCP_KV_GATHER=0 '
    if no_breakable_cg:
        d_extra_env += 'VLLM_USE_BREAKABLE_CUDAGRAPH=0 '
    ext_flag = '--no-enable-extensible-kv-cache ' if no_extensible_kv else ''
    d_cmd = (
        f'mkdir -p {remote_log_dir} && {common_env}'
        f'export VLLM_HOST_IP="{host_b}" VLLM_NIXL_SIDE_CHANNEL_HOST="{host_b}" '
        f'VLLM_NIXL_SIDE_CHANNEL_PORT=5659 {d_port_env}'
        f'VLLM_HUMMING_MOE_GEMM_TYPE=indexed VLLM_INDEXER_TP_DECODE_BATCH_SPLIT=0 {d_extra_env}; '
        f'(setsid nohup {base.HS_PY} -m vllm.entrypoints.cli.main serve "{base.MODEL_PATH}" '
        f'--served-model-name {base.SERVED} --trust-remote-code --reasoning-parser glm45 '
        f'--kv-cache-dtype fp8_ds_mla --max-model-len {base.MAX_LEN} --enable-chunked-prefill '
        f'{d_par_flags} --seed 42 --no-enable-log-requests --host 0.0.0.0 --port 8200 '
        f'--enable-prefix-caching --max-num-batched-tokens 2048 --max-num-seqs 256 '
        f'--gpu-memory-utilization {d_util} --watermark 0.05 --moe-backend humming {ext_flag}'
        f'--distributed-executor-backend mp --compilation-config \'{d_comp}\' '
        f'--kv-transfer-config \'{d_kv}\' '
        f'> {remote_log_dir}/decode.log 2>&1 < /dev/null &)'
    )
    base.ssh(host_b, d_cmd)
    return f'http://{host_a}:8100', f'http://{host_b}:8200'


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True, choices=['dp2_tp4_dcp4_ep8', 'tp8_dcp8_ep8'])
    ap.add_argument('--host-a', required=True)
    ap.add_argument('--host-b', required=True)
    ap.add_argument('--proxy-port', type=int, required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--run-root', required=True)
    ap.add_argument('--prompt-len', type=int, default=72000)
    ap.add_argument('--levels', default='1,4,8,12,16,20,24,28,32,36,40,48,56,64')
    ap.add_argument('--measure-s', type=float, default=20.0)
    ap.add_argument('--max-tokens', type=int, default=32768)
    ap.add_argument('--temperature', type=float, default=0.6)
    ap.add_argument('--d-util', type=float, default=0.93)
    ap.add_argument('--dcp-comm-backend', default='a2a', choices=['a2a', 'ag_rs'])
    ap.add_argument('--nccl-cumem', type=int, default=0)
    ap.add_argument('--no-direct-dcp', action='store_true')
    ap.add_argument('--no-extensible-kv', action='store_true')
    ap.add_argument('--no-breakable-cg', action='store_true')
    ap.add_argument('--max-cg-size', type=int, default=64)
    args = ap.parse_args()

    run_dir = Path(args.run_root) / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    remote_log_dir = f'/tmp/glm51_unified_{args.tag}/logs'
    levels = [int(x) for x in args.levels.split(',') if x.strip()]

    base.log(args.tag, f'Cleaning {args.host_a} and {args.host_b}...')
    base.cleanup_hosts(args.host_a, args.host_b)
    for h in (args.host_a, args.host_b):
        base.ssh(h, f'rm -rf /tmp/glm51_unified_{args.tag} && mkdir -p {remote_log_dir}')

    front = None
    front_log = None
    try:
        base.log(args.tag, f'Launching arm={args.arm} (comm={args.dcp_comm_backend}, cumem={args.nccl_cumem}) on P={args.host_a}, D={args.host_b}...')
        p_url, d_url = launch_dcp_arm(
            args.arm, args.host_a, args.host_b, remote_log_dir, args.tag,
            d_util=args.d_util, dcp_comm_backend=args.dcp_comm_backend, nccl_cumem=args.nccl_cumem, no_direct_dcp=args.no_direct_dcp, no_extensible_kv=args.no_extensible_kv, no_breakable_cg=args.no_breakable_cg, max_cg_size=args.max_cg_size,
        )

        base.log(args.tag, f'Waiting for P ({p_url}) and D ({d_url}) health...')
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda u: base.wait_http_health(u, 2400, args.tag), [p_url, d_url]))
        base.log(args.tag, 'P & D READY! Inspecting startup capacities & DCP logs...')

        caps = {}
        for h in sorted(set([args.host_a, args.host_b])):
            caps[h] = base.ssh(
                h,
                f'grep -h -E "Available KV cache memory|GPU KV cache size|Model loading took|direct symmetric-memory|dcp" {remote_log_dir}/*.log 2>/dev/null | head -n 40 || true',
            ).strip().splitlines()
        base.log(args.tag, f'Startup info: {caps}')

        front_cmd = [
            base.HS_PY, f'{base.SCRIPTS12N}/mc_proxy.py',
            '--port', str(args.proxy_port),
            '--prefiller-hosts', args.host_a, '--prefiller-ports', '8100',
            '--decoder-hosts', args.host_b, '--decoder-ports', '8200',
            '--prefiller-bootstrap-ports', '8998',
            '--prefill-routing', 'round_robin', '--decode-routing', 'least_loaded',
            '--pd-protocol', 'nixl',
        ]
        env = dict(
            os.environ,
            HF_HUB_OFFLINE='1',
            no_proxy=f'127.0.0.1,localhost,{args.host_a},{args.host_b}',
            NO_PROXY=f'127.0.0.1,localhost,{args.host_a},{args.host_b}',
        )
        for k in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY'):
            env.pop(k, None)
        front_log = (run_dir / 'proxy.log').open('w', buffering=1)
        front = subprocess.Popen(
            front_cmd, stdout=front_log, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )
        for _ in range(60):
            if base.port_open('127.0.0.1', args.proxy_port):
                break
            time.sleep(1)
        else:
            raise RuntimeError(f'Proxy failed to bind :{args.proxy_port}')
        proxy_url = f'http://127.0.0.1:{args.proxy_port}'

        base.run_qa_and_needle(proxy_url, args.tag)

        rng = random.Random(20261126)
        max_bs = max(levels)
        base.log(args.tag, f'Tokenizing {max_bs} unique {args.prompt_len}-token prompts...')
        base_body = base.build_base_body(rng, args.prompt_len, p_url)
        prompts = [
            base.build_unique_prompt(i, rng, base_body, args.prompt_len, p_url)
            for i in range(max_bs)
        ]

        results = {
            'tag': args.tag,
            'model': 'glm51',
            'arm': args.arm,
            'dcp_comm_backend': args.dcp_comm_backend,
            'num_layers': 78,
            'host_a': args.host_a,
            'host_b': args.host_b,
            'prompt_len': args.prompt_len,
            'ignore_eos': True,
            'temperature': args.temperature,
            'd_util': args.d_util,
            'capacities': caps,
            'levels': {},
        }

        warmed_cnt = 0
        def _prewarm_one(toks: list[int]) -> None:
            base.http_req(
                f'{p_url}/v1/completions',
                {'model': base.SERVED, 'prompt': toks, 'max_tokens': 1, 'temperature': 0.0, 'stream': False},
                timeout=900.0,
            )

        for bs in levels:
            if bs > warmed_cnt:
                base.log(args.tag, f'  Pre-warming prompts[{warmed_cnt}:{bs}] into P MooncakeStore...')
                with concurrent.futures.ThreadPoolExecutor(max_workers=8) as wpool:
                    list(wpool.map(_prewarm_one, prompts[warmed_cnt:bs]))
                warmed_cnt = bs
                base.log(args.tag, f'  Pre-warmed {warmed_cnt} prompts.')

            base.log(args.tag, f'=== Target bs={bs} (prompt_len={args.prompt_len}, ignore_eos=True) ===')
            evs = [threading.Event() for _ in range(bs)]
            stop_ev = threading.Event()
            all_ts: list[list[float]] = [[] for _ in range(bs)]
            errs: list[str] = []

            with concurrent.futures.ThreadPoolExecutor(max_workers=bs + 8) as pool:
                futs = [
                    pool.submit(
                        base.stream_req, proxy_url, prompts[i], args.max_tokens,
                        args.temperature, evs[i], stop_ev, all_ts[i], errs,
                    )
                    for i in range(bs)
                ]

                stable_cap_s = 0.0
                last_run = -1
                capacity_capped = False
                wait_deadline = time.monotonic() + 1800.0
                while time.monotonic() < wait_deadline:
                    arrived = sum(e.is_set() for e in evs)
                    try:
                        dm = base.parse_metrics(d_url)
                        pm = base.parse_metrics(p_url)
                    except Exception:
                        time.sleep(2)
                        continue
                    d_run = int(round(dm['vllm:num_requests_running']))
                    d_wait = int(round(dm['vllm:num_requests_waiting']))
                    p_wait = int(round(pm['vllm:num_requests_waiting']))
                    d_kv_mean, d_kv_max = dm['kv_mean'], dm['kv_max']
                    p_kv_max = pm['kv_max']

                    if arrived >= bs and d_run >= bs and d_wait == 0:
                        base.log(args.tag, f'  [bs={bs}] Full batch active: d_run={d_run}, d_kv={d_kv_mean:.3f} (max={d_kv_max:.3f}), p_kv_max={p_kv_max:.3f}')
                        break
                    if d_run > 0 and (d_kv_max >= 0.78 or p_kv_max >= 0.94) and (
                        (d_wait > 0 and (d_run + d_wait + p_wait) >= bs) or (p_wait > 0 and p_kv_max >= 0.94)
                    ):
                        if d_run == last_run:
                            stable_cap_s += 1.0
                        else:
                            stable_cap_s = 0.0
                            last_run = d_run
                        if stable_cap_s >= 25.0:
                            capacity_capped = True
                            base.log(
                                args.tag,
                                f'  [bs={bs}] Capacity cap reached: d_run={d_run}, d_wait={d_wait}, '
                                f'p_wait={p_wait}, arrived={arrived}, d_kv_mean={d_kv_mean:.3f}, '
                                f'd_kv_max={d_kv_max:.3f}, p_kv_max={p_kv_max:.3f}',
                            )
                            break
                    else:
                        stable_cap_s = 0.0
                        last_run = d_run
                    time.sleep(1.0)

                base.log(args.tag, f'  [bs={bs}] Stabilizing 5.0s before clean {args.measure_s}s ITL window...')
                time.sleep(5.0)

                m0 = base.parse_metrics(d_url)
                t0 = time.monotonic()
                time.sleep(args.measure_s)
                m1 = base.parse_metrics(d_url)
                t1 = time.monotonic()
                pm1 = base.parse_metrics(p_url)

                dt = max(1e-6, t1 - t0)
                gen = m1['vllm:generation_tokens_total'] - m0['vllm:generation_tokens_total']
                gen_tps = gen / dt
                d_run_avg = 0.5 * (m0['vllm:num_requests_running'] + m1['vllm:num_requests_running'])
                d_wait_avg = 0.5 * (m0['vllm:num_requests_waiting'] + m1['vllm:num_requests_waiting'])
                preempt = m1['vllm:num_preemptions_total'] - m0['vllm:num_preemptions_total']
                itl_mean_ms = (1000.0 * d_run_avg / gen_tps) if gen_tps > 0 else 0.0

                step_gaps = []
                for ts_list in all_ts:
                    in_win = [t for t in ts_list if t0 <= t <= t1]
                    for a, b_t in zip(in_win[:-1], in_win[1:]):
                        gap_ms = (b_t - a) * 1000.0
                        if gap_ms > 5.0:
                            step_gaps.append(gap_ms)

                stats = {
                    'd_running': round(d_run_avg, 2),
                    'd_waiting': round(d_wait_avg, 2),
                    'd_kv_usage': round(m1['kv_mean'], 4),
                    'd_kv_usage_max': round(m1['kv_max'], 4),
                    'd_kv_samples': [round(x, 4) for x in m1['kv_samples']],
                    'p_kv_usage_mean': round(pm1['kv_mean'], 4),
                    'p_kv_usage_max': round(pm1['kv_max'], 4),
                    'preemptions_in_win': int(round(preempt)),
                    'server_gen_tok_s': round(gen_tps, 1),
                    'itl_mean_ms': round(itl_mean_ms, 2),
                    'itl_p50_ms': round(base.percentile(step_gaps, 0.50), 2),
                    'itl_p90_ms': round(base.percentile(step_gaps, 0.90), 2),
                    'itl_p99_ms': round(base.percentile(step_gaps, 0.99), 2),
                    'window_s': round(dt, 2),
                    'target_bs': bs,
                    'capacity_capped': capacity_capped,
                    'client_errors': len(errs),
                }
                base.log(args.tag, f'  [bs={bs}] CLEAN METRICS: {stats}')

                stop_ev.set()
                for f in futs:
                    try:
                        f.result(timeout=60)
                    except Exception:
                        pass

                results['levels'][f'bs{bs}'] = stats
                (run_dir / 'summary.json').write_text(
                    json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8'
                )

            # Drain D before next bs
            for _ in range(120):
                try:
                    md = base.parse_metrics(d_url)
                    if md['vllm:num_requests_running'] == 0 and md['vllm:num_requests_waiting'] == 0:
                        break
                except Exception:
                    break
                time.sleep(0.5)

            if capacity_capped or stats['preemptions_in_win'] > 0:
                base.log(args.tag, f'Stopping sweep after bs={bs} (capacity_capped={capacity_capped}, preemptions={stats["preemptions_in_win"]})')
                break

        base.log(args.tag, f'ALL DONE! Summary written to {run_dir / "summary.json"}')
    finally:
        if front is not None:
            front.terminate()
        if front_log is not None:
            front_log.close()
        base.cleanup_hosts(args.host_a, args.host_b)


if __name__ == '__main__':
    main()
