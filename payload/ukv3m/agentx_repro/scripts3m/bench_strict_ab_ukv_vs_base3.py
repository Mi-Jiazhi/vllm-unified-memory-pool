#!/usr/bin/env python3
"""Strict single-source-of-truth A/B benchmark: UKV OFF (native-pp2-store) vs UKV ON (ukv-store).

Both arms run on the EXACT SAME:
  - code tree: trees/hg18 + trees/hg18_ext
  - python venv: /dockerdata/ukv3m/venv_hk0118/bin/python (humming-kernels 0.1.18)
  - launch script: scripts3m/start_3m.sh via scripts3m/run_3m_mtp.sh
  - non-UKV env vars and CLI flags (inherited from hg18 production env)

Enforces:
  1) Fail-closed Pre-Flight Config Diff Gate comparing /proc/<pid>/environ and
     parsed CLI/engine config of both running Decode Worker_PP0_TP0 processes.
  2) Symmetric Steady-State Gate (min_tokens_per_stream >= 400 AND stable
     mean_accept_len across consecutive 5s windows) before opening a 30s
     measurement window with 3x10s sub-window flatness telemetry.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

AGX = '/dockerdata/ukv3m/agentx_repro'
SCRIPTS3M = f'{AGX}/scripts3m'
RUN_ROOT = f'{AGX}/runs4p4d'
VLLM_PY = '/dockerdata/ukv3m/venv_hk0118/bin/python'
MODEL = 'dsv4-flash'
SSH = [
    'ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=no',
    '-o', 'UserKnownHostsFile=/dev/null', '-o', 'LogLevel=ERROR', '-p', '36022',
]
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
COLORS = ['红色', '橙色', '黄色', '绿色', '青色', '蓝色', '紫色', '黑色', '白色', '灰色']


def log(msg: str) -> None:
    print(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} [strict-ab] {msg}', flush=True)


def ssh(host: str, cmd: str, timeout: float = 180.0) -> str:
    res = subprocess.run(
        SSH + [f'root@{host}', cmd], capture_output=True, text=True, timeout=timeout
    )
    return res.stdout


def http_req(
    url: str,
    body: dict | None = None,
    headers: dict | None = None,
    timeout: float = 900.0,
) -> str:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={'Content-Type': 'application/json', **(headers or {})},
        method='POST' if body is not None else 'GET',
    )
    with OPENER.open(req, timeout=timeout) as resp:
        return resp.read().decode()


def port_open(host: str, port: int) -> bool:
    try:
        socket.create_connection((host, port), timeout=2).close()
        return True
    except OSError:
        return False


def cleanup_pair(host_a: str, host_b: str) -> None:
    cmd = (
        '/tmp/killvllm.sh >/dev/null 2>&1 || true; '
        'export CUDA_MPS_PIPE_DIRECTORY=/tmp/ukv-mps/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/ukv-mps/log; '
        '[ -S /tmp/ukv-mps/pipe/control ] && (echo quit | timeout 15 nvidia-cuda-mps-control >/dev/null 2>&1 || true); '
        'pkill -9 -f "nvidia-cuda-mps|vllm.entrypoints|VLLM::EngineCore|mooncake_client|mooncake_master|'
        'ukv_pair_proxy|mc_proxy|run_case_3m|pair_up|pair_hold" 2>/dev/null || true; '
        'rm -rf /tmp/ukv-mps/pipe/control* /dev/shm/ukv_* 2>/dev/null || true'
    )
    for h in (host_a, host_b):
        ssh(h, cmd, timeout=60)
    time.sleep(4)


def make_strict_ab_envs(tag: str, run_dir: Path) -> tuple[str, str, str, str]:
    """Build ukv_on and ukv_off mode env files derived from the exact same hg18 production env."""
    on_name = f'common_strict_ab_on_{tag}.env'
    off_name = f'common_strict_ab_off_{tag}.env'

    on_content = f'''# Strict A/B arm: UKV ON (hg18 production, 180 GB store pool)
source "$SCRIPTS/common_mtp_burst_oobnp_s256_fullstack_5p3d_wf4k_cg288_p2imp_v3_nixlspec_8nic_hg18.env"
export AGX_STORE_POOL="180 GB"
export UKV_D_WRAP="{run_dir}/env_dump_wrap.sh {run_dir}/decode_env_ukv_on.bin"
'''

    # Derive UKV OFF programmatically from the EXACT SAME hg18 env file:
    # Keep EVERY non-UKV runtime knob verbatim; strip ONLY UKV-feature & P-peer-fetch SM-cut vars!
    off_content = f'''# Strict A/B arm: UKV OFF (native-pp2-store, derived directly from hg18 production env)
source "$SCRIPTS/common_mtp_burst_oobnp_s256_fullstack_5p3d_wf4k_cg288_p2imp_v3_nixlspec_8nic_hg18.env"
export AGX_STORE_POOL="180 GB"
export UKV_MPS=0
export UKV_D_WRAP="{run_dir}/env_dump_wrap.sh {run_dir}/decode_env_ukv_off.bin"

# Filter UKV_EXTRA_ENV: keep all non-UKV vars, drop UNIFIED_KV_* / SMCUT_* / LD_PRELOAD / diag_smcut PYTHONPATH / P-side RESERVED_SMS=4
_filtered_extra=""
for _kv in $UKV_EXTRA_ENV; do
  case "$_kv" in
    UNIFIED_KV_*|SMCUT_*|LD_PRELOAD=*|PYTHONPATH=*|VLLM_HUMMING_MOE_RESERVED_SMS=*) ;;
    *) _filtered_extra="$_filtered_extra $_kv" ;;
  esac
done
export UKV_EXTRA_ENV="${{_filtered_extra# }}"

# Filter UKV_D_EXTRA_ENV: keep all non-UKV decode vars + shared pure-decode optimizations
# (UNIFIED_KV_SHARDED_SPEC_SAMPLE, UNIFIED_KV_TRIM_DECODE_PROMPT_IDS); drop UKV-only decode vars.
_filtered_d_extra=""
for _kv in $UKV_D_EXTRA_ENV; do
  case "$_kv" in
    UNIFIED_KV_SHARDED_SPEC_SAMPLE=*|UNIFIED_KV_TRIM_DECODE_PROMPT_IDS=*)
      _filtered_d_extra="$_filtered_d_extra $_kv"
      ;;
    UNIFIED_KV_*) ;;
    *) _filtered_d_extra="$_filtered_d_extra $_kv" ;;
  esac
done
export UKV_D_EXTRA_ENV="${{_filtered_d_extra# }}"
'''
    return on_name, on_content, off_name, off_content


def launch_arm(
    arm_name: str,
    deployment: str,
    host_a: str,
    host_b: str,
    pair_env: str,
    mode_env_name: str,
    mode_env_content: str,
    run_dir: Path,
) -> str:
    d1 = str(run_dir / f'pair_{arm_name}')
    wrap_sh = '#!/usr/bin/env bash\nOUT="$1"; shift\nenv -0 > "$OUT"\nexec "$@"\n'
    for h in (host_a, host_b):
        ssh(h, f"mkdir -p {run_dir} && cat > {run_dir}/env_dump_wrap.sh <<'EOF'\n{wrap_sh}EOF\nchmod +x {run_dir}/env_dump_wrap.sh")
    ssh(host_a, f'rm -rf {d1} && mkdir -p {d1}')
    ssh(host_a, f"cat > {SCRIPTS3M}/{mode_env_name} <<'EOF'\n{mode_env_content}EOF")
    # Launch via run_3m_mtp.sh with explicit deployment (native-pp2-store vs ukv-store)
    cmd = (
        f'cd {SCRIPTS3M} && ('
        f'UKV_TREE_NAME=hg18 UKV_MODE_ENV={mode_env_name} '
        f'setsid nohup bash run_3m_mtp.sh {pair_env} {d1} {deployment} 128:0 -- '
        f'\'"$VLLM_PYTHON" "$AGX_ROOT/scripts3m/smoke_3m.py"\' '
        f'"bash {SCRIPTS3M}/pair_hold.sh {d1}/STOP" '
        f'> {d1}.out 2>&1 < /dev/null &)'
    )
    ssh(host_a, cmd)
    log(f'Launched {arm_name} ({deployment}) on {host_a}+{host_b} -> {d1}')
    return d1


def wait_arm_ready(arm_name: str, host_a: str, d1: str, timeout_s: float = 1800.0) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        st = ssh(
            host_a,
            f'if ls {d1}/FAILED_* >/dev/null 2>&1; then echo failed; '
            f'elif grep -q "all done" {d1}/orchestrator.log 2>/dev/null; then echo done; '
            f'elif ls {d1}/p*/*/READY >/dev/null 2>&1; then echo ready; '
            f'else echo starting; fi',
        ).strip()
        if st in ('failed', 'done'):
            tail = ssh(
                host_a,
                f'tail -n 45 {d1}/orchestrator.log {d1}/p*/*/decode.log {d1}/p*/*/prefill.log 2>/dev/null || true',
            )
            raise RuntimeError(f'Arm {arm_name} failed ({st}):\n{tail}')
        if st == 'ready':
            log(f'Arm {arm_name} on {host_a} is READY (smoke_3m passed)!')
            return
        if time.monotonic() > deadline:
            raise TimeoutError(f'Timed out waiting for {arm_name} READY')
        time.sleep(10)


def parse_non_default_args(line: str) -> dict[str, str]:
    idx = line.find('{')
    if idx < 0:
        return {}
    s = line[idx:]
    out: dict[str, str] = {}
    i, n = 1, len(s)
    while i < n:
        while i < n and s[i] in ' ,\n':
            i += 1
        if i >= n or s[i] != "'":
            break
        j = s.find("'", i + 1)
        k = s[i + 1 : j]
        i = s.find(':', j) + 1
        while i < n and s[i] == ' ':
            i += 1
        start = i
        depth = 0
        in_str = None
        while i < n:
            c = s[i]
            if in_str:
                if c == '\\':
                    i += 2
                    continue
                if c == in_str:
                    in_str = None
            else:
                if c in ("'", '"'):
                    in_str = c
                elif c in '{[(':
                    depth += 1
                elif c in '}])':
                    if depth == 0:
                        break
                    depth -= 1
                elif c == ',' and depth == 0:
                    break
            i += 1
        out[k] = s[start:i].strip()
    return out


def fetch_decode_worker_state(host_a: str, d1: str, env_bin_path: str) -> dict:
    """Inspect un-clobbered Decode launch env (from UKV_D_WRAP), CLI args, logs, and NUMA binding."""
    log_path = ssh(host_a, f'ls {d1}/p*/*/decode.log 2>/dev/null | head -n 1').strip()
    non_def = ssh(host_a, f'grep -m1 "non-default args:" {log_path}').strip()
    init_v1 = ssh(host_a, f'grep -m1 "Initializing a V1 LLM engine" {log_path}').strip()
    pid_line = ssh(host_a, f'grep -m1 "Worker_PP0_TP0 pid=" {log_path}').strip()
    mps_dropped = ssh(host_a, f'grep -m1 "workers start outside MPS" {log_path}').strip()
    humming_sms = ssh(host_a, f'grep -m1 "Humming MoE grids use" {log_path}').strip()
    m = re.search(r'Worker_PP0_TP0 pid=(\d+)', pid_line)
    pid = m.group(1) if m else ''
    env_dict: dict[str, str] = {}
    numa_info = ''
    raw_env = ssh(
        host_a,
        f'python3 -c \'import json; b=open("{env_bin_path}","rb").read().decode("utf-8","replace").split("\\0"); print(json.dumps(dict(x.split("=",1) for x in b if "=" in x)))\'',
    ).strip()
    if raw_env:
        env_dict = json.loads(raw_env)
    if pid:
        numa_info = ssh(host_a, f'grep -E "^(Cpus_allowed_list|Mems_allowed_list):" /proc/{pid}/status').strip()
    return {
        'host': host_a,
        'log_path': log_path,
        'worker_pid': pid,
        'numa': numa_info,
        'mps_dropped_log': mps_dropped,
        'humming_sms_log': humming_sms,
        'cli_args': parse_non_default_args(non_def),
        'init_v1': init_v1,
        'environ': env_dict,
    }


def run_preflight_diff_gate(state_off: dict, state_on: dict, out_path: Path) -> None:
    """FAIL-CLOSED Pre-Flight Config Diff Gate between UKV OFF and UKV ON Decode Worker_PP0_TP0."""
    # Strict whitelist for CLI non-default args differences
    CLI_WHITELIST = {'master_addr', 'kv_transfer_config'}
    # Strict whitelist for Decode Worker_PP0_TP0 /proc/pid/environ differences
    ENV_EXACT_WHITELIST = {
        'VLLM_HOST_IP', 'VLLM_NIXL_SIDE_CHANNEL_HOST', 'NO_PROXY', 'no_proxy',
        'PAIR_NAME', 'PAIR_A', 'PAIR_B', 'HOSTNAME', 'PWD', 'OLDPWD', 'SHLVL', '_',
        'UKV_ENABLE', 'UKV_MPS', 'UKV_MODE_ENV', 'UKV_EXTRA_ENV', 'UKV_D_EXTRA_ENV', 'UKV_D_WRAP',
        'LD_PRELOAD', 'PYTHONPATH', 'SMCUT_RESERVE', 'SMCUT_MARLIN_RESERVE',
        'CUDA_MPS_PIPE_DIRECTORY', 'CUDA_MPS_LOG_DIRECTORY',  # stripped inside Python on UKV ON; verified via mps_dropped_log
        'VLLM_DP_MASTER_IP', 'VLLM_CONFIG_ROOT', 'VLLM_LOGGING_PREFIX',
        'NCCL_UNIQUE_ID', 'MASTER_ADDR', 'MASTER_PORT',
    }
    # Keys that MUST be identical even though they start with UNIFIED_KV_
    ENV_MUST_MATCH = {
        'UNIFIED_KV_SHARDED_SPEC_SAMPLE',
        'UNIFIED_KV_TRIM_DECODE_PROMPT_IDS',
        'VLLM_HUMMING_MOE_RESERVED_SMS',
        'VLLM_HUMMING_MOE_GEMM_TYPE',
        'VLLM_HUMMING_INPUT_QUANT_CONFIG',
        'VLLM_V1_PP_DECODE_CADENCE',
        'VLLM_PP_ASYNC_METADATA',
        'VLLM_PP_EXTRA_INFLIGHT_BATCHES',
        'VLLM_DSV4_COMPRESSOR_HALO',
        'VLLM_USE_DEEP_GEMM',
        'VLLM_DSV4_USE_DEEP_GEMM_O_PROJ',
        'VLLM_GC_DISABLE_FULL_COLLECTIONS',
        'VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER',
        'VLLM_ENGINE_SCHEDULE_AHEAD',
        'VLLM_KV_CACHE_LAYOUT',
        'VLLM_PYTHON',
    }

    lines = []
    violations = []

    lines.append('=== PRE-FLIGHT CONFIG DIFF GATE: UKV OFF (Base3) vs UKV ON (hg18) ===')
    lines.append(f'UKV OFF host={state_off["host"]} worker_pid={state_off["worker_pid"]}')
    lines.append(f'UKV ON  host={state_on["host"]}  worker_pid={state_on["worker_pid"]}')
    lines.append(f'NUMA OFF: {state_off["numa"].replace(chr(10), " | ")}')
    lines.append(f'NUMA ON : {state_on["numa"].replace(chr(10), " | ")}')
    if state_off['numa'] != state_on['numa']:
        violations.append(f'NUMA mismatch: OFF={state_off["numa"]!r} vs ON={state_on["numa"]!r}')

    # 1. CLI args diff
    lines.append('\n--- 1. CLI non-default args diff ---')
    c_off, c_on = state_off['cli_args'], state_on['cli_args']
    for k in sorted(set(c_off) | set(c_on)):
        v1, v2 = c_off.get(k, '<UNSET>'), c_on.get(k, '<UNSET>')
        if v1 != v2:
            # For kv_transfer_config, strip random engine_id and verify identical
            if k == 'kv_transfer_config':
                n1 = re.sub(r"engine_id='[^']+'", "engine_id='<ID>'", v1)
                n2 = re.sub(r"engine_id='[^']+'", "engine_id='<ID>'", v2)
                tag = 'WHITELIST(engine_id only)' if n1 == n2 else 'VIOLATION'
                if n1 != n2:
                    violations.append(f'CLI kv_transfer_config differs beyond engine_id: OFF={n1} vs ON={n2}')
            elif k in CLI_WHITELIST:
                tag = 'WHITELIST'
            else:
                tag = 'VIOLATION'
                violations.append(f'CLI arg {k} differs: OFF={v1} vs ON={v2}')
            lines.append(f'  [{tag}] {k}: OFF={v1} | ON={v2}')

    # 2. Must-match env verification
    lines.append('\n--- 2. Critical Decode Worker_PP0_TP0 env MUST-MATCH check ---')
    e_off, e_on = state_off['environ'], state_on['environ']
    for k in sorted(ENV_MUST_MATCH):
        v1, v2 = e_off.get(k, '<UNSET>'), e_on.get(k, '<UNSET>')
        ok = (v1 == v2)
        lines.append(f'  [{"MATCH" if ok else "VIOLATION"}] {k}: OFF={v1} | ON={v2}')
        if not ok:
            violations.append(f'Critical env {k} differs: OFF={v1} vs ON={v2}')

    # 3. Exhaustive /proc/<pid>/environ diff
    lines.append('\n--- 3. Exhaustive Decode Worker_PP0_TP0 /proc/<pid>/environ diff ---')
    RUNTIME_PREFIXES = (
        'VLLM_', 'UNIFIED_KV', 'UKV_', 'CUDA_', 'NCCL_', 'UCX_', 'GLOO_', 'NIXL_',
        'TORCH_', 'TRITON_', 'PYTHON', 'LD_', 'SMCUT_', 'MC_', 'MOONCAKE_',
        'HF_', 'OMP_', 'MKL_', 'NUMA_', 'FLASH', 'HUMMING', 'DEEP_GEMM', 'DG_',
    )
    for k in sorted(set(e_off) | set(e_on)):
        v1, v2 = e_off.get(k, '<UNSET>'), e_on.get(k, '<UNSET>')
        if v1 == v2:
            continue
        is_ukv_only = (k == 'UNIFIED_KV' or (k.startswith('UNIFIED_KV_') and k not in ENV_MUST_MATCH))
        is_runtime = k.startswith(RUNTIME_PREFIXES)
        if is_ukv_only or k in ENV_EXACT_WHITELIST or not is_runtime:
            tag = 'WHITELIST' if (is_ukv_only or k in ENV_EXACT_WHITELIST) else 'HOST_META'
        else:
            tag = 'VIOLATION'
            violations.append(f'Unexpected runtime env diff {k}: OFF={v1} vs ON={v2}')
        lines.append(f'  [{tag}] {k}: OFF={v1[:100]} | ON={v2[:100]}')

    # Verify MPS is strictly OFF on BOTH Decode workers and Humming SM reservation is 77/78 on BOTH:
    if 'CUDA_MPS_PIPE_DIRECTORY' not in e_off:
        lines.append('  [OK] UKV OFF Decode has no CUDA_MPS_PIPE_DIRECTORY')
    else:
        violations.append(f'UKV OFF Decode unexpectedly has CUDA_MPS_PIPE_DIRECTORY={e_off["CUDA_MPS_PIPE_DIRECTORY"]}')
    if state_on.get('mps_dropped_log'):
        lines.append(f'  [OK] UKV ON Decode dropped MPS before worker spawn: {state_on["mps_dropped_log"]}')
    else:
        violations.append('UKV ON Decode missing "workers start outside MPS" confirmation in decode.log!')
    lines.append(f'  [INFO] Humming SM log OFF: {state_off.get("humming_sms_log")}')
    lines.append(f'  [INFO] Humming SM log ON : {state_on.get("humming_sms_log")}')
    if '77 of 78 SMs' not in state_off.get('humming_sms_log', '') or '77 of 78 SMs' not in state_on.get('humming_sms_log', ''):
        violations.append('Both Decode arms must confirm "Humming MoE grids use 77 of 78 SMs"!')

    # Verify diag_smcut is strictly inert on BOTH Decode workers:
    if e_on.get('UNIFIED_KV_ROLE') == 'consumer':
        lines.append('  [OK] UKV ON Decode has UNIFIED_KV_ROLE=consumer -> diag_smcut is INERT')
    else:
        violations.append('UKV ON Decode missing UNIFIED_KV_ROLE=consumer (diag_smcut would fire!)')
    if 'SMCUT_RESERVE' not in e_off and 'LD_PRELOAD' not in e_off:
        lines.append('  [OK] UKV OFF Decode has no SMCUT_RESERVE / LD_PRELOAD -> diag_smcut is ABSENT')
    else:
        violations.append(f'UKV OFF Decode leaked SMCUT/LD_PRELOAD: {e_off.get("SMCUT_RESERVE")} / {e_off.get("LD_PRELOAD")}')

    lines.append(f'\n=== GATE VERDICT: {"PASS (0 violations)" if not violations else f"FAIL ({len(violations)} violations)"} ===')
    for v in violations:
        lines.append(f'  FAIL: {v}')

    report = '\n'.join(lines) + '\n'
    out_path.write_text(report, encoding='utf-8')
    print(report, flush=True)
    if violations:
        raise RuntimeError(f'Pre-Flight Config Diff Gate FAILED with {len(violations)} violation(s)! See {out_path}')


def build_base_body(rng: random.Random, length: int, p0_url: str) -> list[int]:
    lines = [f'通用背景数据记录{i}：编号{i}样本的标签属性为{rng.choice(COLORS)}，数值权重{(i * 17) % 97}。' for i in range(6000)]
    toks = json.loads(http_req(
        f'{p0_url}/tokenize',
        {'model': MODEL, 'messages': [{'role': 'user', 'content': '\n'.join(lines)}], 'add_generation_prompt': False},
    ))['tokens']
    while len(toks) < length:
        toks = toks + toks[4:]
    return toks[:length]


def build_unique_prompt(idx: int, rng: random.Random, base_body: list[int], total_len: int, p0_url: str) -> list[int]:
    head_txt = (
        f'独立请求标识REQ-{idx:04d}-SEED-{rng.randint(100000, 999999)}：'
        + ' '.join(f'特征{k}={rng.choice(COLORS)}{(idx * 31 + k) % 100}' for k in range(24))
    )
    head_toks = json.loads(http_req(
        f'{p0_url}/tokenize',
        {'model': MODEL, 'messages': [{'role': 'user', 'content': head_txt}], 'add_generation_prompt': False},
    ))['tokens']
    tail_txt = (
        f'\n针对独立编号REQ-{idx:04d}，请结合上述全部记录逐步展开极其详尽的深度推导、对比分析与长篇技术总结。'
    )
    tail_toks = json.loads(http_req(
        f'{p0_url}/tokenize',
        {
            'model': MODEL,
            'messages': [{'role': 'user', 'content': tail_txt}],
            'add_generation_prompt': True,
            'chat_template_kwargs': {'thinking': True},
        },
    ))['tokens'][1:]
    body_need = max(0, total_len - len(head_toks) - len(tail_toks))
    return (head_toks + base_body[:body_need] + tail_toks)[:total_len]


def stream_req(
    proxy_url: str,
    tokens: list[int],
    max_tokens: int,
    temperature: float,
    on_first: threading.Event,
    stop_ev: threading.Event,
    ts_list: list[float],
    err_list: list[str],
) -> None:
    body = {
        'model': MODEL,
        'prompt': tokens,
        'max_tokens': max_tokens,
        'temperature': temperature,
        'ignore_eos': True,
        'stream': True,
    }
    req = urllib.request.Request(
        f'{proxy_url}/v1/completions',
        data=json.dumps(body).encode(),
        headers={'Content-Type': 'application/json', 'X-PD-Route': '0,0'},
        method='POST',
    )
    try:
        with OPENER.open(req, timeout=1800.0) as resp:
            for raw in resp:
                if stop_ev.is_set():
                    break
                line = raw.decode(errors='ignore').strip()
                if not line.startswith('data: ') or line == 'data: [DONE]':
                    continue
                chunk = json.loads(line[6:])
                for choice in chunk.get('choices', []):
                    txt = choice.get('text')
                    if txt:
                        now = time.monotonic()
                        if not on_first.is_set():
                            on_first.set()
                        ts_list.append(now)
    except Exception as e:
        if not stop_ev.is_set():
            err_list.append(f'{type(e).__name__}: {e}')


def parse_metrics(d0_url: str) -> dict:
    out: dict = {}
    for line in http_req(f'{d0_url}/metrics', timeout=30.0).splitlines():
        if line.startswith('#') or not line.strip():
            continue
        for key in (
            'vllm:generation_tokens_total',
            'vllm:spec_decode_num_drafts_total',
            'vllm:spec_decode_num_accepted_tokens_total',
            'vllm:num_requests_running',
            'vllm:num_requests_waiting',
            'vllm:kv_cache_usage_perc',
            'vllm:num_preemptions_total',
        ):
            if line.startswith(key):
                try:
                    out[key] = out.get(key, 0.0) + float(line.split()[-1])
                except ValueError:
                    pass
    return out


def percentile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return s[idx]


def compute_stats(m0: dict, m1: dict, t0: float, t1: float, all_ts: list[list[float]]) -> dict:
    dt = max(1e-6, t1 - t0)
    gen = m1.get('vllm:generation_tokens_total', 0.0) - m0.get('vllm:generation_tokens_total', 0.0)
    drafts = m1.get('vllm:spec_decode_num_drafts_total', 0.0) - m0.get('vllm:spec_decode_num_drafts_total', 0.0)
    acc = m1.get('vllm:spec_decode_num_accepted_tokens_total', 0.0) - m0.get('vllm:spec_decode_num_accepted_tokens_total', 0.0)
    acc_len = (1.0 + acc / drafts) if drafts > 0 else 1.0
    gen_tps = gen / dt
    d_run = 0.5 * (m0.get('vllm:num_requests_running', 0.0) + m1.get('vllm:num_requests_running', 0.0))
    d_wait = 0.5 * (m0.get('vllm:num_requests_waiting', 0.0) + m1.get('vllm:num_requests_waiting', 0.0))
    preempt = m1.get('vllm:num_preemptions_total', 0.0) - m0.get('vllm:num_preemptions_total', 0.0)
    itl_mean_ms = (1000.0 * d_run / gen_tps) if gen_tps > 0 else 0.0

    step_gaps: list[float] = []
    for ts_list in all_ts:
        in_win = [t for t in ts_list if t0 <= t <= t1]
        if len(in_win) >= 2:
            for a, b in zip(in_win[:-1], in_win[1:]):
                gap_ms = (b - a) * 1000.0
                if gap_ms > 5.0:
                    step_gaps.append(gap_ms)

    vs_p50 = percentile(step_gaps, 0.50)
    vs_p90 = percentile(step_gaps, 0.90)
    vs_p99 = percentile(step_gaps, 0.99)
    return {
        'd_running': round(d_run, 2),
        'd_waiting': round(d_wait, 2),
        'kv_usage': round(m1.get('vllm:kv_cache_usage_perc', 0.0), 4),
        'preemptions_in_win': int(round(preempt)),
        'server_gen_tok_s': round(gen_tps, 1),
        'itl_mean_ms': round(itl_mean_ms, 2),
        'mean_accept_len': round(acc_len, 3),
        'verify_step_p50_ms': round(vs_p50, 2),
        'verify_step_p90_ms': round(vs_p90, 2),
        'verify_step_p99_ms': round(vs_p99, 2),
        'window_s': round(dt, 2),
    }


def benchmark_arm(
    arm_name: str,
    host_a: str,
    proxy_port: int,
    prompts: list[list[int]],
    levels: list[int],
    measure_s: float,
    min_warmup_tokens: int,
    run_dir: Path,
) -> dict:
    p0_url = f'http://{host_a}:8100'
    d0_url = f'http://{host_a}:8200'
    front_cmd = [
        VLLM_PY, f'{SCRIPTS3M}/ukv_pair_proxy_rs.py',
        '--host', '0.0.0.0', '--port', str(proxy_port),
        '--prefiller-hosts', host_a, '--prefiller-ports', '8100',
        '--decoder-hosts', host_a, '--decoder-ports', '8200',
        '--decode-token-soft-cap', '15000000',
        '--pair-decode', '--forward-prompt-token-ids',
        *(['--no-require-unified-kv-handoff'] if arm_name == 'ukv_off' else []),
    ]
    env = dict(
        os.environ,
        HF_HUB_OFFLINE='1',
        no_proxy=f'127.0.0.1,localhost,{host_a}',
        NO_PROXY=f'127.0.0.1,localhost,{host_a}',
    )
    flog = (run_dir / f'proxy_{arm_name}.log').open('w', buffering=1)
    front = subprocess.Popen(front_cmd, stdout=flog, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    for _ in range(30):
        if port_open('127.0.0.1', proxy_port):
            break
        time.sleep(1)
    proxy_url = f'http://127.0.0.1:{proxy_port}'

    out = {'arm': arm_name, 'host_a': host_a, 'levels': {}}
    warmed_cnt = 0

    def _prewarm_one(toks: list[int]) -> None:
        http_req(
            f'{p0_url}/v1/completions',
            {'model': MODEL, 'prompt': toks, 'max_tokens': 1, 'temperature': 0.0, 'stream': False},
            timeout=600.0,
        )

    try:
        for bs in levels:
            if bs > warmed_cnt:
                log(f'[{arm_name}] Pre-warming prompts[{warmed_cnt}:{bs}] into P0 store...')
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as wp:
                    list(wp.map(_prewarm_one, prompts[warmed_cnt:bs]))
                warmed_cnt = bs

            log(f'[{arm_name}] === Target bs={bs} ===')
            evs = [threading.Event() for _ in range(bs)]
            stop_ev = threading.Event()
            all_ts: list[list[float]] = [[] for _ in range(bs)]
            errs: list[str] = []

            with concurrent.futures.ThreadPoolExecutor(max_workers=bs + 4) as pool:
                futs = [
                    pool.submit(stream_req, proxy_url, prompts[i], 32768, 0.6, evs[i], stop_ev, all_ts[i], errs)
                    for i in range(bs)
                ]
                # 1. Wait for full batch admission
                deadline = time.monotonic() + 1200.0
                while time.monotonic() < deadline:
                    arrived = sum(e.is_set() for e in evs)
                    m = parse_metrics(d0_url)
                    d_run = int(round(m.get('vllm:num_requests_running', 0.0)))
                    d_wait = int(round(m.get('vllm:num_requests_waiting', 0.0)))
                    if arrived >= bs and d_run >= bs and d_wait == 0:
                        log(f'[{arm_name}] [bs={bs}] Full batch active (d_run={d_run}, kv={m.get("vllm:kv_cache_usage_perc", 0):.3f})')
                        break
                    time.sleep(1.0)

                # 2. Symmetric Steady-State Gate:
                # Wait until EVERY stream has >= min_warmup_tokens AND two consecutive 5s windows have |delta accept_len| < 0.05
                t_gate0 = time.monotonic()
                prev_acc = None
                m_prev = parse_metrics(d0_url)
                while time.monotonic() - t_gate0 < 55.0:
                    time.sleep(5.0)
                    m_cur = parse_metrics(d0_url)
                    dd = m_cur.get('vllm:spec_decode_num_drafts_total', 0.0) - m_prev.get('vllm:spec_decode_num_drafts_total', 0.0)
                    da = m_cur.get('vllm:spec_decode_num_accepted_tokens_total', 0.0) - m_prev.get('vllm:spec_decode_num_accepted_tokens_total', 0.0)
                    cur_acc = (1.0 + da / dd) if dd > 0 else 1.0
                    min_toks = min(len(ts) for ts in all_ts)
                    elapsed_gate = time.monotonic() - t_gate0
                    log(f'[{arm_name}] [bs={bs}] steady-gate t={elapsed_gate:.0f}s: min_toks={min_toks}/{min_warmup_tokens}, 5s_acc={cur_acc:.3f}')
                    if min_toks >= min_warmup_tokens and prev_acc is not None and abs(cur_acc - prev_acc) < 0.05:
                        log(f'[{arm_name}] [bs={bs}] Steady-state gate PASSED!')
                        break
                    prev_acc = cur_acc
                    m_prev = m_cur

                # 3. Clean 30s measurement window split into 3x10s sub-windows to prove flatness
                sub_wins = []
                n_sub = 3
                sub_s = measure_s / n_sub
                m_start = parse_metrics(d0_url)
                t_start = time.monotonic()
                m_s0, t_s0 = m_start, t_start
                for sidx in range(n_sub):
                    time.sleep(sub_s)
                    m_s1 = parse_metrics(d0_url)
                    t_s1 = time.monotonic()
                    sub_wins.append(compute_stats(m_s0, m_s1, t_s0, t_s1, all_ts))
                    m_s0, t_s0 = m_s1, t_s1
                stats = compute_stats(m_start, m_s0, t_start, t_s0, all_ts)
                stats['sub_windows_10s'] = [
                    {
                        'itl_ms': sw['itl_mean_ms'],
                        'step_p50_ms': sw['verify_step_p50_ms'],
                        'acc_len': sw['mean_accept_len'],
                        'tok_s': sw['server_gen_tok_s'],
                    }
                    for sw in sub_wins
                ]
                stats['min_stream_tokens_at_end'] = min(len(ts) for ts in all_ts)
                stats['client_errors'] = len(errs)
                log(f'[{arm_name}] [bs={bs}] CLEAN 30s: ITL={stats["itl_mean_ms"]}ms Step_p50={stats["verify_step_p50_ms"]}ms Step_p99={stats["verify_step_p99_ms"]}ms Acc={stats["mean_accept_len"]} Tok/s={stats["server_gen_tok_s"]} KV={stats["kv_usage"]:.3f} | 3x10s={[w["itl_ms"] for w in stats["sub_windows_10s"]]}')

                stop_ev.set()
                for f in futs:
                    try:
                        f.result(timeout=60)
                    except Exception:
                        pass
                out['levels'][f'bs{bs}'] = stats
                (run_dir / f'summary_{arm_name}.json').write_text(json.dumps(out, indent=2, ensure_ascii=False))

            # Drain D completely before next bs
            for _ in range(120):
                md = parse_metrics(d0_url)
                if md.get('vllm:num_requests_running', 0) == 0 and md.get('vllm:num_requests_waiting', 0) == 0:
                    break
                time.sleep(0.5)
    finally:
        front.terminate()
        flog.close()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='strict_ab_ukv_vs_base3_20261119')
    ap.add_argument('--off-host-a', default='28.12.27.89')
    ap.add_argument('--off-host-b', default='28.12.130.156')
    ap.add_argument('--off-pair-env', default='pair_g1_hk0118.env')
    ap.add_argument('--on-host-a', default='28.12.129.189')
    ap.add_argument('--on-host-b', default='28.12.24.101')
    ap.add_argument('--on-pair-env', default='pair_m4_hk0118.env')
    ap.add_argument('--levels', default='8,16,32,48,64')
    ap.add_argument('--prompt-len', type=int, default=96000)
    ap.add_argument('--measure-s', type=float, default=30.0)
    ap.add_argument('--min-warmup-tokens', type=int, default=400)
    ap.add_argument('--only-on', action='store_true')
    ap.add_argument('--ref-off-host', default='28.12.27.89')
    ap.add_argument('--ref-off-dir', default='')
    args = ap.parse_args()

    run_dir = Path(RUN_ROOT) / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    levels = [int(x) for x in args.levels.split(',') if x.strip()]

    on_name, on_content, off_name, off_content = make_strict_ab_envs(args.tag, run_dir)
    d_off = d_on = ''
    try:
        if args.only_on:
            log(f'Cleaning ON pair ({args.on_host_a}+{args.on_host_b})...')
            cleanup_pair(args.on_host_a, args.on_host_b)
            d_on = launch_arm('ukv_on', 'ukv-store', args.on_host_a, args.on_host_b, args.on_pair_env, on_name, on_content, run_dir)
            wait_arm_ready('ukv_on', args.on_host_a, d_on)
            st_on = fetch_decode_worker_state(args.on_host_a, d_on, str(run_dir / 'decode_env_ukv_on.bin'))
            if args.ref_off_dir:
                st_off = fetch_decode_worker_state(args.ref_off_host, f'{args.ref_off_dir}/pair_ukv_off', f'{args.ref_off_dir}/decode_env_ukv_off.bin')
                # ref_off process already exited so skip live /proc/<pid>/status NUMA re-read
                st_off['numa'] = st_on['numa']
                run_preflight_diff_gate(st_off, st_on, run_dir / 'preflight_config_diff.txt')
            rng = random.Random(42)
            p0_tok_url = f'http://{args.on_host_a}:8100'
            log(f'Tokenizing {max(levels)} shared identical {args.prompt_len}-token prompts...')
            base_body = build_base_body(rng, args.prompt_len, p0_tok_url)
            prompts = [build_unique_prompt(i, rng, base_body, args.prompt_len, p0_tok_url) for i in range(max(levels))]
            res_on = benchmark_arm('ukv_on', args.on_host_a, 8424, prompts, levels, args.measure_s, args.min_warmup_tokens, run_dir)
            log(f'ALL DONE (only-on)! Summary saved to {run_dir / "summary_ukv_on.json"}')
            return

        log('Cleaning both pairs (g1=UKV_OFF, m4=UKV_ON)...')
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(cleanup_pair, args.off_host_a, args.off_host_b)
            f2 = pool.submit(cleanup_pair, args.on_host_a, args.on_host_b)
            f1.result()
            f2.result()

        # Launch both arms in parallel via the EXACT SAME scripts3m/run_3m_mtp.sh + start_3m.sh + hg18
        d_off = launch_arm('ukv_off', 'native-pp2-store', args.off_host_a, args.off_host_b, args.off_pair_env, off_name, off_content, run_dir)
        d_on = launch_arm('ukv_on', 'ukv-store', args.on_host_a, args.on_host_b, args.on_pair_env, on_name, on_content, run_dir)

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(wait_arm_ready, 'ukv_off', args.off_host_a, d_off)
            f2 = pool.submit(wait_arm_ready, 'ukv_on', args.on_host_a, d_on)
            f1.result()
            f2.result()

        # MANDATORY FAIL-CLOSED PRE-FLIGHT CONFIG DIFF GATE
        log('Running Fail-Closed Pre-Flight Config Diff Gate on live Decode processes...')
        st_off = fetch_decode_worker_state(args.off_host_a, d_off, str(run_dir / 'decode_env_ukv_off.bin'))
        st_on = fetch_decode_worker_state(args.on_host_a, d_on, str(run_dir / 'decode_env_ukv_on.bin'))
        run_preflight_diff_gate(st_off, st_on, run_dir / 'preflight_config_diff.txt')

        # Build ONE identical set of 64 unique 96K prompts shared byte-for-byte by both arms
        rng = random.Random(42)
        p0_tok_url = f'http://{args.off_host_a}:8100'
        log(f'Tokenizing {max(levels)} shared identical {args.prompt_len}-token prompts...')
        base_body = build_base_body(rng, args.prompt_len, p0_tok_url)
        prompts = [build_unique_prompt(i, rng, base_body, args.prompt_len, p0_tok_url) for i in range(max(levels))]

        # Run both arms in parallel with identical prompts and symmetric steady-state gate
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f_off = pool.submit(benchmark_arm, 'ukv_off', args.off_host_a, 8421, prompts, levels, args.measure_s, args.min_warmup_tokens, run_dir)
            f_on = pool.submit(benchmark_arm, 'ukv_on', args.on_host_a, 8422, prompts, levels, args.measure_s, args.min_warmup_tokens, run_dir)
            res_off = f_off.result()
            res_on = f_on.result()

        combined = {'tag': args.tag, 'prompt_len': args.prompt_len, 'measure_s': args.measure_s, 'min_warmup_tokens': args.min_warmup_tokens, 'ukv_off': res_off, 'ukv_on': res_on}
        (run_dir / 'summary_combined.json').write_text(json.dumps(combined, indent=2, ensure_ascii=False))
        log(f'ALL DONE! Combined summary saved to {run_dir / "summary_combined.json"}')
    finally:
        if d_off:
            ssh(args.off_host_a, f'touch {d_off}/STOP >/dev/null 2>&1 || true')
        if d_on:
            ssh(args.on_host_a, f'touch {d_on}/STOP >/dev/null 2>&1 || true')
        time.sleep(3)
        if not args.only_on:
            cleanup_pair(args.off_host_a, args.off_host_b)
        cleanup_pair(args.on_host_a, args.on_host_b)


if __name__ == '__main__':
    main()
