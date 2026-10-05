"""Exact-match DeepSeek V4 LongBench v2 P/D regression with the current tree.

Usage: run_accuracy.py <label> <batch> [KEY=VALUE ...]

The base environment is the ``environment`` dict of a launch.json written by
an earlier bench run (UKV_ACC_LAUNCH_JSON). That file is machine-specific and
not in the repo; the keys that matter are listed in
host-idle-gc-20261005/README.md ("精度门的基础环境").
"""

import hashlib
import json
import os
import subprocess
import sys

REPO = "/dockerdata/vllm-unified-memory-pool"
SRC = os.environ.get(
    "UKV_ACC_LAUNCH_JSON",
    "/dockerdata/ukv-reap-20260921/wbvec-trace-b16-20260924-094910-engines/launch.json",
)
FILES = [
    "vllm/v1/unified_kv/worker_placement.py",
    "vllm/v1/unified_kv/writeback_worker.py",
    "vllm/v1/worker/gpu_model_runner.py",
    "vllm/v1/worker/block_table.py",
    "vllm/v1/attention/backend.py",
    "vllm/models/deepseek_v4/sparse_mla.py",
    "vllm/models/deepseek_v4/compressor.py",
    "vllm/v1/attention/backends/utils.py",
    "vllm/v1/attention/backends/mla/sparse_swa.py",
]

label, batch = sys.argv[1], sys.argv[2]
out = f"/dockerdata/ukv-reap-20260921/prestep-{label}"
os.makedirs(out, exist_ok=True)

launch = json.load(open(SRC))
env = {
    k: v
    for k, v in launch["environment"].items()
    if not k.startswith(("BASH_FUNC_", "CODEBUDDY_", "VSCODE_", "BENCH_"))
    and k not in ("BASH_ENV", "NODE_OPTIONS")
}
env.update(
    UNIFIED_KV_DEBUG_CHECK_FAULT="1",
    UNIFIED_KV_PD_BATCH_SIZES=str(batch),
    UNIFIED_KV_PD_PREFILL_LOG=f"{out}/prefill.log",
    UNIFIED_KV_PD_DECODE_LOG=f"{out}/decode.log",
    UNIFIED_KV_PD_PROXY_LOG=f"{out}/proxy.log",
)
env.update(arg.split("=", 1) for arg in sys.argv[3:])
command = ["bash", "pd_dsv4_run/run_unified_kv_pd_longbench.sh", "--mode", "pd"]
hashes = {
    f: hashlib.sha256(open(f"{REPO}/{f}", "rb").read()).hexdigest() for f in FILES
}
json.dump(
    {"label": label, "hashes": hashes, "environment": env, "command": command},
    open(f"{out}/launch.json", "w"),
    indent=2,
)
rc = subprocess.call(command, env=env, cwd=REPO)
open(f"{out}/run.rc", "w").write(str(rc))
sys.exit(rc)
