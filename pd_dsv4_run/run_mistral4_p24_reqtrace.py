"""Run the original P24 point with producer request tracing and a fresh output tag."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path("/dockerdata/ukv3m/agentx_repro")
POINT = ROOT / "scripts3m_mistral4/run_tracelab_mistral4_ukv_v5_wire_point.sh"
RUNS = ROOT / (
    "runs12n/tracelab_2p2d_mistral4_nvfp4_dspark3_isl512k_20261205/"
    "mistral4/ukv_tp4"
)
BASE = "p24_r12_popt_c2k_minl_csa16_safenvls_dspark3_opt_v5_warmnvls_wire"
TAG = BASE + "_reqtrace_20261207a"
HOSTS = ["28.12.130.156", "28.12.26.167", "28.12.25.181", "28.12.129.138"]
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-o",
       "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-o",
       "LogLevel=ERROR", "-p", "36022"]


def main():
    src = POINT.read_bytes()
    if hashlib.md5(src).hexdigest() != "858f819c8ede269b7ec71d6e2fd903ae":
        sys.exit("Baseline point script changed; stopping")
    dest = RUNS / TAG
    if dest.exists():
        sys.exit(f"Refusing existing output: {dest}")
    script = src.decode()
    edits = {
        'TAG="p${PAR}_r12_popt_c2k_minl_csa16_safenvls_dspark3_opt_v5_warmnvls_wire"':
            f'TAG="{TAG}"',
        '--extra-p-env "': '--extra-p-env "UNIFIED_KV_REQ_TRACE=1 ',
        'rm -rf "$OUT"': '[ ! -e "$OUT" ] || exit 1',
    }
    for old, new in edits.items():
        if script.count(old) != 1:
            sys.exit(f"Cannot apply one-time replacement: {old}")
        script = script.replace(old, new)
    for host in HOSTS:
        check = (f"test ! -e '{dest}' && "
                 "pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) "
                 "&& test -z \"$pids\"")
        subprocess.run(SSH + ["root@" + host, check], check=True)
    env = os.environ.copy()
    for key in ("MISTRAL_TREE_OVERRIDE", "SHARED_MASTER_PORT"):
        if key in env:
            sys.exit(f"Unexpected launcher override: {key}")
    subprocess.run(["bash", "-c", script, str(POINT), "24", "8193", *HOSTS, "1800"],
                   stdin=subprocess.DEVNULL, env=env, check=True)
    status = json.loads((dest / "status.json").read_text())
    if status.get("status") != "completed" or status.get("client_returncode") != 0:
        sys.exit(f"Benchmark did not complete: {status.get('error', status['status'])}")
    for name in ("summary_full.json", "summary_steady900.json"):
        if not (dest / name).is_file():
            sys.exit(f"Missing summary: {dest / name}")


if __name__ == "__main__":
    main()
