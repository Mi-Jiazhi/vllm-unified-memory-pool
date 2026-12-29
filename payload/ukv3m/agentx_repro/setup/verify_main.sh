#!/usr/bin/env bash
# Check the main-baseline software on each node against REF (default
# 28.12.26.15): file count and bytes of the baseline tree and the venv
# (/dockerdata/.vllm_main, a directory or a link to /dockerdata/.vllm)
# (bytecode caches excluded: they differ by what each host ran), md5 of the two
# fixed files, _version.py and every built .so in the tree, every REF cache
# file present, and `import vllm, mooncake` resolving to the tree through
# PYTHONPATH (as start_main.sh runs it).
# Usage: verify_main.sh IP [IP ...]   Env: REF, TREE (/dockerdata/vllm_main).
REF=${REF:-28.12.26.15}
TREE=${TREE:-/dockerdata/vllm_main}
VENV=/dockerdata/.vllm_main
SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -p 36022"
SUM="for p in $TREE/ $VENV/; do echo \"\$p \$(find \$p ! -type d ! -path '*/__pycache__/*' | wc -l) \$(find \$p -type f ! -path '*/__pycache__/*' -printf '%s\n' | awk '{s+=\$1} END {printf \"%.0f\", s}')\"; done
cd $TREE && md5sum vllm/v1/worker/gpu_model_runner.py vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py vllm/v1/core/sched/scheduler.py vllm/_version.py
find vllm -name '*.so' -type f | sort | xargs md5sum | md5sum"
# The venv's FlashInfer is 0.6.13; other versions' caches belong to other environments.
CACHES="/root/.cache/flashinfer/0.6.13 /root/.cache/vllm/deep_gemm /root/.triton /root/.nv"
ref=$($SSH root@$REF "$SUM")
ref_cache=$($SSH root@$REF "find $CACHES -type f -printf '%p %s\n' 2>/dev/null | sort")
for ip in "$@"; do
  got=$($SSH root@$ip "$SUM")
  missing=$(comm -23 <(echo "$ref_cache") <($SSH root@$ip "find $CACHES -type f -printf '%p %s\n' 2>/dev/null | sort") | wc -l)
  imp=$($SSH root@$ip "cd /tmp && PYTHONPATH=$TREE $VENV/bin/python -c 'import vllm, mooncake, os; print(vllm.__file__, os.path.dirname(mooncake.__file__))' 2>&1 | tail -1")
  if [[ "$got" == "$ref" && "$missing" == 0 && "$imp" == $TREE/vllm/__init__.py* ]]; then
    echo "$ip OK ($imp)"
  else
    echo "$ip MISMATCH missing_cache_files=$missing import=$imp"; diff <(echo "$ref") <(echo "$got")
  fi
done
