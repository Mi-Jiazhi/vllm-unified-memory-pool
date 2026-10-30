"""Run the LongBench v2 P/D regression once per batch size.

Batch sizes come from UKV_LB_BATCH_SIZES (default "1 8"); every other setting
(DSV4_REGRESSION_*, the proxy URLs) passes through. Exits non-zero when any
batch size fails.
"""

import os
import subprocess
import sys

SCRIPT = (
    "/dockerdata/vllm-unified-memory-pool/tests/models/deepseek_v4/"
    "run_unified_kv_longbench_v2_regression.py"
)

status = 0
for batch_size in os.environ.get("UKV_LB_BATCH_SIZES", "1 8").split():
    print(f"=== P/D regression: batch_size={batch_size} ===", flush=True)
    rc = subprocess.call(
        [sys.executable, SCRIPT, *sys.argv[1:]],
        env={**os.environ, "DSV4_REGRESSION_BATCH_SIZE": batch_size},
    )
    print(f"=== batch_size={batch_size} exit={rc} ===", flush=True)
    status = status or rc
sys.exit(status)
