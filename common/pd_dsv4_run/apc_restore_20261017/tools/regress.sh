#!/usr/bin/env bash
# Usage: regress.sh <tree> <out>
cd "$1" && PYTHONPATH="$1" UNIFIED_KV_CONSERVE_POOL=0 CUDA_VISIBLE_DEVICES="" timeout 3600 \
  /dockerdata/vllm-unified-memory-pool/.venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/v1/unified_kv tests/v1/core -rfE > "$2.full" 2>&1
rg "^(FAILED|ERROR) |[0-9]+ (passed|failed|error)" "$2.full" > "$2"
