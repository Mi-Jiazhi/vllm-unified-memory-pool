#!/usr/bin/env bash
set -euxo pipefail
uv venv --python 3.12 /dockerdata/agentx_repro/vllm-venv
cd /dockerdata/agentx_repro/vllm-upstream
VLLM_USE_PRECOMPILED=1 uv pip install --python /dockerdata/agentx_repro/vllm-venv/bin/python -e .
uv pip install --python /dockerdata/agentx_repro/vllm-venv/bin/python mooncake-transfer-engine-cuda13==0.3.13.post1
/dockerdata/agentx_repro/vllm-venv/bin/python -c "import vllm, mooncake.engine, torch; print(vllm.__version__, torch.__version__)"
echo BUILD_OK
