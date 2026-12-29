#!/usr/bin/env bash
# Smoke (p2, 240 s) for every deployment before the sweep.
. /dockerdata/agentx_repro/env.sh
R=/dockerdata/agentx_repro/runs/smoke_$(date +%Y%m%d_%H%M)
mkdir -p "$R"
exec >>"$R/orchestrator.log" 2>&1
for dep in ukv-pre mooncake ukv-post; do
  py=$UKV_PY; [[ $dep == mooncake ]] && py=$BASE_PY
  echo "$(date -Is) start $dep"
  "$CLIENT_PY" /dockerdata/agentx_repro/scripts/run_case.py --run-root "$R/$dep" --cases 2:240 \
    --deployment "$dep" --model-path "$MODEL_PATH" --dataset-dir "$DATASET_DIR" --hf-home "$HF_HOME" \
    --vllm-python "$py" --client-python "$CLIENT_PY"
  echo "$(date -Is) end $dep exit=$?"
done
touch "$R/DONE"
