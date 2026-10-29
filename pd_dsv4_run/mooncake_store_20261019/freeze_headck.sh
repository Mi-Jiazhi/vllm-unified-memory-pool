#!/usr/bin/env bash
# Freeze trees/headck = trees/headho (hard links) + the checkpoint step-write
# change (UNIFIED_KV_STORE_CHECKPOINT_STEP_WRITE).
set -euo pipefail
REPO=/dockerdata/vllm-unified-memory-pool
TREES=/dockerdata/agentx_repro/trees
cd "$TREES"
[[ -e headck ]] && { echo "trees/headck exists" >&2; exit 1; }
cp -al headho headck
ln -sfn headsr_ext headck_ext
changed=$(cd "$REPO" && { diff -rq --exclude=__pycache__ --exclude='*.so' "$TREES/headho/vllm" vllm || true; } \
  | sed -E 's#^Files [^ ]+ and (vllm/[^ ]+) differ$#\1#; s#^Only in (vllm/[^:]*): (.*)$#\1/\2#')
[[ -n "$changed" ]] || { echo "no changed files found" >&2; exit 1; }
for f in $changed; do
  # Hard-linked tree: replace the link, never write through it.
  rm -f "headck/$f"
  cp -p "$REPO/$f" "headck/$f"
  echo "replaced $f"
done
diff -ruN --exclude=__pycache__ --exclude='*.so' headho/vllm headck/vllm > headck/checkpoint_step_write.diff || true
echo "$(cat headho/COMMIT) + checkpoint_step_write.diff (UNIFIED_KV_STORE_CHECKPOINT_STEP_WRITE: each window / state checkpoint tail is pinned in the step that computes it and written to the store right away; the pins are released once every rank stored it)" > headck/COMMIT.new
rm -f headck/COMMIT
mv headck/COMMIT.new headck/COMMIT
# The headho files must be untouched.
(cd "$REPO" && for f in $changed; do
  [[ -f "$TREES/headho/$f" ]] || continue
  if cmp -s "$TREES/headho/$f" "$TREES/headck/$f"; then
    echo "headck/$f not replaced" >&2
    exit 1
  fi
done)
diff -rq --exclude=__pycache__ --exclude='*.so' "$REPO/vllm" headck/vllm && echo "headck/vllm == working tree vllm"
wc -l headck/checkpoint_step_write.diff
