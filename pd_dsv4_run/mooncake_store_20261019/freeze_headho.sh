#!/usr/bin/env bash
# Freeze trees/headho = trees/headsr (hard links) + the handoff-export change.
set -euo pipefail
REPO=/dockerdata/vllm-unified-memory-pool
TREES=/dockerdata/agentx_repro/trees
cd "$TREES"
[[ -e headho ]] && { echo "trees/headho exists" >&2; exit 1; }
cp -al headsr headho
ln -sfn headsr_ext headho_ext
changed=$(cd "$REPO" && { diff -rq --exclude=__pycache__ --exclude='*.so' "$TREES/headsr/vllm" vllm || true; } \
  | sed -E 's#^Files [^ ]+ and (vllm/[^ ]+) differ$#\1#; s#^Only in (vllm/[^:]*): (.*)$#\1/\2#')
[[ -n "$changed" ]] || { echo "no changed files found" >&2; exit 1; }
for f in $changed; do
  # Hard-linked tree: replace the link, never write through it.
  rm -f "headho/$f"
  cp -p "$REPO/$f" "headho/$f"
  echo "replaced $f"
done
diff -ruN --exclude=__pycache__ --exclude='*.so' headsr/vllm headho/vllm > headho/handoff_export.diff || true
echo "c7664ddd04 + bundle_fix.diff + ring_fix.diff + export_checkpoint_tails.diff + handoff_export.diff (UNIFIED_KV_STORE_EXPORT_AT_HANDOFF: the prompt is exported to the store at the handoff; each producer rank withholds the consumer's owner binding until its copy stopped reading)" > headho/COMMIT.new
rm -f headho/COMMIT
mv headho/COMMIT.new headho/COMMIT
# The headsr files must be untouched.
(cd "$REPO" && for f in $changed; do
  [[ -f "$TREES/headsr/$f" ]] || continue
  cmp -s "$TREES/headsr/$f" "$TREES/headho/$f" && { echo "headho/$f not replaced" >&2; exit 1; }
done)
diff -rq --exclude=__pycache__ --exclude='*.so' "$REPO/vllm" headho/vllm && echo "headho/vllm == working tree vllm"
wc -l headho/handoff_export.diff
