#!/usr/bin/env bash
# Freeze trees/headck3 = trees/headck2 (hard links) + the local-hit probe
# (UNIFIED_KV_HIT_PROBE=1 logs what keeps each new request from a longer local hit).
set -euo pipefail
REPO=/dockerdata/vllm-unified-memory-pool
TREES=/dockerdata/agentx_repro/trees
cd "$TREES"
[[ -e headck3 ]] && { echo "trees/headck3 exists" >&2; exit 1; }
cp -al headck2 headck3
ln -sfn headsr_ext headck3_ext
changed=$(cd "$REPO" && { diff -rq --exclude=__pycache__ --exclude='*.so' "$TREES/headck2/vllm" vllm || true; } \
  | sed -E 's#^Files [^ ]+ and (vllm/[^ ]+) differ$#\1#; s#^Only in (vllm/[^:]*): (.*)$#\1/\2#')
[[ -n "$changed" ]] || { echo "no changed files found" >&2; exit 1; }
for f in $changed; do
  # Hard-linked tree: replace the link, never write through it.
  rm -f "headck3/$f"
  cp -p "$REPO/$f" "headck3/$f"
  echo "replaced $f"
done
diff -ruN --exclude=__pycache__ --exclude='*.so' headck2/vllm headck3/vllm > headck3/hit_probe.diff || true
echo "$(cat headck2/COMMIT) + hit_probe.diff (UNIFIED_KV_HIT_PROBE=1: per new request, local / external hits and the holders of the blocks a longer local hit would need)" > headck3/COMMIT.new
rm -f headck3/COMMIT
mv headck3/COMMIT.new headck3/COMMIT
# The headck2 files must be untouched.
(cd "$REPO" && for f in $changed; do
  [[ -f "$TREES/headck2/$f" ]] || continue
  if cmp -s "$TREES/headck2/$f" "$TREES/headck3/$f"; then
    echo "headck3/$f not replaced" >&2
    exit 1
  fi
done)
diff -rq --exclude=__pycache__ --exclude='*.so' "$REPO/vllm" headck3/vllm && echo "headck3/vllm == working tree vllm"
wc -l headck3/hit_probe.diff
