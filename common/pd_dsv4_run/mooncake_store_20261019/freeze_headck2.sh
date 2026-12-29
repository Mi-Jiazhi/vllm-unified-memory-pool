#!/usr/bin/env bash
# Freeze trees/headck2 = trees/headck (hard links) + checkpoint pins as hit readers
# change (a block held only by checkpoint pins may serve a local hit).
set -euo pipefail
REPO=/dockerdata/vllm-unified-memory-pool
TREES=/dockerdata/agentx_repro/trees
cd "$TREES"
[[ -e headck2 ]] && { echo "trees/headck2 exists" >&2; exit 1; }
cp -al headck headck2
ln -sfn headsr_ext headck2_ext
changed=$(cd "$REPO" && { diff -rq --exclude=__pycache__ --exclude='*.so' "$TREES/headck/vllm" vllm || true; } \
  | sed -E 's#^Files [^ ]+ and (vllm/[^ ]+) differ$#\1#; s#^Only in (vllm/[^:]*): (.*)$#\1/\2#')
[[ -n "$changed" ]] || { echo "no changed files found" >&2; exit 1; }
for f in $changed; do
  # Hard-linked tree: replace the link, never write through it.
  rm -f "headck2/$f"
  cp -p "$REPO/$f" "headck2/$f"
  echo "replaced $f"
done
diff -ruN --exclude=__pycache__ --exclude='*.so' headck/vllm headck2/vllm > headck2/checkpoint_hit_readers.diff || true
echo "$(cat headck/COMMIT) + checkpoint_hit_readers.diff (with step writes on, a block held only by checkpoint pins may still serve a local hit: those pins only read)" > headck2/COMMIT.new
rm -f headck2/COMMIT
mv headck2/COMMIT.new headck2/COMMIT
# The headck files must be untouched.
(cd "$REPO" && for f in $changed; do
  [[ -f "$TREES/headck/$f" ]] || continue
  if cmp -s "$TREES/headck/$f" "$TREES/headck2/$f"; then
    echo "headck2/$f not replaced" >&2
    exit 1
  fi
done)
diff -rq --exclude=__pycache__ --exclude='*.so' "$REPO/vllm" headck2/vllm && echo "headck2/vllm == working tree vllm"
wc -l headck2/checkpoint_hit_readers.diff
