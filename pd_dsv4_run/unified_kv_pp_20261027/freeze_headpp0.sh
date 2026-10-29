#!/usr/bin/env bash
# Freeze trees/headpp0 = trees/headck4 (hard links) + the working tree at
# 47a35d0014 (step writes on by default; staging sized from --max-num-seqs).
# The PP work edits vllm/ in place; the half-model Pro runs (M5a) load this
# copy so they never see a half-written change.
set -euo pipefail
REPO=/dockerdata/vllm-unified-memory-pool
TREES=/dockerdata/agentx_repro/trees
cd "$TREES"
[[ -e headpp0 ]] && { echo "trees/headpp0 exists" >&2; exit 1; }
cp -al headck4 headpp0
ln -sfn headsr_ext headpp0_ext
changed=$(cd "$REPO" && { diff -rq --exclude=__pycache__ --exclude='*.so' "$TREES/headck4/vllm" vllm || true; } \
  | sed -E 's#^Files [^ ]+ and (vllm/[^ ]+) differ$#\1#; s#^Only in (vllm/[^:]*): (.*)$#\1/\2#')
[[ -n "$changed" ]] || { echo "no changed files found" >&2; exit 1; }
for f in $changed; do
  if [[ -d "$REPO/$f" ]]; then
    rm -rf "headpp0/$f"
    cp -a "$REPO/$f" "headpp0/$f"
  else
    # Hard-linked tree: replace the link, never write through it.
    rm -f "headpp0/$f"
    cp -p "$REPO/$f" "headpp0/$f"
  fi
  echo "replaced $f"
done
diff -ruN --exclude=__pycache__ --exclude='*.so' headck4/vllm headpp0/vllm > headpp0/headpp0.diff || true
echo "$(cd "$REPO" && git rev-parse --short HEAD) working tree (vllm/ only; headck4 + step writes on by default + staging sized from --max-num-seqs)" > headpp0/COMMIT.new
rm -f headpp0/COMMIT
mv headpp0/COMMIT.new headpp0/COMMIT
diff -rq --exclude=__pycache__ --exclude='*.so' "$REPO/vllm" headpp0/vllm && echo "headpp0/vllm == working tree vllm"
wc -l headpp0/headpp0.diff
