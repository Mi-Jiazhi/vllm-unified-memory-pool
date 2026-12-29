#!/usr/bin/env bash
# Freeze trees/headck4 = trees/headck3 (hard links) + deduplicated archive offers
# (a byte-identical resent archive offer is answered without decoding its plan again).
set -euo pipefail
REPO=/dockerdata/vllm-unified-memory-pool
TREES=/dockerdata/agentx_repro/trees
cd "$TREES"
[[ -e headck4 ]] && { echo "trees/headck4 exists" >&2; exit 1; }
cp -al headck3 headck4
ln -sfn headsr_ext headck4_ext
changed=$(cd "$REPO" && { diff -rq --exclude=__pycache__ --exclude='*.so' "$TREES/headck3/vllm" vllm || true; } \
  | sed -E 's#^Files [^ ]+ and (vllm/[^ ]+) differ$#\1#; s#^Only in (vllm/[^:]*): (.*)$#\1/\2#')
[[ -n "$changed" ]] || { echo "no changed files found" >&2; exit 1; }
for f in $changed; do
  # Hard-linked tree: replace the link, never write through it.
  rm -f "headck4/$f"
  cp -p "$REPO/$f" "headck4/$f"
  echo "replaced $f"
done
diff -ruN --exclude=__pycache__ --exclude='*.so' headck3/vllm headck4/vllm > headck4/offer_dedup.diff || true
echo "$(cat headck3/COMMIT) + offer_dedup.diff (a consumer resends each archive offer every 0.1 s until answered; the producer now answers byte-identical copies of an offer it already took without decoding and validating the whole plan again)" > headck4/COMMIT.new
rm -f headck4/COMMIT
mv headck4/COMMIT.new headck4/COMMIT
# The headck3 files must be untouched.
(cd "$REPO" && for f in $changed; do
  [[ -f "$TREES/headck3/$f" ]] || continue
  if cmp -s "$TREES/headck3/$f" "$TREES/headck4/$f"; then
    echo "headck4/$f not replaced" >&2
    exit 1
  fi
done)
diff -rq --exclude=__pycache__ --exclude='*.so' "$REPO/vllm" headck4/vllm && echo "headck4/vllm == working tree vllm"
wc -l headck4/offer_dedup.diff
