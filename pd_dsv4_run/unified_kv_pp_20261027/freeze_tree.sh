#!/usr/bin/env bash
# Freeze trees/<name> = trees/<base> (hard links) + every vllm/ file of the
# working tree that differs from it. Usage: freeze_tree.sh NAME BASE NOTE
# The E2E runs load the frozen copy, so the working tree can keep changing.
set -euo pipefail
NAME=${1:?name}; BASE=${2:?base}; NOTE=${3:?note}
REPO=/dockerdata/vllm-unified-memory-pool
TREES=/dockerdata/agentx_repro/trees
cd "$TREES"
[[ -e "$NAME" ]] && { echo "trees/$NAME exists" >&2; exit 1; }
cp -al "$BASE" "$NAME"
ln -sfn "$(readlink "${BASE}_ext")" "${NAME}_ext"
changed=$(cd "$REPO" && { diff -rq --exclude=__pycache__ --exclude='*.so' "$TREES/$BASE/vllm" vllm || true; } \
  | sed -E 's#^Files [^ ]+ and (vllm/[^ ]+) differ$#\1#; s#^Only in (vllm/[^:]*): (.*)$#\1/\2#')
[[ -n "$changed" ]] || { echo "no changed files found" >&2; exit 1; }
for f in $changed; do
  # Hard-linked tree: replace the link, never write through it.
  rm -rf "$NAME/$f"
  cp -a "$REPO/$f" "$NAME/$f"
  echo "replaced $f"
done
diff -ruN --exclude=__pycache__ --exclude='*.so' "$BASE/vllm" "$NAME/vllm" > "$NAME/$NAME.diff" || true
echo "$(cat "$BASE/COMMIT") + $NAME.diff ($NOTE)" > "$NAME/COMMIT.new"
rm -f "$NAME/COMMIT"
mv "$NAME/COMMIT.new" "$NAME/COMMIT"
diff -rq --exclude=__pycache__ --exclude='*.so' "$REPO/vllm" "$NAME/vllm" && echo "$NAME/vllm == working tree vllm"
wc -l "$NAME/$NAME.diff"
