#!/usr/bin/env bash
# Usage: mkwt.sh <worktree-dir> <commit-ish>
# Creates a git worktree and symlinks the main tree's ignored build artifacts
# under vllm/ (compiled extensions, vendored third_party, _version.py).
set -euo pipefail
MAIN=/dockerdata/vllm-unified-memory-pool
WT=$1
REF=$2
cd "$MAIN"
git worktree add --detach "$WT" "$REF"
git ls-files -oi --exclude-standard vllm \
  | grep -v -e '__pycache__' -e '\.pyc$' \
  | while read -r f; do
      [ -e "$WT/$f" ] && continue
      mkdir -p "$WT/$(dirname "$f")"
      ln -s "$MAIN/$f" "$WT/$f"
    done
echo "worktree $WT at $(git -C "$WT" rev-parse --short HEAD)"
