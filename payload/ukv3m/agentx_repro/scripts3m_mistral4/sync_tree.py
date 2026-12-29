#!/usr/bin/env python3
"""Mirror a worktree's vllm/ python sources into a runtime tree, keeping the
runtime tree's compiled artifacts (.so, third_party, vllm-rs, _version.py)."""
import filecmp
import os
import shutil
import sys

KEEP_SUFFIX = (".so",)
KEEP_NAMES = {"_version.py"}
KEEP_DIRS = {"third_party", "vllm-rs", "__pycache__"}
KEEP_SUBPATHS = {"vllm_flash_attn/cute", "vllm_flash_attn/layers", "vllm_flash_attn/ops"}


def keep(rel: str) -> bool:
    parts = rel.split(os.sep)
    if any(p in KEEP_DIRS for p in parts):
        return True
    if os.path.basename(rel) in KEEP_NAMES:
        return True
    if any(os.path.basename(rel).endswith(s) or ".so." in os.path.basename(rel)
           for s in KEEP_SUFFIX):
        return True
    return any(rel == p or rel.startswith(p + os.sep) for p in KEEP_SUBPATHS)


def main(src: str, dst: str) -> None:
    copied = removed = 0
    src_files = set()
    for root, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for f in files:
            rel = os.path.relpath(os.path.join(root, f), src)
            if keep(rel):
                continue
            src_files.add(rel)
            s, d = os.path.join(src, rel), os.path.join(dst, rel)
            if os.path.exists(d) and filecmp.cmp(s, d, shallow=False):
                continue
            os.makedirs(os.path.dirname(d), exist_ok=True)
            shutil.copy2(s, d)
            copied += 1
    for root, dirs, files in os.walk(dst):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for f in files:
            rel = os.path.relpath(os.path.join(root, f), dst)
            if keep(rel) or rel in src_files:
                continue
            os.remove(os.path.join(dst, rel))
            removed += 1
    print(f"copied={copied} removed={removed}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
