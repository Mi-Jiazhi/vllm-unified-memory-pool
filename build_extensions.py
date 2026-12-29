#!/usr/bin/env python3
"""Build the three standalone UKV modules using the selected server interpreter."""

import argparse
import json
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

TREES = json.loads(Path(__file__).with_name("manifest.json").read_text())["trees"]
MODULES = ("unified_kv_detect", "unified_kv_lru", "unified_kv_peer_fetch")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", required=True, type=Path, help="Restored data root")
    parser.add_argument(
        "--tree", required=True, choices=[k for k, v in TREES.items() if "extensions" in v]
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = args.dest.resolve() / "ukv3m/agentx_repro/trees"
    out = root / TREES[args.tree]["extensions"]
    # LEASH explicitly imports the non-LEASH tree's extensions via PYTHONPATH.
    source = root / out.name.removesuffix("_ext")
    if not (root / args.tree).is_dir():
        parser.error(f"Restore {args.tree} first")
    if out.exists():
        parser.error(f"Not overwriting {out}; reuse it or build in a new restore")
    for module in MODULES:
        if not (source / "csrc" / module / "setup.py").is_file():
            parser.error(f"Also restore --tree {source.name} for {out.name}")
    env = os.environ.copy()
    env.setdefault("TORCH_CUDA_ARCH_LIST", "9.0")
    print("Extension source:", source, "Output:", out, flush=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        lib = Path(tmp) / "lib"
        for module in MODULES:
            folder = source / "csrc" / module
            cmd = [
                sys.executable, "setup.py", "build_ext",
                "--build-lib", str(lib), "--build-temp", str(Path(tmp) / module),
            ]
            print(folder, shlex.join(cmd), flush=True)
            if not args.dry_run:
                subprocess.run(cmd, cwd=folder, env=env, check=True)
                if not any(lib.glob(f"{module}*.so")):
                    raise RuntimeError(f"No shared library produced for {module}")
        if not args.dry_run:
            lib.rename(out)


if __name__ == "__main__":
    main()
