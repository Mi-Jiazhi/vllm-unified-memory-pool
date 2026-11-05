#!/usr/bin/env python
"""Build the AKA operator for the DeepSeek V4 copy_mode 9 row engine.

The evaluator's frozen driver and the V0 candidate are cut out of the
production sources symbol by symbol, never copied by hand, so they cannot
drift from ``csrc/unified_kv_peer_fetch``:

  render   write ``reference.py`` and ``input.py`` of the
           operator directory (V0 = the production DSV4 row engine)
  header   turn a candidate ``kernel.py`` into ``ukv_copy_candidate_rows.cuh``
           for the production kernel (namespace ukv_masked_candidate)

Usage:
    .venv/bin/python pd_dsv4_run/aka_mode9/contract.py render \
        --op-dir /dockerdata/aka-ops/ukv_peer_copy_rows_dsv4 \
        --data /dockerdata/aka-ops/data/ukv_rows_dsv4.npz
    .venv/bin/python pd_dsv4_run/aka_mode9/contract.py header \
        --kernel winner/kernel.py --ctas 3 \
        --out csrc/unified_kv_peer_fetch/ukv_copy_candidate_rows.cuh
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CSRC = REPO / "csrc"
PEER_FETCH = CSRC / "unified_kv_peer_fetch" / "unified_kv_peer_fetch.cu"
MARK = CSRC / "unified_kv_mark.cuh"
WRITEBACK = CSRC / "unified_kv_writeback.cuh"
CANDIDATE_HEADER = CSRC / "unified_kv_peer_fetch" / "ukv_copy_candidate.cuh"
HERE = Path(__file__).resolve().parent


# Production sources are read at this git revision (render --source-rev), so
# working-tree edits to csrc/ never leak into a rendered evaluator unless
# asked for with --source-rev WORKTREE.
SOURCE_REV = "HEAD"
WORKTREE = "WORKTREE"


def _production(path: Path) -> str:
    import subprocess

    if SOURCE_REV == WORKTREE:
        return path.read_text()
    relative = path.relative_to(REPO).as_posix()
    return subprocess.run(
        ["git", "-C", str(REPO), "show", f"{SOURCE_REV}:{relative}"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def _leading_comment_start(lines: list[str], index: int) -> int:
    while index > 0 and lines[index - 1].lstrip().startswith("//"):
        index -= 1
    return index


def _block_end(lines: list[str], start: int) -> int:
    """Index of the line closing the first brace block from ``start`` (or the
    first ``;`` when the declaration has no body)."""
    depth = 0
    opened = False
    for index in range(start, len(lines)):
        code = lines[index].split("//", 1)[0]
        for char in code:
            if char == "{":
                depth += 1
                opened = True
            elif char == "}":
                depth -= 1
        if opened and depth == 0:
            return index
        if not opened and code.rstrip().endswith(";"):
            return index
    raise ValueError(f"unterminated declaration at line {start + 1}")


def extract(source: str, anchor: str, *, occurrence: int = 0) -> str:
    """The declaration whose first line starts with ``anchor`` (after
    indentation), with its leading comment block."""
    lines = source.splitlines()
    hits = [i for i, line in enumerate(lines) if line.lstrip().startswith(anchor)]
    if len(hits) <= occurrence:
        raise ValueError(f"anchor not found: {anchor!r}")
    start = _head_start(lines, hits[occurrence])
    end = _block_end(lines, start)
    return "\n".join(lines[_leading_comment_start(lines, start) : end + 1])


def _head_start(lines: list[str], start: int) -> int:
    """Pull in a split declaration head: a template line or a return type on
    the lines above ``start``."""
    while start > 0:
        previous = lines[start - 1].strip()
        if not previous or previous.startswith(("//", "#")) or previous[-1] in ";}{":
            break
        start -= 1
    return start


def extract_range(source: str, first: str, stop: str) -> str:
    """Lines from the one starting with ``first`` up to (excluding) ``stop``."""
    lines = source.splitlines()
    begin = next(i for i, line in enumerate(lines) if line.startswith(first))
    end = next(i for i in range(begin + 1, len(lines)) if lines[i].startswith(stop))
    begin = _leading_comment_start(lines, _head_start(lines, begin))
    return "\n".join(lines[begin:end]).rstrip()


def substitute_once(text: str, pattern: str, replacement: str) -> str:
    result, count = re.subn(pattern, lambda _: replacement, text)
    if count != 1:
        raise ValueError(f"expected one match of {pattern!r}, found {count}")
    return result


# The evaluator's bad-input case waits out this bound on every unknown id; the
# production value (12.8 s) only covers the eager install race.
EVAL_UNKNOWN_ID_RETRY_NS = 2_000_000


def driver_prelude() -> str:
    cu = _production(PEER_FETCH)
    mark = _production(MARK)
    writeback = _production(WRITEBACK)
    parts = [
        "// Extracted from csrc/unified_kv_mark.cuh",
        extract(mark, "constexpr int UKV_MAX_BATCH_REQUESTS"),
        extract(mark, "constexpr int UKV_MAX_PAGES_PER_REQUEST"),
        extract(mark, "enum UkvFault"),
        extract(mark, "struct alignas(128) FetchControl"),
        extract(mark, "__device__ __forceinline__ void ukv_raise_fault("),
        "// Extracted from csrc/unified_kv_writeback.cuh",
        "namespace ukv_writeback {",
        extract(writeback, "constexpr int UKV_WRITEBACK_MAX_ENTRIES"),
        extract(writeback, "struct WritebackEntry"),
        extract(writeback, "struct alignas(128) WritebackDescriptor"),
        "}  // namespace ukv_writeback",
        "// Extracted from csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu",
        substitute_once(
            extract_range(
                cu,
                "constexpr int UKV_MAX_MISS_PAGES",
                "struct alignas(128) FetchRequest {",
            ),
            r"UKV_UNKNOWN_ID_RETRY_NS =\s*\d+ull;",
            f"UKV_UNKNOWN_ID_RETRY_NS = {EVAL_UNKNOWN_ID_RETRY_NS}ull;",
        ),
        extract_range(cu, "struct alignas(128) FetchRequest {", "// Device helpers"),
        extract_range(
            cu,
            "ukv_acquire_load_u32(const uint32_t* address) {",
            "// §6.1 Decode: build the compact miss-page list",
        ),
        # Every engine the persistent kernel names, the writeback worker and
        # the resolve primitives: production compiles them all into the DSV4
        # instantiation (as runtime-dead branches), and they shape its
        # register allocation. The range opens the TMA guard closed below.
        extract_range(
            cu,
            "__device__ __forceinline__ void ukv_copy_page_vector(",
            "namespace ukv_candidate {",
        ),
        "namespace ukv_candidate {",
        _production(CANDIDATE_HEADER),
        "}  // namespace ukv_candidate",
        extract_range(cu, "namespace ukv_masked {", "template <uint32_t kPageRows,"),
        "}  // namespace ukv_masked",
        "#endif  // UKV_ENABLE_TMA",
    ]
    return "\n\n".join(parts)


def _macro_block(source: str, name: str) -> str:
    match = re.search(
        rf"^#ifndef {name}\n#define {name} [^\n]+\n#endif$", source, re.MULTILINE
    )
    if match is None:
        raise ValueError(f"no #ifndef {name} block")
    return match.group(0)


def driver_kernel() -> str:
    cu = _production(PEER_FETCH)
    kernel = extract(cu, "__global__ __launch_bounds__(")
    kernel = substitute_once(
        kernel,
        r"ukv_candidate::ukv_copy_init\(copy_args, s_candidate_phase\);",
        "ukv_eval_engine::ukv_copy_init(copy_args, s_candidate_phase);",
    )
    kernel = substitute_once(
        kernel,
        r"ukv_masked::ukv_copy_round_split_rows<[^;]*?args\.debug_times\);",
        "ukv_eval_engine::ukv_copy_round_rows(\n"
        "              copy_args, snapshot, request_count, total_pages, layer_offset,\n"
        "              args.token_rows != 0, s_candidate_phase);",
    )
    return kernel


V0_ENTRY_POINTS = r"""
__device__ void ukv_copy_init(const UkvCopyArgs& args, uint32_t* phase) {
  (void)args;
  (void)phase;
}

__device__ void ukv_copy_round_rows(
    const UkvCopyArgs& args, const FetchRequest* __restrict__ snapshot,
    uint32_t request_count, uint32_t total_pages, uint64_t layer_offset,
    bool token_rows, uint32_t* phase) {
  (void)phase;
  ukv_masked_v0::ukv_copy_round_split_rows<
      UKV_ROW_LAYOUT_DSV4.page_rows, UKV_ROW_LAYOUT_DSV4.value_bytes / 16u,
      UKV_ROW_LAYOUT_DSV4.scale_bytes, ukv_masked_v0::kDsv4ChunkRows>(
      args, snapshot, request_count, total_pages, layer_offset, token_rows,
      @@FETCH_CTAS@@ukv_eval_debug_times);
}"""


def v0_device_source() -> str:
    cu = _production(PEER_FETCH)
    masked = cu[cu.index("namespace ukv_masked {") :]
    engine = extract(masked, "__device__ void ukv_copy_round_split_rows(")
    # Revisions before the engine took its fetch CTA count derive it from
    # gridDim.x.
    fetch_ctas = "UKV_FETCH_CTAS, " if "uint32_t fetch_ctas" in engine else ""
    parts = [
        "// The production DeepSeek V4 row engine, verbatim (ukv_masked in",
        "// csrc/unified_kv_peer_fetch/unified_kv_peer_fetch.cu).",
        "namespace ukv_masked_v0 {",
        extract(masked, "constexpr uint32_t kBlockPages"),
        extract(masked, "__device__ __forceinline__ uint32_t nth_set_bit("),
        engine,
        extract(masked, "constexpr uint32_t kDsv4ChunkRows"),
        "}  // namespace ukv_masked_v0",
        V0_ENTRY_POINTS.replace("@@FETCH_CTAS@@", fetch_ctas),
    ]
    return "\n".join(parts) + "\n"


def _py_string(text: str) -> str:
    if '"""' in text:
        raise ValueError("source contains a triple quote")
    return 'r"""\n' + text + '"""'


def render(
    op_dir: Path,
    data: Path,
    holdout: Path | None,
    seed: Path | None = None,
    ctas: int = 4,
) -> None:
    op_dir.mkdir(parents=True, exist_ok=True)
    prelude = driver_prelude()
    kernel = driver_kernel()
    host = (HERE / "eval_host.cu").read_text()
    v0 = v0_device_source()
    stamp = hashlib.sha256((prelude + kernel + host + v0).encode()).hexdigest()[:16]
    source_rev = _git_rev()

    if seed is None:
        seed_source, seed_config = v0, {"threads": 256, "dynamic_smem_bytes": 0}
        note = "This candidate is V0 itself."
    else:
        seed_source, seed_config = candidate_parts(seed)
        note = (
            "This candidate is the campaign's starting point, an earlier "
            f"campaign's best kernel (DEVICE_SOURCE sha256 "
            f"{hashlib.sha256(seed_source.encode()).hexdigest()[:16]})."
        )
    reference = (HERE / "reference_template.py").read_text()
    reference = reference.replace("@@SEED_DEVICE_SOURCE@@", _py_string(seed_source))
    reference = reference.replace("@@SEED_CONFIG@@", repr(seed_config))
    reference = reference.replace("@@SEED_NOTE@@", note)
    reference = reference.replace("@@SOURCE_REV@@", source_rev)
    (op_dir / "reference.py").write_text(reference)

    template = (HERE / "input_template.py").read_text()
    replacements = {
        "@@DRIVER_PRELUDE@@": _py_string(prelude),
        "@@DRIVER_KERNEL@@": _py_string(kernel),
        "@@EVAL_HOST@@": _py_string(host),
        "@@V0_DEVICE_SOURCE@@": _py_string(v0),
        "@@DATA_PATH@@": repr(str(data)),
        "@@HOLDOUT_PATH@@": repr(str(holdout) if holdout else ""),
        "@@DRIVER_STAMP@@": repr(stamp),
        "@@SOURCE_REV@@": source_rev,
        "@@CTAS@@": str(ctas),
    }
    for key, value in replacements.items():
        if key not in template:
            raise ValueError(f"template has no {key}")
        template = template.replace(key, value)
    (op_dir / "input.py").write_text(template)

    import numpy as np

    with np.load(data, allow_pickle=False) as npz:
        shapes = json.loads(str(npz["shapes_json"]))
    public = {
        sid: {
            "input_kwargs": {
                k: v for k, v in spec.items() if isinstance(v, (int, float, bool))
            },
            "role": spec["role"],
            "label": spec["label"],
        }
        for sid, spec in shapes.items()
    }
    # AKA treats an operator directory holding shapes.json as native Atrex-Bench.
    (data.parent / "shapes.json").write_text(json.dumps(public, indent=1) + "\n")
    print(
        f"rendered {op_dir} (driver {stamp}, {len(public)} shapes, "
        f"source {source_rev}, {ctas} fetch CTAs)"
    )


def _git_rev() -> str:
    import subprocess

    worktree = SOURCE_REV == WORKTREE
    try:
        rev = subprocess.run(
            [
                "git",
                "-C",
                str(REPO),
                "rev-parse",
                "--short",
                "HEAD" if worktree else SOURCE_REV,
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{rev}+worktree" if worktree else rev


def candidate_parts(kernel_path: Path) -> tuple[str, dict]:
    tree = ast.parse(kernel_path.read_text())
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in (
                "DEVICE_SOURCE",
                "CONFIG",
            ):
                values[target.id] = ast.literal_eval(node.value)
    return values["DEVICE_SOURCE"], values["CONFIG"]


def header(kernel_path: Path, out: Path, ctas: int = 4) -> None:
    source, config = candidate_parts(kernel_path)
    threads = int(config["threads"])
    smem = int(config.get("dynamic_smem_bytes", 0))
    digest = hashlib.sha256(source.encode()).hexdigest()[:16]
    rel = kernel_path.resolve()
    lines = [
        "// SPDX-License-Identifier: Apache-2.0",
        "// SPDX-FileCopyrightText: Copyright contributors to the vLLM project",
        "// Generated by pd_dsv4_run/aka_mode9/contract.py header from",
        f"// {rel}",
        f"// (DEVICE_SOURCE sha256 {digest}): the DeepSeek V4 copy_mode 9 row",
        "// engine candidate (UNIFIED_KV_PEER_FETCH_ROW_ENGINE=candidate).",
        "// Included inside namespace ukv_masked_candidate.",
        "",
        f"constexpr int UKV_CANDIDATE_ROWS_THREADS = {threads};",
        f"constexpr int UKV_CANDIDATE_ROWS_DYNAMIC_SMEM = {smem};",
        f"constexpr int UKV_CANDIDATE_ROWS_CTAS = {ctas};",
        "",
        "// The launch geometry the evaluator compiles the candidate with",
        "// (-DUKV_MASKED_THREADS=T -DUKV_FETCH_CTAS=C), for this header only:",
        "// production's UKV_MASKED_THREADS belongs to the other row engines.",
        '#pragma push_macro("UKV_MASKED_THREADS")',
        "#undef UKV_MASKED_THREADS",
        f"#define UKV_MASKED_THREADS {threads}",
        f"#define UKV_FETCH_CTAS {ctas}u",
        "",
    ]
    if "ukv_eval_debug_times" in source:
        lines += [
            "// The evaluator's always-null debug pointer, standing in for",
            "// UkvPersistentArgs::debug_times (null unless UKV_DEBUG_TIMING).",
            "__device__ uint64_t* ukv_eval_debug_times = nullptr;",
            "",
        ]
    lines += [
        source.strip("\n"),
        "",
        "#undef UKV_FETCH_CTAS",
        '#pragma pop_macro("UKV_MASKED_THREADS")',
        "",
    ]
    out.write_text("\n".join(lines))
    print(f"wrote {out} ({digest}, threads {threads}, {ctas} fetch CTAs)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render")
    r.add_argument("--op-dir", type=Path, required=True)
    r.add_argument("--data", type=Path, required=True)
    r.add_argument("--holdout", type=Path, default=None)
    r.add_argument(
        "--source-rev",
        default="HEAD",
        help=f"git revision of csrc/ to extract, or {WORKTREE} for the working tree",
    )
    r.add_argument("--seed-kernel", type=Path, default=None)
    r.add_argument("--ctas", type=int, default=3, help="fetch CTAs (UKV_FETCH_CTAS)")
    h = sub.add_parser("header")
    h.add_argument("--kernel", type=Path, required=True)
    h.add_argument("--out", type=Path, required=True)
    h.add_argument(
        "--ctas",
        type=int,
        default=3,
        help="fetch CTAs (UKV_FETCH_CTAS); the P side must run this many "
        "(UNIFIED_KV_PERSISTENT_CTAS)",
    )
    d = sub.add_parser("dump", help="print the assembled driver for inspection")
    d.add_argument("--v0", action="store_true")
    args = parser.parse_args()
    if getattr(args, "ctas", 1) < 1:
        parser.error("--ctas must be positive")
    if args.cmd == "render":
        global SOURCE_REV
        SOURCE_REV = args.source_rev
        render(args.op_dir, args.data, args.holdout, args.seed_kernel, args.ctas)
    elif args.cmd == "header":
        header(args.kernel, args.out, args.ctas)
    else:
        print(v0_device_source() if args.v0 else driver_prelude())
        if not args.v0:
            print(driver_kernel())


if __name__ == "__main__":
    main()
