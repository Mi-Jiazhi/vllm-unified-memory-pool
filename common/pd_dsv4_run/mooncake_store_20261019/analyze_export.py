"""Summarize one export_driver.py run.

usage: analyze_export.py <run_dir> [<base_run_dir>]

With a base run (an earlier launch that computed and exported the same
prompts), store-loaded pages are compared with that run's first prefill,
i.e. across instances.

- producer hits per phase (local prefix cache vs Mooncake store);
- export outcomes and restore commits from the producer log;
- page bytes: with UNIFIED_KV_PAGE_HASH_ALL, every page of a store-loaded
  request inside its store hit must equal the same page of the request that
  first computed the prompt (install-time hashes on the producer);
- with UKV_MC_SHA, every key got from the store must equal what was put;
- output agreement (top-5 TV) between the miss, store-hit and local-hit sends.
"""

import glob
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

run = Path(sys.argv[1])
rows = [json.loads(line) for line in (run / "outputs.jsonl").open()]
print(f"{'phase':>5} {'length':>6} {'prompt':>6} {'local':>6} {'store':>6} "
      f"{'sec':>6} {'ttft':>6} {'wait':>5}  text")
for row in rows:
    print(f"{row['phase']:>5} {row['length']:>6} {row['prompt_tokens']:>6} "
          f"{row['local_hit_tokens']:>6} {row['external_hit_tokens']:>6} "
          f"{row['seconds']:>6} {row.get('ttft_s', '-'):>6} "
          f"{row['export_wait_s']:>5}  {row['text'][-40:]!r}")

prefill = (run / "prefill.log").read_text(errors="replace")
print("restore:", dict(Counter(re.findall(
    r"kind=restore request=\S+ status=(\w+)", prefill))))
queued = re.findall(
    r"Mooncake export queued: request=\S+ export=\S+ tokens=(\d+) "
    r"pinned_blocks=(\d+) relocated_pages=(\d+)", prefill)
print("exports queued (tokens, pinned blocks, relocated pages):", queued)
print("export seconds:", re.findall(r"Mooncake export done: .* seconds=([\d.]+)",
                                     prefill))
print("exports skipped:", Counter(re.findall(
    r"Mooncake export skipped: .* reason=(\S+)", prefill)))
print("put failures:", len(re.findall(r"batch_put failed", prefill)),
      "get failures:", len(re.findall(r"Failed to get \d+ Mooncake keys", prefill)),
      "TRANSFER_FAIL lines:", prefill.count("TRANSFER_FAIL"))

# Worker_TP<i>, or Worker_PP<k>_TP<i> under pipeline parallelism (a group's
# pages are then hashed only on the stage holding its layers).
PAGE_HASH = re.compile(
    r"Worker_(?:PP(\d+)_)?TP(\d+).*ukvhash: req=(\d+) group=(\d+) idx=(\d+) "
    r"src=\d+ sha=(\w+)")


def page_hashes(run_dir: Path) -> dict[str, dict]:
    """Install-time page hashes of each send, keyed by (sample, phase)."""
    by_req: dict[int, dict] = defaultdict(dict)
    log = (run_dir / "prefill.log").read_text(errors="replace")
    for line in log.splitlines():
        if (match := PAGE_HASH.search(line)):
            pp, rank, req, group, idx, sha = match.groups()
            by_req[int(req)][(int(pp or 0), int(rank), int(group), int(idx))] = sha
    big = [req for req in sorted(by_req) if len(by_req[req]) > 1000]
    sends = [
        json.loads(line) for line in (run_dir / "outputs.jsonl").open()
        if json.loads(line)["phase"] != "reset"
    ]
    if big and len(big) != len(sends):
        print(f"page hashes in {run_dir.name}: {len(big)} hashed requests vs "
              f"{len(sends)} sends")
    return {
        (row["sample_id"], row["phase"]): by_req[req]
        for row, req in zip(sends, big)
    }


hashes = page_hashes(run)
base_run = Path(sys.argv[2]) if len(sys.argv) > 2 else run
base_hashes = page_hashes(base_run) if base_run != run else hashes
if hashes:
    first_phase = {}
    base_rows = [json.loads(line) for line in (base_run / "outputs.jsonl").open()]
    for row in base_rows:
        if row["phase"] != "reset":
            first_phase.setdefault(row["sample_id"], row["phase"])
    # Block size per group from the producer layout log.
    sizes = {int(g): int(b) for g, b in re.findall(
        r"packed group (\d+): spec=\S+ layers=\d+ block_size=(\d+)", prefill)}
    for row in rows:
        hit = row["external_hit_tokens"]
        key = (row["sample_id"], row["phase"])
        if not hit or key not in hashes:
            continue
        base = base_hashes.get((row["sample_id"], first_phase.get(row["sample_id"])))
        if base is None:
            continue
        loaded = hashes[key]
        same = diff = 0
        diff_groups: Counter = Counter()
        for page_key, sha in loaded.items():
            _, _, group, idx = page_key
            if (idx + 1) * sizes.get(group, 1 << 30) > hit or page_key not in base:
                continue
            if base[page_key] == sha:
                same += 1
            else:
                diff += 1
                diff_groups[group] += 1
        print(f"page bytes {row['phase']} {row['length']}: store hit {hit}, "
              f"{same} pages identical, {diff} differ "
              f"{dict(diff_groups) if diff else ''}")

records = [
    line.rstrip("\n").split("\t")
    for path in glob.glob(str(run / "sha" / "*.tsv"))
    for line in Path(path).read_text().splitlines()
]
puts = {key: sha for op, key, sha, *_ in records if op == "put"}
gets = Counter(
    "same" if puts.get(key) == sha else "no_put" if key not in puts else "differ"
    for op, key, sha, *_ in records
    if op == "get"
)
if puts:
    print(f"store round trip: {len(puts)} keys put, gets {dict(gets)}")

def divergence(a: dict, b: dict) -> int:
    """First differing token position, or -1 (as compare_accuracy.py)."""
    first = next(
        (i for i, (x, y) in enumerate(zip(a["token_ids"], b["token_ids"])) if x != y),
        -1 if len(a["token_ids"]) == len(b["token_ids"])
        else min(len(a["token_ids"]), len(b["token_ids"])),
    )
    return first


def top5_tv(a: dict, b: dict, end: int) -> list[float]:
    """Top-5 total variation at positions [0, end] (as compare_accuracy.py)."""
    distances = []
    for top_a, top_b in zip(a["top5"][: end + 1], b["top5"][: end + 1]):
        pa = {token: math.exp(lp) for token, lp in top_a}
        pb = {token: math.exp(lp) for token, lp in top_b}
        distances.append(
            0.5 * sum(abs(pa.get(t, 0.0) - pb.get(t, 0.0)) for t in pa.keys() | pb)
        )
    return distances


by_key = {(row["sample_id"], row["phase"]): row for row in rows}
by_base = {(row["sample_id"], row["phase"]): row for row in base_rows} if hashes else {}
for sample_id in dict.fromkeys(row["sample_id"] for row in rows):
    pairs = [
        (f"{a}", by_key.get((sample_id, a)), f"{b}", by_key.get((sample_id, b)))
        for a, b in (("miss", "store"), ("miss", "local"), ("store", "local"))
    ]
    if base_run != run:
        pairs += [
            (f"{a}", by_key.get((sample_id, a)), f"{base_run.name}:{b}",
             by_base.get((sample_id, b)))
            for a, b in (("store", "store"), ("store", "local"), ("local", "local"))
        ]
    for a, x, b, y in pairs:
        if not x or not y:
            continue
        first = divergence(x, y)
        end = len(x["token_ids"]) if first < 0 else first
        tv = top5_tv(x, y, end)
        print(f"TV {x['length']} {a} vs {b}: first diff {first}, "
              f"token-0 {tv[0]:.3f}, mean {sum(tv) / len(tv):.3f}")
