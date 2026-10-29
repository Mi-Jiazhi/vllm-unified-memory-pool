"""Compare first/second-request outputs within and across P/D launches.

usage: compare_accuracy.py <run_dir> [<run_dir> ...]

Within a launch, request 2 of a prompt hits what request 1 left on the
producer, so a difference isolates the prefix-hit path. Across launches the
same request differs by cross-instance numerics alone (sparse top-k after
token 2048), which is the A/A noise floor for any accuracy claim.
"""

import itertools
import json
import math
import re
import sys
from pathlib import Path

ANSWER = re.compile(r"correct answer is \(?([A-D])\)?")


def load(run: Path) -> dict[tuple[str, int], dict]:
    rows = [json.loads(line) for line in (run / "outputs.jsonl").open()]
    return {(row["sample_id"], row["attempt"]): row for row in rows}


def divergence(a: dict, b: dict) -> tuple[int, float, float]:
    """(first differing position or -1, max and mean |dlogprob| before it)."""
    first = next(
        (
            i
            for i, (x, y) in enumerate(zip(a["token_ids"], b["token_ids"]))
            if x != y
        ),
        -1 if len(a["token_ids"]) == len(b["token_ids"]) else
        min(len(a["token_ids"]), len(b["token_ids"])),
    )
    end = len(a["token_ids"]) if first < 0 else first
    deltas = [abs(x - y) for x, y in zip(a["logprobs"][:end], b["logprobs"][:end])]
    return first, max(deltas, default=0.0), sum(deltas) / max(len(deltas), 1)


def top5_tv(a: dict, b: dict, end: int) -> list[float]:
    """Total variation between top-5 distributions at positions [0, end].

    Contexts are identical up to and including the first differing token,
    so this is the pure numerical deviation between the two requests.
    Tokens outside one side's top-5 count as probability 0 there.
    """
    distances = []
    for top_a, top_b in zip(a["top5"][: end + 1], b["top5"][: end + 1]):
        pa = {token: math.exp(lp) for token, lp in top_a}
        pb = {token: math.exp(lp) for token, lp in top_b}
        distances.append(
            0.5 * sum(abs(pa.get(t, 0.0) - pb.get(t, 0.0)) for t in pa.keys() | pb)
        )
    return distances


def degenerate(row: dict) -> bool:
    """A 4-gram repeated a lot: worth reading by hand."""
    tokens = row["token_ids"]
    grams = list(zip(tokens, tokens[1:], tokens[2:], tokens[3:]))
    return len(grams) > 40 and len(set(grams)) < 0.5 * len(grams)


def answer(row: dict) -> str:
    match = ANSWER.search(row["text"] or "")
    return match.group(1) if match else "-"


runs = [Path(arg) for arg in sys.argv[1:]]
data = {run.name: load(run) for run in runs}
print("== within launch: request 1 vs request 2 ==")
summary = {}
for name, rows in data.items():
    samples = sorted({key[0] for key in rows}, key=lambda s: rows[s, 1]["length"])
    identical = 0
    tv_means, tv0 = [], []
    print(f"-- {name}")
    print(
        f"  {'length':>6} {'prompt':>6} {'hit2':>6} {'n1':>4} {'n2':>4} "
        f"{'first_diff':>10} {'max|dlp|':>8} {'tv@0':>6} {'mean_tv':>7} "
        "ans1 ans2 flags"
    )
    for sample in samples:
        a, b = rows.get((sample, 1)), rows.get((sample, 2))
        if a is None or b is None:
            continue
        first, worst, _ = divergence(a, b)
        identical += first < 0
        end = len(a["token_ids"]) - 1 if first < 0 else first
        tv = top5_tv(a, b, end)
        tv0.append(tv[0] if tv else 0.0)
        tv_means.append(sum(tv) / max(len(tv), 1))
        flags = "".join(
            flag
            for flag, bad in (("R1", degenerate(a)), ("R2", degenerate(b)))
            if bad
        )
        print(
            f"  {a['length']:>6} {a['prompt_tokens']:>6} "
            f"{b['producer_hit_tokens']:>6} {len(a['token_ids']):>4} "
            f"{len(b['token_ids']):>4} {first:>10} {worst:>8.4f} {tv0[-1]:>6.3f} "
            f"{tv_means[-1]:>7.4f} {answer(a):>4} {answer(b):>4} {flags}"
        )
    summary[name] = (identical, len(samples), tv0, tv_means)
    print(
        f"  identical pairs {identical}/{len(samples)}  mean tv@0 "
        f"{sum(tv0) / max(len(tv0), 1):.4f}  mean tv over shared context "
        f"{sum(tv_means) / max(len(tv_means), 1):.4f}"
    )

print("\n== across launches: same request ==")
for (name_a, rows_a), (name_b, rows_b) in itertools.combinations(data.items(), 2):
    for attempt in (1, 2):
        firsts, tvs = [], []
        for (sample, att), row in sorted(rows_a.items()):
            other = rows_b.get((sample, att))
            if att != attempt or other is None:
                continue
            first = divergence(row, other)[0]
            firsts.append(first)
            end = len(row["token_ids"]) - 1 if first < 0 else first
            tv = top5_tv(row, other, end)
            tvs.append(sum(tv) / max(len(tv), 1))
        same = sum(first < 0 for first in firsts)
        diverged = sorted(first for first in firsts if first >= 0)
        print(
            f"  {name_a} vs {name_b} req{attempt}: identical {same}/{len(firsts)}"
            f" mean_tv={sum(tvs) / max(len(tvs), 1):.4f} first_diff={diverged}"
        )
