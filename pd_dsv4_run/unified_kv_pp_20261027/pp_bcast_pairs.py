"""Pair the PP sampled-token broadcasts with their receives (UKV_PP_BCAST_TRACE).

The last stage broadcasts ``[num_reqs, 1]`` sampled token ids after every
forward step unless every request is a non-final prefill chunk; the other
stages receive into a buffer sized by their own ``num_reqs`` under their own
copy of that test. Both sides decide independently, so this checks, call by
call, that they decided alike, and replays the NCCL pairing (only calls that
did not skip take part) to find a send larger than the buffer it lands in.

Usage: pp_bcast_pairs.py <trace dir>
"""

import collections
import re
import sys
from pathlib import Path

NAME = re.compile(r"(?P<role>\w+?)_pp(?P<pp>\d+)_tp(?P<tp>\d+)_pid\d+\.tsv")


def load(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        seq, kind, num_reqs, skipped, digest, mask, stamp = line.split("\t")
        rows.append(
            {
                "seq": int(seq),
                "kind": kind,
                "size": int(kind[4:]) if kind.startswith("send") else int(num_reqs),
                "num_reqs": int(num_reqs),
                "skipped": skipped == "1",
                "digest": digest,
                "mask": mask,
                "time": float(stamp),
            }
        )
    return rows


def main() -> None:
    files: dict[tuple[str, int], dict[int, list[Path]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    for path in sorted(Path(sys.argv[1]).glob("*.tsv")):
        match = NAME.fullmatch(path.name)
        if match:
            files[match["role"], int(match["tp"])][int(match["pp"])].append(path)
    for (role, tp), stages in sorted(files.items()):
        last = max(stages)
        for pp in sorted(stages):
            if len(stages[pp]) != 1:
                print(f"{role} tp{tp} pp{pp}: {len(stages[pp])} files (restarts?)")
        sends = load(stages[last][0])
        for pp in sorted(p for p in stages if p != last):
            recvs = load(stages[pp][0])
            label = f"{role} tp{tp}: pp{pp} recv vs pp{last} send"
            print(f"{label}: {len(recvs)} receives, {len(sends)} sends")
            decided = collections.Counter()
            first = {}
            for send, recv in zip(sends, recvs):
                key = (
                    "skip_mismatch"
                    if send["skipped"] != recv["skipped"]
                    else "size_mismatch"
                    if not send["skipped"] and send["size"] != recv["size"]
                    else "batch_mismatch"
                    if send["digest"] != recv["digest"]
                    else "ok"
                )
                decided[key] += 1
                if key != "ok" and key not in first:
                    first[key] = (send, recv)
            print(f"  call by call: {dict(decided)}")
            for key, (send, recv) in first.items():
                print(f"  first {key}: send={send}")
                print(f"  {' ' * (len(key) + 7)}recv={recv}")
            live_sends = [s for s in sends if not s["skipped"]]
            live_recvs = [r for r in recvs if not r["skipped"]]
            over = [
                (s, r)
                for s, r in zip(live_sends, live_recvs)
                if s["size"] > r["size"]
            ]
            under = sum(
                s["size"] < r["size"] for s, r in zip(live_sends, live_recvs)
            )
            print(
                f"  NCCL pairing: {len(live_sends)} broadcasts / {len(live_recvs)} "
                f"receives, {len(over)} sends larger than the receive buffer, "
                f"{under} smaller"
            )
            for send, recv in over[:3]:
                print(f"    overflow: send seq {send['seq']} size {send['size']} "
                      f"-> recv seq {recv['seq']} size {recv['size']}")


if __name__ == "__main__":
    main()
