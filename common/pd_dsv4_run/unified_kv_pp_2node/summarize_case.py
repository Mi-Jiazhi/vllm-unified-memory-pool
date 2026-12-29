"""Summarize one two-node case directory (runs/<name>).

usage: summarize_case.py <run_dir> [<run_dir> ...]

From the merged prefill.log / decode.log (B's lines followed in) and the
driver outputs:
- per decode worker: peer fetch READY and its C4A layer count;
- UKV warm release quorum lines: count, distinct rank sets, expected sizes;
- model weights and available KV per worker, GPU KV cache sizes (blocks);
- accuracy rows: prompt tokens and second-request producer hits;
- perf.jsonl workload summaries;
- runtime errors (tracebacks, illegal memory access, FATAL) before shutdown;
- orphans.txt, Xid tails, the run exit line.
"""

import collections
import json
import re
import sys
from pathlib import Path

WORKER = re.compile(r'\((Worker_PP\d+_TP\d+)(?:_EP\d+)? pid=\d+\)')
READY = re.compile(r'peer fetch READY \(tma=\w+, layers=(\d+)')
QUORUM = re.compile(r'UKV warm release quorum: req=\S+ ranks=(\[[^\]]*\]) expected=(\d+)')
LOADING = re.compile(r'Model loading took ([\d.]+) GiB')
AVAIL = re.compile(r'Available KV cache memory: ([\d.]+) GiB')
KV_SIZE = re.compile(r'GPU KV cache size: ([\d,]+) tokens')
BLOCKS = re.compile(r'num_gpu_blocks[^\d]*(\d+)|GPU blocks: (\d+)')
ERRORS = re.compile(r'Traceback|illegal memory access|unspecified launch failure|FATAL|EngineDeadError|'
                    r'RuntimeError|Xid|NCCL error|ncclInternalError', re.I)
SHUTDOWN = re.compile(r'\[shutdown\] API server: shutdown triggered')


def scan(log: Path) -> dict:
    ready, loading, avail = {}, {}, {}
    quorum = collections.Counter()
    sizes = []
    errors = []
    first_shutdown = None
    if not log.exists():
        return {}
    for n, line in enumerate(log.open(errors='replace')):
        worker = WORKER.search(line)
        name = worker.group(1) if worker else None
        if (m := READY.search(line)) and name:
            ready[name] = int(m.group(1))
        if (m := LOADING.search(line)) and name:
            loading[name] = float(m.group(1))
        if (m := AVAIL.search(line)) and name:
            avail[name] = float(m.group(1))
        if m := QUORUM.search(line):
            quorum[m.group(1), m.group(2)] += 1
        if m := KV_SIZE.search(line):
            sizes.append(m.group(1))
        if first_shutdown is None and SHUTDOWN.search(line):
            first_shutdown = n
        if ERRORS.search(line) and len(errors) < 400:
            errors.append((n, line.rstrip()[:300]))
    runtime_errors = [e for e in errors if first_shutdown is None or e[0] < first_shutdown]
    return {'ready': ready, 'loading': loading, 'avail': avail, 'quorum': quorum, 'sizes': sizes,
            'errors': errors, 'runtime_errors': runtime_errors, 'first_shutdown_line': first_shutdown}


def main() -> None:
    for arg in sys.argv[1:]:
        run = Path(arg)
        print(f'===== {run.name}')
        for role in ('prefill', 'decode'):
            info = scan(run / f'{role}.log')
            if not info:
                print(f'  {role}: no log')
                continue
            print(f'  {role}: weights GiB {dict(sorted(info["loading"].items()))}')
            print(f'  {role}: available KV GiB {dict(sorted(info["avail"].items()))}')
            print(f'  {role}: GPU KV cache sizes (tokens) {info["sizes"]}')
            if info['ready']:
                print(f'  {role}: peer fetch READY {len(info["ready"])} workers, C4A layers '
                      f'{dict(sorted(info["ready"].items()))}')
            if info['quorum']:
                total = sum(info['quorum'].values())
                print(f'  {role}: warm release quorum {total} lines: '
                      + ', '.join(f'ranks={r} expected={e}: {c}' for (r, e), c in info['quorum'].items()))
            print(f'  {role}: error-like lines {len(info["errors"])}, before the first API server shutdown '
                  f'{len(info["runtime_errors"])} (shutdown at line {info["first_shutdown_line"]})')
            for _, line in info['runtime_errors'][:8]:
                print(f'      {line}')
        outputs = run / 'outputs.jsonl'
        if outputs.exists():
            rows = [json.loads(line) for line in outputs.open() if line.strip()]
            acc = [r for r in rows if 'attempt' in r and 'producer_hit_tokens' in r]
            if acc:
                print('  accuracy: (length, prompt, attempt, hit, completion, finish)')
                for r in acc:
                    print(f'    {r["length"]:>6} {r["prompt_tokens"]:>6} {r["attempt"]} '
                          f'{r["producer_hit_tokens"]:>6} {r["completion_tokens"]:>4} {r["finish_reason"]}')
        perf = run / 'perf.jsonl'
        if perf.exists():
            for line in perf.open():
                row = json.loads(line)
                if 'workload' in row and ('summary' in row or 'ttft_p50' in row or 'wall_s' in row):
                    print(f'  perf: {json.dumps(row)[:400]}')
        for name in ('orphans.txt', 'xid_tail.txt', 'xid_tail_b.txt'):
            path = run / name
            if path.exists():
                text = path.read_text().strip()
                print(f'  {name}: {text[:600] if text else "(empty)"}')
        runlog = run / 'run.log'
        if runlog.exists():
            tail = [l for l in runlog.read_text(errors='replace').splitlines() if l.startswith('exit=')]
            print(f'  {tail[-1] if tail else "no exit line"}')


if __name__ == '__main__':
    main()
