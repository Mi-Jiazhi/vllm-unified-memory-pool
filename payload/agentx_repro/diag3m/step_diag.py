#!/usr/bin/env python3
"""Per-step timing of P (diag3m/hooks3): unloaded baseline vs AgentX window.

Usage: step_diag.py DIR_A DIR_B --baseline B0 B1 --window W0 W1
DIR_A: step_*.jsonl (EngineCore) + exec_*.jsonl (stage 0 workers); DIR_B: exec_*.jsonl (stage 1).
"""

import argparse
import glob
import json
import statistics
from collections import defaultdict
from pathlib import Path


def _jsonl(pattern):
    out = []
    for path in glob.glob(pattern):
        for line in open(path):
            if line.strip():
                try:
                    out.append(json.loads(line) | {'_file': Path(path).name})
                except json.JSONDecodeError:
                    pass
    return out


def _q(values, p):
    values = sorted(v for v in values if v is not None)
    return values[min(len(values) - 1, int(p * len(values)))] if values else float('nan')


def _m(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else float('nan')


def _in(records, lo, hi):
    return [r for r in records if lo <= r['t'] < hi]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('dir_a')
    parser.add_argument('dir_b')
    parser.add_argument('--baseline', nargs=2, type=float, required=True)
    parser.add_argument('--window', nargs=2, type=float, required=True)
    args = parser.parse_args()
    steps = _jsonl(f'{args.dir_a}/step_*.jsonl')
    execs = {'stage0': _jsonl(f'{args.dir_a}/exec_*.jsonl'), 'stage1': _jsonl(f'{args.dir_b}/exec_*.jsonl')}

    for label, (lo, hi) in (('BASELINE (serial cold prompts, no other load)', args.baseline),
                            ('AGENTX send window', args.window)):
        seconds = hi - lo
        s = sorted(_in(steps, lo, hi), key=lambda r: r['t'])
        print(f'\n===== {label}: {seconds:.0f} s =====')
        if s:
            tok = [r['tok'] for r in s]
            gaps = [b['t'] - a['t'] for a, b in zip(s, s[1:])]
            print(f'EngineCore: steps={len(s)} ({len(s) / seconds:.2f}/s) tokens={sum(tok) / 1e6:.2f}M '
                  f'({sum(tok) / seconds:.0f} tok/s overall)')
            print(f'  tok/step mean {_m(tok):.0f} p50 {_q(tok, .5):.0f} | full(>=8000) {100 * sum(t >= 8000 for t in tok) / len(tok):.0f}% '
                  f'| <=1024 {100 * sum(t <= 1024 for t in tok) / len(tok):.0f}% | nreq mean {_m([r["nreq"] for r in s]):.2f} '
                  f'| new mean {_m([r["new"] for r in s]):.2f}')
            print(f'  step gap mean {_m(gaps):.3f} p50 {_q(gaps, .5):.3f} p90 {_q(gaps, .9):.3f}s | rtt mean {_m([r.get("rtt_s") for r in s]):.3f} '
                  f'p50 {_q([r.get("rtt_s") for r in s], .5):.3f}s | sched mean {1e3 * _m([r["sched_s"] for r in s]):.1f}ms '
                  f'p90 {1e3 * _q([r["sched_s"] for r in s], .9):.1f}ms | update mean {1e3 * _m([r.get("upd_s") for r in s]):.1f}ms')
            print(f'  queue: waiting mean {_m([r["wait"] for r in s]):.1f} running mean {_m([r["run"] for r in s]):.2f}')
        for stage, records in execs.items():
            e = _in(records, lo, hi)
            if not e:
                continue
            files = sorted({r['_file'] for r in e})
            one = [r for r in e if r['_file'] == files[0]]  # one TP rank is representative
            tok = sum(r['tok'] for r in one)
            gpu = [r.get('gpu_ms') for r in one]
            cpu = [r.get('cpu_s') for r in one]
            print(f'{stage} ({len(files)} workers, showing {files[0]}): calls={len(one)} tokens={tok / 1e6:.2f}M')
            print(f'  per call: cpu {1e3 * _m(cpu):.0f}ms (p90 {1e3 * _q(cpu, .9):.0f}) gpu-span {_m(gpu):.0f}ms (p90 {_q(gpu, .9):.0f}) '
                  f'idle-before {1e3 * _m([r.get("idle_s") for r in one]):.0f}ms (p90 {1e3 * _q([r.get("idle_s") for r in one], .9):.0f}) '
                  f'sample {1e3 * _m([r.get("samp_s") for r in one]):.1f}ms pp-wait {1e3 * _m([r.get("pp_wait_s") for r in one]):.1f}ms')
            gsum = sum(g for g in gpu if g) / 1e3
            csum = sum(c for c in cpu if c)
            isum = sum(r.get('idle_s') or 0 for r in one)
            print(f'  totals over window: gpu-span {gsum:.0f}s ({100 * gsum / seconds:.0f}%) cpu-in-exec {csum:.0f}s ({100 * csum / seconds:.0f}%) '
                  f'idle-between {isum:.0f}s ({100 * isum / seconds:.0f}%) | {1e3 * gsum / max(1, tok) * 1e3:.1f} us gpu per 1K tokens... '
                  f'=> {tok / gsum if gsum else float("nan"):.0f} tok per gpu-second')
            conn = defaultdict(lambda: [0.0, 0])
            for r in one:
                for key, (sec, calls) in (r.get('conn') or {}).items():
                    conn[key][0] += sec
                    conn[key][1] += calls
            top = sorted(conn.items(), key=lambda kv: -kv[1][0])[:8]
            print('  connector time (window total s / calls): ' + ', '.join(f'{k} {v[0]:.1f}/{v[1]}' for k, v in top))
            big = sorted(one, key=lambda r: -(r.get('cpu_s') or 0))[:3]
            for r in big:
                c = sorted((r.get('conn') or {}).items(), key=lambda kv: -kv[1][0])[:3]
                print(f'    slowest call: tok {r["tok"]} cpu {r.get("cpu_s")}s gpu {r.get("gpu_ms")}ms pp_wait {r.get("pp_wait_s")}s conn {c}')


if __name__ == '__main__':
    main()
