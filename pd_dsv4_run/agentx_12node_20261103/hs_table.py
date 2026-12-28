#!/usr/bin/env python3
"""HiSparse on / off table of the burst45_hs2_S cases (PLAN_hisparse_dsv4_flash_1p1d.md §5).

Reads data/main_formal/{summary,bn}_<case>.json (collect_main.sh, WINDOW_SKIP=900)
and prints one Markdown row per case, or writes rows as JSON with --json.
--marlin: the burst45_hs3_S cases (P with --moe-backend marlin).
--glm: the GLM-5.1 1P1D p32 cases.
"""

import json
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent / 'data' / 'main_formal'
CASES = [
    ('p128', '4P4D', 'A8m_4p4d_nx_b_p128', 'A8m_4p4d_hs_b_p128'),
    ('p128', '5P3D', 'B8m_5p3d_nx_b_r2_p128', 'B8m_5p3d_hs_b_p128'),
    ('p256', '4P4D', 'A8m_4p4d_nx_b_p256', 'A8m_4p4d_hs_b_p256'),
    ('p256', '5P3D', 'B8m_5p3d_nx_b_p256', 'B8m_5p3d_hs_b_p256'),
]
MARLIN_CASES = [
    (parallel, layout, f'{layout_id}_nx_pm_{parallel}', f'{layout_id}_hs_pm_{parallel}')
    for parallel in ('p128', 'p256')
    for layout, layout_id in (('4P4D', 'A8m_4p4d'), ('5P3D', 'B8m_5p3d'))
]
# GLM-5.1-FP8 1P1D TP8 (setup/glm51_1p1d.sh): glm51_1p1d_r2_T / _K with the store's
# default 10 s lease, glm51_1p1d_r3_T / _K with a 60 s lease.
GLM_CASES = [('p32', '1P1D 租约 10 s', 'A2_glm_nx_b_r2_p32', 'A2_glm_hs_b_r2_p32'),
             ('p32', '1P1D 租约 60 s', 'A2_glm_nx_b_p32', 'A2_glm_hs_b_p32')]


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else 0.0


def row(case: str) -> dict:
    s = json.loads((DATA / f'summary_{case}.json').read_text())[0]
    bn = json.loads((DATA / f'bn_{case}.json').read_text())[0]
    w = s['send_window']
    d = {n: v for n, v in w['instances'].items() if n.startswith('d')}
    p = {n: v for n, v in w['instances'].items() if n.startswith('p')}
    hs = [v['hisparse'] for v in d.values() if v.get('hisparse')]
    win5 = bn['win5']
    win_mean = mean(win5)
    return {
        'case': case,
        'tok_s': w['output_tok_s_est'],
        'req_s': s['profile_requests'] / w['seconds'],
        'requests': s['profile_requests'],
        'errors': s['error_records'],
        'ttft_s': s['ttft_ms']['mean'] / 1000,
        'ttft_p90_s': (s['ttft_ms'].get('p90') or 0) / 1000,
        'itl_ms': s['itl_ms']['mean'],
        'd_running': mean([v['running']['mean'] for v in d.values()]),
        'd_kv': mean([v['kv_usage']['mean'] for v in d.values()]),
        'd_kv_max': max(v['kv_usage']['max'] for v in d.values()),
        'd_capacity': sum(v['capacity_wait']['mean'] for v in d.values()),
        'd_preemptions': sum(v['preemptions'] for v in d.values()),
        'p_waiting': sum(v['waiting']['mean'] for v in p.values()),
        'p_kv': mean([v['kv_usage']['mean'] for v in p.values()]),
        'accept_len': mean([v['spec_decode']['accept_len'] for v in d.values() if v.get('spec_decode')]),
        'hs_hit': mean([h['hit_rate'] for h in hs]) if hs else None,
        'hs_h2d_gb_s': sum(h['h2d_gb_s'] for h in hs) if hs else None,
        'share': bn['share'],
        'win5': win5,
        'win5_min': min(win5),
        'win5_max': max(win5),
        'win5_dev': max(abs(v - win_mean) for v in win5) / win_mean if win_mean else 0.0,
    }


def main() -> None:
    rows = []
    cases = MARLIN_CASES if '--marlin' in sys.argv else GLM_CASES if '--glm' in sys.argv else CASES
    for parallel, layout, off, on in cases:
        for arm, case in (('关', off), ('开', on)):
            r = row(case)
            r.update(parallel=parallel, layout=layout, arm=arm)
            rows.append(r)
    if '--json' in sys.argv:
        print(json.dumps(rows, ensure_ascii=False, indent=1))
        return
    print('| 并发 | 布局 | HiSparse | 窗口 tok/s | req/s | TTFT 均值 / p90 s | ITL ms | D 每台在跑 | D KV 均值 / 峰值 | '
          'D capacity | D 抢占 | P 排队 | P KV | 接受长度 | 命中率 | 主机→显存 GB/s | 瓶颈 P/D/同/节奏 % | 5 min 窗口（最大偏离） | 错误 |')
    print('| ' + ' | '.join(['---'] * 19) + ' |')
    for r in rows:
        share = '/'.join(f'{v:.0f}' for v in r['share'])
        hit = f"{100 * r['hs_hit']:.1f}%" if r['hs_hit'] is not None else '—'
        h2d = f"{r['hs_h2d_gb_s']:.1f}" if r['hs_h2d_gb_s'] is not None else '—'
        print(f"| {r['parallel']} | {r['layout']} | {r['arm']} | {r['tok_s']:,.0f} | {r['req_s']:.2f} | "
              f"{r['ttft_s']:.1f} / {r['ttft_p90_s']:.1f} | {r['itl_ms']:.1f} | {r['d_running']:.1f} | "
              f"{100 * r['d_kv']:.0f}% / {100 * r['d_kv_max']:.0f}% | {r['d_capacity']:.1f} | {r['d_preemptions']:.0f} | "
              f"{r['p_waiting']:.1f} | {100 * r['p_kv']:.0f}% | {r['accept_len']:.2f} | {hit} | {h2d} | {share} | "
              f"{r['win5_min']:,.0f}–{r['win5_max']:,.0f}（{100 * r['win5_dev']:.1f}%） | {r['errors']} |")


if __name__ == '__main__':
    main()
