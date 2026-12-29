"""Per-request P prefix hits from 1 Hz counter deltas, joined with AIPerf turns and P export logs."""
import itertools, sys, pickle
from common import *

def parse_p(case):
    reqs = defaultdict(dict)
    for line in open(case / 'prefill.log', errors='ignore'):
        if 'UKV producer handoff' in line:
            m = re.search(r'req=chatcmpl-(\S+)', line)
            if m: reqs[m.group(1)].setdefault('handoff', epoch(line))
        elif 'kind=restore request=chatcmpl-' in line:
            m = re.search(r'request=chatcmpl-(\S+) status=(\w+) tokens=(\d+)', line)
            if m:
                i = reqs[m.group(1)]
                i.setdefault('restore_' + m.group(2), epoch(line))
                if m.group(2) in ('committed', 'rejected', 'failed', 'timeout', 'cancelled'):
                    i['restore'] = m.group(2); i['tokens'] = int(m.group(3))
        elif 'Mooncake export queued: request=chatcmpl-' in line:
            # Exported = a handoff or a full (finalize) export queued; the
            # first complete one's done is when the prefix became hittable.
            # Logs without phase= predate handoff exports (= full).
            m = re.search(r'request=chatcmpl-(\S+) export=\S+ tokens=(\d+)', line)
            if m:
                i = reqs[m.group(1)]
                phase = re.search(r' phase=(\w+)', line)
                i.setdefault('exported', int(m.group(2))); i.setdefault('export_queued', epoch(line))
                i.setdefault('export_phase', phase.group(1) if phase else 'full')
        elif 'Mooncake export incomplete: request=chatcmpl-' in line:
            m = re.search(r'request=chatcmpl-(\S+) ', line)
            if m: reqs[m.group(1)]['export_incomplete'] = True
        elif 'Mooncake export done: request=chatcmpl-' in line:
            m = re.search(r'request=chatcmpl-(\S+) ', line)
            if m:
                i = reqs[m.group(1)]
                if not i.pop('export_incomplete', False):
                    i.setdefault('export_done', epoch(line))
        elif 'Mooncake export skipped: request=chatcmpl-' in line:
            m = re.search(r'request=chatcmpl-(\S+) tokens=\d+ reason=(\S+)', line)
            if m and m.group(2) != 'covered_at_handoff':
                reqs[m.group(1)]['skipped'] = m.group(2); reqs[m.group(1)]['skip_t'] = epoch(line)
    return reqs

def proxy_log(case):
    return [json.loads(l) for l in open(case / 'requests.jsonl') if l.strip()]

def build(case):
    case = resolve(case)
    recs = records(case)
    prox = proxy_log(case)
    preq = parse_p(case)
    # join AIPerf record -> proxy request id by start time
    prox_sorted = sorted(prox, key=lambda x: x['wall'])
    rows = []
    used = set()
    for r in recs:
        md = r['metadata']
        st = md['request_start_ns'] / 1e9
        best = None
        for j, p in enumerate(prox_sorted):
            if j in used: continue
            dtm = p['wall'] - st
            if -0.5 < dtm < 2.0 and (best is None or abs(dtm) < abs(best[1])):
                best = (j, dtm)
        pid = None
        if best:
            used.add(best[0]); pid = prox_sorted[best[0]]['request_id']
        prompt = (r['metrics'].get('usage_prompt_tokens') or {}).get('value')
        rows.append(dict(
            conv=md['conversation_id'], turn=md.get('turn_index', 0), phase=md.get('benchmark_phase'),
            kind=md.get('source_kind'), depth=md.get('agent_depth'), root=md.get('root_correlation_id'),
            corr=md.get('x_correlation_id'),
            start=st, end=md.get('request_end_ns', 0) / 1e9, prompt=int(prompt) if prompt else None,
            ttft=(r['metrics'].get('time_to_first_token') or {}).get('value'),
            cancelled=md.get('was_cancelled'), pid=pid, p=preq.get(pid, {}) if pid else {},
            msgs=prox_sorted[best[0]]['message_count'] if best else None,
        ))
    # Attribute 1 Hz counter deltas to requests: dQ = sum of num_tokens of requests first scheduled.
    sm = samples(case)
    pending = [x for x in rows if x['prompt'] and x['pid']]
    events = []
    for a, b in zip(sm, sm[1:]):
        dq = b['q'] - a['q']
        if dq <= 0: continue
        events.append(dict(t0=a['wall'], t1=b['wall'], dq=dq, dh=b['h'] - a['h'], deq=b['eq'] - a['eq'], deh=b['eh'] - a['eh']))
    unassigned = 0
    def subset(cands, target, maxn=6):
        cands = sorted(cands, key=lambda x: x['start'])
        for n in range(1, min(maxn, len(cands)) + 1):
            for combo in itertools.combinations(cands, n):
                if sum(x['prompt'] for x in combo) == target:
                    return combo
        return None
    for ev in events:
        cands = [x for x in pending if 'sched' not in x and x['start'] < ev['t1'] + 1.0
                 and (x['p'].get('handoff') is None or x['p']['handoff'] >= ev['t0'] - 2)]
        # restrict to requests whose prefill had not finished before this interval
        with_h = sorted([x for x in cands if x['p'].get('handoff') is not None], key=lambda x: x['p']['handoff'])
        hit = subset(with_h[:10], ev['dq'], maxn=5)
        if not hit:
            hit = subset(sorted(cands, key=lambda x: x['start'])[:12], ev['dq'], maxn=4)
        if not hit:
            hit = subset(with_h[:22], ev['dq'], maxn=3)
        if not hit:
            unassigned += 1; ev['unassigned'] = True; continue
        ev['members'] = [x['pid'] for x in hit]
        if len(hit) == 1:
            x = hit[0]
            x.update(sched=ev['t1'], local=ev['dh'], store=ev['deh'], multi=1)
        else:
            for x in hit:
                x.update(sched=ev['t1'], local=None, store=None, multi=len(hit), group_dh=ev['dh'], group_deh=ev['deh'], group=tuple(y['pid'] for y in hit))
    return rows, events, unassigned

if __name__ == '__main__':
    out = {}
    for name in sys.argv[1:]:
        rows, events, un = build(CASES[name])
        n1 = sum(1 for x in rows if x.get('multi') == 1)
        nm = sum(1 for x in rows if (x.get('multi') or 0) > 1)
        print(f"{name}: records={len(rows)} with_pid={sum(1 for x in rows if x['pid'])} events={len(events)} unassigned_events={un} single={n1} grouped={nm}")
        out[name] = (rows, events)
    pickle.dump(out, open('/tmp/gap/attrib.pkl', 'wb'))
