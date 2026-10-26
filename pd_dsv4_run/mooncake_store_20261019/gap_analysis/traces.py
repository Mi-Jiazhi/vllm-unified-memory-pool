import json, pickle, os
from common import *
D = '/dockerdata/.cache/huggingface/hub/datasets--semianalysisai--cc-traces-weka-062126-256k/snapshots/8fecd2fc56694469f758f0afbbb6335ad3043740/traces.jsonl'

def load_needed(trace_ids):
    out = {}
    for line in open(D):
        # cheap id check
        i = line.find('"id":"')
        tid = line[i + 6:line.find('"', i + 6)]
        if tid in trace_ids:
            out[tid] = json.loads(line)
    return out

def trace_request(trace, md):
    reqs = trace['requests']
    oi = md.get('source_outer_idx')
    if md.get('source_kind') == 'weka_subagent':
        g = reqs[oi]
        return g['requests'][md['source_inner_idx']]
    return reqs[oi]
