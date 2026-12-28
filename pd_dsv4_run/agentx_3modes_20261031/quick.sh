# quick.sh RUN_DIR CLIENT_PY: analyze every completed case of a formal run
R=$1; PY=$2; S=$(dirname $(dirname $R))/scripts3m
args=(); for c in $(ls -d $R/p*/*/ 2>/dev/null | grep -E "/p[0-9]+/[^/]+/$"); do grep -q '"status": "completed"' $c/status.json 2>/dev/null && args+=(--case $(basename $c) $c); done
[ ${#args[@]} -eq 0 ] && { echo "no completed case in $R"; exit 0; }
cd $S && $PY analyze.py --output $R/summary.json "${args[@]}" > /dev/null 2>&1
$PY - $R/summary.json <<'PY'
import json,sys
for s in json.load(open(sys.argv[1])):
    w=s.get('send_window',{}); a=s.get('aiperf',{}); l=s['lanes']
    print(f"{s['case']}: out_tok/s={a.get('output_token_throughput',0):.1f} win_est={w.get('output_tok_s_est',0):.1f} "
          f"TTFT mean/p90={s['ttft_ms']['mean']/1e3:.1f}/{s['ttft_ms']['p90']/1e3:.1f}s ITL={s['itl_ms']['mean']:.1f}ms "
          f"req={s['profile_requests']} cancel={l.get('profiling_cancelled')} err={l.get('profiling_errors')} warmup={l.get('warmup_seconds',0):.0f}s "
          f"P kv={w.get('prefill',{}).get('kv_usage',{}).get('mean',0):.2f} D kv={w.get('decode',{}).get('kv_usage',{}).get('mean',0):.2f} "
          f"P run/capq/defq={w.get('prefill',{}).get('running',{}).get('mean',0):.1f}/{w.get('prefill',{}).get('capacity_wait',{}).get('mean',0):.1f}/{w.get('prefill',{}).get('deferred_wait',{}).get('mean',0):.1f} "
          f"D run={w.get('decode',{}).get('running',{}).get('mean',0):.1f} preempt P/D={s['prefill']['preemptions']:.0f}/{s['decode']['preemptions']:.0f} "
          f"P gpu={w.get('prefill',{}).get('gpu_util',{}).get('mean',0):.0f}% D gpu={w.get('decode',{}).get('gpu_util',{}).get('mean',0):.0f}% "
          f"computed={w.get('prefill_tokens',{}).get('computed_tok_s',0):.0f}tok/s gpu_hit={w.get('prefill_tokens',{}).get('gpu_hit_ratio',0) or 0:.2f} store_hit={w.get('prefill_tokens',{}).get('cpu_hit_ratio',0) or 0:.2f} "
          f"handoff={s['kv_handoff']}")
PY
