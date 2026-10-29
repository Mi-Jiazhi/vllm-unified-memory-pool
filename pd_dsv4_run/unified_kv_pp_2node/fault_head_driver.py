"""M4_fault_head: kill -9 the head's D EngineCore while a driver runs.

Runs accuracy_driver.py in the background; once its first request finished,
kills the D EngineCore on A (the process named VLLM::EngineCore in the D
launch's session), then every 5 s records which processes of B's D session
(stage 1, headless) and of A's D session are still alive, until B's D workers
are gone or UKV_FH_WATCH_S passed. The timeline goes to UKV_FH_OUT (JSONL),
a summary to stdout. Exit 0 when B's D workers exited by themselves.

Env:
    UKV_OUT: the case directory (B's session id is in b_d.pgid there).
    UKV_D_PID: pid (= session id) of A's D launch, set by run_pd_2node.sh.
    UKV_FH_OUT: timeline JSONL.
    UKV_FH_WATCH_S: how long to watch B after the kill (default 600).
    UKV_FH_DRIVER: the background driver (default accuracy_driver.py).
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

OUT = Path(os.environ['UKV_OUT'])
D_SID = int(os.environ['UKV_D_PID'])
TIMELINE = Path(os.environ.get('UKV_FH_OUT', OUT / 'fault_head.jsonl'))
WATCH_S = float(os.environ.get('UKV_FH_WATCH_S', '600'))
DRIVER = os.environ.get(
    'UKV_FH_DRIVER', '/dockerdata/vllm-unified-memory-pool/pd_dsv4_run/apc_restore_20261018/accuracy_driver.py'
)
B = os.environ.get('UKV_FH_B', 'root@28.12.128.166')
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', B]


def session(sid: int, remote: bool) -> list[dict]:
    """Processes of one session: pid, elapsed seconds, command line."""
    cmd = ['ps', '-o', 'pid=,etimes=,args=', '-s', str(sid)]
    if remote:
        cmd = SSH + [' '.join(cmd) + ' || true']
    text = subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout
    procs = []
    for line in text.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3:
            procs.append({'pid': int(parts[0]), 'etimes': int(parts[1]), 'args': parts[2][:160]})
    return procs


def workers(procs: list[dict]) -> list[dict]:
    return [p for p in procs if 'VLLM::Worker' in p['args']]


def main() -> int:
    # B's session ids stay on B until the case copies B's part back.
    b_sid = int(subprocess.run(SSH + [f'cat {OUT}/b_d.pgid'], capture_output=True, text=True,
                               timeout=60, check=True).stdout)
    acc_log = (OUT / 'fault_head_acc.log').open('w')
    acc = subprocess.Popen([sys.executable, DRIVER], stdout=acc_log, stderr=subprocess.STDOUT)
    deadline = time.time() + 900
    acc_out = Path(os.environ['UKV_ACC_OUT'])
    while time.time() < deadline and acc.poll() is None:
        if acc_out.exists() and acc_out.read_text().strip():
            break
        time.sleep(2)
    # Let the next request reach the engines before the kill.
    time.sleep(5)
    engine = [p for p in session(D_SID, remote=False) if 'EngineCore' in p['args']]
    if not engine:
        print('FAULT_HEAD no D EngineCore found in session', D_SID, flush=True)
        acc.kill()
        return 2
    before_a = session(D_SID, remote=False)
    before_b = session(b_sid, remote=True)
    killed_at = time.time()
    os.kill(engine[0]['pid'], signal.SIGKILL)
    print(f'FAULT_HEAD killed D EngineCore pid {engine[0]["pid"]} at {killed_at:.3f}; '
          f'A D session {len(before_a)} procs ({len(workers(before_a))} workers), '
          f'B D session {len(before_b)} procs ({len(workers(before_b))} workers)', flush=True)
    b_gone_at = None
    with TIMELINE.open('w') as fh:
        fh.write(json.dumps({'t': 0.0, 'event': 'kill', 'pid': engine[0]['pid'],
                             'a': before_a, 'b': before_b}) + '\n')
        while time.time() - killed_at < WATCH_S:
            time.sleep(5)
            now = time.time() - killed_at
            a_procs = session(D_SID, remote=False)
            b_procs = session(b_sid, remote=True)
            fh.write(json.dumps({'t': round(now, 1), 'a': a_procs, 'b': b_procs,
                                 'driver_alive': acc.poll() is None}) + '\n')
            fh.flush()
            print(f'FAULT_HEAD t={now:6.1f}s A D procs {len(a_procs)} (workers {len(workers(a_procs))}), '
                  f'B D procs {len(b_procs)} (workers {len(workers(b_procs))})', flush=True)
            if not workers(b_procs):
                b_gone_at = now
                break
    if acc.poll() is None:
        acc.kill()
    acc.wait()
    if b_gone_at is None:
        print(f'FAULT_HEAD B D workers still alive {WATCH_S:.0f}s after the head D EngineCore died', flush=True)
        return 1
    print(f'FAULT_HEAD B D workers gone {b_gone_at:.1f}s after the kill', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
