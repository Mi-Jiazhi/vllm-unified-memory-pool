#!/usr/bin/env bash
# Offline by default. Use `bash ... start` only on the reserved controller.
set -euo pipefail
ROOT=/dockerdata/vllm-unified-memory-pool
exec "$ROOT/.venv/bin/python" -IB -u - "$0" "$@" <<'PYTHON'
import ast
import concurrent.futures as cf
import contextlib
import threading
import ctypes
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import shlex
import shutil
import signal
import socket
import subprocess as sp
import sys
import time
import traceback
from types import SimpleNamespace
from zoneinfo import ZoneInfo

SELF = Path(sys.argv[1]).resolve()
ROOT = Path('/dockerdata/vllm-unified-memory-pool')
AGX = Path('/dockerdata/ukv3m/agentx_repro')
RUNNER = AGX / 'scripts3m_mistral4/run_3p2d_mistral4_leash.py'
PROXY = AGX / 'scripts3m/ukv_pair_proxy_leash.py'
CLIENT = AGX / 'aiperf-venv/bin/python'
SERVER = '/dockerdata/ukv3m/venv_hk0118/bin/python'
OUT = AGX / 'runs12n/leash_3p2d_mistral4_512k_20261206'
RECORDS = ROOT / 'pd_dsv4_run/idle_fit_ab_runs'
TZ = ZoneInfo('Asia/Shanghai')
HOSTS = {'A': ['28.12.25.175', '28.12.25.81', '28.12.128.166', '28.12.131.87'],
         'B': ['28.12.24.218', '28.12.128.37', '28.12.27.154', '28.12.27.87']}
HELPERS = ['28.12.128.85', '28.12.27.86']
ALL = HOSTS['A'] + HELPERS + HOSTS['B']
# All defaults affecting this point are explicit; the previous A command (not B)
# in /tmp/run_fastcp_dual_p32.sh is the historical reference. Never execute it.
COMMON = shlex.split('''--parallel 32 --duration 600 --grace 240 --ratio 0.12
 --max-model-len 786432 --max-context-length 750000 --p-util 0.88 --d-util 0.90
 --d-watermark 0.05 --staging-max-decode-rows 96 --p-chunk 2048 --pp-partition 35,37
 --mtp-k 3 --pool-gb 600 --lease-ttl 60000 --persistent-ctas 4 --lend-frac 0.0
 --slack-frac 0.02 --ws-per-tok 0.5 --pool-blocks 114097 --oob-bg-poll 1
 --leash-policy at_live --leash-theta 20 --leash-spill-kv-cap 0.85
 --leash-local-kv-guard 0.55 --leash-import-kv-cap 0.96 --leash-import-probe-timeout 20.0
 --import-max-reserve-blocks 8192 --metrics-poll-interval 0.2 --helper-max-lease-inflight 2
 --helper-max-lease-tokens 1250000 --helper-gate-timeout 600 --also-run-20k-gate
 --skip-cleanup-before --leave-servers-up --keep-mooncake''') + [
    '--dataset-dir', str(AGX / 'datasets/cc-traces-weka-062126-750k-win-isl512k')]
LAUNCH_HASH = {'_common_env': 'e181c9738d97cf737c15e597bafdd8555701371d58fd9a73290278cd338f4e24',
               'launch_lender_pair': '9c3bb0f1faa48d47085776d60b868f78a6dcc33275923a2a42615d399d5a96a5',
               'launch_standalone_free_p': 'c40d19db91827e0509dfe517a07316ae172a31c54e785f30e9b5dc1182ce1e98'}

def need(ok, text):
    if not ok:
        raise RuntimeError(str(text))

def now():
    return dt.datetime.now(TZ).strftime('%Y-%m-%d %H:%M:%S Asia/Shanghai')

def digest(data):
    return hashlib.sha256(data).hexdigest()

def sidehosts(s):
    return HOSTS[s] + HELPERS

def tag(r, s):
    return f'idlefit_{r}_{s}'

def bench(r, s):
    return f'm4_{r}_{s.lower()}'

def tmp(r, s):
    return f'/tmp/lf-{r[-16:]}-{s}'

def args(r, s):
    return ['--cluster', s, '--run-root', str(OUT), '--tag', tag(r,s), '--benchmark-id', bench(r,s), *COMMON] + (['--helper-idle-fit'] if s == 'B' else [])

def cmd(*a):
    return ['bash', str(SELF), *a]

def record(r, text):
    try:
        with (ROOT/'history_command').open('a', encoding='utf8') as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.write(f'\n[{now()} | idle-fit {r}] {text}\n'); f.flush(); os.fsync(f.fileno())
    except OSError as e:
        print(f'WARNING: history_command append failed: {e}', file=sys.stderr, flush=True)

def load(r):
    return json.loads((RECORDS/r/'manifest.json').read_text())

def owned_dir(r, s):
    return OUT/tag(r,s)

def ports(s, h):
    off = 200 if s == 'B' and h in HELPERS else 0
    v = [29510, 29550, 29560, *range(8100,8104), *range(5559,5563),
         *[29650+4*i+j for i in range(4) for j in (0,1)]]
    return [p+off for p in v] + ([8200,5659,29710] if h not in HELPERS else [])

def contract(source, ledger):
    tree = ast.parse(source)
    funcs = {n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
    for name, sha in LAUNCH_HASH.items():
        need(digest(ast.get_source_segment(source, funcs[name]).encode()) == sha,
             f'{name}: remote launch contract changed; review before starting')
    main = funcs['main']
    calls = [n for n in ast.walk(main) if isinstance(n, ast.Call)]
    kills = [n for n in calls if ast.unparse(n.func) == 'subprocess.run' and n.args and
             isinstance(n.args[0],ast.JoinedStr) and 'ukv_pair_proxy_leash[.]py' in ast.unparse(n.args[0]) and 'kill -9' in ast.unparse(n.args[0])]
    need(len(kills)==1, 'unsupported legacy proxy cleanup; review adapter')
    # The runner never owns a process group by number alone. Both local children
    # remain under the controller-owned subreaper until joint teardown instead.
    finals = [n for n in ast.walk(main) if isinstance(n,ast.If) and ast.unparse(n.test)=='front is not None' and
              any(isinstance(c,ast.Call) and ast.unparse(c.func)=='os.killpg' for c in ast.walk(n))]
    need(len(finals)==1, 'unrecognized proxy finalizer')
    kills[0].func = ast.Name(id='skip_legacy_command',ctx=ast.Load())
    finals[0].test = ast.Constant(False)
    need(source.count('/tmp/ukv_leash_{cluster_id}_dp')==5, 'unrecognized ledger access')
    for n in ast.walk(tree):
        if isinstance(n,ast.Constant) and isinstance(n.value,str) and '/tmp/ukv_leash_' in n.value:
            n.value = n.value.replace('/tmp/ukv_leash_',ledger+'/ukv_leash_')
    ast.fix_missing_locations(tree)
    return compile(tree,str(RUNNER),'exec')

def versions():
    return {str(p):digest(p.read_bytes()) for p in (SELF,RUNNER,PROXY)}

def split_launch(command,pair,work):
    prefix,sep,tail=command.partition('(setsid nohup numactl ')
    body,sep2,log=tail.rpartition(' > ')
    need(sep and sep2 and log.endswith(' 2>&1 < /dev/null &)') and 'vllm.entrypoints.cli.main serve ' in body,'unknown SSH operation; denied')
    path=Path(log.split()[0]); need(path.parent==pair,'unexpected log destination')
    prefix=re.sub(r'/tmp/ukv-mps-dp([0-3])/',lambda x:work+'/mps'+x[1]+'/',prefix)
    return path,prefix+'exec numactl '+body

def fit_query(command,pair):
    # Interpret only `grep -aF -e LITERAL ... -- OWNED_LOG`, never a shell.
    # The runner owns the needles (including the connector identity marker).
    words=shlex.split(command); path=Path(words[-1]); opts=words[2:-2]; terms=opts[1::2]
    need(words[:2]==['grep','-aF'] and words[-2]=='--' and len(opts)==2*len(terms) and 1<=len(terms)<=16 and opts[::2]==['-e']*len(terms) and all(0<len(k)<=160 and '\n' not in k for k in terms),'invalid literal filter')
    need(path.parent==pair and re.fullmatch(r'prefill_dp[0-3]_pp0\.log',path.name),'unowned helper log path')
    return dict(path=str(path),terms=terms)

def capture_front(module,run,side):
    # Execute the real controller through proxy argv construction, with every
    # hardware/network operation stubbed and no child-process constructor.
    class Captured(Exception): pass
    def capture(argv,**kw):
        need(argv[:2]==[SERVER,str(PROXY)],'expected proxy launch'); raise Captured(argv)
    noop=lambda *a,**kw:None
    module.update(start_mps_host=noop,launch_lender_pair=noop,launch_standalone_free_p=noop,healthy=lambda *a:True,port_open=lambda *a:True,skip_legacy_command=noop,
        safe_cleanup_host=lambda *a,**kw:need(False,'unexpected cleanup'),start_shared_master=lambda *a:need(False,'unexpected store start'),time=SimpleNamespace(time=time.time,monotonic=time.monotonic,sleep=noop),subprocess=SimpleNamespace(Popen=capture,STDOUT=sp.STDOUT,SubprocessError=sp.SubprocessError),resource=SimpleNamespace(RLIMIT_NOFILE=0,getrlimit=lambda _: (1,1),setrlimit=noop))
    flags=args('offline',side); flags[flags.index('--run-root')+1]=str(run.parent); flags[flags.index('--tag')+1]=run.name
    from unittest.mock import patch
    with patch.object(sys,'argv',[str(RUNNER),*flags]):
        try: module['main']()
        except Captured as e: return e.args[0]
    raise RuntimeError('runner failed to construct proxy arguments')

def local_check():
    source = RUNNER.read_text()
    contract(source,'/tmp/example')
    need('measure_helper_fit_pool(helper[1], run, h_port_off, fit_engine_ids)' in source and
         "helper_fit_flags = ['--helper-idle-fit', '--helper-fit-min-pool-blocks', str(bound)]" in source,
         'missing measured helper capacity forwarding; do not start')
    for p in (RUNNER,PROXY):
        text = p.read_text()
        need(any(isinstance(n,ast.Call) and n.args and isinstance(n.args[0],ast.Constant)
                 and n.args[0].value=='--helper-idle-fit' for n in ast.walk(ast.parse(text))),
             f'{p}: missing native --helper-idle-fit; do not start')
    for literal in ("'--random-seed', '42'",'--seed 42',"env['AIPERF_BENCHMARK_ID']", "CLIENT_PY = f'{AGX}/aiperf-venv/bin/python'"):
        need(literal in source, f'runner client contract changed: {literal}')
    for p in (CLIENT, Path(SERVER),ROOT/'.venv/bin/python'):
        need(os.access(p,os.X_OK),p)
    sp.run([str(CLIENT),'-IB','-c','import importlib.util; assert importlib.util.find_spec("aiperf")'],check=True)
    primitives=local_primitives(); fd=primitives['pidfd'](os.getpid())
    try: primitives['psignal'](fd,0)  # Availability check only, not a delivered signal.
    finally: os.close(fd)
    need(len(set(ALL)) == 10,'hardware overlap')

# Remote code is sent to the existing server interpreter, never to a system Python.
# Its control channel is synchronous SSH, not a detached remote shell. On EOF,
# timeout, signal or parent death, the subreaper tears down only its descendants.
AGENT = r'''
import ctypes, fcntl, hashlib, json, os, re, select, shutil, signal, socket, stat, subprocess as sp, sys, time
from pathlib import Path
q=json.loads(sys.argv[1]); op=q['op']; work=Path(q['work']); host=q['host']; token=q['token']
def check(b,t):
    if not b: raise RuntimeError(str(t))
def read(p): return json.loads(Path(p).read_text())
def kcall(n,*args):
    # The fleet uses an older glibc/Python build without pidfd wrappers.
    if os.uname().machine!='x86_64': raise RuntimeError('unsupported syscall ABI')
    lib=ctypes.CDLL(None,use_errno=True); ret=lib.syscall(n,*args)
    if ret<0:
        err=ctypes.get_errno(); raise OSError(err,os.strerror(err))
    return ret
def pidfd(pid): return os.pidfd_open(pid) if hasattr(os,'pidfd_open') else kcall(434,pid,0)
def psignal(fd,sig):
    if hasattr(signal,'pidfd_send_signal'): signal.pidfd_send_signal(fd,sig)
    else: kcall(424,fd,int(sig),ctypes.c_void_p(),0)
def procstat(pid):
    a=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
    return int(a[1]),int(a[19])
def children(root=None):
    me=os.getpid() if root is None else root; found={}; pp={}
    for d in Path('/proc').iterdir():
        if not d.name.isdigit(): continue
        try: pp[int(d.name)]=procstat(d.name)
        except (FileNotFoundError,ProcessLookupError): pass
    waiting={me}
    while waiting:
        new={p for p,(parent,t) in pp.items() if parent in waiting and p not in found}
        found.update({p:pp[p][1] for p in new}); waiting=new
    return found
def verified_listener(port,pid,birth):
    wanted=listeners().get(port,set())
    if not wanted or procstat(pid)[1]!=birth: return False
    owned=set()
    for child in [pid,*children(pid)]:
        try:
            for f in Path(f'/proc/{child}/fd').iterdir():
                try: owned.add(os.readlink(f))
                except FileNotFoundError: pass
        except (FileNotFoundError,ProcessLookupError): continue
    return procstat(pid)[1]==birth and all(f'socket:[{i}]' in owned for i in wanted)
def reap():
    while True:
        try: p,_=os.waitpid(-1,os.WNOHANG)
        except ChildProcessError: return
        if not p: return
def drain():
    for i in range(60):
        reap(); old=children()
        if not old: return
        for pid,birth in old.items():
            try:
                fd=pidfd(pid)
                try:
                    if children().get(pid)==birth:
                        psignal(fd,signal.SIGTERM if i<12 else signal.SIGKILL)
                finally: os.close(fd)
            except (FileNotFoundError,ProcessLookupError): pass
        time.sleep(.25)
    reap(); check(not children(),f'UNRESOLVED child tree {children()}')
def listeners():
    res={}
    for f in ('/proc/net/tcp','/proc/net/tcp6'):
        for line in Path(f).read_text().splitlines()[1:]:
            a=line.split()
            if a[3]=='0A': res.setdefault(int(a[1].split(':')[1],16),set()).add(a[9])
    return res
def final_snapshot():
    ls=listeners(); busy=sorted(set(q['ports']) & ls.keys()); g=sp.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=15).splitlines()
    apps=sp.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True,timeout=15).strip()
    mps=[]
    for d in Path('/proc').iterdir():
        if not d.name.isdigit(): continue
        try:
            if Path(os.readlink(d/'exe')).name.startswith('nvidia-cuda-mps-'): mps.append(d.name)
        except (FileNotFoundError,ProcessLookupError): pass
    return dict(ports=busy,gpus=g,compute_processes=apps,mps=mps,mooncake=store_owners())
def owner(port,kind,word):
    ino=listeners().get(port,set()); matches=[]
    for d in Path('/proc').iterdir():
        if not d.name.isdigit(): continue
        try:
            a=(d/'cmdline').read_bytes().decode(errors='replace').split('\0'); exe=Path(os.readlink(d/'exe')).name
            if exe!=kind or word not in a: continue
            if any(os.readlink(f) in {f'socket:[{i}]' for i in ino} for f in (d/'fd').iterdir()): matches.append(d.name)
        except (FileNotFoundError,ProcessLookupError): continue
    check(len(matches)==1, f'{host}:{port} not uniquely owned by {kind}: {matches}'); pid=matches[0]; return [int(pid),procstat(pid)[1]]
def store_owners():
    owners={}
    for master,mp,pool,metric,c in q['stores']:
        owners[str(pool)]=owner(pool,'mooncake_client',f'{master}:{mp}')
        if host==master:
            for port in (mp,metric): owners[str(port)]=owner(port,'mooncake_master',str(mp))
    return owners
def stale():
    return [str(p) for root,pattern in [('/tmp','ukv_leash_*'),('/tmp','lookup_rpc_port_*'),('/tmp','ukv_nvls_*'),('/tmp','ukv-mps*'),('/dev/shm','ukv_*')] for p in Path(root).glob(pattern)]
def gpu():
    def smi(*a): return sp.check_output(['nvidia-smi',*a,'--format=csv,noheader,nounits'],text=True,timeout=15).strip()
    g=smi('--query-gpu=index,name,uuid,memory.used,utilization.gpu').splitlines(); apps=smi('--query-compute-apps=gpu_uuid,pid')
    check(len(g)==8 and {int(l.split(',')[0]) for l in g}==set(range(8)),g)
    for l in g:
        i,name,uuid,mem,util=map(str.strip,l.split(',')); check('H20' in name and int(mem)<=32 and int(util)==0,f'busy/unexpected GPU: {l}')
    check(not apps,f'GPU processes: {apps}'); return g
def pre():
    with socket.socket() as s: s.bind((host,0))
    f=pidfd(os.getpid()); psignal(f,0); os.close(f)
    check(ctypes.CDLL(None).prctl(36,1,0,0,0)==0,'subreaper unavailable')
    g=gpu(); ls=listeners(); blocked=sorted(set(q['ports']) & ls.keys()); check(not blocked,f'occupied ports: {blocked}')
    for d in Path('/proc').iterdir():
        if not d.name.isdigit(): continue
        try: exe=Path(os.readlink(d/'exe')).name; a=(d/'cmdline').read_bytes().split(b'\0')
        except (FileNotFoundError,ProcessLookupError): continue
        check(not (exe.startswith('nvidia-cuda-mps-') or b'vllm.entrypoints.cli.main' in a or (a and a[0].startswith(b'VLLM::'))),f'active engine/MPS: {d.name} {exe}')
    names=stale(); check(not any(n.startswith('/dev/shm/ukv_') or '/ukv_nvls_bcast_' in n for n in names),f'unisolated shared-memory/broadcast name: {names}')
    mc=store_owners()
    for master,mp,pool,metric,c in q['stores']:
        cfg=read('/tmp/mooncake_dp4_c'+c+'.json')
        check((cfg['local_hostname'],cfg['master_server_address'],cfg['protocol'],cfg['global_segment_size'])==(host,f'{master}:{mp}','rdma',0),'wrong Mooncake config')
    for d in q['outputs']:
        check(not os.path.lexists(d),f'remote tag collision: {d}')
    for d in q['private']:
        check(not os.path.lexists(d),f'remote work collision: {d}')
    for x in ('nvidia-cuda-mps-control','numactl'): check(shutil.which(x),x)
    tree=Path('/dockerdata/ukv3m/agentx_repro/trees/kc1_mistral4_p16_dp4_786k_leash/vllm'); files=['v1/core/sched/scheduler.py','v1/core/block_pool.py','v1/core/kv_cache_coordinator.py','v1/unified_kv/bundle_allocator.py',*['distributed/kv_transfer/kv_connector/v1/mooncake/store/'+n+'.py' for n in ('worker','data','scheduler')]]
    print(json.dumps(dict(host=host,gpus=g,mooncake=mc,tree_sha={f:hashlib.sha256((tree/f).read_bytes()).hexdigest() for f in files},old_names_retained=names)),flush=True)
def proof():
    check(work.is_dir() and not work.is_symlink() and stat.S_IMODE(work.stat().st_mode)==0o700,'missing private work directory')
    check((work/'owner').read_text()==token,'ownership mismatch')
def put(name,text):
    with (work/name).open('x') as f: f.write(text)
def lock(shared):
    f=(work/'launch-lock').open('rb'); fcntl.flock(f,fcntl.LOCK_SH if shared else fcntl.LOCK_EX); return f
def supervise():
    proof(); name=q['name']; check(re.fullmatch(r'(mps[0-3]|prefill_dp[0-3]_pp[01]|decode_pp[01])',name),'bad service')
    print('HELLO '+token,flush=True)
    # Do not start even one process unless the controller still owns this SSH pipe.
    check(sys.stdin.readline().strip()==token,'no start authorization')
    guard=lock(True); check(not (work/'closed').exists(),'closed launch fence')
    check(ctypes.CDLL(None).prctl(36,1,0,0,0)==0,'subreaper unavailable')
    birth=procstat(os.getpid())[1]; start={'pid':os.getpid(),'birth':birth,'token':token}; put(name+'.start',json.dumps(start))
    def stop(*a): raise KeyboardInterrupt()
    for sig in (signal.SIGHUP,signal.SIGTERM,signal.SIGINT): signal.signal(sig,stop)
    env=dict(os.environ,LEASH_AB_OWNER=token,VLLM_RPC_BASE_PATH=str(work/'rpc'),UNIFIED_KV_NVLS_FD_DIR=str(work/'nvls'))
    try:
        if name.startswith('mps'):
            d=work/name; d.mkdir(mode=0o700); (d/'pipe').mkdir(); (d/'log').mkdir(); env.update(CUDA_MPS_PIPE_DIRECTORY=str(d/'pipe'),CUDA_MPS_LOG_DIRECTORY=str(d/'log'))
            with (d/'daemon.log').open('x') as log:
                sp.run(['nvidia-cuda-mps-control','-d'],env=env,stdin=sp.DEVNULL,stdout=log,stderr=sp.STDOUT,check=True,timeout=15)
            until=time.monotonic()+12
            while not (d/'pipe/control').exists() and time.monotonic()<until: time.sleep(.1)
            check((d/'pipe/control').exists() and children(),'MPS did not remain in owned process tree')
        else:
            log=Path(q['log']); check(log.parent==Path(q['pair']) and log.name==name+'.log','log path mismatch')
            with log.open('x') as f:
                st=os.fstat(f.fileno()); put(name+'.log-id',json.dumps([str(log),st.st_dev,st.st_ino]))
                service=sp.Popen(['bash','-ec',q['service']],env=env,stdin=sp.DEVNULL,stdout=f,stderr=sp.STDOUT,start_new_session=True)
            check(service.poll() is None,'server exited at startup')
        print('READY '+token,flush=True)
        while True:
            if select.select([sys.stdin],[],[],12)[0] and not sys.stdin.readline(): break
            if name.startswith('mps'): check(children(),'MPS stopped early')
            else: check(service.poll() is None,'server stopped early')
    finally:
        for sig in (signal.SIGHUP,signal.SIGTERM,signal.SIGINT): signal.signal(sig,signal.SIG_IGN)
        drain(); put(name+'.end',json.dumps(start)); guard.close()
if op=='pre': pre()
elif op=='audit': print(json.dumps(final_snapshot()))
elif op=='prepare':
    work.mkdir(mode=0o700); put('owner',token); put('launch-lock',''); (work/'rpc').mkdir(); (work/'nvls').mkdir()
    out=Path(q['output']); out.mkdir(mode=0o700); (out/q['pair']).mkdir(mode=0o700)
    print(json.dumps({'output_inode':out.stat().st_ino,'host':host}))
elif op=='serve': supervise()
elif op=='fitlog':
    proof(); path=Path(q['path']); check(re.fullmatch('prefill_dp[0-3]_pp0.log',path.name) and path.parent.name=='pair_h1','invalid helper log')
    a=read(work/(path.stem+'.start')); check(a['token']==token and not path.is_symlink(),'unowned helper log')
    with path.open(errors='replace') as f:
        st=os.fstat(f.fileno()); check(read(work/(path.stem+'.log-id'))==[str(path),st.st_dev,st.st_ino],'helper log was replaced')
        for line in f:
            if any(literal in line for literal in q['terms']): print(line,end='')
elif op=='listeners':
    proof()
    for name,port in q['services']:
        a=read(work/(name+'.start')); check(a['token']==token and verified_listener(port,a['pid'],a['birth']),f'{host}:{port}: listener not in this service tree, keep untouched')
    print('OK')
elif op=='ledger':
    proof(); print(json.dumps([read(p) if p.exists() else {} for p in [work/f'ukv_leash_c{q["side"]}_dp{i}.json' for i in range(4)]]))
elif op=='close':
    if not os.path.lexists(work):
        print(json.dumps({'never_prepared':str(work)})); sys.exit(0)
    proof(); (work/'closed').touch(exist_ok=True)
    # Only a recorded supervisor with the exact start time AND environment token
    # may receive a signal. pidfd prevents PID reuse between proof and delivery.
    for d in work.glob('*.start'):
        a=read(d); pid=a['pid']; end=d.with_suffix('.end')
        if end.exists(): continue
        check(a['token']==token,'invalid journal')
        try:
            fd=pidfd(pid)
            try:
                check(procstat(pid)[1]==a['birth'] and ('LEASH_SUPERVISOR='+token).encode() in Path(f'/proc/{pid}/environ').read_bytes().split(b'\0'),'unverified supervisor; left untouched')
                psignal(fd,signal.SIGTERM)
            finally: os.close(fd)
        except (ProcessLookupError,FileNotFoundError): pass
    guard=lock(False); missing=[p.name for p in work.glob('*.start') if not p.with_suffix('.end').exists() or read(p)!=read(p.with_suffix('.end'))]; check(not missing,f'UNRESOLVED supervisor(s), inspect only: {missing}')
    print(json.dumps({'drained':[p.stem for p in work.glob('*.end')],'retained':str(work),'legacy_names_untouched':stale()}))
else: raise RuntimeError('unknown remote action')
'''

# Reuse the same ownership primitives for a local subtree. Do not select by a
# process name, port, PID list difference, or the environment of an arbitrary PID.
def local_primitives():
    tree = ast.parse(AGENT)
    keep = [n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom)) or
            isinstance(n,ast.FunctionDef) and n.name in ('check','procstat','children','drain','reap','listeners','verified_listener','kcall','pidfd','psignal')]
    env = {}; exec(compile(ast.Module(keep,[]),'<tree-owner>','exec'),env); return env

SSH = ['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=8','-o','ServerAliveInterval=10',
       '-o','ServerAliveCountMax=2','-o','StrictHostKeyChecking=yes','-p','36022']
def remote(r, m, s, h, op, **kw):
    need(h in sidehosts(s),'unknown host')
    spec=dict(work=tmp(r,s),token=m['tokens'][s],host=h,op=op,**kw)
    ssh=SSH.copy()
    if m.get('known_hosts'): ssh[1:1]=['-o','UserKnownHostsFile='+m['known_hosts']]
    return ssh+[f'root@{h}',shlex.join(['env','LEASH_SUPERVISOR='+spec['token'],SERVER,'-IBu','-c',AGENT,json.dumps(spec,separators=(',',':'))])]

def rpc(r,m,s,h,op,**kw):
    p=sp.run(remote(r,m,s,h,op,**kw),stdin=sp.DEVNULL,capture_output=True,text=True,timeout=65)
    need(p.returncode==0,f'{h}/{s} {op} rc={p.returncode}: {p.stderr[-4500:]}'); return p.stdout.strip()

def probe_host(r,m,h,op='pre'):
    sides=[s for s in 'AB' if h in sidehosts(s)]
    return json.loads(rpc(r,m,sides[0],h,op,ports=sorted({p for s in sides for p in ports(s,h)}),
        stores=[[HOSTS[s][0],50061+i,19552+i,19003+i,s] for i,s in enumerate('AB') if s in sides],
        outputs=[str(owned_dir(r,s)) for s in sides],private=[tmp(r,s) for s in sides]))

def line(p, n=45):
    import select
    need(select.select([p.stdout],[],[],n)[0],'SSH supervisor handshake timed out')
    return p.stdout.readline().strip()

def arm(r,s,m):
    own=local_primitives(); need(ctypes.CDLL(None).prctl(36,1,0,0,0)==0,'local subreaper unavailable')
    src=(RECORDS/r/'runner.py').read_text(); need(digest(src.encode())==m['sha'][str(RUNNER)],'runner snapshot changed')
    env={'__name__':'owned_runner','__file__':str(RUNNER)}; exec(contract(src,tmp(r,s)),env)
    run=owned_dir(r,s); preset=env['CLUSTER_PRESETS'][s]
    need([h for _,a,b in (*preset['pairs'],preset['helper']) for h in (a,b)]==sidehosts(s),'hardware changed')
    idx='AB'.index(s)
    need([preset[k] for k in ('helper_gpu_offset','helper_port_offset','helper_numa','master_port','master_metrics_port','pool_port','front_port')]==[4*idx,200*idx,idx,50061+idx,19003+idx,19552+idx,8196+idx],'port or GPU map changed')
    need(env['CLIENT_PY']==str(CLIENT) and env['VLLM_PY']==SERVER,'interpreter changed')
    streams=[]; local=[]; owner_pid=os.getppid(); owner_fd=own['pidfd'](owner_pid)
    need(int((RECORDS/r/'controller.pid').read_text())==owner_pid,'not started by this controller')
    def serve(h,name,**kw):
        p=sp.Popen(remote(r,m,s,h,'serve',name=name,**kw),stdin=sp.PIPE,stdout=sp.PIPE,text=True,bufsize=1)
        streams.append(p); tok=m['tokens'][s]
        need(line(p)=='HELLO '+tok,f'{h}/{name}: no supervisor'); p.stdin.write(tok+'\n'); p.stdin.flush()
        need(line(p)=='READY '+tok,f'{h}/{name}: not launched')
    def mps(h):
        for i in range(4): serve(h,'mps'+str(i))
    def ssh(h,command,timeout=180,*,check=False):
        need(h in sidehosts(s),'wrong side')
        label=next(name for name,a,b in (*preset['pairs'],preset['helper']) if h in (a,b)); pair=run/('pair_'+label)
        if command in (f'mkdir -p {pair}',f'mkdir -p -- {pair}'):
            # Reserve pair paths on their actual host, never touch another run.
            # On the controller, runner status and remote g2 logs share a parent.
            return ''
        if s=='B' and h==HELPERS[0] and command.startswith('grep -aF '):
            return rpc(r,m,s,h,'fitlog',**fit_query(command,pair))
        if command.startswith('python3 -c "import json,pathlib;') and 'ukv_leash_' in command:
            return rpc(r,m,s,h,'ledger',side=s)
        path,service=split_launch(command,pair,tmp(r,s))
        serve(h,path.stem,service=service,log=str(path),pair=str(pair)); return ''
    def deny(*a,**kw): raise RuntimeError('unowned cleanup/store start disabled')
    def popen(argv,**kw):
        a=list(map(str,argv)); e=kw['env']; need(e.get('AIPERF_BENCHMARK_ID')==bench(r,s),'wrong cache namespace')
        e['TZ']='Asia/Shanghai'  # The export uses naive local ISO timestamps.
        e['PYTHONHASHSEED']='0'
        if a[:2]==[SERVER,str(PROXY)]:
            for h in sidehosts(s)[::2]:
                off=preset['helper_port_offset'] if h in HELPERS else 0
                services=[(f'prefill_dp{i}_pp0',8100+off+i) for i in range(4)]
                if h not in HELPERS: services.append(('decode_pp0',8200))
                need(rpc(r,m,s,h,'listeners',services=services)=='OK','foreign listener')
            need(a.count('--helper-idle-fit')==idx and a.count('--helper-fit-min-pool-blocks')==idx,'idle-fit forwarding mismatch')
            if idx: need(int(a[a.index('--helper-fit-min-pool-blocks')+1])>0,'missing measured helper capacity')
            a[1]=str(RECORDS/r/'proxy.py')
        elif a[:4]==[str(CLIENT),'-m','aiperf','profile']:
            need(a[a.index('--random-seed')+1]=='42','wrong seed')
            ready=RECORDS/r/('ready-'+s); ready.touch(exist_ok=False); until=time.monotonic()+900
            while not all((RECORDS/r/('ready-'+z)).exists() for z in 'AB'):
                need(time.monotonic()<until,'other side did not finish correctness gates'); time.sleep(.25)
        else: deny()
        p=sp.Popen(a,**kw); local.append(p); return p
    runner_health=env['healthy']; proxy_verified=False
    def health(url,*a,**kw):
        nonlocal proxy_verified
        if not runner_health(url,*a,**kw): return False
        if url==f'http://127.0.0.1:{8196+idx}/healthcheck' and not proxy_verified:
            p=local[0]; need(p.poll() is None and own['verified_listener'](8196+idx,p.pid,own['procstat'](p.pid)[1]),'proxy listener is not ours'); proxy_verified=True
        return True
    env.update(ssh=ssh,healthy=health,start_mps_host=mps,safe_cleanup_host=deny,start_shared_master=deny,
        write_mooncake_configs=deny,skip_legacy_command=lambda *a,**k:None,
        subprocess=SimpleNamespace(Popen=popen,STDOUT=sp.STDOUT,SubprocessError=sp.SubprocessError))
    def watch():
        import select
        while not (RECORDS/r/'release').exists():
            if select.select([owner_fd],[],[],0)[0]:
                # A controller segfault cannot leave a four-hour unattended job.
                for p in list(streams):
                    with contextlib.suppress(OSError): p.stdin.close()
                (RECORDS/r/('orphan-'+s)).touch(exist_ok=True)
                own['drain'](); os._exit(72)
            if any(p.poll() is not None for p in list(streams)) or (local and local[0].poll() is not None):
                (RECORDS/r/('failed-'+s)).touch(exist_ok=True)
            time.sleep(.5)
    threading.Thread(target=watch,daemon=True).start()
    sys.argv=[str(RUNNER),*args(r,s)]
    try:
        env['main'](); st=json.loads((run/'status.json').read_text())
        need(st.get('status')=='done' and st.get('gate_passed') and st.get('client_rc')==0,'benchmark/gate failure')
        (RECORDS/r/('done-'+s)).touch(exist_ok=False)
        while all(p.poll() is None for p in streams) and not (RECORDS/r/'release').exists(): time.sleep(.5)
        need((RECORDS/r/'release').exists(),'remote service exited before joint release')
    except BaseException:
        (RECORDS/r/('failed-'+s)).touch(exist_ok=True); traceback.print_exc()
        while not (RECORDS/r/'release').exists(): time.sleep(.25)
        raise
    finally:
        for p in streams:
            with contextlib.suppress(OSError): p.stdin.close()
        own['drain']()


def check_local_ports():
    for p in (8196,8197):
        with socket.socket() as sock: sock.bind(('0.0.0.0',p))

def start(r):
    local_check(); check_local_ports(); need(shutil.which('tmux'),'tmux not installed')
    d=RECORDS/r; RECORDS.mkdir(mode=0o700,exist_ok=True); d.mkdir(mode=0o700)
    need(not any(os.path.lexists(owned_dir(r,s)) for s in 'AB'),'tag already exists')
    if os.path.lexists(ROOT/'history_command'):
        # An existing start line also reserves IDs if someone moved the run tree.
        try:
            with (ROOT/'history_command').open(errors='replace') as f:
                need(not any(f'| idle-fit {r}] START' in x for x in f),'historical ID already used')
        except OSError as e: print(f'WARNING: cannot read history_command: {e}',file=sys.stderr)
    label='leash_'+r
    need(sp.run(['tmux','has-session','-t','='+label],stdout=sp.DEVNULL,stderr=sp.DEVNULL).returncode!=0,'tmux name in use')
    hashes=versions(); kh=os.environ.get('LEASH_KNOWN_HOSTS')
    if kh:
        kh=str(Path(kh).resolve(strict=True)); need(Path(kh).is_file(),'not a known_hosts file')
    m=dict(id=r,created=now(),tokens={s:secrets.token_hex(24) for s in 'AB'},sha=hashes,
           session=label,known_hosts=kh,controller=socket.gethostname(),runner_python=str(ROOT/'.venv/bin/python'),
           client_python=str(CLIENT),server_python=SERVER,hosts={s:sidehosts(s) for s in 'AB'},
           argv={s:args(r,s) for s in 'AB'},results={s:str(owned_dir(r,s)) for s in 'AB'})
    for p,name in [(SELF,'controller.sh'),(RUNNER,'runner.py'),(PROXY,'proxy.py')]:
        data=p.read_bytes(); need(digest(data)==hashes[str(p)],f'{p} changed during snapshot'); (d/name).write_bytes(data)
    (d/'manifest.json').write_text(json.dumps(m,indent=2))
    copy=['bash',str(d/'controller.sh')]; control=shlex.join([*copy,'_control',r]); log=d/'controller.log'
    launch=['tmux','new-session','-d','-s',label,'-n','compare',f'exec {control} >> {shlex.quote(str(log))} 2>&1']
    command=shlex.join(cmd('start',r)); command=(('LEASH_KNOWN_HOSTS='+shlex.quote(kh)+' ') if kh else '')+command
    record(r,f'START | {command}\n  cwd={ROOT}; controller={m["controller"]}; tmux={shlex.join(launch)}\n'
        f'  purpose=compare early admission when the helper has capacity; same 32 sessions, 600s measured + 240s drain, seed=42; B alone enables the policy.\n'
        f'  inputs=512k trace, 750000 context limit, 786432 model limit; guard=0.55, spill=0.85, import cap=0.96; 20s probe, 8192 reserve, 0.2s telemetry.\n'
        f'  environment=10 x 8 H20; A/B split both shared helpers into disjoint NUMA/GPU halves. workspace={m["runner_python"]} client={CLIENT} server={SERVER}\n'
        +''.join(f'  {s}: {shlex.join([str(RUNNER),*args(r,s)])} (arguments inside supervised runner, not a standalone safe command)\n' for s in 'AB')
        +f'  sha256={json.dumps(hashes)}\n  result paths={m["results"]}; control/logs={d}; result pending')
    try: sp.run(launch,check=True)
    except BaseException as e:
        record(r,f'END | failed to create tmux: {e!r}; no hardware started'); raise
    print(f'run={r}\nsession={label}\nlog={log}\nreview={shlex.join([*copy,"review",r])}')

def rows(path):
    with path.open() as f:
        for line in f:
            if line.strip(): yield json.loads(line)

def checked_series(points, extract):
    values=[extract(x) for x in points]
    need(all(all(type(v) in (int,float) and math.isfinite(v) and v>=0 and int(v)==v for v in row) for row in values),'invalid counter')
    need(all(all(b>=a for a,b in zip(i,j,strict=True)) for i,j in zip(values,values[1:])),'counter reset')
    return values

def review_files(run, expected_id=None, side=None):
    perf=run/'perf_out/aiperf'; st=json.loads((run/'status.json').read_text()); result=json.loads((perf/'profile_export_aiperf.json').read_text())
    phase,=result['input_config']['phases']; duration=phase['duration']; a=st['command']; rid=result['benchmark_id']
    need(phase['kind']==phase['name']=='profiling' and duration==st['duration'] and phase['grace_period']==st['grace'] and phase['concurrency']==st['parallel'],'phase/config mismatch')
    need(rid==result['run_info']['benchmark_id'] and st['tag']==run.name and a[0]==str(CLIENT) and a[a.index('--random-seed')+1]=='42' and result['run_info']['random_seed']==42,'wrong run/client')
    if expected_id: need(rid==expected_id and st['cluster']==side and st['helper_idle_fit'] is (side=='B') and st['gate_passed'] is True and (duration,st['grace'],st['parallel'])==(600,240,32),'wrong experiment or failed gate')
    date=dt.datetime.fromisoformat(result['start_time']); t=(date if date.tzinfo else date.replace(tzinfo=TZ)).timestamp()
    sent=errors=cancelled=warmup=0; ids=set()
    for row in rows(perf/'profile_export.jsonl'):
        m=row['metadata']; kind=m['benchmark_phase']
        if kind=='warmup': warmup+=1; continue
        need(kind==m['phase_kind']==m['phase_name']=='profiling' and m['profiling_index']==0,'missing/unknown request phase')
        need(m['x_request_id'] not in ids and t-.1<=m['credit_issued_ns']/1e9<=t+duration+.1,'wrong phase clock or duplicate record'); ids.add(m['x_request_id'])
        need(type(m['was_cancelled']) is bool and m['context_overflow_skip'] is False,'missing outcome or skipped request')
        failed=row.get('error') is not None; sent+=1; errors+=failed; cancelled+=m['was_cancelled']
        if not (failed or m['was_cancelled']): need(row['metrics']['time_to_first_token']['unit']=='ms' and math.isfinite(row['metrics']['time_to_first_token']['value']),'missing success evidence')
    need(sent>0,'no profiling requests; warmup is not benchmark evidence'); tt=result['time_to_first_token']; ok=result['request_count']['avg']; need(isinstance(result['error_summary'],list) and errors==sum(x['count'] for x in result['error_summary']),'error summary disagrees with requests')
    need(sent>0 and tt['unit']=='ms' and tt['count']==ok and sent==ok+errors+cancelled and result['was_cancelled'] is False,'incomplete request export')
    if 'error_request_count' in result: need(result['error_request_count']['avg']==errors,'error counter mismatch')
    tl=list(rows(run/'metrics_timeline.jsonl')); active=[x for x in tl if t+60<=x['wall']<=t+duration]; full=[x for x in tl if t<=x['wall']<=t+duration]
    need(len(active)>=2 and all(0<b['wall']-a['wall']<=40 for a,b in zip(full,full[1:])) and full[0]['wall']<=t+40 and active[0]['wall']<=t+100 and active[-1]['wall']>=t+duration-40,'incomplete profiling window')
    gkey='vllm:generation_tokens_total'; pk='vllm:num_preemptions_total'; groups=('g1','g2'); grants='helper_idle_fit_grants'
    def counters(x,role):
        if role=='d': return [x['d'][g][pk] for g in groups]
        engines=[x['p_metrics'][g] for g in groups]+[x['h_metrics']]; need(all(len(v)==4 for v in engines),'missing prefill/helper rank'); return [v[pk] for group in engines for v in group]
    missing=[]; span=active[-1]['wall']-active[0]['wall']
    try:
        n=checked_series(active,lambda x:[x['d'][g][gkey] for g in groups]); rate=(sum(n[-1])-sum(n[0]))/span
    except (KeyError,TypeError,RuntimeError,ValueError) as e: missing.append(f'steady throughput: {e}'); rate=None
    out=dict(tag=run.name,benchmark_id=rid,warmup_requests_excluded=warmup,requests=sent,successful=ok,errors=errors,cancelled=cancelled,gate_exact_match=st.get('gate_exact_match'),
        ttft_median_s=tt['p50']/1000,ttft_p90_s=tt['p90']/1000,active_gen_tokens_per_s=rate,active_window_offsets_s=[active[0]['wall']-t,active[-1]['wall']-t],active_samples=len(active),
        profiling_counter_offsets_s=[full[0]['wall']-t,full[-1]['wall']-t],details=str(run))
    for label,extract in [('prefill_preemptions',lambda x:counters(x,'p')),('decode_preemptions',lambda x:counters(x,'d')),(grants,lambda x:[x['proxy'][grants]])]:
        for scope,points in [('cumulative',tl),('profiling_sampled',full)]:
            try:
                v=checked_series(points,extract); value=sum(v[-1])-(sum(v[0]) if scope=='profiling_sampled' else 0)
            except (KeyError,TypeError,RuntimeError,ValueError) as e: missing.append(f'{scope} {label}: {e}'); value=None
            out[f'{scope}_{label}']=value
    if side is not None:
        expected=(side=='B'); proxy=tl[-1].get('proxy',{})
        cap=st['helper_fit_min_pool_blocks'] if expected else 0
        if (expected and (type(cap) is not int or cap<=0)) or proxy.get('helper_idle_fit') is not expected or proxy.get('helper_fit_min_pool_blocks')!=cap: missing.append('policy/capacity not confirmed by live proxy')
        if not expected and out['cumulative_'+grants] not in (None,0): missing.append('control granted early admission')
    if st.get('status')!='done' or st.get('client_rc')!=0: missing.append('runner/client did not record a successful exit')
    if st.get('end_wall') is None or not -2<=st['end_wall']-tl[-1]['wall']<=40:
        missing.append('last counter sample does not cover client exit')
        for k in list(out):
            if k.startswith('cumulative_'): out[k]=None
    if missing: out['incomplete']=missing
    return out

def review_side(r,s): return review_files(owned_dir(r,s),bench(r,s),s)

def invalid_review(x): return 'incomplete' in x or any(x[k]!=0 for k in ('errors','cancelled','cumulative_prefill_preemptions','cumulative_decode_preemptions'))

def review(r):
    answers={}
    for s in 'AB':
        try: answers[s]=review_side(r,s)
        except Exception as e: answers[s]={'incomplete':repr(e),'details':str(owned_dir(r,s))}
    print(json.dumps(answers,indent=2),flush=True); return answers

def close_remote(r,m):
    d=RECORDS/r; jobs=[(s,h) for s in 'AB' for h in sidehosts(s)]; errors=[]
    def close(x):
        s,h=x
        try: return dict(side=s,host=h,report=json.loads(rpc(r,m,s,h,'close')))
        except Exception as e: return dict(side=s,host=h,unresolved=repr(e))
    with cf.ThreadPoolExecutor(max_workers=len(jobs)) as ex: reports=list(ex.map(close,jobs))
    before={x['host']:x['mooncake'] for x in json.loads((d/'preflight.json').read_text())}
    def audit(h):
        try:
            obs=probe_host(r,m,h,'audit'); g=[list(map(int,row.split(','))) for row in obs['gpus']]
            quiet=not (obs['ports'] or obs['compute_processes'] or obs['mps']) and len(g)==8 and all(mem<=32 and util==0 for i,mem,util in g) and obs['mooncake']==before[h]
            return dict(host=h,observed=obs,**({} if quiet else {'unresolved':'busy, changed store, or non-idle after cleanup; no intervention'}))
        except Exception as e: return dict(host=h,unresolved=repr(e))
    with cf.ThreadPoolExecutor(max_workers=10) as ex: reports.extend(ex.map(audit,ALL))
    with (d/'cleanup.jsonl').open('a') as f:
        for x in reports:
            f.write(json.dumps(dict(time=now(),**x))+'\n')
            if 'unresolved' in x: errors.append(x)
    need(not errors,f'UNRESOLVED (nothing unverified was stopped): {errors}')

def control(r,m):
    d=RECORDS/r; need(os.environ.get('TMUX_PANE') and sp.check_output(['tmux','display-message','-pt',os.environ['TMUX_PANE'],'#{session_name}'],text=True).strip()==m['session'],'wrong tmux session')
    need(SELF==d/'controller.sh' and digest(SELF.read_bytes())==m['sha'][str(ROOT/'pd_dsv4_run/run_leash_idle_fit_ab_20261207.sh')],'snapshot mismatch')
    # One controller per hardware allocation; hold the flock until cleanup ends.
    hw=(RECORDS/'hardware.lock').open('a'); armps={}; prepared=False; rc=1; reason='not started'; results={}; own=local_primitives()
    def interrupted(n,f): raise InterruptedError(f'signal {n}')
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP): signal.signal(sig,interrupted)
    try:
        fcntl.flock(hw,fcntl.LOCK_EX|fcntl.LOCK_NB); need(ctypes.CDLL(None).prctl(36,1,0,0,0)==0,'controller subreaper unavailable')
        check_local_ports()
        with socket.socket() as sock: sock.bind((HOSTS['A'][2],0))  # Local ledger branch in the historical runner.
        need(not (d/'stop-requested').exists(),'stop requested')
        for p,name in [(RUNNER,'runner.py'),(PROXY,'proxy.py')]: need(digest((d/name).read_bytes())==m['sha'][str(p)],f'changed snapshot: {name}')
        with cf.ThreadPoolExecutor(max_workers=10) as ex: probes=list(ex.map(lambda h:probe_host(r,m,h),ALL))
        (d/'preflight.json').write_text(json.dumps(probes,indent=2)); need(all(p['tree_sha']==probes[0]['tree_sha'] for p in probes),'code differs between hosts')
        # Output trees are host-local in this installation. A shared filesystem
        # collision or a competing reservation aborts without deleting anything.
        prepared=True
        jobs=[(s,i,h) for s in 'AB' for i,h in enumerate(sidehosts(s))]
        def prepare(job):
            s,i,h=job; pair=('g1','g2','h1')[i//2]
            return rpc(r,m,s,h,'prepare',output=str(owned_dir(r,s)),pair='pair_'+pair)
        with cf.ThreadPoolExecutor(max_workers=12) as ex: list(ex.map(prepare,jobs))
        need((Path(tmp(r,'A'))/'owner').read_text()==m['tokens']['A'],'controller and A/g2 have different local ledger mounts')
        owned_dir(r,'B').mkdir(mode=0o700)  # Controller is not part of B.
        need(not (d/'stop-requested').exists(),'stop requested')
        check_local_ports(); (d/'controller.pid').write_text(str(os.getpid())); print(f'{now()} ten hosts passed; starting both runners',flush=True)
        for s in 'AB':
            with (d/(s+'.log')).open('x') as f:
                armps[s]=sp.Popen(cmd('_arm',r,s),stdout=f,stderr=sp.STDOUT,stdin=sp.DEVNULL,start_new_session=True)
        until=time.monotonic()+4*3600
        while not all((d/('done-'+s)).exists() for s in 'AB'):
            need(not (d/'stop-requested').exists(),'stop requested')
            need(time.monotonic()<until,'four-hour wall timeout')
            for s,p in armps.items(): need(p.poll() is None and not (d/('failed-'+s)).exists(),f'{s} exited early: {p.returncode}; see {s}.log')
            time.sleep(1)
        rc=0; reason='both clients and correctness gates finished'
    except BaseException as e: reason=repr(e); traceback.print_exc()
    finally:
        for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP): signal.signal(sig,signal.SIG_IGN)
        if armps:
            (d/'release').touch(exist_ok=True)
            if rc:
                # Cancel both runner parents before releasing detached services.
                for p in armps.values():
                    if p.poll() is None: p.terminate()
            for p in armps.values():
                try: p.wait(timeout=24)
                except sp.TimeoutExpired: p.kill(); p.wait()
            try: own['drain']()
            except Exception as e: rc=1; reason+=f'; local cleanup UNRESOLVED: {e}'
            if any(p.returncode for p in armps.values()): rc=1
        if prepared:
            try: close_remote(r,m)
            except Exception as e: rc=1; reason+=f'; {e}'
        if armps:
            results=review(r)
            if any(invalid_review(x) for x in results.values()): rc=1; reason+='; missing evidence, errors, cancellations or preemptions'
        end=dict(id=r,end=now(),rc=rc,reason=reason,runners={s:p.returncode for s,p in armps.items()},summaries=results)
        try: (d/'result.json').write_text(json.dumps(end,indent=2))
        finally: record(r,f'END | rc={rc} {reason}; runners={end["runners"]}; results={d}/result.json; cleanup={d}/cleanup.jsonl')
        print(json.dumps(end,indent=2),flush=True); hw.close()
    return rc

def valid(r): need(re.fullmatch(r'\d{8}T\d{6}_[0-9a-f]{16}',r),'run ID must be YYYYMMDDTHHMMSS_ plus 16 lowercase hex digits')

def selftest():
    r='20261207T000000_0123456789abcdef'; valid(r); compile(AGENT,'<remote>','exec'); local_primitives()
    need(set(sidehosts('A')) & set(sidehosts('B'))==set(HELPERS),'bad overlap')
    need(not set(ports('A',HELPERS[0])) & set(ports('B',HELPERS[0])),'shared helper port collision')
    for s in 'AB':
        a=args(r,s); need(all(f in a for f in ('--keep-mooncake','--leave-servers-up','--skip-cleanup-before','--also-run-20k-gate')),'missing guard')
        need(a.count('--helper-idle-fit')==int(s=='B'),'wrong flag')
    need(bench(r,'A')!=bench(r,'B') and tag(r,'A')!=tag(r,'B'),'ID collision')
    src=RUNNER.read_text()
    # Render every service command via the real generator, replacing ALL I/O.
    # This catches changes to path quoting, node ranks, device halves and MPS.
    for s in 'AB':
        work=tmp(r,s); run=owned_dir(r,s); module={'__name__':'offline_runner'}
        exec(contract(src,work),module); preset=module['CLUSTER_PRESETS'][s]; seen=set()
        def capture(h,c,**kw):
            pair=next(name for name,a,b in (*preset['pairs'],preset['helper']) if h in (a,b)); directory=run/('pair_'+pair)
            if c in (f'mkdir -p {directory}',f'mkdir -p -- {directory}'): return ''
            path,svc=split_launch(c,directory,work); need((h,path) not in seen and 'setsid' not in svc and '/tmp/ukv-mps-dp' not in svc,'unowned or duplicate launch'); seen.add((h,path))
            need(' --seed 42 ' in svc and ' > ' not in svc,'service command changed')
            if pair!='h1' and 'prefill' in path.name: need(work+'/mps' in svc and work+'/ukv_leash_' in svc,'shared local name left behind')
            return ''
        module.update(ssh=capture,port_open=lambda *a:False,time=SimpleNamespace(sleep=lambda _:None),log=lambda _:None)
        cfg=SimpleNamespace(**{k[2:].replace('-','_'):v for k,v in zip(COMMON,COMMON[1:]) if k.startswith('--') and not v.startswith('--')})
        cfg.staging_max_decode_rows=int(cfg.staging_max_decode_rows); cfg.helper_idle_fit=s=='B'
        for name,a,b in preset['pairs']: module['launch_lender_pair'](name,a,b,sidehosts(s),str(run),'config','c'+s,cfg)
        module['launch_standalone_free_p'](*preset['helper'],sidehosts(s),str(run),'config',preset['helper_gpu_offset'],preset['helper_port_offset'],preset['helper_numa'],'c'+s,cfg,tuple('abcd'))
        need(len(seen)==28,f'incomplete command matrix: {s} {len(seen)}')
    try: contract(src.replace('def _common_env(', 'def _common_env( '),tmp(r,'A'))
    except RuntimeError: pass
    else: raise RuntimeError('changed launcher accepted')
    # Exercise the exact embedded remote program in a temporary local directory.
    # No SSH, GPU, tmux, daemon, kill, or hardware command is issued in this test.
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        work=Path(t)/'private'; work.mkdir(mode=0o700); (work/'owner').write_text('mine'); (work/'launch-lock').touch()
        def simulate(op,token='mine',**kw):
            spec=dict(op=op,work=str(work),token=token,host='offline',**kw)
            return sp.run([str(ROOT/'.venv/bin/python'),'-IB','-c',AGENT,json.dumps(spec)],input='',capture_output=True,text=True,timeout=5)
        foreign=simulate('close','other'); need(foreign.returncode and not (work/'closed').exists(),'foreign journal was accepted')
        noauth=simulate('serve',name='mps0'); need(noauth.returncode and not (work/'mps0.start').exists(),'unauthorized spawn was accepted')
        need(simulate('close').returncode==0 and (work/'closed').exists(),'empty owned journal did not close')
        missing=dict(pid=999999999,birth=123,token='mine'); (work/'mps0.start').write_text(json.dumps(missing)); unresolved=simulate('close')
        need(unresolved.returncode and 'UNRESOLVED' in unresolved.stderr,'missing supervisor reported clean')
        archived=OUT/'ab_p32_rootA_fastcp_guard55'; pair=Path(t)/'pair_h1'; pair.mkdir(); ids=[]
        # Local archive contains the lender (same layout). Adapt only the API role
        # and API port in a private fixture; this is not a hardware measurement.
        for rank in range(4):
            path=pair/f'prefill_dp{rank}_pp0.log'; raw=(archived/'pair_g2'/path.name).read_text(); ids.append(re.search(r"engine_id='([0-9a-f-]{36})'",raw)[1]); path.write_text(raw.replace("kv_role='kv_both',","kv_role='kv_producer',").replace(f"'port': {8100+rank},",f"'port': {8300+rank},"))
            st=path.stat(); (work/(path.stem+'.start')).write_text(json.dumps({'token':'mine'})); (work/(path.stem+'.log-id')).write_text(json.dumps([str(path),st.st_dev,st.st_ino]))
        def fit_read(host,command,**kw):
            need(host==HELPERS[0] and kw['check'],'unexpected fit owner'); reply=simulate('fitlog',**fit_query(command,pair)); reply.check_returncode(); return reply.stdout
        from unittest.mock import patch
        import runpy
        module.update(ssh=fit_read,uuid=SimpleNamespace(uuid4=iter(ids).__next__)); measure=module['measure_helper_fit_pool']; proxy=runpy.run_path(str(PROXY))
        for side in 'AB':
            argv=capture_front(module,pair.parent,side); saved=json.loads((pair.parent/'status.json').read_text())
            with patch.object(sys,'argv',argv[1:]): parsed=proxy['parse_args']()
            need(parsed.helper_idle_fit is (side=='B') and parsed.helper_fit_min_pool_blocks==(saved['helper_fit_min_pool_blocks'] if side=='B' else 0),'wrong policy at proxy')
            if side=='B': need(parsed.helper_fit_min_pool_blocks>0 and len(saved['helper_fit_blocks_by_dp_pp'])==4,'no verified capacity')
        path.write_text(path.read_text().replace(module['HELPER_CONNECTOR_MARKER'],'unrelated: '))
        try: measure(HELPERS[0],pair.parent,200,tuple(ids))
        except RuntimeError as e: need('record(s), found 0' in str(e),'wrong missing-marker rejection')
        else: raise RuntimeError('missing connector identity was accepted')
        # Overlay only the missing counter in a private replay; all phase clocks,
        # GPU counters and request outcomes still come from the real archive.
        replay=Path(t)/archived.name; replay.mkdir(); (replay/'status.json').symlink_to(archived/'status.json'); (replay/'perf_out').symlink_to(archived/'perf_out')
        ts=dt.datetime.fromisoformat(json.loads((archived/'perf_out/aiperf/profile_export_aiperf.json').read_text())['start_time']).replace(tzinfo=TZ).timestamp()
        with (replay/'metrics_timeline.jsonl').open('x') as f:
            for x in rows(archived/'metrics_timeline.jsonl'):
                x['proxy']['helper_idle_fit_grants']=5+int(x['wall']>=ts+300)+2*int(x['wall']>=ts+700); f.write(json.dumps(x)+'\n')
        got=review_files(replay); need((got['cumulative_helper_idle_fit_grants'],got['profiling_sampled_helper_idle_fit_grants'])==(8,1),'mixed cumulative and formal grants')
    for name,expected in [('ab_p32_rootA_fastcp_guard55',(164,35,0)),('probe_x75v2_ftg_p24',(100,26,1))]:
        got=review_files(OUT/name); need(tuple(got[k] for k in ('requests','warmup_requests_excluded','errors'))==expected and got['cumulative_helper_idle_fit_grants'] is None and 'incomplete' in got,'archive review mismatch')
        if name.endswith('guard55'): need(got['active_samples']==53 and abs(got['active_gen_tokens_per_s']-573.7276)<.001 and got['cumulative_prefill_preemptions']==got['cumulative_decode_preemptions']==0 and abs(got['ttft_median_s']-23.55936)<.0001,'wrong steady window or counters')
        print(json.dumps(got))
    print('PASS: real runner, four fit logs, missing-marker rejection, safe teardown checks and two historical exports; no hardware contacted.')

def main():
    a=sys.argv[2:]; mode=a[0] if a else 'help'
    if mode in ('help','--help','-h'):
        print('Offline: selftest | check | plan | review-archive RUN_DIRECTORY. Authorized launch: start [RUN_ID]. Use LEASH_KNOWN_HOSTS for a trusted OpenSSH host key file. Control: stop RUN_ID | review RUN_ID | recover RUN_ID (after controller exits). Results: '+str(RECORDS)); return 0
    if mode in ('selftest','check','plan'):
        need(len(a)==1,'unexpected arguments')
        if mode=='selftest': selftest()
        elif mode=='check': local_check(); print('PASS: local runner/proxy/client contracts (no hardware checked).')
        else:
            for s in 'AB': print(s,shlex.join([str(RUNNER),*args('EXAMPLE_ONLY',s)]))
        return 0
    if mode=='review-archive':
        need(len(a)==2,'usage: review-archive RUN_DIRECTORY'); out=review_files(Path(a[1]).resolve(strict=True)); print(json.dumps(out,indent=2)); return int(invalid_review(out))
    if mode=='start':
        need(len(a)<=2,'unexpected arguments'); r=a[1] if len(a)==2 else dt.datetime.now(TZ).strftime('%Y%m%dT%H%M%S_')+secrets.token_hex(8)
        valid(r); start(r); return 0
    need(mode in ('stop','review','recover','_control','_arm') and len(a)==(3 if mode=='_arm' else 2),'unknown command/argument count')
    r=a[1]; valid(r); m=load(r); d=RECORDS/r; need(m['id']==r,'manifest mismatch')
    if mode=='stop': (d/'stop-requested').touch(exist_ok=True); return 0
    if mode=='review': return int(any(invalid_review(x) for x in review(r).values()))
    if mode=='recover':
        with (RECORDS/'hardware.lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB); need((d/'preflight.json').exists(),'no remote launch authorized')
            try: close_remote(r,m)
            except Exception as e:
                record(r,f'RECOVERY | UNRESOLVED: {e}; see {d}/cleanup.jsonl'); raise
            record(r,f'RECOVERY | verified remote journals; see {d}/cleanup.jsonl; local leftovers require inspection'); return 0
    if mode=='_control': return control(r,m)
    s=a[2]; need(s in ('A','B') and SELF==d/'controller.sh' and os.environ.get('TMUX_PANE') and not (d/'release').exists(),'internal invocation denied'); arm(r,s,m); return 0

if __name__=='__main__':
    try: sys.exit(main())
    except Exception as e: print(f'STOP: {e}',file=sys.stderr,flush=True); sys.exit(1)
PYTHON
