import gzip, json, sys, collections
ev=[e for e in json.load(gzip.open(sys.argv[1]))["traceEvents"] if e.get("ph")=="X"]
steps=[e for e in ev if e["name"].startswith("ProfilerStep#")]
tid=max({e["tid"] for e in steps},key=lambda t:sum(s["dur"] for s in steps if s["tid"]==t))
steps=sorted((s for s in steps if s["tid"]==tid),key=lambda e:e["ts"])
py=[e for e in ev if e["tid"]==tid and e.get("cat")=="python_function"]
gpu=sorted((e for e in ev if e.get("cat") in("kernel","gpu_memcpy","gpu_memset")),key=lambda e:e["ts"])
WAIT=("ukv_wait_completion","cross_device_reduce")
def union(iv,a,b):
    iv=sorted((max(x,a),min(y,b)) for x,y in iv if min(y,b)>max(x,a))
    tot=0;cur=a
    for x,y in iv:
        if y>cur: tot+=y-max(x,cur);cur=y
    return tot
for st in steps:
    t0,t1=st["ts"],st["ts"]+st["dur"]
    fw=[e for e in py if ": _model_forward" in e["name"] and t0<=e["ts"]<=t1]
    fa=fw[0]["ts"] if fw else t1
    nf=sum(1 for e in py if t0<=e["ts"]<t1)
    npre=sum(1 for e in py if t0<=e["ts"]<fa)
    allk=[(g["ts"],g["ts"]+g["dur"]) for g in gpu]
    real=[(g["ts"],g["ts"]+g["dur"]) for g in gpu if not any(w in g["name"] for w in WAIT)]
    waitk=[(g["ts"],g["ts"]+g["dur"]) for g in gpu if "ukv_wait_completion" in g["name"]]
    red=[(g["ts"],g["ts"]+g["dur"]) for g in gpu if "cross_device_reduce" in g["name"]]
    # when does previous step's GPU work end: first idle gap start after t0
    busy=union(allk,t0,t1); r=union(real,t0,t1)
    # gpu work before fwd_at
    pre_busy=union(allk,t0,fa)
    print(f"{st['name']}: len={st['dur']/1e3:.2f} fwd_at={(fa-t0)/1e3:.2f} frames={nf} pre_fwd_frames={npre} "
          f"gpu_busy={busy/1e3:.2f} real_compute={r/1e3:.2f} waitkern={union(waitk,t0,t1)/1e3:.2f} reduce={union(red,t0,t1)/1e3:.2f} idle={(st['dur']-busy)/1e3:.2f} "
          f"gpu_busy_before_fwd={pre_busy/1e3:.2f} idle_before_fwd={(fa-t0-pre_busy)/1e3:.2f}")
