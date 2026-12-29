import json, sys
for path in sys.argv[1:]:
    rows = open(path).read().splitlines()
    last = json.loads(rows[-1])["prefill"]
    out = {}
    for k, v in last.items():
        if not k.startswith("vllm:mooncake_store_operation_"):
            continue
        name = k.split("{")[0].replace("vllm:mooncake_store_operation_", "")
        labels = dict(p.split("=", 1) for p in k.split("{")[1].rstrip("}").split(","))
        op = labels.get("operation", "").strip('"'); st = labels.get("status", "").strip('"')
        if name in ("total", "failed_keys_total", "keys_total", "time_seconds_sum"):
            out[(op, st, name)] = out.get((op, st, name), 0) + v
    print("==", path.split("/p64")[0])
    for (op, st, name), v in sorted(out.items()):
        if op in ("load_get", "lookup_exists", "load_batch_get", "put", "store_put") or "fail" in name or st != "ok":
            print(f"  {op:16s} {st:6s} {name:18s} {v:.3f}" if v < 100 else f"  {op:16s} {st:6s} {name:18s} {v:.0f}")
