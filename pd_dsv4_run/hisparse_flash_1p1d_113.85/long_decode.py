"""One ~57K-token needle prompt with a long forced decode (crosses HiSparse's
2000-step metrics sampling interval)."""
import json, sys, time, urllib.request
from transformers import AutoTokenizer

base, model, n_out = sys.argv[1], sys.argv[2], int(sys.argv[3])
tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
filler = ("The maintenance crew inspected the cooling pumps on schedule and "
          "logged routine readings for the pressure and flow sensors in the west wing. ")
needle = ("One unusual detail was recorded only once in the logbook: the backup "
          "access code for the observatory is CRIMSON-4471.")
n = 56700 // len(tok.encode(filler))
fill = filler * n
pos = len(fill) * 55 // 100
prompt = (fill[:pos] + " " + needle + " " + fill[pos:] + "\n\nFirst state the backup "
          "access code for the observatory, then write a long, detailed essay about "
          "maintenance logbooks.")
req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps({
    "model": model, "messages": [{"role": "user", "content": prompt}],
    "max_tokens": n_out, "temperature": 0, "ignore_eos": True}).encode(),
    headers={"Content-Type": "application/json"})
t0 = time.time()
with urllib.request.urlopen(req, timeout=7200) as r:
    body = json.loads(r.read())
msg = body["choices"][0]["message"]
text = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
u = body["usage"]
print(f"{time.time() - t0:.1f}s in={u['prompt_tokens']} out={u['completion_tokens']} "
      f"needle_hit={'CRIMSON-4471' in text}")
print("head:", repr(text[:240]))
print("tail:", repr(text[-160:]))
