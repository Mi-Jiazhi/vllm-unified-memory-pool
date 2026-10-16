"""Merge per-layer npz files of one rank into a single trace npz.

usage: assemble.py RUN_DIR/topk/rank4 OUT.npz
Arrays: topk [request, step, layer, 512] int32 (compressed-token index within
the request, -1 = padding); remote [request, step, layer, 512] bool (the
token's page was not resident, i.e. a real miss); layer_ids; request_ids;
prompt_len [request]; seq_len [request, step]; row [request, step] (row in the
decode batch); batch_size [request, step]; compress_ratio.
"""
import glob, re, sys
import numpy as np

files = {int(re.search(r"layers\.(\d+)\.", p).group(1)): p
         for p in glob.glob(sys.argv[1] + "/*.npz")}
ids = sorted(files)
first = np.load(files[ids[0]])
topk = np.stack([np.load(files[i])["topk"] for i in ids], axis=2)
remote = np.stack([np.load(files[i])["remote"] for i in ids], axis=2)
for i in ids:
    assert (np.load(files[i])["request_ids"] == first["request_ids"]).all()
np.savez_compressed(
    sys.argv[2], topk=topk, remote=remote, layer_ids=np.array(ids),
    request_ids=first["request_ids"], prompt_len=first["prompt_len"],
    seq_len=first["seq_len"], row=first["row"], batch_size=first["batch_size"],
    compress_ratio=first["compress_ratio"])
print("topk", topk.shape, "remote", remote.shape)
