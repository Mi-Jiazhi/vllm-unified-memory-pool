"""64k capacity-wall comparison, baseline vs unified.

Both arms: 65536-token LongBench context, thinking mode, 49152 generated
tokens, max_model_len 116736, gpu-memory-utilization 0.88.

Reads live /metrics samples (running + usage + preemptions taken at the same
instant), which is the only unambiguous way to get per-request footprint --
bench's peak_kv_usage / peak_running are peaks from different moments.
"""

SB, SU = 1039680, 216000
NB_B, NB_U = 48698, 231899          # measured pool sizes (blocks)

# (running, usage) live samples
B = [(113, 0.7647), (127, 0.8675), (142, 0.9773)]
U = [(56, 0.20123), (72, 0.26039), (88, 0.31930), (91, 0.37977)]

print(f"pool  baseline {NB_B*SB/2**30:6.2f} GiB   unified {NB_U*SU/2**30:6.2f} GiB")
print()


def per_req(samples, nb):
    return [(r, u, u * nb / r) for r, u in samples]


print("=== baseline (stride 1,039,680) ===")
for r, u, f in per_req(B, NB_B):
    print(f"  running={r:3d} usage={u:.4f} -> {f:7.1f} blk = {f*SB/2**20:6.1f} MiB")
fb = per_req(B, NB_B)[-1][2]

print("=== unified (stride 216,000) ===")
for r, u, f in per_req(U, NB_U):
    print(f"  running={r:3d} usage={u:.4f} -> {f:7.1f} blk = {f*SU/2**20:6.1f} MiB")
fu = per_req(U, NB_U)[-1][2]
print()

# The two arms' last samples sit at different generation stages, so back out
# the effective sequence length from the composition model and renormalise.
#   baseline blocks = L/256 + 27
#   unified  blocks = L/256 + 0.4*L/64 + 108*(L/32788)
CB = 1 / 256
CU = 1 / 256 + 0.4 / 64 + 108 / 32788
Lb = (fb - 27) / CB
Lu = fu / CU
print(f"effective sequence length: baseline {Lb:,.0f}  unified {Lu:,.0f}")

fu_at_Lb = Lb * CU
print(f"unified renormalised to L={Lb:,.0f}: {fu_at_Lb:.1f} blk = "
      f"{fu_at_Lb*SU/2**20:.1f} MiB")
print()
print(f"ratio at matched L = {fu_at_Lb*SU/(fb*SB):.3f}")
print(f"asymptotic ratio (L -> inf) = {CU*SU/(CB*SB):.3f}")
print()
print("=== walls ===")
print(f"  baseline: {NB_B/fb:6.0f} concurrent   MEASURED 142 (usage 97.7%, 131 preemptions)")
print(f"  unified : {NB_U/fu_at_Lb:6.0f} concurrent   NOT REACHED (inflight saturates at 91)")
print(f"  capacity gain = {(NB_U/fu_at_Lb)/(NB_B/fb):.2f}x")
