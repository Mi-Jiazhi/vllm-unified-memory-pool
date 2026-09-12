"""Where does the L-proportional residual come from?

Hypothesis: CSA pages are not uniformly 40% resident. Only the *prompt*'s
pages go through the fetched selection (r=0.4). Pages for *generated* tokens
are written locally as decode proceeds, so they are necessarily resident at
100%. Lumping both into "0.4 * L/64" leaves a residual that grows with the
generated count, which I previously mis-attributed to sliding-window blocks.

Model under test:
    blocks = ceil(L/256)                    # full attention, L = prompt+gen
           + 0.4 * ceil(prompt/64)          # CSA, fetched selection
           + ceil(gen/64)                   # CSA, locally written -> resident
           + W                              # sliding window, bounded
"""

import math

SU = 216000
NB_32K, NB_64K16, NB_LIVE = 210942, 176339, 231899


def solve_W(prompt, gen, measured_blocks):
    L = prompt + gen
    g0 = math.ceil(L / 256)
    csa_prompt = round(0.4 * math.ceil(prompt / 64))
    csa_gen = math.ceil(gen / 64)
    return L, g0, csa_prompt, csa_gen, measured_blocks - g0 - csa_prompt - csa_gen


print("=== solve for the window term W on three independent measurements ===")
print(f"{'case':>16} {'L':>7} {'g0':>5} {'CSA_p':>6} {'CSA_g':>6} {'W':>6}")

# 1) p4gate 32k: prompt 32788, max_tokens=32, gauge 0.0021 at running=1
m1 = 0.0021 * NB_32K / 1
r1 = solve_W(32788, 30, m1)
print(f"{'32k bs=1':>16} {r1[0]:>7} {r1[1]:>5} {r1[2]:>6} {r1[3]:>6} {r1[4]:>6.0f}")

# 2) probe64k: prompt 65536, gen 16384 (ran to completion), 0.1002 at running=16
m2 = 0.1002 * NB_64K16 / 16
r2 = solve_W(65536, 16384, m2)
print(f"{'64k+16k bs=16':>16} {r2[0]:>7} {r2[1]:>5} {r2[2]:>6} {r2[3]:>6} {r2[4]:>6.0f}")

# 3) live sample mid-run: prompt ~65657, gen unknown -> solve for gen with W from above
W = (r1[4] + r2[4]) / 2
m3 = 0.37977 * NB_LIVE / 91
prompt3 = 65657
# m3 = (p+g)/256 + 0.4*p/64 + g/64 + W  ->  solve g
g3 = (m3 - prompt3 / 256 - 0.4 * prompt3 / 64 - W) / (1 / 256 + 1 / 64)
print(f"{'64k+49k live':>16} {'?':>7} -> implied generated tokens = {g3:,.0f}")
print()
print(f"W (sliding window, should be L-independent): {r1[4]:.0f} and {r2[4]:.0f}"
      f"  -> mean {W:.0f} blocks = {W*SU/2**20:.0f} MiB")
print()

print("=== per-token cost, split by prompt vs generated ===")
SB = 1039680
b_tok = SB / 256
u_prompt_tok = SU / 256 + 0.4 * SU / 64
u_gen_tok = SU / 256 + SU / 64
print(f"  baseline  any token   : {b_tok:8.1f} B")
print(f"  unified   prompt token: {u_prompt_tok:8.1f} B   ratio {u_prompt_tok/b_tok:.3f}")
print(f"  unified   gen    token: {u_gen_tok:8.1f} B   ratio {u_gen_tok/b_tok:.3f}  <-- worse than baseline")
print()

print("=== ratio vs generation share (prompt 65536) ===")
print(f"{'gen tokens':>11} {'baseline MiB':>13} {'unified MiB':>12} {'ratio':>7}")
for gen in (32, 4096, 16384, 32768, 49152, 98304):
    p = 65536
    L = p + gen
    b = (L / 256 + 26) * SB
    u = (L / 256 + 0.4 * p / 64 + gen / 64 + W) * SU
    print(f"{gen:>11} {b/2**20:>13.1f} {u/2**20:>12.1f} {u/b:>7.3f}")
