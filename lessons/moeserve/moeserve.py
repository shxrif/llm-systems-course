# Serving MoE (lesson 5.42): model sizes, where experts live, the layout table, experts touched, all-to-all bytes, one-node floors,
# DeepSeek-V3 bytes, the InfiniBand floor and a noise-only load balance run. Standard library only. Nothing here ran on a GPU.
from math import floor

BW, NVL = 3.35e12, 450e9                          # H100 memory speed; NVLink each way (lesson 5.38)
UTIL, CARD, CTX = 0.92, 80e9, 850                 # vLLM's 0.92 share of an 80 GB card; the chat length of lessons 5.38 to 5.40
M = {                                             # from each model's config.json (the page's math.js asserts these are the same)
    "Qwen3-235B-A22B": dict(kind="gqa", L=94, H=4096, nh=64, kv=4, hd=128, E=128, k=8, I=1536, V=151936, b=2),
    "Qwen3-30B-A3B": dict(kind="gqa", L=48, H=2048, nh=32, kv=4, hd=128, E=128, k=8, I=768, V=151936, b=2),
    "DeepSeek-V3": dict(kind="mla", L=61, dense=3, H=7168, nh=128, E=256, shared=1, k=8, I=2048, DI=18432, ql=1536, kl=512, nope=128, rope=64, vd=128, V=129280, b=1),
}

def sizes(m):
    H = m["H"]
    if m["kind"] == "mla":
        attn = H * m["ql"] + m["ql"] * m["nh"] * (m["nope"] + m["rope"]) + H * (m["kl"] + m["rope"]) + m["kl"] * m["nh"] * (m["nope"] + m["vd"]) + m["nh"] * m["vd"] * H + m["ql"] + m["kl"] + 2 * H
    else:
        attn = H * m["nh"] * m["hd"] + 2 * H * m["kv"] * m["hd"] + m["nh"] * m["hd"] * H + 2 * m["hd"] + 2 * H
    expert, dl, sh = 3 * H * m["I"], m.get("dense", 0), m.get("shared", 0)
    moe = m["L"] - dl
    router = H * m["E"] + (m["E"] if m["kind"] == "mla" else 0)
    dense = dl * 3 * H * m.get("DI", 0)
    emb = m["V"] * H * 2 + H
    total = m["L"] * attn + dense + moe * ((m["E"] + sh) * expert + router) + emb
    active = m["L"] * attn + dense + moe * ((m["k"] + sh) * expert + router) + emb
    kvtok = m["L"] * (m["kl"] + m["rope"]) * 2 if m["kind"] == "mla" else m["L"] * m["kv"] * m["hd"] * 2 * 2
    return dict(attn=attn, expert=expert, moe=moe, router=router, dense=dense, total=total, active=active, kvtok=kvtok, slot=expert * m["b"] * moe)

for name, m in M.items():
    s = sizes(m)
    print(f"{name}: {s['total']:,} parameters, {s['active']:,} used per token, {s['total'] * m['b'] / 1e9:.1f} GB stored")

q = M["Qwen3-235B-A22B"]; sq = sizes(q)
for ep in (2, 4, 8, 16):
    print(f"Qwen3-235B-A22B at EP {ep}: {q['E'] / ep:g} experts and {q['E'] / ep * sq['slot'] / 1e9:.1f} GB of experts per GPU")

for tp in (1, 2, 4, 8):
    dp = 8 // tp
    w = (q["L"] * sq["attn"] * 2 + 2 * q["V"] * q["H"] * 2) / tp + q["L"] * sq["router"] * 2 + q["L"] * q["E"] * sq["expert"] * 2 / 8
    pool = UTIL * CARD - w
    kvg = q["L"] * max(1, q["kv"] / tp) * q["hd"] * 2 * 2
    tokens = dp * pool / kvg
    print(f"TP {tp} x DP {dp}: weights {w / 1e9:.1f} GB per GPU, cache pool {pool / 1e9:.1f} GB, {round(tokens):,} tokens, {round(tokens / CTX):,} chats of {CTX}")

def touched(m, n): return 1 - (1 - m["k"] / m["E"]) ** n
for name in ("Qwen3-30B-A3B", "DeepSeek-V3"):
    for n in (1, 8, 32, 128):
        print(f"{name}: {n} tokens in a step touch {touched(M[name], n) * 100:.0f}% of the experts in a layer")

def a2a(m, disp):
    s = sizes(m)
    per = m["k"] * m["H"] * disp + m["k"] * m["H"] * 2
    return per, per * s["moe"], s["kvtok"]
for name, disp in (("Qwen3-30B-A3B", 2), ("Qwen3-235B-A22B", 2), ("DeepSeek-V3", 1)):
    per, step, kv = a2a(M[name], disp)
    print(f"{name}: {per:,} bytes per token per layer, {step / 1e6:.2f} MB per token per step, {step / kv:.0f}x the cache the token adds")

def distinct(E, R, k):                            # expected number of different ranks that k distinct experts land on
    per = E // R
    miss = 1.0
    for i in range(k): miss *= max(0, E - per - i) / (E - i)
    return R * (1 - miss)
for ep in (2, 4, 8, 16, 32):
    print(f"Qwen3-30B-A3B at EP {ep}: all-gather sends {ep} hidden vectors per token per layer, all-to-all {distinct(128, ep, 8):.2f}")

m = M["Qwen3-30B-A3B"]; s = sizes(m); R = 8
fixed = m["L"] * s["attn"] * 2 + 2 * m["V"] * m["H"] * 2 + m["L"] * s["router"] * 2
exp = m["E"] / R * s["expert"] * 2 * m["L"]
remote = distinct(m["E"], R, m["k"]) * (R - 1) / R
for b in (1, 32, 128, 512):
    read = (fixed + touched(m, b * R) * exp) / BW
    send = b * remote * m["H"] * 2 * 2 * m["L"]
    print(f"Qwen3-30B-A3B EP {R} x DP {R}, {b} tokens per rank: weights {read * 1e3:.2f} ms, all-to-all bandwidth {send / NVL * 1e3:.3f} ms")
calls = 2 * m["L"]
for us in (10, 30, 60):
    print(f"{calls} collectives at {us} us each = {calls * us * 1e-6 * 1e3:.2f} ms")

d = M["DeepSeek-V3"]; sd = sizes(d)
fixed = (d["L"] * sd["attn"] + sd["dense"] + 2 * d["V"] * d["H"]) / 4
print(f"DeepSeek-V3 decode unit: attention, dense layers and embedding {fixed / 1e9:.2f} GB per GPU at TP 4, one expert {sd['slot'] / 1e9:.2f} GB")
for ep, red in ((8, 0), (32, 32), (144, 32), (320, 64)):
    n = (d["E"] + red) / ep
    print(f"DeepSeek-V3 at EP {ep} with {red} redundant: {n:g} experts, {n * sd['slot'] / 1e9:.2f} GB per GPU")
per_step = 4 * d["H"] * (1 + 2) * sd["moe"]
for b in (16, 64, 128, 256):
    print(f"DeepSeek-V3, {b} tokens per GPU: {b * per_step / 50e9 * 1e3:.2f} ms over InfiniBand at 50 GB/s")

def balance(E, R, k, N, trials):                  # Park-Miller random numbers, the same as the page's
    x, tot, per, mark = 1234, 0.0, E // R, [0] * E
    for _ in range(trials):
        load = [0] * R
        for _ in range(N):
            got = []
            while len(got) < k:
                x = x * 48271 % 2147483647
                e = x % E
                if not mark[e]: mark[e] = 1; got.append(e)
            for e in got: mark[e] = 0; load[e // per] += 1
        tot += (sum(load) / R) / max(load)
    return tot / trials
for R_, N in ((32, 8), (32, 64), (32, 512), (32, 4096), (8, 64)):
    print(f"256 experts on {R_} ranks, {N} tokens, uniform routing: balancedness {balance(256, R_, 8, N, 40):.2f}")
