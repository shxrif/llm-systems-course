# Context parallelism for Qwen3-8B (lesson 6.10): activation memory per GPU, the traffic of the key and value tensors,
# and a toy that checks the ring and the zig-zag split give the same answer as plain causal attention. Standard library only.
import math

S, HID, HEADS, KV, HD, L = 131072, 4096, 32, 8, 128, 36     # one sequence of 128K tokens; Qwen3-8B config
N, CARD, PEAK, LINK = 8, 80e9, 1979e12 / 2, 100e9           # GPUs in the node, H100 SXM memory, dense BF16 peak, our round link figure
PARAMS = 16381470720 // 2                                   # Qwen3-8B: total_size of the safetensors index / 2 bytes (BF16)
states = PARAMS * 16 / N                                    # parameters stage of lesson 6.5: 16 bytes per parameter / 8 GPUs
gb = lambda b: f"{b / 1e9:.1f}"
print(f"Qwen3-8B, one sequence of {S:,} tokens, {L} layers, hidden {HID}, {HEADS} query heads, {KV} key-value heads of {HD}")
print(f"states per GPU with the parameters stage on {N} GPUs: {gb(states)} GB")
rows = []
for cp in [1, 2, 4, 8]:
    t = S // cp
    keep = L * 34 * t * HID                                  # lesson 3.4: 34 x s x h per layer, the score term left out (FlashAttention)
    full = L * 2 * t * HID + 34 * t * HID                    # one input per layer, plus one layer being redone
    rows.append((cp, t, keep, full))
    print(f"CP {cp}: {t:,} tokens per GPU, keep all {gb(keep)} GB, full recompute {gb(full)} GB, fits with full recompute: {'yes' if full + states <= CARD else 'no'}")
print(f"fewest GPUs for keep-all to fit: {math.ceil(rows[0][2] / (CARD - states))}")
DQ = HEADS * HD
attn = lambda s: 2 * s * s * DQ                              # causal forward, per layer
block = lambda c: 4 * c * c * DQ                             # one block against one earlier block
kv_tok, q_tok = 2 * KV * HD * 2, DQ * 2
g_t = lambda s, cp: (cp - 1) / cp * s * kv_tok / LINK
c_t = lambda s, cp: attn(s) / cp / PEAK
print(f"attention per layer, forward, causal: {attn(S) / 1e12:.1f} TFLOP, per GPU at CP {N}: {attn(S) / N / 1e12:.1f} TFLOP = {c_t(S, N) * 1000:.2f} ms at {PEAK / 1e12} TFLOP/s")
print(f"K and V per token per layer: {kv_tok} bytes, Q: {q_tok} bytes")
print(f"all-gather per layer at CP {N}: {(N - 1) / N * S * kv_tok / 1e6:.1f} MB = {g_t(S, N) * 1000:.2f} ms at {LINK / 1e9:.0f} GB/s, {g_t(S, N) / c_t(S, N) * 100:.0f}% of the attention time")
for s in [S // 4, S // 2, S]:
    print(f"{s:,} tokens: gather {g_t(s, N) * 1000:.2f} ms, attention {c_t(s, N) * 1000:.2f} ms, ratio {g_t(s, N) / c_t(s, N) * 100:.0f}%")
c = S // N
send, calc = c * kv_tok / LINK, block(c) / PEAK
print(f"ring step at CP {N}: block of {c:,} tokens, send {send * 1000:.2f} ms, compute {calc * 1000:.2f} ms, compute / send = {calc / send:.1f}×; break-even block {math.ceil(kv_tok * PEAK / (4 * DQ * LINK)):,} tokens")

# Toy: 16 tokens, 4 ranks, a head of two numbers, Park-Miller values.
s, cp, d = 16, 4, 2
x = 7
def nxt():
    global x
    x = x * 48271 % 2147483647
    return ((x % 9) - 4) / 4
mk = lambda: [[nxt() for _ in range(d)] for _ in range(s)]
q, k, v = mk(), mk(), mk()
dot = lambda a, b: sum(p * r for p, r in zip(a, b))
def plain_row(i):
    sc = [dot(q[i], k[j]) for j in range(i + 1)]
    mx = max(sc)
    e = [math.exp(a - mx) for a in sc]
    z = sum(e)
    return [sum(w / z * v[j][t] for j, w in enumerate(e)) for t in range(d)]
plain = [plain_row(i) for i in range(s)]
bl = s // cp
ring = [None] * s
skipped = steps = 0
for r in range(cp):
    m = [-math.inf] * bl
    l = [0.0] * bl
    o = [[0.0] * d for _ in range(bl)]
    for t in range(cp):
        j = (r - t) % cp
        steps += 1
        if j > r:
            skipped += 1
            continue
        for a in range(bl):
            qi = r * bl + a
            keys = [j * bl + b for b in range(bl) if j * bl + b <= qi]
            if not keys:
                continue
            sc = [dot(q[qi], k[kk]) for kk in keys]
            m_new = max([m[a]] + sc)
            f = math.exp(m[a] - m_new)
            e = [math.exp(a2 - m_new) for a2 in sc]
            l[a] = l[a] * f + sum(e)
            o[a] = [acc * f + sum(w * v[keys[n]][tt] for n, w in enumerate(e)) for tt, acc in enumerate(o[a])]
            m[a] = m_new
    for a in range(bl):
        ring[r * bl + a] = [t / l[a] for t in o[a]]
m2 = s // (2 * cp)
zig = [None] * s
zpairs = [0] * cp
for r in range(cp):
    for ch in (r, 2 * cp - 1 - r):
        for a in range(m2):
            i = ch * m2 + a
            zig[i] = plain_row(i)                            # this rank has every K and V after the all-gather
            zpairs[r] += i + 1
cpairs = [bl * (r * bl) + bl * (bl + 1) // 2 for r in range(cp)]
diff = lambda y: max(abs(a - plain[i][t]) for i, row in enumerate(y) for t, a in enumerate(row))
print(f"demo: {s} tokens, {cp} ranks; plain attention, first value of tokens 0..3: {' '.join(f'{r[0]:.4f}' for r in plain[:4])}")
print(f"ring matches plain: {'yes' if diff(ring) < 1e-12 else 'no'}, block steps skipped: {skipped} of {steps}")
print(f"zig-zag with all-gather matches plain: {'yes' if diff(zig) < 1e-12 else 'no'}")
print(f"pairs per rank, contiguous: {' '.join(map(str, cpairs))} (busiest / mean = {max(cpairs) / (sum(cpairs) / cp):.4f})")
print(f"pairs per rank, zig-zag: {' '.join(map(str, zpairs))} (busiest / mean = {max(zpairs) / (sum(zpairs) / cp):.4f})")
def contig(r):
    cc = S // N
    return cc * (r * cc) + cc * (cc + 1) // 2
def zigz(r):
    mm = S // (2 * N)
    ch = lambda j: mm * (j * mm) + mm * (mm + 1) // 2
    return ch(r) + ch(2 * N - 1 - r)
cv, zv = [contig(r) for r in range(N)], [zigz(r) for r in range(N)]
print(f"at {S:,} tokens on {N} ranks: contiguous busiest / mean = {max(cv) / (sum(cv) / N):.4f}, zig-zag = {max(zv) / (sum(zv) / N):.4f}")
