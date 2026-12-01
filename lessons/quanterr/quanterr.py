# Where quantization error comes from (lesson 5.30): bytes by part, a rounding grid, one outlier, groups, file sizes and the decode floor.
# Standard library only. The weights are made up (Park-Miller random numbers, the same as the page's); nothing is measured on a GPU.
d, ffn, heads, kv, hd, layers, V = 4096, 12288, 32, 8, 128, 36, 151936         # Qwen3-8B config.json
mats = [(d, heads * hd), (d, kv * hd), (d, kv * hd), (heads * hd, d), (d, ffn), (d, ffn), (ffn, d)]   # (inputs, outputs): q k v o gate up down
linear = layers * sum(i * o for i, o in mats)
embed = head = V * d
norms = layers * (2 * d + 2 * hd) + d
rest = embed + head + norms
total = linear + rest
print(f"weights: {linear:,} in the matrices + {embed:,} embedding + {head:,} lm_head + {norms:,} norms = {total:,}")
print(f"BF16 keeps {rest:,} of them ({rest / total:.1%}) at 16 bits in any usual 4-bit recipe")

# 1. A grid: the Hugging Face example, a range of -1.8 to 2.4 in 8 bits, then the value 0.5.
lo, hi, qmin, qmax, x = -1.8, 2.4, -128, 127, 0.5
S = (hi - lo) / (qmax - qmin); Z = qmin - round(lo / S); q = round(x / S + Z); back = S * (q - Z)
print(f"grid: S = {S:.4f}, Z = {Z}; {x} -> {q} -> {back:.3f}, error {abs(x - back):.3f}")

# 2. Made-up weights: twelve uniform draws minus six, times sigma. One of them can be made large.
n, sigma, at, big, seed = 1024, 0.02, 100, 0.5, 530
def made_up():
    r, w = seed, []
    for _ in range(n):
        s = 0.0
        for _ in range(12):
            r = r * 48271 % 2147483647
            s += r / 2147483647
        w.append((s - 6) * sigma)
    return w
def round_list(lst, lo_code=-8, hi_code=7):      # symmetric: scale = absmax / ((qmax - qmin) / 2); codes clamped; round half to even
    am = 0.0
    for v in lst: am = max(am, abs(v))
    s = am / ((hi_code - lo_code) / 2)
    codes = [min(hi_code, max(lo_code, round(v / s))) for v in lst]
    return s, codes, [c * s for c in codes]
def by_groups(w, g):
    y, scales = [], []
    for i in range(0, len(w), g):
        s, _, ys = round_list(w[i:i + g]); y += ys; scales.append(s)
    return y, scales
def measure(w, y, idx):
    ss, zeros = 0.0, 0
    for i in idx:
        ss += (w[i] - y[i]) ** 2
        if y[i] == 0 and w[i] != 0: zeros += 1
    return (ss / len(idx)) ** 0.5, zeros, len(idx)
clean = made_up(); outlier = clean[:]; outlier[at] = big
others = [i for i in range(n) if i != at]
for name, w in (('no outlier', clean), ('one outlier', outlier)):
    for g in (1024, 128, 32):
        y, sc = by_groups(w, g); rms, zeros, cnt = measure(w, y, others)
        print(f"{name}, groups of {g}: first scale {sc[0]:.5f}, rms {rms:.5f}, {zeros} of {cnt} other weights round to zero ({zeros / cnt:.1%})")
for g in (128, 32):                                # inside and outside the group that holds the outlier
    y, _ = by_groups(outlier, g); start = at // g * g
    inn = [i for i in range(start, start + g) if i != at]; out = [i for i in range(n) if i < start or i >= start + g]
    r1, z1, c1 = measure(outlier, y, inn); r2, z2, c2 = measure(outlier, y, out)
    print(f"groups of {g}: the other {c1} weights in its group: {z1} zeros ({z1 / c1:.1%}), rms {r1:.5f}; the other {c2} elsewhere: {z2} zeros ({z2 / c2:.1%}), rms {r2:.5f}")
s8, _, y8 = round_list(outlier, -128, 127); r8, _, _ = measure(outlier, y8, others)
print(f"INT8 per tensor with the outlier: scale {s8:.5f}, rms {r8:.5f} ({r8 / sigma:.1%} of sigma)")
mo = 0.0
for i in others: mo = max(mo, abs(outlier[i]))
print(f"effective levels: 2^4 x {mo:.4f} / {big} = {2 ** 4 * mo / big:.2f} of 16")

# 3. Eight weights by hand.
hand = [0.02, -0.03, 0.01, 0.0, 0.04, -0.01, 0.03, 0.60]
for g in (8, 4, 2):
    codes = []
    for i in range(0, 8, g): codes += round_list(hand[i:i + g])[1]
    small = [i for i in range(7) if hand[i] != 0]
    print(f"hand example, groups of {g}: {sum(1 for i in small if codes[i] == 0)} of {len(small)} small weights round to zero, codes {codes}")
top = 0.60; s = top / 7.5; up = min(7, round(top / s))
print(f"top weight {top}: scale {s:.2f}, code {up}, back {up * s:.2f}, error {top - up * s:.2f} = half a step ({s / 2:.2f})")

# 4. Two weights that always see the same input: the layer's answer, not each weight, is what counts.
w2, step = [0.29, 0.29], 0.2
near = [round(v / step) * step for v in w2]; alt = [0.2, 0.4]
def wt(qv): return sum((a - b) ** 2 for a, b in zip(w2, qv))
def out_err(qv): return abs(sum(w2) - sum(qv))
print(f"two weights: nearest {near} has weight error {wt(near):.4f}, output error {out_err(near):.2f}; {alt} has {wt(alt):.4f} and {out_err(alt):.2f}")

# 5. Sizes: quantized matrices plus one 16-bit scale per group, and the BF16 rest.
def size(bits, group, lm_head=False):
    scales = layers * sum((i // group if group else 1) * o * 2 for i, o in mats)
    b = linear * bits / 8 + scales + rest * 2
    if lm_head: b += head * bits / 8 + (d // group) * V * 2 - head * 2
    return b
bf16 = total * 2
for bits, group in ((8, None), (8, 128), (4, None), (4, 128), (4, 64), (4, 32)):
    b = size(bits, group)
    print(f"INT{bits} {'g' + str(group) if group else 'per row'}: {b / 1e9:.2f} GB, {bf16 / b:.2f}x smaller")
real = 3977460544 + 2126456480
est = linear * 4 / 8 + linear / 128 * 2 + linear / 128 * 4 / 8 + layers * sum(i for i, _ in mats) * 4 + rest * 2
print(f"real 4-bit file {real:,} bytes; our estimate {int(est):,}; difference {int(real - est):,} ({(real - est) / real:.4%})")

# 6. The floor for one step at a context of 850: (weights + the KV cache read + one token written) / 3.35 TB/s.
kv_tok, ctx = 2 * kv * hd * layers * 2, 600 + 500 // 2
def floor(b): return (b + (ctx + 1) * kv_tok) / 3.35e12
for name, b in (('BF16', bf16), ('INT8 g128', size(8, 128)), ('INT4 g128', size(4, 128)), ('real 4-bit file', real), ('INT4 g128 and lm_head', size(4, 128, True))):
    print(f"{name}: {b / 1e9:.2f} GB, floor {floor(b) * 1000:.2f} ms, {floor(bf16) / floor(b):.2f}x")
# The other reading of the floor: leave out the embedding table (vocabulary x hidden size x 2 bytes), which a decode step only looks up.
emb = embed * 2
rows = (('BF16', bf16), ('INT8 g128', size(8, 128)), ('INT4 g128', size(4, 128)), ('real 4-bit file', real), ('INT4 g128 and lm_head', size(4, 128, True)))
for name, b in rows:
    print(f"{name} without the embedding table: {(b - emb) / 1e9:.2f} GB, floor {floor(b - emb) * 1000:.2f} ms, {floor(bf16 - emb) / floor(b - emb):.2f}x")
