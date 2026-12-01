# FP8 and FP4 for serving (lesson 5.33): file bytes, floors, a roofline of one layer, and a four-bit rounding demo.
# Standard library only. Nothing is measured on a GPU; the weights in the demo are made up (Park-Miller random numbers, the same as the page's).
import math
d, ffn, heads, kv, hd, layers, V = 4096, 12288, 32, 8, 128, 36, 151936         # Qwen3-8B config.json
mats = [(d, heads * hd), (d, kv * hd), (d, kv * hd), (heads * hd, d), (d, ffn), (d, ffn), (ffn, d)]   # (inputs, outputs): q k v o gate up down
linear = layers * sum(i * o for i, o in mats)
norms = layers * (2 * d + 2 * hd) + d
rest = 2 * V * d + norms                          # embedding + lm_head + norms stay BF16
total = linear + rest
print(f"weights: {linear:,} in the matrices + {rest:,} BF16 rest = {total:,}")

# 1. The real FP8 file (Qwen/Qwen3-8B-FP8): FP8 weights, one BF16 scale per 128 x 128 block.
block, scale_bytes, headers = 128, 2, 77616       # headers: the two safetensors headers, read from the file
blocks = layers * sum(-(-o // block) * -(-i // block) for i, o in mats)
est = linear + blocks * scale_bytes + rest * 2 + headers
real_fp8 = 4953240624 + 4483388160                # the two files, bytes (Hub listing)
print(f"FP8 file: {linear:,} x 1 byte + {blocks:,} scale blocks x {scale_bytes} bytes + {rest * 2:,} BF16 bytes + {headers:,} header bytes = {est:,}; real {real_fp8:,}; difference {real_fp8 - est:,}")
bf16_file = 3996250744 + 3993160032 + 3959604768 + 3187841392 + 1244659840
print(f"FP8 bits per weight: {8 + blocks * scale_bytes * 8 / linear:.4f}; file {bf16_file / real_fp8:.2f}x smaller than BF16")

# 2. The floor of one decode step (lesson 5.25): weights + the context's KV read + one token's KV write, at the H100's bandwidth.
bw, ctx = 3.35e12, 600 + 500 // 2                 # bytes per second; context half-way through the answer
kv_tok = 2 * layers * kv * hd * 2                 # K and V, BF16
files = [('BF16', total * 2), ('FP8 file', real_fp8), ('AWQ file', 4853922024 + 1244659840), ('GPTQ file', 3977460544 + 2126456480),
         ('MXFP4 file', 4936386960 + 1244659840), ('NVFP4 file', 4987207472 + 1409856952)]
floor = lambda b: (b + (ctx + 1) * kv_tok) / bw
for name, b in files:
    print(f"{name}: {b / 1e9:.2f} GB, floor {floor(b) * 1000:.2f} ms, {floor(files[0][1]) / floor(b):.2f}x")

emb = V * d * 2                                   # the embedding table, BF16; a decode step only looks it up
nofl = lambda b: (b - emb + (ctx + 1) * kv_tok) / bw
print(f"floors without the embedding table ({emb / 1e9:.2f} GB): BF16 {nofl(files[0][1]) * 1000:.2f} ms, FP8 file {nofl(files[1][1]) * 1000:.2f} ms ({nofl(files[0][1]) / nofl(files[1][1]):.2f}x), AWQ file {nofl(files[2][1]) * 1000:.2f} ms ({nofl(files[0][1]) / nofl(files[2][1]):.2f}x)")

# 3. The whole model, one step: the larger of the memory time and the compute time (dense peaks = the page's "with sparsity" numbers halved).
peak = {'bf16': 1979e12 / 2, 'fp8': 3958e12 / 2}
core = linear + norms                             # parameters that multiply (no embedding, no lm_head)
def step(b, rate, tokens, reqs):
    mem = (b + reqs * ctx * kv_tok + tokens * kv_tok) / bw
    comp = 2 * tokens * core / peak[rate]
    return max(mem, comp), ('compute' if comp > mem else 'memory')
pick = [('BF16', files[0][1], 'bf16'), ('FP8 file', files[1][1], 'fp8'), ('AWQ file', files[2][1], 'bf16'), ('NVFP4 file', files[5][1], 'bf16')]
for B in (1, 32, 64, 128):
    base = step(pick[0][1], pick[0][2], B, B)[0]
    parts = [f"BF16 {base * 1000:.2f} ms"] + [f"{n} {step(b, r, B, B)[0] * 1000:.2f} ms ({base / step(b, r, B, B)[0]:.2f}x)" for n, b, r in pick[1:]]
    print(f"decode {B} chats: " + ", ".join(parts))
P = 2048                                          # a fresh prompt chunk: no earlier KV to read
base = step(pick[0][1], pick[0][2], P, 0)
parts = [f"BF16 {base[0] * 1000:.2f} ms ({base[1]})"] + [f"{n} {step(b, r, P, 0)[0] * 1000:.2f} ms ({base[0] / step(b, r, P, 0)[0]:.2f}x, {step(b, r, P, 0)[1]})" for n, b, r in pick[1:3]]
print(f"prefill {P} tokens: " + ", ".join(parts))
print(f"KV read per request {ctx * kv_tok / bw * 1e6:.1f} us; linear math per token {2 * core / peak['bf16'] * 1e6:.1f} us (BF16 rate), {2 * core / peak['fp8'] * 1e6:.1f} us (FP8 rate)")

# 4. The roofline of one layer, up_proj (4096 -> 12288), B tokens at once. Bytes per weight and per activation, and the rate each kernel runs at.
fp8_bytes = (8 + blocks * scale_bytes * 8 / linear) / 8
schemes = [('BF16 W16A16', 2.0, 2, 'bf16'), ('FP8 W8A8', fp8_bytes, 1, 'fp8'), ('FP8 W8A16', fp8_bytes, 2, 'bf16'), ('INT4 W4A16', (4 + 16 / 128) / 8, 2, 'bf16'), ('NVFP4 W4A16', (4 + 8 / 16) / 8, 2, 'bf16')]
def layer(B, w, a, rate):
    return max((d * ffn * w + B * (d + ffn) * a) / bw, 2 * B * d * ffn / peak[rate])
for B in (1, 64, 128, 256, 512):
    base = layer(B, *schemes[0][1:])
    print(f"layer B={B}: " + ", ".join(f"{n} {base / layer(B, w, a, r):.2f}x" for n, w, a, r in schemes[1:]))
print("crossover tokens: " + ", ".join(f"{n} {w * peak[r] / (2 * bw):.1f}" for n, w, a, r in schemes))
def wide(B):                                      # FP8 W8A8 if its output is written back at sixteen bits
    return layer(B, *schemes[0][1:]) / max((d * ffn * fp8_bytes + B * (d * 1 + ffn * 2)) / bw, 2 * B * d * ffn / peak['fp8'])
print("FP8 W8A8 with a sixteen-bit output: " + ", ".join(f"B={B} {wide(B):.2f}x" for B in (64, 128, 256)))
cross_act = d * ffn * 2 / bw / (2 * d * ffn / peak['bf16'] - (d + ffn) * 2 / bw)   # BF16, counting activation bytes too
print(f"crossover tokens, BF16 with activation bytes: {cross_act:.1f}")

# 5. Four-bit rounding of made-up weights (round to nearest). Park-Miller random numbers, as in the page.
n, seed, every, at, big = 8192, 533, 1000, 500, 20
x = seed
w = []
for i in range(n):
    s = 0.0
    for _ in range(12):
        x = x * 48271 % 2147483647
        s += x / 2147483647
    w.append(s - 6)
w_big = [v * big if i % every == at else v for i, v in enumerate(w)]
grid = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]   # E2M1: 1 sign, 2 exponent, 1 mantissa bit
def exp2floor(v):
    e = math.floor(math.log2(v))
    while 2.0 ** e > v: e -= 1
    while 2.0 ** (e + 1) <= v: e += 1
    return e
def to_grid(v):                                   # nearest grid point; a tie goes to the smaller value
    a = abs(v); best = grid[0]; bd = abs(a - best)
    for g in grid[1:]:
        if abs(a - g) < bd: bd = abs(a - g); best = g
    return -best if v < 0 else best
def e4m3(v):                                      # nearest E4M3 number: 3 mantissa bits, smallest step 2^-9, top 448
    if v <= 0: return 0.0
    st = 2.0 ** (max(exp2floor(v), -6) - 3)
    return min(round(v / st) * st, 448.0)
def amax(lst):
    m = 0.0
    for v in lst: m = max(m, abs(v))
    return m
def int4(vals, g):                                # symmetric, scale = absmax / 7.5, codes clamped to -8..7
    y = []
    for i in range(0, len(vals), g):
        b = vals[i:i + g]; sc = amax(b) / 7.5
        y += [min(7, max(-8, round(v / sc))) * sc for v in b]
    return y
def mxfp4(vals):                                  # blocks of 32, power-of-two scale from the block maximum
    y = []
    for i in range(0, len(vals), 32):
        b = vals[i:i + 32]; am = amax(b); X = 1.0 if am == 0 else 2.0 ** (exp2floor(am) - 2)
        y += [to_grid(v / X) * X for v in b]
    return y
def nvfp4(vals):                                  # blocks of 16, E4M3 block scale, one FP32 scale for the tensor
    sg = amax(vals) / (6 * 448.0); y = []
    for i in range(0, len(vals), 16):
        b = vals[i:i + 16]; am = amax(b); sq = 1.0 if am == 0 else e4m3(am / 6 / sg)
        if sq == 0: sq = 2.0 ** -9
        eff = sq * sg
        y += [to_grid(v / eff) * eff for v in b]
    return y
def rel_err(a, b):
    num = den = 0.0
    for i in range(len(a)):
        dd = a[i] - b[i]; num += dd * dd; den += a[i] * a[i]
    return num / den
def row(vals):
    return f"INT4 g128 {rel_err(vals, int4(vals, 128)):.5f}, INT4 g32 {rel_err(vals, int4(vals, 32)):.5f}, MXFP4 {rel_err(vals, mxfp4(vals)):.5f}, NVFP4 {rel_err(vals, nvfp4(vals)):.5f}"
print("rounding error, plain: " + row(w))
print(f"rounding error, {sum(1 for i in range(n) if i % every == at)} weights x{big} larger: " + row(w_big))
for a in (1, 3, 5, 7, 8, 11):                     # one block whose largest value is a (tensor scale left out)
    X = 2.0 ** (exp2floor(a) - 2); pos = a / X; back = to_grid(pos) * X
    sc = e4m3(a / 6); nback = to_grid(a / sc) * sc
    print(f"block max {a}: MXFP4 lands at {pos:.2f}, error {abs(back - a) / a:.1%}; NVFP4 error {abs(nback - a) / a:.1%}")
