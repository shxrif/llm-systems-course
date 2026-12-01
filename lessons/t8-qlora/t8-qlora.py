# QLoRA (lesson 8.8): count the memory of full fine-tuning, LoRA and QLoRA for two Qwen3 models, and block-quantize made-up weights
# with NF4 levels and with an evenly spaced grid. Standard library only. The weights are made up (seeded), not a real model's.
import math

MODELS = {
    "Qwen3-8B": dict(layers=36, hidden=4096, heads=32, kv=8, hd=128, inter=12288, vocab=151936),
    "Qwen3-32B": dict(layers=64, hidden=5120, heads=64, kv=8, hd=128, inter=25600, vocab=151936),
}
RANK, RANKS, CARD = 64, [8, 16, 32, 64], 24e9
TRAIN_BPP = 2 + 2 + 4 + 4 + 4          # BF16 weight, BF16 gradient, FP32 copy, two FP32 Adam states (lesson 3.3)
NF4 = [-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635, -0.18477343022823334,
       -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
       0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0]
UNIFORM = [(i - 7) / 7 for i in range(15)]
SINGLE, DOUBLE = 32 / 64, 8 / 64 + 32 / (64 * 256)

def linears(m):
    q, kv = m["heads"] * m["hd"], m["kv"] * m["hd"]
    return [(m["hidden"], q), (m["hidden"], kv), (m["hidden"], kv), (q, m["hidden"]),
            (m["hidden"], m["inter"]), (m["hidden"], m["inter"]), (m["inter"], m["hidden"])]

def memory(m, r):
    linear = m["layers"] * sum(i * o for i, o in linears(m))
    embed = 2 * m["vocab"] * m["hidden"]
    norm = m["layers"] * (2 * m["hidden"] + 2 * m["hd"]) + m["hidden"]
    total = linear + embed + norm
    adapter = m["layers"] * sum(r * (i + o) for i, o in linears(m))
    adapter_bytes = adapter * TRAIN_BPP
    base4 = linear * (4 + DOUBLE) / 8 + (embed + norm) * 2
    return dict(linear=linear, embed=embed, norm=norm, total=total, adapter=adapter, adapter_bytes=adapter_bytes,
                bf16=total * 2, base4=base4, full=total * TRAIN_BPP, lora=total * 2 + adapter_bytes, qlora=base4 + adapter_bytes)

gb = lambda b: f"{b / 1e9:.1f}"
for name, m in MODELS.items():
    x = memory(m, RANK)
    print(f"{name}: {x['total']:,} parameters: {x['linear']:,} in the block linears, {x['embed']:,} in embedding and head, {x['norm']:,} in norms")
    print(f"{name}: adapter r={RANK} on all linears: {x['adapter']:,} parameters ({x['adapter'] / x['total'] * 100:.2f}% of the base)")
    print(f"{name}: full {gb(x['full'])} GB, LoRA {gb(x['lora'])} GB, QLoRA {gb(x['qlora'])} GB (base {gb(x['bf16'])} GB in BF16, {gb(x['base4'])} GB with 4-bit linears)")
for r in RANKS:
    x = memory(MODELS["Qwen3-32B"], r)
    print(f"Qwen3-32B QLoRA with rank {r}: adapter {gb(x['adapter_bytes'])} GB, total {gb(x['qlora'])} GB, {'fits' if x['qlora'] <= CARD else 'does not fit'} {gb(CARD)} GB")
print(f"scale cost per weight: {SINGLE:.4f} bits single, {DOUBLE:.4f} bits double; {4 + SINGLE:.4f} and {4 + DOUBLE:.4f} bits per weight in all")

# ---- the demo: Park-Miller random numbers, the same as the page's ----
class Rng:
    def __init__(self, seed): self.x = seed
    def u(self):
        self.x = self.x * 48271 % 2147483647
        return self.x / 2147483647
    def gauss(self):
        s = 0.0
        for _ in range(12): s += self.u()
        return s - 6

def rms(a): return math.sqrt(sum(v * v for v in a) / len(a))

def nearest(levels, u):
    best = levels[0]
    for l in levels:
        if abs(u - l) < abs(u - best): best = l
    return best

def quantize(w, levels, block):                    # absmax per block, then the nearest level
    out, scales = [0.0] * len(w), []
    for s in range(0, len(w), block):
        chunk = w[s:s + block]
        a = 0.0
        for v in chunk: a = max(a, abs(v))
        scales.append(a)
        for i in range(s, s + len(chunk)): out[i] = nearest(levels, w[i] / a) * a
    return out, scales

def quantize_scales(scales):                       # second quantization: subtract the mean, absmax, 255-level integer grid
    mean = sum(scales) / len(scales)
    c = [s - mean for s in scales]
    a = max(abs(v) for v in c)
    dq = [math.floor((v / a) * 127 + 0.5) / 127 * a + mean for v in c]
    return max(abs(d - s) / s for d, s in zip(dq, scales))

g = Rng(7)
N = 4096
w = [0.02 * g.gauss() for _ in range(N)]
w[100] = 0.4
def err(levels, block):
    dq, _ = quantize(w, levels, block)
    return rms([v - d for v, d in zip(w, dq)]) / rms(w)
for name, levels in (("uniform", UNIFORM), ("nf4", NF4)):
    print(f"demo {name}: relative error " + "; ".join(f"block {b}: {err(levels, b):.4f}" for b in (4096, 64)))
_, sc = quantize(w, NF4, 64)
print(f"demo second quantization: {len(sc)} scales, largest relative error {quantize_scales(sc):.4f}")

g2 = Rng(8)
T, R = 8, 2
W = [0.02 * g2.gauss() for _ in range(T * T)]
A = [g2.gauss() for _ in range(R * T)]
x = [g2.gauss() for _ in range(T)]
B = [0.0] * (T * R)
dqW, _ = quantize(W, NF4, T * T)
def mv(M, v, rows, cols): return [sum(M[i * cols + j] * v[j] for j in range(cols)) for i in range(rows)]
yf, yq = mv(W, x, T, T), mv(dqW, x, T, T)
low = mv(A, x, R, T)
up = mv(B, low, T, R)
yl = [v + (16 / R) * u for v, u in zip(yq, up)]
print(f"demo tiny layer: output error from 4 bits {max(abs(a - b) for a, b in zip(yf, yq)):.4f}, adapter with B = 0 changes the output by {max(abs(a - b) for a, b in zip(yl, yq)):.4f}")
