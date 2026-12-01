# FSDP and ZeRO in practice for Qwen3-8B (lesson 6.7): memory per plan, step floor and ceiling, offload price, hybrid sharding, and a toy.
# Standard library only. Every number is our arithmetic, not a measurement.
params = 16381470720 // 2                         # Qwen3-8B: total_size of the safetensors index / 2 bytes (BF16)
card, K, n, tok = 80e9, 12, 8, 4096               # H100 SXM memory, optimizer bytes per parameter, GPUs in the node, tokens per GPU
h, a, L, maxpos = 4096, 32, 36, 40960             # Qwen3-8B config: hidden size, heads, layers; longest context
rate, link, pcie = 400e12, 100e9, 64e9            # our round numbers: FLOP/s per GPU, link bytes/s, PCIe bytes/s one way (half of 128GB/s)
print(f"psi = {params:,} parameters")

def act(s, kind):                                  # activation bytes, one sequence per GPU (lesson 3.4's count)
    base, score = 34 * s * h, 5 * a * s * s
    return L * base if kind == "sel" else L * 2 * s * h + base + score
gb = lambda x: f"{x / 1e9:.1f}"
ms = lambda s: f"{s * 1000:.0f} ms"
print(f"activations at {tok} tokens: selective {gb(act(tok, 'sel'))} GB, full recompute {gb(act(tok, 'full'))} GB")
plans = [("stage 1", ("opt",), False), ("stage 2", ("opt", "grad"), False), ("stage 3", ("opt", "grad", "param"), False),
         ("stage 2 + CPU", ("opt", "grad"), True), ("stage 3 + CPU", ("opt", "grad", "param"), True)]
def bpp(sh, off, k):
    return 2 / (k if "param" in sh else 1) + 2 / (k if "grad" in sh else 1) + (0 if off else K / (k if "opt" in sh else 1))
def fewest(sh, off, room):
    return next(k for k in range(1, 4097) if params * bpp(sh, off, k) <= room)
for name, sh, off in plans:
    print(f"{name}: fewest GPUs {fewest(sh, off, card - act(tok, 'sel'))} with selective, {fewest(sh, off, card - act(tok, 'full'))} with full recompute")
compute = 6 * params * tok / rate
print(f"compute per step: {ms(compute)}")
size = params * 2
per = size * (n - 1) / n
for name, c in (("stage 2", 2), ("stage 3", 3)):
    t = c * per / link
    print(f"{name} on {n} GPUs: sends {c * per / 1e9:.2f} GB per GPU, {ms(t)}; step floor {ms(max(compute, t))}, ceiling {ms(compute + t)}")
for k in (1, 2, 4, 8):
    print(f"offload on {k} GPUs: {ms(2 * params / k / pcie)} each way over PCIe, GPU holds {gb(params * bpp(('opt', 'grad'), True, k))} GB, host holds {gb(K * params / k * k)} GB")
f, r = 8, 2
w = f * r
print(f"hybrid on {w} GPUs: states {gb(params * 16 / f)} GB per GPU against {gb(params * 16 / w)} GB with full sharding, {(2 * (r - 1) / r * size / f / 1e9):.2f} GB between nodes, {ms(2 * (r - 1) / r * size / f / 50e9)}")
for name, sh, off in plans[:3]:
    out = []
    for kind in ("sel", "full"):
        best = 0
        for s in range(256, maxpos + 1, 256):
            if params * bpp(sh, off, n) + act(s, kind) <= card:
                best = s
        out.append(best)
    print(f"longest sequence on {n} GPUs, {name}: selective {out[0]}, full recompute {out[1]}")

# Toy: 2 groups of 4 GPUs, 16 weights, each GPU has its own data. Momentum SGD in numbers that stay exact in binary.
F, R, P, steps, show = 4, 2, 16, 3, 4
N = F * R
sz = P // F
x = 7                                              # Park-Miller random numbers, the same as the page's
target = []
for q in range(N):
    row = []
    for i in range(P):
        x = x * 48271 % 2147483647
        row.append(x % 10)
    target.append(row)
w = [0.0] * P
m = [0.0] * P
for _ in range(steps):
    avg = [sum(w[i] - target[q][i] for q in range(N)) / N for i in range(P)]
    m = [(m[i] + avg[i]) / 2 for i in range(P)]
    w = [w[i] - m[i] / 4 for i in range(P)]
wh = [[0.0] * P for _ in range(N)]
mh = [[0.0] * sz for _ in range(N)]
for _ in range(steps):
    g = [[wh[q][i] - target[q][i] for i in range(P)] for q in range(N)]
    nxt = []
    for q in range(N):
        j = q % F
        total = [sum(g[b][j * sz + i] for b in range(N)) for i in range(sz)]    # slice j: group sum, then sum over the groups
        mh[q] = [(mh[q][i] + total[i] / N) / 2 for i in range(sz)]
        nxt.append([wh[q][j * sz + i] - mh[q][i] / 4 for i in range(sz)])
    wh = [[v for b in range(F) for v in nxt[(q // F) * F + b]] for q in range(N)]
same = all(row == w for row in wh)
inside = 2 * (F - 1) * sz
between = round(2 * (R - 1) / R * sz)
fmt = lambda v: " ".join(f"{u:.4f}" for u in v[:show])
print(f"plain, {N} GPUs: w[0..{show - 1}] = {fmt(w)}")
print(f"hybrid, {R} groups of {F}: w[0..{show - 1}] = {fmt(wh[0])}, same as plain on every GPU: {'yes' if same else 'no'}")
print(f"hybrid sends {inside + between} numbers per GPU per step: {inside} inside the group, {between} between the groups")
print(f"plain data parallel on {N} GPUs sends {2 * (N - 1) * (P // N)} numbers per GPU per step")
