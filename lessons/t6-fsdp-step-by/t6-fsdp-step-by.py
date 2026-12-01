# One FSDP step for Qwen3-8B on 8 GPUs (lesson 6.6): what moves, what hides behind compute, and a toy that matches plain data parallel.
# Our model, not a measurement: link speed, compute speed, start cost and tokens per GPU are round numbers we chose. Standard library only.
H, HEADS, KV, HD, FF, LAYERS, VOCAB = 4096, 32, 8, 128, 12288, 36, 151936   # Qwen3-8B config
N, LINK, RATE, START, SIZE = 8, 100e9, 400e12, 100e-6, 16381470720          # GPUs, bytes/s, FLOP/s, seconds per call, bytes of BF16 weights
frac = (N - 1) / N

q, kv = H * HEADS * HD, H * KV * HD
layer_mm = 2 * q + 2 * kv + 3 * H * FF                                        # matmul weights of one layer
layer_p = layer_mm + 2 * H + 2 * HD                                           # plus its norms
def units(k):                                                                 # k layers per unit; 0 = the whole model as one unit
    if k == 0:
        return [(VOCAB * H + LAYERS * layer_p + H + VOCAB * H, LAYERS * layer_mm + VOCAB * H)]
    mids = [(layer_p * k, layer_mm * k) for _ in range(0, LAYERS, k)]
    return [(VOCAB * H, 0)] + mids + [(VOCAB * H + H, VOCAB * H)]              # (parameters, matmul parameters)

comm = lambda u: START + 2 * u[0] * frac / LINK                               # one all-gather or reduce-scatter of a unit
fwd = lambda u, t: 2 * u[1] * t / RATE
bwd = lambda u, t: 4 * u[1] * t / RATE

def sim(us, t, fo, bp):
    n = len(us)
    free = cend = fcomp = 0.0
    cst = []
    for u in range(n):
        rel = 0.0 if u == 0 else (cst[u - 1] if fo else cend)
        ge = max(free, rel) + comm(us[u]); free = ge
        cst.append(max(cend, ge)); cend = cst[u] + fwd(us[u], t); fcomp += fwd(us[u], t)
    fend = cend
    free = cend = bcomp = 0.0
    G = [0.0] * n
    G[n - 1] = comm(us[n - 1]); free = G[n - 1]
    for u in range(n - 1, -1, -1):
        cs = max(cend, G[u]); ce = cs + bwd(us[u], t); bcomp += bwd(us[u], t)
        if bp:
            if u > 0:
                G[u - 1] = max(free, cs) + comm(us[u - 1]); free = G[u - 1]
            free = max(free, ce) + comm(us[u])
        else:
            free = max(free, ce) + comm(us[u])
            if u > 0:
                G[u - 1] = free + comm(us[u - 1]); free = G[u - 1]
        cend = ce
    bend = max(cend, free)
    return fend + bend, fcomp + bcomp

ms = lambda s: f"{s * 1000:.1f}"
us = units(1)
print(f"units: {len(us)} (one embedding, {LAYERS} layers, one head); a layer is {2 * layer_p:,} bytes, the embedding {2 * us[0][0]:,} bytes")
per = SIZE * frac
print(f"traffic per GPU per step: FSDP {3 * per / 1e9:.2f} GB in {3 * len(us)} collectives, plain all-reduce {2 * per / 1e9:.2f} GB, ratio {3 / 2:.2f}")
for label, fo, bp in [("no overlap", False, False), ("forward overlap only", True, False), ("both overlaps", True, True)]:
    step, comp = sim(us, 8192, fo, bp)
    print(f"{label}: step {ms(step)} ms, compute {ms(comp)} ms, exposed {ms(step - comp)} ms")
for t in [1024, 2048, 8192]:
    step, comp = sim(us, t, True, True)
    print(f"tokens {t}: step {ms(step)} ms, compute {ms(comp)} ms, exposed {ms(step - comp)} ms, no-overlap step {ms(sim(us, t, False, False)[0])} ms")
for k, name in [(1, "one per layer"), (4, "4 layers each"), (12, "12 layers each"), (0, "one unit")]:
    ux = units(k); step, comp = sim(ux, 8192, True, True)
    peak = (min(2, len(ux)) + 1) * max(2 * u[0] for u in ux)
    print(f"{name}: {len(ux)} units, {3 * len(ux)} collectives, peak {peak / 1e9:.2f} GB, step {ms(step)} ms, exposed {ms(step - comp)} ms")

# Toy: 4 GPUs, 4 units of 8 weights, each GPU has its own data. Momentum SGD in numbers that stay exact in binary.
n, U, per_u, steps, show = 4, 4, 8, 2, 4
P, sz = U * per_u, per_u // n
x = 7                                             # Park-Miller random numbers, the same as the page's
target = []
for r in range(n):
    row = []
    for i in range(P):
        x = x * 48271 % 2147483647
        row.append(x % 10)
    target.append(row)
w, m = [0.0] * P, [0.0] * P                       # plain data parallel: a full copy on every GPU
for _ in range(steps):
    avg = [sum(w[i] - target[r][i] for r in range(n)) / n for i in range(P)]
    m = [(m[i] + avg[i]) / 2 for i in range(P)]
    w = [w[i] - m[i] / 4 for i in range(P)]
ws = [[[0.0] * sz for _ in range(U)] for _ in range(n)]       # FSDP: one slice of every unit on every GPU
mo = [[[0.0] * sz for _ in range(U)] for _ in range(n)]
sent = live = peak = 0
trace = []
for t in range(steps):
    def rec(e):
        if t == 0: trace.append(e)
    def gather(u):
        global sent, live, peak
        sent += (n - 1) * sz; live += per_u; peak = max(peak, live); rec(f"AG {'ABCDEFGH'[u]}")
        return [v for r in range(n) for v in ws[r][u]]
    for u in range(U):
        if u == 0: gather(0)
        if u + 1 < U: gather(u + 1)
        rec(f"fwd {'ABCDEFGH'[u]}"); live -= per_u
    whole = gather(U - 1)
    for u in range(U - 1, -1, -1):
        cur = whole
        if u > 0: whole = gather(u - 1)
        rec(f"bwd {'ABCDEFGH'[u]}"); live += per_u; peak = max(peak, live); live -= per_u
        avg = [sum(cur[i] - target[r][u * per_u + i] for r in range(n)) / n for i in range(per_u)]
        sent += (n - 1) * sz; rec(f"RS {'ABCDEFGH'[u]}"); live -= per_u
        for r in range(n):
            for i in range(sz):
                mo[r][u][i] = (mo[r][u][i] + avg[r * sz + i]) / 2
                ws[r][u][i] -= mo[r][u][i] / 4
final = [v for u in range(U) for r in range(n) for v in ws[r][u]]
ddp = 2 * (n - 1) * sz * U
print(f"trace of one step: {', '.join(trace)}")
print(f"plain data parallel: holds {3 * P} numbers per GPU, sends {ddp} per step")
print(f"FSDP: holds {3 * U * sz} numbers per GPU at rest, at most {peak} unsharded at once, sends {sent // steps} per step ({sent / steps / ddp:.2f}x plain), same weights as plain: {'yes' if final == w else 'no'}, w[0..{show - 1}] = {' '.join(f'{v:.4f}' for v in final[:show])}")
