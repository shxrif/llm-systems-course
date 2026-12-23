# FP8 and FP4 training (lesson 3.11): the value ranges of three small formats, a seeded toy that rounds 4,096 made-up values with
# six ways of sharing a scale, stochastic rounding, and what the scales cost in bits and bytes. Standard library only; no GPU is used.
import math

def mk_grid(e_min, e_max, m_bits, drop_top):
    g = [0.0]; M = 2 ** m_bits
    for m in range(1, M): g.append(m / M * 2.0 ** e_min)
    for e in range(e_min, e_max + 1):
        for m in range(M):
            if e == e_max and m >= M - drop_top: continue
            g.append((1 + m / M) * 2.0 ** e)
    return g

GRID = {'e4m3': mk_grid(-6, 8, 3, 1), 'e5m2': mk_grid(-14, 15, 2, 0), 'e2m1': [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]}
for name, key in (('E4M3', 'e4m3'), ('E5M2', 'e5m2'), ('E2M1', 'e2m1')):
    g = GRID[key]
    print(f"{name}: {len(g) - 1} positive values, largest {int(g[-1])}, largest over smallest = {int(round(g[-1] / g[1]))}")

def nearest(g, a):
    n = len(g)
    if a >= g[n - 1]: return g[n - 1]
    lo, hi = 0, n - 1
    while lo < hi:
        mid = (lo + hi) >> 1
        if g[mid] >= a: hi = mid
        else: lo = mid + 1
    if lo == 0: return g[0]
    return g[lo - 1] if a - g[lo - 1] <= g[lo] - a else g[lo]
def round_to(g, v): return -nearest(g, -v) if v < 0 else nearest(g, v)

seed, rows, cols, sigma, n_out, out_mult = 11, 32, 128, 0.001, 6, 100000
tile, mx, nv = 128, 32, 16
x = seed
def rnd():
    global x
    x = x * 48271 % 2147483647                  # Park-Miller
    return x / 2147483647
n = rows * cols
a = []
for _ in range(n):
    s = 0.0
    for _k in range(12): s += rnd()
    a.append((s - 6) * sigma)
out = set()
while len(out) < n_out:
    p = math.floor(rnd() * n)
    if p in out: continue
    out.add(p)
    sg = -1 if not rnd() < 0.5 else 1
    a[p] = sg * out_mult * sigma * (1 + rnd())
print(f"toy: {n} made-up values, {n_out} outliers; the other {n - n_out} are measured")

def amax(b): return max(abs(v) for v in b)
def by_group(b, G, f):
    o = []
    for i in range(0, len(b), G): o.extend(f(b[i:i + G]))
    return o
def s_none(b, g, G): return [round_to(g, v) for v in b]
def s_tensor(b, g, G):
    s = amax(b) / g[-1]; return [round_to(g, v / s) * s for v in b]
def s_tile(b, g, G):
    def f(c):
        m = amax(c); s = 1 if m == 0 else m / g[-1]
        return [round_to(g, v / s) * s for v in c]
    return by_group(b, G, f)
def s_pow2(b, g, G):
    def f(c):
        r = amax(c) / g[-1]; p = -60
        while 2.0 ** p < r: p += 1
        s = 2.0 ** p
        return [round_to(g, v / s) * s for v in c]
    return by_group(b, G, f)
def s_nv(b, g, G):
    senc = (GRID['e2m1'][-1] * GRID['e4m3'][-1]) / amax(b); sdec = 1 / senc
    def f(c):
        sq = round_to(GRID['e4m3'], (amax(c) / g[-1]) * senc)
        if sq == 0: return [0.0 for _ in c]
        eff = sq * sdec
        return [round_to(g, v / eff) * eff for v in c]
    return by_group(b, G, f)

ROWS = [('FP8 no scale', 'e4m3', s_none, 0), ('FP8 one per tensor', 'e4m3', s_tensor, 0), ('FP8 one per tile', 'e4m3', s_tile, tile),
        ('FP4 one per tensor', 'e2m1', s_tensor, 0), ('FP4 power-of-two', 'e2m1', s_pow2, mx), ('FP4 two-level', 'e2m1', s_nv, nv)]
ordinary = [i for i in range(n) if i not in out]
for name, fm, fn, G in ROWS:
    q = fn(a, GRID[fm], G)
    num = den = 0.0; z = 0
    for i in ordinary:
        num += (a[i] - q[i]) ** 2; den += a[i] * a[i]
        if q[i] == 0 and a[i] != 0: z += 1
    print(f"{name}: error {math.sqrt(num / den):.3f}, flushed to zero {z / len(ordinary):.3f}")

# MXFP8: E4M3 values with one power-of-two scale per 32, rounded up (NVIDIA's MXFP8 paper) or down
def mxfp8_error(rounding):
    def f(c):
        s = 2.0 ** rounding(math.log2(amax(c) / 448)); return [round_to(GRID['e4m3'], v / s) * s for v in c]
    q = by_group(a, mx, f)
    return math.sqrt(sum((a[i] - q[i]) ** 2 for i in ordinary) / sum(a[i] ** 2 for i in ordinary))
print(f"MXFP8, one power-of-two scale per {mx}: error {mxfp8_error(math.ceil):.3f} with the scale rounded up, {mxfp8_error(math.floor):.3f} rounded down")
big = 500
for name, rounding in (('up', math.ceil), ('down', math.floor)):
    s = 2 ** rounding(math.log2(big / 448)); stored = round_to(GRID['e4m3'], big / s)
    print(f"block largest {big}, scale rounded {name} to {s:g}: stored {stored:g}, comes back as {stored * s:g}, off by {abs(stored * s - big):g}")

# stochastic rounding: a value of 0.1 between the FP4 values 0 and 0.5, added up 1,000 times
x = 5; value, lo, hi, N = 0.1, 0.0, 0.5, 1000
near = nearest([lo, hi], value); near_sum = stoch = 0.0; p = (value - lo) / (hi - lo)
for _ in range(N):
    u = rnd(); near_sum += near
    stoch += hi if u < p else lo
print(f"stochastic rounding: {N} copies of {value}: exact {value * N:.1f}, nearest {near_sum:.1f}, stochastic {stoch:.1f}")

K, inter = 4096, 12288
print(f"scale multiplies per output value, K = {K}: 1 per tensor, {K // tile} per {tile}, {K // nv} per {nv}")
b_mx, b_nv = 4 + 8 / mx, 4 + 8 / nv
print(f"bits per value: BF16 16, FP8 8, power-of-two FP4 {b_mx:g}, two-level FP4 {b_nv:g}")
params = 16381470720 // 2
w = [params * b / 8 / 1e9 for b in (16, 8, b_mx, b_nv)]
print(f"Qwen3-8B weights: {w[0]:.1f} GB, {w[1]:.1f} GB, {w[2]:.1f} GB, {w[3]:.1f} GB")
bf, ds = 2 + 2 + 4 + 4 + 4, 4 + 4 + 2 + 2
print(f"training state per parameter: {bf} bytes (lesson 3.3) against {ds} bytes (DeepSeek-V3 list): {params * bf / 1e9:.1f} GB against {params * ds / 1e9:.1f} GB")
