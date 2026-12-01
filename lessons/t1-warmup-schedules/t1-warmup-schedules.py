# Warmup and schedules (lesson 1.8): four weights with different curvature, noisy gradients, Adam steps, and four learning-rate
# schedules (no warmup, warmup then flat, cosine, warmup-stable-decay). Standard library only; no GPU and no PyTorch.
import math
H = [1, 4, 16, 64]
start, sigma, seeds = 1, 0.5, [7, 11, 13, 17, 19, 23, 29, 31]
T, W, peak, floor, decay, cut, tail = 400, 20, 0.3, 0.1, 0.2, 200, 5
b1, b2, eps = 0.9, 0.999, 1e-8
trials, seed0, stride, at = 200, 1001, 7, [1, 5, 20, 100]

def pm(x): return x * 48271 % 2147483647          # Park-Miller
def rnd(x): return math.floor(x + 0.5)
def dsteps(n): return rnd(decay * n)

def mult(kind, t, n=T):
    if kind == 'none': return 1
    if t < W: return min(1, (t + 1) / W)
    if kind == 'const': return 1
    if kind == 'cos': return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * (t - W) / (n - W)))
    d = dsteps(n)
    return 1 if t < n - d else 1 - (1 - floor) * (t - (n - d)) / d

def run(kind, n, seed):
    x, w, m, v, L = seed, [start] * 4, [0] * 4, [0] * 4, []
    for t in range(1, n + 1):
        lr = peak * mult(kind, t - 1, n)
        g = []
        for i, h in enumerate(H):
            x = pm(x); g.append(h * w[i] + sigma * ((x % 2001) / 1000 - 1))
        for i in range(4):
            m[i] = b1 * m[i] + (1 - b1) * g[i]; v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i]
            w[i] = w[i] - lr * (m[i] / (1 - b1 ** t)) / (math.sqrt(v[i] / (1 - b2 ** t)) + eps)
        L.append(sum(0.5 * h * w[i] * w[i] for i, h in enumerate(H)) / 4)
    return L

def end(kind, n, stop=None):
    stop = stop or n; a = 0
    for sd in seeds:
        L = run(kind, n, sd)[:stop][-tail:]; a += sum(L) / len(L)
    return a / len(seeds)

L0 = sum(0.5 * h * start * start for h in H) / 4
print(f"toy: 4 weights, curvature {', '.join(map(str, H))}, start {start}, noise {sigma}, peak lr {peak}, {T} steps, warmup {W}, start loss {L0:.3f}")

acc = [0] * len(at)
for k in range(trials):
    x, m, v = seed0 + k * stride, 0, 0
    for t in range(1, max(at) + 1):
        x = pm(x); g = ((x % 2001) / 1000 - 1) * sigma
        m = b1 * m + (1 - b1) * g; v = b2 * v + (1 - b2) * g * g
        if t in at:
            s = (m / (1 - b1 ** t)) / (math.sqrt(v / (1 - b2 ** t)) + eps); acc[at.index(t)] += s * s
print(f"Adam update size in lr units on pure noise (rms of {trials} trials): " + ', '.join(f"step {t} = {math.sqrt(a / trials):.3f}" for t, a in zip(at, acc)))

for t in [0, W - 1, T / 4, T / 2, T - dsteps(T), T - 1]:
    print(f"lr at step {int(t)}: cosine {peak * mult('cos', int(t)):.3f}, WSD {peak * mult('wsd', int(t)):.3f}")

e = {k: end(k, T) for k in ('none', 'const', 'cos', 'wsd')}
print(f"end loss (mean of last {tail} steps, {len(seeds)} seeds), {T} steps: no warmup {e['none']:.6f}, constant {e['const']:.6f}, cosine {e['cos']:.6f}, WSD {e['wsd']:.6f}")
print(f"stop at step {cut}: cosine planned for {T} {end('cos', T, cut):.6f}, cosine planned for {cut} {end('cos', cut):.6f}, WSD still flat {end('wsd', T, cut):.6f}, WSD cooled down {end('wsd', cut):.6f}")
a, b = run('wsd', T, seeds[0]), run('wsd', cut, seeds[0])
shared = cut - dsteps(cut)
print(f"WSD for {T} steps and WSD for {cut} steps share the first {shared} steps: largest loss difference {max(abs(a[t] - b[t]) for t in range(shared)):.6f}")
