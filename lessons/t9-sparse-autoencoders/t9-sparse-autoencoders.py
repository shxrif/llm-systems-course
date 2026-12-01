# Sparse autoencoder on a toy (lesson 9.12): 3 features in 2 neurons, trained by plain gradient descent. Standard library only.
import math
MUL, MOD = 48271, 2147483647                      # Park-Miller random numbers, the same as the page's
def uniform(state):
    state[0] = state[0] * MUL % MOD
    return state[0] / MOD
S3 = math.sqrt(3) / 2
TRUE = [(0.0, 1.0), (-S3, -0.5), (S3, -0.5)]      # three feature directions, 120 degrees apart, in a layer of 2 neurons
N, P, STEPS, LR, DATA_SEED, INIT_SEED = 500, 0.2, 400, 0.3, 7, 11

rng = [DATA_SEED]
X, ALONE = [], []                                 # ALONE[i] = which feature, if exactly one is on
for _ in range(N):
    x, on = [0.0, 0.0], []
    for i, d in enumerate(TRUE):
        if uniform(rng) < P:
            x[0] += d[0]; x[1] += d[1]; on.append(i)
    X.append(x); ALONE.append(on[0] if len(on) == 1 else -1)

def train(k, lam):
    rng = [INIT_SEED]
    Wd = []
    for _ in range(k):
        a, b = uniform(rng) - 0.5, uniform(rng) - 0.5
        n = math.sqrt(a * a + b * b); Wd.append([a / n, b / n])
    We = [row[:] for row in Wd]; be = [0.0] * k
    for _ in range(STEPS):
        gWe = [[0.0, 0.0] for _ in range(k)]; gWd = [[0.0, 0.0] for _ in range(k)]; gbe = [0.0] * k
        for x in X:
            h = [We[j][0] * x[0] + We[j][1] * x[1] + be[j] for j in range(k)]
            f = [v if v > 0 else 0.0 for v in h]
            r0 = sum(Wd[j][0] * f[j] for j in range(k)) - x[0]
            r1 = sum(Wd[j][1] * f[j] for j in range(k)) - x[1]
            for j in range(k):
                gWd[j][0] += 2 * r0 * f[j]; gWd[j][1] += 2 * r1 * f[j]
                if h[j] > 0:
                    dh = 2 * (Wd[j][0] * r0 + Wd[j][1] * r1) + lam
                    gWe[j][0] += dh * x[0]; gWe[j][1] += dh * x[1]; gbe[j] += dh
        for j in range(k):
            for c in range(2):
                We[j][c] -= LR * gWe[j][c] / N; Wd[j][c] -= LR * gWd[j][c] / N
            be[j] -= LR * gbe[j] / N
            n = math.sqrt(Wd[j][0] * Wd[j][0] + Wd[j][1] * Wd[j][1])
            Wd[j][0] /= n; Wd[j][1] /= n
    return We, be, Wd

def measure(k, lam):
    We, be, Wd = train(k, lam)
    mse = active = 0.0; fires = [0] * k; alone = [0.0] * 3; count = [0] * 3
    for x, a in zip(X, ALONE):
        f = [max(0.0, We[j][0] * x[0] + We[j][1] * x[1] + be[j]) for j in range(k)]
        r0 = sum(Wd[j][0] * f[j] for j in range(k)) - x[0]
        r1 = sum(Wd[j][1] * f[j] for j in range(k)) - x[1]
        mse += r0 * r0 + r1 * r1
        for j in range(k):
            if f[j] > 0: active += 1; fires[j] += 1
        if a >= 0: alone[a] += max(f); count[a] += 1
    match = [max(Wd[j][0] * t[0] + Wd[j][1] * t[1] for j in range(k)) for t in TRUE]
    near = [sum(1 for j in range(k) if Wd[j][0] * t[0] + Wd[j][1] * t[1] > 0.95) for t in TRUE]
    return dict(mse=mse / N, active=active / N, dead=sum(1 for c in fires if c == 0), match=match, near=near, alone=[s / c for s, c in zip(alone, count)])

for lam in (0.0, 0.1, 0.3, 1.0):
    m = measure(3, lam)
    print(f"3 latents, lambda {lam:.1f}: error {m['mse']:.3f}, active per sample {m['active']:.2f}, dead {m['dead']}, match {m['match'][0]:.3f} {m['match'][1]:.3f} {m['match'][2]:.3f}, size when alone {m['alone'][0]:.2f} {m['alone'][1]:.2f} {m['alone'][2]:.2f}")
for lam in (0.3, 1.0):
    m = measure(12, lam)
    print(f"12 latents, lambda {lam:.1f}: error {m['mse']:.3f}, active per sample {m['active']:.2f}, dead {m['dead']}, latents near each feature {m['near'][0]} {m['near'][1]} {m['near'][2]}")
for lam in (0.1, 0.3, 1.0):
    print(f"one feature of size 1, lambda {lam:.1f}: best size {1 - lam / 2:.2f}")

# A hierarchy: B only ever appears together with A (our own arithmetic, dictionaries built by hand, not trained).
A, B = (1.0, 0.0), (0.5, S3)
pa, pb = 0.3, 0.5
ab = math.sqrt((A[0] + B[0]) * (A[0] + B[0]) + (A[1] + B[1]) * (A[1] + B[1]))
sep = pa * 1.0 + pa * pb * 1.0                     # A latent and B latent both fire when B is on
mix = pa * (1 - pb) * 1.0 + pa * pb * ab           # one latent along A+B fires when B is on
print(f"hierarchy: one latent for A+B has size {ab:.3f}; mean total activation {sep:.3f} separate, {mix:.3f} absorbed; the A latent fires on {1 - pb:.0%} of A samples when absorbed")
