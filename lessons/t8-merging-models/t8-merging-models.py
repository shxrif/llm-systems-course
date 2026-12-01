# Merging models (lesson 8.23): a toy with 400 weights and two fine-tuned models that share one base.
# We merge them five ways and score each skill. Then a four-unit network shows why the shared start matters.
# Standard library only. The numbers are computed in this toy, not measured on any real model.
MUL, MOD = 48271, 2147483647
N, A_SIZE, NOISE = 400, 1, 0.6
SUP_A, SUP_B = (0, 60), (40, 100)    # the weights each skill needs: from, up to (not including)
DENSITY, STEPS = 0.2, 10             # TIES keeps this share of each task vector; scales 0.1, 0.2, ... 1.0

def lcg(seed):                       # Park-Miller, a number in (-1, 1) each call; the same as the page's
    state = [seed]
    def nxt():
        state[0] = state[0] * MUL % MOD
        return state[0] / MOD * 2 - 1
    return nxt

def make(seed, sup):                 # a task vector: a real change on the weights the skill needs, plus drift everywhere
    r = lcg(seed)
    v = []
    for i in range(N):
        s = r()
        z = r() * NOISE
        base = (-A_SIZE if s < 0 else A_SIZE) if sup[0] <= i < sup[1] else 0
        v.append(base + z)
    return v

def gain(d, tau, sup):               # 1 = equals the skill's own task vector on its weights, 0 = no help, below 0 = worse than the base
    err = 0
    tot = 0
    for i in range(sup[0], sup[1]):
        e = d[i] - tau[i]
        err += e * e
        tot += tau[i] * tau[i]
    return 1 - err / tot

def sign(x):
    return (x > 0) - (x < 0)

def trim(v, density):                # keep the biggest entries by size, zero the rest (ties go to the lower index)
    k = round(density * len(v))
    order = sorted(range(len(v)), key=lambda i: (-abs(v[i]), i))
    out = [0.0] * len(v)
    for j in range(k):
        out[order[j]] = v[order[j]]
    return out

def ties_merge(vs, density):         # trim, elect the sign with more total movement, mean of the entries that agree
    t = [trim(v, density) for v in vs]
    out = []
    for i in range(len(vs[0])):
        total = 0
        for v in t:
            total += v[i]
        sg = sign(total)
        agree = [v[i] for v in t if v[i] != 0 and sign(v[i]) == sg]
        s = 0
        for x in agree:
            s += x
        out.append(s / len(agree) if agree else 0)
    return out

A = make(11, SUP_A)
B = make(23, SUP_B)

def scores(d):
    return gain(d, A, SUP_A), gain(d, B, SUP_B)

def add(la, lb, x=A, y=B):
    return [la * p + lb * q for p, q in zip(x, y)]

def best_scale(vec):                 # the toy has no held-out set: the scale is picked on its own score
    best = None
    for j in range(1, STEPS + 1):
        lam = j / STEPS
        a, b = scores([lam * x for x in vec])
        if best is None or (a + b) / 2 > (best[1] + best[2]) / 2 + 1e-12:
            best = (lam, a, b)
    return best

overlap = conflict = 0
for i in range(SUP_B[0], SUP_A[1]):
    overlap += 1
    if sign(A[i]) != sign(B[i]):
        conflict += 1
print(f"toy: {N} weights, skill A needs weights {SUP_A[0]} to {SUP_A[1] - 1}, skill B needs {SUP_B[0]} to {SUP_B[1] - 1}, {overlap} shared, {conflict} with opposite signs")

rows = [("A alone", scores(A), None), ("B alone", scores(B), None),
        ("average", scores(add(0.5, 0.5)), None), ("add, scale 1", scores(add(1, 1)), None)]
for label, vec in (("add, tuned", add(1, 1)), ("trim, add", add(1, 1, trim(A, DENSITY), trim(B, DENSITY))),
                   ("TIES", ties_merge([A, B], DENSITY))):
    lam, a, b = best_scale(vec)
    rows.append((label, (a, b), lam))
for label, (a, b), lam in rows:
    tail = f" (scale {lam:.1f})" if lam else ""
    print(f"{label}: skill A {a:.2f}, skill B {b:.2f}, mean {(a + b) / 2:.2f}{tail}")
for j in range(1, STEPS + 1):
    lam = j / STEPS
    a, b = scores(add(lam, lam))
    print(f"scale {lam:.1f}: skill A {a:.2f}, skill B {b:.2f}")

kept_signal = kept_noise = 0
for v, sup in ((A, SUP_A), (B, SUP_B)):
    for i, x in enumerate(trim(v, DENSITY)):
        if x != 0:
            if sup[0] <= i < sup[1]:
                kept_signal += 1
            else:
                kept_noise += 1
print(f"TIES trim keeps {round(DENSITY * N)} of {N} per task: {kept_signal} on needed weights, {kept_noise} elsewhere")

# a tiny network: 2 inputs, 4 hidden units (ReLU), 1 output; the second copy has its hidden units in a different order
r = lcg(5)
W1 = [[r() for _ in range(2)] for _ in range(4)]
w2 = [r() for _ in range(4)]
rx = lcg(9)
xs = [[rx() for _ in range(2)] for _ in range(50)]
def out(W, w, x):
    s = 0
    for h, row in enumerate(W):
        t = 0
        for a, xj in zip(row, x):
            t += a * xj
        s += w[h] * max(0, t)
    return s
order = [(h + 1) % 4 for h in range(4)]
W1b = [W1[h] for h in order]
w2b = [w2[h] for h in order]
W1m = [[(a + W1b[h][j]) / 2 for j, a in enumerate(row)] for h, row in enumerate(W1)]
w2m = [(a + w2b[h]) / 2 for h, a in enumerate(w2)]
def gap(W, w):
    s = 0
    for x in xs:
        s += (out(W, w, x) - out(W1, w2, x)) ** 2
    return s / len(xs)
spread = 0
for x in xs:
    spread += out(W1, w2, x) ** 2
spread /= len(xs)
print(f"network: reordered copy differs by {gap(W1b, w2b):.3f}, averaged weights differ by {gap(W1m, w2m):.3f} (output spread {spread:.3f})")

p = 0.9                              # DARE: keep each change with chance 1 - p, then multiply the kept ones by 1 / (1 - p)
print(f"DARE at drop rate {p}: keep chance {1 - p:.1f}, rescale {1 / (1 - p):.1f}, expected size {(1 - p) * (1 / (1 - p)):.1f} times the original")

# Qwen3-8B: bytes from its weight index, 2 bytes per BF16 weight
total_bytes = 16381470720
weights = total_bytes // 2
print(f"Qwen3-8B checkpoint: {weights:,} weights, {total_bytes:,} bytes; reading 3 models: {3 * total_bytes:,} bytes; 20% of a task vector: {round(DENSITY * weights):,} numbers")
