# Stability by design (lesson 1.13): four small demos, standard library only. Same lines as the page's math.js.
import math
HEAD, EPS = 128, 1e-6                              # Qwen3-8B config.json: head_dim, rms_norm_eps
def pm(x): return x * 48271 % 2147483647           # Park-Miller random numbers, the same as the page's
def u01(x): return (x % 2001) / 1000 - 1

# 1. Attention scores from random vectors whose size is scaled (as if the query and key weights had grown)
def trial_rows(s):
    x, acc = 3, [0.0, 0.0, 0.0, 0.0]
    for _ in range(200):
        vecs = []
        for _ in range(33):
            v = []
            for _ in range(HEAD): x = pm(x); v.append(u01(x))
            vecs.append(v)
        for j, norm in enumerate((False, True)):
            def prep(v):
                u = [a * s for a in v]
                if not norm: return u
                r = math.sqrt(sum(a * a for a in u) / HEAD + EPS)
                return [a / r for a in u]
            q = prep(vecs[0])
            logits = []
            for k in vecs[1:]:
                kk = prep(k); dot = 0.0
                for i in range(HEAD): dot += q[i] * kk[i]
                logits.append(dot / math.sqrt(HEAD))
            top = max(logits); den = sum(math.exp(l - top) for l in logits)
            acc[2 * j] += top; acc[2 * j + 1] += 1 / den
    return [a / 200 for a in acc]
for s in (1, 4, 16, 64):
    a = trial_rows(s)
    print(f"weights x{s}: plain largest score {a[0]:.2f}, largest weight {a[1]:.3f}; normalised largest score {a[2]:.2f}, largest weight {a[3]:.3f}")

# 2. z-loss: a shift added to every score leaves cross-entropy alone but moves log Z
x = 5; base = []
for _ in range(16): x = pm(x); base.append((x % 4001) / 1000 - 2)
lam = 0.0001
for c in (0, 20, -20):
    l = [b + c for b in base]; top = max(l); logz = top + math.log(sum(math.exp(v - top) for v in l))
    print(f"shift {c}: log Z {logz:.4f}, cross-entropy {logz - l[0]:.6f}, z-loss term {lam * logz * logz:.6f}, push {2 * lam * logz:.6f}")

# 3. weight decay on a token row that gets no gradient
lr, wd = 0.0005, 0.1
keep = 1 - lr * wd
print(f"decay: a row with no gradient keeps {keep:.6f} of its size per step; half after {math.log(0.5) / math.log(keep):.2f} steps")
for n in (1000, 10000, 100000):
    r = keep ** n
    print(f"after {n} steps: size x{r:.4f}, gradient scale x{1 / r:.2f}")

# 4. Adam on four weights (lesson 1.8's toy); bad batches at step 150; four treatments
H, START, SIGMA, PEAK, B1, B2, AE, T, WARM, FLOOR = [1, 4, 16, 64], 1, 0.5, 0.3, 0.9, 0.999, 1e-8, 400, 20, 0.1
SEEDS = [7, 11, 13, 17, 19, 23, 29, 31]
AT, LEN, F, CLIP, CK, BACK = 150, 3, 1000, 5, 50, 2
def mult(t):                                        # WSD: warm up, flat, then a straight line down over the last fifth
    if t < WARM: return (t + 1) / WARM
    dd = int(0.2 * T + 0.5)
    return 1 if t < T - dd else 1 - (1 - FLOOR) * (t - (T - dd)) / dd
def run(seed, spike=True, clip=0, skip=False):
    x = seed; w = [START] * 4; m = [0.0] * 4; v = [0.0] * 4; out = []
    for t in range(1, T + 1):
        lr = PEAK * mult(t - 1)
        bad = spike and AT <= t < AT + LEN
        if spike and skip and t == AT:
            for _ in range(LEN * 4): x = pm(x)
        sc = F if (bad and not skip) else 1
        g = []
        for i in range(4):
            x = pm(x); g.append(H[i] * w[i] + SIGMA * sc * u01(x))
        if clip:
            n = math.sqrt(sum(a * a for a in g))
            if n > clip: g = [a * clip / n for a in g]
        for i in range(4):
            m[i] = B1 * m[i] + (1 - B1) * g[i]; v[i] = B2 * v[i] + (1 - B2) * g[i] * g[i]
            w[i] = w[i] - lr * (m[i] / (1 - B1 ** t)) / (math.sqrt(v[i] / (1 - B2 ** t)) + AE)
        out.append(sum(0.5 * H[i] * w[i] * w[i] for i in range(4)) / 4)
    return out
def mean_curve(**kw):
    runs = [run(s, **kw) for s in SEEDS]
    return [sum(r[i] for r in runs) / len(runs) for i in range(T)]
def tail(c): return sum(c[-5:]) / 5
clean, clean_clip = mean_curve(spike=False), mean_curve(spike=False, clip=CLIP)
print(f"clean end loss {tail(clean):.6f}, with clipping {tail(clean_clip):.6f}")
for name, kw, base in (("through", {}, clean), ("clip", {"clip": CLIP}, clean_clip), ("skip", {"skip": True}, clean)):
    c = mean_curve(**kw); back = None
    for i in range(AT, T):
        if c[i] <= BACK * base[i]: back = i + 1 - AT; break
    where = "not by the last step" if back is None else f"after {back} step(s)"
    print(f"{name}: peak after the bad batches {max(c[AT - 1:]):.3f}, end loss {tail(c):.6f}, within {BACK}x of clean {where}")
last = (AT - 1) // CK * CK
print(f"rewind from the checkpoint at step {last}: {AT + LEN - 1 - last} steps redone")
