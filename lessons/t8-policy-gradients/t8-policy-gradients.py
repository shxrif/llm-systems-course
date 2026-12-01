# Policy gradients (lesson 8.11): a toy with one prompt and four possible replies, standard library only.
# The "policy" is four numbers (logits); softmax turns them into the chance of each reply. A scorer gives each reply a score.
# The learner only sees the score of the reply it drew. We check the log-derivative trick, add a baseline, and train.
# It is a toy, not a language model. Its numbers are our arithmetic, made by a seeded generator.
import math

K = 4
SCORES = [0.2, 1.0, 0.5, 0.0]
BEST, SHIFT = 1, 10
MUL, MOD = 48271, 2147483647            # Park-Miller random numbers, the same as the page's
TRIALS, BATCHES, BATCH_MAIN, SEED_EST = 4000, (2, 4, 16, 64), 4, 11
RUN_LR, STEPS, BATCH = 2, 100, 8
SEEDS = [101, 202, 303, 404, 505, 606, 707, 808, 909, 1010, 1111, 1212, 1313, 1414, 1515, 1616, 1717, 1818, 1919, 2020]
LR_TRY = [0.02, 0.05, 0.1, 0.2, 0.5]
REACH = 0.9
PROMPTS, REPLIES = 8, 4

def softmax(z):
    m = z[0]
    for t in z:
        if t > m:
            m = t
    e = [math.exp(t - m) for t in z]
    s = 0
    for t in e:
        s += t
    return [t / s for t in e]

def value(p, R):
    a = 0
    for q, r in zip(p, R):
        a += q * r
    return a

def exact_grad(z, R):
    p = softmax(z)
    J = value(p, R)
    return [q * (R[k] - J) for k, q in enumerate(p)]

def sum_grad(z, R, b):
    p = softmax(z)
    g = [0] * K
    for a in range(K):
        for k in range(K):
            g[k] += p[a] * (R[a] - b) * ((1 if k == a else 0) - p[k])
    return g

def rng(seed):
    state = [seed]
    def nxt():
        state[0] = state[0] * MUL % MOD
        return state[0] / MOD
    return nxt

def draw(p, u):
    c = 0
    for k, q in enumerate(p):
        c += q
        if u < c:
            return k
    return len(p) - 1

def estimate(z, R, batch, mode, nxt):
    p = softmax(z)
    acts, rs = [], []
    for _ in range(batch):
        a = draw(p, nxt())
        acts.append(a)
        rs.append(R[a])
    tot = 0
    for r in rs:
        tot += r
    g = [0] * K
    for i in range(batch):
        b = (tot - rs[i]) / (batch - 1) if mode == "others" else 0
        w = rs[i] - b
        for k in range(K):
            g[k] += (w * ((1 if k == acts[i] else 0) - p[k])) / batch
    return g

def spread(z, R, batch, mode, trials, seed, coord):
    nxt = rng(seed)
    s = s2 = 0
    for _ in range(trials):
        v = estimate(z, R, batch, mode, nxt)[coord]
        s += v
        s2 += v * v
    mean = s / trials
    return mean, math.sqrt(max(0, s2 / trials - mean * mean))

def train(R, lr, steps, batch, mode, seed):
    nxt = rng(seed)
    z = [0] * K
    for _ in range(steps):
        g = estimate(z, R, batch, mode, nxt)
        for k in range(K):
            z[k] += lr * g[k]
    return softmax(z)

def f3(v):
    return f"{v:.3f}"

def f2(v):
    return f"{v:.2f}"

START = [0] * K
R0 = SCORES
R1 = [r + SHIFT for r in SCORES]
p0 = softmax(START)
J0, J1 = value(p0, R0), value(p0, R1)
g0, g1 = exact_grad(START, R0), exact_grad(START, R1)
print(f"scores {', '.join(f2(r) for r in R0)}; start chances {', '.join(f2(q) for q in p0)}; expected score {f2(J0)}")
print(f"exact gradient on the four logits: {', '.join(f3(v) for v in g0)}")
print(f"the same with {SHIFT} added to every score: expected score {f2(J1)}, gradient {', '.join(f3(v) for v in g1)}")
id_sum = max(abs(sum(q * ((1 if k == c else 0) - p0[k]) for c, q in enumerate(p0))) for k in range(K))
print(f"sum of p(a) × grad log p(a), largest entry: {f3(id_sum)}")
for b in (0, 0.5, 5):
    diff = max(abs(v - g0[k]) for k, v in enumerate(sum_grad(START, R0, b)))
    print(f"  fixed baseline {b}: largest gap to the exact gradient {f3(diff)}")
pushed = sum(q for k, q in enumerate(p0) if R0[k] > J0)
print(f"share of the chance that a baselined push goes up: {f2(pushed)}; without a baseline, with {SHIFT} added: {f2(1)}")
print(f"{TRIALS} repeated estimates of the push on the best reply's logit (exact {f3(g0[BEST])}), batch {BATCH_MAIN}:")
for shift, R in ((0, R0), (SHIFT, R1)):
    mn, sn = spread(START, R, BATCH_MAIN, "none", TRIALS, SEED_EST, BEST)
    mo, so = spread(START, R, BATCH_MAIN, "others", TRIALS, SEED_EST, BEST)
    print(f"  {shift} added: no baseline mean {f3(mn)} sd {f3(sn)}; others-average baseline mean {f3(mo)} sd {f3(so)}")
print(f"spread by batch size, {SHIFT} added (exact {f3(g1[BEST])}):")
for b in BATCHES:
    _, sn = spread(START, R1, b, "none", TRIALS, SEED_EST, BEST)
    _, so = spread(START, R1, b, "others", TRIALS, SEED_EST, BEST)
    print(f"  batch {b}: no baseline sd {f3(sn)}, others-average sd {f3(so)}")

def trial(R, mode, lr):
    pb = [train(R, lr, STEPS, BATCH, mode, seed)[BEST] for seed in SEEDS]
    return sum(pb) / len(pb), sum(1 for v in pb if v >= REACH), min(pb)

print(f"training {STEPS} updates, batch {BATCH}, rate {RUN_LR}, {len(SEEDS)} seeds; chance of the best reply at the end:")
for shift, R in ((0, R0), (SHIFT, R1)):
    for mode in ("none", "others"):
        mean, reached, worst = trial(R, mode, RUN_LR)
        label = "no baseline" if mode == "none" else "others-average baseline"
        print(f"  {shift} added, {label}, rate {RUN_LR}: mean {f2(mean)}, worst {f2(worst)}, {reached} of {len(SEEDS)} reach {REACH}")
tuned = None
for lr in LR_TRY:
    mean, reached, worst = trial(R1, "none", lr)
    if tuned is None or mean > tuned[0]:
        tuned = (mean, reached, worst, lr)
mean, reached, worst, lr = tuned
print(f"  {SHIFT} added, no baseline, rate {lr}: mean {f2(mean)}, worst {f2(worst)}, {reached} of {len(SEEDS)} reach {REACH}")
print(f"plan: {PROMPTS} × {REPLIES} = {PROMPTS * REPLIES}")
