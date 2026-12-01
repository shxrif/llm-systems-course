# Averages, noise and error bars (lesson 0.9): a made-up benchmark and a made-up server, simulated with seeded
# random numbers. Nothing here was measured on a real model or server. Standard library only.
import math
from statistics import NormalDist

def gen(seed):                          # Park-Miller uniform numbers in (0, 1): the same loop as the page's
    state = [seed]
    def nxt():
        state[0] = state[0] * 48271 % 2147483647
        return state[0] / 2147483647
    return nxt

def mean(v): return sum(v) / len(v)
def sd(v):
    m = mean(v)
    return math.sqrt(sum((x - m) * (x - m) for x in v) / len(v))
def score(u, p, n):
    k = 0
    for _ in range(n):
        if u() < p: k += 1
    return k
def pc(x): return f"{x * 100:.1f}%"

Z_ALPHA = NormalDist().inv_cdf(0.975)   # two-sided 5 % level
Z_POWER = NormalDist().inv_cdf(0.8)     # 80 % power
pA, pB, n, reps = 0.7, 0.73, 100, 1000
print(f"z for a two-sided 5% level: {Z_ALPHA:.6f}; z for 80% power: {Z_POWER:.6f}")

# 1. the same model, many runs of n questions
u = gen(7)
phats = []; covered = 0
for _ in range(reps):
    ph = score(u, pA, n) / n
    se = math.sqrt(ph * (1 - ph) / n)
    if abs(ph - pA) <= 1.959964 * se: covered += 1
    phats.append(ph)
first = phats[0]; se1 = math.sqrt(first * (1 - first) / n)
print(f"one run: {n} questions, {round(first * n)} right, score {pc(first)}, standard error {pc(se1)}, interval {pc(first - 1.959964 * se1)} to {pc(first + 1.959964 * se1)}")
print("five runs of the same model: " + ", ".join(pc(x) for x in phats[:5]))
print(f"{reps} runs of {n} questions: spread {pc(sd(phats))}, lowest {pc(min(phats))}, highest {pc(max(phats))}, {pc(covered / reps)} of the intervals held the true {pc(pA)}")
for N in (100, 400, 1600):
    se = math.sqrt(pA * (1 - pA) / N)
    print(f"N={N}: standard error {pc(se)}, interval half-width {pc(1.959964 * se)}")

# 2. is B better than A? how many questions?
variance = pA * (1 - pA) + pB * (1 - pB)
delta = round((pB - pA) * 1e9) / 1e9
need = math.ceil((1.959964 + 0.841621) ** 2 * variance / (delta * delta))
print(f"true gap {pc(delta)}: about {need} questions per model (z sum {1.959964 + 0.841621:.6f}, variance {variance:.4f})")
u = gen(11); trials = 500
for N in (100, 1000, need):
    hits = 0
    for _ in range(trials):
        a = score(u, pA, N) / N; b = score(u, pB, N) / N
        se = math.sqrt(a * (1 - a) / N + b * (1 - b) / N)
        if abs(b - a) > 1.959964 * se: hits += 1
    mde = (1.959964 + 0.841621) * math.sqrt(variance / N)
    print(f"N={N}: the gap was found in {pc(hits / trials)} of {trials} trials; smallest gap reliably found {pc(mde)}")
print(f"NIST check: (1.645 + 1.282)^2 = {(1.645 + 1.282) ** 2:.3f}; with our z values {(1.959964 + 0.841621) ** 2:.2f}, rounded up {math.ceil((1.959964 + 0.841621) ** 2)}")

# 3. latency: base 100 ms plus an exponential tail, 50 ms scale (made up)
u = gen(13)
def draw(): return 100 + 50 * -math.log(u())
def batch(m): return [draw() for _ in range(m)]
def nearest(s, p): return s[math.ceil(p * len(s)) - 1]
one = batch(1000); s = sorted(one)
print(f"1000 simulated requests (ms): mean {mean(one):.1f}, p50 {nearest(s, 0.5):.1f}, p95 {nearest(s, 0.95):.1f}, p99 {nearest(s, 0.99):.1f}, max {s[-1]:.1f}")
def spread(m):
    ms, p50, p99 = [], [], []
    for _ in range(200):
        v = batch(m); t = sorted(v)
        ms.append(mean(v)); p50.append(nearest(t, 0.5)); p99.append(nearest(t, 0.99))
    return sd(ms) / mean(ms), sd(p50) / mean(p50), sd(p99) / mean(p99)
a, b, c = spread(1000)
print(f"spread between 200 batches of 1000 requests (standard deviation / mean): mean {pc(a)}, p50 {pc(b)}, p99 {pc(c)}")
a, b, c = spread(100)
print(f"spread between 200 batches of 100 requests (standard deviation / mean): mean {pc(a)}, p50 {pc(b)}, p99 {pc(c)}")
print(f"with 100 requests the p99 is sorted place {math.ceil(0.99 * 100)}, so {100 - math.ceil(0.99 * 100)} request is above it")
