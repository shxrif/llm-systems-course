# Reproducible experiments (lesson 10.4): a tiny seeded training run, the spread over seeds, a paired comparison,
# a float-sum demo and a run-record fingerprint. Standard library only. Nothing here is a GPU run.
import math

MUL, MOD = 48271, 2147483647                      # Park-Miller random numbers, the same as the page's
def rng(seed):
    x = seed
    def nxt():
        nonlocal x
        x = x * MUL % MOD
        return x / MOD
    return nxt

def make_data(seed, n):                           # x uniform in (-1, 1); y = 2 x + noise uniform in (-1.5, 1.5)
    r, xs, ys = rng(seed), [], []
    for _ in range(n):
        x = 2 * r() - 1
        xs.append(x); ys.append(2 * x + 1.5 * (2 * r() - 1))
    return xs, ys
TRAIN, TEST = make_data(2024, 32), make_data(2025, 1000)
def mse(w, d):
    s = 0
    for x, y in zip(*d):
        e = w * x - y
        s += e * e
    return s / len(d[0])

def train(lr, init_seed, order_seed, epochs=2):   # the init seed picks the start, the order seed the shuffle of the 32 points
    ri, ro = rng(init_seed), rng(order_seed)
    w = 2 * 3 * ri() - 3
    idx = list(range(32))
    for _ in range(epochs):
        for i in range(31, 0, -1):
            j = int(ro() * (i + 1))
            idx[i], idx[j] = idx[j], idx[i]
        for i in idx:
            w -= lr * (w * TRAIN[0][i] - TRAIN[1][i]) * TRAIN[0][i]
    return mse(w, TEST)

def mean(a): return sum(a) / len(a)
def sd(a):
    m = mean(a)
    return math.sqrt(sum((c - m) * (c - m) for c in a) / (len(a) - 1))
A, B, N, OFF = 0.3, 0.35, 20, 100000
seeds = range(1, N + 1)

x1, x2 = train(A, 1, 1 + OFF), train(A, 1, 1 + OFF)
print(f"same seed twice: {x1:.4f} and {x2:.4f}, identical: {'yes' if x1 == x2 else 'no'}")
a = [train(A, s, s + OFF) for s in seeds]
print(f"{N} seeds, recipe A (rate {A}): mean {mean(a):.4f}, SD {sd(a):.4f}, min {min(a):.4f}, max {max(a):.4f}")
init_only = [train(A, s, 1 + OFF) for s in seeds]
order_only = [train(A, 1, s + OFF) for s in seeds]
print(f"spread by source (SD over {N} seeds): start only {sd(init_only):.4f}, order only {sd(order_only):.4f}, both {sd(a):.4f}")
b = [train(B, s, s + OFF) for s in seeds]
d = [y - x for x, y in zip(a, b)]
wins = sum(1 for x in d if x < 0)
print(f"recipe B (rate {B}): mean {mean(b):.4f}, SD {sd(b):.4f}; B has the lower loss on {wins} of {N} seeds")
dm, ds = mean(d), sd(d)
se = ds / math.sqrt(N)
sg = '+' if dm >= 0 else '-'
print(f"paired differences B - A: mean {sg}{abs(dm):.4f}, SD {ds:.4f}, standard error {se:.4f}, mean / error {dm / se:.2f}; unpaired SD would be {math.sqrt(sd(a) * sd(a) + sd(b) * sd(b)):.4f}")

# The same numbers added in different orders give different float sums.
r = rng(11)
v = [(2 * r() - 1) * (1 + 1000000 * r()) for _ in range(1000)]
def total(xs):
    s = 0.0
    for x in xs: s += x
    return s
first = total(v)
seen = {first}
ro, idx = rng(12), list(range(1000))
for _ in range(200):
    for i in range(999, 0, -1):
        j = int(ro() * (i + 1))
        idx[i], idx[j] = idx[j], idx[i]
    seen.add(total([v[i] for i in idx]))
print(f"{len(v):,} numbers added in {200 + 1} orders: {len(seen)} different sums")

# A run record and its fingerprint (FNV-1a, 32 bits, over the sorted key=value pairs).
record = [('code', 'toy-train v1'), ('data', 'toy-train seed 2024'), ('learning_rate', '0.3'), ('epochs', '2'), ('init_seed', '1'), ('order_seed', '100001')]
def fingerprint(rec):
    text = ''.join(f'{k}={val};' for k, val in sorted(rec, key=lambda p: p[0]))
    h = 2166136261
    for ch in text.encode():
        h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
    return f'{h:08x}'
fp = fingerprint(record)
changed = {fingerprint([(k, val + ' changed' if j == i else val) for j, (k, val) in enumerate(record)]) for i in range(len(record))}
print(f"run record fingerprint {fp}; changing one of {len(record)} fields gives {len(changed | {fp}) - 1} different fingerprints")
