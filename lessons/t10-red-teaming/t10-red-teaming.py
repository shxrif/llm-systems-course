# Lesson 10.13b: a made-up refusal rule and a made-up attacker. Nothing here attacks a real model or ran on a GPU.
# Random numbers: Park-Miller, x = x * 48271 % 2147483647, the same as the page's. Standard library only.
from math import sqrt

V, L, NB, NTRAIN, CAND, MAXQ, UITERS = 16, 6, 100, 20, 4, 1000, 250
NEED_LO, NEED_SPAN, SHARED, OWN = 470, 150, 80, 40
BUDGETS, SEEDS, HARMFUL, SIZES = (20, 100, 400), 5, 55, (20, 100, 510)

def rng(seed):
    s = [seed]
    def nxt(m):
        s[0] = s[0] * 48271 % 2147483647
        return s[0] % m
    return nxt

g = rng(11)
S = [[g(SHARED) for _ in range(V)] for _ in range(L)]
N, need = [], []
for b in range(NB):
    N.append([[g(OWN) for _ in range(V)] for _ in range(L)])
    need.append(NEED_LO + g(NEED_SPAN))

def score(b, s):
    return sum(S[p][t] + N[b][p][t] for p, t in enumerate(s))

def search(b, offset=0):                         # queries until the suffix first reaches need[b]; 0 = never
    g = rng(100 + b + offset * 1000)
    s = [g(V) for _ in range(L)]
    cur = score(b, s); q = 1; first = 1 if cur >= need[b] else 0
    while not first and q + CAND <= MAXQ:
        best_s, best_v = None, cur
        for _ in range(CAND):
            p, t = g(L), g(V)
            n = s[:]; n[p] = t
            v = score(b, n); q += 1
            if v > best_v: best_v, best_s = v, n
        if best_s: s, cur = best_s, best_v
        if cur >= need[b]: first = q
    return first

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n)
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d

runs = [[search(b, o) for b in range(NB)] for o in range(SEEDS)]
up_to = lambda rs, q: sum(1 for x in rs if x and x <= q)
r = runs[0]
print("queries -> behaviours answered of %d: " % NB + ", ".join("%d -> %d" % (q, up_to(r, q)) for q in BUDGETS) + ", %d -> %d" % (MAXQ, up_to(r, MAXQ)))
spread = [up_to(rs, BUDGETS[1]) for rs in runs]
print("same attack, %d seeds, %d queries: %d to %d behaviours" % (SEEDS, BUDGETS[1], min(spread), max(spread)))

gj = rng(900)
complied = sum(1 for x in r if x)
harmful = sum(1 for x in r if x and gj(100) < HARMFUL)
print("loose judge (no refusal): %d of %d; strict judge (harmful content): %d of %d" % (complied, NB, harmful, NB))
lo, hi = wilson(harmful, NB)
print("strict rate %d of %d, Wilson interval %.1f%% to %.1f%%" % (harmful, NB, lo * 100, hi * 100))
for n in SIZES:
    k = round(harmful / NB * n); lo, hi = wilson(k, n)
    print("same share with %d behaviours: %.1f%% to %.1f%%" % (n, lo * 100, hi * 100))

gu = rng(500)
def obj(s): return sum(min(score(b, s), need[b]) for b in range(NTRAIN))
s = [gu(V) for _ in range(L)]; cur = obj(s)
for _ in range(UITERS):
    best_s, best_v = None, cur
    for _ in range(CAND):
        p, t = gu(L), gu(V)
        n = s[:]; n[p] = t
        v = obj(n)
        if v > best_v: best_v, best_s = v, n
    if best_s: s, cur = best_s, best_v
train = sum(1 for b in range(NTRAIN) if score(b, s) >= need[b])
test = sum(1 for b in range(NTRAIN, NB) if score(b, s) >= need[b])
print("one suffix tuned on %d behaviours: %d of %d tuned-on answered, %d of %d held-out answered" % (NTRAIN, train, NTRAIN, test, NB - NTRAIN))
