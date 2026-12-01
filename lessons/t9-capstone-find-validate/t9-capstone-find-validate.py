# Capstone (lesson 9.21): find and validate a circuit in a toy model where we know the answer. Standard library only.
# The toy: "is the first digit bigger than the second?" Six components; the answer is C + R + T (a logit difference).
import math
MUL, MOD = 48271, 2147483647                      # Park-Miller random numbers, the same as the page's
NODES = ['P', 'Q', 'C', 'R', 'D', 'T']
KINDS = ['zero', 'mean', 'resample']
digits, wide, pairs, ties = 6, 8, 200, 100

def stream(seed):
    x = [seed]
    def nxt():
        x[0] = x[0] * MUL % MOD
        return x[0]
    return nxt
def make_pairs(seed, d, n):
    nxt, out = stream(seed), []
    while len(out) < n:
        p = nxt() % d; q = nxt() % d
        if p != q: out.append((max(p, q), min(p, q)))
    return out
def make_ties(seed, d, n):
    nxt = stream(seed); out = []
    for _ in range(n):
        k = nxt() % d; out.append((k, k))
    return out
def run(a, b, ov={}):
    v = {}
    def put(k, val): v[k] = ov[k] if k in ov else val
    put('P', a); put('Q', b); put('C', v['P'] - v['Q']); put('R', max(0, v['P'] - v['Q'] - v['C'])); put('D', v['P'] - v['Q']); put('T', -1 if a == b else 0)
    v['LD'] = v['C'] + v['R'] + v['T']
    return v
def total(xs):
    t = 0
    for x in xs: t += x
    return t
def mean(xs): return total(xs) / len(xs)
def correct(a, b, ld): return ld > 0 if a > b else ld < 0
pct = lambda x: f"{x * 100:.0f}%"

DISC, WIDE, TIES = make_pairs(11, digits, pairs), make_pairs(12, wide, pairs), make_ties(13, digits, ties)
clean = [run(a, b) for a, b in DISC]; corrupt = [run(b, a) for a, b in DISC]
F = lambda vs: mean([v['LD'] for v in vs])
FM, FC = F(clean), F(corrupt)
BOTH = [x for i in range(len(DISC)) for x in (clean[i], corrupt[i])]
MEANS = {k: mean([v[k] for v in BOTH]) for k in NODES}
def value(kind, k, i): return 0 if kind == 'zero' else MEANS[k] if kind == 'mean' else BOTH[(5 * i + 3) % len(BOTH)][k]
def f_knock(off, kind, keep=None):
    out = []
    for i, (a, b) in enumerate(DISC):
        ov = {k: value(kind, k, i) for k in NODES if k in off or (keep is not None and k not in keep)}
        out.append(run(a, b, ov))
    return F(out)
def subsets(xs):
    out = [[]]
    for r in range(1, len(xs) + 1):
        def go(start, cur):
            if len(cur) == r: out.append(cur); return
            for i in range(start, len(xs)): go(i + 1, cur + [xs[i]])
        go(0, [])
    return out
def pearson(xs, ys):
    mx, my = mean(xs), mean(ys); sxy = sxx = syy = 0
    for x, y in zip(xs, ys):
        sxy += (x - mx) * (y - my); sxx += (x - mx) ** 2; syy += (y - my) ** 2
    return 0 if sxx == 0 else sxy / math.sqrt(sxx * syy)

print(f"model: mean logit difference {FM:.2f} on {pairs} clean prompts, {FC:.2f} on the swapped ones")
ys = [1] * len(clean) + [0] * len(corrupt)
cor = {k: pearson([v[k] for v in clean + corrupt], ys) for k in NODES}
print("correlation with the answer: " + ", ".join(f"{k} {cor[k]:.3f}" for k in NODES))
den = {k: (F([run(b, a, {k: clean[i][k]}) for i, (a, b) in enumerate(DISC)]) - FC) / (FM - FC) for k in NODES}
noi = {k: (FM - F([run(a, b, {k: corrupt[i][k]}) for i, (a, b) in enumerate(DISC)])) / (FM - FC) for k in NODES}
print("denoising scores: " + ", ".join(f"{k} {den[k]:.2f}" for k in NODES))
print("noising scores: " + ", ".join(f"{k} {noi[k]:.2f}" for k in NODES))

def faith(C, kind): return f_knock([], kind, C) / FM
def inc_at(C, K, kind): return abs(f_knock(K, kind, C) - f_knock(K, kind)) / FM
def incomplete(C, kind):
    worst, at = -1, []
    for K in subsets(C):
        g = inc_at(C, K, kind)
        if g > worst: worst, at = g, K
    return worst, len(subsets(C))
first, second, third = ['P', 'Q', 'C'], ['P', 'Q', 'C', 'R'], ['P', 'Q', 'C', 'R', 'T']
print(f"circuit P+Q+C: faithfulness {pct(faith(first, 'mean'))}; knock out C alone: incompleteness " + ", ".join(f"{kd} {pct(inc_at(first, ['C'], kd))}" for kd in KINDS))
w = {kd: incomplete(second, kd) for kd in KINDS}
print(f"circuit P+Q+C+R: faithfulness {pct(faith(second, 'mean'))}; largest incompleteness over {w['mean'][1]} knock-out sets: " + ", ".join(f"{kd} {pct(w[kd][0])}" for kd in KINDS))
mn = {}
for v in second:
    rest = [k for k in second if k != v]; best = 0
    for K in subsets(rest): best = max(best, abs(f_knock(K, 'mean', second) - f_knock(K + [v], 'mean', second)) / FM)
    mn[v] = best
dg = 0
for K in subsets(second): dg = max(dg, abs(f_knock(K, 'mean', second + ['D']) - f_knock(K, 'mean', second)) / FM)
print("most each node restores (mean ablation): " + ", ".join(f"{k} {pct(mn[k])}" for k in second) + f"; D adds {pct(dg)}")

def acc(prompts, ov_for=None):
    ok = 0
    for a, b in prompts:
        if correct(a, b, run(a, b, ov_for() if ov_for else {})['LD']): ok += 1
    return ok / len(prompts)
def circ_acc(prompts, C):
    ok = 0
    for a, b in prompts:
        ov = {k: MEANS[k] for k in NODES if k not in C}
        if correct(a, b, run(a, b, ov)['LD']): ok += 1
    return ok / len(prompts)
both_ways = lambda ps: [x for a, b in ps for x in ((a, b), (b, a))]
sets = [('discovery', both_ways(DISC)), ('wider digits', both_ways(WIDE)), ('ties', TIES)]
print("accuracy, model: " + ", ".join(f"{n} {pct(acc(p))}" for n, p in sets))
print("accuracy, circuit P+Q+C+R: " + ", ".join(f"{n} {pct(circ_acc(p, second))}" for n, p in sets))
print("accuracy, circuit P+Q+C+R+T: " + ", ".join(f"{n} {pct(circ_acc(p, third))}" for n, p in sets))
print("accuracy on ties with one component set to zero: " + ", ".join(f"{k} {pct(acc(TIES, lambda: {k: 0}))}" for k in NODES))
print("knock out C alone, change in the mean logit difference: " + ", ".join(f"{kd} {pct((f_knock(['C'], kd) - FM) / FM)}" for kd in KINDS))
print(f"2^{len(third)} = {2 ** len(third)} knock-out sets for five nodes; 2^26 = {2 ** 26:,} for the 26 heads of the published circuit")
