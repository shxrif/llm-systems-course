# Is the circuit real? (lesson 9.18): a toy model of eight made-up components, three tests on a claimed circuit. Standard library only.
prompts, seed, lo, hi = 200, 11, 0.8, 1.2
movers, cap_in, cap_hidden, decoy = 3, 1.5, 2.0, 0.02
random_sets, cut = 10, 0.01
names = ['mover A', 'mover B', 'mover C', 'backup A', 'backup B', 'decoy', 'hidden backup', 'rest']
CIRCUIT = 6
BASE = (1.0, 0.4)       # (mover weight, rest weight)
SHIFT = (0.6, 1.6)
x = seed                # Park-Miller random numbers, the same as the page's
def rnd():
    global x
    x = x * 48271 % 2147483647
    return x / 2147483647
disc = [lo + (hi - lo) * rnd() for _ in range(prompts)]
held = [lo + (hi - lo) * rnd() for _ in range(prompts)]

def per_prompt(alive, s, cfg):
    mover, rest = cfg
    mv = 0
    for i in range(movers):
        if alive[i]: mv += mover * s
    want = mover * movers * s
    rem, bk = want - mv, 0
    for idx, cap in ((3, cap_in), (4, cap_in), (6, cap_hidden)):
        if alive[idx]:
            take = min(cap * s, rem)
            bk += take
            rem -= take
    out = 0
    if alive[7]: out += rest * s
    if alive[5]: out += decoy * s
    return mv + bk + out

def mean_f(alive, strengths, cfg):
    t = 0
    for s in strengths: t += per_prompt(alive, s, cfg)
    return t / len(strengths)

def fm(ko, d=disc, c=BASE): return mean_f([not (ko >> i) & 1 for i in range(8)], d, c)
def fc(cm, ko, d=disc, c=BASE): return mean_f([bool((cm >> i) & 1) and not (ko >> i) & 1 for i in range(8)], d, c)
def inc(cm, ko): return abs(fc(cm, ko) - fm(ko))
def klist(mask, n=CIRCUIT):
    a = [names[i] for i in range(n) if (mask >> i) & 1]
    return ' + '.join(a) if a else 'nothing'

full = (1 << CIRCUIT) - 1
for label, d, c in (('discovery', disc, BASE), ('shifted', held, SHIFT)):
    m, k = fm(0, d, c), fc(full, 0, d, c)
    print(f"{label} prompts: full model {m:.2f}, circuit alone {k:.2f} ({k / m * 100:.1f}% of the full model)")

exh_mask, exh_v = 0, -1
for k in range(1 << CIRCUIT):
    v = inc(full, k)
    if v > exh_v + 1e-12: exh_mask, exh_v = k, v
near = sum(1 for k in range(1 << CIRCUIT) if inc(full, k) >= exh_v / 2)
gk, gv = 0, inc(full, 0)
cur, cur_v = 0, gv
for _ in range(CIRCUIT):
    best, bv = -1, -1
    for i in range(CIRCUIT):
        if not (cur >> i) & 1:
            v = inc(full, cur | (1 << i))
            if v > bv + 1e-12: bv, best = v, i
    if bv < cur_v - 1e-12: break
    cur |= 1 << best
    cur_v = bv
    if cur_v > gv + 1e-12: gv, gk = cur_v, cur
rk, rv = 0, -1
for _ in range(random_sets):
    m = 0
    for i in range(CIRCUIT):
        if rnd() < 0.5: m |= 1 << i
    v = inc(full, m)
    if v > rv + 1e-12: rv, rk = v, m
for k in (0, 1, 7, 27):
    print(f"K = {klist(k)}: circuit {fc(full, k):.2f}, full model {fm(k):.2f}, incompleteness {inc(full, k):.2f}")
print(f"incompleteness with K = nothing: {inc(full, 0):.2f}")
print(f"all {1 << CIRCUIT} sets K: worst {exh_v:.2f} with K = {klist(exh_mask)}; {near} sets give at least half of it")
print(f"greedy search: {gv:.2f} with K = {klist(gk)}")
print(f"{random_sets} random sets: worst {rv:.2f}")

fm0 = fm(0)
for v in range(CIRCUIT):
    single = abs(fc(full, 1 << v) - fc(full, 0))
    best_mask, best = 0, -1
    for k in range(1 << CIRCUIT):
        if not (k >> v) & 1:
            d = abs(fc(full, k | (1 << v)) - fc(full, k))
            if d > best + 1e-12: best_mask, best = k, d
    verdict = 'keep' if best / fm0 >= cut else 'drop'
    print(f"{names[v]}: removed alone {single:.2f}, best case {best:.2f} ({best / fm0 * 100:.1f}% of the full model) with K = {klist(best_mask)}: {verdict}")

allm = (1 << 8) - 1
whole_inc = max(abs(fc(allm, k) - fm(k)) for k in range(1 << 8))
fail = []
for v in range(8):
    best = max(abs(fc(allm, k | (1 << v)) - fc(allm, k)) for k in range(1 << 8) if not (k >> v) & 1)
    if best / fm0 < cut: fail.append(names[v])
print(f"whole model as its own circuit: gap {abs(fm(0) - fc(allm, 0)):.2f}, worst incompleteness {whole_inc:.2f}, fails minimality: {', '.join(fail)}")
