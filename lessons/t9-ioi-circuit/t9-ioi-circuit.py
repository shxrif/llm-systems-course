# A toy IOI circuit (lesson 9.17): 14 attention heads in five jobs, traced from the logits backwards, then checked three ways.
# It is our own toy, not GPT-2 and not a measurement. Standard library only.
import math
runs, seed, noise = 400, 5, 0.1                   # Park-Miller random numbers, the same as the page's
gain_inh, w_mov, w_neg, w_idle, w_comp, w_oth = 2, 1.2, 0.5, 0.1, 1.7, 0.01
heads = [('dupA', 'dup'), ('dupB', 'dup'), ('inhA', 'inh'), ('inhB', 'inh'), ('movA', 'mov'), ('movB', 'mov'), ('movC', 'mov'),
         ('negA', 'neg'), ('bakA', 'bak'), ('bakB', 'bak'), ('othA', 'oth'), ('othB', 'oth'), ('othC', 'oth'), ('othD', 'oth')]
kind = dict(heads)
ids = lambda ks: [h for h, k in heads if k in ks]
circuit, naive = ids(['dup', 'inh', 'mov', 'neg', 'bak']), ids(['dup', 'inh', 'mov'])
x, sents = seed, []
for _ in range(runs):
    eps = []
    for _ in heads:
        x = x * 48271 % 2147483647
        eps.append((x % 2001 - 1000) / 1000 * noise)
    sents.append(eps)

def forward(eps, knock, patch):
    off = lambda h: h in knock or h in patch
    d = [h for h, k in heads if k == 'dup']
    flag = sum(0 if off(h) else 1 + eps[i] for i, (h, k) in enumerate(heads) if k == 'dup') / len(d)
    q = sum(0 if off(h) else gain_inh * flag * (1 + eps[i]) for i, (h, k) in enumerate(heads) if k == 'inh')
    diff = 2 * (1 / (1 + 2 * math.exp(-q))) - 1
    movers = [h for h, k in heads if k == 'mov']
    missing = sum(1 for h in movers if h in knock) / len(movers)
    total = 0
    for i, (h, k) in enumerate(heads):
        if off(h): continue
        e = 1 + eps[i]
        if k == 'mov': total += w_mov * e * diff
        elif k == 'neg': total -= w_neg * e * diff
        elif k == 'bak': total += (w_idle + w_comp * missing) * e * diff
        elif k == 'oth': total += w_oth * e * diff
    return total

def F(knock=(), patch=()):
    knock, patch, s = set(knock), set(patch), 0
    for eps in sents: s += forward(eps, knock, patch)
    return s / runs
outside = lambda C, K=(): [h for h, _ in heads if h not in C or h in K]
pct = lambda v, d=0: f"{v * 100:.{d}f}%"

def minimality(C, v):
    kinds = sorted({kind[h] for h in C} - {kind[v]}, key=[k for _, k in heads].index)
    mates = [h for h in C if h != v and kind[h] == kind[v]]
    best = 0
    for mask in range(1 << len(kinds)):
        base = []
        for j, k in enumerate(kinds):
            if mask >> j & 1: base += [h for h in C if kind[h] == k]
        for K in (base, base + mates):
            best = max(best, abs(F(outside(C, K + [v])) - F(outside(C, K))))
    return best

base = F()
print(f"mean logit difference F(M) = {base:.2f} over {runs} sentences, {len(heads)} heads")
for h in ids(['mov', 'neg', 'bak', 'oth']): print(f"direct effect on the logits, {h}: {base - F([], [h]):.2f}")
for h in ids(['inh']): print(f"through the mover queries, {h}: {base - F([], [h]):.2f}")
for h in ids(['dup']): print(f"through the inhibitors' values, {h}: {base - F([], [h]):.2f}")
movers, backs = ids(['mov']), ids(['bak'])
print(f"knock out {movers[0]} alone: F = {F([movers[0]]):.2f}")
no_mov = F(movers)
print(f"knock out all movers: F = {no_mov:.2f} (drop {pct((base - no_mov) / base)})")
print(f"knock out movers and backups: F = {F(movers + backs):.2f}")
for name, C in (('full', circuit), ('naive', naive)):
    gap = abs(base - F(outside(C)))
    print(f"faithfulness, {name} circuit: |F(M) - F(C)| = {gap:.2f} ({pct(gap / base)} of F(M))")
print(f"completeness, K = movers: full circuit {abs(F(outside(circuit, movers)) - no_mov):.2f}, naive circuit {abs(F(outside(naive, movers)) - no_mov):.2f}")
per = [(h, minimality(circuit, h)) for h in circuit]
low = per[0]
for p in per:
    if p[1] < low[1]: low = p
print(f"minimality, weakest head {low[0]}: {low[1]:.2f} ({pct(low[1] / base, 1)} of F(M))")
free = minimality(circuit + ['othA'], 'othA')
print(f"minimality, free rider othA added: {free:.2f} ({pct(free / base, 1)} of F(M))")
