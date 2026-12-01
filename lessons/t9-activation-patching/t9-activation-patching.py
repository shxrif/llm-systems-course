# Activation patching (lesson 9.14): a three-node gate and the small network of lesson 9.2, patched in both directions
# and scored; then the probability example and the cost of a sweep. Standard library only.
import math

gain, bias = 6, -2                                       # the gate's logit difference is gain * c + bias
clean_in, corrupt_in = [1, 1], [0, 0]

def gate_run(kind, inp, patch=None):                     # patch = (node, value) overwrites that node's output
    out = {}
    for name, v in (('a', inp[0]), ('b', inp[1])):
        out[name] = patch[1] if patch and patch[0] == name else v
    c = max(0, out['a'] + out['b'] - 1) if kind == 'and' else min(1, out['a'] + out['b'])
    if patch and patch[0] == 'c': c = patch[1]
    out['c'] = c
    return gain * c + bias, out

def restored(ld, hi, lo): return (ld - lo) / (hi - lo)   # denoising: share of the gap crossed
def broken(ld, hi, lo): return (hi - ld) / (hi - lo)     # noising: share of the behaviour lost
f2 = lambda x: f"{x:.2f}"

for kind in ('and', 'or'):
    hi, cc = gate_run(kind, clean_in)
    lo, ck = gate_run(kind, corrupt_in)
    den = {n: restored(gate_run(kind, corrupt_in, (n, cc[n]))[0], hi, lo) for n in 'abc'}
    noi = {n: broken(gate_run(kind, clean_in, (n, ck[n]))[0], hi, lo) for n in 'abc'}
    show = lambda d: ' '.join(f"{n} {f2(d[n])}" for n in 'abc')
    print(f"{kind.upper()} gate: logit difference {hi} clean and {lo} corrupt; denoise {show(den)}; noise {show(noi)}")
    if kind == 'and': zero_and = broken(gate_run(kind, clean_in, ('a', 0))[0], hi, lo)
    else: zero_or = broken(gate_run(kind, clean_in, ('a', 0))[0], hi, lo)
print(f"zero a in the clean run: the AND gate loses {f2(zero_and)}, the OR gate loses {f2(zero_or)}")

seed, width, spread, shift = 3, 4, 7, 3                  # Park-Miller random whole numbers, the same as lesson 9.2
x = seed
W = []
for _ in range(3):
    M = []
    for _ in range(width):
        r = []
        for _ in range(width):
            x = x * 48271 % 2147483647
            r.append(x % spread - shift)
        M.append(r)
    W.append(M)
matvec = lambda M, v: [sum(w * a for w, a in zip(r, v)) for r in M]
relu = lambda v: [max(0, a) for a in v]

def net(inp, patch=None):                                # patch = (layer, index or None, source vector)
    def hook(name, out):
        if patch and patch[0] == name:
            return list(patch[2]) if patch[1] is None else [patch[2][i] if i == patch[1] else a for i, a in enumerate(out)]
        return out
    h1 = hook('l1', relu(matvec(W[0], inp)))
    d = hook('l2', relu(matvec(W[1], h1)))
    y = matvec(W[2], [a + b for a, b in zip(h1, d)])
    return y, {'l1': h1, 'l2': d}

ld = lambda y: y[0] - y[1]
clean_n, corrupt_n = [2, -1, 3, 1], [-1, 3, 1, 2]
yc, cc = net(clean_n); yk, ck = net(corrupt_n)
hi, lo = ld(yc), ld(yk)
print(f"toy network: logit difference {hi} clean and {lo} corrupt, a gap of {hi - lo}")
rows = [(L, i, restored(ld(net(corrupt_n, (L, i, cc[L]))[0]), hi, lo), broken(ld(net(clean_n, (L, i, ck[L]))[0]), hi, lo)) for L in ('l1', 'l2') for i in range(width)]
col = lambda L, k: ', '.join(f2(r[k]) for r in rows if r[0] == L)
print(f"denoise l1 [{col('l1', 2)}], l2 [{col('l2', 2)}]")
print(f"noise l1 [{col('l1', 3)}], l2 [{col('l2', 3)}]")
all_den = restored(ld(net(corrupt_n, ('l2', None, cc['l2']))[0]), hi, lo)
all_noi = broken(ld(net(clean_n, ('l2', None, ck['l2']))[0]), hi, lo)
print(f"whole l2: denoise {f2(all_den)}, noise {f2(all_noi)}; the four single denoise scores add to {f2(sum(r[2] for r in rows if r[0] == 'l2'))}")
over = sum(1 for r in rows if r[2] > 1 or r[3] > 1)
under = sum(1 for r in rows if r[2] < 0 or r[3] < 0)
differ = sum(1 for r in rows if f2(r[2]) != f2(r[3]))
print(f"out of range: {over} of {len(rows)} neurons score above 1 in some direction, {under} below 0; {differ} differ between directions")

add, low_base, high_base = 2, -4, 0
p = lambda v: 100 / (1 + math.exp(-v))
print(f"probability: {add} more logit points from {low_base} moves it {p(low_base):.1f} to {p(low_base + add):.1f}, {p(low_base + add) - p(low_base):.1f} points; from {high_base} it moves {p(high_base):.1f} to {p(high_base + add):.1f}, {p(high_base + add) - p(high_base):.1f} points")

layers, heads, tokens, base = 12, 12, 16, 2              # GPT-2 small config.json; the prompt length is our choice
resid, head_runs = layers * tokens, layers * heads * tokens
print(f"sweep: {resid} residual-stream patches, {head_runs} head patches, {base + resid + head_runs} runs in all")
