# Stretching context (lesson 2.11): four ways to make a rotary model read more tokens than it was trained on, on a toy head of
# size 8 and then on Qwen3-8B's head. Standard library only.
import math

MUL, MOD = 48271, 2147483647                         # Park-Miller random numbers, the same as the page's
def lcg(seed):
    x = seed
    def nxt():
        nonlocal x
        x = x * MUL % MOD
        return x
    return nxt

def f(x, d): return f"{x + 0:.{d}f}"
def fmt_int(n): return f"{round(n):,}"

METHODS = [("none", "no change"), ("pi", "interpolation (PI)"), ("ntk", "NTK-aware"), ("yarn", "by parts (YaRN)")]

def fcd(rot, dim, base, L):                          # the saved vLLM / Transformers formula: the pair that makes `rot` turns in L tokens
    return dim * math.log(L / (rot * 2 * math.pi)) / (2 * math.log(base))

def setup(dim, base, L, s, beta_fast, beta_slow):
    P = dim // 2
    th = [base ** (-(2 * i) / dim) for i in range(P)]
    turns = [L * t / (2 * math.pi) for t in th]
    low = max(math.floor(fcd(beta_fast, dim, base, L)), 0)
    high = min(math.ceil(fcd(beta_slow, dim, base, L)), dim - 1)
    top = high + 0.001 if low == high else high
    keep = [1 - min(1, max(0, (i - low) / (top - low))) for i in range(P)]   # 1 = keep the angle, 0 = stretch by s
    nb = base * s ** (dim / (dim - 2))
    ang = {"none": th, "pi": [t / s for t in th], "ntk": [nb ** (-(2 * i) / dim) for i in range(P)],
           "yarn": [t / s * (1 - keep[i]) + t * keep[i] for i, t in enumerate(th)]}
    Lx = L * s
    res = {}
    for k, _ in METHODS:
        ratio = [t / th[i] for i, t in enumerate(ang[k])]
        over = [Lx * t / (2 * math.pi) / turns[i] if turns[i] < 1 else 0 for i, t in enumerate(ang[k])]
        res[k] = (ratio, sum(1 for x in over if x > 1 + 1e-9), max([1] + over), over.index(max(over)))
    return dict(P=P, th=th, turns=turns, low=low, high=high, keep=keep, nb=nb, ang=ang, res=res, Lx=Lx,
                slow=sum(1 for r in turns if r < 1), fast=sum(1 for r in turns if r > beta_fast),
                n_keep=sum(1 for x in keep if x == 1), n_stretch=sum(1 for x in keep if x == 0))

def mscale_of(s): return 1 if s <= 1 else 0.1 * math.log(s) + 1

DIM, BASE, L, S, BF, BS, SEED, DRAWS = 8, 100, 32, 4, 4, 1, 7, 500
t = setup(DIM, BASE, L, S, BF, BS)
nxt = lcg(SEED)
draw = lambda: nxt() % 7 - 3
tot = {k: 0.0 for k, _ in METHODS}
for _ in range(DRAWS):
    q = [draw() for _ in range(DIM)]
    k = [draw() for _ in range(DIM)]
    ab = [(q[2 * i] * k[2 * i] + q[2 * i + 1] * k[2 * i + 1], q[2 * i + 1] * k[2 * i] - q[2 * i] * k[2 * i + 1]) for i in range(t["P"])]
    for m, _ in METHODS:
        sc = lambda d: sum(a * math.cos(d * t["ang"][m][i]) - b * math.sin(d * t["ang"][m][i]) for i, (a, b) in enumerate(ab))
        tot[m] += abs(sc(1) - sc(0))

print(f"toy head of size {DIM}: {t['P']} pairs, base {BASE}; trained on {L} tokens, stretched by {S} to {t['Lx']}")
print(f"turns each pair makes within {L} tokens: {' '.join(f(x, 2) for x in t['turns'])}")
for m, name in METHODS:
    print(f"{name}: angle per token against the original {' '.join(f(x, 3) for x in t['res'][m][0])} | pairs past their trained angles at {t['Lx']} tokens: {t['res'][m][1]}")
print(f"by-parts bounds: pair {t['low']} and below keep their angle, pair {t['high']} and above are stretched, kept share per pair {' '.join(f(x, 2) for x in t['keep'])}")
print(f"mean |score at distance 1 - score at distance 0| over {DRAWS} random q and k: " + ", ".join(f"{name} {f(tot[m] / DRAWS, 3)}" for m, name in METHODS))

head_dim, theta, max_pos = 128, 1000000, 40960       # from Qwen3-8B's config.json
orig, factor, beta_fast = 32768, 4, 32               # from the model card: "factor": 4.0, original length 32768; 32 is the saved code's default
w = setup(head_dim, theta, orig, factor, beta_fast, 1)
wave0 = 2 * math.pi / w["th"][0]
n_mix = w["P"] - w["n_keep"] - w["n_stretch"]
r = w["res"]
ms = mscale_of(factor)
hf = max_pos / orig
print(f"Qwen3-8B: {w['P']} pairs per head, trained on {fmt_int(orig)} tokens: {w['slow']} pairs turn less than once, {w['fast']} turn more than {beta_fast} times")
print(f"pair 0 needs {f(wave0, 2)} tokens per turn; with interpolation (PI) {f(wave0 * factor, 2)}; the last position {fmt_int(w['Lx'] - 1)} becomes {f((w['Lx'] - 1) / factor, 2)}")
print(f"NTK-aware base: {fmt_int(theta)} x {factor}^({head_dim}/{head_dim - 2}) = {fmt_int(w['nb'])}")
print(f"by-parts bounds: low {w['low']}, high {w['high']}: {w['n_keep']} pairs keep their angle, {n_mix} are mixed, {w['n_stretch']} are stretched by {factor}")
print(f"pairs past their trained angles at {fmt_int(w['Lx'])} tokens: none {r['none'][1]}, PI {r['pi'][1]}, NTK-aware {r['ntk'][1]}, by parts {r['yarn'][1]}")
print(f"NTK-aware worst case: pair {r['ntk'][3]} makes {f(r['ntk'][2], 2)} times its trained turns")
print(f"attention factor 0.1 ln({factor}) + 1 = {f(ms, 4)}, scores times {f(ms * ms, 4)}; at factor 8 it is {f(mscale_of(8), 3)}")
print(f"Transformers v4.51.0 with the model's {fmt_int(max_pos)} limit reads the factor as {f(hf, 2)} and the attention factor as {f(mscale_of(hf), 4)}")
print(f"vLLM NTK type: pair 0 angle times {f(factor ** (-2 / head_dim), 4)} (the paper's formula leaves it unchanged)")
