# Number formats for Qwen3-8B (lesson 0.7): decode a pattern, round to a grid, see range and precision. Standard library only.
import math

# name: (exponent bits, mantissa bits, bias, largest exponent, mantissa patterns lost at the top)
FORMS = {
    "FP32": (8, 23, 127, 127, 0), "BF16": (8, 7, 127, 127, 0), "FP16": (5, 10, 15, 15, 0),
    "E4M3": (4, 3, 7, 8, 1), "E5M2": (5, 2, 15, 15, 0), "E2M1": (2, 1, 1, 2, 0),
}
def largest(f): e, m, b, emax, loss = FORMS[f]; return (2 - (1 + loss) * 2.0 ** -m) * 2.0 ** emax
def smallest_normal(f): e, m, b, emax, loss = FORMS[f]; return 2.0 ** (1 - b)
def smallest_sub(f): e, m, b, emax, loss = FORMS[f]; return 2.0 ** (1 - b - m)
def decode(f, sign, ex, mant):
    e, m, b, emax, loss = FORMS[f]
    v = (mant / 2 ** m) * 2.0 ** (1 - b) if ex == 0 else (1 + mant / 2 ** m) * 2.0 ** (ex - b)
    return -v if sign else v
def binade(a):                                     # a = t * 2**e with 1 <= t < 2, found by halving and doubling (exact)
    t, e = a, 0
    while t >= 2: t /= 2; e += 1
    while t < 1: t *= 2; e -= 1
    return e
def gap(f, x): e, m, b, emax, loss = FORMS[f]; return 2.0 ** (max(binade(abs(x)), 1 - b) - m)
def quant(f, x):                                   # round to the nearest value on the grid; ties go up in size; too big is clamped
    if x == 0: return 0, "ok"
    a = abs(x); step = gap(f, a)
    v = math.floor(a / step + 0.5) * step; status = "ok"
    if v > largest(f): v = largest(f); status = "over"
    if v == 0: status = "lost"
    return (-v if x < 0 else v), status
def levels(f):
    e, m, b, emax, loss = FORMS[f]
    out = {0.0}
    for ex in range(2 ** e):
        for mt in range(2 ** m):
            v = decode(f, 0, ex, mt)
            if v <= largest(f): out.add(v)
    return sorted(out)

def sci(x): m, e = f"{x:.1e}".split("e"); return f"{m}e{int(e)}"
def fmt_num(x):
    if x == 0: return "0"
    a = abs(x)
    if a >= 1e5 or a < 1e-3: return sci(x)
    return f"{int(x):,}" if x == int(x) else f"{x:.3g}"
def pct(x):
    if x >= 0.1: return f"{x * 100:.0f}%"
    return f"{x * 100:.1f}%" if x >= 0.001 else sci(x * 100) + "%"

seed = 7
def bell(n, s=7):                                  # Park-Miller; four uniform numbers summed, centred, scaled
    x = s
    def u():
        nonlocal x
        x = x * 48271 % 2147483647
        return x / 2147483647
    return [(u() + u() + u() + u() - 2) * 0.5 for _ in range(n)]
def amax(a):
    m = 0.0
    for v in a: m = max(m, abs(v))
    return m
def rel_err(x, q):
    num = 0.0; den = 0.0
    for v, w in zip(x, q): num += (v - w) * (v - w)
    for v in x: den += v * v
    return math.sqrt(num / den)
def quant_all(f, a):
    r = [quant(f, v) for v in a]
    return [v for v, s in r], sum(1 for v, s in r if s == "lost")
def scaled(f, a, group, scale_of):
    q = []; lost = 0
    for i in range(0, len(a), group):
        g = a[i:i + group]; s = scale_of(amax(g))
        for v in g:
            w, st = quant(f, v / s)
            if st == "lost": lost += 1
            q.append(w * s)
    return q, lost
def pow2floor(x): return 2.0 ** binade(x)

print(f"E4M3 pattern 0 1000 101 decodes to {decode('E4M3', 0, 8, 5)}")
for f in ("FP16", "BF16"):
    print(f"{f}: largest {fmt_num(largest(f))}, smallest value {fmt_num(smallest_sub(f))}, gap at one {fmt_num(gap(f, 1))}")
print(f"near 1,000: gap FP16 {fmt_num(gap('FP16', 1000))}, BF16 {fmt_num(gap('BF16', 1000))}; 1001 is stored as {fmt_num(quant('FP16', 1001)[0])} in FP16 and {fmt_num(quant('BF16', 1001)[0])} in BF16")
for x in (0.1, 1001, 70000, 0.00000001):
    print(f"{fmt_num(x)}: " + ", ".join(f"{f} {fmt_num(quant(f, x)[0])} {quant(f, x)[1]}" for f in ("FP16", "BF16", "E4M3", "E5M2")))
x = bell(1024)
print("relative error of 1,024 seeded values: " + ", ".join(f"{f} {sci(rel_err(x, quant_all(f, x)[0]))}" for f in FORMS))
for mult in (0.0003, 1, 3000):
    y = [v * mult for v in x]
    plain, lost = quant_all("E4M3", y)
    sc, lost2 = scaled("E4M3", y, len(y), lambda m: m / largest("E4M3"))
    print(f"E4M3, values times {mult}: error without a scale {pct(rel_err(y, plain))}, with a scale {pct(rel_err(y, sc))}, scale {sci(amax(y) / largest('E4M3'))}")
t = bell(256, seed + 1)
t[100] *= 40
lv = levels("E2M1")
print(f"E2M1 values: {', '.join(fmt_num(v) for v in lv)}; {len(set(lv + [-v for v in lv]))} different values in {2 ** 4} codes")
big = largest("E2M1")
one, l1 = scaled("E2M1", t, len(t), lambda m: m / big)
mx, l2 = scaled("E2M1", t, 32, lambda m: pow2floor(m) / 4)
nv, l3 = scaled("E2M1", t, 16, lambda m: m / big)
print(f"E2M1 on 256 seeded values with one planted outlier: one scale error {pct(rel_err(t, one))} ({l1} zeros), blocks of 32 with a power-of-two scale {pct(rel_err(t, mx))} ({l2} zeros), blocks of 16 {pct(rel_err(t, nv))} ({l3} zeros)")
total = 16381470720
params = total // 2
print(f"Qwen3-8B: {params:,} parameters; " + ", ".join(f"{n} {params * b / 8 / 1e9:.2f} GB" for n, b in (("FP32", 32), ("BF16", 16), ("FP8", 8), ("4-bit with a scale per 16", 4 + 8 / 16), ("4-bit with a scale per 32", 4 + 8 / 32))))
