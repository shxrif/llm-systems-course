# Low precision without losing updates (lesson 1.11): our own rounding to FP16, BF16 and FP32, made-up gradients and loss
# scaling, a small update added many times, the dynamic scaler's rules, and the Qwen3-8B memory sums. Standard library only; no GPU.
import math

def pm(x): return x * 48271 % 2147483647                     # Park-Miller random numbers, the same as the page's

FMT = {'FP32': (8, 23), 'FP16': (5, 10), 'BF16': (8, 7)}      # exponent bits, mantissa bits
def spec(e, m):
    bias = 2 ** (e - 1) - 1
    emin = 1 - bias
    return {'e': e, 'm': m, 'emin': emin, 'max': (2 - 2.0 ** -m) * 2.0 ** bias, 'minN': 2.0 ** emin, 'minS': 2.0 ** (emin - m)}
F = {k: spec(*v) for k, v in FMT.items()}

def rhe(q):                                                   # round half to even
    fl = math.floor(q); d = q - fl
    return fl if d < 0.5 else fl + 1 if d > 0.5 else (fl if fl % 2 == 0 else fl + 1)
def rnd(x, f):                                                # nearest number the format holds; too big is infinity; tiny is zero
    if x == 0 or math.isinf(x): return x
    a, sg = abs(x), (-1 if x < 0 else 1)
    e = math.floor(math.log2(a))
    if 2.0 ** e > a: e -= 1
    elif 2.0 ** (e + 1) <= a: e += 1
    e = max(e, f['emin'])
    ulp = 2.0 ** (e - f['m'])
    r = rhe(a / ulp) * ulp
    return sg * math.inf if r > f['max'] else sg * r
def sci(x, d=2): return f"{x:.{d}e}"
def show(v): return 'Infinity' if math.isinf(v) else int(v) if v == int(v) else v

for name, f in F.items():
    print(f"{name}: 1 sign, {f['e']} exponent, {f['m']} mantissa bits; largest {sci(f['max'])}, smallest normal {sci(f['minN'])}, smallest nonzero {sci(f['minS'])}")
print(f"FP16 round trips: 65520 -> {show(rnd(65520, F['FP16']))}, 65519 -> {show(rnd(65519, F['FP16']))}, 2^-25 -> {show(rnd(2.0 ** -25, F['FP16']))}, 1.0001 * 2^-25 -> {sci(rnd(1.0001 * 2.0 ** -25, F['FP16']))}")

# made-up gradients: sizes 2^lo to 2^hi, a random mantissa between one and two
n, lo, hi = 20000, -30, 0
x, gs = 7, []
for _ in range(n):
    x = pm(x); e = lo + x % (hi - lo + 1)
    x = pm(x); gs.append((1 + (x % 1000) / 1000) * 2.0 ** e)
print(f"our made-up gradients: {n:,} values, sizes 2^{lo} to 2^{hi}")
for k in (0, 4, 8, 14, 15, 16):
    S = 2.0 ** k; lost = over = lost_bf = 0
    for g in gs:
        v = rnd(g * S, F['FP16'])
        if v == 0: lost += 1
        elif math.isinf(v): over += 1
        if rnd(g * S, F['BF16']) == 0: lost_bf += 1
    print(f"scale 2^{k} = {int(S):,}: FP16 zero {lost / n * 100:.1f}%, FP16 overflow {over / n * 100:.2f}%, BF16 zero {lost_bf / n * 100:.1f}%")

# a weight of one gets the same small update 1000 times
w0, steps = 1.0, 1000
for u in (0.0003, 0.001):
    def run(f):
        w = w0
        for _ in range(steps): w = rnd(w + u, f)
        return w
    w32 = run(F['FP32'])
    print(f"update {u} x {steps:,} from {w0:.1f}: ideal {w0 + steps * u:.4f}, FP32 {w32:.4f}, FP16 {run(F['FP16']):.4f}, BF16 {run(F['BF16']):.4f}, FP32 master then FP16 copy {rnd(w32, F['FP16']):.4f}")
r = {k: 2 ** (F[k]['m'] + 1) for k in ('FP16', 'BF16', 'FP32')}
print(f"ratios weight over update that can vanish: FP16 {r['FP16']:,}, BF16 {r['BF16']:,}, FP32 {r['FP32']:,}")

# the toy of lesson 1.3: 8 examples, two weights w1 = 0.6 and w2 = 0.75; the first gradient and update of w1
x, xs = 1, []
for _ in range(8):
    x = pm(x); xs.append(0.5 + (x % 2001) / 1000)
w1, w2, lr, g1 = 0.6, 0.75, 0.03, 0.0
for xi in xs:
    a = w1 * xi; o = w2 * a; e = o - 1.5 * xi
    g1 += (2 * e / 8) * w2 * xi
print(f"toy of lesson 1.3: weight {w1}, gradient {g1:.4f}, update {abs(lr * g1):.4f}, ratio {w1 / abs(lr * g1):.2f}")

# the dynamic scaler: start 2^16, skip and halve on overflow, double after 2000 good steps in a row; made-up gradient peaks
steps, x, scale, good, skipped, fixed, grew = 20000, 11, 65536, 0, 0, 0, 0
lo = hi = scale
for _ in range(steps):
    x = pm(x); e = -8 + x % 9
    x = pm(x)
    if x % 4000 == 0: e += 4
    p = 2.0 ** e
    if math.isinf(rnd(p * 65536, F['FP16'])): fixed += 1
    if math.isinf(rnd(p * scale, F['FP16'])): skipped += 1; scale *= 0.5; good = 0
    else:
        good += 1
        if good == 2000: scale *= 2; good = 0; grew += 1
    lo, hi = min(lo, scale), max(hi, scale)
print(f"dynamic scale over {steps:,} steps: skipped {skipped}, grew {grew} times, final {int(scale):,}, lowest {int(lo):,}, highest {int(hi):,}; fixed 2^16 would skip {fixed:,}")

# Qwen3-8B: parameters from the saved index (total_size bytes of BF16, two bytes each)
params = 16381470720 // 2
print(f"Qwen3-8B parameters {params:,}; bytes FP32 {(4 + 4 + 8) * params:,}, BF16 mixed {(2 + 2 + 4 + 8) * params:,}, BF16 mixed with FP32 gradients {(2 + 2 + 4 + 4 + 8) * params:,}")
