# How wrong can the forecast be? (lesson 7.3): where to put pilot runs, and how wide the band is. Standard library only.
# A made-up study, not a measurement: six pilots, 1% noise, a target of 100 billion parameters.
import math

MUL, MOD = 48271, 2147483647                      # Park-Miller random numbers, the same as the page's
x = 7
def u():
    global x
    x = x * MUL % MOD
    return x / MOD
def gauss():                                      # sum of twelve uniforms minus six: mean 0, spread 1
    return sum(u() for _ in range(12)) - 6

N_PILOTS, SD, Z, RUNS, TARGET, LEVEL = 6, 0.01, 1.645, 4000, 11, 90   # 1% noise; z for a 90% two-sided normal band
KAPLAN_ALPHA, KAPLAN_NC = 0.076, 8.8e13           # Kaplan et al., used as a made-up truth for part 1
E, A, ALPHA = 1.69, 406.4, 0.34                   # Hoffmann et al.'s size term, used as a made-up truth for part 2
LN10 = math.log(10)
law = lambda n: KAPLAN_ALPHA * math.log(KAPLAN_NC / n)      # ln of the loss, plain power law
loss = lambda n: E + A / n ** ALPHA                          # the loss, with a floor
def params(n):
    m = n / 1e6
    return f"{m / 1000:.3g} billion" if m >= 1000 else f"{m:.3g} million"

def fit(xs, ys):
    n = len(xs); xb = sum(xs) / n; yb = sum(ys) / n
    sxx = sum((v - xb) ** 2 for v in xs)
    slope = sum((v - xb) * (y - yb) for v, y in zip(xs, ys)) / sxx
    rss = sum((y - (yb + slope * (v - xb))) ** 2 for v, y in zip(xs, ys))
    return xb, yb, sxx, slope, math.sqrt(rss / (n - 2))

designs = [("low cluster", 7, 1), ("wide spread", 7, 2), ("high cluster", 8, 1)]
x0 = TARGET * LN10
costs, rows = [], []
for label, start, span in designs:
    logs = [start + span * k / (N_PILOTS - 1) for k in range(N_PILOTS)]
    ns = [10 ** l for l in logs]; xs = [l * LN10 for l in logs]
    xb, _, sxx, _, _ = fit(xs, [law(n) for n in ns])
    line = math.sqrt(1 / N_PILOTS + (x0 - xb) ** 2 / sxx)
    pred = math.sqrt(1 + line * line)
    hw = Z * SD * pred
    covered, errs = 0, []
    for _ in range(RUNS):
        ys = [law(n) + SD * gauss() for n in ns]
        f = fit(xs, ys)
        e = f[1] + f[3] * (x0 - f[0]) - law(10 ** TARGET) - SD * gauss()   # a new run at the target
        errs.append(abs(e))
        if abs(e) <= Z * f[4] * pred: covered += 1
    errs.sort()
    fh = fit(xs, [math.log(loss(n)) for n in ns])
    truth = loss(10 ** TARGET)
    miss = math.exp(fh[1] + fh[3] * (x0 - fh[0])) / truth - 1
    kn = fit(xs, [math.log(loss(n) - E) for n in ns])
    known = (E + math.exp(kn[1] + kn[3] * (x0 - kn[0]))) / truth - 1
    costs.append(sum(n * n for n in ns))
    rows.append((label, f"{params(ns[0])} to {params(ns[-1])}", (x0 - xb) / LN10, hw * 100, covered, errs[int(0.9 * RUNS)] * 100, miss * 100, abs(known) * 100, logs, xs))
for (label, rng, dist, hw, covered, emp, miss, known, logs, xs), c in zip(rows, costs):
    print(f"{label}: pilots {rng}, target {dist:.2f} decades from the centre, band half-width {hw:.2f}%")
    print(f"{label}: compute {c / costs[0]:.1f}x the low cluster")
    print(f"{label}: the band held a new run in {covered:,} of {RUNS:,} repeats; the middle {LEVEL}% of misses is within {emp:.2f}%")
    print(f"{label}: a straight line misses the target by {miss:.1f}%; with the floor known, by {known:.1f}%")

# backtest on the wide spread: fit the five smallest, predict the largest, no noise
label, _, _, _, _, _, _, _, logs, xs = rows[1]
f = fit(xs[:-1], [math.log(loss(10 ** l)) for l in logs[:-1]])
pred = math.exp(f[1] + f[3] * (xs[-1] - f[0])); truth = loss(10 ** logs[-1])
band = Z * SD * math.sqrt(1 + 1 / 5 + (xs[-1] - f[0]) ** 2 / f[2])
print(f"backtest: predicted {pred:.3f}, true {truth:.3f}, miss {(pred / truth - 1) * 100:.1f}% against a band of {band * 100:.2f}%")
