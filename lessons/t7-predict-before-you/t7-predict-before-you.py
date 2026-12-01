# Predict before you pay (lesson 7.1): pilot runs, a line in log-log space, a forecast, and what a floor does to it. Standard library only.
import math, re

alpha, nc = 0.076, 8.8e13          # Kaplan et al. (arXiv 2001.08361) fitted values for loss against non-embedding parameters
pilots, big, tokens = [1e6, 1e7, 1e8], 1e11, 1e10
noise, floor, trials = 0.02, 2.5, 20

def sci(n):
    e = math.floor(math.log10(n))
    return re.sub(r"\.0$", "", f"{n / 10 ** e:.1f}") + f" × 10^{e}"

for n in pilots:
    print(f"pilot N = {int(n):,}: cost {sci(6 * n * tokens)} FLOPs, {n / big * 100:.3f}% of the big run")
print(f"pilots together: {sum(pilots) / big * 100:.3f}% of the big run ({sci(6 * big * tokens)} FLOPs)")

def power(n):
    return (nc / n) ** alpha

truth = {"clean": power, "floor": lambda n: floor + power(n)}

def rng(seed):
    x = seed
    def nxt():
        nonlocal x
        x = x * 48271 % 2147483647
        return x / 2147483647
    return nxt

def fit(xs, ys):
    n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(xs, ys)); sxx = sum((a - mx) ** 2 for a in xs)
    return sxy / sxx, my - sxy / sxx * mx

def world(name, seed):
    t = truth[name]; r = rng(seed)
    losses = [t(n) * (1 + noise * (r() - 0.5)) for n in pilots]
    slope, icpt = fit([math.log(n) for n in pilots], [math.log(y) for y in losses])
    pred = math.exp(icpt + slope * math.log(big))
    s2, i2 = fit([math.log(n) for n in pilots[:2]], [math.log(y) for y in losses[:2]])
    back = math.exp(i2 + s2 * math.log(pilots[-1]))
    return losses, slope, pred, t(big), (pred / t(big) - 1) * 100, back, (back / losses[-1] - 1) * 100

for name in ("clean", "floor"):
    losses, slope, pred, tb, miss, back, bmiss = world(name, 11)
    for n, y in zip(pilots, losses):
        print(f"{name} N = {int(n):,}: loss {y:.3f}")
    print(f"{name} fit: exponent {slope:.3f}; forecast at {int(big):,}: {pred:.3f}; true {tb:.3f}; miss {miss:+.1f}%")
    print(f"{name} gain over the largest pilot: forecast {(1 - pred / losses[-1]) * 100:.1f}%, true {(1 - tb / truth[name](pilots[-1])) * 100:.1f}%")
    print(f"{name} backtest: two smallest forecast {back:.3f} for N = {int(pilots[-1]):,}, saw {losses[-1]:.3f}, miss {bmiss:+.1f}%")
    ms = [world(name, k * 7919 + 11)[4] for k in range(1, trials + 1)]
    print(f"{name} over {trials} repeats: mean miss {sum(ms) / trials:+.1f}%, mean size of miss {sum(abs(m) for m in ms) / trials:.1f}%, worst {max(abs(m) for m in ms):.1f}%, too hopeful {sum(m < 0 for m in ms)} of {trials}")
