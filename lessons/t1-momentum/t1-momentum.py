# Momentum in a toy valley (lesson 1.4): plain steps, momentum, Nesterov, the speed limit and many starts. Standard library only.
import math
lam = (1, 50)                                    # slopes along the floor and across the walls
start, alpha, beta, tol, cap = (10, 1), 0.02, 0.9, 1e-6, 20000

def f(w): return 0.5 * (lam[0] * w[0] * w[0] + lam[1] * w[1] * w[1])

def run(a, b, nesterov=False, st=start):         # PyTorch's form: buffer = b * buffer + gradient; w = w - a * buffer
    w, buf, first, flips, prev = [st[0], st[1]], [0, 0], True, 0, math.copysign(1, st[1])
    f0 = f(w)
    for k in range(1, cap + 1):
        g = [lam[0] * w[0], lam[1] * w[1]]
        d = g
        if b != 0:
            if first: buf, first = [g[0], g[1]], False
            else: buf = [b * buf[0] + g[0], b * buf[1] + g[1]]
            d = [g[0] + b * buf[0], g[1] + b * buf[1]] if nesterov else buf
        w = [w[0] - a * d[0], w[1] - a * d[1]]
        v = f(w)
        if not v < 1e12: return k, 'blows up'
        s = (w[1] > 0) - (w[1] < 0)
        if s != 0 and prev != 0 and s != prev: flips += 1
        if s != 0: prev = s
        if v < tol * f0: return k, 'ok', flips
    return cap, 'not done', flips

def show(r): return f"blows up (step {r[0]})" if r[1] == 'blows up' else ('not done' if r[1] == 'not done' else f"{r[0]:,} steps")

kappa = lam[1] / lam[0]
print(f"slopes {lam[0]} and {lam[1]}: kappa = {kappa:g}")
lim_gd, lim_mom = 2 / lam[1], (2 + 2 * beta) / lam[1]
print(f"speed limit: plain {lim_gd:.3f}, momentum {beta}: {lim_mom:.3f}, {lim_mom / lim_gd:.1f}x higher")
print(f"lr {alpha}: plain {show(run(alpha, 0))}, momentum {beta} {show(run(alpha, beta))}, Nesterov {show(run(alpha, beta, True))}")
for a in (0.06, 0.08):
    print(f"lr {a}: plain {show(run(a, 0))}, momentum {beta} {show(run(a, beta))}")
for b in (0, 0.5, 0.9, 0.99, 0.999):
    r = run(alpha, b)
    print(f"momentum {b}: {show(r)}, crosses the floor line {r[2]:,} times")
a_gd = 2 / (lam[0] + lam[1])
a_m = (2 / (math.sqrt(lam[0]) + math.sqrt(lam[1]))) ** 2
b_m = ((math.sqrt(lam[1]) - math.sqrt(lam[0])) / (math.sqrt(lam[1]) + math.sqrt(lam[0]))) ** 2
need = lambda rate: math.log(math.sqrt(tol)) / math.log(rate)
sk = math.sqrt(kappa)
print(f"best plain lr {a_gd:.4f}: theory {need((kappa - 1) / (kappa + 1)):.1f} steps, run {run(a_gd, 0)[0]}")
print(f"best momentum lr {a_m:.4f}, momentum {b_m:.4f}: theory {need((sk - 1) / (sk + 1)):.1f} steps, run {run(a_m, b_m)[0]}")

x, n, tot_gd, tot_mom, lo, hi = 2024, 20, 0, 0, 1e9, 0          # Park-Miller random starts, the same as the page's
def nxt():
    global x
    x = x * 48271 % 2147483647
    return x / 2147483647
for _ in range(n):
    st = (5 + 10 * nxt(), -2 + 4 * nxt())
    a, b = run(alpha, 0, False, st)[0], run(alpha, beta, False, st)[0]
    tot_gd += a; tot_mom += b; lo = min(lo, a / b); hi = max(hi, a / b)
print(f"{n} random starts: plain {tot_gd / n:.1f} steps on average, momentum {tot_mom / n:.1f}; gain between {lo:.2f}x and {hi:.2f}x")

weights = 16381470720 // 2                        # Qwen3-8B: checkpoint bytes / 2 bytes per BF16 weight
print(f"one buffer per weight: {weights:,} weights = {weights * 2 / 1e9:.2f} GB in BF16, {weights * 4 / 1e9:.2f} GB in FP32")
