# Is the reward model any good? (lesson 8.10): a toy reward model scores seeded preference pairs.
# We cut the accuracy into slices, put error bars on it, build a reliability table and fit a temperature.
# Standard library only. The numbers are computed in this toy, not measured on any real model.
import math

MUL, MOD = 48271, 2147483647
SLICES = [("chat", "easy chat", 200, 1.4), ("code", "code and maths", 120, 0.9), ("safety", "safety", 100, 0.7), ("hard", "hard chat", 80, 0.0)]
VAL_SCALE, LONG_SHARE, LEN_BIAS, NOISE_UNIFORMS = 2, 0.7, 0.5, 12
K, Z, BINS, TARGET = 4, 1.96, 10, 0.05
T_FROM, T_TO, T_PER = 50, 800, 100

def make_rng(seed):                 # Park-Miller, a number in (0, 1) each call; the same as the page's
    state = [seed]
    def nxt():
        state[0] = state[0] * MUL % MOD
        return state[0] / MOD
    return nxt

def gen(seed, scale):
    u = make_rng(seed)
    out = []
    for sid, _, n, mu in SLICES:
        for _ in range(n * scale):
            longer = u() < LONG_SHARE
            noise = 0.0
            for _ in range(NOISE_UNIFORMS):
                noise += u()
            noise -= NOISE_UNIFORMS / 2
            out.append((sid, longer, mu + (LEN_BIAS if longer else -LEN_BIAS) + noise))
    return out

def sig(x):
    return 1 / (1 + math.exp(-x))

def acc(ps):
    return sum(1 for p in ps if p[2] > 0) / len(ps)

def half(p, n):
    return Z * math.sqrt(p * (1 - p) / n)

def need_n(p, h):
    return math.ceil(Z * Z * p * (1 - p) / (h * h))

def reliability(ps, T):
    bins = [[0, 0.0, 0] for _ in range(BINS)]
    for p in ps:
        c = sig(K * abs(p[2]) / T)
        b = min(BINS - 1, math.floor((c - 0.5) * 2 * BINS))
        bins[b][0] += 1
        bins[b][1] += c
        bins[b][2] += 1 if p[2] > 0 else 0
    n = len(ps)
    rows = []
    ece = 0.0
    for i, (cnt, conf, right) in enumerate(bins):
        a = right / cnt if cnt else 0
        c = conf / cnt if cnt else 0
        rows.append((0.5 + i / (2 * BINS), cnt, c, a))
        ece += cnt / n * abs(a - c)
    mean_conf = sum(sig(K * abs(p[2]) / T) for p in ps) / n
    return rows, ece, mean_conf

def nll(ps, T):
    return sum(math.log(1 + math.exp(-K * p[2] / T)) for p in ps) / len(ps)

def fit_t(ps):
    best = None
    for j in range(T_FROM, T_TO + 1):
        T = j / T_PER
        v = nll(ps, T)
        if best is None or v < best[1]:
            best = (T, v)
    return best

test, val = gen(11, 1), gen(23, VAL_SCALE)
n = len(test)
overall = acc(test)
print(f"test pairs: {n}, overall accuracy {overall * 100:.1f}%, 95% interval plus or minus {half(overall, n) * 100:.1f} points")
for sid, label, _, _ in SLICES:
    ps = [p for p in test if p[0] == sid]
    a = acc(ps)
    print(f"{label}: {len(ps)} pairs, accuracy {a * 100:.1f}%, plus or minus {half(a, len(ps)) * 100:.1f} points, pairs needed for plus or minus {TARGET * 100:.0f} points: {need_n(a, TARGET)}")
lg = [p for p in test if p[1]]
sh = [p for p in test if not p[1]]
print(f"chosen answer longer: {len(lg)} pairs, accuracy {acc(lg) * 100:.1f}%; chosen answer shorter: {len(sh)} pairs, accuracy {acc(sh) * 100:.1f}%")
rows, ece_before, _ = reliability(test, 1)
for lo, cnt, c, a in rows:
    print(f"confidence bin from {lo:.2f}: {cnt} pairs, confidence {c:.3f}, accuracy {a:.3f}")
T, _ = fit_t(val)
rows2, ece_after, _ = reliability(test, T)
print(f"calibration error before scaling: {ece_before:.3f}")
print(f"fitted temperature {T:.2f} on {len(val)} validation pairs")
print(f"calibration error after scaling: {ece_after:.3f}, accuracy after scaling {acc(test) * 100:.1f}%")
hp = [p for p in test if p[0] == "hard"]
_, _, c1 = reliability(hp, 1)
_, _, c2 = reliability(hp, T)
print(f"hard chat: accuracy {acc(hp) * 100:.1f}%, mean confidence {c1 * 100:.1f}% before scaling, {c2 * 100:.1f}% after")
