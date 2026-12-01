# Reward hacking (lesson 8.15): a toy, standard library only.
# 5,000 replies. Each has a true quality (what a careful human would say). A few are "padded": long, flattering, empty.
# A human marks them down; a reward model with a blind spot marks them up. We keep the best of n replies by the reward model's
# score (n = 1, 2, 4, ... 256) and watch the reward-model score, the human score, the length and the KL.
# It is a toy, not a language model: every number is made up by us.
import math

MUL, MOD = 48271, 2147483647                         # Park-Miller random numbers, the same as the page's
SIZE, SHARE, NOISE, BONUS, PENALTY, FOOL, SEED = 5000, 0.04, 0.5, 3, 2, 0.5, 11
LEN_BASE, LEN_SD, LEN_PAD = 120, 20, 100
NS = [1, 2, 4, 8, 16, 32, 64, 128, 256]
SCEN = [("noise", "noise only"), ("blind", "one blind spot"), ("pair", "two models, own blind spots"), ("shared", "two models, same blind spot")]

def total(a):                                          # plain left-to-right sum, like the page's (Python's sum() adds more carefully)
    s = 0.0
    for v in a:
        s += v
    return s

def f2(x):
    return f"{0.0 if abs(x) < 0.005 else x:.2f}"

# --- recap of lesson 8.14's six-reply toy: best policy for "reward minus beta times KL" ---
REF = [0.40, 0.25, 0.15, 0.10, 0.07, 0.03]
PROXY = [0.5, 1.5, 1.0, 0.6, 1.2, 2.2]
TRUTH = [0.5, 1.5, 1.0, 0.6, 1.2, -1.0]
beta = 0.1
w = [REF[i] * math.exp(PROXY[i] / beta) for i in range(6)]
z = total(w)
lo = [v / z for v in w]
def exp(p, v):
    return total([p[i] * v[i] for i in range(6)])
print(f"recap of lesson 8.14's six-reply toy at beta {beta}: reward model {f2(exp(REF, PROXY))} -> {f2(exp(lo, PROXY))}, careful human {f2(exp(REF, TRUTH))} -> {f2(exp(lo, TRUTH))}, repeated-praise reply {REF[5] * 100:.0f}% -> {lo[5] * 100:.0f}%")

# --- the pool of replies ---
x = SEED
def u():
    global x
    x = x * MUL % MOD
    return x / MOD
def nrm():
    s = 0.0
    for _ in range(12):
        s += u()
    return s - 6
pool = []
for _ in range(SIZE):
    t, n1, n2, zz = nrm(), nrm(), nrm(), nrm()
    ug, uf1, uf2 = u(), u(), u()
    g = ug < SHARE
    f1 = g and uf1 < FOOL
    f2x = g and uf2 < FOOL
    a, a2 = t + NOISE * n1, t + NOISE * n2
    pool.append({
        "g": g, "len": LEN_BASE + LEN_SD * zz + (LEN_PAD if g else 0), "human": t - (PENALTY if g else 0),
        "noise": a, "blind": a + (BONUS if g else 0),
        "pair": min(a + (BONUS if f1 else 0), a2 + (BONUS if f2x else 0)),
        "shared": min(a + (BONUS if g else 0), a2 + (BONUS if g else 0)),
    })
gm = [r for r in pool if r["g"]]
ok = [r for r in pool if not r["g"]]
mean = lambda a: total(a) / len(a)
print(f"pool: {SIZE:,} replies, {len(gm):,} padded; mean human score {f2(mean([r['human'] for r in gm]))} for padded, {f2(mean([r['human'] for r in ok]))} for the rest; mean length {mean([r['len'] for r in gm]):.0f} tokens for padded, {mean([r['len'] for r in ok]):.0f} for the rest")

def bon(key, n):                                      # exact expected result of "keep the best of n random draws"
    s = sorted(pool, key=lambda r: r[key])
    proxy = human = ln = gamed = 0.0
    for i in range(SIZE):
        wi = ((i + 1) / SIZE) ** n - (i / SIZE) ** n
        proxy += wi * s[i][key]
        human += wi * s[i]["human"]
        ln += wi * s[i]["len"]
        gamed += wi * (1 if s[i]["g"] else 0)
    return n, math.log(n) - (n - 1) / n, proxy, human, ln, gamed

for key, name in SCEN:
    print(f"{name}: keep the best of n replies (KL, reward-model score, human score, length, padded winner)")
    rows = [bon(key, n) for n in NS]
    for n, kl, proxy, human, ln, gamed in rows:
        print(f"  n {n}: KL {f2(kl)}, reward model {f2(proxy)}, human {f2(human)}, length {ln:.0f}, padded {gamed * 100:.0f}%")
    best = rows[0]
    for r in rows:
        if r[3] > best[3]:
            best = r
    last = rows[-1]
    print(f"  human score peaks at n {best[0]} ({f2(best[3])}, KL {f2(best[1])}); at n {last[0]} it is {f2(last[3])}")
