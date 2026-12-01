# Monitoring and rollout (lesson 10.12): a drift test, how many requests a test needs, a canary on a bad build, and the peeking trap.
# Everything is made up and seeded (Park-Miller random numbers, the same as the page's). Standard library only.
import math

MOD, MUL = 2147483647, 48271
def rng(seed):
    x = seed
    def nxt():
        nonlocal x
        x = x * MUL % MOD
        return x
    return nxt
def unit(nxt): return nxt() / MOD

# ---- drift: prompt length, two-sample Kolmogorov-Smirnov test at the 5% level -------------------------------------------
N, TRIALS = 1000, 200
def window(nxt, n, share):
    out = []
    for _ in range(n):
        if unit(nxt) < share: out.append(600 + math.floor(unit(nxt) * 800))
        else: out.append(50 + math.floor(unit(nxt) * 200) + math.floor(unit(nxt) * 200))
    return out
def ks(a, b):
    a, b = sorted(a), sorted(b)
    n, m, i, j, d = len(a), len(b), 0, 0, 0.0
    while i < n and j < m:
        v = min(a[i], b[j])
        while i < n and a[i] <= v: i += 1
        while j < m and b[j] <= v: j += 1
        d = max(d, abs(i / n - j / m))
    return d
c = math.sqrt(-0.5 * math.log(0.05 / 2))
crit = c * math.sqrt((N + N) / (N * N))
print(f"KS limit for two windows of {N:,}: {crit:.4f} (c = {c:.3f})")
for share in (0, 0.10, 0.03):
    nxt = rng(11 + round(share * 1000))
    flagged = 0
    for _ in range(TRIALS):
        ref = window(nxt, N, 0)
        live = window(nxt, N, share)
        if ks(ref, live) > crit: flagged += 1
    print(f"{share:.0%} of requests carry a pasted document: flagged {flagged} of {TRIALS} windows")

# ---- how many requests per group before a test can tell (80% power, 5% level) --------------------------------------------
Z_ALPHA, Z_POWER = 1.959964, 0.841621
def size(p1, p2): return math.ceil((Z_ALPHA + Z_POWER) ** 2 * (p1 * (1 - p1) + p2 * (1 - p2)) / (p1 - p2) ** 2)
for label, p1, p2 in (('errors 2% to 3%', 0.02, 0.03), ('errors 2% to 6%', 0.02, 0.06), ('thumbs-down 4% to 6%', 0.04, 0.06)):
    print(f"{label}: {size(p1, p2):,} per group")

# ---- canary: 10 requests per second, 5% on the new build, checked every minute --------------------------------------------
def z_test(e1, n1, e0, n0):
    pp = (e1 + e0) / (n1 + n0)
    se = math.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n0))
    return 0 if se == 0 else (e1 / n1 - e0 / n0) / se
def canary_run(nxt, canary_rate, base=0.02, frac=0.05, max_min=30, min_req=100):
    per_min = 10 * 60
    nc = round(per_min * frac)
    n0 = per_min - nc
    ec = e0 = cc = c0 = 0
    for minute in range(1, max_min + 1):
        for _ in range(nc):
            cc += 1
            if unit(nxt) < canary_rate: ec += 1
        for _ in range(n0):
            c0 += 1
            if unit(nxt) < base: e0 += 1
        if cc >= min_req and z_test(ec, cc, e0, c0) > Z_ALPHA: return True, minute
    return False, max_min
def many(rate, seed, trials=100):
    nxt = rng(seed)
    return [canary_run(nxt, rate) for _ in range(trials)]
bad = many(0.06, 3)
good = many(0.02, 4)
mins = sorted(m for s, m in bad if s)
print(f"bad build (6% errors against 2%): stopped in {len(mins)} of 100 runs, median minute {mins[len(mins) // 2]}")
print(f"good build (same 2%): stopped by mistake in {sum(s for s, _ in good)} of 100 runs")

# ---- peeking: two identical versions, ten looks of 200 per group ---------------------------------------------------------
nxt = rng(5)
at_end = at_any = 0
for _ in range(1000):
    ea = eb = n = 0
    any_sig = last = False
    for look in range(10):
        for _ in range(200):
            if unit(nxt) < 0.05: ea += 1
        for _ in range(200):
            if unit(nxt) < 0.05: eb += 1
        n += 200
        last = abs(z_test(ea, n, eb, n)) > Z_ALPHA
        any_sig = any_sig or last
    at_any += any_sig
    at_end += last
print(f"two identical versions, 1,000 runs: a winner at some look in {at_any}, at the last look only in {at_end}")
