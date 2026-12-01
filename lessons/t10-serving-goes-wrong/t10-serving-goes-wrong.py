# Lesson 10.12a: three small toys about serving failures, all made up and seeded. Nothing here ran on a GPU or measured a real service.
# Random numbers: Park-Miller, x = x * 48271 % 2147483647, the same as the page's. Standard library only.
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

# ---- A: sticky routing. A share p of requests goes to the wrong pool; 10,000 users send 5 requests each ----------------------
USERS, PER = 10000, 5
print(f"routing toy: {USERS:,} users, {PER} requests each")
for idx, p in enumerate((0.008, 0.16)):
    nxt = rng(21 + idx)
    iu = ir = su = sr = 0
    for _ in range(USERS):
        bad = 0
        for _ in range(PER):
            if unit(nxt) < p: bad += 1
        if bad: iu += 1
        ir += bad
    for _ in range(USERS):
        if unit(nxt) < p:
            su += 1
            sr += PER
    print(f"misrouted {p:.1%} of requests: a coin per request hit {iu:,} users ({ir:,} bad requests), sticky routing hit {su:,} users ({sr:,} bad requests)")

# ---- B: a sampler fault at one batch size out of 64, on very confident steps ---------------------------------------------------
TOP, TAIL, BATCHES, BAD, STEPS, REPLIES = 0.999, [0.0004, 0.0003, 0.0002, 0.0001], 64, 37, 200, 1000
def pick(u, probs):
    tot = 0.0
    for p in probs: tot += p
    t, c = u * tot, 0.0
    for i, p in enumerate(probs):
        c += p
        if t < c: return i
    return len(probs) - 1
def run(buggy):
    nxt = rng(9)
    wrong = 0
    for _ in range(REPLIES):
        bad = False
        for _ in range(STEPS):
            b = 1 + math.floor(unit(nxt) * BATCHES)
            u = unit(nxt)
            if buggy and b == BAD:
                bad = True   # the best token is gone, so every token left is a wrong one
            elif pick(u, [TOP] + TAIL) > 0:
                bad = True
        if bad: wrong += 1
    return wrong
q0 = 1 - TOP
q1 = (1 - 1 / BATCHES) * q0 + 1 / BATCHES
print(f"sampler toy, {STEPS}-token replies: a wrong token in {run(False)} of {REPLIES:,} replies without the fault, {run(True)} with it")
print(f"closed form: {1 - (1 - q0) ** STEPS:.1%} without the fault, {1 - (1 - q1) ** STEPS:.1%} with it")

# ---- C: a health probe that waits in the request queue. probe every 10 s, timeout 5 s, killed after 3 misses in a row ----------
EVERY, TIMEOUT, MISSES = 10, 5, 3
for mean in (1, 2, 4):
    miss = math.exp(-TIMEOUT / mean)
    kill = miss ** MISSES
    secs = EVERY / kill
    print(f"average probe wait {mean} s: a probe misses {miss:.1%} of the time; a healthy pod is killed about once in {math.floor(secs + 0.5):,} s")

# ---- the Microsoft counts (Table 4), as shares of all incidents ----------------------------------------------------------------
TOTAL = 156
for name, n in (("infrastructure", 31), ("model configuration", 25), ("inference engine", 94), ("operational", 6)):
    print(f"{name}: {n} of {TOTAL} incidents ({n / TOTAL:.1%})")
print(f"timeouts: {round(94 * 0.40)} incidents, {94 * 0.40 / TOTAL:.1%} of all")
