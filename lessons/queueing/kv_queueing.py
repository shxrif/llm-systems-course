# Lesson 5.15: why p99 explodes near full load. One server (M/M/1): requests arrive at random,
# lam per second; the server finishes MU per second on average, one at a time.
import math

MU, TAIL = 10, 100                       # TAIL = 100: the p99 is the slowest 1 request in 100
LOADS = [0.5, 0.8, 0.9, 0.95, 0.99]
N, SEED, RHO, EVERY = 100_000, 1, 0.9, 0.1


def fmt_time(s):
    if s < 1:
        return f"{math.floor(s * 1000 + 0.5)} ms"
    return f"{s:.2f} s" if s < 10 else f"{s:.1f} s"


def pct(x):
    return f"{math.floor(x * 100 + 0.5)}%"


# The formulas (Zukerman, M/M/1) and the two p99s derived from them
for rho in LOADS:
    gap = MU - rho * MU                  # mu - lambda
    W, Wq = 1 / gap, rho / gap           # time in system, wait in queue
    L, Lq = rho / (1 - rho), rho * rho / (1 - rho)
    p99, p99q = math.log(TAIL) / gap, math.log(rho * TAIL) / gap
    print(f"{pct(rho)} load: Wq {fmt_time(Wq)}, W {fmt_time(W)}, Lq {Lq:.2f}, L {L:.2f}, "
          f"p99 {fmt_time(p99)}, p99 wait {fmt_time(p99q)}")


def mulberry32(seed):                    # the same small random generator as math.js
    state = seed & 0xFFFFFFFF

    def rnd():
        nonlocal state
        state = (state + 0x6D2B79F5) & 0xFFFFFFFF
        t = ((state ^ (state >> 15)) * (1 | state)) & 0xFFFFFFFF
        t = ((t + (((t ^ (t >> 7)) * (61 | t)) & 0xFFFFFFFF)) & 0xFFFFFFFF) ^ t
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296
    return rnd


# A simulation: random gaps and service times, first come first served (Lindley's recursion)
rnd, lam = mulberry32(SEED), RHO * MU
t = wait = prev_s = sum_w = 0.0
arrive, W = [], []
for i in range(N):
    gap = -math.log(1 - rnd()) / lam     # draw 1: the gap before this request
    t += gap
    if i > 0:
        wait = max(0.0, wait + prev_s - gap)
    s = -math.log(1 - rnd()) / MU        # draw 2: its service time
    arrive.append(t)
    W.append(wait + s)
    prev_s = s
    sum_w += wait + s
avg_w, p99 = sum_w / N, sorted(W)[math.ceil(N * (1 - 1 / TAIL)) - 1]
print(f"simulated {N:,} requests at {pct(RHO)} load: average time {fmt_time(avg_w)} "
      f"(formula {fmt_time(1 / (MU - lam))}), p99 {fmt_time(p99)} (formula {fmt_time(math.log(TAIL) / (MU - lam))})")

# Little's law: count the requests in the system every EVERY seconds, compare with rate x average time
a = d = samples = total = 0
k = 1
while k * EVERY < arrive[-1]:
    tt = k * EVERY
    while a < N and arrive[a] <= tt:
        a += 1
    while d < N and arrive[d] + W[d] <= tt:
        d += 1
    total += a - d
    samples += 1
    k += 1
print(f"Little: average count {total / samples:.2f}, rate x average time {N / arrive[-1] * avg_w:.2f}")

# Khintchine-Pollaczek: same average service time, different spreads (cs2 = variance / mean^2)
for name, cs2 in [("all the same", 0), ("exponential", 1), ("mostly short, a few long", 0.9 * 0.5 ** 2 + 0.1 * 5.5 ** 2 - 1)]:
    wq = (1 / MU) * (RHO / (1 - RHO)) * ((1 + cs2) / 2)
    print(f"{name}: average wait {fmt_time(wq)} at {pct(RHO)} load")
