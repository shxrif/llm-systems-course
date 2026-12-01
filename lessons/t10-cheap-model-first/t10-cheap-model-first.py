# Cheap model first (lesson 10.11): a toy cascade and a toy router. Every number is our assumption, not a measurement. Standard library only.
big_ms, small_ms = 4.927449, 0.384951     # floor of one decode step, Qwen3-8B and Qwen3-0.6B on one H100 (the page's math.js, ms)
print(f"floors: big {big_ms:.2f} ms, small {small_ms:.2f} ms per token; the small model can be asked first on up to {1 - small_ms / big_ms:.1%} of the traffic")

N, HARD = 20000, 0.30                  # queries, share that are hard
SMALL_OK = {'easy': 0.95, 'hard': 0.35}   # chance the small model is right
BIG_OK = {'easy': 0.97, 'hard': 0.80}     # chance the big model is right
FLAG = {'easy': 0.10, 'hard': 0.80}       # chance the router sends the query to the big model
LEVELS = 10                            # the small model's score is a whole number 0 to 9

def run(confident, threshold):
    x = 7                              # Park-Miller random numbers, the same as the page's
    def rnd():
        nonlocal x
        x = x * 48271 % 2147483647
        return x / 2147483647
    esc = kept_wrong = right = big_right = flagged = router_right = 0
    for _ in range(N):
        k = 'hard' if rnd() < HARD else 'easy'
        s_ok = rnd() < SMALL_OK[k]; b_ok = rnd() < BIG_OK[k]; sure = rnd() < confident; u = rnd(); flag = rnd() < FLAG[k]
        score = int(LEVELS * u ** 0.5) if (s_ok or sure) else int(LEVELS * u * u)
        big_right += b_ok
        if score >= threshold:
            kept_wrong += not s_ok; right += s_ok
        else:
            esc += 1; right += b_ok
        if flag: flagged += 1; router_right += b_ok
        else: router_right += s_ok
    return esc, kept_wrong, right, big_right, flagged, router_right

def rel_cost(esc, n):                  # the small model runs on every query; the big one only on escalated ones
    return (small_ms * n + big_ms * esc) / (big_ms * n)

for t in (3, 5, 7, 9):
    esc, kw, right, br, fl, rr = run(0, t)
    print(f"threshold {t}: escalated {esc / N:.1%}, cost {rel_cost(esc, N):.1%} of all-big, accuracy {right / N:.1%} (big alone {br / N:.1%})")
for f in (0, 0.25, 0.5, 0.75, 1):
    esc, kw, right, br, fl, rr = run(f, 7)
    kept = N - esc
    print(f"wrong answers that look sure {f:.0%}: escalated {esc / N:.1%}, accuracy {right / N:.1%}, {kw:,} of {kept:,} kept answers are wrong")
esc, kw, right, br, fl, rr = run(0, 7)
print(f"router: {fl / N:.1%} sent to the big model, cost {(big_ms * fl + small_ms * (N - fl)) / (big_ms * N):.1%} of all-big, accuracy {rr / N:.1%}")
