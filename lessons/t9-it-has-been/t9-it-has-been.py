# What a "flag" rate can and cannot tell you (lesson 9.20). Standard library only.
import math
MUL, MOD = 48271, 2147483647                      # Park-Miller random numbers, the same as the page's
state = [17]
def uniform():
    state[0] = state[0] * MUL % MOD
    return state[0] / MOD

# 1. A dictionary with 33,554,432 features, of which 65% never fire.
total, dead = 33554432, 0.65
print(f"34M dictionary: {total:,} x (1 - {dead:.0%}) = {round(total * (1 - dead)):,} alive")

# 2. A transcript is flagged if ANY of its 50 sampled tokens is flagged. Each token is flagged with chance f.
TOKENS, TRANSCRIPTS = 50, 10000
for f in (0.0005, 0.001, 0.002, 0.005):
    flagged = 0
    for _ in range(TRANSCRIPTS):
        any_flag = False
        for _ in range(TOKENS):
            if uniform() < f: any_flag = True     # draw every token, no early stop
        if any_flag: flagged += 1
    formula = 1 - (1 - f) ** TOKENS
    print(f"per-explanation rate {f:.2%}: transcript rate {formula:.1%} by formula, {flagged / TRANSCRIPTS:.1%} simulated")

# 3. A count of 2 flagged in 50 is 4%. If the true rate were 4%, how often would a fresh 50 land above 5% (3 or more)?
n, p, line = 50, 0.04, 0.05
need = math.floor(line * n) + 1
hits = 0
for _ in range(TRANSCRIPTS):
    c = sum(1 for _ in range(n) if uniform() < p)
    if c >= need: hits += 1
tail = sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(need, n + 1))
print(f"true rate {p:.0%}, {n} transcripts: {need} or more flagged (above {line:.0%}) with chance {tail:.1%} exact, {hits / TRANSCRIPTS:.1%} simulated")

# 4. The per-explanation rate that would give a 4% transcript rate if flags were independent.
print(f"a {p:.0%} transcript rate needs {1 - (1 - p) ** (1 / TOKENS):.2%} per explanation if flags were independent")
