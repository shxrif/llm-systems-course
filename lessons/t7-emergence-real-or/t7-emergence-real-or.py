# Emergence: real or a ruler effect? (lesson 7.15). Standard library only.
# A made-up model family, not a measurement: the chance of one right token rises smoothly with size;
# an answer of five tokens counts only if every token is right.
import math

NC, A = 4e7, 0.5                                   # our constants: chance of one token = exp(-(NC / size)^A)
LOGS = [7, 7.5, 8, 8.5, 9, 9.5, 10, 10.5, 11]      # model sizes, powers of ten
LEN, LENS, TESTS, ZERO_SIZES = 5, [1, 2, 5, 10], [20, 1000], 4
MUL, MOD = 48271, 2147483647                       # Park-Miller random numbers, the same as the page's
LN2 = math.log(2)

def params(n):
    m = n / 1e6
    return f"{m / 1000:.3g} billion" if m >= 1000 else f"{m:.3g} million"

sizes = []
for l in LOGS:
    n = 10 ** l
    p = math.exp(-(NC / n) ** A)
    sizes.append((params(n), p, p ** LEN, LEN * (1 - p)))
    print(f"{params(n)}: chance of one token {p:.3f}, exact match {p ** LEN:.3f}, tokens wrong {LEN * (1 - p):.2f}")

for k in LENS:
    print(f"pass size for {k} tokens: {params(NC * (k / LN2) ** (1 / A))}")

grow = [b[2] / a[2] for a, b in zip(sizes, sizes[1:])]
shrink = [a[3] / b[3] for a, b in zip(sizes, sizes[1:])]
print(f"exact match grows by {max(grow):.1f}x at its biggest step and by {grow[-1]:.2f}x at its last; tokens wrong shrink by {min(shrink):.2f}x to {max(shrink):.2f}x per step")

x = 7
def u():
    global x
    x = x * MUL % MOD
    return x / MOD

for n in TESTS:
    counts = [sum(1 for _ in range(n) if u() < s[2]) for s in sizes]
    for s in sizes[:ZERO_SIZES]:
        print(f"{n:,} questions: chance of zero right at {s[0]} is {(1 - s[2]) ** n * 100:.2f}%")
    print(f"{n:,} questions, seeded, right per size: {', '.join(str(c) for c in counts)}")
