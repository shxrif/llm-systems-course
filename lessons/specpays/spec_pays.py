# When speculation pays (lesson 5.26). Standard library only. Formulas of Leviathan et al., Section 3, under their
# simplifying assumption: every guess passes with the same chance alpha, independently.
ALPHA, K, C = 0.70, 5, 0.078      # alpha (example), guesses per round, cost ratio c (lesson 5.26's floor for one request)


def words(a, k):                   # expected words per round: 1 + a + a^2 + ... + a^k
    return k + 1 if a == 1 else (1 - a ** (k + 1)) / (1 - a)


def speedup(a, k, c):              # Theorem 3.8: words per round / (k c + 1)
    return 1.0 if k == 0 else words(a, k) / (k * c + 1)


def solve(f, target):              # f grows from 0 to 1: find x with f(x) = target by halving
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < target else (lo, mid)
    return (lo + hi) / 2


print(f"words per round: {words(ALPHA, K):.2f}; speed-up {speedup(ALPHA, K, C):.2f}x")
print(f"break-even alpha for K={K}, c={C}: {solve(lambda a: speedup(a, K, C), 1):.2f}")
best = max(range(1, 9), key=lambda k: speedup(ALPHA, k, C))
print(f"best K for alpha={ALPHA}: {best} ({speedup(ALPHA, best, C):.2f}x)")
shown = (words(ALPHA, K) - 1) / K   # vLLM's "Avg Draft acceptance rate": accepted / drafted
print(f"vLLM's log would show an acceptance rate of {100 * shown:.1f}%")
mean_len = words(ALPHA, K)          # vLLM's "Mean acceptance length"
print(f"alpha solved back from mean acceptance length {mean_len:.2f}: {solve(lambda a: words(a, K), mean_len):.2f}")

# Simulate rounds: each guess passes with chance alpha; a round stops at the first failure and adds one word.
s, total, rounds = 3, 0, 200000
for _ in range(rounds):
    n = 0
    while n < K:
        s = s * 48271 % 2147483647   # Park and Miller's generator: the same numbers as the lesson's JavaScript
        if s / 2147483647 < ALPHA:
            n += 1
        else:
            break
    total += n + 1
print(f"simulated: {total / rounds:.2f} words per round over {rounds} rounds")
