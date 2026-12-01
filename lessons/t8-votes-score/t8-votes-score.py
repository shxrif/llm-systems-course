# Lesson 8.9: from votes to a score. A toy Bradley-Terry fit, plus the size of the reward head on Qwen3-8B. Standard library only.
# Random numbers: Park-Miller, x = x * 48271 % 2147483647, the same as the page's. Nothing here ran on a GPU.
from math import exp, log

def sigmoid(x): return 1 / (1 + exp(-x))
def loss_of(gap): return log(1 + exp(-gap))
def push_of(gap): return 1 / (1 + exp(gap))

print("gap, P(winner wins), loss, push on each score")
for g in (-2, -1, 0, 1, 2, 4):
    print(f"gap {g:+d}: P {sigmoid(g):.3f}, loss {loss_of(g):.3f}, push {push_of(g):.3f}")

names = "ABCDE"
truth = [2, 1, 0, -0.5, -2.5]                     # made-up scores, mean zero
x, k = 7, len(names)
def make_votes(n):
    global x
    x = 7
    out = []
    for _ in range(n):
        x = x * 48271 % 2147483647; a = x % k
        x = x * 48271 % 2147483647; b = x % (k - 1)
        if b >= a: b += 1
        x = x * 48271 % 2147483647; r = x % 1000000
        p = sigmoid(truth[a] - truth[b])
        out.append((a, b) if r < p * 1000000 else (b, a))   # (winner, loser)
    return out

def fit(votes, steps=300, lr=1.0):
    s, n = [0.0] * k, len(votes)
    for _ in range(steps):
        g = [0.0] * k
        for w, l in votes:
            c = push_of(s[w] - s[l]); g[w] -= c / n; g[l] += c / n
        s = [v - lr * gi for v, gi in zip(s, g)]
    m = sum(s) / k
    return [v - m for v in s]

votes = make_votes(2000)
print("votes won per answer:", ", ".join(f"{names[i]} {sum(1 for w, _ in votes if w == i)}" for i in range(k)))
for n in (20, 200, 2000):
    v = votes[:n]; s = fit(v)
    loss = sum(loss_of(s[w] - s[l]) for w, l in v) / n
    right = sum(1 for i in range(k) for j in range(i + 1, k) if (s[i] - s[j]) * (truth[i] - truth[j]) > 0)
    agree = sum(1 for w, l in v if s[w] > s[l]) / n
    err = max(abs(a - b) for a, b in zip(s, truth))
    print(f"{n} votes: loss {loss:.3f}, {right} of 10 pairs in the right order, agree with {agree * 100:.1f}% of votes, largest error {err:.2f}")
    if n == 2000: print("scores:", ", ".join(f"{names[i]} {s[i]:+.2f}" for i in range(k)))

best = sum(max(sigmoid(truth[i] - truth[j]), 1 - sigmoid(truth[i] - truth[j])) for i in range(k) for j in range(i + 1, k)) / 10
print(f"true scores agree with {best * 100:.1f}% of random pairs' votes")
print(f"add 5 to every score: P(A beats B) {sigmoid(2 - 1):.3f} -> {sigmoid(2 + 5 - (1 + 5)):.3f}")
print(f"margin 1 at gap 1: loss {loss_of(1):.3f} -> {loss_of(1 - 1):.3f}")

hidden, vocab = 4096, 151936                      # Qwen3-8B's config.json
print(f"next-token head: {hidden * vocab:,} numbers; reward head: {hidden:,} numbers")
for K in (4, 9):
    print(f"K={K}: {K * (K - 1) // 2} pairs, {K} forward passes if all pairs share one batch element, {K * (K - 1)} if each pair is run alone")
