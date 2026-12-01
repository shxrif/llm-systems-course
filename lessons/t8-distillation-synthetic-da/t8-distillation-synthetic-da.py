# Distillation and synthetic data (lesson 8.5): four small demos. Standard library only.
# 1. how big the teacher's scores are; 2. what a temperature does to a made-up six-token row;
# 3. how well a few samples copy that row; 4. forward against reverse KL for a student with one peak; 5. slips.
# The teacher row, the two-peak teacher and the slip chance are made up. Nothing here was trained.
import math

VOCAB, BF16, ANSWER, ANSWERS, TOPK, TOPK_BYTES = 151936, 2, 128, 10000, 64, 6
per = VOCAB * BF16
ans = ANSWER * per
print(f"one position: {VOCAB:,} x {BF16} bytes = {per:,} bytes; {ANSWER} positions = {ans / 1e6:.1f} MB; {ANSWERS:,} answers = {ANSWERS * ans / 1e9:.2f} GB")
top = TOPK * TOPK_BYTES
print(f"top-{TOPK} per position: {top:,} bytes, {per / top:.1f}x smaller than the full row")

tokens = ["Paris", "Lyon", "a", "the", "blue", "seven"]
logits = [9, 5.5, 4.5, 3, 0.5, -1]

def softmax(z, T):
    m = max(z)
    e = [math.exp((v - m) / T) for v in z]
    s = sum(e)
    return [v / s for v in e]

for T in (1, 2, 4):
    p = softmax(logits, T)
    print(f"T={T}: Paris {p[0]:.3f}, Lyon {p[1]:.3f}, blue {p[4]:.3f}, off the top {1 - p[0]:.3f}, Lyon is {round(p[1] / p[4]):,}x blue")

x = 11                                              # Park-Miller random numbers, the same as the page's
p = softmax(logits, 1)
for n in (1, 10, 100, 1000):
    tv_sum = seen_sum = 0
    for _ in range(200):
        counts = [0] * len(p)
        for _ in range(n):
            x = x * 48271 % 2147483647
            u = x / 2147483647
            cum, idx = 0.0, len(p) - 1
            for k in range(len(p)):
                cum += p[k]
                if u < cum:
                    idx = k
                    break
            counts[idx] += 1
        tv_sum += sum(abs(c / n - p[k]) for k, c in enumerate(counts)) / 2
        seen_sum += sum(1 for c in counts if c > 0)
    print(f"{n} samples: mean distance to the teacher {tv_sum / 200:.3f}, mean tokens seen {seen_sum / 200:.2f} of {len(p)}")

SIZE = 10
def bell(c, s):
    v = [math.exp(-((i - c) ** 2) / (2 * s * s)) for i in range(SIZE)]
    t = sum(v)
    return [y / t for y in v]

A, B = bell(1, 0.7), bell(8, 0.7)
P = [0.6 * a + 0.4 * b for a, b in zip(A, B)]
best_f = best_r = None
for j in range(19):
    for w in (0.5, 0.7, 1, 1.5, 2, 3, 4):
        c = j * 0.5
        Q = bell(c, w)
        f = sum(pp * math.log(pp / q) for pp, q in zip(P, Q))
        r = sum(q * math.log(q / pp) for pp, q in zip(P, Q))
        if best_f is None or f < best_f[2]:
            best_f = (c, w, f, Q)
        if best_r is None or r < best_r[2]:
            best_r = (c, w, r, Q)
gap = lambda Q: sum(Q[3:7])
print(f"teacher: {P[1]:.3f} on token 1, {P[8]:.3f} on token 8, {gap(P):.4f} in the gap (tokens 3 to 6)")
for name, (c, w, k, Q) in (("forward KL", best_f), ("reverse KL", best_r)):
    print(f"{name} picks centre {c:g}, width {w:g}: KL {k:.3f}, {Q[1]:.3f} on token 1, {Q[8]:.3f} on token 8, {gap(Q):.3f} in the gap")

eps = 0.02
for L in (20, ANSWER):
    print(f"slip chance {eps} per token, {L} tokens: at least one slip {100 * (1 - (1 - eps) ** L):.1f}% of the time")
