# Lesson 10.1: should you train this at all? What a from-scratch run costs, what a fine-tune costs, and how noisy a score is.
# Standard library only. Park-Miller random numbers, the same as the page's. Made-up job: two equally good models, same questions.
import math
h, inter, heads, kv, hd, layers, vocab = 4096, 12288, 32, 8, 128, 36, 151936      # Qwen3-8B config.json
mats = h * heads * hd + 2 * h * kv * hd + heads * hd * h + 3 * h * inter           # q, k, v, o, gate, up, down
n_mm = layers * mats + vocab * h                                                   # weights a token is multiplied by
per_token = 6 * n_mm                                                               # forward 2N + backward 4N
print(f"weights multiplied per token: {n_mm:,}; FLOPs per token (6 x N): {per_token:,}")

gpus, util, peak, days, tokens_scratch, tokens_ft = 100, 0.40, 1979 / 2 * 1e12, 90, 36e12, 1e9   # peak: dense BF16, H100 SXM
rate = gpus * peak * util
budget = rate * days * 86400 / per_token
print(f"{gpus} GPUs at {util * 100:.0f}% of {peak / 1e12:.1f} TFLOP/s = {rate / 1e12:.1f} TFLOP/s; {days} days cover {budget / 1e12:.2f} trillion tokens")
scratch_days = per_token * tokens_scratch / rate / 86400
print(f"from scratch on {tokens_scratch:,.0f} tokens: {scratch_days:.0f} days, {scratch_days / days:.1f}x the budget")
print(f"fine-tune on {tokens_ft:,.0f} tokens: {per_token * tokens_ft / rate / 60:.1f} minutes")

p, n, z, half2 = 0.80, 100, 1.96, 0.02
se = lambda p, n: math.sqrt(p * (1 - p) / n)
print(f"n={n}, p={p:.2f}: standard error {se(p, n) * 100:.1f} points, 95% half-width {z * se(p, n) * 100:.1f} points")
need = math.ceil(z * z * p * (1 - p) / (half2 * half2))
print(f"questions for a half-width of {half2 * 100:.0f} points: {need:,}")

x, runs, gap = 7, 2000, 5
def draw():
    global x
    x = x * 48271 % 2147483647
    return 1 if x / 2147483647 < p else 0
better = either = widest = 0
for _ in range(runs):
    a = sum(draw() for _ in range(n))
    b = sum(draw() for _ in range(n))
    d = a - b
    better += d >= gap
    either += abs(d) >= gap
    widest = max(widest, abs(d))
print(f"identical models, {runs:,} pairs, {n} questions each: {gap} or more ahead {better:,} times, either way {either:,} times, widest gap {widest}")

bar, base = 0.85, 0.78
for q in (n, need):
    w = z * se(base, q)
    lo, hi = base - w, base + w
    say = "below" if hi < bar else "above" if lo > bar else "unclear"
    print(f"score {base:.2f} on {q:,} questions: 95% interval {lo:.2f} to {hi:.2f}, bar {bar:.2f}: {say}")
