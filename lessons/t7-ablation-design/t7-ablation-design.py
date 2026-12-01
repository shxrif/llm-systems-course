# Ablation design (lesson 7.8): the playbook's baseline run, the noise in a score, and a small seeded A/B study. Standard library only.
# The seed spread and the two loss curves are made-up values, not measurements.
import math

D, L, H, KV, INTER, VOCAB = 2048, 16, 32, 8, 8192, 128256     # the playbook's 1B config lines
def params(kv=KV, tied=True):
    attn = 2 * D * D + 2 * D * kv * (D // H)
    layer = attn + 3 * D * INTER + 2 * D
    return VOCAB * D * (1 if tied else 2) + L * layer + D
g4, mha, untied = params(), params(H), params(tied=False)
print(f"params: GQA baseline {g4:,} ({g4 / 1e9:.2f}B), full multi-head {mha / 1e9:.2f}B, untied embeddings {untied / 1e9:.2f}B (+{(untied / g4 - 1) * 100:.1f}%)")

TOKENS, GPUS, RATE = 45e9, 8, 42000
hours = TOKENS / (GPUS * RATE) / 3600
gbs = 8 * 16 * 3 * 4096
print(f"one run: {hours:.1f} hours ({hours / 24:.2f} days) on {GPUS} GPUs, {GPUS * hours:.1f} GPU-hours; global batch {gbs:,} tokens")
print(f"steps: the config's {20000:,} steps are {20000 * gbs / 1e9:.2f}B tokens; {TOKENS / 1e9:.0f}B tokens need {math.ceil(TOKENS / gbs):,} steps")
print(f"tokens per parameter: {TOKENS / g4:.1f} at {TOKENS / 1e9:.0f}B, {35e9 / g4:.1f} at 35B")

N, P, Z = 1000, 0.5, 1.96
se = math.sqrt(P * (1 - P) / N)
print(f"eval noise: standard error {se * 100:.2f} points at {N:,} questions, band {Z * se * 100:.2f} points; for a difference of two scores {math.sqrt(2) * se * 100:.2f} and {Z * math.sqrt(2) * se * 100:.2f}; {math.ceil((Z * math.sqrt(P * (1 - P)) / 0.01) ** 2):,} questions for a band of 1 point")
for name, n, p, ci in [("HellaSwag", 10042, 0.7008, 0.93), ("COPA", 100, 0.788, 8.30)]:
    print(f"check: {name} half-width {Z * math.sqrt(p * (1 - p) / n) * 100:.2f} points by our formula, {ci:.2f} in Madaan et al.")

MUL, MOD = 48271, 2147483647                      # Park-Miller random numbers, the same as the page's
x = 7
def u():
    global x
    x = x * MUL % MOD
    return x / MOD
def gauss():                                      # sum of twelve uniforms minus six: mean 0, spread 1
    return sum(u() for _ in range(12)) - 6
SD, RUNS = 1.0, 20000                             # made-up seed spread, in points
for gap in (0, 1):
    for k in (1, 3):
        looks = ahead = 0
        for _ in range(RUNS):
            sa = sb = 0.0
            for _ in range(k): sa += 0 + SD * gauss()
            for _ in range(k): sb += gap + SD * gauss()
            d = sb / k - sa / k
            if d >= 1: looks += 1
            if d > 0: ahead += 1
        half = Z * math.sqrt(2 / k) * SD
        print(f"true gap {gap} point, {k} seed(s) each: B looks better by 1 point or more in {looks:,} of {RUNS:,} repeats; B ahead in {ahead:,}; 95% band on a gap {half:.2f} points")
print(f"seeds per arm for a 95% band of 1 point: {math.ceil(2 * (Z * SD / 1) ** 2)}")

def loss(arm, d):                                 # floor plus a power law in billions of tokens
    c, a = (2.8, 0.30) if arm == "A" else (1.4, 0.15)
    return 1.8 + c * (d / 1e9) ** -a
for d, label in [(10e9, "10 billion"), (45e9, "45 billion"), (100e9, "100 billion"), (1e12, "1 trillion"), (11e12, "11 trillion")]:
    la, lb = loss("A", d), loss("B", d)
    print(f"{label} tokens: A {la:.3f}, B {lb:.3f}, {'A' if la < lb else 'B'} ahead by {abs(la - lb):.3f}")
print(f"the curves cross near {(2.8 / 1.4) ** (1 / (0.30 - 0.15)):.1f} billion tokens")

main, pre, mid, reset = 276480, 192 * 15 * 24, 192 * 10 * 24, (384 * 3 + 192 * 4) * 24
abl = pre + mid + reset
print(f"compute: ablations and debugging {abl:,} GPU-hours = {abl / main * 100:.1f}% of the main run, {abl / (main + abl) * 100:.1f}% of the total {main + abl:,}")
