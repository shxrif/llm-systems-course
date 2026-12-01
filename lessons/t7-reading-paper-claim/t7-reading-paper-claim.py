# Reading a paper and checking its claim (lesson 7.8a): three checks on the Porian et al. claim, and a toy of what noise alone can show
# when a method is compared with itself. Standard library only. Our arithmetic and our toy, not a measurement.
import math

# Check 1: does the evidence reach the claim? Kaplan's warmup in Porian's reproduction, against 20 tokens per parameter.
W = 3000 * 2 ** 19
print(f"warmup {W:,} tokens; at 20 tokens per parameter, a run fits inside it below {W // 20:,} parameters")

# Check 2: do the pieces add up to the headline? Exponent of N in C after each fix (Porian et al., Figure 1: printed, at most, roughly).
ladder = [0.88, 0.78, 0.6, 0.57, 0.5]
head, warm, decay, tuned = (ladder[i] - ladder[i + 1] for i in range(4))
print(f"steps of the exponent: head {head:.2f}, warmup {warm:.2f}, decay {decay:.2f}, tuned {tuned:.2f}; sum {head + warm + decay + tuned:.2f}, headline {ladder[0]:.2f} to {ladder[-1]:.2f}")

# Check 3: do the printed constants agree with the paper's other methods? a = beta / (alpha + beta).
print(f"implied exponent: printed fit {0.2849 / (0.3392 + 0.2849):.3f}, refit {0.3658 / (0.3478 + 0.3658):.3f}")

# Check 4: is the gap larger than the noise? The same method on both sides; Park-Miller numbers, seeded.
TRUTH, SD, RUNS, REPEATS, GAP = 50, 2, 5, 3000, 1
x = 3
def u():
    global x
    x = x * 48271 % 2147483647
    return x / 2147483647
def run():
    z = -6
    for _ in range(12):
        z += u()
    return TRUTH + SD * z
mean_gap = best_gap = 0
best_over_mean = sa = sa2 = 0.0
for k in range(REPEATS):
    a = [run() for _ in range(RUNS)]
    b = [run() for _ in range(RUNS)]
    ma, mb, best = sum(a) / RUNS, sum(b) / RUNS, max(b)
    if k == 0:
        print(f"first repeat: baseline mean {ma:.2f}, new mean {mb:.2f}, new best {best:.2f}")
    if abs(mb - ma) >= GAP: mean_gap += 1
    if best - ma >= GAP: best_gap += 1
    best_over_mean += best - mb
    sa += ma
    sa2 += ma * ma
mu = sa / REPEATS
print(f"{REPEATS:,} repeats of two identical methods, {RUNS} runs each (spread {SD} points): averages differ by at least {GAP} point in {mean_gap / REPEATS:.1%}; best of {RUNS} beats the baseline average by that much in {best_gap / REPEATS:.1%}; best minus mean {best_over_mean / REPEATS:.2f} points; spread of a {RUNS}-run average {math.sqrt(sa2 / REPEATS - mu * mu):.3f} (theory {SD / math.sqrt(RUNS):.3f})")
