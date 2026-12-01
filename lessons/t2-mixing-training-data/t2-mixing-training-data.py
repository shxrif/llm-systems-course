# Mixing the training data (lesson 2.19): how many times each source is read, what a repeat is worth, and how noisy a batch is.
# Standard library only. Pool sizes and shares are the SmolLM2 paper's; the arithmetic is ours.
import math
total_t, stage_t = 11, (6, 2, 2, 1)
web_b, code_b, owm_b = 5100, 250, 12                        # billions of tokens: web (FineWeb-Edu + DCLM), StarCoderData, OpenWebMath
s1, s2 = (90, 10, 0), (75, 20, 5)                           # web, code, math: percent of a stage's tokens
R = 15.387756                                               # Muennighoff et al.'s fitted constant (their setup)
eff = lambda e: 1 + R * (1 - math.exp(-(e - 1) / R))

code1 = s1[1] / 100 * stage_t[0] * 1000 / code_b
code2 = s2[1] / 100 * stage_t[1] * 1000 / code_b
claim = s1[1] / 100 * total_t * 1000 / code_b
web = (s1[0] / 100 * stage_t[0] + s2[0] / 100 * stage_t[1]) * 1000 / web_b
owm = s2[2] / 100 * stage_t[1] * 1000 / owm_b
pool = web_b + code_b + owm_b
print(f"code epochs: first stage {code1:.2f}, second stage {code2:.2f}, total {code1 + code2:.2f}; 10% of {total_t}T over {code_b}B gives {claim:.2f}")
print(f"web epochs over the first two stages: {web:.2f}")
print(f"OpenWebMath in the second stage: {owm:.2f} epochs")
print(f"natural share of code {code_b / pool * 100:.1f}%, upsampled {s1[1] / 100 / (code_b / pool):.1f}x in the first stage and {s2[1] / 100 / (code_b / pool):.1f}x in the second; OpenWebMath {s2[2] / 100 / (owm_b / pool):.1f}x")
for name, e in (('code', code1 + code2), ('OpenWebMath', owm)):
    print(f"effective fresh tokens per unique token, {name} read {e:.2f} times: {eff(e):.2f} ({eff(e) / e * 100:.1f}%)")

x, w, batches, batch = 7, (75, 20, 5), 20000, 32           # Park-Miller random numbers, the same as the page's
counts, zero, most = [0, 0, 0], 0, 0
for _ in range(batches):
    m = 0
    for _ in range(batch):
        x = x * 48271 % 2147483647
        k = x % 100
        i = 0 if k < w[0] else 1 if k < w[0] + w[1] else 2
        counts[i] += 1
        m += i == 2
    zero += m == 0
    most = max(most, m)
rows = batches * batch
print(f"batch of {batch} rows at {w[0]} / {w[1]} / {w[2]}: no math row in {(1 - w[2] / 100) ** batch * 100:.1f}% of batches (exact), {zero / batches * 100:.1f}% in {batches:,} seeded batches; mean math rows {batch * w[2] / 100:.1f}, most in one batch {most}")
print(f"sampled shares over {rows:,} rows: web {counts[0] / rows * 100:.2f}%, code {counts[1] / rows * 100:.2f}%, math {counts[2] / rows * 100:.2f}%")
for name, p in (('general knowledge', 50), ('math and reasoning', 25), ('code', 17), ('multilingual', 8)):
    print(f"Llama 3 mix on 15.6T tokens: {name} {15.6 * p / 100:.2f}T")
