# Lesson 8.20a, GRPO's successors: toy demos of what Dr. GRPO, DAPO and GSPO change in GRPO.
# Stdlib only. Run: python3 t8-grpo-successors.py   (change the lengths, rewards, clip bounds or noise below and run again)
# Every number is made up or computed from made-up inputs; nothing is measured on a language model or a GPU.
import math

MUL, MOD = 48271, 2147483647              # Park-Miller random numbers, the same as in the lesson's JavaScript
LENGTHS = [100, 200, 400, 800]            # reply lengths in one group
REWARDS = [1, 1, 0, 0]                    # the two short replies are right, the two long ones wrong
MAX_TOKENS, K = 1000, 1000                # Dr. GRPO's constant (the generation cap); weights are printed times K
DIFF_G, RIGHTS = 8, [1, 4, 7]
EPS_LOW, EPS_HIGH, PROBS = 0.2, 0.28, [0.01, 0.9]
MIX, GROUPS, BATCH = [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1], [8, 16], 512
GS_LENGTHS, NOISE, EPS, SEED = [50, 200, 800], 0.25, 0.2, 7
GSPO_LOW, GRPO_LOW = 0.0003, 0.2
TABLE1 = [('Naive GRPO', 30), ('+ Overlong Filtering', 36), ('+ Clip-Higher', 38), ('+ Soft Overlong Punishment', 41), ('+ Token-level Loss', 42), ('+ Dynamic Sampling (DAPO)', 50)]

f2 = lambda x: f'{x:.2f}'
f3 = lambda x: f'{x:.3f}'
f4 = lambda x: f'{x:.4f}'

def mean_of(R):
    s = 0
    for v in R: s += v
    return s / len(R)

def std_of(R):
    m = mean_of(R)
    s = 0
    for v in R: s += (v - m) * (v - m)
    return math.sqrt(s / len(R))

def grpo_adv(R):
    m, sd = mean_of(R), std_of(R)
    return [0.0 for _ in R] if sd == 0 else [(v - m) / sd for v in R]

def zero_prob(q, G): return q ** G + (1 - q) ** G

# 1. how the loss is averaged over tokens
A = grpo_adv(REWARDS)
total = sum(LENGTHS)
print(f'group of {len(LENGTHS)}: lengths {" ".join(str(v) for v in LENGTHS)}, rewards {" ".join(str(v) for v in REWARDS)}; mean {f3(mean_of(REWARDS))}, std {f3(std_of(REWARDS))}')
print(f'  advantages: {" ".join(f2(v) for v in A)}')
print(f'per-token weight times {K} (GRPO: A/length; Dr. GRPO: A/{MAX_TOKENS}; DAPO: A/{total} tokens of the group):')
rows = []
for L, r, a in zip(LENGTHS, REWARDS, A):
    rows.append((L, r, a, a / L * K, a / MAX_TOKENS * K, a / total * K))
    print(f'  {L} tokens, reward {r}: GRPO {f2(a / L * K)}, Dr. GRPO {f2(a / MAX_TOKENS * K)}, DAPO {f3(a / total * K)}')
print('whole-reply push (per-token weight times length):')
for L, r, a, g, d, p in rows:
    print(f'  {L} tokens: GRPO {f2(a)}, Dr. GRPO {f2(a * L / MAX_TOKENS)}, DAPO {f3(a * L / total)}')
print(f'GRPO per-token weight, the two right replies: {f2(rows[0][3] / rows[1][3])} to one; the two wrong replies: {f2(rows[2][3] / rows[3][3])} to one')

# 2. the standard deviation division
print(f'std division, group of {DIFF_G}:')
for k in RIGHTS:
    sd = std_of([1 if i < k else 0 for i in range(DIFF_G)])
    print(f'  {k} right: std {f3(sd)}, scale {f3(1 / sd)}')

# 3. the upper clip
print(f'upper clip, eps low {EPS_LOW}, eps high {EPS_HIGH}; extra room {f2(EPS_HIGH / EPS_LOW)} times:')
for p in PROBS:
    print(f'  old probability {p}: upper bound {f4(p * (1 + EPS_LOW))} with eps {EPS_LOW}, {f4(p * (1 + EPS_HIGH))} with eps {EPS_HIGH}')

# 4. silent prompts and over-sampling
print(f'silent prompts, mix {" ".join(str(v) for v in MIX)}, batch {BATCH}:')
for G in GROUPS:
    silent = sum(zero_prob(q, G) for q in MIX) / len(MIX)
    need = math.ceil(BATCH / (1 - silent))
    print(f'  group of {G}: silent share {f3(silent)}, prompts to sample {need} ({need - BATCH} extra)')

# 5. token ratio and sequence ratio
x = SEED
print(f'token ratio vs sequence ratio, noise plus or minus {NOISE}, clip range {EPS}, seed {SEED}:')
for n in GS_LENGTHS:
    total_lr, clipped = 0.0, 0
    for _ in range(n):
        x = (x * MUL) % MOD
        lr = ((x % 1000000) / 1000000 - 0.5) * 2 * NOISE
        total_lr += lr
        w = math.exp(lr)
        if w < 1 - EPS or w > 1 + EPS: clipped += 1
    s = math.exp(total_lr / n)
    print(f'  {n} tokens: {clipped} clipped ({f3(clipped / n)}), sequence ratio {f3(s)}, sum of log ratios {f2(total_lr)}')
print(f'GSPO clip range {GSPO_LOW} against GRPO {GRPO_LOW}: {round(GRPO_LOW / GSPO_LOW):,} times narrower')
print('DAPO table 1: ' + '; '.join(f'{n} {v}' for n, v in TABLE1))
