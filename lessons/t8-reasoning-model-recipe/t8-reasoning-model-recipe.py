# Lesson 8.20b, the full reasoning-model recipe: the paper's numbers, a language-consistency reward and rejection sampling over made-up prompts.
# Stdlib only. Run: python3 t8-reasoning-model-recipe.py   (change PASS_RATES, NS or the traces below and run again)
MUL, MOD = 48271, 2147483647              # Park-Miller random numbers, the same as in the lesson's JavaScript
SEED = 7
PASS_RATES = [0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.95, 1]   # the chance that one sample of the RL checkpoint is correct
PER_Q = 10                                # prompts at each pass rate
NS = [1, 4, 16]                           # samples drawn per prompt (the paper does not say how many it draws)
EASY_FROM = 0.9

ZERO = dict(before=15.6, after=71.0, cons=86.7, votes=64)        # R1-Zero, AIME 2024 (the paper, Table 2 and section 2.2.4)
REASONING, GENERAL, EPOCHS = 600000, 200000, 2                   # the supervised round (the paper, section 2.3.3)
T4 = [('AIME 2024', 39.2, 79.8), ('GPQA Diamond', 59.1, 71.5), ('MATH-500', 90.2, 97.3)]   # DeepSeek-V3 and DeepSeek-R1 pass@1 (Table 4)
DIST = [('Qwen', 1.5, 28.9, 83.9), ('Qwen', 7, 55.5, 92.8), ('Qwen', 14, 69.7, 93.9), ('Qwen', 32, 72.6, 94.3), ('Llama', 8, 50.4, 89.1), ('Llama', 70, 70.0, 94.5)]
RL_32B, DISTILL_32B = 47.0, 72.6                                 # AIME 2024 at the 32B size (Table 6)

# language reward: E = a word in the target language, Z = a word in another language; accuracy is 1 for right, 0 for wrong (our scale)
TRACES = [('right, clean', 'EEEEEEEEEE', 1), ('right, mixed', 'EEEEEZEEEZ', 1), ('right, very mixed', 'EZZEZEZZEZ', 1), ('wrong, clean', 'EEEEEEEEEE', 0)]

f1 = lambda x: f'{x:.1f}'
f2 = lambda x: f'{x:.2f}'
r1 = lambda x: round(x * 10) / 10

def fmt_dist(size):
    return str(size)

def lang_share(cot):
    return sum(1 for c in cot if c == 'E') / len(cot)

def cover_one(q, n):
    return 1 - (1 - q) ** n

def simulate(n):
    x = SEED
    covered = kept = 0
    for q in PASS_RATES:
        for _ in range(PER_Q):
            k = 0
            for _ in range(n):
                x = (x * MUL) % MOD
                if (x % 1000000) / 1000000 < q: k += 1
            if k > 0: covered += 1
            kept += k
    return covered, kept

print(f'R1-Zero, AIME 2024 pass@1: {f1(ZERO["before"])} -> {f1(ZERO["after"])} (gain {f1(r1(ZERO["after"] - ZERO["before"]))}); majority vote over {ZERO["votes"]}: {f1(ZERO["cons"])} (gain {f1(r1(ZERO["cons"] - ZERO["after"]))})')
total = REASONING + GENERAL
print(f'supervised round: {REASONING:,} + {GENERAL:,} = {total:,}; reasoning share {f2(REASONING / total)}; epochs {EPOCHS}')
for name, v3, r1score in T4:
    print(f'R1 against V3, {name}: {f1(v3)} -> {f1(r1score)} (gain {f1(r1(r1score - v3))})')
for fam, size, aime, math in DIST:
    print(f'distilled {fam} {fmt_dist(size)}B: AIME {f1(aime)}, MATH-500 {f1(math)}')
print(f'32B size, AIME: RL only {f1(RL_32B)}, distilled {f1(DISTILL_32B)}, gap {f1(r1(DISTILL_32B - RL_32B))}')

print('language reward (accuracy is 1 for right, 0 for wrong; language = share of target-language words):')
totals = []
for name, cot, right in TRACES:
    lang = lang_share(cot)
    totals.append((right, lang + right))
    print(f'  {name}: language {f2(lang)}, total {f2(lang + right)}')
print(f'  lowest right {f2(min(t for r, t in totals if r))}, highest wrong {f2(max(t for r, t in totals if not r))}')

prompts = len(PASS_RATES) * PER_Q
print(f'rejection sampling, {prompts} prompts, pass rates {" ".join(f2(q) for q in PASS_RATES)} ({PER_Q} prompts each):')
for n in NS:
    cov = kept = 0
    for q in PASS_RATES:
        cov += PER_Q * cover_one(q, n)
        kept += PER_Q * n * q
    sc, sk = simulate(n)
    print(f'  {n} per prompt: prompts with a correct sample {cov:.1f} (simulated {sc}), kept samples {kept:.1f} of {prompts * n} (simulated {sk})')
never = sum(1 for q in PASS_RATES if q == 0) * PER_Q
easy_prompts = sum(1 for q in PASS_RATES if q >= EASY_FROM) * PER_Q
easy_mass = 0
for q in PASS_RATES:
    if q >= EASY_FROM: easy_mass += q
all_mass = 0
for q in PASS_RATES: all_mass += q
print(f'  prompts that can never give data: {never}; share of kept samples from the {easy_prompts} easiest prompts: {f2(easy_mass / all_mass)}')
