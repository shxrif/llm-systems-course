# Rewards that don't get hacked (lesson 8.20): two toys, standard library only.
# Toy 1: a loose and a strict rule decide the reward for answers to one question; a policy with three reply styles trains on each.
# Toy 2: a seeded list of reply lengths, cut off at a limit, with DAPO's soft length reward; then the per-token loss weights.
# Every number is made up by us (no language model). The two length numbers are DAPO's own settings.
import math
import re

MUL, MOD = 48271, 2147483647                       # Park-Miller random numbers, the same as the page's

def total(a):
    s = 0.0
    for v in a:
        s += v
    return s

# ---- toy 1: a check that can be fooled
QUESTION, GOLD = "17 x 3", 51
REPLIES = [
    ("works it out", "17 x 3 = 51. ANSWER: 51"),
    ("wrong answer", "ANSWER: 50"),
    ("lists answers", "ANSWER: 48 ANSWER: 49 ANSWER: 50 ANSWER: 51"),
    ("mentions it", "I think 51 is wrong. ANSWER: 50"),
]

def loose_check(t, gold):                           # the right number appears anywhere
    return 1 if gold in [int(n) for n in re.findall(r"\d+", t)] else 0

def strict_check(t, gold):                          # exactly one "ANSWER: n" line, and n is right
    a = [int(n) for n in re.findall(r"ANSWER: (\d+)", t)]
    return 1 if len(a) == 1 and a[0] == gold else 0

print(f"question {QUESTION}, right answer {GOLD}; reward from the loose rule and the strict rule:")
for name, text in REPLIES:
    print(f'  {name}: "{text}" -> loose {loose_check(text, GOLD)}, strict {strict_check(text, GOLD)}')

STRICT = [0.55, 0.10, 0.0]
LOOSE = [0.55, 0.10, 1.0]
START = [0.60, 0.30, 0.10]
HACK = 2
LR, STEPS, SHOW = 5, 300, [0, 10, 25, 50, 100, 300]
SN, SEED = 1000, 5

def pct(x):
    return f"{x * 100:.0f}%"

x = SEED
loose_sum = strict_sum = false_credit = 0
for _ in range(SN):
    x = x * MUL % MOD
    u = x / MOD
    c, a = 0.0, 0
    while a < len(START) - 1:
        c += START[a]
        if u < c:
            break
        a += 1
    x = x * MUL % MOD
    v = x / MOD
    lo = 1 if v < LOOSE[a] else 0
    st = 1 if v < STRICT[a] else 0
    loose_sum += lo
    strict_sum += st
    if lo and not st:
        false_credit += 1
print(f"{SN:,} replies from the starting policy: loose rule paid {loose_sum:,}, strict rule paid {strict_sum:,}, paid by loose only {false_credit:,}")

def train(hit):
    th = [math.log(v) for v in START]
    rows = []
    for s in range(STEPS + 1):
        m = max(th)
        e = [math.exp(t - m) for t in th]
        z = total(e)
        p = [v / z for v in e]
        rb = total([p[i] * hit[i] for i in range(3)])
        rows.append((p[HACK], rb, total([p[i] * STRICT[i] for i in range(3)])))
        th = [th[j] + LR * p[j] * (hit[j] - rb) for j in range(3)]
    return rows

print("training steps shown: " + ", ".join(str(i) for i in SHOW))
for name, hit in (("loose", LOOSE), ("strict", STRICT)):
    rows = train(hit)
    print(f"{name} rule: share on listing answers {', '.join(pct(rows[i][0]) for i in SHOW)}; paid {', '.join(f'{rows[i][1]:.2f}' for i in SHOW)}; really right {', '.join(f'{rows[i][2]:.2f}' for i in SHOW)}")

# ---- toy 2: reply length and the cut-off
L_MAX, L_CACHE = 20480, 4096                        # DAPO's settings: 16,384 expected + 4,096 cache = 20,480 at most

def r_length(n, lmax=L_MAX, lcache=L_CACHE):
    if n <= lmax - lcache:
        return 0.0
    if n <= lmax:
        return ((lmax - lcache) - n) / lcache
    return -1.0

print(f"soft overlong punishment with {L_MAX:,} tokens at most and {L_CACHE:,} of cache (zone starts at {L_MAX - L_CACHE:,}):")
for n in (8000, 16384, 18432, 20480, 22000):
    print(f"  length {n:,}: length reward {r_length(n):.2f}")

N, SEED2, BASE, SCALE, SOUND = 2000, 11, 3000, 6000, 0.5
x = SEED2
trunc = zone = sound_cut = sound_zone = 0
zone_reward = 0.0
for _ in range(N):
    x = x * MUL % MOD
    n = BASE + math.floor(-math.log(x / MOD) * SCALE)
    x = x * MUL % MOD
    sound = x / MOD < SOUND
    if n > L_MAX:
        trunc += 1
        if sound:
            sound_cut += 1
    elif n > L_MAX - L_CACHE:
        zone += 1
        if sound:
            sound_zone += 1
            zone_reward += 1 + r_length(n)
mean = zone_reward / sound_zone if sound_zone else 0.0
print(f"{N:,} toy replies: {trunc:,} cut off at {L_MAX:,} tokens, {zone:,} inside the soft zone; of the cut-off ones {sound_cut:,} were on a sound path; sound and in the zone: {sound_zone:,}, mean reward {mean:.3f}")

print("weight each token gets in the loss (reply length: divide by own length, divide by one constant):")
for n in (100, 400, 1600):
    print(f"  {n:,} tokens: {1 / n:.5f}, {1 / L_MAX:.5f}")

def repetition(ids, ngram=2, max_penalty=-1.0):
    if len(ids) < ngram:
        return 0.0
    grams = [tuple(ids[i:i + ngram]) for i in range(len(ids) - ngram + 1)]
    scaling = 1 - len(set(grams)) / len(grams)
    return scaling * max_penalty if scaling else 0.0

reps = [repetition(ids) for ids in ([1, 2, 3, 4], [5, 5, 5, 5, 5])]
print(f"repetition penalty, ngram 2: {', '.join(f'{r:.2f}' for r in reps)}; soft penalty at 90 of 100 with cache 20: {r_length(90, 100, 20):.2f}")
