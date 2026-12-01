# Lesson 8.19, GRPO and verifiable rewards: a checker that returns right or wrong, groups of replies, and the group advantage.
# Stdlib only. Run: python3 t8-grpo-verifiable-rewards.py   (change LR, G or the pass rates below and run again)
import math
import re

MUL, MOD = 48271, 2147483647              # Park-Miller random numbers, the same as in the lesson's JavaScript
PASS = [0.1, 0.3, 0.5, 0.7]               # chance that each answer style passes the checker
G, SEED, RUNS, ITERS, LR = 8, 11, 50, 60, 0.5
K = len(PASS)
MODES = ['raw', 'mean', 'grpo']
MODE_NAME = {'raw': 'raw reward', 'mean': 'minus group mean', 'grpo': 'GRPO (mean and std)'}
LRS = [0.5, 1, 2]
GS = [2, 4, 8, 16]
Q0 = sum(PASS) / K
BEST = max(PASS)
QWEN_BYTES = 16381470720                  # "total_size" of the Qwen3-8B weight index (bfloat16 files)
COPIES = [('PPO with a reward model', 4), ('GRPO, checker, KL term on', 2), ('GRPO, checker, no KL term', 1)]

PROMPT = 'What is 17 x 3?'
TRUTH = '51'
REPLIES = [
    'Three tens are 30 and three sevens are 21, so 17 x 3 = 51. ANSWER: 51',
    'Adding up gives 51. ANSWER:   51',
    'The answer is 51',
    'I think 17 x 3 = 15. ANSWER: 15',
    'So the product is 51. ANSWER: 51.0',
]
NAMES = ['clean and right', 'right, extra spaces', 'right, no tag', 'wrong number', 'right, with a decimal point']

f2 = lambda x: f'{x:.2f}'
f3 = lambda x: f'{x:.3f}'

def check(reply, truth):
    m = re.search(r'ANSWER:\s*(\S+)', reply)
    return (1 if m else 0), (1 if m and m.group(1) == truth else 0)

class Rng:
    def __init__(self, seed): self.x = seed
    def nxt(self):
        self.x = (self.x * MUL) % MOD
        return self.x

def soft(t):
    m = max(t)
    e = [math.exp(v - m) for v in t]
    s = 0
    for v in e: s += v
    return [v / s for v in e]

def j_of(p):
    s = 0
    for k, v in enumerate(p): s += v * PASS[k]
    return s

def draw_group(g, p, size):
    acts, R = [], []
    for _ in range(size):
        r = (g.nxt() % 1000000) / 1000000
        c, a = 0, 0
        while a < K - 1:
            c += p[a]
            if r < c: break
            a += 1
        acts.append(a)
        R.append(1 if (g.nxt() % 1000000) / 1000000 < PASS[a] else 0)
    return acts, R

def mean_of(R):
    s = 0
    for v in R: s += v
    return s / len(R)

def std_of(R):
    m = mean_of(R)
    s = 0
    for v in R: s += (v - m) * (v - m)
    return math.sqrt(s / len(R))

def advantages(R, mode):
    if mode == 'raw': return list(R)
    m = mean_of(R)
    c = [v - m for v in R]
    if mode == 'mean': return c
    sd = std_of(R)
    return [0.0 for _ in c] if sd == 0 else [v / sd for v in c]

def same_all(R): return all(v == R[0] for v in R)

def zero_prob(q, size): return q ** size + (1 - q) ** size

def run(g, mode, size, lr, iters):
    th = [0.0] * K
    zero = 0
    for _ in range(iters):
        p = soft(th)
        acts, R = draw_group(g, p, size)
        A = advantages(R, mode)
        if same_all(R): zero += 1
        gr = [0.0] * K
        for i in range(size):
            for k in range(K): gr[k] += A[i] * ((1 if k == acts[i] else 0) - p[k]) / size
        th = [v + lr * gr[k] for k, v in enumerate(th)]
    p = soft(th)
    top = max(p)
    return dict(J=j_of(p), top=top, top_action=p.index(top), zero=zero)

def stats(mode, size, lr):
    g = Rng(SEED)
    sj = sz = 0
    locked = best = 0
    for _ in range(RUNS):
        r = run(g, mode, size, lr, ITERS)
        sj += r['J']; sz += r['zero']
        if r['top'] > 0.9 and r['top_action'] != K - 1: locked += 1
        if r['top'] > 0.9 and r['top_action'] == K - 1: best += 1
    return dict(mode=mode, mean_j=sj / RUNS, mean_zero=sz / RUNS, locked=locked, best=best)

print(f'checker for "{PROMPT}" (truth {TRUTH}): format check = the reply has an ANSWER tag; accuracy check = the text after the tag equals the truth')
for name, reply in zip(NAMES, REPLIES):
    fmt, acc = check(reply, TRUTH)
    print(f'  {name}: format {fmt}, accuracy {acc}')

print(f'toy: {K} answer styles with pass rates {" ".join(f2(v) for v in PASS)}; the uniform start passes {f2(Q0)} of the time, the best style {f2(BEST)}')
g0 = Rng(SEED)
acts, R = draw_group(g0, [1 / K] * K, G)
m, sd = mean_of(R), std_of(R)
A = advantages(R, 'grpo')
print(f'first group of {G} at the uniform start: rewards {" ".join(str(v) for v in R)}; mean {f3(m)}, std {f3(sd)}')
print(f'  advantages: {" ".join(f2(v) for v in A)}')
print(f'  a right reply: (1 − {f3(m)}) ÷ {f3(sd)} = {f2(A[R.index(1)])}; a wrong reply: (0 − {f3(m)}) ÷ {f3(sd)} = {f2(A[R.index(0)])}')
print(f'chance that all {G} replies get the same reward at the start (pass rate {f2(Q0)}): {f2(Q0)}^{G} + {f2(1 - Q0)}^{G} = {f3(zero_prob(Q0, G))}')

print(f'{ITERS} groups in a row, {RUNS} runs, group of {G}, rate {LR}:')
for mode in MODES:
    r = stats(mode, G, LR)
    print(f'  {MODE_NAME[mode]}: mean pass rate {f3(r["mean_j"])}, locked on a wrong style {r["locked"]}, on the best {r["best"]}')

print('rate sweep (mean pass rate; locked on a wrong style):')
for lr in LRS:
    parts = []
    for mode in MODES:
        r = stats(mode, G, lr)
        parts.append(f'{MODE_NAME[mode]} {f3(r["mean_j"])} ({r["locked"]})')
    print(f'  rate {lr}: ' + '; '.join(parts))

print(f'group size sweep, GRPO, rate {LR}:')
for size in GS:
    r = stats('grpo', size, LR)
    print(f'  group of {size}: chance of no signal at the start {f3(zero_prob(Q0, size))}, groups with no signal per run {r["mean_zero"]:.1f} of {ITERS}, mean pass rate {f3(r["mean_j"])}, locked wrong {r["locked"]}, best {r["best"]}')

gb = QWEN_BYTES / 1e9
print(f'weights of Qwen3-8B: {QWEN_BYTES:,} bytes = {gb:.1f} GB per copy')
for label, n in COPIES:
    print(f'  {label}: {n} x {gb:.1f} = {n * QWEN_BYTES / 1e9:.1f} GB')
