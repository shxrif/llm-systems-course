# A real RLHF run (lesson 8.16): a dashboard for a toy run, and the memory sums for PPO on Qwen3-8B. Standard library only.
# Part 1: lesson 8.14's six-reply toy, trained with three KL strengths; we log reward, held-out score, KL and entropy.
# Part 2: how many bytes four networks take, with three designs, and the cache for a batch of replies.
# It is a toy and an arithmetic sheet, not a language model: every number is made up by us or computed from saved sizes.
import math

REF = [0.40, 0.25, 0.15, 0.10, 0.07, 0.03]         # the reference model's chance of each reply
PROXY = [0.5, 1.5, 1.0, 0.6, 1.2, 2.2]             # what the reward model says
TRUTH = [0.5, 1.5, 1.0, 0.6, 1.2, -1.0]            # what a careful human would say (the held-out check)
EXPLOIT, N = 5, len(REF)
LR, STEPS = 1, 300
SHOW = [0, 10, 25, 50, 75, 100, 300]
RUNS = [(0.1, 'weak leash'), (1, 'medium leash'), (5, 'strong leash')]

def total(a):
    s = 0
    for v in a:
        s += v
    return s

def run(beta):
    th = [math.log(v) for v in REF]
    rows = []
    for s in range(STEPS + 1):
        m = max(th)
        e = [math.exp(t - m) for t in th]
        z = total(e)
        p = [v / z for v in e]
        rows.append(dict(step=s,
                         reward=total([p[i] * PROXY[i] for i in range(N)]),
                         held=total([p[i] * TRUTH[i] for i in range(N)]),
                         kl=total([p[i] * math.log(p[i] / REF[i]) if p[i] > 0 else 0 for i in range(N)]),
                         entropy=-total([p[i] * math.log(p[i]) if p[i] > 0 else 0 for i in range(N)]),
                         share=p[EXPLOIT]))
        a = [PROXY[i] - beta * math.log(p[i] / REF[i]) for i in range(N)]
        ab = total([p[i] * a[i] for i in range(N)])
        th = [th[j] + LR * p[j] * (a[j] - ab) for j in range(N)]
    return rows

f1 = lambda x: f'{x:.1f}'
f2 = lambda x: f'{x:.2f}'
def show(x):
    return f'{x}'

print(f"toy: {N} replies, lesson 8.14's reward model and careful-human scores; {STEPS} training steps; three KL strengths (beta)")
for beta, name in RUNS:
    rows = run(beta)
    print(f"beta {show(beta)} ({name}): step, reward model, held-out, KL, entropy, share on the repeated-praise reply")
    for i in SHOW:
        x = rows[i]
        print(f"  {x['step']}: {f2(x['reward'])}, {f2(x['held'])}, {f2(x['kl'])}, {f2(x['entropy'])}, {x['share'] * 100:.0f}%")
    peak = rows[0]
    for x in rows:
        if x['held'] > peak['held']:
            peak = x
    last = rows[-1]
    low = min(x['entropy'] for x in rows)
    print(f"  held-out peak at step {peak['step']}: {f2(peak['held'])} (reward {f2(peak['reward'])}, KL {f2(peak['kl'])}); at the end held-out {f2(last['held'])}, reward {f2(last['reward'])}; lowest entropy {f2(low)}")

# ---- memory (Qwen3-8B: its config.json shapes and the size of its saved files) ----
FILE_BYTES, BF16 = 16381470720, 2
LAYERS, HIDDEN, INTER, VOCAB, HEADS, KV_HEADS, HEAD_DIM = 36, 4096, 12288, 151936, 32, 8, 128
H100_GB = 80
RANK = 16
REPLIES, TOKENS = 512, 1024
TRAIN = 2 + 2 + 12                                  # bytes per parameter: weights, gradients, optimizer states (the ZeRO paper's Adam)
psi = FILE_BYTES // BF16
head = VOCAB * HIDDEN
scalar = psi - head + HIDDEN
q, kv = HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM
linears = [(HIDDEN, q), (HIDDEN, kv), (HIDDEN, kv), (q, HIDDEN), (HIDDEN, INTER), (HIDDEN, INTER), (INTER, HIDDEN)]
adapter = LAYERS * sum(RANK * (i + o) for i, o in linears)
print(f"Qwen3-8B: {psi:,} parameters in the files, output head {head:,}, one-number head model {scalar:,}")
print(f"training state: 2 + 2 + 12 = {TRAIN} bytes per parameter, so {f1(psi * TRAIN / 1e9)} GB for the policy alone; one H100 holds {f1(H100_GB)} GB")
designs = [
    ('four full copies', [('policy', psi, TRAIN), ('value', scalar, TRAIN), ('reference', psi, BF16), ('reward', scalar, BF16)]),
    ('value head on the policy', [('policy and head', psi + HIDDEN, TRAIN), ('reference', psi, BF16), ('reward', scalar, BF16)]),
    ('adapter, reference = adapter off', [('base weights', psi, BF16), ('adapter and head', adapter + HIDDEN, TRAIN), ('reward', scalar, BF16)]),
]
for name, parts in designs:
    t = total([n * b for _, n, b in parts])
    cards = -(-t // (H100_GB * 10**9))
    cols = ' + '.join(f"{lab} {f1(n * b / 1e9)} GB" for lab, n, b in parts)
    print(f"{name}: {cols} = {f1(t / 1e9)} GB, {f1(t / psi)} bytes per parameter, at least {int(cards)} H100")
per_token = 2 * LAYERS * KV_HEADS * HEAD_DIM * BF16
all_kv = per_token * REPLIES * TOKENS
print(f"rollout cache: {per_token:,} bytes per token x {REPLIES} replies x {TOKENS:,} tokens = {f1(all_kv / 1e9)} GB, {f1(all_kv / FILE_BYTES)} times the {f1(FILE_BYTES / 1e9)} GB of weights")
S, P, I1, I2, SEC = 4.9, 60, 200, 400, 330
print(f"InstructGPT 175B: {P} ÷ {S} = {f1(P / S)} times the SFT compute; Llama 2 70B: {SEC} s x {I1} to {I2} iterations = {f1(SEC * I1 / 3600)} to {f1(SEC * I2 / 3600)} hours")
