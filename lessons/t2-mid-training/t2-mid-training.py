# Mid-training for Qwen3-8B (lesson 2.20): what one token costs at a short and a long context, and a one-number toy
# of "the model follows its recent data". Standard library only.
CFG = dict(layers=36, hidden=4096, heads=32, kv_heads=8, head_dim=128, inter=12288, vocab=151936)   # Qwen3-8B config.json
A = CFG['heads'] * CFG['head_dim']
kv = CFG['kv_heads'] * CFG['head_dim']
per_layer = CFG['hidden'] * A + 2 * CFG['hidden'] * kv + A * CFG['hidden'] + 3 * CFG['hidden'] * CFG['inter'] + 2 * CFG['head_dim'] + 2 * CFG['hidden']
non_emb = CFG['layers'] * per_layer + CFG['hidden']
head = CFG['vocab'] * CFG['hidden']
print(f"non-embedding parameters: {non_emb:,}; output layer: {head:,}")

SHORT = 4096
def attn(L):                                   # attention multiply-adds for one token: every earlier position, every layer
    return 4 * CFG['layers'] * A * ((L + 1) / 2)
dense = 2 * (non_emb + head)                   # two FLOPs per weight the token passes through
base = dense + attn(SHORT)
for L in (4096, 32768, 131072):
    a = attn(L)
    print(f"context {L:,}: matrix part {dense / 1e9:.1f} GFLOP, attention part {a / 1e9:.1f} GFLOP, attention share {a / (dense + a) * 100:.1f}%, {(dense + a) / base:.2f}x the {SHORT:,} cost")

# The toy: w follows its data, w = w + rate * (x - w). Source A is plentiful, noisy and a little off; B is clean. Truth is 1.
# Park-Miller random numbers, the same as the page's.
MUL, MOD = 48271, 2147483647
STEPS, DECAY, LR, TRUTH = 5000, 1000, 0.05, 1
A_SRC, B_SRC = (0.9, 2), (1, 0.5)              # (mean, spread)
B_EVERY, B_STEPS, TRIALS, SEED = 5, 1000, 200, 7
SQ = 12 ** 0.5
def src_last(t): return 'b' if t >= STEPS - B_STEPS else 'a'
def src_first(t): return 'b' if t < B_STEPS else 'a'
def src_spread(t): return 'b' if t % B_EVERY == 0 else 'a'
def src_a(t): return 'a'
runs = [('flat rate, A only', False, src_a), ('decay, A only', True, src_a), ('decay, B first', True, src_first),
        ('decay, B spread', True, src_spread), ('decay, B last', True, src_last)]
def lr_at(t, decay):
    return LR * (STEPS - t) / DECAY if decay and t >= STEPS - DECAY else LR
x = SEED
sq = [0.0] * len(runs)
tot = [0.0] * len(runs)
for _ in range(TRIALS):
    u = []
    for _ in range(STEPS):
        x = x * MUL % MOD
        u.append(x / MOD)
    for i, (name, decay, src) in enumerate(runs):
        w = 0.0
        for t in range(STEPS):
            mean, sigma = A_SRC if src(t) == 'a' else B_SRC
            w += lr_at(t, decay) * (mean + sigma * (u[t] - 0.5) * SQ - w)
        sq[i] += (w - TRUTH) * (w - TRUTH)
        tot[i] += w
for i, (name, _, _) in enumerate(runs):
    print(f"{name}: typical error {(sq[i] / TRIALS) ** 0.5:.3f}, average final value {tot[i] / TRIALS:.3f}")
