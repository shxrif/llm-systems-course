# Why the two scaling papers disagreed (lesson 7.6): the head arithmetic for two Qwen3 configs, a toy of how a long warmup tilts the
# exponent, and the exponent implied by two sets of printed constants. Standard library only. Our arithmetic, not a measurement.
import math

def head(h, layers, heads, kv, hd, inter, vocab):
    per_layer = h * heads * hd + 2 * h * kv * hd + heads * hd * h + 3 * h * inter   # attention q,k,v,o + gated MLP; norms ignored
    non_emb, head_params = layers * per_layer, h * vocab
    return non_emb, head_params
for name, cfg in (("Qwen3-8B", (4096, 36, 32, 8, 128, 12288, 151936)), ("Qwen3-0.6B", (1024, 28, 16, 8, 128, 3072, 151936))):
    n, hp = head(*cfg)
    print(f"{name}: non-embedding {n:,}, head {hp:,}, head adds {hp / n:.2%}")

A, ALPHA, B, BETA, E = 482.01, 0.3478, 2085.43, 0.3658, 1.8172            # the refit law (Besiroglu et al.)
def loss(n, d): return E + A / n ** ALPHA + B / d ** BETA
def best_n(c, warm):
    bn, bl = 0.0, float("inf")
    for i in range(4001):
        n = 10 ** (6 + i * 6 / 4000)
        d = c / (6 * n); w = warm(n)
        if d <= w: continue
        l = loss(n, d - w)
        if l < bl: bl, bn = l, n
    return bn
W = 3000 * 2 ** 19
none, kaplan, by_n = (lambda n: 0), (lambda n: W), (lambda n: n)
def slope(es, warm):
    x, y = es, [math.log10(best_n(10 ** e, warm)) for e in es]
    mx, my = sum(x) / len(x), sum(y) / len(y)
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / sum((a - mx) ** 2 for a in x)
for e in (17, 18, 19, 20):
    c = 10 ** e
    print(f"C = 1e{e}: N* {best_n(c, none) / 1e6:.1f}M with no warmup cost, {best_n(c, kaplan) / 1e6:.1f}M with {W:,} warmup tokens")
es = [17, 17.5, 18, 18.5, 19, 19.5, 20]
print(f"exponent of N* in C: {slope(es, none):.3f} (no warmup cost), {slope(es, kaplan):.3f} (warmup {W:,} tokens), {slope(es, by_n):.3f} (warmup = N); beta/(alpha+beta) gives {BETA / (ALPHA + BETA):.3f}")
print(f"implied exponent: printed fit {0.2849 / (0.3392 + 0.2849):.3f}, refit {BETA / (ALPHA + BETA):.3f}")
