# The KV cache of Qwen3-8B on one H100 (lesson 5.35): bytes per token, how many requests fit with a smaller cache, the step floors,
# the long-context case, and a seeded demo of where the scale goes. Standard library only.
# Nothing here is measured on a GPU. The sizes are arithmetic on the model config; the demo numbers are made up (Park-Miller random numbers).
import math

files = {'BF16': [3996250744, 3993160032, 3959604768, 3187841392, 1244659840], 'AWQ': [4853922024, 1244659840]}   # the Hub's listing, bytes per shard (lesson 5.34)
params = 8190735360                 # Qwen3-8B, the Hub's parameter count
embed = 2 * 151936 * 4096           # embedding and output layer: left out of the matrix work here (lesson 5.12's model counts the layer matrices only)
bw = 3.35e12                        # H100 SXM memory bandwidth, bytes per second
peak = 1979e12 / 2                  # BF16 tensor cores, the page's number "with sparsity" halved
layers, kv_heads, head_dim = 36, 8, 128
ctx, longest = 850, 40960           # lesson 5.25's chat, and Qwen3-8B's longest context
card, util = 80 * 10**9, 0.92       # the product page's 80 GB; vLLM's default share of it
kivi_bits, kivi_group, kivi_window = 2, 32, 128   # KIVI's setting: bits, tokens per group, tokens kept in BF16 (a full window is the worst case)
group, meta = 64, 32                # numbers per group, and the bits of one 16-bit scale plus one 16-bit zero point (our assumption)

kv_tok = 2 * kv_heads * head_dim * layers * 2         # BF16 K and V of one token, all layers
file = sum(files['BF16'])
pool = util * card - file
print(f"cache per token: {layers} x {kv_heads} x {head_dim} x 2 x 2 = {kv_tok:,} bytes; one {ctx}-token request {ctx * kv_tok / 1e6:.1f} MB; one {longest:,}-token request {longest * kv_tok / 1e9:.3f} GB")
print(f"pool: {pool / 1e9:.2f} GB = {pool / kv_tok:,.0f} tokens of BF16 cache")
for name, bits in (('BF16', 16), ('FP8', 8), ('8-bit, groups', 8 + meta / group), ('4-bit, groups', 4 + meta / group)):
    tokens = pool / (kv_tok * bits / 16)
    print(f"{name}: {bits:.3f} bits per number, x{16 / bits:.2f} smaller, {tokens / ctx:.1f} requests of {ctx} tokens, {tokens / longest:.1f} of {longest:,}")

def floor(reqs, share=1.0, tokens=ctx):             # seconds: read the weights and every request's cache; the math is the other limit
    memory = (file + reqs * (tokens + 1) * kv_tok * share) / bw
    work = 2 * reqs * (params - embed) / peak
    return max(memory, work)

full = int(pool / kv_tok / ctx)                      # requests of 850 tokens the BF16 pool holds
full8 = int(2 * pool / kv_tok / ctx)                 # and the FP8 pool
for r in (16, 64, full):
    bf, q = floor(r), floor(r, 0.5)
    print(f"{r} requests at {ctx} tokens: step floor {bf * 1000:.2f} ms with a BF16 cache, {q * 1000:.2f} ms with FP8, {1 - q / bf:.1%} shorter")
print(f"full pool: BF16 cache {full} requests, floor {floor(full) * 1000:.2f} ms; FP8 cache {full8} requests, floor {floor(full8, 0.5) * 1000:.2f} ms")
fit = int(pool / kv_tok / longest)                   # requests of 40,960 tokens
fit8 = int(2 * pool / kv_tok / longest)
print(f"at {longest:,} tokens: BF16 cache {fit} requests, floor {floor(fit, 1.0, longest) * 1000:.2f} ms; FP8 cache {fit8} requests, floor {floor(fit8, 0.5, longest) * 1000:.2f} ms; the same {fit} requests with FP8: {floor(fit, 0.5, longest) * 1000:.2f} ms")

awq_pool = util * card - sum(files['AWQ'])
print(f"with the AWQ file: pool {awq_pool / 1e9:.2f} GB, {awq_pool / kv_tok / ctx:.1f} requests of {ctx} tokens with a BF16 cache, {2 * awq_pool / kv_tok / ctx:.1f} with FP8")
print(f"cache bytes equal weight bytes at {round(file / (ctx * kv_tok))} requests of {ctx} tokens with BF16, {round(2 * file / (ctx * kv_tok))} with FP8; per request {(ctx + 1) * kv_tok / bw * 1e6:.1f} us to read the BF16 cache, {(ctx + 1) * kv_tok / 2 / bw * 1e6:.1f} us with FP8, {2 * (params - embed) / peak * 1e6:.1f} us of matrix math at peak")
def window(n):                                      # effective bits per number with a full BF16 window: the worst case
    q = kivi_bits + meta / kivi_group
    return ((n - kivi_window) * q + kivi_window * 16) / n
print(f"KIVI with a full {kivi_window}-token window: {window(ctx):.2f} bits (x{16 / window(ctx):.2f}) at {ctx} tokens, {window(longest):.2f} bits (x{16 / window(longest):.2f}) at {longest:,}")
llama_itl = [m + k * ctx for m, k in ((6.44, 4.37e-05), (6.58, 2.37e-05))]   # the FP8 blog's fit for Llama-3.1-8B: intercept ms + slope ms/token x tokens
print(f"Llama-3.1-8B fit at {ctx} tokens (their numbers): {llama_itl[0]:.2f} ms with a BF16 cache, {llama_itl[1]:.2f} ms with FP8, {llama_itl[1] / llama_itl[0] - 1:.1%} slower")

# Demo, made-up numbers: 64 tokens x 16 channels of "keys", two channels 20 times larger. One scale per tensor, per token, per channel.
def quant(vals, bits):                               # min-max, nearest level
    lo, hi = min(vals), max(vals)
    step = (hi - lo) / (2 ** bits - 1)
    return [lo + math.floor((v - lo) / step + 0.5) * step for v in vals]

def demo(bits, T=64, C=16, big=(3, 11), boost=20, seed=535):
    x, K = seed, []
    for _ in range(T):
        for c in range(C):
            x = x * 48271 % 2147483647
            K.append((2 * (x / 2147483647) - 1) * (boost if c in big else 1))
    tensor = quant(K, bits)
    token, channel = [0.0] * len(K), [0.0] * len(K)
    for t in range(T):
        row = quant(K[t * C:(t + 1) * C], bits)
        for c in range(C): token[t * C + c] = row[c]
    for c in range(C):
        col = quant([K[t * C + c] for t in range(T)], bits)
        for t in range(T): channel[t * C + c] = col[t]
    def rel(d):                                      # error on the ordinary channels, as a share of their size
        num = den = 0.0
        for t in range(T):
            for c in range(C):
                if c not in big:
                    v = K[t * C + c]; e = v - d[t * C + c]; num += e * e; den += v * v
        return math.sqrt(num / den)
    return rel(tensor), rel(token), rel(channel), C - len(big)

for bits in (4, 8):
    a, b, c, n = demo(bits)
    print(f"demo keys at {bits} bits, error on the {n} ordinary channels as a share of their size: one scale per tensor {a * 100:.1f}%, per token {b * 100:.1f}%, per channel {c * 100:.1f}%")
