# Vocabulary size (lesson 2.3): table shares, the tokenizer swap on Qwen3 shapes, and a toy BPE. Standard library only.
BF16, BW = 2, 3.35e12                              # bytes per BF16 number; H100 SXM memory bandwidth, bytes per second
shapes = [                                         # name, vocab_size, hidden_size, tied, parameters (from the saved configs and indexes)
    ('Mistral-7B', 32000, 4096, False, 14483464192 // 2),
    ('Llama-3.1-8B', 128256, 4096, False, 16060522496 // 2),
    ('Qwen3-8B', 151936, 4096, False, 16381470720 // 2),
    ('Qwen3-0.6B', 151936, 1024, True, 751632384),
]
for name, V, d, tied, params in shapes:
    tables = (1 if tied else 2) * V * d
    print(f"{name}: {V:,} x {d:,} = {V * d:,} per table, tables hold {tables:,} of {params:,} parameters ({tables / params:.1%})")

toks = [('Llama 2', 32000, 3.17), ('Llama 3', 128256, 3.94)]   # vocabulary and characters per token (Llama 3 paper)
def step(V, d, tied, params, V2):                  # weights read per decode step: everything but the input table, at peak bandwidth
    body = params - (1 if tied else 2) * V * d
    return BF16 * (body + V2 * d) / BW
for name, V, d, tied, params in (shapes[2], shapes[3]):
    out = []
    for tn, tv, cpt in toks:
        n, st = 1000 / cpt, step(V, d, tied, params, tv)
        out.append((n, st, n * st))
    (n1, s1, t1), (n2, s2, t2) = out
    print(f"{name} with {toks[0][0]} vs {toks[1][0]} vocabulary, 1000 characters: {n1:.1f} tokens x {s1 * 1000:.3f} ms = {t1 * 1000:.1f} ms; {n2:.1f} tokens x {s2 * 1000:.3f} ms = {t2 * 1000:.1f} ms; {1 - t2 / t1:.1%} less time")

# Toy BPE: 16 words, 4000 random draws (Park-Miller numbers, the same as the page's), merge the most common pair each time.
words = ['the', 'token', 'tokens', 'tokenizer', 'vocabulary', 'embedding', 'embeddings', 'table', 'model', 'models', 'weights', 'tied', 'tying', 'small', 'large', 'language']
x = 7
def draw():
    global x
    x = x * 48271 % 2147483647
    return x % len(words)
counts = {}
for _ in range(4000):
    w = words[min(draw(), draw())]
    counts[w] = counts.get(w, 0) + 1
table = [([*w, '_'], c) for w, c in sorted(counts.items())]
alphabet = len({s for sym, _ in table for s in sym})
def tokens(): return sum(c * len(sym) for sym, c in table)
print(f"toy BPE after 0 merges: vocabulary {alphabet}, {tokens():,} tokens")
for m in range(1, 65):
    pairs = {}
    for sym, c in table:
        for i in range(len(sym) - 1):
            k = sym[i] + ' ' + sym[i + 1]
            pairs[k] = pairs.get(k, 0) + c
    best = None
    for k, c in pairs.items():
        if best is None or c > best[1] or (c == best[1] and k < best[0]): best = (k, c)
    a, b = best[0].split(' ')
    new = []
    for sym, c in table:
        out, i = [], 0
        while i < len(sym):
            if i + 1 < len(sym) and sym[i] == a and sym[i + 1] == b: out.append(a + b); i += 2
            else: out.append(sym[i]); i += 1
        new.append((out, c))
    table = new
    if m in (1, 2, 4, 8, 16, 32, 64): print(f"toy BPE after {m} merges: vocabulary {alphabet + m}, {tokens():,} tokens")
