# Serving RAG for Qwen3-8B on one H100 (lesson 10.7): prompt growth, the index size, and a toy of recall against chunks fetched. Standard library only.
# Floors by our model (lesson 5.12): the fewest milliseconds a step can take at the H100's peak speeds. Real steps are slower.
weights = 16381470720                              # Qwen3-8B model.safetensors total_size, bytes
params = weights // 2 - 2 * 151936 * 4096          # weights that multiply per token: all but the two vocabulary matrices
dense = 1979e12 / 2                                # H100 BF16 teraFLOPS, dense (the page's number is with sparsity)
bw = 3.35e12                                       # H100 SXM memory bandwidth, bytes per second
per_tok = 2 * 8 * 128 * 36 * 2                     # K and V x 8 KV heads x 128 x 36 layers x 2 bytes
def prefill(tokens):                               # floor of one pass over `tokens` prompt tokens
    return max(2 * tokens * params / dense, (weights + tokens * per_tok) / bw)

sys_t, k, chunk, ask = 500, 5, 512, 100
plain, full = sys_t + ask, sys_t + k * chunk + ask
print(f"prompt: {sys_t} + {k} x {chunk} + {ask} = {full:,} tokens; prefill floor {prefill(plain) * 1000:.2f} ms without retrieval, {prefill(full) * 1000:.2f} ms with ({prefill(full) / prefill(plain):.1f}x)")

n, d = 1_000_000, 384
print(f"index: {n:,} x 4 x {d} = {n * 4 * d:,} bytes = {n * 4 * d / 1e9:.2f} GB, {round(n * 4 * d / per_tok):,} tokens of KV cache")

# Toy: 1,000 chunks of 8 whole-number coordinates; a question is its chunk's vector plus noise; rank by squared distance.
docs_n, dim, rng, noise, queries, seed = 1000, 8, 16, 4, 500, 11
x = seed
def nxt():
    global x
    x = x * 48271 % 2147483647
    return x
docs = [[nxt() % rng for _ in range(dim)] for _ in range(docs_n)]
ranks = []
for _ in range(queries):
    t = nxt() % docs_n
    qv = [c + nxt() % (2 * noise + 1) - noise for c in docs[t]]
    dist = [sum((c - q) ** 2 for c, q in zip(v, qv)) for v in docs]
    ranks.append(sum(1 for i in range(docs_n) if dist[i] < dist[t] or (dist[i] == dist[t] and i < t)))
for kk in (1, 3, 5, 10, 20):
    hits = sum(1 for r in ranks if r < kk)
    p = sys_t + kk * chunk + ask
    print(f"k={kk}: right chunk found {hits} of {queries} ({hits / queries * 100:.1f}%); prompt {p:,} tokens; prefill floor {prefill(p) * 1000:.2f} ms")
