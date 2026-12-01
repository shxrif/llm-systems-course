# Lesson 2.9: the decode loop and the KV cache. The cache size for Qwen3-8B, the work with and without a cache, and a toy
# one-head model that gives the same tokens both ways. Standard library only.
import math
layers, kv_heads, head_dim, bf16 = 36, 8, 128, 2           # Qwen3-8B config.json; BF16 is two bytes
per_token = 2 * layers * kv_heads * head_dim * bf16        # K and V, every layer
print(f"cache per token: 2 x {layers} x {kv_heads} x {head_dim} x {bf16} = {per_token:,} bytes")
p, n = 600, 500                                            # the story's chat: prompt tokens, answer tokens
no_cache = n * p + n * (n - 1) // 2                        # step i pushes p + i tokens through again
with_cache = p + n - 1                                     # the prompt once, then one token per step
print(f"tokens through the network: without cache {no_cache:,}, with cache {with_cache:,} ({no_cache / with_cache:.0f}x)")
print(f"cache at the end of the chat: {(p + n) * per_token:,} bytes for {p + n:,} tokens")

# Toy: one head, one layer, six tokens, four numbers per token, random weights (Park-Miller, as in the page).
V, d, prompt, new = 6, 4, [0, 3, 1], 8
x = 7
def nxt():
    global x
    x = x * 48271 % 2147483647
    return ((x % 2001) - 1000) / 1000
mat = lambda r, c: [[nxt() for _ in range(c)] for _ in range(r)]
E, Wq, Wk, Wv, Wo = mat(V, d), mat(d, d), mat(d, d), mat(d, d), mat(d, V)
def vec_mat(v, W):
    out = []
    for j in range(len(W[0])):
        s = 0
        for i in range(len(v)): s += v[i] * W[i][j]
        out.append(s)
    return out
def dot(a, b):
    s = 0
    for i in range(len(a)): s += a[i] * b[i]
    return s
def project(t): return vec_mat(E[t], Wq), vec_mat(E[t], Wk), vec_mat(E[t], Wv)
def scores(t, q, K, Vs):
    sc = [dot(q, k) / math.sqrt(d) for k in K]
    mx = max(sc); ex = [math.exp(s - mx) for s in sc]
    tot = 0
    for e in ex: tot += e
    out = [0] * d
    for j, e in enumerate(ex):
        w = e / tot
        for i in range(d): out[i] += w * Vs[j][i]
    return vec_mat([E[t][i] + out[i] for i in range(d)], Wo)
def argmax(a):
    b = 0
    for i, v in enumerate(a):
        if v > a[b]: b = i
    return b
seq, fw_no, gen_no, all_no = list(prompt), 0, [], []
for _ in range(new):                                       # without a cache: the whole text, every step
    rows = [project(t) for t in seq]; fw_no += len(seq)
    sc = scores(seq[-1], rows[-1][0], [r[1] for r in rows], [r[2] for r in rows])
    all_no.append(sc); t = argmax(sc); gen_no.append(t); seq.append(t)
K, Vs, gen_yes, all_yes, fw_yes, cur = [], [], [], [], 0, None
for t in prompt:                                           # with a cache: the prompt once ...
    q, k, v = project(t); fw_yes += 1; K.append(k); Vs.append(v); cur = (t, q)
for s in range(new):                                       # ... then one new token per step
    sc = scores(cur[0], cur[1], K, Vs)
    all_yes.append(sc); t = argmax(sc); gen_yes.append(t)
    if s < new - 1:
        q, k, v = project(t); fw_yes += 1; K.append(k); Vs.append(v); cur = (t, q)
diff = max(abs(a - b) for u, w in zip(all_no, all_yes) for a, b in zip(u, w))
print(f"toy: prompt {prompt}, then {new} new tokens")
print(f"without cache: {gen_no} after {fw_no} token-forwards")
print(f"with cache:    {gen_yes} after {fw_yes} token-forwards")
print(f"same tokens: {'yes' if gen_no == gen_yes else 'no'}; largest difference between the scores: {diff:.9f}")
