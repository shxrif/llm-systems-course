# Fewer K and V heads (lesson 2.13): the cache of Qwen3-8B with different K and V head counts, what that does to our floor
# model of one decode step, and two toys: averaging K and V heads (the GQA paper's conversion) and a one-vector latent (MLA's idea).
# Standard library only. Random numbers come from Park and Miller's generator, so every line equals the page's JavaScript.
import math

MUL, MOD = 48271, 2147483647
def lcg(seed):
    x = seed
    def nxt():
        nonlocal x
        x = x * MUL % MOD
        return x
    return nxt

def dot(a, b): return sum(v * b[i] for i, v in enumerate(a))
def vecmat(x, W): return [dot(x, [r[j] for r in W]) for j in range(len(W[0]))]
def softmax(row):
    mx = max(row)
    e = [math.exp(v - mx) for v in row]
    t = sum(e)
    return [v / t for v in e]
def f(x, d): return f"{x + 0:.{d}f}"
def ms(s): return f"{s * 1000:.2f} ms"

# Qwen3-8B (config.json) on one H100 (lesson 5.12's floor: the maths or the reading, whichever takes longer)
layers, heads, head_dim, bf16 = 36, 32, 128, 2
weight_bytes, layer_params = 16381470720, 6946075648     # safetensors total_size; parameters without the embedding matrices
gpu_bytes, bandwidth, flops = 85520809984, 3.35e12, 989.5e12
batch, ctx = 32, 850                                     # chats decoding together, and the story's context
variants = [("mha", heads), ("gqa8", 8), ("gqa4", 4), ("mqa", 1), ("mla", None)]
def per_token(kv):                                       # bytes of cache per token
    if kv is None: return (4 * head_dim + head_dim // 2) * layers * bf16     # MLA-style: latent of 4 head-widths + half a head-width of rotary part
    return 2 * layers * kv * head_dim * bf16
def floor_s(perTok):
    compute = 2 * batch * layer_params / flops
    memory = (weight_bytes + batch * ctx * perTok + batch * perTok) / bandwidth
    return max(compute, memory)
rows = [(k, per_token(kv)) for k, kv in variants]
print(f"cache bytes per token (BF16), Qwen3-8B shape: {'; '.join(f'{k} {p:,}' for k, p in rows)}")
print(f"floor of one step, {batch} chats of {ctx:,} tokens, weights held fixed: {'; '.join(f'{k} {ms(floor_s(p))}' for k, p in rows)}")
print(f"tokens of cache that fit in what the weights leave: {'; '.join(f'{k} {(gpu_bytes - weight_bytes) // p:,}' for k, p in rows)}")

# Toy 1: average the K and V weights of each group of heads, keep every query head
T, D, H, DH, SEED = 5, 16, 8, 4, 7
nxt = lcg(SEED)
def mat(r, c): return [[nxt() % 3 - 1 for _ in range(c)] for _ in range(r)]
X = mat(T, D)
per = []
for _ in range(H):
    wq = mat(D, DH); wk = mat(D, DH); wv = mat(D, DH)
    per.append((wq, wk, wv))
def mean_mats(Ms): return [[sum(Mx[i][j] for Mx in Ms) / len(Ms) for j in range(len(Ms[0][0]))] for i in range(len(Ms[0]))]
def output(groups):
    size, out = H // groups, []
    for h in range(H):
        g = h // size
        mates = per[g * size:(g + 1) * size]
        WK, WV = mean_mats([p[1] for p in mates]), mean_mats([p[2] for p in mates])
        q = vecmat(X[T - 1], per[h][0])
        K, V = [vecmat(x, WK) for x in X], [vecmat(x, WV) for x in X]
        a = softmax([dot(q, k) / math.sqrt(DH) for k in K])
        out.extend(sum(w * V[j][c] for j, w in enumerate(a)) for c in range(DH))
    return out
base = output(H)
norm = lambda v: math.sqrt(dot(v, v))
for g in (8, 4, 2, 1):
    o = output(g)
    change = norm([v - base[i] for i, v in enumerate(o)]) / norm(base)
    print(f"toy, {g} K/V heads for {H} query heads: {2 * g * DH} numbers per token, output changes by {f(change, 3)} of its size")

# Toy 2: keep one small latent per token; fold the key matrix into the query so keys are never rebuilt
T2, D2, H2, DH2, DC, SEED2 = 5, 16, 8, 4, 4, 11
nxt = lcg(SEED2)
X2 = mat(T2, D2); WD = mat(D2, DC)
hs = []
for _ in range(H2):
    wq = mat(D2, DH2); uk = mat(DC, DH2); uv = mat(DC, DH2)
    hs.append((wq, uk, uv))
C = [vecmat(x, WD) for x in X2]
max_diff = 0
for wq, uk, uv in hs:
    q = vecmat(X2[T2 - 1], wq)
    K, V = [vecmat(c, uk) for c in C], [vecmat(c, uv) for c in C]
    full = softmax([dot(q, k) / math.sqrt(DH2) for k in K])
    q_abs = [dot(row, q) for row in uk]
    sc = [dot(q_abs, c) for c in C]
    small = softmax([v / math.sqrt(DH2) for v in sc])
    out_full = [sum(w * V[j][c] for j, w in enumerate(full)) for c in range(DH2)]
    mix = [sum(w * C[j][c] for j, w in enumerate(small)) for c in range(DC)]
    out_small = vecmat(mix, uv)
    max_diff = max(max_diff, *[abs(v - out_small[i]) for i, v in enumerate(out_full)], *[abs(v - dot(q, K[j])) for j, v in enumerate(sc)])
full_n = 2 * H2 * DH2
print(f"latent toy: {full_n} numbers per token as K and V, {DC} as the latent ({f(full_n / DC, 0)}x smaller); folded-key scores and outputs agree: {str(max_diff < 1e-9).lower()}")
