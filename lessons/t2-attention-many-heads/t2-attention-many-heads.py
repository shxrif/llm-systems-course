# Attention with many heads (lesson 2.4): a tiny attention layer with whole-number weights, the cost of splitting into heads,
# why scores are divided by the square root of d_k, and Qwen3-8B's attention sizes. Standard library only.
import math

MUL, MOD = 48271, 2147483647                         # Park-Miller random numbers, the same as the page's
def lcg(seed):
    x = seed
    def nxt():
        nonlocal x
        x = x * MUL % MOD
        return x
    return nxt

def dot(a, b): return sum(v * b[i] for i, v in enumerate(a))
def mm(A, B): return [[dot(r, [row[j] for row in B]) for j in range(len(B[0]))] for r in A]
def tr(A): return [[r[j] for r in A] for j in range(len(A[0]))]
def softmax(row):                                    # -inf entries are masked: they get weight 0
    mx = max(row)
    e = [math.exp(v - mx) for v in row]
    t = sum(e)
    return [v / t for v in e]
def f(x, d): return f"{x + 0:.{d}f}"

T, D, H, SEED = 4, 8, 2, 3                           # tokens, model width, heads, seed
dh = D // H
nxt = lcg(SEED)
def mat(r, c): return [[nxt() % 3 - 1 for _ in range(c)] for _ in range(r)]
X = mat(T, D)
per = []
for h in range(H):
    WQ, WK, WV = mat(D, dh), mat(D, dh), mat(D, dh)
    Q, K, V = mm(X, WQ), mm(X, WK), mm(X, WV)
    S = mm(Q, tr(K))
    scaled = [[v / math.sqrt(dh) for v in r] for r in S]
    A = [softmax([v if j <= i else -math.inf for j, v in enumerate(r)]) for i, r in enumerate(scaled)]
    per.append((S, scaled, A, mm(A, V)))
WO = mat(D, D)
C = [[v for p in per for v in p[3][i]] for i in range(T)]
Y = mm(C, WO)

print(f"x: {T} tokens x {D} numbers. Each of {H} heads: W_Q, W_K, W_V are {D}x{dh}; Q, K, V are {T}x{dh}; scores are {T}x{T}")
for h, (S, scaled, A, _) in enumerate(per):
    i = T - 1
    print(f"head {h + 1}, token {T}: scores {' '.join(str(v) for v in S[i])} | divided by sqrt({dh}): {' '.join(f(v, 1) for v in scaled[i])} | weights {' '.join(f(v, 3) for v in A[i])} | sum {f(sum(A[i]), 3)}")
print(f"head 1, token 2: weights {' '.join(f(v, 3) for v in per[0][2][1])}")
print(f"token {T} output: {' '.join(f(v, 2) for v in Y[T - 1])}")
for h in (1, 2, 4, 8):                               # more heads, narrower heads, the same number of weights
    print(f"{h} heads of {D // h}: W_Q, W_K, W_V, W_O hold {4 * h * D * (D // h)} numbers")

nxt = lcg(5)
def sign(): return nxt() % 2 * 2 - 1
def vec(n): return [sign() for _ in range(n)]
KEYS, TRIALS = 8, 400
for dk in (4, 64, 512):                              # random +1/-1 numbers: the spread of q.k grows with d_k
    s_sum = s_sq = n = mu = ms = 0
    for _ in range(TRIALS):
        q = vec(dk)
        s = [dot(q, vec(dk)) for _ in range(KEYS)]
        for v in s: s_sum += v; s_sq += v * v; n += 1
        mu += max(softmax(s)); ms += max(softmax([v / math.sqrt(dk) for v in s]))
    m = s_sum / n
    var = s_sq / n - m * m
    print(f"d_k {dk}: variance of q.k {f(var, 1)} (scaled {f(var / dk, 2)}); mean largest of {KEYS} weights {f(mu / TRIALS, 3)} unscaled, {f(ms / TRIALS, 3)} scaled")

layers, hidden, heads, kv_heads, head_dim = 36, 4096, 32, 8, 128      # Qwen3-8B config.json
q, k = hidden * heads * head_dim, hidden * kv_heads * head_dim
o = heads * head_dim * hidden
layer = q + k + k + o
print(f"Qwen3-8B per layer: q_proj {q:,} + k_proj {k:,} + v_proj {k:,} + o_proj {o:,} = {layer:,}; {layers} layers = {layer * layers:,}")
ctx = 850                                            # tokens in the story's chat (600 prompt + half of a 500-token answer)
print(f"cache per token: {2 * layers * kv_heads * head_dim * 2:,} bytes; scores per layer for {ctx:,} tokens: {heads * ctx * ctx:,}")
