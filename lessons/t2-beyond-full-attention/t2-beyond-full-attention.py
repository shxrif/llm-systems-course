# Beyond full attention (lesson 2.14): a window and a running sum on 8 tokens, and what each design does to the cache of Qwen3-8B
# (what-ifs on its shape) and of Qwen3-Next-80B-A3B (its real shape). Standard library only.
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
def softmax(row):
    mx = max(row)
    e = [math.exp(v - mx) for v in row]
    t = sum(e)
    return [v / t for v in e]
def phi(x): return [max(v, 0) + 1 for v in x]        # our simple positive feature map (the paper uses elu + 1)
def f(x, d): return f"{x + 0:.{d}f}"
def fmt(n): return f"{n:,}"

T, D, W, SEED = 8, 4, 3, 11                          # tokens, head size, window, seed
SIZES = [8, 64, 512]
nxt = lcg(SEED)
def draw(): return [[nxt() % 3 - 1 for _ in range(D)] for _ in range(T)]
Q, K, V = draw(), draw(), draw()
last = T - 1
def scores(i, frm): return [dot(Q[i], K[frm + j]) / math.sqrt(D) for j in range(i - frm + 1)]
def mix(w, frm): return [sum(wi * V[frm + j][c] for j, wi in enumerate(w)) for c in range(D)]
frm = last - W + 1
w_full, w_win = softmax(scores(last, 0)), softmax(scores(last, frm))
y_full, y_win = mix(w_full, 0), mix(w_win, frm)
dropped = sum(w_full[:frm])
par = []
for i in range(T):
    pq = phi(Q[i]); den = 0; num = [0] * D
    for j in range(i + 1):
        a = dot(pq, phi(K[j])); den += a
        for c in range(D): num[c] += a * V[j][c]
    par.append([v / den for v in num])
S = [[0] * D for _ in range(D)]; z = [0] * D; rec = []
for i in range(T):
    pk, pq = phi(K[i]), phi(Q[i])
    for a in range(D):
        z[a] += pk[a]
        for c in range(D): S[a][c] += pk[a] * V[i][c]
    den = dot(pq, z)
    rec.append([sum(pq[a] * S[a][c] for a in range(D)) / den for c in range(D)])
max_diff = max(abs(par[i][c] - rec[i][c]) for i in range(T) for c in range(D))
state = D * D + D

print(f"toy: {T} tokens, head size {D}, whole-number q, k, v; the last token is token {T}")
print("full attention, last token: weights " + " ".join(f(v, 3) for v in w_full))
print(f"window of {W}, last token: weights " + " ".join(f(v, 3) for v in w_win) + f" (the full weights of the {frm} tokens outside the window summed to {f(dropped, 3)})")
print("output full " + " ".join(f(v, 2) for v in y_full) + " | output window " + " ".join(f(v, 2) for v in y_win))
print("linear attention, last token: parallel " + " ".join(f(v, 3) for v in par[last]) + " | running sum " + " ".join(f(v, 3) for v in rec[last])
      + " | largest difference over all tokens " + ("below 1e-9" if max_diff < 1e-9 else f(max_diff, 9)))
for n in SIZES: print(f"{n} tokens: softmax cache holds {2 * n * D} numbers, linear state holds {state}")

# Qwen3-8B what-ifs (it really has full attention in all 36 layers)
layers, kv_heads, head_dim, bf16 = 36, 8, 128, 2
per_layer = 2 * kv_heads * head_dim * bf16
def kv(kinds, L): return sum(per_layer * (L if k == 'full' else min(L, k)) for k in kinds)
full = ['full'] * layers
win = [4096] * layers
gem = [1024 if i % 6 < 5 else 'full' for i in range(layers)]
print(f"Qwen3-8B cache per token per layer: {fmt(per_layer)} bytes ({kv_heads} kv heads x {head_dim} x 2 x {bf16})")
for L in [850, 4096, 32768]:
    print(f"{fmt(L)} tokens: full {fmt(kv(full, L))} | mistral {fmt(kv(win, L))} | gemma {fmt(kv(gem, L))}")

# Qwen3-Next-80B-A3B: real config numbers
n_layers, interval, n_kv, n_head, v_heads, k_dim, v_dim = 48, 4, 2, 256, 32, 128, 128
L = 32768
n_full = n_layers // interval
n_lin = n_layers - n_full
per_tok = 2 * n_kv * n_head * bf16
state_bytes = v_heads * k_dim * v_dim * bf16
kv_sum, fixed = n_full * per_tok * L, n_lin * state_bytes
conv_elems = (2 * 16 * k_dim + v_heads * v_dim) * 4           # 16 key heads, convolution width 4
print(f"Qwen3-Next-80B-A3B convolution state per linear layer (left out of the total): {fmt(conv_elems)} numbers = {fmt(conv_elems * bf16)} bytes")
print(f"Qwen3-Next-80B-A3B at {fmt(L)} tokens: {n_full} full layers x {fmt(per_tok)} bytes per token = {fmt(kv_sum)}; {n_lin} linear layers x {fmt(state_bytes)} bytes of state = {fmt(fixed)}; total {fmt(kv_sum + fixed)}; all {n_layers} full would be {fmt(n_layers * per_tok * L)}")
