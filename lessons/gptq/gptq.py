# GPTQ on a made-up 2x8 layer, and the bytes and floor for Qwen3-8B (lesson 5.31). Standard library only; nothing here ran on a GPU.
import math

# ---- Qwen3-8B: sizes from config.json, file sizes from the Hugging Face listing -------------------------------------------
d, ff, layers, vocab, heads, kv_heads, head_dim = 4096, 12288, 36, 151936, 32, 8, 128
mats = [(d, heads * head_dim), (d, kv_heads * head_dim), (d, kv_heads * head_dim), (heads * head_dim, d), (d, ff), (d, ff), (ff, d)]  # (in, out)
lin = sum(i * o for i, o in mats) * layers
emb = head = vocab * d
norms = layers * (2 * d + 2 * head_dim) + d
total = lin + emb + head + norms
rest = (emb + head + norms) * 2                      # embeddings, output layer and norms stay in BF16
print(f"linear weights {lin:,}; embeddings + output layer {emb + head:,}; all {total:,}")
group = 128
inputs = sum(i for i, _ in mats) * layers            # one int32 g_idx entry per input column
def estimate(bits, zero_bits):
    return lin * bits / 8 + lin / group * 2 + lin / group * zero_bits / 8 + inputs * 4 + rest
real_bf16 = 3996250744 + 3993160032 + 3959604768 + 3187841392 + 1244659840
real4, real8 = 3977460544 + 2126456480, 3959873080 + 3952558800 + 1691501432
print(f"BF16 weights {total * 2:,} bytes (file {real_bf16:,})")
for name, est, real in (("4-bit", estimate(4, 4), real4), ("8-bit", estimate(8, 8), real8)):
    print(f"{name} GPTQ file: estimate {int(est):,} bytes, real {real:,} bytes ({(real - est) / real * 100:.4f}% off), {real_bf16 / real:.2f}x smaller than the BF16 file")
print(f"BF16 left in the 4-bit file: {rest / real4 * 100:.1f}%; bits per quantized weight with scales, zeros and index: {(real4 - rest) / lin * 8:.2f}")

# decode floor: read the weights and the K and V of the context, write one token's K and V, at 3.35 TB/s
ctx, kv = 600 + 250, 2 * kv_heads * head_dim * layers * 2
def floor_ms(weight_bytes):
    return (weight_bytes + ctx * kv + kv) / 3.35e12 * 1000
print(f"decode floor at context {ctx}: BF16 {floor_ms(total * 2):.2f} ms, 8-bit file {floor_ms(real8):.2f} ms, 4-bit file {floor_ms(real4):.2f} ms (floors by our model, counting every stored weight: {floor_ms(total * 2) / floor_ms(real8):.2f}x and {floor_ms(total * 2) / floor_ms(real4):.2f}x lower than BF16)")
emb_bytes = vocab * d * 2                            # the embedding table, which a decode step only looks up
print(f"without the embedding table ({emb_bytes:,} bytes): BF16 {floor_ms(total * 2 - emb_bytes):.2f} ms, 8-bit file {floor_ms(real8 - emb_bytes):.2f} ms, 4-bit file {floor_ms(real4 - emb_bytes):.2f} ms ({floor_ms(total * 2 - emb_bytes) / floor_ms(real8 - emb_bytes):.2f}x and {floor_ms(total * 2 - emb_bytes) / floor_ms(real4 - emb_bytes):.2f}x lower than BF16)")

# ---- GPTQ on W (2 rows x 8 columns) with 12 calibration samples ----------------------------------------------------------
W = [[0.21, -0.34, 0.05, 0.48, -0.12, 0.27, -0.41, 0.09], [-0.18, 0.30, -0.07, 0.52, 0.14, -0.25, 0.38, -0.11]]
X = [[3, 1, -2, 4, 0, -3, 2, 5, -1, 2, -4, 1], [3, 2, -2, 4, 1, -3, 2, 4, -1, 2, -4, 1],
     [-1, 4, 2, -3, 5, 1, -2, 0, 3, -4, 2, -1], [-1, 4, 3, -3, 5, 1, -2, 1, 3, -4, 2, 0],
     [2, -2, 5, 1, -3, 4, 0, -1, 2, 3, -2, 4], [2, -2, 5, 2, -3, 4, 1, -1, 2, 3, -2, 4],
     [0, 3, -1, 2, 4, -2, 3, -5, 1, 1, 2, -3], [1, 3, -1, 2, 4, -2, 3, -5, 1, 2, 2, -3]]
R, C, n = len(W), len(W[0]), len(X[0])
def acc(count, f):                                   # plain left-to-right sum, so the page and this cell agree to the last digit
    a = 0
    for i in range(count):
        a += f(i)
    return a
def code_of(x, s):                                   # INT4 grid: codes -8..7, round half to even
    return min(7, max(-8, round(x / s)))
def inv(A):
    N = len(A)
    M = [list(map(float, r)) + [1.0 if i == j else 0.0 for j in range(N)] for i, r in enumerate(A)]
    for c in range(N):
        p = c
        for r in range(c + 1, N):
            if abs(M[r][c]) > abs(M[p][c]): p = r
        M[c], M[p] = M[p], M[c]
        pv = M[c][c]; M[c] = [t / pv for t in M[c]]
        for r in range(N):
            if r != c:
                f = M[r][c]; M[r] = [a - f * b for a, b in zip(M[r], M[c])]
    return [r[N:] for r in M]
def chol(A):
    N = len(A); L = [[0.0] * N for _ in range(N)]
    for i in range(N):
        for j in range(i + 1):
            s = acc(j, lambda k: L[i][k] * L[j][k])
            L[i][j] = math.sqrt(A[i][i] - s) if i == j else (A[i][j] - s) / L[j][j]
    return L
def hessian(Xm):
    Cn, m = len(Xm), len(Xm[0])
    H = [[2 * acc(m, lambda t: Xm[i][t] * Xm[j][t]) for j in range(Cn)] for i in range(Cn)]
    mean_diag = acc(Cn, lambda i: H[i][i]) / Cn
    lam = 0.01 * mean_diag                            # dampening: 1% of the mean diagonal
    Hd = [[H[i][j] + (lam if i == j else 0) for j in range(Cn)] for i in range(Cn)]
    U = [list(r) for r in zip(*chol(inv(Hd)))]        # upper Cholesky factor of the inverse
    return H, mean_diag, lam, Hd, U
H, mean_diag, lam, Hd, U = hessian(X)
scales = [max(abs(t) for t in row) / 7.5 for row in W]
def rtn_codes():
    return [[code_of(w, scales[r]) for w in W[r]] for r in range(R)]
def gptq_codes(Um, B):
    Wc = [list(r) for r in W]; codes = [[0] * C for _ in range(R)]
    for i in range(0, C, B):
        hi = min(i + B, C); E = [[0.0] * B for _ in range(R)]
        for j in range(i, hi):
            for r in range(R):
                c = code_of(Wc[r][j], scales[r]); codes[r][j] = c
                E[r][j - i] = (Wc[r][j] - c * scales[r]) / Um[j][j]
                for k in range(j, hi): Wc[r][k] -= E[r][j - i] * Um[j][k]
        for r in range(R):
            for k in range(hi, C): Wc[r][k] -= acc(hi - i, lambda t: E[r][t] * Um[i + t][k])
    return codes
def direct_codes():                                  # recompute the inverse of H on the columns still to do, every step
    out = []
    for r in range(R):
        w = list(W[r]); codes = [0] * C; rem = list(range(C))
        for j in range(C):
            Hi = inv([[Hd[a][b] for b in rem] for a in rem]); pos = rem.index(j)
            c = code_of(w[j], scales[r]); err = w[j] - c * scales[r]
            for t, a in enumerate(rem):
                if a != j: w[a] -= err / Hi[pos][pos] * Hi[t][pos]
            codes[j] = c; rem = [a for a in rem if a != j]
        out.append(codes)
    return out
def errors(codes):
    Q = [[c * scales[r] for c in codes[r]] for r in range(R)]
    out = [acc(n, lambda t: acc(C, lambda k: (W[r][k] - Q[r][k]) * X[k][t]) ** 2) for r in range(R)]
    wt = [acc(C, lambda k: (W[r][k] - Q[r][k]) ** 2) for r in range(R)]
    return out, wt
def fl(a, d=4): return "[" + ", ".join(f"{x:.{d}f}" for x in a) + "]"
rtn, g = rtn_codes(), gptq_codes(U, 8)
print(f"H row 0: {H[0]}; lambda {lam} = 1% of {mean_diag}; row scales {fl(scales, 5)}")
for name, codes in (("plain rounding", rtn), ("GPTQ", g)):
    out, wt = errors(codes)
    print(f"{name}: output error per row {fl(out)} total {sum(out):.4f}; weight error per row {fl(wt, 5)} total {sum(wt):.5f}")
for r in range(R):
    print(f"row {r} codes: plain {rtn[r]} GPTQ {g[r]}")
w = list(W[0])
for j in range(C):                                   # one column at a time on row 0
    c = code_of(w[j], scales[0]); e = (w[j] - c * scales[0]) / U[j][j]
    later = [-e * U[j][k] for k in range(j + 1, C)]
    print(f"column {j}: reached {w[j]:+.4f}, code {c:+d}, error {w[j] - c * scales[0]:+.4f}, later columns move by [" + ", ".join(f"{x:+.4f}" for x in later) + "]")
    for k in range(j + 1, C): w[k] -= e * U[j][k]
same = lambda a, b: "yes" if a == b else "no"
print("block sizes 8, 4 and 1 give the same codes: " + same(g, gptq_codes(U, 4)) + "/" + same(g, gptq_codes(U, 1)))
print("recomputing the inverse at every step gives the same codes: " + same(g, direct_codes()))
X2 = [[3 if i == j else 0 for j in range(C)] for i in range(C)]
print("inputs that never move together (H has only a diagonal): GPTQ gives the same codes as plain rounding: " + same(rtn, gptq_codes(hessian(X2)[4], 8)))
