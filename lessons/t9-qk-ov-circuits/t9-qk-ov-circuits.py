# QK and OV circuits (lesson 9.9): a previous-token head built by hand, and the real shapes of Qwen3-8B. Standard library only.
import math
V, L, scale, runs, seed = 3, 6, 10, 200, 11       # tokens, positions, query strength, random sequences, seed
D, DH = V + L, L                                  # width of one position (token one-hot + position one-hot); head width
def zeros(r, c): return [[0] * c for _ in range(r)]
def mm(A, B): return [[sum(a * B[k][j] for k, a in enumerate(row)) for j in range(len(B[0]))] for row in A]
def tr(A): return [list(c) for c in zip(*A)]
WQ, WK, WV, WO, WOs = zeros(D, DH), zeros(D, DH), zeros(D, DH), zeros(DH, D), zeros(DH, D)
for p in range(L):
    WQ[V + p][p] = scale                          # a query at position p asks for slot p
    if p + 1 < L: WK[V + p][p + 1] = 1            # a key at position p offers slot p + 1
for t in range(V):
    WV[t][t] = 1; WO[t][t] = 1; WOs[t][(t + 1) % V] = 1   # OV copies the token, or writes the next one in the cycle
def softmax(row):
    m = max(row); e = [math.exp(v - m) for v in row]; s = sum(e); return [v / s for v in e]
def rank(M):
    A = [r[:] for r in M]; rk = 0
    for c in range(len(A[0])):
        if rk >= len(A): break
        p = max(range(rk, len(A)), key=lambda r: abs(A[r][c]))
        if abs(A[p][c]) < 1e-9: continue
        A[rk], A[p] = A[p], A[rk]
        for r in range(rk + 1, len(A)):
            f = A[r][c] / A[rk][c]
            for k in range(c, len(A[0])): A[r][k] -= f * A[rk][k]
        rk += 1
    return rk
def head(X, Wo):                                  # plain route: Q, K, V, softmax with a causal mask, W_O
    Q, K, Vv = mm(X, WQ), mm(X, WK), mm(X, WV); S = mm(Q, tr(K))
    A = [softmax([v / math.sqrt(DH) if j <= i else -math.inf for j, v in enumerate(r)]) for i, r in enumerate(S)]
    return S, A, mm(mm(A, Vv), Wo)
def circuits(X, Wo):                              # circuit route: scores from W_QK, output from W_OV
    QK, OV = mm(WQ, tr(WK)), mm(WV, Wo); S = mm(mm(X, QK), tr(X))
    A = [softmax([v / math.sqrt(DH) if j <= i else -math.inf for j, v in enumerate(r)]) for i, r in enumerate(S)]
    return S, A, mm(A, mm(X, OV))
def gap(A, B): return max(abs(a - b) for r, s in zip(A, B) for a, b in zip(r, s))
def argmax(r): return r.index(max(r))
x = seed
gmax = pgap = wsum = 0.0; copy_ok = swap_ok = pos = 0
for _ in range(runs):
    toks = []
    for _ in range(L):
        x = x * 48271 % 2147483647; toks.append(x % V)
    X = [[1 if (c == t or c == V + i) else 0 for c in range(D)] for i, t in enumerate(toks)]
    S1, A1, Y1 = head(X, WO); S2, A2, Y2 = circuits(X, WO); S3, A3, Y3 = head(X, WOs)
    mask = lambda S: [[v if j <= i else 0 for j, v in enumerate(r)] for i, r in enumerate(S)]
    gmax = max(gmax, gap(mask(S1), mask(S2)), gap(Y1, Y2)); pgap = max(pgap, gap(A1, A3))
    for i in range(1, L):
        pos += 1; wsum += A1[i][i - 1]
        copy_ok += argmax(Y1[i][:V]) == toks[i - 1]
        swap_ok += argmax(Y3[i][:V]) == (toks[i - 1] + 1) % V
print(f"W_QK rank {rank(mm(WQ, tr(WK)))} and W_OV rank {rank(mm(WV, WO))}, in a space of width {D} with head width {DH}")
print(f"scores and outputs through W_QK and W_OV match the plain route: {'yes' if gmax < 1e-12 else 'no'}")
print(f"previous-token head: mean weight on the previous token {wsum / pos:.4f}; the largest written token is the previous one in {copy_ok:,} of {pos:,} positions")
print(f"W_OV swapped to the next token in the cycle: pattern unchanged: {'yes' if pgap == 0 else 'no'}; the largest written token is the next one in {swap_ok:,} of {pos:,} positions")

hidden, heads, kv, head_dim, layers = 4096, 32, 8, 128, 36      # Qwen3-8B config.json
full, factored = hidden * hidden, 2 * hidden * head_dim
print(f"Qwen3-8B: W_QK for one head has {full:,} entries; W_Q and W_K together hold {factored:,} ({full // factored}x fewer); rank at most {head_dim}")
print(f"{layers * heads:,} query heads in all, {heads // kv} of them sharing each key and value head")
