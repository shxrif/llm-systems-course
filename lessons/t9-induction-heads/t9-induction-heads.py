# Induction heads (lesson 9.16): a two-layer model built by hand, no training. Standard library only.
import math
V, H, S, runs, seed = 8, 6, 40, 200, 7            # tokens, copy length, query strength, random sequences, seed
NT, L = V + 1, 1 + 2 * H                          # token slots (one is the start token), sequence length
D = NT + L + NT                                   # blocks: token | place | previous-token slot
TOK, POS, PREV = 0, NT, NT + L
def zeros(r, c): return [[0] * c for _ in range(r)]
def mm(A, B): return [[sum(a * B[k][j] for k, a in enumerate(row)) for j in range(len(B[0]))] for row in A]
def tr(A): return [list(c) for c in zip(*A)]
Q1, K1, V1, O1 = zeros(D, L), zeros(D, L), zeros(D, L), zeros(L, D)
for p in range(L):
    Q1[POS + p][p] = S                            # layer 1: a query at place p asks for slot p
    if p + 1 < L: K1[POS + p][p + 1] = 1          # a key at place p offers slot p + 1
for t in range(NT):
    V1[TOK + t][t] = 1; O1[t][PREV + t] = 1       # layer 1 copies the token into the previous-token slot
Q2, Kp, Kc, V2, O2 = zeros(D, NT), zeros(D, NT), zeros(D, NT), zeros(D, NT), zeros(NT, NT)
for t in range(NT):
    Q2[TOK + t][t] = S; Kp[PREV + t][t] = 1; Kc[TOK + t][t] = 1; V2[TOK + t][t] = 1; O2[t][t] = 1
def softmax(row):
    m = max(row); e = [math.exp(v - m) for v in row]; s = sum(e); return [v / s for v in e]
def attend(Q, K, d):
    Sc = mm(Q, tr(K))
    return [softmax([v / math.sqrt(d) if j <= i else -math.inf for j, v in enumerate(r)]) for i, r in enumerate(Sc)]
def run(seq, mode='full'):
    X = [[1 if (c == TOK + t or c == POS + i) else 0 for c in range(D)] for i, t in enumerate(seq)]
    A1 = attend(mm(X, Q1), mm(X, K1), L)
    Y1 = mm(mm(A1, mm(X, V1)), O1)
    X1 = [[v + (0 if mode == 'noPrev' else Y1[i][c]) for c, v in enumerate(r)] for i, r in enumerate(X)]
    A2 = attend(mm(X1, Q2), mm(X1, Kc if mode == 'curKey' else Kp), NT)
    return A1, A2, mm(A2, mm(X1, V2))
def best(row):
    real = row[:V]; m = max(real)
    return real.index(m) if real.count(m) == 1 else -1
x = seed
def draw():
    global x
    x = x * 48271 % 2147483647; return x
def perm():
    a = list(range(V))
    for i in range(V - 1, 0, -1):
        j = draw() % (i + 1); a[i], a[j] = a[j], a[i]
    return a[:H]
BOS = V
prevW = prevN = 0; prevAsInd = indW = indPrev = noPrevW = curW = 0.0; full = noPrev = cur = fresh = pos = 0
for _ in range(runs):
    a, b = perm(), perm()
    rep, fr = [BOS] + a + a, [BOS] + a + b
    f, npv, ck, fz = run(rep), run(rep, 'noPrev'), run(rep, 'curKey'), run(fr)
    for i in range(1, L): prevN += 1; prevW += f[0][i][i - 1]
    for i in range(H + 1, 2 * H):
        pos += 1; j = i - H + 1
        indW += f[1][i][j]; noPrevW += npv[1][i][j]; curW += ck[1][i][i - H]
        prevAsInd += f[0][i][j]; indPrev += f[1][i][i - 1]
        full += best(f[2][i]) == rep[i + 1]; noPrev += best(npv[2][i]) == rep[i + 1]
        cur += best(ck[2][i]) == rep[i + 1]; fresh += best(fz[2][i]) == fr[i + 1]
ok = 0
for A in range(V):
    for B in range(V):
        if A == B: continue
        rest = [t for t in range(V) if t != A and t != B][:H - 2]
        first = [A, B] + rest; ok += best(run([BOS] + first + first)[2][H + 1]) == B
print(f"toy: {V} tokens and a start token, {H} random tokens then the same {H} again, width {D}; {runs} random sequences, seed {seed}")
print(f"layer 1 head: weight on the previous token {prevW / prevN:.4f}; as an induction score {prevAsInd / pos:.4f}")
print(f"layer 2 head on a repeat: weight on the token after the earlier copy {indW / pos:.4f}; as a previous-token score {indPrev / pos:.4f}; next token right in {full:,} of {pos:,} positions")
print(f"all {V * (V - 1)} ordered pairs (A, B): [A][B] ... [A] gives B in {ok} of {V * (V - 1)}")
print(f"previous-token head removed: weight on that slot {noPrevW / pos:.4f}; right in {noPrev:,} of {pos:,} positions")
print(f"layer 2 keys read the token itself: weight on the earlier copy of A {curW / pos:.4f}; right in {cur:,} of {pos:,} positions")
print(f"second copy replaced by new random tokens: right in {fresh:,} of {pos:,} positions")
layers, heads, kv = 36, 32, 8                     # Qwen3-8B config.json
print(f"Qwen3-8B: {layers} layers x {heads} heads = {layers * heads:,} query heads, {heads // kv} per key head")
