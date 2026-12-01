# Lesson 9.19a: a toy attribution graph. A small model with two MLPs, a fitted transcoder for each, and one graph per token. Standard library only.
import math

D, HID, FEATS, VOCAB, FIT_N, RIDGE, SEED, KEEP = 4, 8, 12, 6, 400, 0.001, 5, 0.8
x = SEED
def uni():                                        # Park-Miller random numbers, the same as the page's
    global x
    x = x * 48271 % 2147483647
    return x / 2147483647
def gauss(): return uni() + uni() + uni() + uni() - 2
def mat(r, c, sc): return [[sc * gauss() for _ in range(c)] for _ in range(r)]
def mv(M, v): return [sum(w * vi for w, vi in zip(row, v)) for row in M]
def relu(v): return [a if a > 0 else 0.0 for a in v]
def add(a, b): return [p + q for p, q in zip(a, b)]
def sub(a, b): return [p - q for p, q in zip(a, b)]
def dot(a, b): return sum(p * q for p, q in zip(a, b))

def solve(A, B):                                  # Gaussian elimination with partial pivoting
    n = len(A); M = [A[i] + B[i] for i in range(n)]
    for c in range(n):
        p = c
        for r in range(c + 1, n):
            if abs(M[r][c]) > abs(M[p][c]): p = r
        M[c], M[p] = M[p], M[c]
        for r in range(n):
            if r != c:
                f = M[r][c] / M[c][c]
                for k in range(c, len(M[r])): M[r][k] -= f * M[c][k]
    return [[v / M[i][i] for v in M[i][n:]] for i in range(n)]

E = mat(VOCAB, D, 1)
W = [mat(HID, D, 1)]; V = [mat(D, HID, 0.5)]
W.append(mat(HID, D, 1)); V.append(mat(D, HID, 0.5))
U = mat(VOCAB, D, 1)
Enc = [mat(FEATS, D, 1), mat(FEATS, D, 1)]
def mlp(L, v): return mv(V[L], relu(mv(W[L], v)))
X0 = [[gauss() for _ in range(D)] for _ in range(FIT_N)]
ins = [X0, [add(v, mlp(0, v)) for v in X0]]
Dec, fit = [], []
for L in range(2):
    F = [relu(mv(Enc[L], v)) for v in ins[L]]; Y = [mlp(L, v) for v in ins[L]]
    A = [[sum(f[i] * f[j] for f in F) + (RIDGE * FIT_N if i == j else 0) for j in range(FEATS)] for i in range(FEATS)]
    B = [[sum(f[i] * Y[t][k] for t, f in enumerate(F)) for k in range(D)] for i in range(FEATS)]
    Dec.append(solve(A, B))
    err = tot = on = 0
    for t, f in enumerate(F):
        p = [sum(fi * Dec[L][i][k] for i, fi in enumerate(f)) for k in range(D)]
        e = sub(Y[t], p); err += dot(e, e); tot += dot(Y[t], Y[t]); on += sum(1 for a in f if a > 0)
    fit.append((err / tot, on / len(F)))
def decode(L, f): return [sum(fi * Dec[L][i][k] for i, fi in enumerate(f)) for k in range(D)]

print(f"toy: residual width {D}, MLP hidden {HID}, vocabulary {VOCAB}, {FEATS} features per transcoder, decoders fitted on {FIT_N} inputs")
for L in range(2): print(f"transcoder {L + 1}: share of MLP output not rebuilt {fit[L][0]:.3f}, features on per input {fit[L][1]:.2f}")

rows = []
for t in range(VOCAB):
    xx = E[t]
    f1 = relu(mv(Enc[0], xx)); m1 = mlp(0, xx); m1h = decode(0, f1); e1 = sub(m1, m1h)
    r1 = add(xx, m1); p2 = mv(Enc[1], r1); f2 = relu(p2); m2 = mlp(1, r1); m2h = decode(1, f2); e2 = sub(m2, m2h)
    logit = mv(U, add(r1, m2)); top = logit.index(max(logit))
    no = mv(U, add(add(xx, m1h), m2h)); top_no = no.index(max(no))
    rel = lambda e, m: math.sqrt(dot(e, e) / dot(m, m))
    edges = [('emb', dot(U[top], xx)), ('err1', dot(U[top], e1)), ('err2', dot(U[top], e2))]
    for i, a in enumerate(f1):
        if a > 0: edges.append((f"a{i}", a * dot(U[top], Dec[0][i])))
    for j, a in enumerate(f2):
        if a > 0: edges.append((f"b{j}", a * dot(U[top], Dec[1][j])))
    total = sum(w for _, w in edges); abs_total = sum(abs(w) for _, w in edges)
    kept = acc = 0
    for _, w in sorted(edges, key=lambda e: -abs(e[1])):
        if acc >= KEEP * abs_total: break
        acc += abs(w); kept += 1
    pre_gap = 0.0
    for j in range(FEATS):
        parts = dot(Enc[1][j], xx) + sum(a * dot(Enc[1][j], Dec[0][i]) for i, a in enumerate(f1)) + dot(Enc[1][j], e1)
        pre_gap = max(pre_gap, abs(parts - p2[j]))
    cand = sorted([(k, w) for k, w in edges if k[0] == 'a' and w > 0], key=lambda e: -e[1])[0]
    i = int(cand[0][1:]); rm = [v * f1[i] for v in Dec[0][i]]
    r1p = sub(r1, rm); f2p = relu(mv(Enc[1], r1p))
    repl = mv(U, add(add(r1p, decode(1, f2p)), e2))[top] - logit[top]
    real = mv(U, add(r1p, mlp(1, r1p)))[top] - logit[top]
    rows.append(dict(t=t, top=top, top_no=top_no, rel1=rel(e1, m1), rel2=rel(e2, m2), n=len(edges), kept=kept,
                     share=(abs(edges[1][1]) + abs(edges[2][1])) / abs_total, sum_ok=abs(total - logit[top]) < 1e-9, pre_gap=pre_gap,
                     feat=cand[0], direct=cand[1], repl=repl, real=real))
for r in rows:
    print(f"token {r['t']}: top token {r['top']} (real model), {r['top_no']} (no error nodes); MLP error size {r['rel1']:.2f} and {r['rel2']:.2f} of the true output; edges {r['n']}, kept {r['kept']}; error share {r['share']:.2f}; edge sum equals the logit: {'yes' if r['sum_ok'] else 'no'}")
print(f"layer-2 feature inputs add to the pre-activation (largest gap below 1e-9): {'yes' if max(r['pre_gap'] for r in rows) < 1e-9 else 'no'}")
for r in rows:
    print(f"token {r['t']}: remove feature {r['feat']} (edge {r['direct']:.3f}): graph says {r['repl']:.3f}, model does {r['real']:.3f}")
gaps = [abs(r['repl'] - r['real']) for r in rows]
worst = max(range(VOCAB), key=lambda k: gaps[k])    # first one wins on a tie
print(f"top token kept without error nodes: {sum(1 for r in rows if r['top'] == r['top_no'])} of {VOCAB}; signs agree: {sum(1 for r in rows if r['repl'] < 0 and r['real'] < 0)} of {VOCAB}; mean gap {sum(gaps) / VOCAB:.3f}, largest {gaps[worst]:.3f} at token {worst}")
