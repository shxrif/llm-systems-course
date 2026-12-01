# Lesson 9.12a: a toy crosscoder on a base model and a chat model (four features, five neurons each). Standard library only.
import math
MUL, MOD = 48271, 2147483647                      # Park-Miller random numbers, the same as the page's
def uniform(state):
    state[0] = state[0] * MUL % MOD
    return state[0] / MOD
D, K, N, P, STEPS, LR, DATA_SEED, INIT_SEED = 5, 4, 240, 0.25, 300, 0.3, 7, 11
CHAT_CUT, BASE_CUT = 0.9, 0.1
C60, S60 = 0.5, math.sqrt(3) / 2
# name, size in base, size in chat, direction in base, direction in chat
FEATS = [('A', 1.0, 1.0, [1, 0, 0, 0, 0], [C60, 0, 0, 0, S60]),
         ('B', 0.0, 1.0, [0, 1, 0, 0, 0], [0, 1, 0, 0, 0]),
         ('C', 0.2, 1.0, [0, 0, 1, 0, 0], [0, 0, 1, 0, 0]),
         ('D', 1.0, 0.0, [0, 0, 0, 1, 0], [0, 0, 0, 1, 0])]
def nrm(v):                                       # plain left-to-right sums: Python 3.12's sum() adds more exactly than the page does
    t = 0.0
    for x in v: t += x * x
    return math.sqrt(t)
def cosine(a, b):
    d = 0.0
    for k, x in enumerate(a): d += x * b[k]
    return d / (nrm(a) * nrm(b) or 1)

rng = [DATA_SEED]
XB, XC = [], []
for _ in range(N):
    b, c = [0.0] * D, [0.0] * D
    for _name, sb, sc, db, dc in FEATS:
        if uniform(rng) < P:
            for k in range(D):
                b[k] += sb * db[k]; c[k] += sc * dc[k]
    XB.append(b); XC.append(c)

def train(lam, topk):
    rng = [INIT_SEED]
    WB, WC = [], []
    for _ in range(K):
        a = [uniform(rng) - 0.5 for _ in range(D)]
        b = [uniform(rng) - 0.5 for _ in range(D)]
        n = math.sqrt(nrm(a) * nrm(a) + nrm(b) * nrm(b))
        WB.append([v / n for v in a]); WC.append([v / n for v in b])
    EB = [r[:] for r in WB]; EC = [r[:] for r in WC]; be = [0.0] * K
    for _ in range(STEPS):
        H = []
        for n in range(N):
            h = []
            for j in range(K):
                v = be[j]
                for k in range(D): v += EB[j][k] * XB[n][k] + EC[j][k] * XC[n][k]
                h.append(v)
            H.append(h)
        keep = None
        if topk:
            allv = [(v, n, j) for n, h in enumerate(H) for j, v in enumerate(h)]
            allv.sort(key=lambda t: (-t[0], t[1], t[2]))
            keep = set(t[1] * K + t[2] for t in allv[:round(topk * N)] if t[0] > 0)
        gEB = [[0.0] * D for _ in range(K)]; gEC = [[0.0] * D for _ in range(K)]
        gWB = [[0.0] * D for _ in range(K)]; gWC = [[0.0] * D for _ in range(K)]; gbe = [0.0] * K
        nB = [nrm(w) for w in WB]; nC = [nrm(w) for w in WC]
        for n in range(N):
            h = H[n]
            f = [(v if (n * K + j) in keep else 0.0) if keep is not None else (v if v > 0 else 0.0) for j, v in enumerate(h)]
            rB = [-x for x in XB[n]]; rC = [-x for x in XC[n]]
            for j in range(K):
                if f[j] > 0:
                    for k in range(D): rB[k] += WB[j][k] * f[j]; rC[k] += WC[j][k] * f[j]
            for j in range(K):
                if not f[j] > 0: continue
                df = lam * (nB[j] + nC[j])
                for k in range(D):
                    df += 2 * (WB[j][k] * rB[k] + WC[j][k] * rC[k])
                    gWB[j][k] += 2 * rB[k] * f[j] + (lam * f[j] * WB[j][k] / nB[j] if nB[j] > 1e-9 else 0)
                    gWC[j][k] += 2 * rC[k] * f[j] + (lam * f[j] * WC[j][k] / nC[j] if nC[j] > 1e-9 else 0)
                for k in range(D): gEB[j][k] += df * XB[n][k]; gEC[j][k] += df * XC[n][k]
                gbe[j] += df
        for j in range(K):
            for k in range(D):
                EB[j][k] -= LR * gEB[j][k] / N; EC[j][k] -= LR * gEC[j][k] / N
                WB[j][k] -= LR * gWB[j][k] / N; WC[j][k] -= LR * gWC[j][k] / N
            be[j] -= LR * gbe[j] / N
    return WB, WC, EB, EC, be

def report(lam, topk):
    WB, WC, EB, EC, be = train(lam, topk)
    out = []
    for name, sb, sc, db, dc in FEATS:
        truth = [sb * v for v in db] + [sc * v for v in dc]
        j, best = 0, -2
        for q in range(K):
            c = cosine(WB[q] + WC[q], truth)
            if c > best: best, j = c, q
        a, c = nrm(WB[j]), nrm(WC[j]); share = c / (a + c)
        kind = 'chat-only' if share >= CHAT_CUT else 'base-only' if share <= BASE_CUT else 'shared'
        gx = gg = gy = 0.0
        for n in range(N):
            v = be[j]
            for k in range(D): v += EB[j][k] * XB[n][k] + EC[j][k] * XC[n][k]
            f = v if v > 0 else 0.0
            if f > 0:
                for k in range(D):
                    g = f * WC[j][k]; gx += g * XB[n][k]; gy += g * XC[n][k]; gg += g * g
        ratio = (gx / gg) / (gy / gg) if gg > 0 else 0.0
        tail = f", scale ratio {ratio:.3f}" if kind == 'chat-only' else ''
        out.append(f"{name} in latent {j}: base norm {a:.3f}, chat norm {c:.3f}, chat share {share:.3f}, decoder cosine {cosine(WB[j], WC[j]):.2f}, called {kind}{tail}")
    return out

for lam, topk, label in ((0.1, 0, 'penalty 0.1'), (0.5, 0, 'penalty 0.5'), (0.0, 1, 'top-k, no penalty')):
    print(f"{label}:")
    for line in report(lam, topk): print(line)
for lam in (0.1, 0.5):
    b, c = max(0.0, 0.2 - lam / 2), max(0.0, 1.0 - lam / 2)
    print(f"by hand, feature C at penalty {lam:.1f}: base size {b:.2f}, chat size {c:.2f}, chat share {c / (b + c):.3f}")
