# Lesson 10.6: a tiny embedding model trained with in-batch negatives, a toy IVF index, and the index-size arithmetic. Standard library only.
# Everything is made up or computed from published numbers; nothing here ran on a GPU and no real embedding model was trained.
# Random numbers: Park-Miller, x = x * 48271 % 2147483647, the same as the page's.
from math import exp, log
from decimal import Decimal, ROUND_HALF_UP

def p1(x):                                        # a percent with one decimal, rounded half up like the page's toFixed
    return str(Decimal(x * 100).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)) + '%'

MUL, MOD = 48271, 2147483647
def rng(seed):
    s = [seed]
    def nxt(m):
        s[0] = s[0] * MUL % MOD
        return s[0] % m
    return nxt

# ---- the training toy: 8 topics; users and documents use different words for the same topic -------------------------------------------
T, K, DIM, B, STEPS, LR = 8, 4, 4, 8, 300, 0.5
V = 2 * T * K
CHECK = [0, 40, 80, 150, 300]
def pick(nxt, n, of):
    a = list(range(of)); out = []
    for i in range(n):
        j = i + nxt(of - i)
        a[i], a[j] = a[j], a[i]
        out.append(a[i])
    return out
def make_query(nxt, t): return [t * K + k for k in pick(nxt, 2, K)]
def make_passage(nxt, t): return [T * K + t * K + k for k in pick(nxt, 3, K)]
def init_table():
    nxt = rng(3)
    return [[(nxt(1000000) / 1000000 - 0.5) * 0.2 for _ in range(DIM)] for _ in range(V)]
def embed(E, words):
    v = [0.0] * DIM
    for w in words:
        for d in range(DIM): v[d] += E[w][d] / len(words)
    return v
def dot(a, b):
    s = 0.0
    for x, y in zip(a, b): s += x * y
    return s

def evaluate(E):
    nxt = rng(99); corpus = []
    for t in range(T):
        for _ in range(5): corpus.append((t, make_passage(nxt, t)))
    pe = [embed(E, w) for _, w in corpus]
    hit = total = shared = 0
    for t in range(T):
        for _ in range(10):
            qw = make_query(nxt, t); q = embed(E, qw)
            best, bs = 0, float('-inf')
            for i, p in enumerate(pe):
                s = dot(q, p)
                if s > bs: bs, best = s, i
            total += 1; hit += corpus[best][0] == t
            if any(x in qw for _, w in corpus for x in w): shared += 1
    return hit / total, total, len(corpus), shared

def train(clean, batch=B, steps=STEPS):
    E = init_table(); nxt = rng(11); losses = []; recalls = {}
    neg = fneg = 0
    if 0 in CHECK: recalls[0] = evaluate(E)[0]
    for s in range(1, steps + 1):
        topics = pick(nxt, batch, T) if clean else [nxt(T) for _ in range(batch)]
        Q = [make_query(nxt, t) for t in topics]; P = [make_passage(nxt, t) for t in topics]
        q = [embed(E, w) for w in Q]; p = [embed(E, w) for w in P]
        G = []; loss = 0.0
        for i in range(batch):
            sc = [dot(q[i], pj) for pj in p]; m = max(sc)
            ex = [exp(x - m) for x in sc]; z = 0.0
            for e in ex: z += e
            G.append([(e / z - (1 if i == j else 0)) / batch for j, e in enumerate(ex)])
            loss += -log(ex[i] / z) / batch
            for j in range(batch):
                if j != i:
                    neg += 1; fneg += topics[j] == topics[i]
        losses.append(loss)
        grad = [[0.0] * DIM for _ in range(V)]
        for i in range(batch):
            for j in range(batch):
                for d in range(DIM):
                    gq = G[i][j] * p[j][d]; gp = G[i][j] * q[i][d]
                    for w in Q[i]: grad[w][d] += gq / len(Q[i])
                    for w in P[j]: grad[w][d] += gp / len(P[j])
        for w in range(V):
            for d in range(DIM): E[w][d] -= LR * grad[w][d]
        if s in CHECK: recalls[s] = evaluate(E)[0]
    last = losses[-20:]
    return losses[0], sum(last) / len(last), recalls, fneg / neg, evaluate(E)[0]

r0, nq, npass, shared = evaluate(init_table())
print(f"toy: {T} topics, {V} words, {DIM} numbers per word; queries that share a word with any passage: {shared} of {nq}")
print(f"untrained: recall@1 {p1(r0)} ({nq} queries, {npass} passages)")
rows = {}
for name, clean in (("clean", True), ("random", False)):
    first, last, rec, fs, final = train(clean)
    rows[name] = (first, last, rec, fs, final)
    print(f"{name} batches of {B}: first loss {first:.3f} (log {B} = {log(B):.3f}), last 20 batches {last:.3f}, wrong negatives {p1(fs)}; recall@1 at " + "/".join(str(c) for c in CHECK) + " steps: " + " ".join(p1(rec[c]) for c in CHECK))
for b in (2, 4):
    first, last, rec, fs, final = train(True, b)
    print(f"clean batches of {b}: first loss {first:.3f}, last 20 batches {last:.3f}, recall@1 after {STEPS} steps {p1(final)}")

# ---- the index toy: 2,000 points, 8 numbers each, 16 clusters; a toy IVF (k-means lists, probe the nearest few) ---------------------------
N, D, C, NLIST, NQ = 2000, 8, 16, 16, 200
nxt = rng(5)
def u(): return nxt(1000000) / 1000000 * 2 - 1
centers = [[u() for _ in range(D)] for _ in range(C)]
X = [[c + 0.6 * u() for c in centers[i % C]] for i in range(N)]
def l2(a, b):
    s = 0.0
    for i in range(D):
        d = a[i] - b[i]; s += d * d
    return s
def nearest(x, cs):
    b, bd = 0, float('inf')
    for j, c in enumerate(cs):
        d = l2(x, c)
        if d < bd: bd, b = d, j
    return b
cent = [X[nxt(N)][:] for _ in range(NLIST)]
for _ in range(10):
    asg = [nearest(x, cent) for x in X]
    sums = [[0.0] * D for _ in range(NLIST)]; cnt = [0] * NLIST
    for i, x in enumerate(X):
        cnt[asg[i]] += 1
        for d in range(D): sums[asg[i]][d] += x[d]
    cent = [[s / cnt[j] for s in sums[j]] if cnt[j] else cent[j] for j in range(NLIST)]
asg = [nearest(x, cent) for x in X]
lists = [[] for _ in range(NLIST)]
for i, a in enumerate(asg): lists[a].append(i)
queries = [[v + 0.3 * u() for v in X[nxt(N)]] for _ in range(NQ)]
exact = []
for q in queries:
    b, bd = 0, float('inf')
    for i, x in enumerate(X):
        d = l2(q, x)
        if d < bd: bd, b = d, i
    exact.append(b)
print(f"toy IVF: {N} points, {NLIST} lists, smallest {min(map(len, lists))} and largest {max(map(len, lists))} points per list")
for npb in (1, 2, 4, 8, 16):
    hit = scanned = 0
    for qi, q in enumerate(queries):
        order = [j for _, j in sorted((l2(q, c), j) for j, c in enumerate(cent))[:npb]]
        b, bd = -1, float('inf')
        for j in order:
            for i in lists[j]:
                scanned += 1; d = l2(q, X[i])
                if d < bd: bd, b = d, i
        hit += b == exact[qi]
    print(f"nprobe {npb}: recall@1 {p1(hit / NQ)}, {p1(scanned / NQ / N)} of the points compared")

# ---- index size and the exact-search floor from published numbers (our arithmetic) ----------------------------------------------------
passages, dims, gte_dims, wiki = 21015324, 768, 384, 1000000
index = passages * dims * 4
print(f"index of {passages:,} passages x {dims} numbers x 4 bytes = {index / 1e9:.2f} GB; one read at 3.35 TB/s takes {index / 3.35e12 * 1000:.1f} ms")
print(f"one million chunks x {gte_dims} numbers x 4 bytes = {wiki * gte_dims * 4 / 1e9:.2f} GB")
print(f"a cross-encoder over all {passages:,} passages needs {passages:,} runs; over 100 candidates, 100: {passages // 100:,} times fewer")
print(f"10,000 sentences read in pairs: {10000 * 9999 // 2:,} runs; as embeddings: 10,000 runs")
