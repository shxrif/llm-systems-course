# Lesson 8.7: LoRA. Counts adapter numbers for Qwen3-8B, then trains adapters of three ranks on a toy layer (plain Python, no libraries).
# Toy random numbers: Park-Miller, x = x * 48271 % 2147483647, the same as the page's. Nothing here ran on a GPU.
from math import sqrt

# Qwen3-8B's config.json
layers, hidden, heads, kv_heads, head_dim, inter, vocab = 36, 4096, 32, 8, 128, 12288, 151936
q_out, kv_out = heads * head_dim, kv_heads * head_dim
mods = [("q_proj", hidden, q_out), ("k_proj", hidden, kv_out), ("v_proj", hidden, kv_out), ("o_proj", q_out, hidden),
        ("gate_proj", hidden, inter), ("up_proj", hidden, inter), ("down_proj", inter, hidden)]
total = 2 * vocab * hidden + layers * (hidden * q_out + 2 * hidden * kv_out + q_out * hidden + 3 * hidden * inter + 2 * hidden + 2 * head_dim) + hidden

def adapter(r, only=None):
    return layers * sum(r * (i + o) for n, i, o in mods if only is None or n in only)

rank, alpha = 16, 32                              # our choices for the example
q = mods[0]
print(f"Qwen3-8B: {total:,} weights")
print(f"q_proj, rank {rank}: {rank * (q[1] + q[2]):,} adapter numbers against {q[1] * q[2]:,} in the full change ({rank * (q[1] + q[2]) / (q[1] * q[2]):.2%})")
qv, allp = adapter(rank, ("q_proj", "v_proj")), adapter(rank)
print(f"q and v only, rank {rank}: {qv:,} adapter numbers ({qv / total:.3%} of the weights)")
print(f"all seven layers, rank {rank}: {allp:,} adapter numbers ({allp / total:.3%} of the weights)")
for r in (8, 16, 32, 64):
    print(f"alpha {alpha}, rank {r}: scale {alpha / r:.2f}")
print(f"rank {rank} with the square-root scale: {alpha / sqrt(rank):.2f}")

# the toy: one layer, a wanted change of rank two, adapters of rank 1, 2 and 4
d, n, true_rank, span, span_small, seed, a_toy, steps, lr, init_scale = 8, 16, 2, 5, 3, 7, 4, 600, 0.002, 0.1

def mm(P, Q):
    return [[sum(v * Q[k][j] for k, v in enumerate(row)) for j in range(len(Q[0]))] for row in P]
def tr(P):
    return [[row[j] for row in P] for j in range(len(P[0]))]
def norm(P):
    return sqrt(sum(v * v for row in P for v in row))

def run(r):
    x = seed
    def mat(R, C, sp, off):
        nonlocal x
        out = []
        for _ in range(R):
            row = []
            for _ in range(C):
                x = x * 48271 % 2147483647
                row.append(x % sp - off)
            out.append(row)
        return out
    X = mat(n, d, span, span // 2); U = mat(d, true_rank, span_small, span_small // 2); V = mat(true_rank, d, span_small, span_small // 2)
    W0 = mat(d, d, span, span // 2)
    A = [[v * init_scale for v in row] for row in mat(r, d, span, span // 2)]
    B = [[0] * r for _ in range(d)]
    D = mm(U, V)
    C = [[v / n for v in row] for row in mm(tr(X), X)]
    s = a_toy / r
    def loss(E):
        EC = mm(E, C)
        t = 0
        for i, row in enumerate(E):
            u = 0
            for j, v in enumerate(row):
                u += v * EC[i][j]
            t += u
        return t
    res = {}
    t = 0
    while True:
        E = [[v * s - D[i][j] for j, v in enumerate(row)] for i, row in enumerate(mm(B, A))]
        if t == 0:
            res["l0"] = loss(E)
        G = [[2 * v for v in row] for row in mm(E, C)]
        gB = [[v * s for v in row] for row in mm(G, tr(A))]
        gA = [[v * s for v in row] for row in mm(tr(B), G)]
        if t == 0:
            res["gA0"], res["gB0"] = norm(gA), norm(gB)
        if t == steps:
            res["lT"] = loss(E)
            break
        B = [[v - lr * gB[i][j] for j, v in enumerate(row)] for i, row in enumerate(B)]
        A = [[v - lr * gA[i][j] for j, v in enumerate(row)] for i, row in enumerate(A)]
        t += 1
    col = [[v] for v in X[0]]
    base = mm(W0, col)
    side = [[row[0] * s] for row in mm(B, mm(A, col))]
    BA = mm(B, A)
    merged = mm([[v + BA[i][j] * s for j, v in enumerate(row)] for i, row in enumerate(W0)], col)
    res["merge_ok"] = max(abs(base[i][0] + side[i][0] - merged[i][0]) for i in range(d)) < 1e-9
    return res

for r in (1, 2, 4):
    o = run(r)
    print(f"toy rank {r}: scale {a_toy / r:.2f}, {r * 2 * d} adapter numbers of {d * d}, loss {o['l0']:.4f} -> {o['lT']:.4f} ({o['lT'] / o['l0']:.2%} left)")
    if r == 2:
        print(f"toy step zero, rank {r}: gradient of A {o['gA0']:.4f}, gradient of B {o['gB0']:.4f}")
    print(f"toy rank {r}: merged output equals unmerged output: {o['merge_ok']}")
