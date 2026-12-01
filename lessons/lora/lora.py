# Many LoRA adapters on one GPU (lesson 5.46): adapter size, slot memory, the decode floor, a toy of kept-apart vs merged, and the admission rule. Standard library only.
# Nothing here is measured on a GPU. Sizes come from the models' config.json files; floors and room are our arithmetic.
Q8 = dict(layers=36, hidden=4096, heads=32, kv_heads=8, head_dim=128, inter=12288, weights=16381470720)       # Qwen3-8B config.json and safetensors index
Q32 = dict(layers=64, hidden=5120, heads=64, kv_heads=8, head_dim=128, inter=25600, weights=65524246528)     # Qwen3-32B
BF16, BW, CARD, UTIL = 2, 3.35e12, 80e9, 0.92       # bytes per number, H100 bandwidth, H100 memory, vLLM's share of it
N, RANK = 100, 16                                    # customers, rank of each adapter

def params(m, r):                                    # B (out x r) and A (r x in) for all seven linear layers of every block
    q, kv = m['heads'] * m['head_dim'], m['kv_heads'] * m['head_dim']
    mods = [(m['hidden'], q), (m['hidden'], kv), (m['hidden'], kv), (q, m['hidden']), (m['hidden'], m['inter']), (m['hidden'], m['inter']), (m['inter'], m['hidden'])]
    return m['layers'] * sum(r * (i + o) for i, o in mods)
def nbytes(m, r): return params(m, r) * BF16

w8 = Q8['weights']
pool = UTIL * CARD - w8                              # upper bound on the KV pool: no reserve taken off
kv = 2 * Q8['layers'] * Q8['kv_heads'] * Q8['head_dim'] * BF16
print(f"base weights: {w8:,} bytes = {w8 / 1e9:.2f} GB; {N} merged copies = {N * w8 / 1e9:.1f} GB; base plus {N} rank-{RANK} adapters = {(w8 + N * nbytes(Q8, RANK)) / 1e9:.1f} GB")
for r in (8, 16, 32, 64):
    print(f"rank {r}: {params(Q8, r):,} parameters = {nbytes(Q8, r) / 1e6:.1f} MB ({params(Q8, r) / (w8 / BF16) * 100:.3f}% of the base)")
for ml, mr in ((8, 16), (16, 16), (32, 16), (32, 64), (64, 64)):
    b = ml * nbytes(Q8, mr)                          # vLLM allocates max_loras slots of max_lora_rank up front
    print(f"max_loras {ml} x max_lora_rank {mr}: {b / 1e9:.2f} GB = {round(b / kv):,} KV tokens = {b / pool * 100:.1f}% of the {pool / 1e9:.1f} GB pool")
for n in (1, 8, 16, 32, 64):                         # every different adapter in the batch is read once per step
    print(f"batch with {n} different adapters: {(w8 + n * nbytes(Q8, RANK)) / BW * 1000:.2f} ms floor, +{n * nbytes(Q8, RANK) / w8 * 100:.1f}% over the base read")

# The admission rule: a request whose adapter is not in the batch waits once max_loras different adapters are in it.
x = 0
def nxt():                                           # Park-Miller random numbers, the same as the page's
    global x
    x = x * 48271 % 2147483647
    return x
for kind, seed in (('skewed', 5), ('spread', 6)):
    x = seed
    queue = []
    for _ in range(32):
        if kind == 'spread': queue.append(nxt() % 32)
        else: queue.append(nxt() % 2 if nxt() % 100 < 80 else 2 + nxt() % 30)
    for limit in (1, 4, 16):
        seen, n = set(), 0
        for a in queue:
            if n == 16: break
            if len(seen) == limit and a not in seen: continue
            seen.add(a); n += 1
        print(f"{kind} queue ({len(set(queue))} adapters in 32 requests): max_loras {limit} admits {n} of 16")

# Hosts: adapters wait in CPU memory (max_cpu_loras); the 10 percent share is our assumption, and eight GPUs share the host.
host = 2048 * 2**30 / 8 * 0.10
for name, m, r in (('Qwen3-8B', Q8, 16), ('Qwen3-8B', Q8, 64), ('Qwen3-32B', Q32, 16), ('Qwen3-32B', Q32, 64)):
    print(f"{name} rank {r}: {nbytes(m, r) / 1e6:.0f} MB each, {int(host // nbytes(m, r)):,} fit in a tenth of one GPU's share of the host")

# Toy: keeping B and A apart gives the same answers as merging W + B A. Whole numbers from -2 to 2, so equality is exact.
d, r, A, R = 16, 2, 4, 12
x = 3
def num(): return nxt() % 5 - 2
def mat(rows, cols): return [[num() for _ in range(cols)] for _ in range(rows)]
def mv(M, v): return [sum(a * b for a, b in zip(row, v)) for row in M]
def mm(X, Y): return [[sum(X[i][k] * Y[k][j] for k in range(len(Y))) for j in range(len(Y[0]))] for i in range(len(X))]
W = mat(d, d)
Bs, As = [], []
for _ in range(A):
    Bs.append(mat(d, r)); As.append(mat(r, d))
reqs = []
for _ in range(R):
    i = nxt() % A
    reqs.append((i, [num() for _ in range(d)]))
same = 0
for i, v in reqs:
    BA = mm(Bs[i], As[i])
    merged = mv([[W[a][b] + BA[a][b] for b in range(d)] for a in range(d)], v)
    apart = [p + q for p, q in zip(mv(W, v), mv(Bs[i], mv(As[i], v)))]
    same += merged == apart
print(f"toy: {R} requests use {len({i for i, _ in reqs})} of {A} adapters; kept apart, {same} of {R} answers equal the merged ones (exact integers)")
print(f"toy numbers stored: {A} merged copies {A * d * d:,} vs base plus {A} adapters {d * d + A * 2 * d * r:,}")
print(f"toy extra multiply-adds per request: {2 * d * r} on top of {d * d} ({2 * d * r / (d * d) * 100:.1f}%)")
