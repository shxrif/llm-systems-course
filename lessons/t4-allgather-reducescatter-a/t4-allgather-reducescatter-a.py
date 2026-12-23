# AllGather, ReduceScatter, all-to-all (lesson 4.3): bytes each GPU sends, the best time, and the three collectives on 4 GPUs. Standard library only.
size = 16381470720          # bytes: Qwen3-8B weights in BF16 (safetensors index), the whole array S
n = 8                       # GPUs in one node
link = 100e9                # bytes per second one GPU can send: a round number for teaching, not a hardware figure

def factor(k): return (k - 1) / k               # bytes each GPU sends, as a multiple of S, for all three

f = factor(n)
print(f"factor for {n} GPUs: {n - 1} / {n} = {f:.3f} of the array")
print(f"each GPU sends {f * size / 1e9:.2f} GB in AllGather, ReduceScatter and AllToAll; AllReduce sends {2 * f * size / 1e9:.2f} GB")
print(f"at {link / 1e9:.0f} GB/s: {f * size / link * 1000:.1f} ms each, AllReduce {2 * f * size / link * 1000:.1f} ms")
for k in (2, 4, 8, 16, 64, 1024):
    print(f"N={k}: {factor(k):.3f}x, {k - 1} steps")
# The slow all-reduce: all-gather every GPU's full tensor, then add. The gathered array is k tensors long.
for k in (2, 5, 8):
    print(f"gather then add, N={k}: sends {factor(k) * k * size / 1e9:.2f} GB, holds {k * size / 1e9:.2f} GB; ring all-reduce sends {2 * factor(k) * size / 1e9:.2f} GB")

# The three collectives on 4 GPUs, 2 numbers per chunk, Park-Miller random numbers (the same as the page's).
g_n, chunk, x = 4, 2, 7
length = g_n * chunk
def draw(k):
    global x
    out = []
    for _ in range(k):
        x = x * 48271 % 2147483647
        out.append(x % 10)
    return out
def piece(row, c): return row[c * chunk:(c + 1) * chunk]

# AllGather: GPU g owns chunk g; the ring passes chunks on, the receiver stores them.
ag_in = [draw(chunk) for _ in range(g_n)]
ag = []
for g in range(g_n):
    row = [None] * length
    row[g * chunk:(g + 1) * chunk] = ag_in[g]
    ag.append(row)
ag_sent = [0] * g_n
for s in range(g_n - 1):
    msgs = [(g, (g + 1) % g_n, (g - s) % g_n) for g in range(g_n)]
    msgs = [(g, to, c, piece(ag[g], c)) for g, to, c in msgs]
    for g, to, c, vals in msgs:
        ag_sent[g] += chunk
        ag[to][c * chunk:(c + 1) * chunk] = vals
ag_want = [v for r in ag_in for v in r]
print(f"AllGather: GPU 0 starts with {ag_in[0]} and ends with {ag[0]}: {all(r == ag_want for r in ag)}")

# ReduceScatter: GPU g ends with the sum of chunk g. Ring: send chunk (g - 1 - s), the receiver adds.
rs_in = [draw(length) for _ in range(g_n)]
rs = [r[:] for r in rs_in]
rs_sent = [0] * g_n
for s in range(g_n - 1):
    msgs = [(g, (g + 1) % g_n, (g - 1 - s) % g_n) for g in range(g_n)]
    msgs = [(g, to, c, piece(rs[g], c)) for g, to, c in msgs]
    for g, to, c, vals in msgs:
        rs_sent[g] += chunk
        for j, v in enumerate(vals):
            rs[to][c * chunk + j] += v
rs_final = [piece(rs[g], g) for g in range(g_n)]
rs_want = [[sum(r[g * chunk + j] for r in rs_in) for j in range(chunk)] for g in range(g_n)]
print(f"ReduceScatter: GPU {g_n - 1} starts with {rs_in[g_n - 1]} and ends with {rs_final[g_n - 1]}: {rs_final == rs_want}")
slow = [sum(col) for col in zip(*rs_in)]      # every GPU holds all the arrays, then adds them
print(f"gather then add: each GPU holds {g_n * length} numbers and gets {slow}: {slow == [v for r in rs_final for v in r]}")

# AllToAll: GPU g sends its chunk j to GPU j and keeps chunk g.
aa_in = [draw(length) for _ in range(g_n)]
aa = [[0] * length for _ in range(g_n)]
aa_sent = [0] * g_n
for r in range(g_n):
    for g in range(g_n):
        to = (g + r) % g_n
        if r > 0: aa_sent[g] += chunk
        aa[to][g * chunk:(g + 1) * chunk] = piece(aa_in[g], to)
aa_want = [[v for row in aa_in for v in piece(row, g)] for g in range(g_n)]
print(f"AllToAll: GPU 0 starts with {aa_in[0]} and ends with {aa[0]}: {aa == aa_want}")
print(f"numbers sent per GPU: AllGather {ag_sent[0]}, ReduceScatter {rs_sent[0]}, AllToAll {aa_sent[0]}, of an array of {length}")
