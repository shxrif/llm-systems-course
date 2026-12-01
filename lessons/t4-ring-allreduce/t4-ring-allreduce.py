# Ring all-reduce (lesson 4.2): the bytes each GPU sends, the best time, and a ring run on 4 GPUs. Standard library only.
size = 16381470720          # bytes: Qwen3-8B weights in BF16 (safetensors index); a BF16 gradient is the same size
n = 8                       # GPUs in one node
link = 100e9                # bytes per second one GPU can send: a round number for teaching, not a hardware figure

def factor(k): return 2 * (k - 1) / k           # bytes each GPU sends, as a multiple of the tensor

f = factor(n)
print(f"ring factor for {n} GPUs: 2 x {n - 1} / {n} = {f:.3f} of the tensor")
print(f"each GPU sends {f * size / 1e9:.2f} GB; the root of the naive way moves {2 * (n - 1) * size / 1e9:.2f} GB")
t_ring, t_naive = f * size / link, 2 * (n - 1) * size / link
print(f"at {link / 1e9:.0f} GB/s: ring {t_ring * 1000:.1f} ms, naive {t_naive * 1000:.1f} ms, {t_naive / t_ring:.1f}x")
for k in (2, 4, 8, 16, 64, 1024):
    print(f"N={k}: {factor(k):.3f}x, {2 * (k - 1)} steps")

# The ring itself: 4 GPUs, 2 numbers per chunk, Park-Miller random numbers (the same as the page's).
g_n, chunk, x = 4, 2, 7
data = []
for _ in range(g_n):
    row = []
    for _ in range(g_n * chunk):
        x = x * 48271 % 2147483647
        row.append(x % 10)
    data.append(row)
start = [r[:] for r in data]
total = [sum(r[i] for r in start) for i in range(g_n * chunk)]
sent = [0] * g_n
sends0 = []
def step(c_of, add):
    msgs = [(g, c_of(g), data[g][c_of(g) * chunk:(c_of(g) + 1) * chunk]) for g in range(g_n)]   # everyone sends at once
    for g, c, vals in msgs:
        to = (g + 1) % g_n
        sent[g] += len(vals)
        for j, v in enumerate(vals):
            data[to][c * chunk + j] = data[to][c * chunk + j] + v if add else v
    sends0.append(msgs[0][1])
for s in range(g_n - 1): step(lambda g: (g - s) % g_n, True)       # phase 1: reduce-scatter, receiver adds
for s in range(g_n - 1): step(lambda g: (g + 1 - s) % g_n, False)  # phase 2: all-gather, receiver replaces
print(f"GPU 0 starts with {start[0]}")
print(f"every GPU ends with {total}: {all(r == total for r in data)}")
print(f"chunks GPU 0 sends, step by step: {' '.join(map(str, sends0))}")
print(f"each GPU sent {sent[0]} numbers = {sent[0] / (g_n * chunk):.3f} x its tensor of {g_n * chunk}")
