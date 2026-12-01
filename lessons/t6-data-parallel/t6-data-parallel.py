# Data parallel (lesson 6.2): eight simulated GPUs train a two-weight model on different data with Adam. Standard library only.
from math import sqrt
N, PER, STEPS, LR = 8, 8, 30, 0.05                  # GPUs, samples per GPU, steps, learning rate
B1, B2, EPS = 0.9, 0.999, 1e-8                      # Adam's usual settings
TRUE = (3.0, -2.0)                                  # the weights that made the data
x = 7                                               # Park-Miller random numbers, the same as the page's
def rnd():
    global x
    x = x * 48271 % 2147483647
    return x
data = []                                           # (feature 0, feature 1, target) for N * PER samples
for _ in range(N * PER):
    f0 = (rnd() % 2001) / 1000 - 1
    f1 = (rnd() % 2001) / 1000 - 1
    noise = (rnd() % 201) / 1000 - 0.1
    data.append((f0, f1, TRUE[0] * f0 + TRUE[1] * f1 + noise))
shards = [data[r * PER:(r + 1) * PER] for r in range(N)]

def grad(w, rows):                                  # gradient of the mean squared error over these rows
    g0 = g1 = 0.0
    for f0, f1, y in rows:
        e = w[0] * f0 + w[1] * f1 - y
        g0 += 2 * e * f0 / len(rows)
        g1 += 2 * e * f1 / len(rows)
    return [g0, g1]

def mean(vs): return [sum(v[i] for v in vs) / len(vs) for i in range(2)]
def fresh(): return {'m': [0.0, 0.0], 'v': [0.0, 0.0], 'p1': 1.0, 'p2': 1.0}      # one optimizer state per GPU
def step(w, st, g):                                 # one Adam step; st is changed in place
    st['p1'] *= B1; st['p2'] *= B2                  # B1 and B2 raised to the step count, by repeated products
    st['m'] = [B1 * st['m'][i] + (1 - B1) * g[i] for i in range(2)]
    st['v'] = [B2 * st['v'][i] + (1 - B2) * g[i] * g[i] for i in range(2)]
    c1, c2 = 1 - st['p1'], 1 - st['p2']
    return [w[i] - LR * (st['m'][i] / c1) / (sqrt(st['v'][i] / c2) + EPS) for i in range(2)]
def gap(a, b): return max(abs(a[i] - b[i]) for i in range(2))
def show(w): return f"[{w[0]:.4f}, {w[1]:.4f}]"

w0 = [0.0, 0.0]
g_full = grad(w0, data)
g_ranks = [grad(w0, s) for s in shards]
g_avg = mean(g_ranks)
print(f"step 1 gradient, all {N * PER} samples on one GPU: {show(g_full)}")
print(f"step 1 gradient, mean of {N} GPU gradients: {show(g_avg)}")
print(f"the {N} GPU gradients differ: first number from {min(g[0] for g in g_ranks):.4f} to {max(g[0] for g in g_ranks):.4f}")

ref_w, ref_s = w0[:], fresh()
ddp_w, ddp_s = [w0[:] for _ in range(N)], [fresh() for _ in range(N)]
alone_w, alone_s = [w0[:] for _ in range(N)], [fresh() for _ in range(N)]
avg_w, avg_s = [w0[:] for _ in range(N)], [fresh() for _ in range(N)]
for _ in range(STEPS):
    ref_w = step(ref_w, ref_s, grad(ref_w, data))
    g = mean([grad(ddp_w[r], shards[r]) for r in range(N)])        # the all-reduce: every GPU gets the same mean
    for r in range(N): ddp_w[r] = step(ddp_w[r], ddp_s[r], g)
    for r in range(N): alone_w[r] = step(alone_w[r], alone_s[r], grad(alone_w[r], shards[r]))
    for r in range(N): avg_w[r] = step(avg_w[r], avg_s[r], grad(avg_w[r], shards[r]))
    m = mean(avg_w)                                                # average the weights, not the gradients
    avg_w = [m[:] for _ in range(N)]

spread = lambda ws: max(gap(ws[r], ws[0]) for r in range(N))
print(f"after {STEPS} steps, one GPU on all the data: w = {show(ref_w)}")
print(f"averaged gradients: w = {show(ddp_w[0])}, ranks differ by {spread(ddp_w):.9f}, gap to one GPU {gap(ddp_w[0], ref_w):.9f}")
print(f"no sync: ranks differ by up to {spread(alone_w):.4f}")
print(f"averaged weights with Adam: gap to one GPU {gap(avg_w[0], ref_w):.6f}")

# The sync and the memory for Qwen3-8B on one node of 8 H100 (the track's example; our arithmetic, nothing run on a GPU).
total = 16381470720                                 # bytes: total_size of Qwen3-8B's safetensors index, BF16 weights
link = 100                                          # GB/s one GPU can send: our round number for teaching, not a hardware figure
sent = 2 * (N - 1) / N * total
print(f"gradient {total:,} bytes; ring sends {sent / 1e9:.2f} GB per GPU; at {link} GB/s that is {sent / (link * 1e9) * 1000:.1f} ms")
params = total // 2                                 # two bytes per BF16 weight
print(f"memory per GPU with Adam in mixed precision: {2 + 2 + 12} bytes x {params:,} parameters = {(2 + 2 + 12) * params / 1e9:.2f} GB against 80 GB")
print(f"summing instead of averaging: the step is {sum(g[0] for g in g_ranks) / g_full[0]:.4f} times too big")
