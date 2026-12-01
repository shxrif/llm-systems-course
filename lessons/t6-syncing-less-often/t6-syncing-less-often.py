# Syncing less often (lesson 6.13): Qwen3-8B on 8 workers, and a small seeded toy. Standard library only.
# Our model, not a measurement: link speeds, compute speed, tokens per step and the toy are round numbers we chose.
H, HEADS, KV, HD, FF, LAYERS, VOCAB = 4096, 32, 8, 128, 12288, 36, 151936   # Qwen3-8B config
N, RATE, START, TOKENS, SIZE = 8, 400e12, 100e-6, 8192, 16381470720
f = 2 * (N - 1) / N                                                         # bytes each worker sends, as a multiple of the gradient

q, kv = H * HEADS * HD, H * KV * HD
mm = LAYERS * (2 * q + 2 * kv + 3 * H * FF) + VOCAB * H                      # matmul parameters (lesson 3.9)
c = 6 * mm * TOKENS / RATE                                                  # compute per step: 6 FLOPs per matmul parameter per token

def sync(gbps, ratio=1):
    return START + SIZE * f / ratio / (gbps * 1e9)

def busy(s, h=1):
    return c / (c + s / h)

pct = lambda x: f"{x * 100:.1f}%"
print(f"compute {c:.2f} s per step")
for g in (100, 10, 1, 0.1):
    s = sync(g)
    print(f"link {g:g} GB/s: one sum {s:.2f} s; " + ", ".join(f"H={h} busy {pct(busy(s, h))}" for h in (1, 10, 100, 500)))
    print(f"link {g:g} GB/s compressed, every step: " + ", ".join(f"x{r} busy {pct(busy(sync(g, r)))}" for r in (1, 270, 600)))

# the toy: linear regression on 4 numbers, 4 workers, one sample per step, Park-Miller random numbers (x = x * 48271 % 2147483647)
D, K, T, LR, NOISE, W = 4, 4, 200, 0.05, 0.3, [3, -2, 1, 0.5]
x = 11
def rnd():
    global x
    x = x * 48271 % 2147483647
    return x / 2147483647 * 2 - 1
data = []
for k in range(K):
    rows = []
    for t in range(T):
        feat = [rnd() for _ in range(D)]
        y = 0
        for j in range(D):
            y += W[j] * feat[j]
        rows.append((feat, y + NOISE * rnd()))
    data.append(rows)
dist = lambda a: sum((a[j] - W[j]) ** 2 for j in range(D))
def step(w, row):
    feat, y = row
    p = 0
    for j in range(D):
        p += w[j] * feat[j]
    e = p - y
    for j in range(D):
        w[j] -= LR * e * feat[j]
print(f"toy: error at the start {dist([0] * D):.4f}")
for h in (1, 10, 50, 200):
    ws = [[0.0] * D for _ in range(K)]
    syncs = 0
    for t in range(T):
        for k in range(K):
            step(ws[k], data[k][t])
        if (t + 1) % h == 0:
            m = []
            for j in range(D):
                a = 0
                for w in ws:
                    a += w[j]
                m.append(a / K)
            syncs += 1
            for w in ws:
                for j in range(D):
                    w[j] = m[j]
    print(f"toy: sync every {h} steps: {syncs} syncs, error {dist(ws[0]):.4f}")
