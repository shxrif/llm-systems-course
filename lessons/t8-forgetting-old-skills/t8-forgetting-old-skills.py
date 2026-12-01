# Forgetting old skills (lesson 8.6): a toy with one 4 by 4 weight matrix W, an old task and a narrow new task.
# We train it five ways and measure how much of the new skill is learned and how much old-task error appears.
# Standard library only. The numbers are computed in this toy, not measured on any real model.
import math

MUL, MOD = 48271, 2147483647
N, C = 4, 2                        # W is 4 by 4; the new task only sends input in the first two columns
DELTA, STEPS = 0.8, 200            # the new task wants W[0][0] and W[1][1] moved by 0.8; one example per step
V_SCALE, FLOOR, EVERY = 0.5, 0.15, 5

def lcg(seed):                     # Park-Miller, a number in (-1, 1) each call; the same as the page's
    state = [seed]
    def nxt():
        state[0] = state[0] * MUL % MOD
        return state[0] / MOD * 2 - 1
    return nxt

def weights():
    r = lcg(7)
    A = [[r() for _ in range(N)] for _ in range(N)]
    B = [[a + DELTA if (i == j and j < C) else a for j, a in enumerate(row)] for i, row in enumerate(A)]
    return A, B

def mv(M, v):
    out = []
    for row in M:
        s = 0
        for a, b in zip(row, v):
            s += a * b
        out.append(s)
    return out

def errors(W, A, B):               # exact expected squared error: each input column counts one third
    old = 0
    new = 0
    for i in range(N):
        for j in range(N):
            d = W[i][j] - A[i][j]
            old += d * d
    for i in range(N):
        for j in range(C):
            d = W[i][j] - B[i][j]
            new += d * d
    return old / 3, new / 3

def train(kind, lr, replay):       # 'full' trains every weight; 'lora' trains W = A + u v^T, a rank-one change
    A, B = weights()
    r = lcg(21)
    W = [row[:] for row in A]
    u = [0.0] * N
    v = [r() * V_SCALE for _ in range(N)]
    def now():
        if kind == "lora":
            return [[a + u[i] * v[j] for j, a in enumerate(row)] for i, row in enumerate(A)]
        return W
    e0 = errors(A, A, B)[1]
    trace = []
    for s in range(1, STEPS + 1):
        coin = (r() + 1) / 2
        raw = [r(), r(), r(), r()]
        is_old = coin < replay
        x = [a if (is_old or j < C) else 0 for j, a in enumerate(raw)]
        target = mv(A if is_old else B, x)
        e = [p - t for p, t in zip(mv(now(), x), target)]
        if kind == "lora":
            vx = 0
            for b, xj in zip(v, x):
                vx += b * xj
            ue = 0
            for a, ei in zip(u, e):
                ue += a * ei
            gu = [2 * ei * vx for ei in e]
            gv = [2 * ue * xj for xj in x]
            u = [a - lr * g for a, g in zip(u, gu)]
            v = [a - lr * g for a, g in zip(v, gv)]
        else:
            W = [[a - lr * 2 * e[i] * x[j] for j, a in enumerate(row)] for i, row in enumerate(W)]
        if s % EVERY == 0:
            old, new = errors(now(), A, B)
            trace.append((s, 1 - new / e0, old))
    old, new = errors(now(), A, B)
    return 1 - new / e0, old, trace

A, B = weights()
old0, new0 = errors(A, A, B)
print(f"start: new-task error {new0:.3f}, old-task error {old0:.3f}")
runs = [("full, normal LR", "full", 0.1, 0), ("full, low LR", "full", 0.005, 0), ("full, replay 25%", "full", 0.1, 0.25),
        ("full, replay 50%", "full", 0.1, 0.5), ("rank-one change", "lora", 0.1, 0)]
first_trace = None
for label, kind, lr, replay in runs:
    gain, old, trace = train(kind, lr, replay)
    if first_trace is None:
        first_trace = trace
    print(f"{label}: learned {gain * 100:.1f}% of the new skill, old-task error {old:.3f}")
good = [p for p in first_trace if p[2] <= FLOOR]
step, gain, old = good[-1]
print(f"checkpoint rule (old-task error at most {FLOOR:.3f}): last good checkpoint is step {step}, {gain * 100:.1f}% of the new skill, old-task error {old:.3f}")

# Qwen3-8B shapes from its config.json, and the file size from its weight index
hidden, layers, heads, kv_heads, head_dim, inter = 4096, 36, 32, 8, 128, 12288
total = 16381470720 // 2           # bytes in the saved weights over 2 bytes per BF16 weight
shapes = [(hidden, heads * head_dim), (hidden, kv_heads * head_dim), (hidden, kv_heads * head_dim),
          (heads * head_dim, hidden), (hidden, inter), (hidden, inter), (inter, hidden)]
per_layer = sum(a + b for a, b in shapes)
adapter = 16 * layers * per_layer
print(f"rank-16 adapter on the seven matrices of each block: {adapter:,} weights, {adapter / total * 100:.3f}% of {total:,}")
print(f"chat examples needed per 1,000 document examples at a 70-30 mix: {math.ceil(1000 * 30 / 70)}")
