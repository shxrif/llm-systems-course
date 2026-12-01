# Debugging distributed runs (lesson 6.15): find the rank that hangs, a call only one rank makes, weights that drift and the slow GPU.
# Standard library only. Nothing here runs PyTorch or a GPU: these are small stand-ins for the checks in the lesson.
import math

MOD, MUL = 2147483647, 48271            # Park-Miller random numbers, the same as the page's
RANKS = 8

# Qwen3-0.6B (its config.json): BF16 gradients, 25 MiB buckets
hidden, layers, inter, heads, kv, hd, vocab = 1024, 28, 3072, 16, 8, 128, 151936
per_layer = hidden * heads * hd + 2 * hidden * kv * hd + heads * hd * hidden + 2 * hd + 3 * hidden * inter + 2 * hidden
params = vocab * hidden + layers * per_layer + hidden
grad = params * 2; cap = 25 * 1024 * 1024; nb = math.ceil(grad / cap)
print(f"gradient: {params:,} parameters x 2 bytes = {grad:,} bytes; {nb} calls per step at 25 MiB per bucket")

# 1. the hang: rank 5 leaves the loop after 24 steps of 25; the others enter its next all-reduce
stuck, short = 5, 24
stop = short * nb; wait_at = stop + 1
last = [stop if r == stuck else wait_at for r in range(RANKS)]
behind = [r for r in range(RANKS) if last[r] < max(last)]
print(f"hang: rank {stuck} made {stop:,} calls; the other {RANKS - len(behind)} ranks are inside call {wait_at:,}")
print(f"ranks behind the others: {behind}")
ring = 2000
print(f"ring buffer: {ring} events; at one event per call it holds {ring // nb} steps, at two events per call {ring // (2 * nb)} steps")

# 2. a call only rank 0 makes: it all-reduces the loss (4 bytes) before call 4; the others do not
calls, extra_at, loss_bytes = 6, 4, 4
rows = []
for r in range(RANKS):
    a = [cap] * calls
    if r == 0: a.insert(extra_at - 1, loss_bytes)
    rows.append(a[:calls])
first = next(i + 1 for i in range(calls) if any(row[i] != rows[1][i] for row in rows))
print(f"mismatch: first call that differs is call {first}: rank 0 sends {rows[0][first - 1]} bytes, the others {rows[1][first - 1]:,}")

# 3. drift: eight ranks, four weights; rank 2 skips the sync at step 7 (uses its own gradient times 8)
W, STEPS, EVERY, BUG_R, BUG_T, SEED, MODH = 4, 20, 5, 2, 7, 5, 1000003
x = SEED; g = []
for t in range(STEPS):
    g.append([])
    for r in range(RANKS):
        g[t].append([])
        for k in range(W):
            x = x * MUL % MOD
            g[t][r].append(x % 2001 - 1000)
def run(every, frm, to):
    w = [[0] * W for _ in range(RANKS)]; out = []
    for t in range(1, to + 1):
        for k in range(W):
            s = sum(g[t - 1][r][k] for r in range(RANKS))
            for r in range(RANKS):
                w[r][k] += RANKS * g[t - 1][r][k] if (t == BUG_T and r == BUG_R) else s
        if t > frm and t % every == 0:
            hs = []
            for row in w:
                h = 0
                for v in row: h = (h * 31 + v % MODH) % MODH
                hs.append(h)
            out.append((t, hs, all(h == hs[0] for h in hs)))
    return out
coarse = run(EVERY, 0, STEPS)
print("checks every 5 steps: " + "; ".join(f"step {t} {'agree' if ok else 'differ'}" for t, _, ok in coarse))
bad = next(c for c in coarse if not c[2])
major = next(h for h in bad[1] if bad[1].count(h) > RANKS / 2)
odd = [r for r, h in enumerate(bad[1]) if h != major]
fine = run(1, bad[0] - EVERY, bad[0])
exact = next(c for c in fine if not c[2])
print(f"first mismatch at step {bad[0]} (rank {odd[0]} has a different hash); replay steps {bad[0] - EVERY + 1} to {bad[0]}: first unequal step {exact[0]}")
print(f"a hash is 8 bytes per rank: {RANKS * 8} bytes for {RANKS} ranks, against {grad:,} bytes of weights ({grad // 8:,} times less)")

# 4. the slow GPU: compute 100 ms plus 0 to 8 ms of noise; rank 6 carries 30 ms extra; the all-reduce waits for the slowest
N, BASE, NOISE, SLOW_R, EXTRA, COMM, SEED2 = 50, 100, 9, 6, 30, 12, 3
x = SEED2; c = []
for t in range(N):
    row = []
    for r in range(RANKS):
        x = x * MUL % MOD
        row.append(BASE + x % NOISE)
    c.append(row)
def strag(extra):
    waits = [0] * RANKS; total = 0; busy = 0
    for row in c:
        t = [v + (extra if r == SLOW_R else 0) for r, v in enumerate(row)]
        top = max(t)
        for r, v in enumerate(t): waits[r] += top - v; busy += v
        total += top + COMM
    return waits, total, 1 - busy / (RANKS * (total - N * COMM))
ws, ts, idle_s = strag(EXTRA); wf, tf, idle_f = strag(0)
print(f"total wait per rank in ms: {ws}; the rank that waits least is rank {ws.index(min(ws))}")
print(f"step time {round(ts / N)} ms with the slow rank, {round(tf / N)} ms without ({ts / tf:.2f} times); idle share {idle_s:.1%} against {idle_f:.1%}")
