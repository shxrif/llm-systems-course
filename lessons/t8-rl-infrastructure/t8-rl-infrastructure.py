# Lesson 8.21, RL infrastructure: one batch of rollouts, one training pass, one weight send, and the loop in time.
# Stdlib only. Run: python3 t8-rl-infrastructure.py   (change SEED, PROMPT_TOKENS, LAG or the buckets below and run again)
# All times are FLOORS by the lesson's model (the H100's peak speeds); the reply lengths are made up and seeded. Nothing here ran on a GPU.

MUL, MOD = 48271, 2147483647                      # Park-Miller random numbers, the same as in the lesson's JavaScript
WEIGHT_BYTES = 16381470720                        # "total_size" of the Qwen3-8B weight index (BF16 files)
VOCAB, HIDDEN, LAYERS, KV_HEADS, HEAD_DIM = 151936, 4096, 36, 8, 128
BANDWIDTH = 3.35 * 1e12                           # H100 SXM memory, bytes per second
DENSE_FLOPS = (1979 * 1e12) / 2                   # BF16 dense peak: the datasheet's sparse figure halved
GPU_BYTES = 85520809984                           # H100 SXM 80 GB as nvidia-smi reports it
PARAMS = WEIGHT_BYTES / 2 - VOCAB * HIDDEN * 2    # weights that every token is multiplied by (no embedding rows)
PER_TOKEN = 2 * LAYERS * KV_HEADS * HEAD_DIM * 2  # bytes of K and V per token, BF16
PROMPTS, GROUP, PROMPT_TOKENS, SEED, ITERS = 16, 8, 300, 5, 8
BUCKETS = [(64, 256, 40), (256, 768, 30), (768, 1536, 18), (1536, 3072, 8), (3072, 4097, 4)]   # (low, high, percent)
N = PROMPTS * GROUP
NVLINK_GBS, NETWORK_GBPS = 450, 400
ENGINE_SHARE, MAX_STALE = 0.3, 4
LAG = 1                                           # versions old a batch may be in the "one old" rows

def fmt_int(n): return f'{int(n + 0.5):,}'
f1 = lambda x: f'{x:.1f}'
f2 = lambda x: f'{x:.2f}'
f3 = lambda x: f'{x:.3f}'

def step_floor(tokens, kv_read, kv_write):
    compute = (2 * tokens * PARAMS) / DENSE_FLOPS
    memory = (WEIGHT_BYTES + kv_read + kv_write) / BANDWIDTH
    return max(compute, memory)

def make_batches():
    x = SEED
    def nxt():
        nonlocal x
        x = (x * MUL) % MOD
        return x
    out = []
    for _ in range(ITERS):
        lens = []
        for _ in range(N):
            pick = nxt() % 100
            acc, b = 0, BUCKETS[-1]
            for bk in BUCKETS:
                acc += bk[2]
                if pick < acc:
                    b = bk
                    break
            lens.append(b[0] + nxt() % (b[1] - b[0]))
        out.append(lens)
    return out

def gen_floor(lens):
    n, mx = len(lens), max(lens)
    cnt = [0] * (mx + 1)
    for l in lens: cnt[l] += 1
    active, total, peak, peak_at, cum = n, 0, 0, 0, []
    for t in range(mx):
        active -= cnt[t]
        total += step_floor(active, active * (PROMPT_TOKENS + t) * PER_TOKEN, active * PER_TOKEN)
        cum.append(total)
        if active * (PROMPT_TOKENS + t) > peak:
            peak, peak_at = active * (PROMPT_TOKENS + t), t
    s = sum(lens)
    return dict(s=total, steps=mx, tokens=s, idle=1 - s / (n * mx), peak=peak, peak_at=peak_at, cum=cum)

def refill_floor(lens):
    n, s = len(lens), sum(lens)
    step = step_floor(n, n * (PROMPT_TOKENS + (s / n) / 2) * PER_TOKEN, n * PER_TOKEN)
    return dict(s=(s / n) * step, step=step)

def train_floor(lens):
    return (6 * PARAMS * sum(PROMPT_TOKENS + l for l in lens)) / DENSE_FLOPS

def pipeline(gen_t, train_t, S, sync):
    K = len(gen_t)
    avail, train_end, starts, lag, barriers = [0], [], [], [], []
    gen_free = train_free = gen_busy = train_busy = 0
    for j in range(K):
        need = max(0, j - S)
        start = max(gen_free, avail[need])
        used = 0
        for v in range(j + 1):
            if avail[v] <= start: used = v
        end = start + gen_t[j]
        hit, again = [], True
        while again:
            again = False
            for i in range(j):
                if i not in hit and start < train_end[i] < end:
                    end += sync
                    hit.append(i)
                    again = True
        barriers.append(sorted(train_end[i] for i in hit))
        starts.append(start)
        gen_free = end
        gen_busy += gen_t[j]
        ts = max(end, train_free)
        te = ts + train_t[j]
        train_end.append(te)
        avail.append(te + sync)
        train_free = te + sync
        train_busy += train_t[j]
        lag.append(j - used)
    return dict(wall=train_end[K - 1], gen_busy=gen_busy, train_busy=train_busy, lag=lag, mean_lag=sum(lag) / K, max_lag=max(lag), starts=starts, barriers=barriers)

def spans(cum, start, barriers, sync):
    out, frm, shift = [], 0, 0
    for b in barriers:
        t = frm
        while t < len(cum) and start + cum[t] + shift < b: t += 1
        out.append((frm, t))
        frm, shift = t, shift + sync
    out.append((frm, len(cum)))
    return out

batches = make_batches()
gens = [gen_floor(b) for b in batches]
refills = [refill_floor(b) for b in batches]
trains = [train_floor(b) for b in batches]
sync_nv = WEIGHT_BYTES / (NVLINK_GBS * 1e9)
sync_net = WEIGHT_BYTES / ((NETWORK_GBPS / 8) * 1e9)
g_t, r_t = [g['s'] for g in gens], [r['s'] for r in refills]
g0, r0, t0 = gens[0], refills[0], trains[0]

print(f'engine: Qwen3-8B, {fmt_int(WEIGHT_BYTES)} bytes of BF16 weights, {fmt_int(PER_TOKEN)} bytes of KV per token, one H100 SXM at {3.35} TB/s and {f1(DENSE_FLOPS / 1e12)} TFLOPS dense')
print(f'batch 0: {N} rollouts ({PROMPTS} prompts x {GROUP}), prompt {PROMPT_TOKENS} tokens, replies {min(batches[0])} to {max(batches[0])} tokens, mean {f1(g0["tokens"] / N)}, {fmt_int(g0["tokens"])} reply tokens')
print(f'generate, all start together: {fmt_int(g0["steps"])} steps, {f2(g0["s"])} s floor, {f1(g0["tokens"] / g0["s"])} tokens/s, {f1(g0["idle"] * 100)}% of reply slots idle')
print(f'generate, slots refilled at once: {f2(r0["s"])} s floor, {f1(g0["tokens"] / r0["s"])} tokens/s, full-batch step {f3(r0["step"] * 1000)} ms')
print(f'train one pass over the batch: {f2(t0)} s floor (6 FLOPs per parameter per token)')
print(f'send {fmt_int(WEIGHT_BYTES)} bytes: {f3(sync_nv)} s at {NVLINK_GBS} GB/s, {f3(sync_net)} s at {NETWORK_GBPS} Gb/s')
print(f'generate over train: {f2(g0["s"] / t0)}x without refill, {f2(r0["s"] / t0)}x with refill')
print(f'{ITERS} iterations:')
runs = [
    ('colocated, in turn', 1, pipeline(g_t, trains, 0, 0)),
    ('two lanes, in turn', 2, pipeline(g_t, trains, 0, sync_nv)),
    ('two lanes, one old', 2, pipeline(g_t, trains, LAG, sync_nv)),
    ('refill, one old', 2, pipeline(r_t, trains, LAG, sync_nv)),
    (f'refill, up to {MAX_STALE} old', 2, pipeline(r_t, trains, MAX_STALE, sync_nv)),
]
for label, lanes, r in runs:
    print(f'  {label}: {lanes} lane(s), wall {f1(r["wall"])} s, {f1(lanes * r["wall"])} GPU-seconds, engine busy {f1(r["gen_busy"] / r["wall"] * 100)}%, trainer busy {f1(r["train_busy"] / r["wall"] * 100)}%, mean lag {f3(r["mean_lag"])}, max lag {r["max_lag"]}')
C, JB = runs[2][2], 3
sp = spans(gens[JB]['cum'], C['starts'][JB], C['barriers'][JB], sync_nv)
print(f'longest reply of batch {JB} ({max(batches[JB])} tokens), two lanes one old: ' + ' '.join(f'[{a},{b})' for a, b in sp))
engine_bytes = ENGINE_SHARE * GPU_BYTES
kv_room = engine_bytes - WEIGHT_BYTES
print(f'colocated memory, weights only: {fmt_int(2 * WEIGHT_BYTES)} bytes for two copies; engine share {f1(ENGINE_SHARE * 100)}% of {fmt_int(GPU_BYTES)} bytes = {fmt_int(engine_bytes)} bytes; room for KV {fmt_int(kv_room)} bytes = {fmt_int(kv_room // PER_TOKEN)} tokens')
print(f'batch 0 needs up to {fmt_int(g0["peak"])} tokens of KV at step {g0["peak_at"]} if all {N} replies run together')
