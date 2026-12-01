# Pipeline schedules for Llama 3.1 70B cut into 8 stages (lesson 6.9). Standard library only.
# Idea: give every GPU an ordered list of forward (F) and backward (B) jobs and run them with no network time.
# A job starts when its GPU is free and the job before it in the pipeline is done. Nothing here ran on a GPU.
LAYERS, HIDDEN, SEQ = 80, 8192, 8192          # Llama 3.1 70B config.json; sequence length as in lesson 6.1
P, M = 8, 16                                  # stages (one per GPU) and micro-batches per step: our picks
LPS = LAYERS // P                             # layers per stage

# The Zero Bubble paper's matmul FLOPs per layer, in units of s*b*h: F 24h+4s, B 24h+8s, W 24h. Divide by the common factor.
def gcd(a, b): return a if b == 0 else gcd(b, a % b)
f, b, w = 24 * HIDDEN + 4 * SEQ, 24 * HIDDEN + 8 * SEQ, 24 * HIDDEN
g = gcd(f, gcd(b, w))
TF, TB, TW = f // g, b // g, w // g
T3 = TF + TB + TW
print(f"ticks per layer: F {TF}, B {TB}, W {TW}")
ideal = M * LPS * T3
print(f"ideal step: {M} micro-batches x {LPS} layers x {T3} ticks = {ideal:,} ticks")

def order_gpipe(p, m):                        # all forwards, then all backwards
    return [[('F', i, d) for i in range(m)] + [('B', i, d) for i in range(m)] for d in range(p)]
def order_1f1b(p, m):                         # warm up, then one forward and one backward, then drain
    out = []
    for d in range(p):
        w = min(p - d - 1, m); l = [('F', i, d) for i in range(w)]
        for i in range(m - w): l += [('F', w + i, d), ('B', i, d)]
        l += [('B', i, d) for i in range(m - w, m)]
        out.append(l)
    return out
def order_interleaved(p, m, v):               # Megatron-LM's interleaved order
    assert m % p == 0
    T = m * v
    fwd = lambda k, d: ('F', k // (p * v) * p + k % p, (k % (p * v)) // p * p + d)
    bwd = lambda k, d: ('B', k // (p * v) * p + k % p, (v - 1 - (k % (p * v)) // p) * p + d)
    out = []
    for d in range(p):
        w = min((p - d - 1) * 2 + (v - 1) * p, T); l = [fwd(k, d) for k in range(w)]
        for i in range(T - w): l += [fwd(w + i, d), bwd(i, d)]
        l += [bwd(i, d) for i in range(T - w, T)]
        out.append(l)
    return out

def run(order, p, v, dur):
    stages = p * v; done = {}; free = [0] * p; idx = [0] * p; busy = [0] * p; held = [0] * p; peak = [0] * p
    total = sum(len(o) for o in order); count = 0
    while count < total:
        moved = False
        for d in range(p):
            while idx[d] < len(order[d]):
                k, m, s = order[d][idx[d]]
                dep = ([('F', m, s - 1)] if s > 0 else []) if k == 'F' else [('F', m, s)] + ([('B', m, s + 1)] if s < stages - 1 else [])
                if any(x not in done for x in dep): break
                t0 = max([free[d]] + [done[x] for x in dep]); t1 = t0 + dur[k]
                done[(k, m, s)] = t1; free[d] = t1; busy[d] += dur[k]
                if k == 'F': held[d] += 1; peak[d] = max(peak[d], held[d])
                else: held[d] -= 1
                idx[d] += 1; count += 1; moved = True
        assert moved, 'deadlock'
    return max(free), busy, peak

def simulate(order, v):
    dur = {'F': TF * LPS // v, 'B': (TB + TW) * LPS // v}
    end, busy, peak = run(order, P, v, dur)
    return end, (end - busy[0]) / end, max(peak) / v

def pct(x): return f"{x * 100:.1f}%"
rows = [('GPipe', order_gpipe(P, M), 1, P - 1), ('1F1B', order_1f1b(P, M), 1, P - 1),
        ('interleaved, 2 chunks', order_interleaved(P, M, 2), 2, 2 * P - 1), ('interleaved, 5 chunks', order_interleaved(P, M, 5), 5, 5 * P - 1)]
for name, order, v, sends in rows:
    end, share, peak = simulate(order, v)
    print(f"{name}: {end:,} ticks, idle {pct(share)}, most activations held {peak:.1f} micro-batches, {sends} sends per micro-batch")

# Zero bubble: the paper's Table 2 formulas with our ticks (not simulated here).
for name, bubble, peak in [('ZB-H1', (P - 1) * LPS * (TF + TB - TW), P), ('ZB-H2', (P - 1) * LPS * (TF + TB - 2 * TW), 2 * P - 1)]:
    end = ideal + bubble
    print(f"{name}: {end:,} ticks, idle {pct(bubble / end)}, most activations held {peak:.1f} micro-batches, {P - 1} sends per micro-batch")

for m in (1, 4, 8, 16, 32, 64):               # the bubble as the micro-batch count grows
    print(f"{m} micro-batches: bubble {pct((P - 1) / (m + P - 1))}")
