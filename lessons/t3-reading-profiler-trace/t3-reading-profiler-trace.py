# Lesson 3.8: build a pretend trace of one Qwen3-8B decode step, then read it the way you read a trace.json. Standard library only. No GPU is used.
import json

bw = 3.35e12                                       # bytes per second: H100 SXM, NVIDIA's page
hidden, inter, heads, kv_heads, head_dim, layers, vocab = 4096, 12288, 32, 8, 128, 36, 151936   # Qwen3-8B config.json
q_out, kv_out = heads * head_dim, kv_heads * head_dim
layer = [('q_proj', hidden, q_out), ('k_proj', hidden, kv_out), ('v_proj', hidden, kv_out), ('o_proj', q_out, hidden),
         ('gate_proj', hidden, inter), ('up_proj', hidden, inter), ('down_proj', inter, hidden)]
kernels = []                                       # (name, floor time in microseconds): bytes read / bandwidth, BF16 = 2 bytes
for _ in range(layers):
    for name, k, n in layer: kernels.append((name, 2 * k * n / bw * 1e6))
kernels.append(('lm_head', 2 * hidden * vocab / bw * 1e6))
names, durs = [k[0] for k in kernels], [k[1] for k in kernels]
total = sum(durs); n = len(durs)
print(f"weight matrices per step: {n} ({len(layer)} per layer x {layers} layers + the output layer); floors add to {total:,.1f} us; average {total / n:.2f} us")

# The whole step by lesson 5.12's floor: every weight byte plus the cache for 850 tokens of context and one new token.
norms = layers * (2 * hidden + 2 * head_dim) + hidden
emb = 2 * vocab * hidden
per_tok = 2 * layers * kv_heads * head_dim * 2
kv = (850 + 1) * per_tok
mats = sum(2 * k * nn for _, k, nn in layer) * layers + 2 * hidden * vocab
print(f"step floor {(mats + emb + 2 * norms + kv) / bw * 1e6:,.1f} us = matrices {mats / bw * 1e6:,.1f} + embedding table {emb / bw * 1e6:,.1f} + cache {kv / bw * 1e6:,.1f} + norms {2 * norms / bw * 1e6:,.1f}")

# NVIDIA's V100 numbers: one 2.9 us kernel costs 9.6 us with a sync after each launch, 3.8 us with launches overlapped, 3.4 us in a graph.
for label, per in (('sync after each launch', 9.6), ('stream launches', 3.8), ('CUDA graph', 3.4)):
    o = per - 2.9
    print(f"{label}: {o:.1f} us extra per kernel x {n} = {o * n:,.1f} us, {o * n / total:.1%} of the matrices' floors")

def capped(share, gain): return 1 / (1 - share + share / gain)      # Amdahl's law: the rest of the step stays as it was
for label, group, gain in (('MLP matrices twice as fast', ('gate_proj', 'up_proj', 'down_proj'), 2), ('output layer free', ('lm_head',), float('inf')), ('k and v free', ('k_proj', 'v_proj'), float('inf'))):
    part = sum(d for nm, d in kernels if nm in group)
    print(f"{label}: {part:,.1f} us, {part / total:.1%} of the list; new total {total - part + part / gain:,.1f} us, {capped(part / total, gain):.2f}x")

def schedule(launches):                            # events: [lane, name, start, duration] in microseconds
    ev, cpu, gpu = [], 0, 0
    for i, d in enumerate(durs):
        ev.append(['cpu', 'launch ' + names[i], cpu, launches[i]])
        cpu += launches[i]
        start = max(gpu, cpu)
        ev.append(['gpu', names[i], start, d])
        gpu = start + d
    return ev

def read_trace(text):                              # what you do with a trace file: parse it, sum the GPU lane, find the gaps
    g = sorted((e for e in json.loads(text) if e[0] == 'gpu'), key=lambda e: e[2])
    busy = prev = longest = 0
    waits = 0
    by = {}
    for _, name, ts, dur in g:
        busy += dur
        gap = ts - prev
        if gap > 1e-6: waits += 1; longest = max(longest, gap)
        prev = ts + dur
        by[name] = by.get(name, 0) + dur
    return prev, busy, waits, longest, sorted(by.items(), key=lambda kv: (-kv[1], kv[0]))

for c in (10, 20, 40):
    wall, busy, waits, longest, _ = read_trace(json.dumps(schedule([c] * n)))
    print(f"launch {c} us each: step {wall:,.1f} us, GPU busy {busy / wall:.1%}, {waits} waits, longest gap {longest:.1f} us")

x, jit = 7, []                                     # Park-Miller random numbers, the same as the page's: 12 to 28 us per launch
for _ in range(n):
    x = x * 48271 % 2147483647
    jit.append(12 + x % 17)
wall, busy, waits, longest, top = read_trace(json.dumps(schedule(jit)))
print(f"seeded launches (mean {sum(jit) / n:.2f} us): step {wall:,.1f} us, GPU busy {busy / wall:.1%}, {waits} waits, longest gap {longest:.1f} us")
print("top three kernels: " + ", ".join(f"{nm} {t:,.1f} us" for nm, t in top[:3]))
