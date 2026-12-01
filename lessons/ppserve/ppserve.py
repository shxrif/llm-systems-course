# Pipeline stages for serving (lesson 5.39): a small pipeline simulation, the layer split, cache room and token floors. Standard library only.
import heapq

P = 4                                              # stages in the pictures

def simulate(stages, batches, passes, dur=lambda s: 1):
    """Each batch makes `passes` trips through all stages; a trip can start only after the last one ended (the next token needs the last one)."""
    free, end, busy = [0] * stages, 0, 0
    heap = [(0, m, 0, 0) for m in range(batches)]  # (ready, batch, pass, stage)
    heapq.heapify(heap)
    while heap:
        ready, m, p, s = heapq.heappop(heap)
        start, d = max(ready, free[s]), dur(s)
        free[s] = start + d
        end, busy = max(end, free[s]), busy + d
        if s + 1 < stages: heapq.heappush(heap, (free[s], m, p, s + 1))
        elif p + 1 < passes: heapq.heappush(heap, (free[s], m, p + 1, 0))
    return end, 1 - busy / (stages * end)

fill = lambda p, m: (p - 1) / (m + p - 1)           # a burst through equal stages once
steady = lambda p, m: 1 - min(1, m / p)             # decode: every batch comes back for its next token

for m in (1, 4, 16):
    mk, idle = simulate(P, m, 1)
    print(f"one pass, P={P}, M={m}: makespan {mk}, idle {idle * 100:.1f}% (formula {fill(P, m) * 100:.1f}%)")
for p, ms in ((P, (1, 2, 3, 4, 5, 8)), (8, (1, 4, 5, 8))):
    for m in ms:
        idle = simulate(p, m, 200)[1]
        print(f"decode, P={p}, M={m}: idle {idle * 100:.1f}% (steady rule {steady(p, m) * 100:.1f}%, fill-and-drain {fill(p, m) * 100:.1f}%)")

# Qwen3-32B (config.json and the safetensors index)
layers, hidden, vocab, kv_heads, head_dim, weights = 64, 5120, 151936, 8, 128, 65524246528
hbm, bw, util = 80e9, 3.35e12, 0.92                # H100 as sold, memory bandwidth, vLLM's share of the card
ctx = 850                                          # tokens per chat (lessons 5.25 to 5.28a)

def split(n, p):                                   # vLLM's get_pp_indices
    parts = [n // p] * p
    for i in range(2, n % p + 2): parts[-i] += 1
    return parts

emb = vocab * hidden * 2                           # embedding table, BF16 (the output matrix is the same size)
blk = (weights - 2 * emb - hidden * 2) / layers    # one block
def stage_bytes(lay, blk, p, e=emb, h=hidden):     # weights held by each stage: its blocks, the embedding table on the first, the norm and output matrix on the last
    return [n * blk + (e if i == 0 else 0) + (e + h * 2 if i == p - 1 else 0) for i, n in enumerate(split(lay, p))]
sb = stage_bytes(layers, blk, P)
units = [round(b / 1e6) for b in sb]
idle = simulate(P, 2 * P, 200, lambda s: units[s])[1]
print(f"stage weights {[round(b / 1e9, 2) for b in sb]} GB: heaviest {max(sb) / 1e9:.2f} GB, lightest {min(sb) / 1e9:.2f} GB, idle with {2 * P} batches {idle * 100:.1f}%")

x = 7                                              # seeded toy: every stage visit takes 10 to 15 units (Park-Miller)
for m in (4, 5, 8):
    flat = simulate(P, m, 200, lambda s: 10)[1]
    x = 7
    def rough(s):
        global x
        x = x * 48271 % 2147483647
        return 10 + x % 6
    print(f"seeded toy, P={P}, M={m}: equal stages idle {flat * 100:.1f}%, jittered idle {simulate(P, m, 200, rough)[1] * 100:.1f}%")

def room(w, lay, kvh, hd, tp, pp, voc=vocab, hid=hidden):               # tokens of cache for one copy of the model; the heaviest stage sets the pool
    pool = util * hbm - (max(stage_bytes(lay, (w - 2 * voc * hid * 2 - hid * 2) / lay, pp, voc * hid * 2, hid)) if pp > 1 else w) / tp
    if pool <= 0: return None
    per_gpu = max(split(lay, pp)) * max(1, kvh / tp) * hd * 2 * 2
    return pool, pool / per_gpu
for tp, pp in ((1, 1), (1, 2), (2, 1), (1, 4)):
    pool, tokens = room(weights, layers, kv_heads, head_dim, tp, pp)
    print(f"Qwen3-32B TP={tp} PP={pp}: pool {pool / 1e9:.2f} GB per GPU, {tokens:,.0f} tokens, {tokens / ctx:.1f} chats of {ctx}")
w70, l70 = 141107412992, 80                        # Llama-3.1-70B
print(f"Llama-3.1-70B on one GPU: {w70 / 1e9:.1f} GB of weights, {util * hbm / 1e9:.1f} GB usable: does not fit" if room(w70, l70, 8, 128, 1, 1) is None else "fits")
for tp in (2, 4):
    pool, tokens = room(w70, l70, 8, 128, tp, 1)
    print(f"Llama-3.1-70B TP={tp}: pool {pool / 1e9:.2f} GB per GPU, {tokens:,.0f} tokens per copy")

colls, b = 2 * layers + 2, 32                      # all-reduces per step with TP=2; chats
print(f"all-reduces per step, TP=2: {colls}; boundary {2 * b * hidden * 2:,} bytes at {b} chats")
for lat in (10, 30, 60):                           # microseconds per all-reduce: 30 is Epoch's, 10 and 60 are our range
    tp = weights / 2 / bw + colls * lat * 1e-6
    pp = 2 * (weights / 2 / bw)
    print(f"{lat} us: TP=2 {tp * 1000:.2f} ms per token ({b / tp:,.0f} tokens/s), PP=2 {pp * 1000:.2f} ms ({b / pp:,.0f} tokens/s)")
print(f"floors: one GPU {weights / bw * 1000:.2f} ms, TP=2 {weights / 2 / bw * 1000:.2f} ms, PP=2 {weights / bw * 1000:.2f} ms; break-even {weights / bw / 2 / colls * 1e6:.0f} us per all-reduce")
