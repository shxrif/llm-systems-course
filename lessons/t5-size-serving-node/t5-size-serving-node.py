# Size a serving node (lesson 5.50): a box of 8 H100s, Qwen3-8B and Qwen3-32B, Splitwise's median chat lengths.
# Cache room, requests that fit, and a floor for one decode step, for every way to split 8 GPUs. Standard library only.
GPUS, SEQS, LOAD = 8, 1024, 256                    # cards in the box, vLLM's default max_num_seqs on an H100, chats in flight (our example)
CARD, UTIL, BW, FLOPS = 80e9, 0.92, 3.35e12, 1979e12 / 2   # H100 SXM: 80 GB, vLLM memory share, bytes/s, dense BF16 FLOP/s
NVL, LAT = 450e9, 30e-6                            # NVLink one direction (bytes/s); Epoch's all-reduce latency (s)
P, O = 1020, 129                                   # Splitwise conversation medians: prompt and answer tokens
models = {                                         # each model's config.json and safetensors index
    "Qwen3-8B": dict(layers=36, hidden=4096, kv=8, head=128, weights=16381470720),
    "Qwen3-32B": dict(layers=64, hidden=5120, kv=8, head=128, weights=65524246528),
}
ctx = P + O / 2                                    # context half-way through the answer
for name, m in models.items():
    bpt = 2 * m["layers"] * m["kv"] * m["head"] * 2           # K and V, BF16, bytes per token
    print(f"{name}: {bpt:,} bytes of cache per token")
    for tp in (1, 2, 4, 8):
        rep = GPUS // tp
        pool = UTIL * CARD - m["weights"] / tp                # room per GPU for cache
        tokens = pool / (bpt / tp)                            # tokens one copy holds
        by_kv = int(tokens // (P + O))
        slots = min(by_kv, SEQS)
        print(f"{name}, {rep} x {tp} GPU: {pool / 1e9:.1f} GB room, {round(tokens):,} tokens per copy, {by_kv:,} by cache, {slots:,} slots, {rep * slots:,} in the box")
        def step(b):
            mem = (m["weights"] + b * ctx * bpt) / tp / BW
            comp = 2 * b * (m["weights"] / 2) / tp / FLOPS
            n = 0 if tp == 1 else 2 * m["layers"] + 2
            ring = 0 if tp == 1 else (b * m["hidden"] * 2 / NVL) * 2 * (tp - 1) / tp
            return max(mem, comp) + n * (ring + LAT)
        full = step(slots)
        if LOAD / rep > slots:
            print(f"{name}, {rep} x {tp} GPU: {LOAD} chats do not fit (the box holds {rep * slots:,}); box full: {round(rep * slots / full):,} tokens/s")
        else:
            print(f"{name}, {rep} x {tp} GPU: {LOAD} chats in the box, step {step(LOAD / rep) * 1000:.2f} ms; box full: {round(rep * slots / full):,} tokens/s")
