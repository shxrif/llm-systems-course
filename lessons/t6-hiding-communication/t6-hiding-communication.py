# Hiding the gradient sum behind backward (lesson 6.3): Qwen3-8B on 8 GPUs, buckets of gradients. Standard library only.
# Our model, not a measurement: link speed, compute speed, start cost and tokens per GPU are round numbers we chose.
H, HEADS, KV, HD, FF, LAYERS, VOCAB = 4096, 32, 8, 128, 12288, 36, 151936   # Qwen3-8B config
N, LINK, RATE, START, MIB = 8, 100e9, 400e12, 100e-6, 1048576
f = 2 * (N - 1) / N                                                         # bytes each GPU sends, as a multiple of the tensor

# the tensors in registration order: (name, parameters, is a matmul weight)
t = [("embedding", VOCAB * H, False)]
for _ in range(LAYERS):
    q, kv = H * HEADS * HD, H * KV * HD
    t += [("q", q, True), ("k", kv, True), ("v", kv, True), ("o", q, True), ("gate", H * FF, True), ("up", H * FF, True), ("down", H * FF, True), ("norms", 2 * H + 2 * HD, False)]
t += [("final norm", H, False), ("lm_head", VOCAB * H, True)]

def backward(tokens):
    rev, clock = [], 0.0
    for name, p, mm in reversed(t):
        clock += 4 * p * tokens / RATE if mm else 0.0                      # gradients appear in reverse order
        rev.append((2 * p, clock))                                          # (bytes in BF16, time the gradient is ready)
    return rev, clock

def buckets(rev, cap):
    out, acc, n = [], 0, 0
    for b, ready in rev:
        acc += b; n += 1
        if acc >= cap:                                                      # PyTorch: close the bucket once it is at least the cap
            out.append((acc, ready)); acc, n = 0, 0
    if n: out.append((acc, rev[-1][1]))
    return out

def run(bs, tb):
    free = 0.0
    for b, ready in bs:                                                     # one queue: start when ready and the queue is free
        free = max(ready, free) + START + b * f / LINK
    return len(bs), free - tb, free

size = sum(p for _, p, _ in t) * 2
rev, tb = backward(8192)
one = START + size * f / LINK
print(f"gradient {size / 1e9:.2f} GB in {len(t)} tensors; backward {tb * 1000:.1f} ms; one all-reduce after backward {one * 1000:.1f} ms; step {(tb + one) * 1000:.1f} ms")
for m in (1, 25, 100, 400, 1600):
    k, ex, step = run(buckets(rev, m * MIB), tb)
    print(f"cap {m} MiB: {k} buckets, last one done {ex * 1000:.1f} ms after backward, step {step * 1000:.1f} ms")
k, ex, step = run(buckets(rev, float("inf")), tb)
print(f"one bucket: {k} bucket, done {ex * 1000:.1f} ms after backward, step {step * 1000:.1f} ms")
for tok in (1024, 2048, 8192):
    r, b = backward(tok)
    k, ex, step = run(buckets(r, 25 * MIB), b)
    print(f"{tok} tokens per GPU: backward {b * 1000:.1f} ms, step {step * 1000:.1f} ms with 25 MiB buckets, {ex * 1000:.1f} ms sticks out")
