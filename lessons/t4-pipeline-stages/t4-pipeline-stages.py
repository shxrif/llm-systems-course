# Pipeline stages (lesson 4.7): where the layers of Qwen3-8B fall, what crosses a boundary, and the idle share. Standard library only.
layers, hidden, vocab = 36, 4096, 151936        # Qwen3-8B config.json
heads, kv_heads, head_dim, inter = 32, 8, 128, 12288
bytes_each = 2                                  # BF16
tokens = 1000                                   # tokens in one batch: a round number
link = 100e9                                    # bytes per second: a round number for teaching, not a hardware figure

# Weights counted from the config: the total must match the safetensors index (16381470720 bytes).
q, kv = heads * head_dim, kv_heads * head_dim
layer = hidden * q + 2 * hidden * kv + q * hidden + 2 * head_dim + 3 * hidden * inter + 2 * hidden
embed = head = vocab * hidden
total = layers * layer + embed + head + hidden
print(f"layers {layers}, hidden {hidden}, vocab {vocab}")
print(f"numbers per layer {layer}, embedding {embed}, output matrix {head}, total {total} x {bytes_each} bytes = {total * bytes_each} (index total_size 16381470720)")

def partitions(n, k):                           # vLLM v0.34.0 get_pp_indices, without the environment override
    parts = [n // k] * k
    for i in range(2, n % k + 2) if n % k else []:
        parts[-i] += 1
    return parts

k = 4
parts, start = partitions(layers, k), 0
for i, n in enumerate(parts):
    w = n * layer + (embed if i == 0 else 0) + (head + hidden if i == k - 1 else 0)
    print(f"stage {i}: layers {start} to {start + n - 1} ({n} layers), weights {w * bytes_each / 1e9:.2f} GB")
    start += n
for kk in (2, 4, 5, 8):
    p = partitions(layers, kk)
    print(f"{kk} stages: {p}, slowest {max(p)} layers, even {layers / kk:.2f}, useful {layers / kk / max(p) * 100:.1f}%")

per_token = 2 * hidden * bytes_each
print(f"per token across a boundary: 2 x {hidden} x {bytes_each} = {per_token} bytes")
print(f"{tokens} tokens: {per_token * tokens / 1e6:.2f} MB, {per_token * tokens / link * 1000:.3f} ms at {link / 1e9:.0f} GB/s")

def timeline(k, m):
    return [[f"F{t - s}" if 0 <= t - s < m else ".." for t in range(m + k - 1)] for s in range(k)]

for m in (1, 2, 4, 8, 16):
    rows = timeline(k, m)
    idle = sum(c == ".." for r in rows for c in r)
    print(f"{k} stages, {m} micro-batches: {m + k - 1} slots, idle {idle} of {k * (m + k - 1)} = {idle / (k * (m + k - 1)) * 100:.1f}%")
for s, r in enumerate(timeline(k, 4)):
    print(f"stage {s}: {' '.join(r)}")
