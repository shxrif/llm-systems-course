# Reading the H100 datasheet for Qwen3-8B (lesson 3.1): dense numbers, the ratio of the two peaks, one weight read, and a 2:4 sparsity toy. Standard library only.
bf16_sparse, sparsity_factor = 1979, 2            # NVIDIA H100 page, SXM column, "with sparsity"
bw = 3.35e12                                      # bytes per second, the page
dense = bf16_sparse / sparsity_factor
print(f"dense BF16: {dense:.1f} teraFLOPS (the page prints {bf16_sparse:,} with sparsity)")

weights = 16381470720                             # Qwen3-8B safetensors index, bytes
vocab, hidden = 151936, 4096                      # Qwen3-8B config.json; embedding and output layer are separate matrices
params = weights / 2 - vocab * hidden * 2         # BF16 is 2 bytes; the layers' own parameters
read_s = weights / bw
math_s = 2 * params / (dense * 1e12)              # two operations per parameter per token
t = 1
while 2 * t * params / (dense * 1e12) <= read_s: t += 1
print(f"ridge: {dense * 1e12 / bw:.1f} FLOPs per byte; the maths first takes longer than the weight read at {t} tokens")
print(f"one read of the Qwen3-8B weights: {read_s * 1000:.2f} ms; one token's maths: {math_s * 1e6:.1f} us; the read is {read_s / math_s:.0f}x longer")

# 2:4 toy: 16 whole numbers from Park-Miller; in every group of four keep the two largest in size and zero the rest.
x, vals = 7, []
for _ in range(16):
    x = x * 48271 % 2147483647
    vals.append(x % 19 - 9)
pruned = []
for g in range(0, 16, 4):
    order = sorted(range(4), key=lambda k: (-abs(vals[g + k]), k))
    keep = set(order[:2])
    pruned += [vals[g + k] if k in keep else 0 for k in range(4)]
share = sum(abs(v) for v in pruned) / sum(abs(v) for v in vals)
print(f"2:4 toy: kept 8 of 16 values, {share * 100:.0f}% of the total size; first group {', '.join(map(str, vals[:4]))} -> {', '.join(map(str, pruned[:4]))}")

# Four cards, per GPU: memory GB, bandwidth TB/s, sparse BF16 teraFLOPS. NVIDIA prints the B200 per box of eight, so divide.
for name, mem, tbs, sparse in [("A100", 80, 2.039, 624), ("H100", 80, 3.35, 1979), ("H200", 141, 4.8, 1979), ("B200", 1440 / 8, 64 / 8, 36000 / 8)]:
    d = sparse / sparsity_factor
    print(f"{name}: {mem:.0f} GB, {d:,.1f} teraFLOPS dense, {d / tbs:.0f} FLOPs per byte, weights read in {weights / (tbs * 1e12) * 1000:.2f} ms")
