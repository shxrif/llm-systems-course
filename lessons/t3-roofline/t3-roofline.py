# The roofline for Qwen3-8B on one H100 SXM (lesson 3.5): the ridge, one matrix, the whole model, attention, FP8 weights, a toy server.
# Floors by our model: the page's peak numbers, nothing measured. Standard library only.
bw = 3.35e12                                      # bytes per second: H100 SXM page, 3.35 TB/s
dense = 1979 / 2 * 1e12                           # BF16 Tensor Core: the page's 1,979 is "with sparsity", so dense is half
ridge = dense / bw
print(f"ridge: {dense / 1e12:.1f} teraFLOPS / 3.35 TB/s = {ridge:.1f} FLOPs per byte")

hidden, inter, heads, kv_heads, head_dim = 4096, 12288, 32, 8, 128      # Qwen3-8B config.json
def matmul(b, k, n, nbytes=2):                    # b tokens times a k x n weight matrix
    flops, moved = 2 * b * k * n, nbytes * (k * n + b * k + b * n)
    return flops, moved, flops / moved, flops / dense, moved / bw
flops, moved, inten, math_s, mem_s = matmul(1, hidden, inter)
print(f"up-projection ({hidden} x {inter}), 1 token: {inten:.2f} FLOPs per byte, math {math_s * 1e6:.2f} us, memory {mem_s * 1e6:.1f} us, {inten / ridge * 100:.2f}% of peak math")
def crossover(k, n):
    b = 1
    while matmul(b, k, n)[3] <= matmul(b, k, n)[4]: b += 1
    return b
print(f"up-projection becomes compute-bound at {crossover(hidden, inter)} tokens; key projection ({hidden} x {kv_heads * head_dim}) at {crossover(hidden, kv_heads * head_dim)}")

plain = 67e12                                     # the page's plain FP32 rate: an add does not use the tensor cores
add = 1 / (3 * 2)                                 # residual add: one FLOP, three values of two bytes
print(f"residual add: {add:.2f} FLOPs per byte; ridge at the plain FP32 rate {plain / bw:.1f}, {plain / bw / add:.0f} times above it")

weight_bytes, vocab = 16381470720, 151936         # safetensors index; config.json vocab_size
layer_params = weight_bytes // 2 - 2 * vocab * hidden                   # the embeddings are a lookup and the output layer is not run per token
def step(t, wbytes=weight_bytes, peak=dense):     # tokens in one step, weights only
    return 2 * t * layer_params / peak, wbytes / bw
def cross_tokens(wbytes=weight_bytes, peak=dense):
    t = 1
    while step(t, wbytes, peak)[0] <= step(t, wbytes, peak)[1]: t += 1
    return t
t1 = step(1)
print(f"whole model: floor {max(t1) * 1000:.2f} ms at 1 token, compute-bound from {cross_tokens()} tokens")
print(f"4,096 tokens in one step: maths {step(4096)[0] * 1000:.1f} ms against a {step(4096)[1] * 1000:.2f} ms read")
half = weight_bytes / 2                           # FP8 weights, one byte each (our simplification)
print(f"FP8 weights, BF16 maths: floor {step(1, half)[1] * 1000:.2f} ms, compute-bound from {cross_tokens(half)} tokens; with FP8 maths: from {cross_tokens(half, 3958 / 2 * 1e12)} tokens")

def attention(length, nbytes=2):                  # per KV head: QK and PV for its group of query heads, K and V read once
    g = heads // kv_heads
    return g * 4 * length * head_dim / (2 * length * head_dim * nbytes)
print(f"decode attention: {attention(850):.1f} FLOPs per byte at 850 tokens and {attention(40960):.1f} at 40960; {attention(850, 1):.1f} with an FP8 cache")

x, steps, top, cross = 7, 10000, 512, cross_tokens()                    # Park-Miller random numbers, the same as the page's
over = use = 0
for _ in range(steps):
    x = x * 48271 % 2147483647
    t = 1 + x % top
    over += t >= cross
    use += min(1, t / cross)
print(f"toy server: {steps:,} steps, 1 to {top} tokens each: {over / steps * 100:.1f}% compute-bound, mean math use {use / steps * 100:.1f}%")
