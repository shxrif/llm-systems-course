# Why decode batching is almost free (lesson 5.3): Qwen3-8B on one H100 SXM. Standard library only.
# Every time below is a FLOOR by our model (the longer of the maths and the reading); real steps are slower.
W = 16381470720                       # bytes of BF16 weights (model.safetensors.index.json total_size)
BW = 3.35e12                          # H100 SXM memory bandwidth, bytes per second (NVIDIA page)
FLOPS = 1979e12 / 2                   # dense BF16: the page's 1,979 TFLOPS is "with sparsity"; dense is half
PER_TOK = 2 * 36 * 8 * 128 * 2        # K and V bytes per token: 36 layers, 8 KV heads, head size 128, BF16
PARAMS = W / 2 - 2 * 151936 * 4096    # weights that multiply a token (the embedding and output matrices are left out)
CTX = 850                             # a chat's length: 600-token prompt plus half of a 500-token answer
POOL, BLOCK = 29305, 16               # KV blocks on the GPU (lesson 5.8) and tokens per block

def step(tokens, kv_read, kv_write=0):
    maths = 2 * tokens * PARAMS / FLOPS
    reading = (W + kv_read + kv_write) / BW
    return max(maths, reading), ('compute' if maths > reading else 'memory')

def floor(b, ctx=CTX):
    return step(b, b * ctx * PER_TOK, b * PER_TOK)

print(f"weights: {W:,} bytes / 3.35 TB/s = {W / BW * 1e3:.3f} ms")
print(f"one chat at {CTX} tokens: maths {2 * PARAMS / FLOPS * 1e6:.2f} us, own cache {CTX * PER_TOK / BW * 1e6:.2f} us")
for b in (1, 8, 32, 128, 512):
    s, bound = floor(b)
    print(f"{b} chats: step {s * 1e3:.3f} ms ({bound}), {s / b * 1e6:.1f} us per token")

b = 1
while floor(b)[0] < 2 * floor(1)[0]: b += 1
doubles = b
b = 1
while step(b, 0)[1] == 'memory': b += 1
ridge = b
cross = -(-(2 * PARAMS / FLOPS * BW) // PER_TOK)
print(f"step doubles at {doubles} chats; with no cache the maths wins at {ridge} chats; chats over {int(cross)} tokens stay memory-bound")
print(f"KV pool holds {POOL // -(-CTX // BLOCK)} chats of {CTX} tokens")

# Seeded demo: 16 chats of different lengths, one step together or one step each (Park-Miller random numbers, as on the page).
x, lens = 7, []
for _ in range(16):
    x = x * 48271 % 2147483647
    lens.append(200 + x % 3801)
together = step(len(lens), sum(lens) * PER_TOK, len(lens) * PER_TOK)[0]
alone = sum(floor(1, n)[0] for n in lens)
print(f"16 chats, lengths 200 to 4000 tokens (seed 7): together {together * 1e3:.3f} ms, one by one {alone * 1e3:.3f} ms, {alone / together:.1f}x less")
