# Napkin maths for one request (lesson 5.2): Qwen3-8B on one H100, the floors of lesson 5.12's model. Standard library only.
weight_bytes = 16381470720                        # Qwen3-8B safetensors index, total_size
vocab, hidden, layers, kv_heads, head_dim = 151936, 4096, 36, 8, 128   # Qwen3-8B config.json
bw, peak = 3.35e12, 1979e12 / 2                   # H100 page: bandwidth; BF16 with sparsity, halved for dense
per_tok = 2 * layers * kv_heads * head_dim * 2    # K and V, BF16, per token
params = weight_bytes // 2
layer_params = params - 2 * vocab * hidden        # the embedding (a lookup) and the output layer are left out of the maths
print(f"weights {weight_bytes / 1e9:.2f} GB, {params:,} parameters, {layer_params:,} outside the embeddings")
print(f"ridge: {peak / 1e12:.1f} teraFLOPS / {bw / 1e12:.2f} TB/s = {peak / bw:.1f} FLOPs per byte")

def step(tokens, kv_read, kv_write):              # the floor: the larger of maths time and reading time
    maths = 2 * tokens * layer_params / peak
    reading = (weight_bytes + kv_read + kv_write) / bw
    return max(maths, reading), ('compute' if maths > reading else 'memory')

def decode(ctx): return step(1, ctx * per_tok, per_tok)[0]
def prefill(p): return step(p, 0, p * per_tok)

prompt, answer = 600, 500                         # the course story's chat
for ctx in (prompt + answer // 2, 8192, 32768):
    print(f"decode at {ctx:,} tokens of context: {decode(ctx) * 1000:.2f} ms, {1 / decode(ctx):.1f} tokens/s")
for p in (128, prompt, 2048, 8192):
    s, bound = prefill(p)
    print(f"prefill of {p:,} tokens: {s * 1000:.2f} ms, {bound}-bound")
x = 1
while prefill(x)[1] == 'memory': x += 1
print(f"maths catches up with reading at {x} prompt tokens")

def request(p, a):
    pre = prefill(p)[0]
    dec = sum(decode(p + i - 1) for i in range(1, a))   # the prompt pass gives the first answer token
    return pre, pre + dec
pre, total = request(prompt, answer)
print(f"{prompt}-token prompt, {answer}-token answer: first token after {pre * 1000:.2f} ms, whole answer {total:.2f} s, decode {100 * (total - pre) / total:.1f}% of it")

x, tp, tt = 11, 0.0, 0.0                          # six made-up requests, Park-Miller random numbers, the same as the page's
for i in range(1, 7):
    x = x * 48271 % 2147483647; p = 100 + x % 3000
    x = x * 48271 % 2147483647; a = 50 + x % 600
    pre, total = request(p, a); tp += pre; tt += total
    print(f"request {i}: prompt {p:,}, answer {a}: {total:.3f} s")
print(f"prefill is {100 * tp / tt:.1f}% of the time")
