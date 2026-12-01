# Prefill and decode for Qwen3-8B on one H100 (lesson 5.1): floors by our model, then a seeded toy of 2,000 requests. Standard library only.
weight_bytes = 16381470720                        # Qwen3-8B safetensors index (BF16)
vocab, hidden, layers, kv_heads, head_dim = 151936, 4096, 36, 8, 128   # Qwen3-8B config.json
params = weight_bytes // 2 - 2 * vocab * hidden   # layer parameters: the two vocabulary matrices are left out
bw = 3.35e12                                      # H100 SXM memory bandwidth, bytes per second
flops = 1979e12 / 2                               # BF16 Tensor Core, dense (the page's number is with sparsity)
per_tok = layers * 2 * kv_heads * head_dim * 2    # K and V bytes per token
ctx, prompt_len = 850, 600                        # the course story: 600-token prompt, 500-token answer, half-way through

def step(tokens, kv_read, kv_write):
    compute = 2 * tokens * params / flops
    memory = (weight_bytes + kv_read + kv_write) / bw
    return max(compute, memory), compute

print(f"weights: {weight_bytes:,} bytes ÷ 3.35 TB/s = {weight_bytes / bw * 1000:.2f} ms to read once")
s1, c1 = step(1, ctx * per_tok, per_tok)
print(f"one reply step (1 token, {ctx} cached): floor {s1 * 1000:.2f} ms, uses {c1 / s1 * 100:.2f}% of the GPU's maths")
sp, cp = step(prompt_len, 0, prompt_len * per_tok)
print(f"a {prompt_len}-token prompt: floor {sp * 1000:.2f} ms, {sp / s1:.2f}x a reply step")
n = 1
while step(n, ctx * per_tok, n * per_tok)[0] > step(n, ctx * per_tok, n * per_tok)[1]: n += 1
print(f"a step turns compute-bound at {n} tokens (the GPU's maths per byte: {flops / bw:.0f})")

x = 7                                             # Park-Miller random numbers, the same as the page's
pre_c = dec_s = dec_c = 0.0
pre_t = 0.0
for _ in range(2000):
    x = x * 48271 % 2147483647; p = 100 + x % 1001
    x = x * 48271 % 2147483647; a = 50 + x % 451
    s, c = step(p, 0, p * per_tok); pre_t += s; pre_c += c
    for j in range(1, a):
        s, c = step(1, (p + j) * per_tok, per_tok); dec_s += s; dec_c += c
print(f"2,000 requests, one at a time: prompt steps {pre_t:,.2f} s, reply steps {dec_s:,.2f} s; prompts are {pre_t / (pre_t + dec_s) * 100:.2f}% of the time")
print(f"maths used: prompt steps {pre_c / pre_t * 100:.2f}%, reply steps {dec_c / dec_s * 100:.2f}%")
