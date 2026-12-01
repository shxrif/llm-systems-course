# Lesson 5.19: one request through vLLM v0.34.0. Its steps, cache blocks and best-case times.
# Qwen3-8B in BF16 on one H100 SXM; floors as in lessons 5.2 and 5.12 (attention maths left out).
import math

P, O = 1020, 129                          # prompt and answer tokens (lesson 5.16's conversation medians)
BLOCK, BUDGET = 64, 8192                  # vLLM v0.34.0 defaults: block size; tokens per step (API server, H100)
WEIGHTS = 16_381_470_720                  # bytes
LAYER_PARAMS = WEIGHTS / 2 - 2 * 151_936 * 4_096
PER_TOKEN = 2 * 36 * 8 * 128 * 2          # K and V bytes per token, all layers
FLOPS, BANDWIDTH = 1979e12 / 2, 3.35e12


def step(tokens, kv_read, kv_write):      # the longer of the compute floor and the memory floor
    return max(2 * tokens * LAYER_PARAMS / FLOPS, (WEIGHTS + kv_read + kv_write) / BANDWIDTH)


def fmt(s):
    return f"{s:.2f} s" if s >= 1 else f"{s * 1000:.1f} ms"


chunks = math.ceil(P / BUDGET)            # the prompt is read in parts; the last part's step writes token 1
steps = chunks - 1 + O
stored = P + O - 1                        # the last answer token is sampled but never fed back: no K and V for it
first, end = math.ceil(P / BLOCK), math.ceil(stored / BLOCK)
opens = [n * BLOCK + 1 for n in range(first, end)]

ttft, done = 0.0, 0
for _ in range(chunks):
    part = min(BUDGET, P - done)
    ttft += step(part, done * PER_TOKEN, part * PER_TOKEN)
    done += part
decode = sum(step(1, (P + t) * PER_TOKEN, PER_TOKEN) for t in range(1, O))

print(f"prompt {P:,} tokens, answer {O:,} tokens")
print(f"steps to read the prompt: {chunks}, engine steps in all: {steps}")
print(f"blocks after the first token: {first}, at the end: {end} (new blocks at tokens {', '.join(f'{n:,}' for n in opens)})")
print(f"cache at the end: {stored * PER_TOKEN / 1e6:.1f} MB; full prompt blocks a repeat can reuse: {P // BLOCK} ({P // BLOCK * BLOCK:,} tokens)")
print(f"alone on the GPU: first token {fmt(ttft)}, whole answer {fmt(ttft + decode)}")
