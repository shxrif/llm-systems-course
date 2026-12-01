# Lesson 5.16: workload shape. Qwen3-8B in BF16 on one H100 SXM, KV cache in BF16, 16-token blocks.
# Floors as in lessons 5.2 and 5.12: two operations per parameter per token, every byte read; attention maths left out.
# A busy server in steady state: each step writes one answer token per running request and reads the prompts of
# the requests that replace finished ones (batch x prompt / answer prompt tokens per step).
import math

LAYERS, KV_HEADS, HEAD_DIM, BYTES = 36, 8, 128, 2            # Qwen3-8B config.json; BF16
WEIGHTS = 16_381_470_720                                      # bytes, model.safetensors.index.json
EMBED = 2 * 151_936 * 4_096                                   # input and output embeddings (not tied)
LAYER_PARAMS = WEIGHTS / BYTES - EMBED
GPU_BYTES, BANDWIDTH = 81_559 * 2**20, 3.35e12                 # nvidia-smi MiB; peak bytes per second
FLOPS = 1979e12 / 2                                           # dense BF16 (the sparse figure halved)
BLOCK, MAX_SEQS, BUDGET = 16, 1024, 8192                      # tokens per block; vLLM 0.34's request cap and token budget on H100

PER_TOKEN = 2 * LAYERS * KV_HEADS * HEAD_DIM * BYTES          # K and V, all layers
POOL = int((GPU_BYTES - WEIGHTS) // (PER_TOKEN * BLOCK))      # blocks of cache
IN_TOK = 2 * LAYER_PARAMS / FLOPS                             # GPU seconds per prompt token (prefill)

SHAPES = {"chat": (1020, 129), "code": (1500, 13), "long context": (8590, 182), "reasoning": (1020, 25000)}


def fmt(s):
    if s >= 10:
        return f"{s:.0f} s"
    if s >= 1:
        return f"{s:.2f} s"
    return f"{s * 1000:.1f} ms" if s >= 0.001 else f"{s * 1e6:.0f} µs"


for name, (P, O) in SHAPES.items():
    avg = P + O / 2                                           # average cache a request holds over its life
    by_memory = POOL // math.ceil(math.ceil(avg) / BLOCK)
    by_budget = math.floor(BUDGET / (1 + P / O))              # answer tokens + prompts of new requests, per step
    fit = min(by_memory, by_budget, MAX_SEQS)
    limit = "memory" if fit == by_memory else "budget" if fit == by_budget else "cap"
    tokens = fit + fit * P / O
    compute = 2 * tokens * LAYER_PARAMS / FLOPS
    memory = (WEIGHTS + fit * avg * PER_TOKEN + tokens * PER_TOKEN) / BANDWIDTH
    step = max(compute, memory)
    bound = "compute" if compute > memory else "memory"
    print(f"{name:12}: {fit:4} at once ({limit}), step {fmt(step)} ({bound}), "
          f"{fit / step:,.0f} answer tokens/s, GPU time per request {fmt(step * O / fit)}")
