# Lesson 5.22: the knob board in Python. Qwen3-8B (BF16 weights) on one H100 SXM, vLLM v0.34.0's defaults.
# Floors only (lesson 5.2): a step takes the longer of its maths at peak and its reading at full bandwidth.
GPU_BYTES = 81559 * 2**20            # nvidia-smi's 81,559 MiB (lesson 5.7)
WEIGHTS = 16381470720                # Qwen3-8B weights, bytes (its safetensors index)
LAYERS, KV_HEADS, HEAD_DIM = 36, 8, 128
LAYER_PARAMS = WEIGHTS / 2 - 2 * 151936 * 4096   # parameters the maths touches per token: both vocabulary tables left out (lesson 5.12)
PEAK = 989.5e12                      # H100 SXM dense BF16 FLOP/s (lesson 5.12)
BANDWIDTH = 3.35e12                  # bytes/s
BLOCK = 64                           # vLLM v0.34.0 default block size, tokens

DEFAULTS = dict(util=1.0, kv_bytes=2, max_seqs=1024, budget=8192, max_model_len=40960)
SHAPES = {"chat": (1020, 129), "code completion": (1500, 13), "long context": (8590, 182), "reasoning": (1020, 25000)}


def per_token(kv_bytes):
    return 2 * KV_HEADS * HEAD_DIM * kv_bytes * LAYERS          # K and V, every layer


def cache_blocks(util, kv_bytes):
    # usable blocks: vLLM keeps one block back for good (the null block)
    return max(0, int((util * GPU_BYTES - WEIGHTS) // (BLOCK * per_token(kv_bytes))) - 1)


def blocks_for(tokens):
    return -(-tokens // BLOCK)


def step_floor(tokens, read_bytes):
    maths = 2 * LAYER_PARAMS * tokens / PEAK
    reading = (WEIGHTS + read_bytes) / BANDWIDTH
    return max(maths, reading), "maths" if maths > reading else "reading"


def knob_state(P, O, util, kv_bytes, max_seqs, budget, max_model_len):
    per = per_token(kv_bytes)
    blocks = cache_blocks(util, kv_bytes)
    need = blocks_for(max_model_len) * BLOCK * per                # one full-length request must fit at startup
    if budget < max_seqs:
        return "refused: the budget is below the request cap"
    if need > util * GPU_BYTES - WEIGHTS - BLOCK * per:             # the check plans without the null block
        return f"refused: one {max_model_len}-token request needs {need / 2**30:.2f} GiB"
    avg = P + O / 2
    held = sum(blocks_for(P + k) for k in range(1, O + 1)) / O   # blocks held on average over its O steps
    limits = {"cache": int(blocks // held), "budget": int(budget // (1 + P / O)), "cap": max_seqs}
    run = min(limits.values())
    set_by = min(limits, key=limits.get)
    tokens = run + run * P / O                                    # each step: one answer token each, plus prompt pieces
    step, bound = step_floor(tokens, run * avg * per + tokens * per)
    paused = run > blocks // blocks_for(P + O)
    return f"{run} run, set by the {set_by}; step {step * 1000:.1f} ms ({bound}); {run / step:,.0f} tokens/s" + ("; preemptions likely" if paused else "")


for name, (P, O) in SHAPES.items():
    print(f"{name}: {knob_state(P, O, **DEFAULTS)}")
print("long context, FP8 cache:", knob_state(8590, 182, **{**DEFAULTS, "kv_bytes": 1}))
print("reasoning, FP8 cache:", knob_state(1020, 25000, **{**DEFAULTS, "kv_bytes": 1}))
print("a quarter of the GPU:", knob_state(1020, 129, **{**DEFAULTS, "util": 0.25}))
print("budget 512:", knob_state(1020, 129, **{**DEFAULTS, "budget": 512}))
