# Lesson 5.9: sharing a prompt between several answers (copy-on-write).
# Part 1: a toy pool of 16 blocks, 4 tokens each. A 10-token prompt is answered three ways (A, B, C),
# 6 tokens each; every step each answer writes one token. Our toy hands out the lowest free block.
# Part 2: the real numbers for Qwen3-8B on one H100 SXM 80GB (lessons 5.7 and 5.8). 1 GB = 10**9 bytes.
import math

BLOCK, POOL, PROMPT, ANSWER_TOKENS = 4, 16, 10, 6
answers = ["A", "B", "C"]


def run(steps):
    free = list(range(POOL))

    def take():
        free.sort()
        return free.pop(0)

    ref, fill, prompt_blocks = {}, {}, []
    for k in range(math.ceil(PROMPT / BLOCK)):
        b = take()
        prompt_blocks.append(b)
        fill[b], ref[b] = min(BLOCK, PROMPT - k * BLOCK), len(answers)
    st = {a: {"tokens": PROMPT, "table": list(prompt_blocks)} for a in answers}
    for _ in range(steps):
        for a in answers:
            s = st[a]
            if s["tokens"] >= PROMPT + ANSWER_TOKENS:
                continue
            last = s["table"][-1]
            if s["tokens"] % BLOCK == 0:            # last block full: take a new one
                last = take()
                s["table"].append(last)
                ref[last], fill[last] = 1, 0
            elif ref[last] > 1:                      # shared: copy it, then write into the copy
                b = take()
                fill[b], ref[b] = fill[last], 1
                ref[last] -= 1
                s["table"][-1] = b
                last = b
            fill[last] += 1
            s["tokens"] += 1
    return st, ref


for step in (0, 1, 6):
    st, ref = run(step)
    tables = "; ".join(f"{a} {st[a]['table']}" for a in answers)
    refs = " ".join(f"{b}:{ref[b]}" for b in sorted(ref) if ref[b] > 0)
    print(f"after step {step}: {tables} | refs {refs}")

# Part 2: the real numbers
per_token = 2 * 8 * 128 * 2 * 36              # Qwen3-8B in BF16: 147,456 bytes
room = 81_559 * 2**20 - 16_381_470_720         # H100 SXM 80GB (nvidia-smi) minus the weights
block = 16                                     # tokens per block (lesson 5.8)
pool = room // (block * per_token)
prompt, n, out = 8_010, 4, 500                 # the lesson's example request
apart = n * math.ceil((prompt + out) / block)
shared = prompt // block + n * math.ceil((prompt % block + out) / block)
print(f"blocks apart       : {apart:,}")
print(f"blocks shared      : {shared:,}")
print(f"saved              : {(apart - shared) / apart * 100:.1f}%")
print(f"requests that fit  : {pool // apart} -> {pool // shared}")
