# Lesson 5.8: KV cache blocks.
# Part 1: a toy pool of 24 blocks, 16 tokens each. Chats A, B and C start together and each writes
# one token per step; D starts the step after B ends. Our toy hands out the lowest free block number.
# Part 2: the real numbers for Qwen3-8B on one H100 SXM 80GB (from lesson 5.7). 1 GB = 10**9 bytes.
import math

# Part 0: reserving in one piece. A strip of 24 slots; A, B and C reserve 8, 6 and 8 slots;
# B ends; D asks for 7. There are 8 free slots, but no single gap of 7.
strip = list("A" * 8 + "B" * 6 + "C" * 8 + "." * 2)
strip = ["." if x == "B" else x for x in strip]
gaps = [len(g) for g in "".join(strip).replace("A", " ").replace("C", " ").split() if g]
print(f"reserving in one piece: {''.join(strip)} free {strip.count('.')}, biggest gap {max(gaps)}, D needs 7: {'fits' if max(gaps) >= 7 else 'does not fit'}")

BLOCK = 16                                   # tokens per block (the PagedAttention paper's default)
POOL = 24                                    # blocks in the toy pool
chats = {"A": 70, "B": 40, "C": 55, "D": 30}   # tokens each chat ends with
after = {"D": "B"}                             # D starts after B is done


def run(steps):
    free = list(range(POOL))
    st = {c: {"tokens": 0, "table": [], "started": c not in after, "done": False, "ended": None} for c in chats}
    for t in range(1, steps + 1):
        for c in chats:
            s = st[c]
            if not s["started"] and st[after[c]]["done"] and st[after[c]]["ended"] < t:
                s["started"] = True
            if not s["started"] or s["done"]:
                continue
            if s["tokens"] % BLOCK == 0:          # last block full (or no block yet): take a new one
                free.sort()
                s["table"].append(free.pop(0))
            s["tokens"] += 1
        for c in chats:
            s = st[c]
            if s["started"] and not s["done"] and s["tokens"] == chats[c]:
                s["done"], s["ended"] = True, t
                free.extend(s["table"])           # all its blocks go back at once
    return st


for step in (36, 39, 52):
    st = run(step)
    rows = [f"{c} {st[c]['tokens']} tokens {st[c]['table']}" for c in chats if st[c]["started"] and not st[c]["done"]]
    print(f"after step {step}: " + "; ".join(rows))

# Part 2: the real numbers
per_token = 2 * 8 * 128 * 2 * 36             # Qwen3-8B in BF16: K and V, 8 KV heads of 128, 2 bytes, 36 layers
room = 81_559 * 2**20 - 16_381_470_720        # H100 SXM 80GB (nvidia-smi) minus the weights
block_bytes = BLOCK * per_token
pool = room // block_bytes
per_chat = math.ceil(8_192 / BLOCK)
print(f"one block           : {block_bytes:,} bytes")
print(f"blocks in the pool  : {pool:,}")
print(f"blocks per chat     : {per_chat} (8,192 tokens)")
print(f"chats that fit      : {pool // per_chat}")
print(f"most empty per chat : {BLOCK - 1} slots, {(BLOCK - 1) * per_token / 10**6:.1f} MB")
