# Lesson 5.10: attention for one new token, three ways, then vLLM's rule for splitting a chat.
# Part 1: the toy chat: 12 tokens in 3 blocks of 4, at pool blocks 5, 1 and 6. The scores are given
# (in a real head each is q.k / sqrt(128)). Each value is the token's position, 1 to 12, so the output
# is the average position, weighted by attention.
# Part 2: vLLM's rule (v0.6.0) for Qwen3-8B (32 query heads) on one H100 SXM (132 SMs).
import math

scores = [2, 1, 3, 1, 4, 2, 1, 3, 1, 2, 0, 3]
values = list(range(1, len(scores) + 1))
BLOCK = 4
table = [5, 1, 6]


def blocks():
    for k, b in enumerate(table):
        yield b, scores[k * BLOCK:(k + 1) * BLOCK], values[k * BLOCK:(k + 1) * BLOCK]


# 1. Keep every score, then softmax (vLLM's original kernel): max, then e^(s - max), then sum, then divide.
m = max(scores)
e = [math.exp(s - m) for s in scores]
print(f"keep every score : max {m}, sum {sum(e):.3f}, output {sum(w * v for w, v in zip(e, values)) / sum(e):.4f}")

# 2. Online softmax: one block at a time, with a running max m, sum l and weighted sum o.
m, l, o = -math.inf, 0.0, 0.0
for b, s, v in blocks():
    new_m = max(m, max(s))
    factor = math.exp(m - new_m)               # 0 for the first block: there is nothing to rescale yet
    l = l * factor + sum(math.exp(x - new_m) for x in s)
    o = o * factor + sum(math.exp(x - new_m) * y for x, y in zip(s, v))
    m = new_m
    print(f"online, block {b}  : max {m}, factor {factor:.3f}, sum {l:.3f}, weighted sum {o:.3f}")
print(f"online output    : {o / l:.4f}")

# 3. Split into pieces (one per block here), each with its own max, sum and output; then combine.
parts = []
for b, s, v in blocks():
    pm = max(s)
    pe = [math.exp(x - pm) for x in s]
    out = sum(w * y for w, y in zip(pe, v)) / sum(pe)
    parts.append((pm, sum(pe), out))
    print(f"piece, block {b}   : max {pm}, sum {sum(pe):.3f}, output {out:.4f}")
M = max(pm for pm, _, _ in parts)
weights = [pl * math.exp(pm - M) for pm, pl, _ in parts]   # each piece's sum, rescaled to the overall max
print(f"combined output  : {sum(out * w for (_, _, out), w in zip(parts, weights)) / sum(weights):.4f}")

# Part 2: vLLM's rule. No split (V1) only if the chat is at most 8,192 tokens and either one piece of
# 512 tokens covers it or chats x query heads is above 512. Otherwise split (V2).
HEADS, SMS, PIECE = 32, 132, 512


def kernel(chats, tokens):
    pieces = math.ceil(tokens / PIECE)
    whole = tokens <= 8192 and (pieces == 1 or chats * HEADS > 512)
    return ("no split" if whole else f"split into {pieces} pieces"), chats * HEADS * (1 if whole else pieces)


for chats, tokens in [(1, 8192), (57, 8192), (1, 16384)]:
    how, thread_blocks = kernel(chats, tokens)
    print(f"{chats} chat{'s' if chats > 1 else ''} of {tokens:,} tokens: {how}, {thread_blocks:,} thread blocks for {SMS} SMs")

# Inside a block: reads are 16 bytes; BF16 values are 2 bytes; blocks hold 16 tokens; 2 threads per token.
x = 16 // 2
print(f"one 16-byte read : {x} values; a warp reads {16 * 16} bytes in a row ({16 * 16 // 32} transactions of 32 bytes)")
