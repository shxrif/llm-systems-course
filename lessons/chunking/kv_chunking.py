# Lesson 5.12: reading a long prompt whole or in pieces, while other chats keep decoding.
# Step FLOORS on one H100 SXM: a step can't beat its math at peak speed (2 x tokens x layer parameters operations
# at 989.5 dense BF16 teraFLOPS) or its memory reads at peak bandwidth (3.35 TB/s). Real steps are slower.
import math

params = 16_381_470_720 / 2 - 2 * 151_936 * 4_096  # Qwen3-8B: all parameters minus the token embedding
                                          # and the output layer (vocab x hidden each, not shared)
weights = 16_381_470_720                  # bytes
per_token = 2 * 8 * 128 * 2 * 36          # K and V bytes per token (lesson 5.7)
flops, bandwidth = 1979e12 / 2, 3.35e12   # dense BF16 (NVIDIA lists 1,979 with sparsity, which doubles it)
R, L, P = 32, 8_192, 32_768               # 32 chats of 8,192 tokens; a 32,768-token prompt arrives
vocab = 151_936                           # Qwen3-8B vocabulary


def floor(tokens, kv_read, kv_write=0):
    return max(2 * tokens * params / flops, (weights + kv_read + kv_write) / bandwidth)


def read_prompt(budget):
    room = P if budget is None else budget - R
    done, steps, reread = 0, [], 0
    while done < P:
        chunk = min(room, P - done)
        steps.append(floor(R + chunk, (R * L + done) * per_token, chunk * per_token))
        reread += done * per_token          # attention reads the earlier pieces' K and V again
        done += chunk
    return steps, reread


decode = floor(R, R * L * per_token)
print(f"plain decode step : {decode * 1e3:.1f} ms")
for budget in (None, 2048, 8192):
    steps, reread = read_prompt(budget)
    name = "whole prompt" if budget is None else f"budget {budget:,}"
    print(f"{name:13}: {len(steps)} steps, longest gap {max(steps) * 1e3:.1f} ms, first token {sum(steps) * 1e3:.1f} ms, re-read {reread / 1e9:.2f} GB")

print(f"logits, one row   : {vocab * 4:,} bytes (FP32)")
print(f"logits, {R + 1} rows  : {(R + 1) * vocab * 4 / 1e6:.1f} MB; all 8,192 rows: {8192 * vocab * 4 / 1e9:.2f} GB")
