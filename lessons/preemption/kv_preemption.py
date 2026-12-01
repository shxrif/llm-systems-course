# Lesson 5.13: when growing answers fill the KV cache. Qwen3-8B on one H100 SXM 80GB, blocks of 16 tokens.
# 57 chats of 8,192 tokens hold all but 121 blocks (lessons 5.8 and 5.11). Each chat writes one token per step.
import math

B, R, L, pool = 16, 57, 8_192, 29_305
per_token = 2 * 8 * 128 * 2 * 36                      # K and V bytes per token (lesson 5.7)
layer_params = 16_381_470_720 / 2 - 2 * 151_936 * 4_096  # lesson 5.12's floor model
flops, pcie = 1979e12 / 2, 64e9                       # dense BF16; PCIe Gen5, one direction (128 GB/s in total)
blocks = lambda n: math.ceil(n / B)

free = pool - R * blocks(L)
t, left = 0, free
while True:                                           # grow until the new blocks don't fit
    t += 1
    need = R * (blocks(L + t) - blocks(L + t - 1))
    if need > left:
        break
    left -= need
print(f"free blocks      : {free}")
print(f"short at step    : {t} (need {need}, have {left})")

victim = L + t - 1                                     # the latest arrival, paused at that step
freed = blocks(victim)
kv = victim * per_token
print(f"paused chat      : {victim:,} tokens, {freed} blocks freed")
print(f"recompute floor  : {2 * victim * layer_params / flops * 1e3:.1f} ms")
print(f"swap floor       : {2 * kv / pcie * 1e3:.1f} ms out and back ({kv / 1e9:.2f} GB each way)")
