# Bytes for training (lesson 3.3): bytes per parameter for five training recipes, what they cost for Qwen3-8B on one H100 SXM,
# and a toy showing why a BF16 weight needs an FP32 copy. Standard library only; no PyTorch is run here.
import math, struct
weight_bytes, bytes_per = 16381470720, 2
card_gb = 80
bf16_b, fp32_b = 2, 4
recipes = [
    ('FP32, plain SGD', [fp32_b, fp32_b]),
    ('FP32, Adam', [fp32_b, fp32_b, fp32_b, fp32_b]),
    ('BF16 + FP32 copy, Adam', [bf16_b, bf16_b, fp32_b, fp32_b, fp32_b]),
    ('same, FP32 gradient sum', [bf16_b, bf16_b, fp32_b, fp32_b, fp32_b, fp32_b]),
    ('all BF16, Adam', [bf16_b, bf16_b, bf16_b, bf16_b]),
]
gpt_psi = 1.5
seed, steps, scale, start = 7, 1000, 0.01, 1

params = weight_bytes // bytes_per
card = card_gb * 1e9
print(f"Qwen3-8B: {params:,} parameters, {weight_bytes / 1e9:.1f} GB of BF16 weights")
tot = {}
for name, parts in recipes:
    bpp = sum(parts); tot[name] = (bpp, params * bpp)
    print(f"{name}: {' + '.join(map(str, parts))} = {bpp} bytes per parameter = {params * bpp / 1e9:.1f} GB")
zb, zt = tot['BF16 + FP32 copy, Adam']; ab, at = tot['all BF16, Adam']
print(f"on one H100 SXM with {card_gb} GB: the {zb}-byte recipe needs {zt / card:.2f} times the memory; {math.ceil(zt / card)} cards for the state alone; leftover with all-BF16: {(card - at) / 1e9:.1f} GB")
print(f"largest model that fits: {card / zb / 1e9:.1f} billion parameters at {zb} bytes, {card / ab / 1e9:.1f} billion at {ab} bytes")
print(f"ZeRO's GPT-2 example: {gpt_psi} billion parameters, weights {gpt_psi * bf16_b:.1f} GB, training state {gpt_psi * zb:.1f} GB")

# The serving bill beside the training bill, then the first question after "out of memory": does the state fit?
chats, tokens, kv_per_token = 32, 850, 2 * 36 * 8 * 128 * 2      # Qwen3-8B: key and value, layers, KV heads, head size, BF16 (lesson 3.2)
cache = chats * tokens * kv_per_token
print(f"serving {chats} chats of {tokens} tokens: weights {weight_bytes / 1e9:.1f} GB + cache {cache / 1e9:.1f} GB = {(weight_bytes + cache) / 1e9:.1f} GB; training state: {zt / 1e9:.1f} GB")
def fits(state): return 'yes' if state < card else 'nothing left' if state == card else 'no'
sizes = [(f"{b} billion", b * 1e9) for b in (1, 3, 5, 7)] + [('Qwen3-8B', params)]
print(f"state against {card_gb} GB: " + '; '.join(f"{n} {p * zb / 1e9:.1f} GB, {fits(p * zb)}" for n, p in sizes))
small = [bf16_b, bf16_b, fp32_b, 1, 1]                           # m and v in one byte each
print(f"with one-byte m and v: {' + '.join(map(str, small))} = {sum(small)} bytes, Qwen3-8B {params * sum(small) / 1e9:.1f} GB")

def f32(x): return struct.unpack('<f', struct.pack('<f', x))[0]
def bf16(x):
    b = struct.unpack('<I', struct.pack('<f', x))[0]
    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFFFFFF
    return struct.unpack('<f', struct.pack('<I', b & 0xFFFF0000))[0]

x, w16, w32, exact, moved, max_u = seed, bf16(start), f32(start), start, 0, 0
for _ in range(steps):
    x = x * 48271 % 2147483647                # Park-Miller
    u = scale * (x / 2147483647)
    max_u = max(max_u, u)
    n16 = bf16(w16 + u)
    if n16 != w16: moved += 1
    w16 = n16; w32 = f32(w32 + u); exact += u
print(f"demo: {steps} small updates: FP32 copy ends at {w32:.4f}, BF16 only at {w16:.4f}, exact sum {exact:.4f}; the BF16 weight moved in {moved} of {steps} steps")
ulp = 2.0 ** (math.floor(math.log2(w16)) - 7)       # gap between neighbouring BF16 numbers (seven stored fraction bits)
print(f"at the end the gap between BF16 neighbours is {ulp:.6f}, half of it {ulp / 2:.6f}, the biggest update {max_u:.4f}")
