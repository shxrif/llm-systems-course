# A quantized Qwen3-8B on a MacBook Pro with an M1 Pro (lesson 5.37): file sizes, the decode floor, bits per weight,
# the prediction from one measured row, and the cache. Standard library only.
# Nothing here was run on a Mac. The file sizes are the Hub's listing; the rest is arithmetic.
params = 8190735360                 # Qwen3-8B, the Hub's parameter count
bw = 200e9                          # M1 Pro memory bandwidth, bytes per second (Apple's spec page)
h100_bw = 3.35e12                   # H100 SXM memory bandwidth, bytes per second
gib = 2**30
ram = 16 * gib                      # the 16 GB read as GiB (assumption)
kv_tok = 2 * 8 * 128 * 36 * 2       # BF16 K and V of one token: 2 x kv heads x head dim x layers x 2 bytes
files = {                           # name: bytes
    'BF16': 16381516776, 'Q8_0': 8709518112, 'Q6_K': 6725899040, 'Q5_K_M': 5851112224,
    'Q4_K_M': 5027783488, 'MLX 8-bit': 8703048996, 'MLX 4-bit': 4607835174,
}

print(f"H100: BF16 {files['BF16']:,} bytes / {h100_bw:,.0f} bytes/s = {files['BF16'] / h100_bw * 1000:.2f} ms")
for name, b in files.items():       # floor = bytes of weights / bandwidth: every stored byte is read once per token
    print(f"{name}: {b:,} bytes = {b / gib:.2f} GiB, {b * 8 / params:.3f} bits per weight, floor {b / bw * 1000:.1f} ms, {bw / b:.1f} tokens/s, {(ram - b) / gib:.2f} GiB left of 16")

half = 2                            # ggml_half, two bytes; block layouts from ggml-common.h
qk4, qk8, qk, kscale = 32, 32, 256, 12
blocks = {
    'Q4_0': (half + qk4 // 2, qk4), 'Q8_0': (half + qk8, qk8), 'Q4_K': (2 * half + kscale + qk // 2, qk),
    'Q5_K': (2 * half + kscale + qk // 2 + qk // 8, qk), 'Q6_K': (half + qk // 16 + 3 * qk // 4, qk),
}
for name, (b, n) in blocks.items():
    print(f"{name}: {b} bytes per {n} weights = {b * 8 / n:.4f} bits per weight")

rows = {'F16': (12.55, 12.75), 'Q8_0': (6.67, 21.95), 'Q4_0': (3.56, 35.52)}   # llama.cpp discussion 4167: Llama-2-7B on an M1 Pro, build 8e672ef: (GiB, tokens/s)
frac = {}
for name, (size, tg) in rows.items():
    bound = bw / (size * gib)
    frac[name] = tg / bound
    print(f"{name} ({size} GiB): measured {tg} tokens/s, floor {bound:.1f}, {frac[name]:.1%} of the floor")

q4, q8 = files['Q4_K_M'], files['Q8_0']
lo, hi = min(frac['Q8_0'], frac['Q4_0']), max(frac['Q8_0'], frac['Q4_0'])
print(f"prediction, not a measurement: Q4_K_M {bw / q4 * lo:.1f} to {bw / q4 * hi:.1f} tokens/s (floor {bw / q4:.1f}); Q8_0 {bw / q8 * frac['Q8_0']:.1f} (floor {bw / q8:.1f})")

for n in (850, 4096, 8192, 32768):  # BF16 cache read on top of the Q4_K_M file, one request
    ms = (q4 + n * kv_tok) / bw * 1000
    print(f"context {n:,}: BF16 cache {n * kv_tok / gib:.2f} GiB, floor with Q4_K_M {ms:.1f} ms (+{ms / (q4 / bw * 1000) - 1:.0%})")

small = 1503300328                  # Qwen3-0.6B BF16 file, the model for the by-hand step
print(f"Qwen3-0.6B BF16: {small:,} bytes = {small / gib:.2f} GiB, floor {small / bw * 1000:.1f} ms, {bw / small:.1f} tokens/s")
