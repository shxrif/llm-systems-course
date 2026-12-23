# GPU links (lesson 4.1): how long Qwen3-8B's bytes take over each wire, bandwidth only (a lower bound, no start-up delay). Standard library only.
weights = 16381470720                  # Qwen3-8B BF16 weights, from its safetensors index
hidden, layers, bf16 = 4096, 36, 2     # Qwen3-8B config: hidden size, layers; BF16 = 2 bytes
GBS = {"memory": 3350, "NVLink": 900 / 2, "PCIe": 64, "InfiniBand": 400 / 8}   # GB/s one way: H100 memory, NVLink total / 2, PCIe each way, 400 gigabits / 8
wires = ["NVLink", "PCIe", "InfiniBand"]
read = weights / (GBS["memory"] * 1e9)
print(f"weights {weights:,} bytes: " + ", ".join(f"{n} {weights / (g * 1e9) * 1000:.2f} ms" for n, g in GBS.items()))

for tokens in (32, 2048):              # a decode batch, and a prefill chunk
    size = tokens * hidden * bf16
    for n in wires:
        t = size / (GBS[n] * 1e9)
        print(f"{tokens} tokens ({size:,} bytes), {n}: one copy {t * 1e6:.2f} us, {layers} copies {t * layers * 1000:.3f} ms, {t * layers / read * 100:.1f}% of the weight read")

slow, thin, rack = 100 / 8, 400 / 8 / 7, 1800 / 2      # GB/s one way: a 100 gigabit card, a 1:7 switch layer, NVLink in a 72-GPU rack
print(f"100 gigabit card: weights {weights / (slow * 1e9) * 1000:.0f} ms; across a 1:7 layer: {thin:.1f} GB/s per GPU")
chunk = 2048 * hidden * bf16
print(f"{layers} chunk messages: InfiniBand {chunk / (GBS['InfiniBand'] * 1e9) * layers * 1000:.2f} ms, NVLink in a 72-GPU rack {chunk / (rack * 1e9) * layers * 1000:.2f} ms")

x, total, steps = 7, 0, 1000           # Park-Miller random numbers, the same as the page's
for _ in range(steps):
    x = x * 48271 % 2147483647
    total += (x % 64 + 1) * hidden * bf16
mean = total / steps
print(f"{steps:,} random steps of 1 to 64 tokens: mean message {mean:,.0f} bytes")
for n in wires:
    t = mean / (GBS[n] * 1e9)
    print(f"  {n}: one copy {t * 1e6:.2f} us, {layers} copies {t * layers * 1000:.3f} ms, {t * layers / read * 100:.1f}% of the weight read")
