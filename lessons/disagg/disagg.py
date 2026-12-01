# Splitting prefill and decode (lesson 5.41): the KV copy for Qwen3-32B, the stall of a long prompt, a toy with random prompts,
# DistServe's split, and the prefill all-reduce. Floors by our model, nothing measured. Standard library only.
import math
# Qwen3-32B (config.json) and the H100 (3.35 TB/s, 989 TFLOP/s dense BF16, NVLink 450 GB/s each way, NDR 50 GB/s)
layers, hidden, heads, kv_heads, head_dim = 64, 5120, 64, 8, 128
weight_bytes = 65524246528                        # safetensors index; two bytes per parameter
params = weight_bytes / 2
BW, PEAK, TP, CTX = 3.35e12, 989e12, 8, 850
links = [("NVLink", 450e9), ("InfiniBand NDR", 50e9), ("InfiniBand HDR", 25e9), ("25 Gbps link", 25e9 / 8)]

kv = layers * kv_heads * head_dim * 2 * 2         # K and V, BF16
def prefill_flops(n): return 2 * params * n + layers * 2 * n * n * heads * head_dim
def prefill_s(n, tp=TP): return prefill_flops(n) / (tp * PEAK)
step = weight_bytes / TP / BW
print(f"Qwen3-32B: {kv:,} bytes of KV per token; {CTX} tokens = {kv * CTX / 1e6:.1f} MB")
for name, bps in links:
    t = kv * CTX / TP / bps
    print(f"copy of {CTX} tokens over {name}: {t * 1000:.2f} ms ({t / prefill_s(CTX) * 100:.1f}% of the prefill floor)")
n = 8192
print(f"a {n}-token prompt: {prefill_s(n) * 1000:.1f} ms floor = {prefill_s(n) / step:.1f} decode steps of {step * 1000:.2f} ms")

# Toy: every step a new prompt arrives with chance 20 in 1000; the step then lasts as long as that prompt's floor.
x, steps, lens, target = 7, 20000, [512, 2048, 8192], 0.010      # Park-Miller random numbers, the same as the page's
gaps, arrivals = [], 0
for _ in range(steps):
    x = x * 48271 % 2147483647
    gap = step
    if x % 1000 < 20:
        arrivals += 1
        x = x * 48271 % 2147483647
        gap = max(prefill_s(lens[x % len(lens)]), step)
    gaps.append(gap)
srt = sorted(gaps)
total = sum(gaps)
print(f"toy: {steps:,} steps, {arrivals} prompts; usual step {step * 1000:.2f} ms, slowest in a hundred {srt[math.ceil(0.99 * steps) - 1] * 1000:.1f} ms, "
      f"worst {srt[-1] * 1000:.1f} ms, {sum(g > target for g in gaps)} steps over {target * 1000:.0f} ms; {steps / total:.1f} tokens/s mixed, {1 / step:.1f} split")

# DistServe's curves (OPT-13B, A100): requests per second per GPU
colo, pre, dec = 1.6, 5.6, 10
for p, d in [(1, 1), (2, 1), (3, 2), (7, 4)]:
    rate = min(p * pre, d * dec)
    print(f"{p} prefill : {d} decode = {rate:.1f} requests/s on {p + d} GPUs, {rate / (p + d):.2f} per GPU, {rate / (p + d) / colo:.2f}x mixed")
best = pre * dec / (pre + dec)
print(f"best balance {dec / pre:.2f} prefill GPUs per decode GPU: {best:.2f} per GPU, {best / colo:.2f}x mixed")

# Prefill with tensor parallel: two all-reduces per layer, ring floor, large messages, plus the latency sensitivity
def allreduce(n, tp, lat_us=0):
    S = n * hidden * 2
    count = 2 * layers
    bw = count * (S / 450e9) * 2 * (tp - 1) / tp
    return prefill_s(n, tp), bw, count * lat_us * 1e-6
for n, tp in [(4096, 4), (8192, 8)]:
    comp, bw, _ = allreduce(n, tp)
    print(f"{n} tokens on {tp} GPUs: compute {comp * 1000:.1f} ms, all-reduce {bw * 1000:.1f} ms ({bw / comp * 100:.0f}%), {prefill_s(n, 1) / (comp + bw):.2f}x one GPU; "
          + ", ".join(f"{allreduce(n, tp, u)[2] * 1000:.2f} ms at {u} us" for u in (10, 30, 60)))

# Same GPUs, mixed or split: the smaller pool sets the rate
p, d = 2, 1
print(f"goodput: {p + d} mixed GPUs {(p + d) * colo:.1f} requests/s; {p} prefill : {d} decode, pools {p * pre:.1f} and {d * dec:.1f}, split {min(p * pre, d * dec):.1f} requests/s")
