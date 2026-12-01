# Floors for Qwen3-8B on six chips, from each vendor's own numbers (lesson 3.1a). Standard library only.
import math
W = 16_381_470_720                   # Qwen3-8B BF16 weight bytes (safetensors index)
LLAMA_W = 16_060_522_496             # Llama 3.1 8B weight bytes (safetensors index)
print(f"Qwen3-8B BF16 weights: {W:,} bytes ({W / 1e9:.2f} GB)")

# name, memory bandwidth in bytes/s, dense BF16 FLOP/s (never the "with sparsity" figure)
hbm = [("H100 SXM", 3.35e12, 1979e12 / 2), ("MI355X", 8e12, 2.5e15), ("Trainium2", 2.9e12, 667e12)]
for name, bw, flops in hbm:
    print(f"{name}: floor {W / bw * 1000:.2f} ms, {bw / W:,.0f} tokens/s, ridge {flops / bw:.1f} chats per step")

sram, lpu_bw = 500e6, 150e12         # one Groq 3 LPU: SRAM bytes, bytes/s
chips = math.ceil(W / sram)
print(f"Groq 3 LPU: {chips} chips for the weights; floor {W / lpu_bw * 1e6:.1f} us layer by layer, {W / (chips * lpu_bw) * 1e6:.1f} us all at once")

wse_sram, wse_bw, claim = 44e9, 21e15, 1800
print(f"WSE-3: weights fill {W / wse_sram * 100:.1f}% of 44 GB; floor {W / wse_bw * 1e6:.2f} us; claim of {claim:,} is {claim / (wse_bw / LLAMA_W) * 100:.2f}% of Llama 3.1 8B's {wse_bw / LLAMA_W:,.0f} tokens/s")

hbm_bw, ddr_bw, ddr = 1.8e12, 200e9, 1.5 * 2**40
print(f"SN40L: HBM {W / hbm_bw * 1000:.2f} ms, DDR {W / ddr_bw * 1000:.2f} ms ({hbm_bw / ddr_bw:.0f}x slower), {int(ddr // W)} copies fit in DDR")
