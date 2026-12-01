# Setting the learning rate at scale (lesson 7.7): the width rule, the tuning cost, the batch rules and the fitted law. Standard library only.
# Arithmetic on published numbers, not a training run: no GPU was used.
import math

# --- the running example: a small proxy and a big target (shapes from their config files) ---
PROXY_W, TARGET_W, PROXY_F, TARGET_F = 1024, 4096, 3072, 12288
BASE_LR = 0.001      # made up: the best hidden-matrix rate a sweep on the proxy found
BATCH_UP = 4         # made up: the batch size is multiplied by this

print(f"widths: proxy {PROXY_W}, target {TARGET_W}, ratio {TARGET_W // PROXY_W}; ffn ratio {TARGET_F // PROXY_F}")
for w in (PROXY_W, PROXY_W * 2, TARGET_W):
    print(f"width {w}: hidden {BASE_LR * (PROXY_W / w)}, input/output/bias {BASE_LR}")   # muP with Adam: hidden matrices go as 1 / width

# --- tuning cost of the GPT-3 6.7B experiment (Yang et al.): proxy 40M, target 6.7B ---
s, S, t1, n1, t2, n2, T = 40e6, 6.7e9, 4e9, 350, 16e9, 117, 300e9
print(f"tuning cost: {n1 + n2} runs, {s * (t1 * n1 + t2 * n2) / (S * T) * 100:.1f}% of pretraining (paper: about 7%)")

# --- batch size rules ---
print(f"batch x{BATCH_UP}: linear {BASE_LR * BATCH_UP}, square root {BASE_LR * math.sqrt(BATCH_UP)}")

# --- DeepSeek LLM: fitted best learning rate and batch size against compute C = M * D ---
for name, layers, width, ctx, seq_batch, lr_pub, tokens in (("DeepSeek LLM 7B", 30, 4096, 4096, 2304, 0.00042, 2e12), ("DeepSeek LLM 67B", 95, 8192, 4096, 4608, 0.00032, 2e12)):
    m = 72 * layers * width * width + 12 * layers * width * ctx      # non-embedding FLOPs per token
    c = m * tokens
    lr_fit, b_fit, b_pub = 0.3118 * c ** -0.1250, 0.2920 * c ** 0.3271, seq_batch * ctx
    print(f"{name}: C {c / 1e21:.1f} zettaFLOPs; learning rate fitted {lr_fit:.6f} published {lr_pub:.6f} ({(lr_fit / lr_pub - 1) * 100:.1f}% off); "
          f"batch fitted {b_fit / 1e6:.1f}M tokens published {b_pub / 1e6:.1f}M ({(b_fit / b_pub - 1) * 100:.1f}% off)")
print(f"10x compute: learning rate x{10 ** -0.1250:.3f}, batch x{10 ** 0.3271:.2f}")
