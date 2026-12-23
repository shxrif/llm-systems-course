# MFU (lesson 3.10): count the FLOPs of one Qwen3-8B training token, divide by the H100 SXM's dense BF16 peak, replay published
# runs, and time a toy training log three ways. Standard library only; no GPU is used, nothing here is measured.
hidden, inter, heads, kv, hd, layers, vocab = 4096, 12288, 32, 8, 128, 36, 151936       # Qwen3-8B config.json
attn_mats = hidden * heads * hd + 2 * hidden * kv * hd + heads * hd * hidden           # q, k, v, o
layer_mats = attn_mats + 3 * hidden * inter                                            # plus gate, up, down
norms = layers * (2 * hidden + 2 * hd) + hidden
emb = vocab * hidden
n_all = layers * layer_mats + norms + 2 * emb                                          # every parameter
n_mm = layers * layer_mats + emb                                                       # parameters that do matrix multiplies
print(f"Qwen3-8B: {n_all:,} parameters in all; {n_mm:,} do matrix multiplies (layers plus the output matrix)")

seq = 4096                                                                             # our assumed training length
six = 6 * n_mm                                                                         # 2 FLOPs forward + 4 backward per parameter per token
attn = 12 * layers * heads * hd * seq                                                  # PaLM Appendix B: 12 L H Q T
total = six + attn
print(f"6N = {six:,} FLOPs per token; attention at {seq} tokens adds {attn:,} ({attn / total * 100:.1f}% of the total {total:,})")

sparse_tf, sparse_factor = 1979, 2                                                     # H100 page, "with sparsity"
peak_tf = sparse_tf / sparse_factor
peak = peak_tf * 1e12
print(f"H100 SXM dense BF16 peak: {sparse_tf} / {sparse_factor} = {peak_tf} TFLOP/s; at 100% that is {round(peak / total):,} tokens per second per GPU")
budget = 1e12                                                                          # assumed token budget
for m in (0.2, 0.3, 0.4, 0.5):
    tok_s = m * peak / total
    hours = budget / tok_s / 3600
    print(f"MFU {m * 100:.0f}%: {round(tok_s):,} tokens per second per GPU, {round(hours):,} GPU-hours for {budget / 1e12:g} trillion tokens")

def mfu(tok_s, flops, gpus, p): return tok_s * flops / (gpus * p)
mt = mfu(65.43e3, 6 * 530e9, 2240, 312e12)
print(f"MT-NLG: {mt * 100:.2f}% (paper prints 29.7%)")
palm_no = mfu(238.3e3, 6 * 540e9, 6144, 275e12)
palm_at = mfu(238.3e3, 6 * 540.35e9 + 12 * 118 * 48 * 256 * 2048, 6144, 275e12)
print(f"PaLM 540B: {palm_no * 100:.2f}% without attention, {palm_at * 100:.2f}% with it (paper prints 45.7% and 46.2%)")
for gpus, tf, shown in ((8192, 430, 43), (16384, 400, 41), (16384, 380, 38)):
    print(f"Llama 3 405B, {gpus:,} GPUs: {tf} TFLOP/s per GPU = {tf / peak_tf * 100:.1f}% of the dense peak (table prints {shown}%)")

# A toy training log: 8 GPUs, a run that truly gives 40% MFU, 3 slow warm-up steps, a 30 s save every 25 steps.
gpus, tokens, steps, warm, slow, save_every, save_s, jitter, careful = 8, 1048576, 100, 3, 2.5, 25, 30, 0.1, 0.4
base = tokens * total / (careful * gpus * peak)
x, t = 7, []
for i in range(1, steps + 1):
    x = x * 48271 % 2147483647                                                         # Park-Miller
    s = base * (1 + jitter * (x / 2147483647 - 0.5))
    if i <= warm: s *= slow
    if i % save_every == 0: s += save_s
    t.append(s)
def run_mfu(n, secs): return n * tokens * total / (secs * gpus * peak)
rest = t[warm:]
median = sorted(rest)[len(rest) // 2]
print(f"toy log, {steps} steps, true MFU {careful * 100:.0f}%: all steps {run_mfu(len(t), sum(t)) * 100:.1f}%, after {warm} warm-up steps {run_mfu(len(rest), sum(rest)) * 100:.1f}%, median step {run_mfu(1, median) * 100:.1f}%")

# The same measured speed under five counting rules.
hw = (2 + 4 + 2) / (2 + 4)
rules = [('careful count', careful), ('sparse peak', careful / sparse_factor), ('recompute counted', careful * hw),
         ('all parameters', careful * (6 * n_all + attn) / total), ('no attention', careful * six / total)]
for name, v in rules: print(f"rule {name}: {v * 100:.1f}%")

# Serving one chat: the same idea with bytes. Each new token reads every weight once plus the chat's cache (and writes its own entry).
ctx, bw, ms = 850, 3.35e12, 8                                                          # the 8 ms per token is made up
read = 2 * n_all + (ctx + 1) * 2 * layers * kv * hd * 2                                # bytes: BF16 weights, keys and values
work = 2 * n_mm + 4 * layers * heads * hd * ctx                                        # forward pass only
floor = read / bw
def use(t): return read / t / bw * 100, work / t / peak * 100
(mbu1, mfu1), (mbu2, mfu2) = use(ms / 1e3), use(floor)
print(f"one chat of {ctx} tokens: {read / 1e9:.2f} GB and {work:,} FLOPs per new token")
print(f"at {ms} ms per token: MBU {mbu1:.1f}%, MFU {mfu1:.2f}%; at the {floor * 1e3:.2f} ms floor: MBU {mbu2:.0f}%, MFU {mfu2:.2f}%")
