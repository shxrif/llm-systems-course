# Choosing a precision for Qwen3-8B on one H100 (lesson 5.34): file sizes, floors, cache room, the batch where the math
# starts to limit, the size of a paired test, and a seeded paired-test demo. Standard library only.
# Nothing here is measured on a GPU. The file sizes are the Hub's listing; the rest is arithmetic.
from math import sqrt

files = {
    'BF16': [3996250744, 3993160032, 3959604768, 3187841392, 1244659840],
    'FP8 block': [4953240624, 4483388160],
    'AWQ': [4853922024, 1244659840],
    'GPTQ': [3977460544, 2126456480],
    'NVFP4': [4987207472, 1409856952],
    'MXFP4': [4936386960, 1244659840],
}
params = 8190735360                 # Qwen3-8B, the Hub's parameter count
embed = 2 * 151936 * 4096           # embedding and output layer: a lookup, and a matrix run on few rows
bw = 3.35e12                        # H100 SXM memory bandwidth, bytes per second
peak_bf16 = 1979e12 / 2             # BF16 tensor cores, the page's number "with sparsity" halved
peak_fp8 = 3958e12 / 2              # FP8 tensor cores, the same rule
kv_tok = 2 * 8 * 128 * 36 * 2       # BF16 K and V of one token: 2 x kv heads x head dim x layers x 2 bytes
ctx = 850                           # lesson 5.25's chat: a 600-token prompt and half of a 500-token answer
card = 80 * 10**9                   # the product page's 80 GB
longest = 40960                     # Qwen3-8B's longest context

table = 151936 * 4096 * 2           # the embedding table alone, in BF16 bytes

def floor(w, reqs=1):               # seconds: read the weights and every request's cache; the math is the other limit
    memory = (w + reqs * (ctx + 1) * kv_tok) / bw
    math = 2 * reqs * (params - embed) / peak_bf16
    return max(memory, math)

def math_floor(reqs):               # seconds: the math alone, linear layers only, at the BF16 rate
    return 2 * reqs * (params - embed) / peak_bf16

size = {k: sum(v) for k, v in files.items()}
print(f"one chat at context {ctx}: floor by our model = (file bytes + cache bytes read) / bandwidth")
for k, b in size.items():
    print(f"{k}: {b:,} bytes, floor {floor(b) * 1000:.2f} ms, {floor(params * 2) / floor(b):.2f}x")

no_table = ', '.join(f"{k} {floor(size[k] - table) * 1000:.2f} ms" for k in ('BF16', 'FP8 block', 'AWQ'))
print(f"without the embedding table: {no_table}")

for util in (0.92, 1.0):
    base = util * card - size['BF16']
    for k in ('BF16', 'FP8 block', 'AWQ'):
        pool = util * card - size[k]
        print(f"at {util:.2f}: {k}: pool {pool / 1e9:.2f} GB, {pool / (ctx * kv_tok):.1f} requests of {ctx} tokens, {pool / (longest * kv_tok):.1f} of {longest:,} tokens, x{pool / base:.3f}")

w58 = 58 * 10**9                    # a made-up model whose BF16 weights fill most of the card; its file is a quarter the size
p0 = 0.92 * card - w58
p1 = p0 + w58 * (1 - 1 / 4)
print(f"made-up model, BF16 weights {w58 / 1e9:.2f} GB, file a quarter the size: pool {p0 / 1e9:.2f} GB to {p1 / 1e9:.2f} GB, x{p1 / p0:.2f}")

full = int((0.92 * card - size['BF16']) / (ctx * kv_tok))
for reqs in (1, 32, 128, full):
    cells = ', '.join(f"{k} {floor(size[k], reqs) * 1000:.2f} ms" for k in ('BF16', 'FP8 block', 'AWQ'))
    print(f"{reqs} requests: {cells}; AWQ {floor(size['BF16'], reqs) / floor(size['AWQ'], reqs):.2f}x")
print(f"math floor, BF16, {full} requests: {math_floor(full) * 1000:.2f} ms")

def crossover(bits, rate):          # batch where reading the weights and doing the math take equally long
    return bits / 8 * rate / (2 * bw)
print(f"crossover batch: BF16 {crossover(16, peak_bf16):.1f}, FP8 W8A8 {crossover(8 + 16 / (128 * 128), peak_fp8):.1f}, W4A16 {crossover(4 + (16 + 4) / 128, peak_bf16):.1f}")
print(f"FP8 W8A8 passes W4A16 where BF16 math time equals FP8 read time: batch {crossover(8 + 16 / (128 * 128), peak_bf16):.1f}")

z = 1.96
def need(d, margin):
    return round(z * z * d / (margin * margin))
for d in (0.02, 0.05, 0.10, 0.20):
    print(f"d {d:.2f}: {need(d, 0.01):,} prompts for +-1 point")
print(f"d {0.035 + 0.025:.2f}: {need(0.035 + 0.025, 0.005):,} prompts for +-0.5 point")
print(f"unpaired, accuracy 0.75: {round(2 * z * z * 0.75 * 0.25 / 0.0001):,} prompts per model; +-3 points at d 0.10: {need(0.10, 0.03):,}")
acc, n = 0.768, 250                 # the vLLM FP8 page's own lm_eval example
se = sqrt(acc * (1 - acc) / (n - 1))
print(f"{n} prompts at accuracy {acc}: standard error {se:.4f} ({se * 100:.1f} points); a {z}-standard-error interval is +-{z * se * 100:.1f} points")

bf16_avg = 75.8                     # Qwen3-8B reasoning average in BF16 (Quantization Hurts Reasoning?, Table 5)
for name, avg in (('AWQ 4-bit', 74.5), ('GPTQ 4-bit', 74.3), ('AWQ 3-bit', 62.8), ('GPTQ 3-bit', 61.3)):
    print(f"{name}: {avg} of {bf16_avg} = {avg / bf16_avg * 100:.1f}% recovery")

# Paired replay of made-up prompts: right for both (0.70), only for BF16 (0.035), only for the quantized model (0.025).
def run(count, seed):
    x = seed
    def nxt():
        nonlocal x
        x = x * 48271 % 2147483647    # Park-Miller random numbers, the same as the page's
        return x / 2147483647
    for _ in range(10):
        nxt()
    b = c = 0
    for _ in range(count):
        u = nxt()
        if u < 0.70: continue
        if u < 0.70 + 0.035: c += 1
        elif u < 0.70 + 0.035 + 0.025: b += 1
    diff = (b - c) / count
    half = z * sqrt(((b + c) / count - diff * diff) / count) * 100
    print(f"{count} prompts, seed {seed}: quantized minus BF16 {diff * 100:+.2f} points, 95% interval +-{half:.2f}")
more = need(0.035 + 0.025, 0.01)    # prompts for +-1 point when the two models differ on 6% of prompts
for count in (250, more):
    for seed in (5340, 5341, 5342):
        run(count, seed)
