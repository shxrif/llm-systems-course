# Quantization and scale (lesson 7.14): memory at each bit width, the damage index from the scaling paper's two fitted exponents, and a toy quantizer. Standard library only.
import math

def count(n):
    if n >= 1e12: return f"{n / 1e12:.2f}".rstrip('0').rstrip('.') + " trillion"
    if n >= 1e9: return f"{n / 1e9:.1f}".rstrip('0').rstrip('.') + " billion"
    return f"{n / 1e6:.0f} million"

FILE_BYTES = 16381470720                       # Qwen3-8B, total_size in its safetensors index (BF16, two bytes per parameter)
EMB = 151936 * 4096 * 2                        # vocabulary x hidden size, input and output embeddings (the config does not tie them)
G_D, G_N = 0.5068, 0.3439                      # the paper's fitted exponents of D and N (its table of constants)
SIZES = [30e6, 60e6, 110e6, 220e6]
TOKENS = [1.5e9, 3e9, 6e9, 13e9, 26e9]

total = FILE_BYTES / 2; ne = total - EMB
print(f"Qwen3-8B: {count(total)} parameters, {count(ne)} without the embeddings")
for b in (16, 8, 4):
    print(f"{b} bits: {total * b / 8 / 1e9:.1f} GB of weights; the 16-bit file's bytes would hold {count(total * 16 / b)} parameters")

damage = lambda n, d: d ** G_D / n ** G_N
base = damage(SIZES[-1], TOKENS[0])
for n in SIZES:
    print(f"{count(n)}: " + "  ".join(f"{damage(n, d) / base:.2f}" for d in TOKENS))
print(f"double the tokens: {2 ** G_D:.2f}x the damage; double the size: {2 ** -G_N:.2f}x")
for r in (20, 100, 400, 1000):
    print(f"{r} tokens per parameter ({count(r * ne)} tokens): damage index {(r / 20) ** G_D:.2f}")

# toy quantizer: seeded Park-Miller numbers, one scale per group of weights, round to nearest
x = 7
def nxt():
    global x
    x = x * 48271 % 2147483647
    return x / 2147483647
w = []
for _ in range(8192):
    s = 0.0
    for _ in range(12): s += nxt()
    w.append(s - 6)
rms = lambda a: math.sqrt(sum(v * v for v in a) / len(a))
prev = None; per = []
for bits in (8, 7, 6, 5, 4, 3, 2):
    qmax = 2 ** (bits - 1) - 1; err = []
    for g in range(0, len(w), 128):
        part = w[g:g + 128]; scale = max(abs(v) for v in part) / qmax
        for v in part:
            q = max(-qmax, min(qmax, math.floor(v / scale + 0.5))); err.append(q * scale - v)
    rel = rms(err) / rms(w)
    step = "" if prev is None else f", {rel / prev:.2f}x the error of one more bit"
    if prev is not None: per.append(rel / prev)
    print(f"{bits} bits: {2 * qmax + 1} levels, relative error {rel:.4f}{step}")
    prev = rel
print(f"mean over the steps: {sum(per) / len(per):.2f}x per bit removed")
