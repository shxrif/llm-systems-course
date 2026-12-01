# Scaling beyond text (lesson 11.5): tokens per image and per second of sound, what fits in a window, a data budget,
# compute factors from published exponents, and a seeded toy that forecasts a bigger run. Standard library only.
import math

# 1. tokens per input
vit = (224 // 16) ** 2                           # ViT-B/16, 224 px, 16 px patches
llava = (336 // 14) ** 2                         # LLaVA-1.5: CLIP ViT-L/14 at 336 px, class position dropped
print(f"image tokens: {vit} ({224}/{16}), {llava} ({336}/{14})")
frames = 30 * 1000 // 10                         # Whisper: 30 s segment, 10 ms hop
positions = frames // 2                          # the stem's second convolution has stride two
print(f"Whisper: {frames} frames -> {positions} positions, {positions // 30} per second")
books = 6 * 1000 // (75 * 10)                    # EnCodec at 6 kbps: 75 steps per second, 10 bits per codebook
print(f"EnCodec 6 kbps: {books} codebooks x 75 steps = {books * 75} tokens per second")

# 2. what fits in Qwen3-8B's window
window = 40960
print(f"in {window:,} tokens: {window // llava} images, {int(window // (positions / 30))} s of Whisper audio, {window // (books * 75)} s of EnCodec audio")

# 3. the text-rule data budget, counted in images
params = 16381470720 // 2                        # safetensors bytes / 2 bytes per BF16 weight
ratio = 1.4e12 / 70e9                            # Chinchilla: tokens per parameter
budget = ratio * params
print(f"tokens per parameter {ratio:.0f}: {budget:,.0f} tokens for {params:,} parameters = {int(budget // llava):,} LLaVA-1.5 images")
print(f"LLaVA alignment set: {595000 * llava:,} image tokens = {595000 * llava / budget * 100:.2f}% of that budget")

# 4. compute for a tenth lower loss, if loss ~ C^c (Table 2, early-fusion native multimodal model)
for name, c in (("Text", -0.0420), ("Image-Caption", -0.0610), ("Interleaved", -0.0459)):
    print(f"{name}: c = {c:.4f}, a tenth lower loss needs {(1 / 0.9) ** (1 / abs(c)):.1f}x compute")

# 5. toy: six noisy small runs, forecast a size 16x past the largest (Park-Miller noise)
E, A, a = 1.7, 400.0, 0.34
true = lambda n: E + A / n ** a
x, ns, ls = 7, [], []
for i in range(6):
    n = 1e7 * 2 ** i
    x = x * 48271 % 2147483647
    ns.append(n); ls.append(true(n) + 0.02 * (x / 2147483647 - 0.5))
lx = [math.log(n) for n in ns]
def line(xs, ys):
    m = len(xs); mx = sum(xs) / m; my = sum(ys) / m
    sxy = sum((u - mx) * (v - my) for u, v in zip(xs, ys)); sxx = sum((u - mx) ** 2 for u in xs)
    s = sxy / sxx
    return s, my - s * mx
target = ns[-1] * 16
s0, i0 = line(lx, [math.log(v) for v in ls])
plain = math.exp(i0 + s0 * math.log(target))
best = None
k = 0
while k * 0.01 < min(3, min(ls)):
    e = k * 0.01
    ly = [math.log(v - e) for v in ls]
    s1, i1 = line(lx, ly)
    sse = sum((v - (i1 + s1 * u)) ** 2 for u, v in zip(lx, ly))
    if best is None or sse < best[0]: best = (sse, e, s1, i1)
    k += 1
_, e, s1, i1 = best
floor_pred = e + math.exp(i1 + s1 * math.log(target))
print(f"toy: straight line says {plain:.3f}, floor fit {floor_pred:.3f} (floor {e:.2f}), truth {true(target):.3f}")
print(f"toy: slope without a floor {s0:.3f}, with the floor {s1:.3f}; the curve's own exponent is {-a:.3f}")
