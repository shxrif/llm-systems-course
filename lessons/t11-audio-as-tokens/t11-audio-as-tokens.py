# Audio as tokens (lesson 11.3): sizes for Whisper's input and EnCodec's codes, and a toy residual quantizer. Standard library only.
import math
hz, clip, hop_ms, mels, stem = 16000, 30, 10, 80, 2       # Whisper paper settings
samples = hz * clip
frames = clip * 1000 // hop_ms
positions = frames // stem
print(f"Whisper: {samples:,} samples -> {frames:,} frames x {mels} mel numbers -> {positions:,} encoder positions")

codec_hz, steps_per_s, bits, books = 24000, 75, 10, 8       # EnCodec 24 kHz, 1024 entries = 10 bits, 8 codebooks
steps = steps_per_s * clip
kbps = steps_per_s * bits * books / 1000
print(f"EnCodec 24 kHz: {steps:,} steps in {clip} s; {books} codebooks = {kbps:.2f} kbps; {steps * books:,} integers when flattened")

# Toy residual quantizer: 2-D points, random codebooks, Park-Miller random numbers (the same as the page's).
seed, entries, stages, points, scale = 11, 16, 4, 2000, 0.5
x = seed
def nxt():
    global x
    x = x * 48271 % 2147483647
    return x / 2147483647 * 2 - 1
book = []
for s in range(stages):
    sc = scale ** s
    b = []
    for _ in range(entries):
        a = nxt() * sc
        c = nxt() * sc
        b.append((a, c))
    book.append(b)
err = [0.0] * (stages + 1)
for _ in range(points):
    px, py = nxt(), nxt()
    err[0] += math.hypot(px, py)
    for s in range(stages):
        best, bd = 0, float('inf')
        for i, (a, c) in enumerate(book[s]):
            d = (px - a) ** 2 + (py - c) ** 2
            if d < bd:
                bd, best = d, i
        px, py = px - book[s][best][0], py - book[s][best][1]
        err[s + 1] += math.hypot(px, py)
for s in range(stages + 1):
    print(f"after {s} codebooks: mean error {err[s] / points:.4f}")
