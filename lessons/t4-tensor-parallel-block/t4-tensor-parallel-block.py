# Tensor parallel in a block (lesson 4.6): head split rules, all-reduce counts and sizes for Qwen3-8B, and a tiny split MLP.
# Standard library only.
hidden, heads, kv, inter, layers = 4096, 32, 8, 12288, 36   # Qwen3-8B config.json
n, link, bytes_per = 8, 100e9, 2                            # GPUs; bytes per second one GPU can send (our round number); BF16

def split(tp):
    q_ok = heads % tp == 0
    kv_ok = kv % tp == 0 if kv >= tp else tp % kv == 0
    ok = q_ok and kv_ok and inter % tp == 0 and hidden % tp == 0
    return q_ok, kv_ok, ok

for tp in (1, 2, 3, 4, 6, 8, 16, 32, 64):
    q_ok, kv_ok, ok = split(tp)
    if ok:
        print(f"TP={tp}: ok, {heads // tp} heads, {max(1, kv // tp)} KV heads (copies {1 if kv >= tp else tp // kv}), {inter // tp} MLP columns per GPU")
    else:
        print(f"TP={tp}: not allowed")

print(f"all-reduces per forward pass: 2 x {layers} = {2 * layers}")
factor = 2 * (n - 1) / n
for t in (1, 2048):
    tensor = t * hidden * bytes_per
    ring = factor * tensor
    secs = ring / link
    print(f"{t} tokens: tensor {tensor} bytes, ring sends {ring:.0f} bytes, {secs * 1e6:.2f} us each, {secs * 2 * layers * 1000:.2f} ms for {2 * layers}")

layer = hidden * heads * 128 + 2 * hidden * kv * 128 + heads * 128 * hidden + 3 * hidden * inter
print(f"matrix weights per layer: {layer} numbers; per GPU at TP={n}: {layer * bytes_per / n / 1e6:.1f} MB")

# The tiny split MLP: 2 GPUs, Park-Miller random whole numbers (the same as the page's).
h, i, tp = 4, 8, 2
x = 5
def nxt():
    global x
    x = x * 48271 % 2147483647
    return x % 5 - 2
inp = [nxt() for _ in range(h)]
W1 = [[nxt() for _ in range(i)] for _ in range(h)]
W2 = [[nxt() for _ in range(h)] for _ in range(i)]
relu = lambda v: v if v > 0 else 0
dot = lambda a, b: sum(p * q for p, q in zip(a, b))
col = lambda j: [W1[r][j] for r in range(h)]
hid = [relu(dot(inp, col(j))) for j in range(i)]
y = [sum(hid[j] * W2[j][o] for j in range(i)) for o in range(h)]
per = i // tp
partial = []
for g in range(tp):
    cols = range(g * per, (g + 1) * per)
    partial.append([sum(relu(dot(inp, col(j))) * W2[j][o] for j in cols) for o in range(h)])
summed = [sum(p[o] for p in partial) for o in range(h)]
print(f"input {inp}; full output {y}")
for g in range(tp):
    print(f"GPU {g} partial output {partial[g]}")
print(f"sum of partials {summed}: {summed == y}")
hp = h // tp
pre = [[dot(inp[g * hp:(g + 1) * hp], col(j)[g * hp:(g + 1) * hp]) for j in range(i)] for g in range(tp)]
wrong = [sum(relu(p[j]) for p in pre) for j in range(i)]
print(f"wrong split (relu before adding): {sum(1 for a, b in zip(wrong, hid) if a != b)} of {i} hidden values differ")
