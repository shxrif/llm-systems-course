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


# One wide query-key-value matrix: equal bands against a cut by head (columns of Q, K, V on each GPU).
wq, wkv = heads * 128, kv * 128
band = (wq + 2 * wkv) // n
part = lambda g, lo, hi: max(0, min((g + 1) * band, hi) - max(g * band, lo))
for g in range(n):
    print(f"GPU {g}: equal band has {part(g, 0, wq)} Q, {part(g, wq, wq + wkv)} K, {part(g, wq + wkv, wq + 2 * wkv)} V; by head {wq // n}, {wkv // n}, {wkv // n}")

# The same tiny MLP, backward. The loss is the sum of the outputs, so every output has gradient 1.
mul = lambda A, B: [[dot(r, c) for c in zip(*B)] for r in A]
flip = lambda A: [list(c) for c in zip(*A)]
def back(cols):
    w1, w2 = [[r[c] for c in cols] for r in W1], [W2[c] for c in cols]
    before = mul([inp], w1)[0]
    d_hid = mul([[1] * h], flip(w2))[0]
    d_pre = [d if v > 0 else 0 for d, v in zip(d_hid, before)]
    return mul(flip([inp]), [d_pre]), mul(flip([[relu(v) for v in before]]), [[1] * h]), mul([d_pre], flip(w1))[0]
full, a, b = back(range(i)), back(range(per)), back(range(per, i))
print(f"weight gradients put together equal the one-GPU ones: {[p + q for p, q in zip(a[0], b[0])] == full[0] and a[1] + b[1] == full[1]}")
print(f"input gradient: {a[2]} + {b[2]} = {[p + q for p, q in zip(a[2], b[2])]}; one GPU: {full[2]}")

# A tiny attention, split by heads: 2 tokens, 4 heads of 2 numbers, 2 GPUs, whole numbers from -1 to 1.
import math
x, nh, d = 4, 4, 2
def mat(r, c):
    return [[nxt3() for _ in range(c)] for _ in range(r)]
def nxt3():
    global x
    x = x * 48271 % 2147483647
    return x % 3 - 1
X, Wq, Wk, Wv, Wo = mat(2, nh * d), mat(nh * d, nh * d), mat(nh * d, nh * d), mat(nh * d, nh * d), mat(nh * d, 4)
Q, K, V = mul(X, Wq), mul(X, Wk), mul(X, Wv)
def attention(hs):                              # one GPU: its own heads, then its own rows of the output matrix
    cat = []
    for t in range(2):
        row = []
        for hd in hs:
            s = slice(hd * d, hd * d + d)
            e = [math.exp(dot(Q[t][s], K[u][s]) / math.sqrt(d)) for u in range(t + 1)]
            row += [sum(ev / sum(e) * V[u][hd * d + j] for u, ev in enumerate(e)) for j in range(d)]
        cat.append(row)
    return mul(cat, [Wo[hd * d + j] for hd in hs for j in range(d)])
show = lambda v: "[" + ", ".join(f"{round(q, 2) + 0:.2f}" for q in v) + "]"
one, g0, g1 = attention([0, 1, 2, 3]), attention([0, 1]), attention([2, 3])
for t in range(2):
    print(f"attention, token {t + 1}: GPU 0 {show(g0[t])} + GPU 1 {show(g1[t])}; one GPU {show(one[t])}")
print(f"sums match within 1e-12: {all(abs(p + q - r) < 1e-12 for t in range(2) for p, q, r in zip(g0[t], g1[t], one[t]))}")
