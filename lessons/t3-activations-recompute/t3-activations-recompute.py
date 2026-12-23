# Activations and recompute (lesson 3.4): the paper's per-layer count at Qwen3-8B's width, depth and heads, what full and selective
# recompute keep, what fits in the room left on one H100 SXM, and a toy chain that shows checkpoints give the same gradient.
# Standard library only; no PyTorch is run here.
h, a, L = 4096, 32, 36
bytes_per = 2
parts = 11 + 19 + 4
cases = [(2048, 1), (4096, 1), (8192, 1), (4096, 4)]
grow = [1024, 2048, 4096, 8192]
fit_s = [2048, 4096]
back = 2
seed, n, inner, x0, ks = 7, 36, 3, 0.5, [1, 2, 3, 4, 6, 12, 36]

def layer(s, b):
    base = 34 * s * b * h
    score = 5 * a * s * s * b
    return base, score, base + score, 2 * s * b * h

print(f"Qwen3-8B shape: hidden {h}, {a} heads, {L} layers; the paper's block at {bytes_per} bytes per value")
for s, b in cases:
    base, score, whole, keep = layer(s, b)
    print(f"s={s} b={b}: keep everything {L * whole / 1e9:.2f} GB, selective {L * base / 1e9:.2f} GB, full {L * keep / 1e9:.2f} GB (+ {whole / 1e9:.2f} GB for the layer being redone)")
for s in grow:
    base, score, whole, keep = layer(s, 1)
    print(f"s={s}: the 5as/h term is {5 * a * s / h:.0f} against {parts}; the score part is {score / whole * 100:.1f}% of one layer")

params = 16381470720 // 2
left = 80 * 1e9 - params * 8                     # card minus the all-BF16 state of lesson 3.3 (weight, gradient, m, v at two bytes)
print(f"room left after the all-BF16 state of lesson 3.3: {left / 1e9:.1f} GB")
for s in fit_s:
    base, score, whole, keep = layer(s, 1)
    print(f"s={s}: sequences per step that fit: keep everything {int(left // (L * whole))}, selective {int(left // (L * base))}, full {int(left // (L * keep + whole))}")
print(f"full recompute adds one forward pass: 1 / (1 + {back}) = {1 / (1 + back) * 100:.1f}% of forward plus backward")

def weights():
    x, w = seed, []
    for _ in range(n):
        x = x * 48271 % 2147483647               # Park-Miller
        w.append(0.1 + 0.8 * (x / 2147483647))
    return w

def fwd(x, w):
    u = x * x; v = 1 + u
    return (x, u, v, x + w * x / v)

def slope(t, w):
    return 1 + w * (1 - t[1]) / (t[2] * t[2])

def run(k):
    w = weights(); calls = 0; live = 0; peak = 0; g = 1.0
    if k == 0:
        x = x0; t = []
        for i in range(n):
            r = fwd(x, w[i]); calls += 1; t.append(r); live += inner; peak = max(peak, live); x = r[3]
        for i in range(n - 1, -1, -1):
            g = g * slope(t[i], w[i])
        return g, calls, peak
    bounds = []; x = x0
    for i in range(n):
        if i % k == 0:
            bounds.append(x); live += 1; peak = max(peak, live)
        x = fwd(x, w[i])[3]; calls += 1
    for sg in range(-(-n // k) - 1, -1, -1):
        xi = bounds[sg]; t = []; lo = sg * k; hi = min(n, lo + k)
        for i in range(lo, hi):
            r = fwd(xi, w[i]); calls += 1; t.append(r); live += inner; peak = max(peak, live); xi = r[3]
        for i in range(hi - 1, lo - 1, -1):
            g = g * slope(t[i - lo], w[i])
        live -= len(t) * inner; live -= 1
    return g, calls, peak

g0, c0, p0 = run(0)
print(f"toy chain of {n} layers: keep everything stores {p0} numbers, {c0} layer forwards, gradient {g0:.6f}")
for k in ks:
    g, c, p = run(k)
    print(f"segments of {k}: peak {p} numbers, {c} layer forwards, same gradient: {str(g == g0).lower()}")

w = params * 2                                   # weights in BF16; gradients the same, the two Adam states twice that
act = L * layer(2048, 1)[2]
print(f"one training step at s=2048 b=1, everything kept: step one ends forward at {(w + act) / 1e9:.1f} GB, its update at {4 * w / 1e9:.1f} GB ({5 * w / 1e9:.1f} GB with foreach); step two ends forward at {(3 * w + act) / 1e9:.1f} GB")
side, batch, length = 16384, 32, 4096            # one big FP32 matrix: y = x W, four bytes per value
x_bytes, w_bytes = batch * length * side * 4, side * side * 4
fwd_bytes = 2 * x_bytes + w_bytes
print(f"one {side} x {side} FP32 matrix: forward {fwd_bytes / 1e9:.1f} GB, backward {(fwd_bytes + x_bytes + w_bytes) / 1e9:.1f} GB, or {2 * fwd_bytes / 1e9:.1f} GB if x needs a gradient")
base, _, _, keep = layer(4096, 1)
for r in [0, 9, 18, 27, 36]:                     # scores already dropped; r layers keep only their input
    print(f"recompute {r} of {L} layers: keep {((L - r) * base + r * keep) / 1e9:.2f} GB, {r / L / (1 + back) * 100:.1f}% more work")
weights_layer = 2 * h * h + 2 * h * 8 * 128 + 3 * h * 12288             # Q and output, K and V, gated MLP
flops = 2 * 4096 * weights_layer + 4 * 4096 * 4096 * h                 # the matrices, then the two attention products
print(f"one layer: copy {base / 1e9:.2f} GB over PCIe {base / 64e9 * 1000:.1f} ms each way; redo {flops / 1e9:,.0f} GFLOPs {flops / (1979e12 / 2) * 1000:.1f} ms")
for name, billions, layers, width in [("7B", 7, 32, 4096), ("70B", 70, 80, 8192), ("GPT-3", 175, 96, 12288)]:
    one, state = 34 * 2048 * width * layers, billions * 1e9 * 16
    print(f"{name}: one sequence {one / 1e9:.1f} GB of activations, state {state / 1e9:,.0f} GB, activations are larger from {int(-(-state // one))} sequences")
