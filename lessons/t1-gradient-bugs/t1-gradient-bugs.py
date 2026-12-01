# Gradient bugs (lesson 1.3): a two-weight chain trained three ways (zeroing each step, never zeroing, a cut by detach),
# and an in-place edit checked by a version counter. Standard library only; no PyTorch is run here.
n, seed, lo, span, target = 8, 1, 0.5, 2001, 1.5
w1_0, w2_0, lr, steps = 0.6, 0.75, 0.03, 20

x, xs = seed, []
for _ in range(n):
    x = x * 48271 % 2147483647                 # Park-Miller
    xs.append(lo + (x % span) / 1000)
ts = [target * v for v in xs]

def grads(w1, w2):
    L = g1 = g2 = 0
    for xv, t in zip(xs, ts):
        a = w1 * xv; o = w2 * a; e = o - t
        L += e * e / n; go = 2 * e / n
        g2 += go * a; g1 += go * w2 * xv
    return L, g1, g2

print(f"data: {n} inputs {' '.join(f'{v:.3f}' for v in xs)}; target slope {target}")
_, g1, g2 = grads(w1_0, w2_0)
print(f"one backward: dL/dw1 = {g1:.4f}, dL/dw2 = {g2:.4f}")
print(f"second backward without zeroing: .grad = {g1 + g1:.4f}, {g2 + g2:.4f} ({(g1 + g1) / g1:.2f} times)")

def train(mode):
    w1, w2, acc, losses = w1_0, w2_0, [0, 0], []
    for k in range(steps + 1):
        L, g1, g2 = grads(w1, w2)
        losses.append(L)
        if k == steps: break
        if mode == 'detach': g1 = 0               # a is cut from w1: nothing reaches it
        if mode == 'noZero':
            acc[0] += g1; acc[1] += g2; g1, g2 = acc  # .grad keeps the sum of every backward so far
        w1 -= lr * g1; w2 -= lr * g2
    return losses, w1, w2

show = (0, 5, 10, 20)
for name, mode in (('zero each step', 'ok'), ('never zeroed', 'noZero'), ('a detached', 'detach')):
    losses, w1, w2 = train(mode)
    print(f"{name}: loss at steps {', '.join(map(str, show))} = {', '.join(f'{losses[k]:.4f}' for k in show)}; w1 = {w1:.4f}, w2 = {w2:.4f}")

# in place: our model of the documented version-counter rule
a = w1_0 * xs[0]; o = w2_0 * a; go = 2 * (o - ts[0])
edited = a + 1                                    # like a.add_(1) after the forward pass
saved_version, version = 0, 1                     # the edit marks the tensor dirty
print(f"in place: saved a = {a:.4f}, edited a = {edited:.4f}; version {saved_version} -> {version}; right dL/dw2 = {go * a:.4f}, unchecked = {go * edited:.4f}")
