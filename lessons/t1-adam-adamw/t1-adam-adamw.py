# Adam and AdamW (lesson 1.6): Adam against plain SGD on lesson 1.3's two-weight toy, the loss-scale test,
# decoupled weight decay on a noisy gradient stream, and the memory of Adam's two states. Standard library only; no PyTorch is run here.
import math
n, seed, lo, span, target = 8, 1, 0.5, 2001, 1.5
w1_0, w2_0 = 0.6, 0.75
lr, b1, b2, eps, steps, show = 0.03, 0.9, 0.999, 1e-8, 40, (5, 10, 20, 40)
k_scale, steps_scale = 10, 5
wd_lr, lam, wd_steps, theta0, big, small, wd_seed = 0.01, 0.1, 200, 1, 1, 0.01, 7
weight_bytes, bytes_per, state_bytes, states = 16381470720, 2, 4, 2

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

def adam_step(s, g, t, bias=True):
    s[0] = b1 * s[0] + (1 - b1) * g
    s[1] = b2 * s[1] + (1 - b2) * g * g
    mh = s[0] / (1 - b1 ** t) if bias else s[0]
    vh = s[1] / (1 - b2 ** t) if bias else s[1]
    return lr * mh / (math.sqrt(vh) + eps)

def train(opt, nsteps, k=1):
    w, st, losses, big_step = [w1_0, w2_0], [[0, 0], [0, 0]], [], 0
    for t in range(1, nsteps + 2):
        L, g1, g2 = grads(*w); losses.append(L)
        if t > nsteps: break
        for i, g in enumerate((g1 * k, g2 * k)):
            dw = lr * g if opt == 'sgd' else adam_step(st[i], g, t)
            big_step = max(big_step, abs(dw)); w[i] -= dw
    return w, losses, big_step

def sci(v, d=3): return f'{v:.{d}e}'

_, g1, g2 = grads(w1_0, w2_0)
print(f"gradients at the start: g1 = {g1:.4f}, g2 = {g2:.4f}")
first = [adam_step([0, 0], g, 1) for g in (g1, g2)]
print(f"first step: SGD moves w1 by {lr * g1:.4f} and w2 by {lr * g2:.4f}; Adam moves w1 by {first[0]:.4f} and w2 by {first[1]:.4f}")
print(f"first step without bias correction = {(1 - b1) / math.sqrt(1 - b2):.3f} times lr")
biggest = {}
for name, opt in (('SGD', 'sgd'), ('Adam', 'adam')):
    _, losses, biggest[name] = train(opt, steps)
    print(f"{name}: loss at steps 0, {', '.join(map(str, show))} = {', '.join(sci(losses[k]) for k in (0,) + show)}")
print(f"largest single step over {steps} steps: Adam {biggest['Adam']:.4f}, SGD {biggest['SGD']:.4f}")
wk, _, _ = train('sgd', steps_scale, k_scale)
wa, _, _ = train('adam', steps_scale, k_scale)
wa1, _, _ = train('adam', steps_scale, 1)
diff = max(abs(wa[0] - wa1[0]), abs(wa[1] - wa1[1]))
print(f"loss x{k_scale}, {steps_scale} steps: Adam weights differ from the unscaled run by {sci(diff, 2)}; SGD weights = {wk[0]:.4f}, {wk[1]:.4f}")

def decay(scale, mode, lam_):
    xx, th, s = wd_seed, theta0, [0, 0]
    for t in range(1, wd_steps + 1):
        xx = xx * 48271 % 2147483647
        g = scale * (2 * (xx / 2147483647) - 1)
        if mode == 'l2': g += lam_ * th
        else: th -= wd_lr * lam_ * th
        th -= adam_step(s, g, t)
    return th

off_big, off_small = decay(big, 'l2', 0), decay(small, 'l2', 0)
pl2 = (off_big - decay(big, 'l2', lam), off_small - decay(small, 'l2', lam))
pw = (off_big - decay(big, 'decoupled', lam), off_small - decay(small, 'decoupled', lam))
print(f"decay pull after {wd_steps} steps: L2 inside Adam: big gradient {pl2[0]:.4f}, small gradient {pl2[1]:.4f} ({pl2[1] / pl2[0]:.2f} times); decoupled: big {pw[0]:.4f}, small {pw[1]:.4f} ({pw[1] / pw[0]:.2f} times)")

params = weight_bytes // bytes_per
print(f"Qwen3-8B: {params:,} weights; Adam states {params * states * state_bytes / 1e9:.1f} GB against {weight_bytes / 1e9:.1f} GB of weights")
