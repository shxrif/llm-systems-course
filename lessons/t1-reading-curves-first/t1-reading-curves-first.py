# Reading curves and first fixes (lesson 1.12): one two-weight model, trained five ways, with loss, gradient norm and LR logged together.
# Standard library only; no PyTorch is run here. The data and the start are lesson 1.3's.
import math

n, seed, lo, span, target = 8, 1, 0.5, 2001, 1.5
w1_0, w2_0 = 0.6, 0.75
lr_ok, lr_tiny, lr_big, steps, show, cut, clip, batch = 0.03, 0.0005, 0.5, 20, (0, 5, 10, 20), 4, 1.0, 4
win, blow, flat, gone, low, ups_max = 10, 1000, 0.9, 0.01, 0.01, 3
vocab = 151936                                     # Qwen3-8B config.json

x, xs = seed, []
for _ in range(n):
    x = x * 48271 % 2147483647                     # Park-Miller
    xs.append(lo + (x % span) / 1000)
ts = [target * v for v in xs]
rot = lambda a: a[1:] + a[:1]

def grads(w1, w2, X, T):
    m = len(X); L = g1 = g2 = 0.0
    for xv, t in zip(X, T):
        a = w1 * xv; o = w2 * a; e = o - t
        L += e * e / m; go = 2 * e / m
        g2 += go * a; g1 += go * w2 * xv
    return L, g1, g2

def run(lr, rotated=False, clipn=0, nsteps=steps, rows=n):
    X = xs[:rows]; T = rot(ts[:rows]) if rotated else ts[:rows]
    w1, w2, rec, blew = w1_0, w2_0, [], -1
    for k in range(nsteps + 1):
        L, g1, g2 = grads(w1, w2, X, T)
        gn = math.hypot(g1, g2); l = lr(k)
        rec.append((L, gn, l))
        if blew < 0 and (not math.isfinite(L) or L > blow * rec[0][0]): blew = k
        if not (math.isfinite(w1) and math.isfinite(w2)): break
        if clipn and gn > clipn: g1 *= clipn / gn; g2 *= clipn / gn
        w1 -= l * g1; w2 -= l * g2
    return rec, blew

def read(rec, blew):
    k = len(rec) - 1; a, b, first = rec[k], rec[max(0, k - win)], rec[0]
    if blew >= 0: return 'blow-up', 'lower the LR'
    loss_fall, gn_ratio, low_loss = a[0] / b[0], a[1] / first[1], a[0] / first[0] < low
    if gn_ratio < gone: return ('converged', 'nothing to fix') if low_loss else ('stuck at a minimum', 'check the data, labels and model')
    ups = sum(1 for j in range(k - win + 1, k + 1) if rec[j][0] > rec[j - 1][0])
    if ups >= ups_max: return 'bouncing', 'lower the LR'
    if loss_fall < flat: return 'still falling', 'wait'
    if a[2] == 0: return 'LR is zero', 'check the schedule'
    return 'crawling', 'raise the LR'

cases = [('healthy', lambda k: lr_ok, False), ('LR too small', lambda k: lr_tiny, False), ('LR too big', lambda k: lr_big, False),
         ('schedule ended', lambda k: lr_ok * max(0, 1 - k / cut), False), ('wrong labels', lambda k: lr_ok, True)]
print(f"data: {n} inputs {' '.join(f'{v:.3f}' for v in xs)}; target slope {target}")
zero_loss = sum(t * t for t in ts) / n
print(f"chance loss for a vocabulary of {vocab:,}: {math.log(vocab):.2f}; our toy's loss with both weights at zero: {zero_loss:.2f}")
runs = {}
for name, lr, rotated in cases:
    rec, blew = run(lr, rotated); runs[name] = (rec, blew)
    cell = lambda k: f"{rec[k][0]:.4f}/{rec[k][1]:.4f}/{rec[k][2]:.4f}" if k < len(rec) and (blew < 0 or k <= blew) else 'blown'
    label, fix = read(rec, blew)
    print(f"{name}: loss/norm/LR at steps {', '.join(map(str, show))} = {' ; '.join(cell(k) for k in show)}; reading: {label}, first change: {fix}")
big, bblew = runs['LR too big']
print(f"LR too big, first steps: loss {big[0][0]:.2f}, {big[1][0]:.2f}, {round(big[2][0]):,}; over {blow:,} times the start at step {bblew}")
rec, blew = run(lambda k: lr_big, clipn=clip)
print(f"LR too big with the norm clipped at {clip:.1f}: loss at step {steps} = {rec[steps][0]:.4f}, norm {rec[steps][1]:.4f}; reading: {read(rec, blew)[0]}")
ok_b, _ = run(lambda k: lr_ok, nsteps=20, rows=batch); wr_b, _ = run(lambda k: lr_ok, True, nsteps=20, rows=batch); one, _ = run(lambda k: lr_ok, True, nsteps=20, rows=1)
print(f"one batch of {batch} rows, 20 steps: right labels loss {ok_b[20][0]:.4f}, wrong labels loss {wr_b[20][0]:.4f}; one row with wrong labels: {one[20][0]:.4f}")
for lr in (lr_big, lr_big / 2, lr_big / 4):
    rec, blew = run(lambda k, lr=lr: lr)
    print(f"halving ladder, LR {lr}: loss at step {steps} = {'blown' if blew >= 0 else format(rec[steps][0], '.4f')}; reading: {read(rec, blew)[0]}")
two, tblew = run(lambda k: lr_big, True)
fix_lr, fblew = run(lambda k: lr_ok, True); fix_both, _ = run(lambda k: lr_ok)
print(f"two bugs: loss {two[2][0]:.4f} at step 2 (blew at step {tblew}); fix the LR only: loss {fix_lr[steps][0]:.4f}, norm {fix_lr[steps][1]:.4f}, reading: {read(fix_lr, fblew)[0]}; then fix the labels: loss {fix_both[steps][0]:.4f}")
