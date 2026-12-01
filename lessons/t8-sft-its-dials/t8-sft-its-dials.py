# SFT and its dials (lesson 8.3): a toy fine-tune with a seeded generator, standard library only.
# A small softmax model "knows" an old task. We fine-tune it on 40 examples of a new task (each label has a 20 percent chance of being wrong)
# and watch three losses: train, val (fresh examples of the new task) and old (examples of the old task).
# It is a toy, not a language model: its learning rates are not comparable with real ones, and its numbers are made up.
import math

D, K, N, VAL_N, OLD_N, WRONG = 12, 3, 40, 200, 200, 20
MUL, MOD = 48271, 2147483647                       # Park-Miller random numbers, the same as the page's

x = 5
def nxt():
    global x
    x = x * MUL % MOD
    return x

def u():
    return ((nxt() % 2001) - 1000) / 1000

def mat(scale):
    return [[u() * scale for _ in range(K)] for _ in range(D)]

def logits(W, v):
    out = []
    for k in range(K):
        a = 0
        for i in range(D):
            a += v[i] * W[i][k]
        out.append(a)
    return out

def arg(l):
    b = 0
    for k in range(1, K):
        if l[k] > l[b]:
            b = k
    return b

Wg = mat(1.0)
Dl = mat(1.5)
Ws = [[0.5 * v + Dl[i][k] for k, v in enumerate(row)] for i, row in enumerate(Wg)]

def vec():
    return [u() for _ in range(D)]

def noisy(y):
    if nxt() % 100 < WRONG:
        return (y + 1 + (nxt() % (K - 1))) % K
    return y

def make_old(n):
    out = []
    for _ in range(n):
        v = vec()
        out.append((v, arg(logits(Wg, v))))
    return out

def make(n):
    out = []
    for _ in range(n):
        v = vec()
        out.append((v, noisy(arg(logits(Ws, v)))))
    return out

old = make_old(OLD_N)
train = make(N)
val = make(VAL_N)

def softmax(l):
    m = l[0]
    for t in l:
        if t > m:
            m = t
    e = [math.exp(t - m) for t in l]
    s = 0
    for t in e:
        s += t
    return [t / s for t in e]

def ce(W, data):
    a = 0
    for v, y in data:
        a -= math.log(softmax(logits(W, v))[y])
    return a / len(data)

def mult(s, total, sched, warm=0):
    if s < warm * total:
        return s / (warm * total)
    q = (s / total - warm) / (1 - warm)
    if sched == "cosine":
        return 0.5 * (1 + math.cos(math.pi * q))
    return 1 if sched == "const" else 1 - q

def run(lr, epochs, batch, sched="cosine", warm=0):
    W = [row[:] for row in Wg]
    y = 99
    per = -(-len(train) // batch)
    total = per * epochs
    step = 0
    def snap():
        return (ce(W, train), ce(W, val), ce(W, old))
    hist = [snap()]
    peak = hist[0][1]
    for e in range(1, epochs + 1):
        idx = list(range(len(train)))
        for i in range(len(idx) - 1, 0, -1):
            y = y * MUL % MOD
            j = y % (i + 1)
            idx[i], idx[j] = idx[j], idx[i]
        for b in range(per):
            g = [[0] * K for _ in range(D)]
            bt = idx[b * batch:(b + 1) * batch]
            for id_ in bt:
                v, t = train[id_]
                p = softmax(logits(W, v))
                for i in range(D):
                    for k in range(K):
                        g[i][k] += (p[k] - (1 if k == t else 0)) * v[i] / len(bt)
            lr_now = lr * mult(step, total, sched, warm)
            step += 1
            for i in range(D):
                for k in range(K):
                    W[i][k] -= lr_now * g[i][k]
        hist.append(snap())
        peak = max(peak, hist[-1][1])
    return hist, total, peak

def t(h):
    return f"train {h[0]:.2f}, val {h[1]:.2f}, old {h[2]:.2f}"

BASE = dict(lr=0.3, epochs=5, batch=4)
hist0, _, _ = run(**BASE)
start = hist0[0]
print(f"before training: {t(start)}")
print("learning-rate sweep (batch 4, 5 epochs, cosine):")
for lr in (0.01, 0.1, 0.3, 2, 10):
    hist, _, peak = run(lr, 5, 4)
    print(f"  lr {lr}: {t(hist[-1])}, highest val {peak:.2f}")

hist, _, _ = run(0.3, 20, 4, "const")
best = min(range(len(hist)), key=lambda i: (hist[i][1], i))
print(f"constant lr 0.3, 20 epochs: best val at epoch {best} ({hist[best][1]:.2f})")
for e in (0, 1, 3, 5, 12, 20):
    print(f"  epoch {e}: {t(hist[e])}")

print("schedules (lr 0.3, 5 epochs):")
for name, sched, warm in (("constant", "const", 0), ("linear", "linear", 0), ("cosine", "cosine", 0), ("cosine + warmup", "cosine", 0.1)):
    hist, _, _ = run(0.3, 5, 4, sched, warm)
    print(f"  {name}: {t(hist[-1])}")

print("batch sizes (lr 0.3, 5 epochs, cosine):")
for b in (1, 4, 40):
    hist, total, _ = run(0.3, 5, b)
    print(f"  batch {b}: {total} updates, {t(hist[-1])}")

per_device, devices, accum, chats, epochs = 4, 1, 8, 10000, 2   # our plan for Qwen3-8B on chats like lesson 8.2's
eff = per_device * devices * accum
steps = -(-chats // eff)
print(f"plan: {per_device} × {devices} × {accum} = {eff}; {chats:,} ÷ {eff} = {steps} (rounded up); {steps * epochs} updates in {epochs} epochs")
