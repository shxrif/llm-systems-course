# Encoded is not used (lesson 9.6): a toy hidden vector with two features, A (read by the rest of the model) and B (not read).
# A probe finds both. Erasing or flipping a feature's probe direction shows which one the output depends on. Standard library only.
import math
dim, train, test, noise, rand_dirs, seed = 16, 400, 1000, 1.2, 20, 11
def dot(a, b):
    s = 0.0
    for i in range(len(a)): s += a[i] * b[i]
    return s
def unit(w):
    n = math.sqrt(dot(w, w))
    return [c / n for c in w]
def world(tie):
    x = seed                                       # Park-Miller random numbers, the same as the page's
    def rnd():
        nonlocal x
        x = x * 48271 % 2147483647
        return x / 2147483647
    def tokens(n):
        out = []
        for _ in range(n):
            a = 1 if rnd() < 0.5 else -1
            b = a if rnd() < tie else -a
            h = [(a if d == 0 else b if d == 1 else 0) + (rnd() * 2 - 1) * noise for d in range(dim)]
            out.append((a, b, h))
        return out
    tr, te = tokens(train), tokens(test)
    def probe(k, data):
        mp, mn, np_, nn = [0.0] * dim, [0.0] * dim, 0, 0
        for t in data:
            m = mp if t[k] > 0 else mn
            if t[k] > 0: np_ += 1
            else: nn += 1
            for d in range(dim): m[d] += t[2][d]
        w = [c / np_ - mn[d] / nn for d, c in enumerate(mp)]
        b = -dot(w, [c / np_ + mn[d] / nn for d, c in enumerate(mp)]) / 2
        return w, unit(w), b
    def probe_acc(p, k):
        return sum(1 for t in te if (1 if dot(p[0], t[2]) + p[2] > 0 else -1) == t[k]) / len(te)
    def model_acc(u, k):
        c_ok = 0
        for t in te:
            c = k * dot(t[2], u)
            if (1 if t[2][0] - c * u[0] > 0 else -1) == t[0]: c_ok += 1
        return c_ok / len(te)
    pa, pb = probe(0, tr), probe(1, tr)
    base = model_acc([0.0] * dim, 0)
    rand = []
    for _ in range(rand_dirs):
        u = unit([rnd() * 2 - 1 for _ in range(dim)])
        rand.append(model_acc(u, 1))
    return tie, base, probe_acc(pa, 0), probe_acc(pb, 1), model_acc(pa[1], 1), model_acc(pa[1], 2), model_acc(pb[1], 1), model_acc(pb[1], 2), sum(rand) / len(rand), min(rand)
for tie in (0.5, 0.9):
    tie, base, pa, pb, ea, fa, eb, fb, rm, rw = world(tie)
    print(f"B equals A {tie * 100:.0f}% of the time: model accuracy {base * 100:.1f}%; probe reads A {pa * 100:.1f}%, B {pb * 100:.1f}%")
    print(f"  erase A's direction: model {ea * 100:.1f}%; flip it: {fa * 100:.1f}%")
    print(f"  erase B's direction: model {eb * 100:.1f}%; flip it: {fb * 100:.1f}%")
    print(f"  erase {rand_dirs} random directions one at a time: model {rm * 100:.1f}% on average, {rw * 100:.1f}% at worst")
