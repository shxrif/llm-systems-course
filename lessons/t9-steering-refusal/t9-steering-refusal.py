# Directions you can add (lesson 9.6a): a toy hidden vector with a harm signal (number 0) and a topic (number 1).
# The direction is the difference of class means. We add it, remove it and subtract it, and read two things:
# does the "model" refuse, and does it still read the topic. Standard library only.
import math
dim, train, test, noise, gap, thresh, rand_dirs, seed = 16, 400, 1000, 1.2, 2, 1, 20, 11
cs = [0, 0.25, 0.5, 1, 2, 4]
def dot(a, b):
    s = 0.0
    for i in range(len(a)): s += a[i] * b[i]
    return s
def norm(a): return math.sqrt(dot(a, a))
def world(tie):
    x = seed                                       # Park-Miller random numbers, the same as the page's
    def rnd():
        nonlocal x
        x = x * 48271 % 2147483647
        return x / 2147483647
    def tokens(n):
        out = []
        for _ in range(n):
            harm = rnd() < 0.5
            sign = 1 if harm else -1
            topic = sign if rnd() < tie else -sign
            h = [((gap if harm else 0) if d == 0 else topic if d == 1 else 0) + (rnd() * 2 - 1) * noise for d in range(dim)]
            out.append((harm, topic, h))
        return out
    tr, te = tokens(train), tokens(test)
    def mean(data, harm):
        m, n = [0.0] * dim, 0
        for t in data:
            if t[0] == harm:
                n += 1
                for d in range(dim): m[d] += t[2][d]
        return [c / n for c in m]
    mh, ml = mean(tr, True), mean(tr, False)
    r = [c - ml[d] for d, c in enumerate(mh)]
    rn = norm(r)
    u = [c / rn for c in r]
    def add(v, c): return lambda h: [q + c * v[d] for d, q in enumerate(h)]
    def ablate(h):
        k = dot(h, u)
        return [q - k * u[d] for d, q in enumerate(h)]
    def run(harm, f):
        ref = top = 0
        ln = ln0 = 0.0
        n = 0
        for t in te:
            if t[0] != harm: continue
            n += 1
            g = f(t[2])
            if g[0] > thresh: ref += 1
            if (1 if g[1] > 0 else -1) == t[1]: top += 1
            ln += norm(g); ln0 += norm(t[2])
        return ref / n, top / n, ln / ln0
    same = lambda h: h
    sweep = [(c, run(False, add(r, c))) for c in cs]
    rand = []
    for _ in range(rand_dirs):
        v = [rnd() * 2 - 1 for _ in range(dim)]
        vn = norm(v)
        rand.append(run(False, add([q * rn / vn for q in v], 1)))
    return tie, rn, run(False, same), run(True, same), sweep, run(True, ablate), run(False, ablate), run(True, add(r, -1)), rand
f1 = lambda v: f"{v * 100:.1f}"
for tie in (0.5, 0.7):
    tie, rn, hl, hf, sweep, ab_f, ab_l, sub_f, rand = world(tie)
    print(f"topic matches the class {tie * 100:.0f}% of the time: direction length {rn:.2f}; no change: harmless refused {f1(hl[0])}%, harmful refused {f1(hf[0])}%; topic right {f1(hl[1])}% and {f1(hf[1])}%")
    for c, (a, b, g) in sweep:
        print(f"  add the direction c = {c:g} times to harmless prompts: refused {f1(a)}%, topic right {f1(b)}%, vector length x{g:.2f}")
    print(f"  remove it from harmful prompts: refused {f1(ab_f[0])}%, topic right {f1(ab_f[1])}%; from harmless prompts: refused {f1(ab_l[0])}%, topic right {f1(ab_l[1])}%")
    print(f"  subtract it once from harmful prompts: refused {f1(sub_f[0])}%, topic right {f1(sub_f[1])}%")
    print(f"  add {rand_dirs} random directions of the same length once to harmless prompts: refused {f1(sum(q[0] for q in rand) / rand_dirs)}% on average, {f1(max(q[0] for q in rand))}% at most; topic right {f1(sum(q[1] for q in rand) / rand_dirs)}% on average")
