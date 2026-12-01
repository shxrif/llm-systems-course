# Control tasks for probes (lesson 9.5): a toy world of word types, a real task and a control task. Standard library only.
types, dim, train, test, noise, epochs, seed = 100, 96, 500, 500, 0.15, 300, 7
x = seed                                           # Park-Miller random numbers, the same as the page's
def rnd():
    global x
    x = x * 48271 % 2147483647
    return x / 2147483647
vec = [[rnd() * 2 - 1 for _ in range(dim)] for _ in range(types)]
real = [1 if a[0] + a[1] > 0 else -1 for a in vec]
ctl = [1 if rnd() < 0.5 else -1 for _ in range(types)]
def tokens(n):
    out = []
    for _ in range(n):
        ty = int(types * rnd() * rnd())
        out.append((ty, [c + (rnd() * 2 - 1) * noise for c in vec[ty]]))
    return out
tr, te = tokens(train), tokens(test)
seen = {t for t, _ in tr}
seen_share = sum(1 for t, _ in te if t in seen) / test
def fit(m, lab):
    w = [0.0] * (m + 1)
    for _ in range(epochs):
        err = 0
        for t, h in tr:
            s = w[m]
            for d in range(m): s += w[d] * h[d]
            y = lab[t]
            if y * s <= 0:
                err += 1
                for d in range(m): w[d] += y * h[d]
                w[m] += y
        if not err: break
    c = 0
    for t, h in te:
        s = w[m]
        for d in range(m): s += w[d] * h[d]
        if (1 if s > 0 else -1) == lab[t]: c += 1
    return c / test
for m in (2, 8, 32, 96):
    r, c = fit(m, real), fit(m, ctl)
    print(f"probe reads {m} numbers ({m + 1} weights): real {r * 100:.1f}%, control {c * 100:.1f}%, selectivity {(r - c) * 100:.1f} points")
ceiling = seen_share + (1 - seen_share) * 0.5
print(f"types seen in training: {seen_share * 100:.1f}% of test tokens; control ceiling {ceiling * 100:.1f}%")
