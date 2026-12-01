# Probes (lesson 9.4): what a probe's score means, in a seeded toy, and the storage for probing Qwen3-8B. Standard library only.
import math

hidden, layers, bf16 = 4096, 36, 2                      # Qwen3-8B config.json
examples, tokens = 10000, 512                           # our assumption: 10,000 labelled texts of 512 tokens
print(f"probe: {hidden + 1:,} numbers per layer, {(hidden + 1) * layers:,} for all {layers} layers")
per_layer = examples * hidden * bf16
print(f"one position per text: {per_layer / 1e6:.1f} MB per layer, {per_layer * layers / 1e9:.2f} GB for {layers} layers; "
      f"every position: {per_layer * layers * tokens / 1e12:.2f} TB")

MUL, MOD = 48271, 2147483647                            # Park-Miller, the same as the page's

def rng(seed):
    x = seed
    def draw():
        nonlocal x
        x = x * MUL % MOD
        return x / MOD
    return draw

def gen(u, n, d, shift, rare):
    X, y = [], []
    for _ in range(n):
        label = 1 if u() * 100 < rare else 0
        row = []
        for j in range(d):
            g = -6.0
            for _ in range(12):
                g += u()
            if j == 0 and label:
                g += shift
            row.append(g)
        X.append(row); y.append(label)
    return X, y

def fit(X, y, steps, lr):                               # a linear probe: logistic regression from zero
    n, d = len(y), len(X[0])
    w, b = [0.0] * d, 0.0
    for _ in range(steps):
        gw, gb = [0.0] * d, 0.0
        for i in range(n):
            z = b
            for j in range(d):
                z += w[j] * X[i][j]
            e = 1 / (1 + math.exp(-z)) - y[i]
            for j in range(d):
                gw[j] += e * X[i][j]
            gb += e
        for j in range(d):
            w[j] -= lr * gw[j] / n
        b -= lr * gb / n
    return w, b

def score(m, X, y):
    w, b = m
    right = pos = found = 0
    for i in range(len(y)):
        z = b
        for j in range(len(w)):
            z += w[j] * X[i][j]
        p = 1 if z > 0 else 0
        right += p == y[i]
        if y[i]:
            pos += 1; found += p
    return right / len(y), found, pos

def majority(y):
    return sum(1 for v in y if not v) / len(y)

d, n_train, n_test, rare, steps, lr = 8, 300, 200, 20, 150, 0.5
def run(seed, shift):
    u = rng(seed)
    Xt, yt = gen(u, n_train, d, shift, rare)
    Xe, ye = gen(u, n_test, d, shift, rare)
    m = fit(Xt, yt, steps, lr)
    return score(m, Xt, yt), score(m, Xe, ye), majority(ye)

pc = lambda x: f"{x * 100:.1f}%"
for name, shift in (("late", 2), ("early", 0.7)):
    tr, te, maj = run(11, shift)
    print(f"{name} layer: majority {pc(maj)}, probe train {pc(tr[0])} test {pc(te[0])} ({(te[0] - maj) * 100:+.1f} points), finds {te[1]} of {te[2]} rare examples")

u = rng(11)
Xt, yt = gen(u, 40, 64, 0, 50)
Xe, ye = gen(u, 100, 64, 0, 50)
m = fit(Xt, yt, 300, 0.5)
print(f"noise: train {pc(score(m, Xt, yt)[0])}, test {pc(score(m, Xe, ye)[0])} on a fair coin")

for name, shift in (("late", 2), ("early", 0.7)):
    g = []
    for k in range(20):
        _, te, maj = run(100 + k, shift)
        g.append(te[0] - maj)
    print(f"{name} over 20 seeds: gain {min(g) * 100:+.1f} to {max(g) * 100:+.1f} points, mean {sum(g) / len(g) * 100:+.1f}")
tr, te, maj = run(11, 2)
se = math.sqrt(te[0] * (1 - te[0]) / n_test)
print(f"standard error of the late test score: {se * 100:.1f} points on {n_test} examples")
