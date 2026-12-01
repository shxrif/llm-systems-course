# Batches, noise and accumulation (lesson 1.5): one weight, 4,096 made-up examples, standard library only.
# Model y = w x, loss per example = half of (w x - y) squared. Park-Miller random numbers, the same as the page's.
import math

MUL, MOD = 48271, 2147483647
def rng(seed):
    x = seed
    def nxt():
        nonlocal x
        x = x * MUL % MOD
        return x / MOD
    return nxt
def mean(a):
    s = 0
    for v in a: s += v
    return s / len(a)

N, W_TRUE, NOISE = 4096, 2, 5
nxt = rng(2024)
X, Y = [], []
for _ in range(N):
    x = 2 * nxt() - 1
    e = NOISE * (2 * nxt() - 1)
    X.append(x); Y.append(W_TRUE * x + e)
h = mean([v * v for v in X])
w_star = mean([v * Y[i] for i, v in enumerate(X)]) / h
def loss(w): return mean([0.5 * (w * v - Y[i]) * (w * v - Y[i]) for i, v in enumerate(X)])
loss_min = loss(w_star)
def grad(w, i): return X[i] * (w * X[i] - Y[i])
def noise_at(w):
    g = [grad(w, i) for i in range(N)]
    G = mean(g)
    V = mean([(v - G) * (v - G) for v in g])
    return G, V, V / (G * G)

G0, V0, S0 = noise_at(0)
print(f"population: {N:,} examples, true slope {W_TRUE}, at w=0 the true gradient is {G0:.3f}, one example's gradient has variance {V0:.3f}, noise scale {S0:.2f}")

# 1. How the batch gradient's spread falls with the batch size (batches drawn with replacement, 2,000 draws each)
g0 = [grad(0, i) for i in range(N)]
nxt = rng(99)
for B in (1, 4, 16, 64):
    gs = []
    for _ in range(2000):
        s = 0
        for _ in range(B): s += g0[int(nxt() * N)]
        gs.append(s / B)
    m = mean(gs)
    sd = math.sqrt(mean([(v - m) * (v - m) for v in gs]))
    pred = math.sqrt(V0 / B)
    print(f"batch {B}: measured spread {sd:.3f}, predicted {pred:.3f}, ratio {sd / pred:.3f}")

# 2. The noise scale at three weights: it grows as the true gradient shrinks
for w in (0, 1, 1.5):
    G, V, S = noise_at(w)
    print(f"w={w}: gradient {G:.3f}, variance {V:.3f}, noise scale {S:.2f}")

# 3. Steps and examples needed at each batch size, from the paper's tradeoff curve
for B in (1, 8, 64, 512):
    print(f"batch {B}: steps x {1 + S0 / B:.2f}, examples x {1 + B / S0:.2f}, progress per step {100 / (1 + S0 / B):.0f}%")

# 4. The same 2,048 examples at different batch sizes and learning rates, 200 runs each
nxt = rng(7)
start = loss(0) - loss_min
for B, lr in ((8, 0.1), (64, 0.1), (64, 0.8), (512, 3.2), (512, 6.4)):
    tot, bad = 0, 0
    for _ in range(200):
        w = 0
        for _ in range(2048 // B):
            s = 0
            for _ in range(B): s += grad(w, int(nxt() * N))
            w -= lr * s / B
        ex = loss(w) - loss_min
        tot += ex
        if not ex < start: bad += 1
    print(f"batch {B}, lr {lr}: {2048 // B} steps, excess loss {tot / 200:.4f}, worse than the start in {bad} of 200 runs")
print(f"start excess loss {start:.2f}, stability limit lr < {2 / h:.2f}")

# 5. Accumulation: four equal micro-batches of six tokens give the big-batch gradient (gradient per token = w0 - y)
nxt = rng(31)
rows = [[0.5 - (2 * nxt() - 1) for _ in range(6)] for _ in range(4)]
big = mean([v for r in rows for v in r])
acc = mean([mean(r) for r in rows])
print(f"4 micro-batches of 6 tokens: accumulated gradient equals the big-batch gradient: {'yes' if abs(big - acc) < 1e-12 else 'no'}")

# 6. Uneven micro-batches (padding): mean of means against dividing once by the total token count
lens = [5, 12, 3, 9]
nxt = rng(57)
rows = [[0.5 - (2 * nxt() - 1) for _ in range(n)] for n in lens]
total = sum(lens)
all_sum = 0
for r in rows:
    for v in r: all_sum += v
big_u = all_sum / total
naive = mean([mean(r) for r in rows])
right = sum([sum(r) for r in rows]) / total
print(f"micro-batch tokens {', '.join(map(str, lens))}: big batch {big_u:.4f}, mean of means {naive:.4f}, divide by total tokens {right:.4f}")
print(f"a token in the shortest micro-batch counts {(1 / (len(lens) * min(lens))) / (1 / (len(lens) * max(lens))):.2f}x a token in the longest")

# 7. Counting tokens per optimizer step (a made-up recipe)
mbs, seq, steps, copies = 4, 4096, 8, 8
print(f"{mbs} x {seq:,} x {steps} x {copies} = {mbs * seq * steps * copies:,} tokens per step")
