# Train a tiny language model (lesson 2.8): text in, loss down. Standard library only.
# The model is a table: the last c letters pick a row of scores, softmax turns them into probabilities.
# A GPT has the same loop; only the forward step (table lookup here) is replaced by a transformer.
import math

V, N, NTR, B, LR, STEPS = 5, 3000, 2400, 64, 1, 1000
LOG = [0, 1, 10, 50, 100, 200, 500, 1000]
pm = lambda x: x * 48271 % 2147483647            # Park-Miller

x = 2027                                          # 1. make a corpus: the next letter depends on the last two
def rnd():
    global x
    x = pm(x)
    return x
T = [[(1 + rnd() % 9) ** 5 for _ in range(V)] for _ in range(V * V)]
seq = [0, 1]
while len(seq) < N:
    w = T[seq[-2] * V + seq[-1]]
    k, j = rnd() % sum(w), 0
    while k >= w[j]:
        k -= w[j]; j += 1
    seq.append(j)
train_text, val_text = seq[:NTR], seq[NTR:]

def samples(d, c):                                # 2. (row, target): the last c letters as a base-V number, and the next letter
    out = []
    for i in range(len(d) - c):
        r = 0
        for k in range(c): r = r * V + d[i + k]
        out.append((r, d[i + c]))
    return out

def mean_loss(W, ss):                             # 3. loss = average of -ln p(true next letter)
    t = 0.0
    for r, y in ss:
        z = W[r * V:r * V + V]; m = max(z)
        t += math.log(sum(math.exp(a - m) for a in z)) + m - z[y]
    return t / len(ss)

def batch_grad(W, batch):                         # 4. gradient of one row = softmax - one-hot, averaged over the batch
    g = [0.0] * len(W)
    for r, y in batch:
        z = W[r * V:r * V + V]; m = max(z); e = [math.exp(a - m) for a in z]; s = sum(e)
        for j in range(V): g[r * V + j] += (e[j] / s - (1 if j == y else 0)) / len(batch)
    return g

def floor_loss(ss):                               # the best a table can do: each row answers with the counted shares
    cnt = {}
    for r, y in ss: cnt.setdefault(r, [0] * V)[y] += 1
    t = 0.0
    for r, y in ss: t -= math.log(cnt[r][y] / sum(cnt[r]))
    return t / len(ss)

def run(c):                                       # 5. the loop: batch, gradient, step; check both splits now and then
    S, Sv, W = samples(train_text, c), samples(val_text, c), [0.0] * V ** (c + 1)
    bx, log = 7, []
    for step in range(STEPS + 1):
        if step in LOG: log.append((step, mean_loss(W, S), mean_loss(W, Sv)))
        if step == STEPS: break
        batch = []
        for _ in range(B):
            bx = pm(bx); batch.append(S[bx % len(S)])
        g = batch_grad(W, batch)
        for i in range(len(W)): W[i] -= LR * g[i]
    return W, log, floor_loss(S)

print(f"corpus: {N} characters, {V} letters, {NTR} to train, {N - NTR} to check")
print(f"uniform guess: ln({V}) = {math.log(V):.3f}, perplexity {math.exp(math.log(V)):.3f}")
print(f"one sample from zero scores: p = {1 / V:.3f}, target gradient {1 / V - 1:.3f}, target score after one step {-LR * (1 / V - 1):.3f}")
best = None
for c in (1, 2, 3):
    W, log, fl = run(c)
    print(f"context {c}: {V ** (c + 1)} numbers, floor {fl:.3f}")
    for step, tr, va in log: print(f"  step {step:>4}: train {tr:.3f}, held out {va:.3f}")
    if best is None or log[-1][2] < best[1]: best = (c, log[-1][2])
print(f"best held-out loss: context {best[0]}, {best[1]:.3f}, perplexity {math.exp(best[1]):.3f}")
print(f"Qwen3-8B starts near ln({151936:,}) = {math.log(151936):.3f}")
