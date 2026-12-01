# DPO (lesson 8.17): five replies to one prompt, seeded votes, and two ways to the same policy. Standard library only.
import math

names = ['clear steps', 'short tip', 'long essay', 'rude', 'off topic']
ref = [0.15, 0.30, 0.25, 0.20, 0.10]              # the reference (SFT) model's chance for each reply: made up
truth = [1.0, 0.2, 0.0, -1.0, -1.5]               # the hidden reward the voters follow: made up
beta, pairs, seed, lr, steps, bt_lr, bt_steps = 1.0, 3000, 7, 2.0, 3000, 2.0, 20000
k = len(names)
sig = lambda x: 1 / (1 + math.exp(-x))
def lsm(t):                                       # log of the softmax
    m = max(t); z = math.log(sum(math.exp(v - m) for v in t)) + m
    return [v - z for v in t]

# votes: draw two different replies from the reference; the voter picks one with chance sigmoid(reward gap). Park-Miller numbers.
x = seed
def nxt():
    global x
    x = x * 48271 % 2147483647
    return x
def draw():
    u = (nxt() % 1000000) / 1000000; c = 0
    for i in range(k):
        c += ref[i]
        if u < c: return i
    return k - 1
W = [[0] * k for _ in range(k)]                   # W[winner][loser]
n = 0
while n < pairs:
    a, b = draw(), draw()
    if a == b: continue
    r = nxt() % 1000000
    if r < sig(truth[a] - truth[b]) * 1000000: W[a][b] += 1
    else: W[b][a] += 1
    n += 1

lref = [math.log(p) for p in ref]
def loss_of(theta):
    lp = lsm(theta); r = [beta * (lp[i] - lref[i]) for i in range(k)]
    loss = right = 0.0
    for w in range(k):
        for l in range(k):
            c = W[w][l]
            if not c: continue
            m = r[w] - r[l]; loss += c * math.log(1 + math.exp(-m)); right += c if m > 0 else 0
    return loss / pairs, right / pairs
def grad(theta):
    lp = lsm(theta); pr = [math.exp(v) for v in lp]; r = [beta * (lp[i] - lref[i]) for i in range(k)]
    g = [0.0] * k
    for w in range(k):
        for l in range(k):
            c = W[w][l]
            if not c: continue
            wt = c * sig(-(r[w] - r[l])) * beta
            for j in range(k):
                g[j] += -wt * ((1 if w == j else 0) - pr[j]) + wt * ((1 if l == j else 0) - pr[j])
    return [v / pairs for v in g]
def kl(p): return sum(v * math.log(v / ref[i]) for i, v in enumerate(p) if v > 0)
def best(reward, b):                              # reference x exp(reward / b), scaled to add to one
    w = [ref[i] * math.exp(reward[i] / b) for i in range(k)]; z = sum(w)
    return [v / z for v in w]

# Route B: DPO. Change the policy's own logits to lower the loss.
theta = lref[:]
print(f"{pairs:,} votes; the loss at the start, policy = reference: {loss_of(theta)[0]:.3f}")
for _ in range(steps):
    g = grad(theta); theta = [theta[i] - lr * g[i] for i in range(k)]
dpo = [math.exp(v) for v in lsm(theta)]
loss, acc = loss_of(theta)
# Route A: fit one score per reply to the votes, then write the best policy for those scores.
s = [0.0] * k
for _ in range(bt_steps):
    g = [0.0] * k
    for w in range(k):
        for l in range(k):
            c = W[w][l]
            if not c: continue
            q = sig(-(s[w] - s[l])); g[w] -= c * q / pairs; g[l] += c * q / pairs
    s = [s[i] - bt_lr * g[i] for i in range(k)]
two = best(s, beta)
show = lambda p: ' '.join(f"{v:.3f}" for v in p)
print(f"reference:          {show(ref)}")
print(f"DPO policy:         {show(dpo)}")
print(f"two steps (score, then best policy): {show(two)}")
print(f"the two routes agree to nine decimals: {'yes' if max(abs(a - b) for a, b in zip(dpo, two)) < 1e-9 else 'no'}")
print(f"best policy for the true reward: {show(best(truth, beta))}")
print(f"after DPO: loss {loss:.3f}, the winner ranked first in {acc * 100:.0f}% of votes, KL from the reference {kl(dpo):.3f}")
for b in (0.1, 0.5, 1, 2, 5):
    o = best(truth, b); print(f"beta {b}: KL from the reference {kl(o):.2f}, chance of the best reply {o[0]:.3f}")
for m in (-2, -1, 0, 1, 2):
    print(f"margin {m}: push {beta * sig(-m):.2f}")
w1 = 16.38147072                                  # GB of Qwen3-8B weights in BF16 (the page's math.js, from the vLLM-side model sheet)
print(f"weights only: {w1:.2f} GB per copy, the DPO pair {2 * w1:.2f} GB, with reward and value models also 8B {4 * w1:.2f} GB")
