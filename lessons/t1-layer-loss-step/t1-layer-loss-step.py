# One training step (lesson 1.1): a layer with 2 inputs and 3 outputs, six examples, a loss, a backward pass and an update.
# Then 30 steps, a gradient check, a run that forgets to reset gradients, a long run with held-out examples, and the size of Qwen3-8B's last layer.
# Standard library only. All data is made up for teaching.
import math

X = [[1.0, 0.2], [0.8, -0.1], [0.1, 1.0], [-0.2, 0.9], [-1.0, -0.8], [-0.9, -1.1]]
Y = [0, 0, 1, 1, 2, 2]
LR, STEPS, SEED = 0.5, 30, 12345

x = SEED                                 # Park-Miller random numbers, the same as the page's
def nxt():
    global x
    x = x * 48271 % 2147483647
    return x / 2147483647

W = [[(nxt() - 0.5) * 0.6 for _ in range(2)] for _ in range(3)]   # 3 x 2 weights
b = [0.0, 0.0, 0.0]
P0 = (W, b)

def forward(p):
    W, b = p
    return [[sum(W[c][j] * xi[j] for j in range(2)) + b[c] for c in range(3)] for xi in X]
def softmax(z):
    m = max(z); e = [math.exp(v - m) for v in z]; t = sum(e)
    return [v / t for v in e]
def loss(p):
    return -sum(math.log(softmax(z)[Y[i]]) for i, z in enumerate(forward(p))) / len(X)
def right(p):
    return sum(1 for i, z in enumerate(forward(p)) if z.index(max(z)) == Y[i])
def backward(p):                          # gradient of the logits = (p - one-hot) / batch size
    gW = [[0.0, 0.0] for _ in range(3)]; gb = [0.0, 0.0, 0.0]
    for i, z in enumerate(forward(p)):
        pr = softmax(z)
        for c in range(3):
            d = (pr[c] - (1 if c == Y[i] else 0)) / len(X)
            for j in range(2):
                gW[c][j] += d * X[i][j]
            gb[c] += d
    return (gW, gb)
def flat(g): return [v for r in g[0] for v in r] + list(g[1])
def length(g): return math.sqrt(sum(v * v for v in flat(g)))
def step(p, g):
    return ([[p[0][c][j] - LR * g[0][c][j] for j in range(2)] for c in range(3)], [p[1][c] - LR * g[1][c] for c in range(3)])
def v3(v): return "(" + ", ".join(f"{u:.3f}" for u in v) + ")"

g0 = backward(P0)
print(f"start: loss {loss(P0):.3f} (even guessing is {math.log(3):.3f}), {right(P0)} of 6 right, gradient length {length(g0):.3f}")
z = forward(P0)[0]
print(f"example 1: logits {v3(z)}, probabilities {v3(softmax(z))}")
P1 = step(P0, g0)
print(f"one step at learning rate {LR}: loss {loss(P1):.3f}, {right(P1)} of 6 right, gradient length {length(backward(P1)):.3f}")

h = 0.00001                               # nudge each of the 9 knobs up and down and re-measure the loss
base = [v for r in P0[0] for v in r] + P0[1]; gflat = flat(g0); agree = 0
def with_knob(k, v):
    a = base[:]; a[k] = v
    return ([a[0:2], a[2:4], a[4:6]], a[6:9])
for k in range(9):
    est = (loss(with_knob(k, base[k] + h)) - loss(with_knob(k, base[k] - h))) / (2 * h)
    if abs(est - gflat[k]) < 0.0001: agree += 1
print(f"nudge check: {agree} of 9 slopes agree within 0.0001")

def train(reset):
    p = P0; acc = None; ls = [loss(p)]; ns = []
    for _ in range(STEPS):
        g = backward(p)
        acc = g if (reset or acc is None) else ([[acc[0][c][j] + g[0][c][j] for j in range(2)] for c in range(3)], [acc[1][c] + g[1][c] for c in range(3)])
        ns.append(length(acc)); p = step(p, acc); ls.append(loss(p))
    return p, ls, ns
pg, lg, ng = train(True)
pf, lf, nf = train(False)
print("loss after steps 0, 1, 5, 10, 20, 30: " + ", ".join(f"{lg[t]:.3f}" for t in (0, 1, 5, 10, 20, 30)))
print(f"after {STEPS} steps: {right(pg)} of 6 right")
print(f"forgotten reset: gradient length at step 10 is {nf[9]:.3f}, with the reset {ng[9]:.3f}")

# held-out examples (invented; the last one sits among class B's examples but is labelled A) and a long run
XV = [[0.7, 0.1], [0.1, 0.9], [-0.6, -0.7], [-0.1, 0.4]]; YV = [0, 1, 2, 0]; LONG = 1000
def loss_on(p, X, Y):
    W, b = p
    zs = [[sum(W[c][j] * xi[j] for j in range(2)) + b[c] for c in range(3)] for xi in X]
    return -sum(math.log(softmax(z)[Y[i]]) for i, z in enumerate(zs)) / len(X)
p = P0; tr = [loss(p)]; va = [loss_on(p, XV, YV)]
for _ in range(LONG):
    p = step(p, backward(p)); tr.append(loss(p)); va.append(loss_on(p, XV, YV))
best = va.index(min(va))
print(f"long run: training loss {tr[0]:.3f} to {tr[LONG]:.3f} over {LONG} steps")
print(f"validation loss: lowest {va[best]:.3f} at step {best}, {va[LONG]:.3f} at step {LONG}")

total = 16381470720; n = total // 2; head = 4096 * 151936
print(f"Qwen3-8B last layer: 4,096 x 151,936 = {head:,} knobs, {head / n * 100:.1f}% of {n:,}")
