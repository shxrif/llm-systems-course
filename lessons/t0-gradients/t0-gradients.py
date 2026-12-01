# Gradients (lesson 0.4): a two-knob bowl, gradient descent at four learning rates, a finite-difference check,
# random directions, and the size of Qwen3-8B's gradient. Standard library only.
import math

a, b, k = 3, 1, 10                      # loss = (w1 - 3)^2 + 10 * (w2 + 1)^2: our toy, not from any model
def loss(w): return (w[0] - a) * (w[0] - a) + k * ((w[1] + b) * (w[1] + b))
def grad(w): return [2 * (w[0] - a), 2 * k * (w[1] + b)]

w0 = [0, 0]
g = grad(w0)
gn = math.sqrt(g[0] * g[0] + g[1] * g[1])
print(f"start (0, 0): loss {loss(w0):.2f}, gradient ({g[0]:.2f}, {g[1]:.2f}), length {gn:.2f}")
first = [w0[0] - 0.05 * g[0], w0[1] - 0.05 * g[1]]
print(f"one step at learning rate 0.05: ({first[0]:.2f}, {first[1]:.2f}), loss {loss(first):.2f}")

for lr in (0.01, 0.05, 0.09, 0.11):
    w = w0[:]
    for _ in range(20):
        g = grad(w)
        w = [w[0] - lr * g[0], w[1] - lr * g[1]]
    print(f"learning rate {lr}: loss after 20 steps = {loss(w):.3f}")

h = 0.001                               # central differences: two loss evaluations per knob
num = []
for i in range(2):
    up = w0[:]; dn = w0[:]
    up[i] += h; dn[i] -= h
    num.append((loss(up) - loss(dn)) / (2 * h))
print(f"central difference at start: ({num[0]:.3f}, {num[1]:.3f}) from {2 * 2} loss evaluations")

x = 7                                   # Park-Miller random numbers, the same as the page's
def nxt():
    global x
    x = x * 48271 % 2147483647
    return x / 2147483647 - 0.5
eps = 0.01
l0 = loss(w0); down = 0; best = -math.inf
for _ in range(200):
    p, q = nxt(), nxt()
    n = math.sqrt(p * p + q * q)
    drop = l0 - loss([eps * p / n, eps * q / n])
    if drop > 0: down += 1
    if drop > best: best = drop
g = grad(w0); gn = math.sqrt(g[0] * g[0] + g[1] * g[1])
gdrop = l0 - loss([-eps * g[0] / gn, -eps * g[1] / gn])
print(f"random directions: 200 tried, {down} go downhill; best drop {best:.4f}, gradient direction drop {gdrop:.4f}")

total_bytes = 16381470720               # metadata.total_size in Qwen3-8B's safetensors index (BF16: 2 bytes per number)
n = total_bytes // 2
print(f"Qwen3-8B: {total_bytes:,} bytes / 2 = {n:,} numbers; one gradient number each = {n * 2:,} bytes in BF16")
print(f"central differences would need 2 x {n:,} = {2 * n:,} loss evaluations")
