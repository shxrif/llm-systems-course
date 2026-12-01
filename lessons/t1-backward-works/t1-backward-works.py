# How backward works (lesson 1.2): a tiny network, the backward sweep by hand, and a nudge check. Standard library only.
x, t = [1, 2], 2
W1, b1, w2, b2 = [[0.5, -0.25], [0.75, 0.5]], [0.25, -2.5], [1.5, -1], 0.5   # our toy numbers

def forward(W1, b1, w2, b2):
    z = [W1[i][0] * x[0] + W1[i][1] * x[1] + b1[i] for i in range(2)]
    h = [v if v > 0 else 0 for v in z]                 # ReLU
    y = w2[0] * h[0] + w2[1] * h[1] + b2
    e = y - t
    return z, h, y, e, e * e

z, h, y, e, L = forward(W1, b1, w2, b2)
f2 = lambda v: f"{v:.2f}"; f4 = lambda v: f"{v + 0.0:.4f}"   # + 0.0 turns -0 into 0, as JavaScript prints it
print(f"forward: z = [{', '.join(map(f2, z))}], h = [{', '.join(map(f2, h))}], y = {f4(y)}, loss = {f4(L)}")

gy = 2 * e                                              # start at the loss: dL/dy
gw2 = [gy * v for v in h]; gb2 = gy                     # weight gradient = output gradient x saved input
gh = [gy * w for w in w2]                               # the gradient handed back to h
gz = [g if z[i] > 0 else 0 for i, g in enumerate(gh)]   # ReLU passes it only where z was above zero
gW1 = [[g * v for v in x] for g in gz]; gb1 = gz
print(f"backward: dL/dy = {f4(gy)}, dL/dh = [{', '.join(map(f4, gh))}], dL/dz = [{', '.join(map(f4, gz))}]")

names = ['W1[0][0]', 'W1[0][1]', 'W1[1][0]', 'W1[1][1]', 'b1[0]', 'b1[1]', 'w2[0]', 'w2[1]', 'b2']
vals = [W1[0][0], W1[0][1], W1[1][0], W1[1][1], b1[0], b1[1], w2[0], w2[1], b2]
grads = [gW1[0][0], gW1[0][1], gW1[1][0], gW1[1][1], gb1[0], gb1[1], gw2[0], gw2[1], gb2]
def loss_of(v):
    return forward([[v[0], v[1]], [v[2], v[3]]], [v[4], v[5]], [v[6], v[7]], v[8])[4]
H, worst = 0.001, 0.0
for i, name in enumerate(names):
    up, dn = list(vals), list(vals); up[i] += H; dn[i] -= H
    est = (loss_of(up) - loss_of(dn)) / (2 * H)
    worst = max(worst, abs(est - grads[i]))
    print(f"{name}: backward {f4(grads[i])}, nudge {f4(est)}")
sci = lambda v: f"{v:.2e}"
print(f"largest gap to the nudge estimate: {sci(worst)}; {sum(1 for g in grads if g == 0)} of {len(grads)} gradients are exactly zero")

# One weight used twice: y = w*x0 + w*x1. Its gradient is the sum of the two uses; a second backward adds again.
w = 0.5
gt = 2 * (w * x[0] + w * x[1] - t)
first, second = gt * x[0], gt * x[1]
print(f"one weight used twice: {f4(first)} + {f4(second)} = {f4(first + second)}; backward twice without zeroing: {f4(2 * (first + second))}")

fwd = 2 * 2 + 1 * 2                                     # multiplications in the two linear layers
bwd = 2 * 2 + (1 * 2 + 2 * 1)                           # weights' gradients; the input's gradient only for the second layer
print(f"multiplications in the linear layers: forward {fwd}, backward {bwd}")
kept = 2 + 2 + 2 + 1                                    # x, z, h, e
print(f"kept for backward: {kept} numbers, {kept * 8} for a batch of 8; weights: {len(vals)}")
params = 16381470720 // 2                               # total_size in Qwen3-8B's weight index, 2 bytes per BF16 number
print(f"Qwen3-8B numbers: {params:,}; central nudges for all: {2 * params:,} forward runs")
