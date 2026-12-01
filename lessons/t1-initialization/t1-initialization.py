# Initialization (lesson 1.9): a stack of equal-width layers with different starting weight sizes. We measure the mean square
# of the signal after each layer and compare it with the prediction (n x Var(W) per layer, halved after a ReLU).
# Standard library only; no PyTorch is run here.
import math
width, depth, batch, seed = 128, 20, 16, 1
show = (1, 5, 10, 20)
cases = [
    ('std 1.0, linear', False, lambda n: 1.0),
    ('std 0.02, linear', False, lambda n: 0.02),
    ('Xavier, linear', False, lambda n: math.sqrt(2 / (n + n))),
    ('Xavier, ReLU', True, lambda n: math.sqrt(2 / (n + n))),
    ('He, ReLU', True, lambda n: math.sqrt(2 / n)),
]

def sci(x):
    m, e = f"{x:.1e}".split('e')
    return f"{m}e{'-' if int(e) < 0 else '+'}{abs(int(e)):02d}"

def run(relu, std_fn, sd=seed):
    state = [sd]
    def u():
        state[0] = state[0] * 48271 % 2147483647   # Park-Miller
        return state[0] / 2147483647
    r3 = math.sqrt(3); std = std_fn(width); a = std * r3
    H = [[r3 * (2 * u() - 1) for _ in range(width)] for _ in range(batch)]
    ms = lambda M: sum(e * e for v in M for e in v) / (batch * width)
    m0 = ms(H); measured = []
    for k in range(1, depth + 1):
        W = [[a * (2 * u() - 1) for _ in range(width)] for _ in range(width)]
        Y = [[_dot(w, h) for w in W] for h in H]
        measured.append(ms(Y))
        H = [[e if e > 0 else 0 for e in y] for y in Y] if relu else Y
    first = width * std * std; g = 0.5 * first if relu else first
    return std, m0, first, g, measured

def _dot(w, h):
    s = 0
    for j in range(width):
        s += w[j] * h[j]
    return s

res = [(name, run(relu, fn)) for name, relu, fn in cases]
print(f"net: width {width}, depth {depth}, {batch} input vectors, mean square in = {res[0][1][1]:.4f}")
for name, (std, m0, first, g, measured) in res:
    print(f"{name}: std {std:.4f}, n x Var(W) = {first:.4f}, per layer {g:.4f}")
    print(f"  layer {', '.join(map(str, show))} measured = {', '.join(sci(measured[k - 1]) for k in show)}")
    print(f"  layer {', '.join(map(str, show))} predicted = {', '.join(sci(m0 * first * g ** (k - 1)) for k in show)}")
ratios = []
for sd in range(1, 9):
    std, m0, first, g, measured = run(True, cases[4][2], sd)
    ratios.append(measured[depth - 1] / (m0 * first * g ** (depth - 1)))
print(f"He, ReLU, {len(ratios)} seeds: measured / predicted at layer {depth} from {min(ratios):.2f} to {max(ratios):.2f}; below one in {sum(r < 1 for r in ratios)} of {len(ratios)}")
hidden, inter, fixed = 4096, 12288, 0.02
print(f"Qwen3-8B shapes: Xavier std {math.sqrt(2 / (hidden + inter)):.4f}, He std {math.sqrt(2 / hidden):.4f}, fixed std {fixed}; n x Var(W) = {hidden * fixed * fixed:.4f} and {inter * fixed * fixed:.4f}")
