# Diffusion and flow on a one-pixel "image" (lesson 11.2): the noise schedule, one training example, and five ways to turn
# noise into a pixel that is dark (-1) or bright (+1). The network is the best possible one, worked out by hand. Standard library only.
import math
T, beta1, betaT = 1000, 0.0001, 0.02
runs, seed, near = 500, 7, 0.1
ex_x0, ex_eps, ex_t = 1, 0.5, 500

beta, ab = [0.0], [1.0]
for t in range(1, T + 1):
    beta.append(beta1 + (betaT - beta1) * (t - 1) / (T - 1))
    ab.append(ab[t - 1] * (1 - beta[t]))

def expo(x):                                   # exp from adds and multiplies, so JavaScript prints the same digits
    if x < -40: return 0.0
    r = x / 64; term = 1.0; s = 1.0
    for k in range(1, 15):
        term = term * r / k; s += term
    for _ in range(6): s = s * s
    return s
def tanh(z):
    e = expo(-2 * abs(z)); v = (1 - e) / (1 + e)
    return -v if z < 0 else v
def clean_guess(x, t): return tanh(math.sqrt(ab[t]) * x / (1 - ab[t]))
def noise_guess(x, t): return (x - math.sqrt(ab[t]) * clean_guess(x, t)) / math.sqrt(1 - ab[t])

print(f"after {T} steps the signal weight is {math.sqrt(ab[T]):.4f} (alpha-bar {ab[T] * 1e5:.3f}e-5)")
for t in (1, 100, 250, 500, 1000):
    print(f"t = {t}: signal {math.sqrt(ab[t]):.4f}, noise {math.sqrt(1 - ab[t]):.4f}")
xt = math.sqrt(ab[ex_t]) * ex_x0 + math.sqrt(1 - ab[ex_t]) * ex_eps
g = noise_guess(xt, ex_t)
print(f"x0 = {ex_x0}, noise = {ex_eps}, t = {ex_t}: x_t = {xt:.4f}, best guess of the noise {g:.4f}, off by {abs(g - ex_eps):.4f}")

state = seed                                   # Park-Miller random numbers, the same as the page's
def normal():
    global state
    s = 0.0
    for _ in range(12):
        state = state * 48271 % 2147483647
        s += state / 2147483647
    return s - 6
z0 = [normal() for _ in range(runs)]

def ddpm():
    out = []
    for z in z0:
        x = z
        for t in range(T, 0, -1):
            e = noise_guess(x, t)
            x = (x - beta[t] / math.sqrt(1 - ab[t]) * e) / math.sqrt(1 - beta[t])
            if t > 1: x += math.sqrt(beta[t]) * normal()
        out.append(x)
    return out
def ddim(n):
    out = []
    for z in z0:
        x = z
        for k in range(n, 0, -1):
            t, tp = T * k // n, T * (k - 1) // n
            h = clean_guess(x, t); e = (x - math.sqrt(ab[t]) * h) / math.sqrt(1 - ab[t])
            x = math.sqrt(ab[tp]) * h + math.sqrt(1 - ab[tp]) * e
        out.append(x)
    return out
def flow(n):
    out = []
    for z in z0:
        x = z
        for k in range(n):
            t = k / n; m = tanh(x * t / ((1 - t) * (1 - t)))
            x += (m - (x - t * m) / (1 - t)) / n
        out.append(x)
    return out
def show(name, n, xs):
    d = [abs(abs(v) - 1) for v in xs]
    print(f"{name}, passes {n}: mean distance to a real value {sum(d) / len(d):.3f}, {sum(1 for v in d if v < near) / len(d) * 100:.1f}% within {near}")
show("DDPM", T, ddpm())
for n in (50, 10, 4, 2, 1): show("DDIM", n, ddim(n))
for n in (50, 10, 4, 2, 1): show("flow", n, flow(n))

side, f = 256, 8                               # our example image and a downsampling factor from the latent diffusion paper
print(f"latent grid {side // f} per side: {side * side // ((side // f) ** 2)} times fewer positions than {side} x {side} pixels")
print(f"with guidance, 50 steps = {50 * 2} passes; {T} steps = {T * 2} passes")
