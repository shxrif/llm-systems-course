# Chinchilla (lesson 7.5): IsoFLOP curves on the paper's fitted loss surface, with a little seeded noise. Standard library only.
import math

def count(n):
    if n >= 1e12: return f"{n / 1e12:.2f}".rstrip('0').rstrip('.') + " trillion"
    if n >= 1e9: return f"{n / 1e9:.1f}".rstrip('0').rstrip('.') + " billion"
    return f"{n / 1e6:.0f} million"

E, A, B, alpha, beta = 1.69, 406.4, 410.7, 0.34, 0.28      # the paper's own fit (approach 3), as printed
SIX = 6                                                      # C = 6 N D
loss = lambda n, d: E + A / n ** alpha + B / d ** beta

for name, n, d in (("Gopher", 280e9, 300e9), ("Chinchilla", 70e9, 1.4e12)):
    print(f"{name}: {SIX} x {count(n)} x {count(d)} = {SIX * n * d:.2e} FLOPs, {d / n:.2f} tokens per parameter")

def parabola(xs, ys):                                        # least-squares y = c0 + c1 x + c2 x^2 (Cramer's rule)
    S = [sum(x ** p for x in xs) for p in range(5)]
    T = [sum(x ** p * y for x, y in zip(xs, ys)) for p in range(3)]
    det = lambda m: m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    M = [[S[0], S[1], S[2]], [S[1], S[2], S[3]], [S[2], S[3], S[4]]]
    col = lambda k: [[T[i] if j == k else M[i][j] for j in range(3)] for i in range(3)]
    D = det(M)
    return [det(col(k)) / D for k in range(3)]

def slope(xs, ys):
    n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)

x = 7                                                        # Park-Miller random numbers, the same as the page's
budgets, n0, sizes, noise, side = (1e19, 1e20, 1e21), 3e7, 11, 0.003, 2
stars = []
for C in budgets:
    pts = []
    for j in range(sizes):
        n = n0 * 2 ** j; d = C / (SIX * n)
        x = x * 48271 % 2147483647
        u = x / 2147483647 * 2 - 1
        pts.append((n, d, loss(n, d) * (1 + noise * u)))
    best = min(range(sizes), key=lambda j: pts[j][2])
    win = pts[max(0, best - side): min(sizes - 1, best + side) + 1]
    nc = pts[best][0]
    _, c1, c2 = parabola([math.log(p[0] / nc) for p in win], [p[2] for p in win])
    ns = nc * math.exp(-c1 / (2 * c2)); ds = C / (SIX * ns)
    stars.append((C, ns, ds))
    print(f"budget {C:.0e}: lowest of {sizes} sizes is {count(nc)}; parabola gives N = {count(ns)}, D = {count(ds)}, {ds / ns:.1f} tokens per parameter")
lc = [math.log(c) for c, _, _ in stars]
print(f"straight line in log-log: N grows as C^{slope(lc, [math.log(n) for _, n, _ in stars]):.3f}, D as C^{slope(lc, [math.log(d) for _, _, d in stars]):.3f}")
print(f"calculus on the same surface: N as C^{beta / (alpha + beta):.3f}, D as C^{alpha / (alpha + beta):.3f}")

C = SIX * 280e9 * 300e9                                      # Gopher's budget
n = math.sqrt(C / (SIX * 20))
print(f"20 tokens per parameter at Gopher's budget: N = {count(n)}, D = {count(20 * n)}")
for r in ((0.4e9, 8.0e9, 7.7e9, 9.2e9), (1e9, 20.2e9, 20.0e9, 27.1e9), (10e9, 205.1e9, 219.5e9, 410.1e9)):
    print(f"{count(r[0])} model: tokens per parameter {r[1] / r[0]:.2f} (approach 1), {r[2] / r[0]:.2f} (approach 2), {r[3] / r[0]:.2f} (approach 3)")
print(f"ten times the budget: Chinchilla's exponents give x{10 ** 0.5:.2f} model and data; Kaplan et al.'s give x{10 ** 0.73:.2f} model, x{10 ** 0.27:.2f} data")
