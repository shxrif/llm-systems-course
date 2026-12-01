# Logs and power laws (lesson 0.8): logs, a toy power law, Kaplan et al.'s fitted line, a noisy fit and a bent line. Standard library only.
import math

print("log10: " + ", ".join(f"{x:,} -> {round(math.log10(x))}" for x in (1, 10, 100, 1000, 10000, 1000000)))
print(f"log10(100 x 1,000) = log10(100,000) = {math.log10(100000):.3f}; log10(100) + log10(1,000) = {math.log10(100) + math.log10(1000):.3f}")

# our toy power law: y = 100 * x^-0.5, x multiplied by 4 each step
A, p, ratio = 100, -0.5, 4
pts = [(ratio ** k, A * (ratio ** k) ** p) for k in range(6)]
for x, y in pts:
    print(f"x = {x:,}, y = {y:g}: log10 x = {math.log10(x):.3f}, log10 y = {math.log10(y):.3f}")
(x1, y1), (x2, y2) = pts[0], pts[-1]
print(f"toy slope on the log-log line: {(math.log10(y2) - math.log10(y1)) / (math.log10(x2) - math.log10(x1)):.3f}")

# Kaplan et al. (arXiv 2001.08361) Table 4: alpha_N = 0.076, N_c = 8.8 x 10^13 non-embedding parameters
alpha, nc = 0.076, 8.8e13
loss = lambda n: (nc / n) ** alpha
grid = [1e6, 1e7, 1e8, 1e9]
for n in grid:
    print(f"N = {int(n):,}: loss {loss(n):.3f}, log10 N {math.log10(n):.3f}, log10 loss {math.log10(loss(n)):.3f}")
print(f"slope between the first and last size: {(math.log10(loss(grid[-1])) - math.log10(loss(grid[0]))) / (math.log10(grid[-1]) - math.log10(grid[0])):.3f}")
print(f"x10 parameters: loss x {10 ** -alpha:.3f}; x2 parameters: loss x {2 ** -alpha:.3f}; half the loss needs x{round(2 ** (1 / alpha)):,} parameters")

# noisy points, fitted as a line in log space (Park-Miller random numbers, the same as the page's)
x = 7
def nxt():
    global x
    x = x * 48271 % 2147483647
    return x / 2147483647
data = []
for k in range(11):
    xv = 2 ** k
    data.append((xv, A * xv ** p * (1 + 0.2 * (nxt() - 0.5))))
lx = [math.log(a) for a, _ in data]; ly = [math.log(b) for _, b in data]
mx = sum(lx) / len(lx); my = sum(ly) / len(ly)
slope = sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)
print(f"fit on {len(data)} noisy points: exponent {slope:.3f}, c {math.exp(my - slope * mx):.2f}")

# a floor bends the line: y = 2 + 100 * x^-0.5
fl = [(ratio ** k, 2 + A * (ratio ** k) ** p) for k in range(6)]
loc = [(math.log(fl[i + 1][1]) - math.log(fl[i][1])) / (math.log(fl[i + 1][0]) - math.log(fl[i][0])) for i in range(5)]
print("local slopes with a floor: " + ", ".join(f"{s:.3f}" for s in loc))
lx = [math.log(a) for a, _ in fl]; ly = [math.log(b) for _, b in fl]
mx = sum(lx) / len(lx); my = sum(ly) / len(ly)
print(f"one line through all six: slope {sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx):.3f}")
