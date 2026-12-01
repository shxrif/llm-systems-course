# Kaplan et al. 2020 (lesson 7.4): what their Table 5 asks for, tokens per parameter, GPT-3's budget, and a noisy fit. Standard library only.
import math

pN, pD, Ne, De = 0.73, 0.27, 1.3e9, 2e10          # Table 5: N = Ne * Cmin^0.73 (parameters), D = De * Cmin^0.27 (tokens), Cmin in PF-days
PFDAY = 1e15 * 24 * 3600                           # one PF-day in floating-point operations
def big(n):
    return f"{n / 1e12:.1f} T" if n >= 1e12 else f"{n / 1e9:.1f} B" if n >= 1e9 else f"{n / 1e6:.1f} M"
n_opt = lambda c: Ne * c ** pN
d_opt = lambda c: De * c ** pD

print(f"x10 budget: model x {10 ** pN:.2f}, data x {10 ** pD:.2f}; exponents add to {pN + pD:.2f}")
for c in (1, 10, 100, 1000, 10000):
    print(f"budget {c:,} PF-days: N = {big(n_opt(c))}, D = {big(d_opt(c))}, {d_opt(c) / n_opt(c):.1f} tokens per parameter")

gn, gd, cn, cd = 175e9, 300e9, 70e9, 1.4e12      # Table 1 of Hoffmann et al.: GPT-3 and Chinchilla
c = 6 * gn * gd / PFDAY
print(f"GPT-3: 6 x N x D = {c:,.0f} PF-days, Cmin = {c / 2:,.0f}; Table 5 would give N = {big(n_opt(c / 2))}, D = {big(d_opt(c / 2))}, {d_opt(c / 2) / n_opt(c / 2):.1f} tokens per parameter")
print(f"tokens per parameter: GPT-3 {gd / gn:.1f}, Chinchilla {cd / cn:.1f}")

for n in (1e8, 1e9, 1.5e9, gn):
    d = 5e3 * n ** 0.74
    print(f"overfitting rule at N = {big(n)}: D = {big(d)}, {d / n:.1f} tokens per parameter")
print(f"x8 model size: data x {8 ** 0.74:.2f}")

# noisy sizes on the frontier at 8 budgets (Park-Miller random numbers, the same as the page's)
x = 11
pts = []
for k in range(8):
    x = x * 48271 % 2147483647
    pts.append((k, math.log10(n_opt(10 ** k) * (1 + 0.3 * (2 * (x / 2147483647) - 1)))))
def slope(p):
    mx = sum(a for a, _ in p) / len(p); my = sum(b for _, b in p) / len(p)
    return sum((a - mx) * (b - my) for a, b in p) / sum((a - mx) ** 2 for a, _ in p)
print(f"fitted exponent from all 8 budgets: {slope(pts):.3f}; from the 3 smallest: {slope(pts[:3]):.3f}; the true one is {pN}")
