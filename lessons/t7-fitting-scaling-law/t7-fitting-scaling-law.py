# Fitting a scaling law (lesson 7.2): six noisy pilot runs from a curve with a known floor, a floor search, a hide-one test
# and 200 repeats with fresh noise. Everything is a seeded simulation of our own toy; nothing is a measurement. Standard library only.
import math

E_TRUE, A_TRUE, ALPHA_TRUE = 1.7, 400, 0.34
FIRST, RATIO, COUNT, NOISE, SEED, REPS, FAR_FACTOR = 10_000_000, 2, 6, 0.02, 7, 200, 10
STEP, MARGIN, SHOWN = 20, 0.01, (0, 0.8, 1.4, 1.6, 1.8, 2.0)

x = SEED
def nxt():
    global x
    x = x * 48271 % 2147483647
    return x / 2147483647

true_loss = lambda n: E_TRUE + A_TRUE * n ** -ALPHA_TRUE
sizes = [FIRST * RATIO ** k for k in range(COUNT)]
def noisy():
    return [true_loss(n) * (1 + NOISE * (nxt() - 0.5)) for n in sizes]

def line(xs, ys):
    n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
    slope = sum((a - mx) * (b - my) for a, b in zip(xs, ys)) / sum((a - mx) ** 2 for a in xs)
    return slope, my - slope * mx

def fit_at(N, L, E):
    slope, icpt = line([math.log(n) for n in N], [math.log(l - E) for l in L])
    alpha, A = -slope, math.exp(icpt)
    sse = sum((l - (E + A * n ** -alpha)) ** 2 for n, l in zip(N, L))
    return dict(E=E, alpha=alpha, A=A, gap=math.sqrt(sse / len(N)), sse=sse)

def search(N, L):
    lo = min(L); allf = []; best = None; k = 0
    while k / STEP < lo - MARGIN:
        f = fit_at(N, L, k / STEP); allf.append(f)
        if best is None or f["sse"] < best["sse"]:
            best = f
        k += 1
    return best, allf

predict = lambda f, n: f["E"] + f["A"] * n ** -f["alpha"]
def pick(xs, p):
    return sorted(xs)[math.floor(p * (len(xs) - 1))]

L = noisy()
for n, l in zip(sizes, L):
    print(f"pilot run: N = {n:,}, loss {l:.3f}")

lx = [math.log(n) for n in sizes]
pslope, picpt = line(lx, [math.log(l) for l in L])
local = [(math.log(L[i + 1]) - math.log(L[i])) / (lx[i + 1] - lx[i]) for i in range(COUNT - 1)]
far = sizes[-1] * FAR_FACTOR
plain_far = math.exp(picpt + pslope * math.log(far))
print(f"line with no floor: slope {pslope:.3f}; between neighbours {', '.join(f'{v:.3f}' for v in local)}")

kn = fit_at(sizes, L, E_TRUE)
print(f"floor known (E = {E_TRUE:.2f}): exponent {kn['alpha']:.3f}, A {kn['A']:.1f}, gap {kn['gap']:.3f}")

best, allf = search(sizes, L)
shown = [f for f in allf if any(abs(e - f["E"]) < 1e-9 for e in SHOWN)]
rows = sorted({f["E"]: f for f in shown + [best]}.values(), key=lambda f: f["E"])
for f in rows:
    print(f"floor search: E = {f['E']:.2f}: exponent {f['alpha']:.3f}, A {f['A']:.1f}, gap {f['gap']:.3f}")
print(f"best of {len(allf)} floors: E {best['E']:.2f}, exponent {best['alpha']:.3f}, A {best['A']:.1f}, gap {best['gap']:.3f}")

last = COUNT - 1
hb, _ = search(sizes[:last], L[:last])
hs, hi = line(lx[:last], [math.log(l) for l in L[:last]])
hplain = math.exp(hi + hs * lx[last])
print(f"hide the biggest run (N = {sizes[last]:,}): fit on {last}, floor {hb['E']:.2f}, exponent {hb['alpha']:.3f}; predicts {predict(hb, sizes[last]):.3f}, observed {L[last]:.3f}, truth {true_loss(sizes[last]):.3f}; the no-floor line says {hplain:.3f}")
print(f"{FAR_FACTOR} times the biggest run (N = {far:,}): truth {true_loss(far):.3f}, floor fit {predict(best, far):.3f}, no-floor line {plain_far:.3f}")

al, fl, fp = [], [], []
for _ in range(REPS):
    b, _ = search(sizes, noisy())
    al.append(b["alpha"]); fl.append(b["E"]); fp.append(predict(b, far))
t = lambda xs, fmt: ", ".join(format(pick(xs, p), fmt) for p in (0, 0.5, 1))
print(f"{REPS} repeats, lowest / middle / highest: exponent {t(al, '.3f')}; floor {t(fl, '.2f')}; loss at N = {far:,}: {t(fp, '.3f')}")
