# Polysemantic neurons (lesson 9.11): a tiny layer where 6 features share 3 neurons, and what a label for each neuron really covers.
# Our own toy, not a trained model: random feature directions, seeded with Park-Miller. Standard library only.
import math
D, K, N, P_ON, TOP, THR, SEED = 3, 6, 5000, 0.05, 20, 0.3, 3
FEATURES = 'ABCDEF'

def corr(a, b):                                   # correlation of two lists; None if one never changes
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    c = va = vb = 0.0
    for p, q in zip(a, b):
        c += (p - ma) * (q - mb); va += (p - ma) ** 2; vb += (q - mb) ** 2
    return None if va == 0 or vb == 0 else c / math.sqrt(va * vb)

def neuron(V, S, i):
    h = [max(0.0, sum(v[i] * a[j] for j, v in enumerate(V))) for a in S]      # ReLU of the weighted sum
    w = [v[i] for v in V]
    prim = 0
    for j, x in enumerate(w):
        if x > w[prim]: prim = j
    drivers = [j for j, x in enumerate(w) if x > THR]
    firing = [n for n in range(len(S)) if h[n] >= THR]
    top = sorted(range(len(S)), key=lambda n: (-h[n], n))[:TOP]
    share = lambda lst: sum(S[n][prim] for n in lst) / len(lst) if lst else None
    return dict(i=i, prim=prim, drivers=drivers, firing=len(firing), top=share(top), fire=share(firing),
                alone=corr([a[prim] for a in S], h), union=corr([1 if any(a[j] for j in drivers) else 0 for a in S], h))

def make(seed):
    x = seed
    def u():
        nonlocal x
        x = x * 48271 % 2147483647
        return x / 2147483647
    V = []
    for _ in range(K):
        v = [2 * u() - 1 for _ in range(D)]
        length = math.sqrt(sum(a * a for a in v))
        V.append([a / length for a in v])
    S = [[1 if u() < P_ON else 0 for _ in range(K)] for _ in range(N)]
    return V, S, [neuron(V, S, i) for i in range(D)]

V, S, neurons = make(SEED)
print(f"inputs with 0, 1, 2, 3 or more features on: " + ", ".join(f"{sum(1 for a in S if min(3, sum(a)) == c):,}" for c in range(4)))
for r in neurons:
    print(f"neuron {r['i'] + 1} (label {FEATURES[r['prim']]}): drivers {len(r['drivers'])}; top {TOP}: {r['top'] * 100:.0f}% have {FEATURES[r['prim']]} on; "
          f"all {r['firing']:,} firing inputs: {r['fire'] * 100:.0f}%; correlation {r['alone']:.2f} alone, {r['union']:.2f} with all drivers")

I = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]             # one neuron per feature: the labels are exact
Si = [a[:D] for a in S]
print("one neuron per feature: correlations " + ", ".join(f"{neuron(I, Si, i)['alone']:.2f}" for i in range(D)))

rows = []
for sd in range(1, 101):
    for r in make(sd)[2]:
        if len(r['drivers']) >= 2 and r['fire'] is not None and r['alone'] is not None and r['union'] is not None:
            rows.append(r)
mean = lambda f: sum(f(r) for r in rows) / len(rows)
print(f"seeds 1 to 100: {len(rows)} neurons with two or more drivers; top examples beat the whole range in {sum(1 for r in rows if r['top'] > r['fire'])}; "
      f"mean share {mean(lambda r: r['top']) * 100:.0f}% top vs {mean(lambda r: r['fire']) * 100:.0f}% all firing; "
      f"mean correlation {mean(lambda r: r['alone']):.2f} alone vs {mean(lambda r: r['union']):.2f} with drivers")
