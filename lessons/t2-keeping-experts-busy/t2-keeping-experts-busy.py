# Keeping experts busy (lesson 2.16): a small seeded router that learns while it trains, with and without a balance loss and
# a capacity limit. Ours, not a real training run. Standard library only. Park-Miller random numbers, the same as the page's.
import math

def pc(v):
    # percent with one decimal, halves rounded up (the page does the same)
    return f"{math.floor(v * 1000 + 0.5) / 10:.1f}"

d, E, T, steps, lr, tau, floor = 8, 8, 128, 60, 0.3, 200, 0.05
seed, wInit, tScale, shift, alpha, cfTrain = 7, 0.1, 4, 0.5, 1, 1.25
CFS = (1, 1.25, 2)
SHOW = (1, 10, 20, 30, 40, 50, 60)

def train(a, cf):
    x = seed
    def draw():
        nonlocal x
        x = x * 48271 % 2147483647
        return x / 2147483647 - 0.5
    W = [[draw() * wInit for _ in range(E)] for _ in range(d)]
    n = [0] * E
    cap = math.floor(T / E * cf) if cf else float("inf")
    history, last = [], None
    for _ in range(steps):
        toks = [[draw() * tScale + shift for _ in range(d)] for _ in range(T)]
        pr, pick = [], []
        for t in toks:
            lg = []
            for e in range(E):
                s = 0
                for i in range(d):
                    s += t[i] * W[i][e]
                lg.append(s)
            m = max(lg)
            ex = [math.exp(v - m) for v in lg]
            z = 0
            for v in ex:
                z += v
            p = [v / z for v in ex]
            pr.append(p)
            pick.append(p.index(max(p)))
        cnt = [0] * E
        kept = []
        for e in pick:
            kept.append(cnt[e] < cap)
            cnt[e] += 1
        f, P = [0] * E, [0] * E
        for e in pick:
            f[e] += 1
        f = [v / T for v in f]
        for p in pr:
            for i, v in enumerate(p):
                P[i] += v / T
        fp = 0
        for e in range(E):
            fp += f[e] * P[e]
        g = [[0] * E for _ in range(d)]
        for k, t in enumerate(toks):
            e, p = pick[k], pr[k]
            if kept[k]:
                q = 1 - math.exp(-n[e] / tau) + floor
                for j in range(E):
                    c = ((1 if j == e else 0) - p[j]) * q * lr
                    for i in range(d):
                        g[i][j] += t[i] * c / T
            if a:
                for j in range(E):
                    c = -a * E * p[j] * (f[j] - fp) * lr / T
                    for i in range(d):
                        g[i][j] += t[i] * c
        for i in range(d):
            for j in range(E):
                W[i][j] += g[i][j]
        for k, e in enumerate(pick):
            if kept[k]:
                n[e] += 1
        history.append(max(f))
        last = dict(f=f, P=P, counts=cnt, loss=E * fp, dropped=sum(1 for v in kept if not v) / T)
    mean = sum(last["P"]) / E
    cv2 = sum((v - mean) ** 2 for v in last["P"]) / E / (mean * mean)
    last.update(history=history, cv2=cv2, starved=sum(1 for v in last["f"] if v < 1 / E / 2), busiest=max(last["f"]))
    return last

runs = {"no balancing": train(0, 0), "balance loss": train(alpha, 0), "capacity only": train(0, cfTrain)}
for name, r in runs.items():
    print(f"toy run {name}: busiest {pc(r['busiest'])}%, starved {r['starved']}, balance loss {r['loss']:.3f}, importance cv2 {r['cv2']:.3f}, picks {r['counts']}")
for name, r in runs.items():
    print(f"toy busiest share, {name}: " + ", ".join(pc(r["history"][s - 1]) for s in SHOW))

def dropped(counts, cf):
    return sum(max(0, c - math.floor(T / E * cf)) for c in counts) / T
for cf in CFS:
    slots = math.floor(T / E * cf) * E
    print(f"capacity {cf:g}: no-loss router drops {pc(dropped(runs["no balancing"]["counts"], cf))}%, balanced router drops {pc(dropped(runs["balance loss"]["counts"], cf))}%, {slots} slots for {T} tokens ({slots - T} padding)")
print(f"capacity-only run: dropped {pc(runs["capacity only"]["dropped"])}% of the last batch")

def loss(tpe, P):
    return sum(row[e] * P[e] for row in tpe for e in range(len(P))) * len(P)
for K in (1, 2):
    print(f"balance loss, perfectly even, {K} picks per token: {loss([[1 / E] * E] * K, [1 / E] * E):.3f}")
print(f"balance loss, one expert takes everything: {loss([[1] + [0] * (E - 1)], [1] + [0] * (E - 1)):.3f}")

tokens = 4096
for name, (EE, K) in {"Mixtral 8x7B": (8, 2), "Qwen3-30B-A3B": (128, 8)}.items():
    share = tokens * K / EE
    print(f"{name}, {tokens} tokens: even share {share:.0f} per expert, capacity at 1.25 = {math.floor(share * 1.25)}")
