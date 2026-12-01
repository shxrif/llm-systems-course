# Lesson 10.3: an arena and a judge, both made up. Four models with known strengths vote one-on-one; a toy judge has a first-slot bonus and a length bonus.
# Random numbers: Park-Miller, x = x * 48271 % 2147483647, the same as the page's. Nothing here ran on a GPU or tested a real model.
from math import exp, log, log10

NAMES = "ABCD"
XI = [0, 0.5, 1.0, 1.2]                          # true strengths (Bradley-Terry scale)
M = 4

def rng(seed):
    s = [seed]
    def nxt(m):
        s[0] = s[0] * 48271 % 2147483647
        return s[0] % m
    return nxt

nxt = rng(7)
votes = []
for _ in range(600):
    i = nxt(M); j = (i + 1 + nxt(M - 1)) % M; u = nxt(1000000)
    p = 1 / (1 + exp(XI[j] - XI[i]))             # chance that i beats j
    votes.append((i, j) if u < p * 1000000 else (j, i))   # (winner, loser)

def counts(vs):
    n = [[0] * M for _ in range(M)]; w = [[0] * M for _ in range(M)]
    for a, b in vs:
        n[a][b] += 1; n[b][a] += 1; w[a][b] += 1
    return n, w

def elo(vs):
    r = [1000.0] * M
    for a, b in vs:
        e = 1 / (1 + 10 ** ((r[b] - r[a]) / 400))
        r[a] += 32 * (1 - e); r[b] -= 32 * (1 - e)
    return r

def bt(n, w, iters):
    p = [1.0] * M
    for _ in range(iters):
        q = []
        for i in range(M):
            wins = den = 0
            for j in range(M):
                if j != i: wins += w[i][j]; den += n[i][j] / (p[i] + p[j])
            q.append(wins / den)
        g = exp(sum(log(v) for v in q) / M)
        p = [v / g for v in q]
    return [400 * log10(v) for v in p]

wins = [0] * M; games = [0] * M
for a, b in votes: wins[a] += 1; games[a] += 1; games[b] += 1
print(f"votes: {len(votes)}; wins A B C D: {' '.join(map(str, wins))}; battles {' '.join(map(str, games))}")
f, r = elo(votes), elo(votes[::-1])
print(f"Elo, votes in order: {' '.join(f'{v:.1f}' for v in f)}")
print(f"Elo, votes reversed: {' '.join(f'{v:.1f}' for v in r)}")
print(f"largest difference between the two orders: {max(abs(a - b) for a, b in zip(f, r)):.1f} points")
n, w = counts(votes)
fit = bt(n, w, 300)
tr = [400 * x / log(10) for x in XI]; mu = sum(tr) / M; tr = [v - mu for v in tr]
print(f"Bradley-Terry: {' '.join(f'{v:.1f}' for v in fit)} (true {' '.join(f'{v:.1f}' for v in tr)})")
runs = []
for _ in range(200):
    pick = [votes[nxt(len(votes))] for _ in range(len(votes))]
    runs.append(bt(*counts(pick), 100))
bands = []
for i in range(M):
    s = sorted(rr[i] for rr in runs); bands.append((s[5], s[194]))
print("bootstrap bands: " + ", ".join(f"{NAMES[i]} {lo:.1f} to {hi:.1f}" for i, (lo, hi) in enumerate(bands)))
print(f"D above C in {sum(rr[3] > rr[2] for rr in runs) / 200 * 100:.0f}% of 200 refits; they met in {n[2][3]} votes, D won {w[3][2]}")

# the judge: each pair has two answers with a quality (the truth) and a length in words; the judge scores quality + bonuses + noise
nxt = rng(11)
rows = []
for _ in range(1000):
    qa, qb = nxt(1000), nxt(1000); la, lb = 100 + nxt(301), 100 + nxt(301)
    rows.append((qa, qb, la, lb, [nxt(401) - 200 for _ in range(4)]))

def stats(rs, pos, lw):
    first = right1 = cons = rcons = longer = unequal = lw_n = lw_pick = 0
    for qa, qb, la, lb, nz in rs:
        a1 = qa + lw * la + nz[0] + pos; b1 = qb + lw * lb + nz[1]       # order 1: A first
        b2 = qb + lw * lb + nz[3] + pos; a2 = qa + lw * la + nz[2]       # order 2: B first
        v1, v2, truth = a1 > b1, a2 > b2, qa > qb
        first += (1 if v1 else 0) + (0 if v2 else 1)
        right1 += v1 == truth
        if v1 == v2: cons += 1; rcons += v1 == truth
        if la != lb:
            unequal += 1; a_longer = la > lb; longer += v1 == a_longer
            if a_longer != truth: lw_n += 1; lw_pick += v1 == a_longer
    n = len(rs)
    return (f"picks first slot {first / (2 * n) * 100:.1f}%, same verdict in both orders {cons / n * 100:.1f}%, right when it agrees {rcons / cons * 100:.1f}%, "
            f"right in one order {right1 / n * 100:.1f}%, picks the longer {longer / unequal * 100:.1f}%, longer-but-worse wins {lw_pick / lw_n * 100:.1f}%")
for name, pos, lw in (("none", 0, 0), ("position", 150, 0), ("length", 0, 2)):
    print(f"judge {name}: {stats(rows, pos, lw)}")
near = [r for r in rows if abs(r[2] - r[3]) <= 30]
for name, pos, lw in (("none", 0, 0), ("length", 0, 2)):
    print(f"judge {name}, similar length only ({len(near)} pairs): {stats(near, pos, lw)}")
