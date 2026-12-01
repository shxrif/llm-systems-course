# RoPE (lesson 2.10): rotate each pair of numbers of q and k by position times an angle, and see that the score depends only on the
# distance. A toy head of size 4 with whole-number q and k, then the angles of Qwen3-8B. Standard library only.
import math

MUL, MOD = 48271, 2147483647                         # Park-Miller random numbers, the same as the page's
def lcg(seed):
    x = seed
    def nxt():
        nonlocal x
        x = x * MUL % MOD
        return x
    return nxt

def dot(a, b): return sum(v * b[i] for i, v in enumerate(a))
def f(x, d): return f"{x + 0:.{d}f}"
def fmt_int(n): return f"{n:,}"

DIM, BASE, SEED, FAR, MAX_DIST = 4, 100, 11, 1000, 8
SAME = [(3, 0), (10, 7), (40, 37), (1000, 997)]
def thetas(dim, base): return [base ** (-(2 * i) / dim) for i in range(dim // 2)]

def rot_adjacent(v, pos, th):                        # pair i = (v[2i], v[2i+1]), the paper's layout
    out = []
    for i, t in enumerate(th):
        c, s, x, y = math.cos(pos * t), math.sin(pos * t), v[2 * i], v[2 * i + 1]
        out += [x * c - y * s, x * s + y * c]
    return out

def rot_halves(v, pos, th):                          # pair i = (v[i], v[i + dim/2]), the layout of rotate_half
    h = len(v) // 2
    out = [0.0] * len(v)
    for i, t in enumerate(th):
        c, s, x, y = math.cos(pos * t), math.sin(pos * t), v[i], v[i + h]
        out[i], out[i + h] = x * c - y * s, x * s + y * c
    return out

def to_halves(v): return [x for j, x in enumerate(v) if j % 2 == 0] + [x for j, x in enumerate(v) if j % 2 == 1]

nxt = lcg(SEED)
draw = lambda: nxt() % 7 - 3
q = [draw() for _ in range(DIM)]
k = [draw() for _ in range(DIM)]
th = thetas(DIM, BASE)
score = lambda m, n: dot(rot_adjacent(q, m, th), rot_adjacent(k, n, th))
score_h = lambda m, n: dot(rot_halves(to_halves(q), m, th), rot_halves(to_halves(k), n, th))
ab = [(q[2 * i] * k[2 * i] + q[2 * i + 1] * k[2 * i + 1], q[2 * i + 1] * k[2 * i] - q[2 * i] * k[2 * i + 1]) for i in range(DIM // 2)]
closed = lambda d: sum(a * math.cos(d * t) - b * math.sin(d * t) for (a, b), t in zip(ab, th))
curve = [score(d, 0) for d in range(MAX_DIST + 1)]
q_far = rot_adjacent(q, FAR, th)

print(f"toy head of size {DIM}: {DIM // 2} pairs, base {BASE}, angle per token {' '.join(f(x, 3) for x in th)}")
print(f"q {' '.join(map(str, q))} | k {' '.join(map(str, k))} | q.k with no rotation {dot(q, k)}")
for m, n in SAME:
    print(f"positions {m} and {n} (distance {m - n}): score {f(score(m, n), 6)}")
print(f"score by distance 0 to {MAX_DIST}: {' '.join(f(c, 3) for c in curve)}")
print(f"closed form (a cos - b sin per pair) vs direct: largest difference {f(max(abs(c - closed(d)) for d, c in enumerate(curve)), 6)}")
print(f"length of q squared: {dot(q, q)} before, {f(dot(q_far, q_far), 6)} after rotation to position {FAR}")
print(f"pairs (2i, 2i+1) vs halves (i, i+{DIM // 2}): largest score difference {f(max(abs(score_h(d + 5, 5) - score(d + 5, 5)) for d in range(MAX_DIST + 1)), 6)}")

head_dim, theta, max_pos = 128, 1000000, 40960       # from Qwen3-8B's config.json
pairs = head_dim // 2
ang = thetas(head_dim, theta)
wave = [2 * math.pi / t for t in ang]
full = sum(1 for w in wave if w <= max_pos)
print(f"Qwen3-8B: head size {head_dim} = {pairs} pairs, base {fmt_int(theta)}; angle per token {f(ang[0], 6)} (pair 0) down to {f(ang[-1], 8)} (pair {pairs - 1})")
print(f"one full turn takes {f(wave[0], 2)} tokens for pair 0 and {fmt_int(round(wave[-1]))} tokens for pair {pairs - 1}")
print(f"within {fmt_int(max_pos)} tokens: {full} pairs turn at least once, {pairs - full} do not; pair {pairs - 1} turns {f(max_pos * ang[-1] / (2 * math.pi), 4)} of a turn")
