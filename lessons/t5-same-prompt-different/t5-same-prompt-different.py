# Same prompt, different answer (lesson 5.11a): adding in different orders, one token's dot products with two reduction orders,
# and where attention cuts a key/value list. Standard library only. Random numbers are Park-Miller, the same as the page's.
import random, math
from struct import pack, unpack

MUL, MOD = 48271, 2147483647
f32 = lambda v: unpack('f', pack('f', v))[0]          # round to a 32-bit float

# 1. the same eight numbers in 10,000 shuffled orders, added left to right
vals = [1e-10, 1e-5, 1e-2, 1, -1e-10, -1e-5, -1e-2, -1]
x, seen = 42, set()
for _ in range(10000):
    for i in range(len(vals) - 1, 0, -1):
        x = x * MUL % MOD
        j = x % (i + 1)
        vals[i], vals[j] = vals[j], vals[i]
    acc = 0.0
    for t in vals: acc += t
    seen.add(acc)
print(f"same 8 numbers, 10,000 orders added left to right: {len(seen):,} different sums")
# the post's own code (Python's random.shuffle and the built-in sum), against a plain loop
v2 = [1e-10, 1e-5, 1e-2, 1]; v2 = v2 + [-v for v in v2]
for name in ('sum', 'loop'):
    random.seed(42); r = set()
    for _ in range(10000):
        random.shuffle(v2)
        if name == 'sum': r.add(sum(v2))
        else:
            a = 0.0
            for t in v2: a += t
            r.add(a)
    print(f"post's code with {'the built-in sum()' if name == 'sum' else 'a plain loop'}: {len(r)} different sums")

# 2. one token, Qwen3-8B hidden width, two reduction orders
K, N, S, seed = 4096, 300, 4, 11
x = seed
def draw():
    global x
    x = x * MUL % MOD
    return f32((x / MOD) * 2 - 1)
act = [draw() for _ in range(K)]
single, split, exact = [], [], []
chunk = K // S
for _ in range(N):
    terms = [f32(a * draw()) for a in act]
    acc = 0.0
    for t in terms: acc = f32(acc + t)
    single.append(acc)
    total = 0.0
    for c in range(S):
        p = 0.0
        for i in range(c * chunk, (c + 1) * chunk): p = f32(p + terms[i])
        total = f32(total + p)
    split.append(total)
    e = 0.0
    for t in terms: e += t
    exact.append(e)
differ = sum(1 for a, b in zip(single, split) if a != b)
print(f"{K:,} products per output, {N} outputs: single sum and split into {S} chunks differ in {differ} outputs; the same kernel run twice differs in 0")
print(f"{K} ÷ {S} = {chunk} products per chunk")
max_abs = max(abs(a - b) for a, b in zip(single, split)); max_out = max(abs(a) for a in single)
pairs = N * (N - 1) // 2
swapped = sum(1 for i in range(N) for j in range(i + 1, N)
              if single[i] != single[j] and split[i] != split[j] and (single[i] < single[j]) != (split[i] < split[j]))
srt = sorted(single); min_gap = min(b - a for a, b in zip(srt, srt[1:]) if b != a)
print(f"largest difference {max_abs:.6f} on outputs up to {max_out:.2f}; order of {swapped} of {pairs:,} pairs swapped; smallest gap between neighbours {min_gap:.6f}")
print(f"largest error against a double-precision sum of the same products: single {max(abs(a - e) for a, e in zip(single, exact)):.6f}, split {max(abs(a - e) for a, e in zip(split, exact)):.6f}")

# 3. where attention cuts a key/value list of 1000 tokens
L = 1000
cuts = lambda size: list(range(size, L, size))
a, b, f = cuts(-(-L // 4)), cuts(-(-L // 5)), cuts(256)
print(f"even cuts, 4 pieces: {a}; 5 pieces: {b}; shared: {len(set(a) & set(b))}")
print(f"fixed size 256: {f}; last piece {L - f[-1]}")
