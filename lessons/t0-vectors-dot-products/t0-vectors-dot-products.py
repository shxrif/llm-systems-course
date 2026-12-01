# Vectors, dot products and embeddings (lesson 0.1): the toy words, the size of Qwen3-8B's embedding table, and random vectors. Standard library only.
import math
toy = {'king': [9, 9, 9, 0, 0], 'queen': [9, 1, 9, 0, 0], 'man': [0, 9, 9, 0, 0], 'woman': [0, 1, 9, 0, 0],
       'cat': [0, 1, 0, 9, 0], 'dog': [0, 3, 0, 8, 1], 'apple': [0, 0, 0, 0, 9], 'bread': [0, 0, 0, 1, 8]}   # made up, five features each
def dot(a, b): return sum(x * y for x, y in zip(a, b))
def cos(a, b): return dot(a, b) / (math.sqrt(dot(a, a)) * math.sqrt(dot(b, b)))
for a, b in [('king', 'queen'), ('king', 'man'), ('cat', 'dog'), ('apple', 'bread'), ('king', 'cat'), ('king', 'apple')]:
    print(f"{a} . {b}: dot {dot(toy[a], toy[b])}, cosine {cos(toy[a], toy[b]):.2f}")
dog3 = [3 * x for x in toy['dog']]; loud = [10 * x for x in toy['bread']]
print(f"cat . dog: dot {dot(toy['cat'], toy['dog'])}, cosine {cos(toy['cat'], toy['dog']):.2f}")
print(f"cat . dog x3: dot {dot(toy['cat'], dog3)}, cosine {cos(toy['cat'], dog3):.2f}")
print(f"cat . bread x10: dot {dot(toy['cat'], loud)}, cosine {cos(toy['cat'], loud):.2f}")

V, H = 151936, 4096                               # vocab_size and hidden_size in Qwen3-8B's config.json
print(f"embedding table: {V:,} x {H:,} = {V * H:,} numbers = {V * H * 2:,} bytes in BF16")
print(f"scoring every row: 2 x {V:,} x {H:,} = {2 * V * H:,} operations")

x = 7                                             # Park-Miller random numbers, the same as the page's
def nxt():
    global x
    x = x * 48271 % 2147483647
    return x / 2147483647 - 0.5
for d in (2, 8, 64, 4096):
    s = 0.0
    for _ in range(200):
        a = [nxt() for _ in range(d)]; b = [nxt() for _ in range(d)]
        s += abs(cos(a, b))
    print(f"d = {d:,}: mean |cosine| over 200 random pairs = {s / 200:.3f}")
