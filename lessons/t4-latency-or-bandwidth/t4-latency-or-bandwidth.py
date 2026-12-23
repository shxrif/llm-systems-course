# Latency or bandwidth? (lesson 4.4): ring, tree and two-level all-reduce under time = steps x start-up + bytes / bandwidth. Standard library only.
import math

alpha = 10e-6              # seconds to start one step: a round number for teaching, not a hardware figure
b_in, b_out = 450e9, 50e9  # bytes per second, one direction: NVLink inside a node, one InfiniBand card per GPU between nodes (lesson 4.1)
g, nodes = 8, 4            # GPUs per node, nodes
n = g * nodes
e_tree = 0.8               # our assumption: the tree reaches this share of the ring's bandwidth
sizes = {"small": 32 * 4096 * 2, "mid": 2048 * 4096 * 2, "big": 16381470720}   # bytes: hidden states (lesson 4.1) and the Qwen3-8B gradient (lesson 4.2)

def factor(k): return 2 * (k - 1) / k
def ring(k, bw): return (2 * (k - 1), factor(k) / bw)
def tree(k, bw, e): return (2 * math.log2(k), factor(k) / (e * bw))
def two_level(g, m): return ((g - 1) + 2 * (m - 1) + (g - 1), (g - 1) / g / b_in + (2 * (m - 1) / m) / g / b_out + (g - 1) / g / b_in)
def t(a, s): return a[0] * alpha + a[1] * s
def fmt(x):
    if x < 1e-3: return f"{x * 1e6:.1f} us"
    if x < 1: return f"{x * 1e3:.2f} ms"
    return f"{x:.2f} s"

one = ring(g, b_in)
print(f"one node, ring on {g} GPUs: {one[0]} steps = {one[0] * alpha * 1e6:.1f} us of start-up")
print(f"start-up part equals bytes part at {one[0] * alpha / one[1] / 1e6:.2f} MB")
for name, s in sizes.items():
    print(f"one node, {s} bytes: start-up {fmt(one[0] * alpha)}, bytes {fmt(one[1] * s)}")

ring_n, tree_n, two_n = ring(n, b_out), tree(n, b_out, e_tree), two_level(g, nodes)
print(f"{n} GPUs: ring {ring_n[0]} steps, tree {tree_n[0]:.0f} steps, two-level {two_n[0]} steps")
for name, s in sizes.items():
    r, tr, tw = t(ring_n, s), t(tree_n, s), t(two_n, s)
    best = min((r, "ring"), (tr, "tree"), (tw, "two-level"))[1]
    print(f"{name} {s} bytes: ring {fmt(r)}, tree {fmt(tr)}, two-level {fmt(tw)}, best {best}")
for e in (1, e_tree, 0.5):
    if e >= 1:
        print(f"tree at {e} of the ring's bandwidth: the ring never beats the tree")
    else:
        c = (ring_n[0] - 2 * math.log2(n)) * alpha / (factor(n) / (e * b_out) - ring_n[1])
        print(f"tree at {e} of the ring's bandwidth: the ring beats the tree above {c / 1e6:.2f} MB")
print(f"tree against two-level: equal at {(tree_n[0] - two_n[0]) * alpha / (two_n[1] - tree_n[1]) / 1e6:.2f} MB")

# several rings side by side, one per network card of a node; a switch that adds; a plain single tree
cards = 8
print(f"one ring per card, {cards} cards: gradient {fmt(t(ring(n, cards * b_out), sizes['big']))}, one ring {fmt(t(ring_n, sizes['big']))}")
print(f"one node, bytes part: GPUs add {factor(g) * sizes['big'] / 1e9:.2f} GB in {fmt(one[1] * sizes['big'])}, switch adds {sizes['big'] / 1e9:.2f} GB in {fmt(sizes['big'] / b_in)}")
print(f"bus bandwidth 480 GB/s / {factor(g)} = {480 / factor(g):.0f} GB/s of tensor; a ring's most is {b_in / 1e9 / factor(g):.0f} GB/s")
levels = 2 * math.log2(g)
print(f"plain tree on {g} GPUs: {levels:.0f} x {fmt(sizes['big'] / b_in)} = {fmt(levels * (sizes['big'] / b_in + alpha))}, ring {fmt(t(one, sizes['big']))}")

# seeded demo: 1000 sizes from 2^10 to 2^30 bytes, Park-Miller random numbers (the same as the page's)
x, wins, total = 7, {"ring": 0, "tree": 0, "two-level": 0}, {"ring": 0.0, "tree": 0.0, "two-level": 0.0, "best": 0.0}
for _ in range(1000):
    x = x * 48271 % 2147483647
    s = 2 ** (10 + x % 21)
    tt = {"ring": t(ring_n, s), "tree": t(tree_n, s), "two-level": t(two_n, s)}
    w = "ring"
    if tt["tree"] < tt[w]: w = "tree"
    if tt["two-level"] < tt[w]: w = "two-level"
    wins[w] += 1
    for k in tt: total[k] += tt[k]
    total["best"] += tt[w]
print(f"wins out of 1000 sizes: ring {wins['ring']}, tree {wins['tree']}, two-level {wins['two-level']}")
print(f"total time: ring {total['ring']:.3f} s, tree {total['tree']:.3f} s, two-level {total['two-level']:.3f} s, best each time {total['best']:.3f} s")
