# Ablations (lesson 9.13): what each replacement value does in two tiny networks, and the Qwen3-8B counts. Standard library only.
runs, seed, top, bias, cut, fire = 2000, 11, 9, 8, 15, 7     # runs, seed, largest digit, the bias unit's value, net 1 threshold, net 2 threshold
xs, x = [], seed
for _ in range(runs):
    x = x * 48271 % 2147483647; xs.append(x % (top + 1))
n = len(xs)
def net1(p, b): return 1 if p + b >= cut else 0
def net2(p, q): return 1 if max(p, q) >= fire else 0
def nxt(i, k=1): return xs[(i + k) % n]
mean = sum(xs) / n
firing = [v for v in xs if net1(v, bias) == 1]
mean_firing = sum(firing) / len(firing)
clean = [net1(v, bias) for v in xs]
clean_pair = [net2(v, v) for v in xs]
def count(f, base=clean): return sum(1 for i in range(n) if f(i) != base[i])
ones = sum(clean)
b_zero, b_mean, b_res = count(lambda i: net1(xs[i], 0)), count(lambda i: net1(xs[i], bias)), count(lambda i: net1(xs[i], bias))
c_zero, c_mean = count(lambda i: net1(0, bias)), count(lambda i: net1(mean, bias))
c_res, c_fire = count(lambda i: net1(nxt(i), bias)), count(lambda i: net1(mean_firing, bias))
o_zero, o_mean, o_res = (count(lambda i: net2(0, xs[i]), clean_pair), count(lambda i: net2(mean, xs[i]), clean_pair), count(lambda i: net2(nxt(i), xs[i]), clean_pair))
d_zero, d_mean, d_res = (count(lambda i: net2(0, 0), clean_pair), count(lambda i: net2(mean, mean), clean_pair), count(lambda i: net2(nxt(i), nxt(i, 2)), clean_pair))
print(f"{n:,} runs of x from 0 to {top} (seed {seed}): the clean output is one in {ones:,} runs; the mean of x is {mean:.4f}")
print(f"bias unit (always {bias}), runs whose output changed: zero {b_zero:,}, mean {b_mean:,}, resample {b_res:,}")
print(f"carrier unit, runs whose output changed: zero {c_zero:,}, mean {c_mean:,}, resample {c_res:,}, mean over the firing runs {c_fire:,}")
print(f"one of two copies, runs whose output changed: zero {o_zero:,}, mean {o_mean:,}, resample {o_res:,}")
print(f"both copies, runs whose output changed: zero {d_zero:,}, mean {d_mean:,}, resample {d_res:,}")
layers, heads = 36, 32                                        # Qwen3-8B config.json
h = layers * heads
print(f"Qwen3-8B: {h:,} attention heads; {h * (h - 1) // 2:,} pairs of heads")
