# Hiding communication behind compute (lesson 4.8a): a small two-stream model of one MoE layer, with and without two microbatches,
# and the ring all-gather matmul arithmetic. Standard library only. Floors by our model, nothing run on a GPU.
layers, hidden, inter, experts, k = 48, 2048, 768, 128, 8      # Qwen3-30B-A3B config
total_params, bf16 = 30_532_122_624, 2
tokens = 256                                                     # tokens each GPU sends into one MoE layer (lesson 4.8)
hbm, nvlink, ib = 3350e9, 450e9, 50e9                            # bytes per second: H100 memory; NVLink and InfiniBand each way (lesson 4.1)

def distinct(e, r, kk):                                          # expected number of different GPUs that kk distinct random experts land on
    per, miss = e // r, 1.0
    for i in range(kk):
        miss *= (e - per - i) / (e - i)
    return r * (1 - miss)

weights = total_params * bf16
exp_all = layers * experts * (3 * hidden * inter) * bf16
other = weights - exp_all
row = hidden * bf16
dis8, dis16 = distinct(experts, 8, k), distinct(experts, 16, k)
cases = [
    ("one node, 8 GPUs", (other + exp_all / 8) / hbm / layers, tokens * row * dis8 * 7 / 8 / nvlink),
    ("two nodes, 16 GPUs", (other + exp_all / 16) / hbm / layers, tokens * row * dis16 * (16 - 8) / 16 / ib),
]

# Steps of one layer: attention and gate (compute), dispatch (wire), expert MLP (compute), combine (wire).
KINDS = ["comp", "comm", "comp", "comm"]
def simulate(c, m, nmb, h):
    comp = (1 if nmb == 1 else h) * c / 2
    comm = m / nmb
    dur = [comp, comm, comp, comm]
    n = 4 * layers
    idx, ready = [0] * nmb, [0.0] * nmb
    free, busy = {"comp": 0.0, "comm": 0.0}, {"comp": 0.0, "comm": 0.0}
    end = 0.0
    for _ in range(n * nmb):
        best, bs = -1, float("inf")
        for i in range(nmb):
            if idx[i] >= n:
                continue
            st = max(ready[i], free[KINDS[idx[i] % 4]])
            if st < bs:
                bs, best = st, i
        kind, d = KINDS[idx[best] % 4], dur[idx[best] % 4]
        free[kind] = ready[best] = bs + d
        busy[kind] += d
        idx[best] += 1
        end = max(end, ready[best])
    return end, busy["comp"]

def break_even(c, m):
    serial = simulate(c, m, 1, 1)[0]
    lo, hi = 0.1, 4.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if simulate(c, m, 2, mid)[0] < serial:
            lo = mid
        else:
            hi = mid
    return lo

for name, c, m in cases:
    serial, busy = simulate(c, m, 1, 1)
    print(f"{name}: compute floor {c * 1e6:.1f} us per layer, one all-to-all call {m * 1e6:.1f} us")
    print(f"  no overlap: {serial * 1e3:.2f} ms per step, compute busy {busy / serial:.0%} of the time")
    for h in (0.5, 0.75, 1):
        t, b = simulate(c, m, 2, h)
        print(f"  two microbatches, half-batch cost {h}: {t * 1e3:.2f} ms, {serial / t:.2f}x, compute busy {b / t:.0%}")
    print(f"  break-even half-batch cost: {break_even(c, m):.3f}")

# Ring all-gather + matmul on 2, 4 and 8 H100 (JAX Pallas doc numbers, f16, M=1024 K=4096 N=4096 per shard)
shard = 1024 * 4096 * 2
shard_us = shard / nvlink * 1e6
print(f"one shard: {shard:,} bytes, {shard_us:.1f} us over NVLink")
for d in (2, 4, 8):
    print(f"devices {d}: all-gather then matmul floor {(d - 1) * shard_us + d * 43:.0f} us, ring lower bound {d * 43 + (d - 1) * 6} us")
