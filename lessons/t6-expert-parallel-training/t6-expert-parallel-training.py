# Expert parallel in training (lesson 6.11): the sizes for Qwen3-30B-A3B on one node, and a toy router that shows capacity, dropless and grouped multiplies.
# Standard library only.
H, I, E, K, L, V, total = 2048, 768, 128, 8, 48, 151936, 30532122624      # Qwen3-30B-A3B config.json and its model-info total
R, TOK, BF = 8, 4096, 2                                                    # GPUs in the group, tokens per GPU, bytes per BF16 number
expert = 3 * H * I
exp_all = L * E * expert
other = total - exp_all
print(f"one expert = {expert:,} parameters; all experts = {exp_all:,}; everything else = {other:,}")
for ep in (1, 8, 16, 32):
    b = (exp_all / ep + other) * 16
    print(f"EP {ep}: {E // ep} experts per GPU, {b / 1e9:.1f} GB of states per GPU, fits in 80 GB: {'yes' if b <= 80e9 else 'no'}")
even = R * TOK * K / E
print(f"even load {even:g} tokens per expert, worst case {R * TOK:,} ({R * TOK / even:g}x)")
copies = TOK * K
fwd = copies * 2 * expert
a2a = copies * H * BF * (R - 1) / R
print(f"forward math per GPU per layer {fwd / 1e9:.1f} GFLOP = {fwd / (1979e12 / 2) * 1000:.2f} ms at dense peak")
print(f"one all-to-all {a2a / 1e6:.1f} MB = {a2a / 450e9 * 1000:.2f} ms at 450 GB/s; four per step {4 * a2a / 450e9 * 1000:.2f} ms vs math {3 * fwd / (1979e12 / 2) * 1000:.2f} ms")

# Toy: 4 GPUs, 8 experts, every token picks 2 different experts from a skewed router. Park-Miller numbers.
G, NE, KK, T, block = 4, 8, 2, 16, 4
weights = [12, 9, 7, 5, 4, 3, 2, 2]
tw = sum(weights)
x = 7
def nxt():
    global x
    x = x * 48271 % 2147483647
    return x
copies_ = []
for src in range(G):
    for tok in range(T):
        val = nxt() % 10
        chosen = []
        while len(chosen) < KK:
            r = nxt() % tw
            ex = 0
            while r >= weights[ex]:
                r -= weights[ex]
                ex += 1
            if ex not in chosen:
                chosen.append(ex)
        for ex in chosen:
            copies_.append((ex, val))
n = len(copies_)
mean = n / NE
counts = [0] * NE
for ex, _ in copies_:
    counts[ex] += 1
def total_with(cap):
    seen = [0] * NE
    s = 0
    for ex, val in copies_:
        seen[ex] += 1
        if seen[ex] <= cap:
            s += val * (ex + 1)
    return s
print(f"copies {n}, mean per expert {mean:g}, counts {' '.join(map(str, counts))}")
for cf in (1, 1.25, 2):
    cap = int(mean * cf)
    dropped = sum(max(0, c - cap) for c in counts)
    empty = sum(max(0, cap - c) for c in counts)
    print(f"capacity factor {cf:.2f}: capacity {cap}, dropped {dropped} ({dropped / n * 100:.1f}%), empty slots {empty}, compute slots {NE * cap}, sum {total_with(cap)}")
padded = sum(-(-c // block) * block for c in counts)
full = total_with(10**9)
loop = sum(val * (ex + 1) for e in range(NE) for ex, val in copies_ if ex == e)
print(f"dropless: dropped 0, compute slots {padded} (rows padded to blocks of {block}), sum {full}")
print(f"launches per GPU: loop {NE // G}, grouped 1, same result: {'yes' if loop == full else 'no'}")
gpu = [sum(counts[g * (NE // G):(g + 1) * (NE // G)]) for g in range(G)]
print(f"copies per GPU {' '.join(map(str, gpu))}, busiest {max(gpu)}, even share {n / G:g}, balance {n / G / max(gpu):.2f}")
