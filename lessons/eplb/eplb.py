# Expert load balancing (lesson 5.42a): the EPLB algorithm ported from deepseek-ai/EPLB (commit d52c72d5), checked on the README example,
# then a seeded demo with an ASSUMED skew, and some memory and timing arithmetic. Standard library only. Nothing here ran on a GPU.
from bisect import bisect_right

MUL, MOD = 48271, 2147483647                      # Park-Miller random numbers, the same as the page's
def rng(seed):
    x = [seed]
    def nxt():
        x[0] = x[0] * MUL % MOD
        return x[0]
    return nxt

def balanced_packing(w, packs):
    n = len(w); per = n // packs
    if per == 1: return list(range(n)), [0] * n
    order = sorted(range(n), key=lambda i: -w[i])
    pw, pc, pack, rank = [0] * packs, [0] * packs, [-1] * n, [-1] * n
    for g in order:
        p = min((i for i in range(packs) if pc[i] < per), key=lambda i: pw[i])
        pack[g], rank[g] = p, pc[p]; pw[p] += w[g]; pc[p] += 1
    return pack, rank

def replicate(w, num_phy):
    nl = len(w); phy, cnt = list(range(nl)), [1] * nl
    for _ in range(nl, num_phy):
        best = max(range(nl), key=lambda i: w[i] / cnt[i])      # the first maximum
        phy.append(best); cnt[best] += 1
    return phy, cnt

def rebalance(w, num_phy, groups, nodes, gpus):
    if groups % nodes != 0: groups = nodes = 1
    nl = len(w); gs = nl // groups; gpn = groups // nodes; ppg = num_phy // gpus
    tpg = [sum(w[g * gs:(g + 1) * gs]) for g in range(groups)]
    gp, gr = balanced_packing(tpg, nodes)
    mlog2log = [0] * nl
    for g in range(groups):
        for j in range(gs): mlog2log[(gp[g] * gpn + gr[g]) * gs + j] = g * gs + j
    per_node, out = nl // nodes, []
    for nd in range(nodes):
        tpm = [w[mlog2log[nd * per_node + i]] for i in range(per_node)]
        phy, cnt = replicate(tpm, num_phy // nodes)
        tpp = [tpm[m] / cnt[m] for m in phy]
        pk, rk = balanced_packing(tpp, gpus // nodes)
        inv = [0] * len(phy)
        for i in range(len(phy)): inv[pk[i] * ppg + rk[i]] = i
        out += [mlog2log[phy[i] + nd * per_node] for i in inv]
    cnt = [0] * nl
    for l in out: cnt[l] += 1
    return out, cnt

def balancedness(loads): return sum(loads) / len(loads) / max(loads)       # average / maximum

# The README example: 2 layers of 12 experts, 16 replicas, 4 groups, 2 nodes, 8 GPUs.
weight = [[90, 132, 40, 61, 104, 165, 39, 4, 73, 56, 183, 86], [20, 107, 104, 64, 19, 197, 187, 157, 172, 86, 16, 27]]
readme = [[5, 6, 5, 7, 8, 4, 3, 4, 10, 9, 10, 2, 0, 1, 11, 1], [7, 10, 6, 8, 6, 11, 8, 9, 2, 4, 5, 1, 5, 0, 3, 1]]
for li, w in enumerate(weight):
    phy, cnt = rebalance(w, 16, 4, 2, 8)
    loads = [sum(w[phy[g * 2 + j]] / cnt[phy[g * 2 + j]] for j in range(2)) for g in range(8)]
    print(f"README layer {li}: port matches the README output = {phy == readme[li]}; balancedness {balancedness(loads):.3f}")

# 1. Noise alone: uniform routing, each of a token's 8 choices drawn independently (a simplification).
for n in (8, 64, 512, 4096):
    nxt, tot = rng(1234), 0
    for _ in range(20):
        load = [0] * 32
        for _ in range(n * 8): load[nxt() % 256 // 8] += 1
        tot += balancedness(load)
    print(f"noise, 256 experts on 32 ranks, {n:,} tokens: balancedness {tot / 20:.2f}")

# 2. The demo: 64 experts on 8 GPUs, popularity 1/(rank+1) shuffled (an ASSUMED skew), 8 redundant slots, top-8.
E, G, R, K, STEP, STEPS = 64, 8, 8, 8, 64, 200
def popularity(seed):
    w, nxt = [1 / (i + 1) ** 1 for i in range(E)], rng(seed)
    for i in range(E - 1, 0, -1):
        j = nxt() % (i + 1); w[i], w[j] = w[j], w[i]
    return w
def cumsum(w):
    t, out = 0, []
    for v in w: t += v; out.append(t)
    return out
def draw(nxt, cum): return min(bisect_right(cum, nxt() / MOD * cum[-1]), len(cum) - 1)
def measure(pop):
    nxt, cum, counts = rng(31), cumsum(pop), [0] * E
    for _ in range(512 * K): counts[draw(nxt, cum)] += 1
    return counts
def contiguous(): return [[e // (E // G)] for e in range(E)]
def from_plan(phy):
    per, where = len(phy) // G, [[] for _ in range(E)]
    for slot, l in enumerate(phy): where[l].append(slot // per)
    return where
def run(pop, where):
    nxt, cum, tot = rng(1234), cumsum(pop), 0
    for _ in range(STEPS):
        load = [0] * G
        for _ in range(STEP * K):
            reps = where[draw(nxt, cum)]; load[reps[nxt() % len(reps)]] += 1
        tot += balancedness(load)
    return tot / STEPS
pop_a, pop_b = popularity(7), popularity(11)
plan_a, _ = rebalance(measure(pop_a), E + R, 1, 1, G)
plan_b, _ = rebalance(measure(pop_b), E + R, 1, 1, G)
print(f"demo, fair router, no plan: balancedness {run([1] * E, contiguous()):.3f}")
print(f"demo, skewed router, no plan: balancedness {run(pop_a, contiguous()):.3f}")
print(f"demo, skewed router, plan from a measured window: balancedness {run(pop_a, from_plan(plan_a)):.3f}")
print(f"demo, traffic changed, old plan: balancedness {run(pop_b, from_plan(plan_a)):.3f}")
print(f"demo, traffic changed, new plan: balancedness {run(pop_b, from_plan(plan_b)):.3f}")

# 3. What a redundant slot costs, from the saved configs: an expert is gate, up and down matrices.
GB = 1e9
for name, hidden, inter, layers, nbytes, card in (("DeepSeek-V3 FP8", 7168, 2048, 58, 1, 80e9), ("Qwen3-30B-A3B BF16", 2048, 768, 48, 2, 80e9), ("Qwen3-235B-A22B BF16", 4096, 1536, 94, 2, 80e9)):
    slot = 3 * hidden * inter * nbytes * layers
    print(f"one redundant slot, {name}: {slot / GB:.2f} GB ({slot / card * 100:.1f}% of an 80 GB card)")

# 4. Moving the weights, DeepSeek-V3 FP8, 256 + 32 experts on 32 GPUs, the worst case (every slot replaced).
slots = (256 + 32) // 32
total = slots * 58 * 3 * 7168 * 2048
print(f"bulk move per GPU: {total / GB:.2f} GB = {total / 50e9:.2f} s at 50 GB/s, {total / 450e9 * 1000:.0f} ms at 450 GB/s")
need = slots * 58 / 5 * 3 * 7168 * 2048 / 0.050
print(f"layer by layer, 5 steps of 50 ms: {need / GB:.1f} GB/s per GPU")
for ms in (20, 50, 100):
    print(f"re-plan every 3000 steps at {ms} ms = {3000 * ms / 1000:.0f} s; every 10 minutes = {10 * 60 * 1000 / ms:,.0f} steps")

# 5. The kernels: dispatch time per step, and a fixed latency per collective (assumed 10, 30 and 60 microseconds).
print(f"dispatch per step: {0.17 * 58:.2f} ms at 0.17 ms a layer, {0.06 * 58:.2f} ms at 0.06 ms a layer")
for us in (10, 30, 60):
    print(f"58 layers x 2 collectives x {us} us = {58 * 2 * us / 1000:.2f} ms")
for r in (8, 16, 32, 64):
    miss = 1.0
    for i in range(8): miss *= (256 - 256 // r - i) / (256 - i)
    print(f"{r} ranks: all-gather {r} vectors, all-to-all at most 8, expected {r * (1 - miss):.2f}")
