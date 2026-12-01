# DDP traps (lesson 6.4): the sampler's share per rank, a toy reducer with an unused parameter, no_sync arithmetic and a hang count.
# Standard library only. Nothing here runs PyTorch or a GPU: these are small stand-ins for the rules in the lesson.
import math

MOD, MUL = 2147483647, 48271            # Park-Miller random numbers, the same as the page's

def permute(n, seed, epoch):            # our stand-in for torch.randperm, not PyTorch's own shuffle
    x = ((seed + epoch) * 7919 + 1) % MOD
    for _ in range(5): x = x * MUL % MOD
    a = list(range(n))
    for i in range(n - 1, 0, -1):
        x = x * MUL % MOD
        j = x % (i + 1)
        a[i], a[j] = a[j], a[i]
    return a

def shares(n, ranks, drop_last):        # DistributedSampler's arithmetic
    per = math.ceil((n - ranks) / ranks) if drop_last and n % ranks else math.ceil(n / ranks)
    total = per * ranks
    return per, total, (0 if drop_last else total - n), (n - total if drop_last else 0)

def sampler(n, ranks, rank, shuffle, seed, epoch, drop_last):
    total = shares(n, ranks, drop_last)[1]
    idx = permute(n, seed, epoch) if shuffle else list(range(n))
    idx = idx[:total] if drop_last else idx + idx[:total - len(idx)]
    return idx[rank::ranks]

n, ranks = 10, 4
per, total, pad, _ = shares(n, ranks, False)
print(f"{n} samples, {ranks} ranks, default: {per} per rank, {total} in all, {pad} repeated")
for r in range(ranks): print(f"  rank {r}: {sampler(n, ranks, r, False, 0, 0, False)}")
per, total, _, dropped = shares(n, ranks, True)
print(f"{n} samples, {ranks} ranks, drop_last: {per} per rank, {total} in all, {dropped} left out")
for r in range(ranks): print(f"  rank {r}: {sampler(n, ranks, r, False, 0, 0, True)}")
per, total, pad, _ = shares(50003, 8, False); per2, total2, _, dropped = shares(50003, 8, True)
print(f"50,003 samples, 8 ranks: default {per:,} per rank with {pad} repeated; drop_last {per2:,} per rank with {dropped} left out")

p0, p1 = permute(n, 0, 0), permute(n, 0, 1)
print(f"epoch zero order {p0}; epoch one with set_epoch {p1}; without set_epoch epoch one repeats {p0}")
print(f"rank 0 sees {sampler(n, ranks, 0, True, 0, 0, False)} then {sampler(n, ranks, 0, True, 0, 1, False)}")

# the toy reducer: six parameters of 10 MiB, 25 MiB buckets filled from the last parameter back
names, mib, cap = ['a', 'b', 'c', 'd', 'e', 'f'], 10, 25
rev = names[::-1]; per_b = cap // mib
buckets = [rev[i:i + per_b] for i in range(0, len(rev), per_b)]
def reduce(skipped, find_unused):
    launched, blocked = 0, False
    for b in buckets:
        if not blocked and all((p not in skipped) or find_unused for p in b): launched += 1
        else: blocked = True
    return launched, len(buckets) - launched, 1 if find_unused else 0
for label, skipped, fu in [('all parameters used', [], False), ('d skipped, flag off', ['d'], False), ('d skipped, flag on', ['d'], True)]:
    l, s, e = reduce(skipped, fu)
    print(f"{label}: launched {l} of {len(buckets)} buckets, stuck {s}, extra all-reduces {e}")

# no_sync: count the all-reduces for Qwen3-0.6B (parameters from its config.json), BF16 gradients, 4 micro-batches per step
hidden, layers, inter, heads, kv, hd, vocab = 1024, 28, 3072, 16, 8, 128, 151936
per_layer = hidden * heads * hd + 2 * hidden * kv * hd + heads * hd * hidden + 2 * hd + 3 * hidden * inter + 2 * hidden
params = vocab * hidden + layers * per_layer + hidden
grad = params * 2; cap_b = 25 * 1024 * 1024; nb = math.ceil(grad / cap_b); K = 4
print(f"gradient: {params:,} parameters x 2 bytes = {grad:,} bytes; at 25 MiB per bucket at least {nb} buckets")
print(f"all-reduces per optimizer step with {K} micro-batches: {K * nb} without no_sync, {nb} with it ({1 - 1 / K:.0%} fewer)")

x, ranks_g, g = 11, 4, []
for r in range(ranks_g):
    g.append([])
    for k in range(K):
        x = x * MUL % MOD
        g[r].append(((x % 2001) - 1000) / 1000)
flat = [v for row in g for v in row]
target = sum(flat) / len(flat)
scaled = plain = 0.0
for row in g:
    scaled += sum(v / K for v in row)
    plain += sum(row)
scaled /= ranks_g; plain /= ranks_g
print(f"mean of all {ranks_g * K} micro-batch gradients: {target:.4f}")
print(f"no_sync, loss divided by {K}: {scaled:.4f}; no_sync, loss not divided: {plain:.4f} ({plain / target:.2f} times)")

# a hang: one of 8 ranks has one step fewer than the others
ranks_h, steps, short = 8, 25, 24
timeout_min = 10                         # NCCL default in distributed_c10d.py's init_process_group text
first_missing = short * nb + 1
print(f"{short} steps x {nb} buckets = {short * nb:,} calls on rank {ranks_h - 1}; call {first_missing:,} (first bucket of step {steps}) has no partner")
print(f"{ranks_h - 1} ranks x {timeout_min} minutes = {(ranks_h - 1) * timeout_min} GPU-minutes waiting")
