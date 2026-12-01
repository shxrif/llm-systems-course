# Throughput detective (lesson 6.16): split a synchronous training step into data wait, compute and all-reduce wait, inject one fault
# at a time, and let simple rules name the suspect. Standard library only. Nothing here ran on a GPU or a cluster: the timings are
# our stand-ins (Park-Miller random numbers, the same as the page's); only the bandwidth figures come from the Smol playbook's cluster.
import math

MUL, MOD = 48271, 2147483647
ranks, steps, seed = 8, 40, 5
compute_ms, data_ms, jitter, tok_per_rank, bytes_per_token = 60, 2, 0.03, 16384, 4
batch_ms, workers_run = 180, 2                      # loader fault: one batch takes a worker 180 ms
every, extra_ms, disk_base, disk_spike = 10, 250, 1, 40   # storage fault: a stall every 10th step
slow_rank, slow_factor = 5, 1.5                     # straggler fault
bus_ok, bus_slow = 480, 100                         # GB/s, the playbook's measured figures on its own cluster

hidden, layers, inter, heads, kv, hd, vocab = 1024, 28, 3072, 16, 8, 128, 151936   # Qwen3-0.6B config.json
per_layer = hidden * heads * hd + 2 * hidden * kv * hd + heads * hd * hidden + 2 * hd + 3 * hidden * inter + 2 * hidden
params = vocab * hidden + layers * per_layer + hidden
grad = params * 2                                   # BF16 gradients

def ring(n): return 2 * (n - 1) / n
def allreduce_ms(nbytes, n, bw): return nbytes * ring(n) / (bw * 1e9) * 1000
def mean(a): return sum(a) / len(a)
def median(a):
    b = sorted(a); m = len(b) // 2
    return b[m] if len(b) % 2 else (b[m - 1] + b[m]) / 2

print(f"gradient: {params:,} parameters x 2 bytes = {grad:,} bytes; ring factor on {ranks} ranks {ring(ranks):.3f}")
ar_fast, ar_slow = allreduce_ms(grad, ranks, bus_ok), allreduce_ms(grad, ranks, bus_slow)
print(f"all-reduce: {ar_fast:.2f} ms at {bus_ok} GB/s, {ar_slow:.2f} ms at {bus_slow} GB/s ({bus_ok / bus_slow:.1f}x longer)")
print(f"a {50}% throughput drop: {1 / (1 - 0.5):.1f}x longer, 1 month becomes {1 / (1 - 0.5):.1f} months")
print(f"24 TB in 3 hours = {24e12 / (3 * 3600) / 1e9:.2f} GB/s; in 1.5 hours = {24e12 / (1.5 * 3600) / 1e9:.2f} GB/s; local NVMe over shared storage {26.59 / 4.21:.1f}x")

nominal = compute_ms + ar_fast
print(f"loader: a batch every {batch_ms} ms per worker, a step of {nominal:.1f} ms needs {math.ceil(batch_ms / nominal)} workers")
for w in (1, 2, 3):
    print(f"  workers {w}: batch every {batch_ms / w:.1f} ms, data wait {max(0, batch_ms / w - nominal):.1f} ms")

def simulate(scene, n=ranks):
    x = seed
    def draw():
        nonlocal x
        x = x * MUL % MOD
        return ((x % 2001) - 1000) / 1000
    ar = allreduce_ms(grad, n, bus_slow if scene == 'network' else bus_ok)
    lw = max(0, batch_ms / workers_run - (compute_ms + allreduce_ms(grad, n, bus_ok)))
    step_t, data, comp, wait, disk = [], [[] for _ in range(n)], [[] for _ in range(n)], [[] for _ in range(n)], []
    for s in range(steps):
        spike = scene == 'storage' and s % every == every - 1
        ready = []
        for r in range(n):
            c = compute_ms * (1 + jitter * draw())
            d = data_ms * (1 + jitter * draw())
            if scene == 'straggler' and r == slow_rank: c *= slow_factor
            if scene == 'loader': d += lw
            if spike: d += extra_ms
            data[r].append(d); comp[r].append(c); ready.append(d + c)
        step = max(ready) + ar
        step_t.append(step); disk.append(disk_spike if spike else disk_base)
        for r in range(n): wait[r].append(step - ready[r])
    return step_t, data, comp, wait, disk

def diagnose(run):
    step_t, data, comp, wait, disk = run
    step = mean(step_t); comp_m = [mean(c) for c in comp]; wait_m = [mean(w) for w in wait]; data_m = [mean(d) for d in data]
    data_share, comm_share = mean(data_m) / step, mean(wait_m) / step
    ratio = max(comp_m) / median(comp_m); spike = max(disk) / median(disk)
    verdict = 'healthy'
    if ratio > 1.2: verdict = 'straggler'
    elif data_share > 0.1: verdict = 'storage' if spike > 3 else 'loader'
    elif comm_share > 0.2: verdict = 'network'
    return step, ranks * tok_per_rank / (step / 1000), data_share, comm_share, ratio, spike, verdict, comp_m.index(max(comp_m)), wait_m

healthy_tps = None
for scene in ('healthy', 'loader', 'storage', 'straggler', 'network'):
    step, tps, ds, cs, ratio, spike, verdict, who, wait_m = diagnose(simulate(scene))
    if healthy_tps is None: healthy_tps = tps
    print(f"{scene}: step {step:.1f} ms, {tps:,.0f} tokens/s ({1 - tps / healthy_tps:.0%} lost), data {ds:.0%}, wait {cs:.0%}, compute ratio {ratio:.2f}, disk spike {spike:.0f}x -> {verdict}")
    if scene == 'straggler':
        others = [w for i, w in enumerate(wait_m) if i != who]
        print(f"  rank {who} waits {wait_m[who]:.1f} ms in the all-reduce, the other ranks {mean(others):.1f} ms")
    if scene == 'healthy':
        need = tps * bytes_per_token
        print(f"  the loader must supply {tps:,.0f} tokens/s = {need / 1e6:.1f} MB/s at {bytes_per_token} bytes per token id")

for n in (8, 64, 384):                              # healthy ranks only: how far is the slowest from the average?
    x, s_max, s_all = seed, 0.0, 0.0
    for _ in range(steps):
        m = 0.0
        for _ in range(n):
            x = x * MUL % MOD
            c = compute_ms * (1 + jitter * (((x % 2001) - 1000) / 1000))
            if c > m: m = c
            s_all += c
        s_max += m
    avg, mx = s_all / (steps * n), s_max / steps
    print(f"{n} ranks: slowest {mx:.2f} ms vs average {avg:.2f} ms ({mx / avg - 1:.1%} above)")
