# Autoscaling and cold start (lesson 5.45): weight-load floors, the backlog while a new replica starts, the autoscaler rule, sleep rates.
# Standard library only. Floors are bytes divided by the speed of ONE path; real loads are slower. Nothing here ran on a GPU.
import math
GiB, MiB = 2**30, 2**20

# bytes of weights = total_size in each model's safetensors index (every stored weight, embedding table included)
models = [("Qwen3-8B", 16381470720), ("Qwen3-32B", 65524246528), ("Llama-3.1-70B", 141107412992)]
# (name, value, unit in bytes per second): rates from AWS, the DistServe and Splitwise papers, ConnectX-7, NVIDIA, and llm-d's measurements
paths = [("gp3 baseline", 125, MiB), ("gp3 maximum", 2000, MiB), ("warm NFS", 1.1, 1e9), ("link, slow", 25, 1e9 / 8), ("EBS on p5", 10000, 1e6),
         ("link, fast", 200, 1e9 / 8), ("one NDR NIC", 400, 1e9 / 8), ("PCIe Gen5", 64, 1e9), ("GPU to GPU", 36, 1e9)]
for name, v, unit in paths:
    bps = v * unit
    print(f"{name:13} {bps / 1e9:7.3f} GB/s  " + "  ".join(f"{m} {b / bps:7.1f} s" for m, b in models))

# llm-d's measured cold start of Qwen3-32B on one H100 (vLLM v0.26.0, one run): seconds
container, load, init, total, read, w_gib = 75.1, 130.2, 72.4, 277.4, 43.41, 61.03
w = w_gib * GiB
print(f"cold start: {container} + {load} + {init} = {container + load + init:.1f} s against {total} s measured; the load is {load / total:.0%} of it")
print(f"weights {w_gib} GiB: {w / load / 1e9:.2f} GB/s over the whole load, {w / read / 1e9:.2f} GB/s for the read alone")

# the backlog while a new replica starts: waiting = (arrival - capacity) x lag; assumed rates, measured lags
cap, to, replicas = 4, 6, 2
lags = [("cold", 155.0), ("warm", 85.7), ("hot", 4.0)]
x, q, ticks = 7, 0, 10                       # Park-Miller random numbers; one tick = a tenth of a second
marks = {round(s * ticks): k for k, s in lags}
seen = {}
for k in range(1, max(marks) + 1):
    x = x * 48271 % 2147483647
    if x % ticks < to: q += 1                # an arrival
    if q > 0 and (cap * k) // ticks > (cap * (k - 1)) // ticks: q -= 1   # the replica finishes one
    if k in marks: seen[marks[k]] = q
for name, s in lags:
    waiting = (to - cap) * s
    print(f"{name}: {s} s lag -> ({to} - {cap}) x {s} = {waiting:.0f} waiting, drained in {waiting / (cap * replicas - to):.0f} s; seeded run: {seen[name]}")

# the autoscaler rule: desired = ceil(current x metric / target), skipped when the ratio is within the tolerance
tol = 0.1
for cur, metric, target in [(1, 24.2, 16), (3, 9, 16), (4, 20, 16), (4, 16.8, 16)]:
    ratio = metric / target
    inside = abs(ratio - 1) <= tol
    print(f"{cur} replicas, metric {metric}, target {target}: ratio {ratio:.2f} -> {cur if inside else math.ceil(cur * ratio)} replicas" + (" (inside the tolerance)" if inside else ""))

# sleep and wake (llm-d, Qwen3-32B): 61.68 GiB moved to host memory and back
gib, sleep_s, wake_s = 61.68, 17.4, 2.67
floor = gib * GiB / 64e9
print(f"sleep {gib} GiB in {sleep_s} s = {gib * GiB / sleep_s / 1e9:.2f} GB/s; wake {wake_s} s = {gib * GiB / wake_s / 1e9:.2f} GB/s; PCIe floor {floor:.2f} s, wake is {wake_s / floor:.1f}x the floor")
