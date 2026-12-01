# ZeRO stages for Qwen3-8B (lesson 6.5): bytes per GPU at each stage, the communication, and a toy that shows all stages train identically.
# Standard library only.
params = 16381470720 // 2                         # Qwen3-8B: total_size of the safetensors index / 2 bytes (BF16)
n, K, card = 8, 12, 80e9                          # GPUs in the node, optimizer bytes per parameter (mixed-precision Adam), H100 SXM memory
print(f"psi = {params:,} parameters")
shards = [(), ("opt",), ("opt", "grad"), ("opt", "grad", "param")]
def per_param(sh, n):
    return 2 / (n if "param" in sh else 1) + 2 / (n if "grad" in sh else 1) + K / (n if "opt" in sh else 1)
for s, sh in enumerate(shards):
    b = per_param(sh, n)
    print(f"stage {s}: {b:g} bytes per parameter = {params * b / 1e9:.1f} GB per GPU on {n} GPUs, fits in 80 GB: {'yes' if params * b <= card else 'no'}")
ref = [7.5e9 * per_param(sh, 64) / 1e9 for sh in shards]
print(f"paper check, 7.5B parameters on 64 GPUs: {ref[0]:.1f} {ref[1]:.1f} {ref[2]:.1f} {ref[3]:.2f} GB")
size = params * 2                                 # BF16 gradients or weights, in bytes
each = size * (n - 1) / n                         # bytes one GPU sends in one ring collective
for s, c in enumerate([2, 2, 2, 3]):
    print(f"stage {s}: {c} collectives x {each / 1e9:.2f} GB = {c * each / 1e9:.2f} GB per GPU, {c * each / 100e9 * 1000:.0f} ms at 100 GB/s")

# Toy: 4 GPUs, 16 weights, each GPU has its own data. Momentum SGD in numbers that stay exact in binary.
N, P, steps, show = 4, 16, 3, 4
x = 7                                             # Park-Miller random numbers, the same as the page's
target = []
for r in range(N):
    row = []
    for i in range(P):
        x = x * 48271 % 2147483647
        row.append(x % 10)
    target.append(row)
sz = P // N
results = []
for stage, sh in enumerate(shards):
    sent = 0
    w = [[0.0] * (sz if "param" in sh else P) for _ in range(N)]
    m = [[0.0] * (sz if "opt" in sh else P) for _ in range(N)]
    for _ in range(steps):
        full = w
        if "param" in sh:                         # all-gather before the forward pass and again before the backward pass
            whole = [v for wr in w for v in wr]
            sent += 2 * (N - 1) * sz
            full = [whole] * N
        g = [[v - target[r][i] for i, v in enumerate(full[r])] for r in range(N)]
        avg = [sum(g[r][i] for r in range(N)) / N for i in range(P)]
        sent += (1 if "opt" in sh else 2) * (N - 1) * sz
        if "opt" not in sh:
            m = [[(v + avg[i]) / 2 for i, v in enumerate(mr)] for mr in m]
            w = [[v - m[r][i] / 4 for i, v in enumerate(wr)] for r, wr in enumerate(w)]
        elif "param" not in sh:
            m = [[(v + avg[r * sz + i]) / 2 for i, v in enumerate(mr)] for r, mr in enumerate(m)]
            part = [[v - m[r][i] / 4 for i, v in enumerate(w[r][r * sz:(r + 1) * sz])] for r in range(N)]
            whole = [v for p in part for v in p]
            w = [whole[:] for _ in range(N)]
            sent += (N - 1) * sz
        else:
            m = [[(v + avg[r * sz + i]) / 2 for i, v in enumerate(mr)] for r, mr in enumerate(m)]
            w = [[v - m[r][i] / 4 for i, v in enumerate(wr)] for r, wr in enumerate(w)]
    final = [v for wr in w for v in wr] if "param" in sh else w[0]
    held = (sz if "param" in sh else P) + (sz if "grad" in sh else P) + (sz if "opt" in sh else P)
    results.append((stage, held, sent // steps, final))
for stage, held, sent, final in results:
    same = "yes" if final == results[0][3] else "no"
    print(f"stage {stage}: holds {held} numbers per GPU, sends {sent} per step, same weights as plain: {same}, w[0..{show - 1}] = {' '.join(f'{v:.4f}' for v in final[:show])}")
