# Plan a 7B run (lesson 6.17): memory per stage, training time, the cost of two bugs, and a toy of gradient accumulation.
# Standard library only. Every number is our arithmetic on Mistral-7B-v0.1 and one node of 8 H100 cards, not a measurement.
total_size = 14483464192                           # Mistral-7B-v0.1: total_size of the safetensors index, BF16 bytes
psi = total_size // 2                              # parameters
h, a, hd, L, kv, ff, V = 4096, 32, 128, 32, 8, 14336, 32000   # config.json
n, card, margin, K = 8, 80e9, 0.9, 12              # GPUs, H100 SXM memory, memory share we allow, optimizer bytes per parameter
T, step_tokens, ratio, ckpt_every, late_days = 4096, 1048576, 20, 1000, 7
peak, link = 1979e12 / 2, 100e9                    # dense BF16 peak (the page's 1,979 is with sparsity), our teaching link
mm = L * (h * a * hd + 2 * h * kv * hd + a * hd * h + 3 * h * ff) + V * h
fmt = lambda x: f"{round(x):,}"
gb = lambda x: f"{x / 1e9:.1f}"
print(f"Mistral-7B-v0.1: {fmt(psi)} parameters (index total_size / 2); {fmt(mm)} do matrix multiplies")
act = L * 34 * T * h                               # selective: lesson 3.4's count for one sequence
print(f"activations for one sequence of {T} tokens: selective {gb(act)} GB")
budget = card * margin
shards = [(), ("opt",), ("opt", "grad"), ("opt", "grad", "param")]
def bpp(sh):
    return 2 / (n if "param" in sh else 1) + 2 / (n if "grad" in sh else 1) + K / (n if "opt" in sh else 1)
rows = []
for s, sh in enumerate(shards):
    states = psi * bpp(sh)
    total = states + act
    micro = max(0, int((budget - states) // act))
    rows.append(micro)
    print(f"stage {s}: {bpp(sh):g} bytes per parameter, states {gb(states)} GB, total {gb(total)} GB, fits in {gb(budget)} GB: {'yes' if total <= budget else 'no'}, most sequences per micro-batch: {micro}")
micro = rows[2]
seqs = step_tokens // T
per_gpu = seqs // n
accum = per_gpu // micro
print(f"plan: stage 2, micro-batch {micro}, {per_gpu} sequences per GPU per step, {accum} micro-batches per step")
six, attn = 6 * mm, 12 * L * a * hd * T
total_f = six + attn
print(f"FLOPs per token: 6N = {fmt(six)}, attention adds {fmt(attn)}, total {fmt(total_f)}")
tokens = ratio * psi
steps = tokens / step_tokens
print(f"tokens: {ratio} per parameter = {fmt(tokens)}, {fmt(steps)} steps of {fmt(step_tokens)} tokens")
ladder = {}
for m in (0.3, 0.4, 0.5):
    tok_s = n * peak * m / total_f
    secs = tokens / tok_s
    step_s = step_tokens / tok_s
    ladder[m] = (step_s, secs / 86400)
    print(f"MFU {m * 100:.0f}%: {fmt(tok_s)} tokens per second on the node, step {step_s:.1f} s, {secs / 86400:.1f} days, {fmt(n * secs / 3600)} GPU-hours")
step_s, run_days = ladder[0.4]
size = 2 * psi
each = size * (n - 1) / n
comm = 2 * each / link
print(f"traffic per step: 2 collectives x {each / 1e9:.2f} GB = {comm * 1000:.0f} ms on {link / 1e9:.0f} GB/s, {comm / step_s * 100:.1f}% of the step")
extra = (accum - 1) * comm
print(f"sync after every micro-batch: +{extra:.1f} s per step, {extra / step_s * 100:.0f}% slower, +{run_days * extra / step_s:.1f} days")
ckpt_hours = ckpt_every * step_s / 3600
print(f"checkpoint: {gb((2 + K) * psi)} GB, every {ckpt_every} steps = {ckpt_hours:.1f} hours, worst loss {n * ckpt_hours:.1f} GPU-hours")
rate = 419 / (54 * 16384)
print(f"interruptions: {rate * 1000:.3f} per 1000 GPU-days, expected {rate * n * run_days:.2f} on this run")
late_steps = late_days * 86400 / step_s
print(f"a bug found {late_days} days late: {late_days / run_days * 100:.0f}% of the run, {fmt(late_steps)} steps, {fmt(n * late_days * 24)} GPU-hours")

# Toy: one weight, y = 3x + noise (Park-Miller numbers). k micro-batches per step; divide their gradients by k, or forget to.
k, m, nsteps, lr, truth = 4, 8, 30, 0.5, 3
x = 7
data = []
for _ in range(nsteps):
    mbs = []
    for _ in range(k):
        xs, ys = [], []
        for _ in range(m):
            x = x * 48271 % 2147483647
            u = 0.5 + (x % 1000) / 1000
            x = x * 48271 % 2147483647
            e = ((x % 201) - 100) / 1000
            xs.append(u)
            ys.append(truth * u + e)
        mbs.append((xs, ys))
    data.append(mbs)
def grad(w, xs, ys):
    g = 0
    for i in range(len(xs)):
        g += xs[i] * (w * xs[i] - ys[i])
    return g / len(xs)
def run(divide):
    w, err = 0, []
    for s in range(nsteps):
        g = 0
        for xs, ys in data[s]:
            g += grad(w, xs, ys)
        if divide:
            g /= k
        w -= lr * g
        err.append(abs(w - truth))
    return w, err
gw, gerr = run(True)
bw, berr = run(False)
print(f"toy, {k} micro-batches: with the divide w = {gw:.4f}, error {gerr[-1]:.4f}")
print(f"toy, no divide (step {k}x too large): w = {bw:.4f}, error {berr[-1]:.4f}, error still growing: {'yes' if berr[-1] > berr[-6] else 'no'}")
