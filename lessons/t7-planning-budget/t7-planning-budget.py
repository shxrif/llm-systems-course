# Planning a budget (lesson 7.10): the sizing sum, the GPU-hour table, the price of a pilot, and a seeded stop-rule toy. Standard library only.
SIX, RATIO = 6, 20
E, A, B, alpha, beta = 1.69, 406.4, 410.7, 0.34, 0.28        # Hoffmann et al.'s own fit (approach 3), as printed
loss = lambda n, d: E + A / n ** alpha + B / d ** beta
G = ((alpha * A) / (beta * B)) ** (1 / (alpha + beta))
n_opt = lambda c: G * (c / SIX) ** (beta / (alpha + beta))   # the loss-minimising size for a budget c, by calculus on that fit

# 1. size the main run (SmolLM3 inputs from the Hugging Face playbook: 3B parameters, 11T tokens, 4 weeks, 30% of 720 TFLOPs per GPU)
flops = SIX * 3e9 * 11e12
per_gpu = 720e12 * 0.30
gpus = flops / (per_gpu * 4 * 604800)
print(f"main run: {flops:.2e} FLOPs, {per_gpu / 1e12:.0f} TFLOPs per GPU, {gpus:.1f} GPUs")

# 2. the playbook's GPU-hours table
rows = [("main run", [(384, 30)]), ("pretraining ablations", [(192, 15)]), ("mid-training ablations", [(192, 10)]), ("reset and debugging", [(384, 3), (192, 4)])]
hours = [sum(g * d * 24 for g, d in parts) for _, parts in rows]
total = sum(hours)
for (name, _), h in zip(rows, hours):
    print(f"{name}: {h:,} GPU-hours, {h / total:.1%}")
side = total - hours[0]
print(f"total {total:,}; ablations and debugging {side:,} = {side / hours[0]:.1%} of the main run")

# 3. one pilot: the baseline ablation (1B model, 45B tokens, 42,000 tokens per second per GPU)
pilot = 45e9 / 42e3 / 3600
print(f"one pilot: {pilot:.1f} GPU-hours = {pilot / hours[0]:.2%} of the main run; 100 of them {100 * pilot:,.0f} = {100 * pilot / hours[0]:.1%}")

# 4. the price of the side work, on the paper's fitted surface (a pot of 1e23 FLOPs)
base = None
for share in (0, (hours[1] + hours[2]) / total, side / total):
    c = 1e23 * (1 - share); n = n_opt(c); d = c / (SIX * n); l = loss(n, d)
    base = l if base is None else base
    print(f"side work {share:.1%}: model {n / 1e9:.1f} billion, loss {l:.3f}, +{l - base:.3f}")

# 5. a pot of 100,000 GPU-hours split like SmolLM3's
main = 100000 * hours[0] / total
c = main * 3600 * per_gpu
n = (c / (SIX * RATIO)) ** 0.5
print(f"our team: main {main:,.0f} GPU-hours, {c:.2e} FLOPs, {n / 1e9:.1f} billion parameters, {RATIO * n / 1e9:.0f} billion tokens")

# 6. the stop-rule toy: Park-Miller random numbers, the same as the page's
M, MUL = 2147483647, 48271
def watch(loss_bug, eval_gap):
    x, run_l, run_e, stop_l, stop_e = 7, 0, 0, None, None
    for k in range(1, 51):
        pct = k * 2; on = pct >= 20
        f = loss(3e9, pct / 100 * 11e12)
        x = x * MUL % M; u1 = x / M * 2 - 1
        x = x * MUL % M; u2 = x / M * 2 - 1
        gap_l = (f * (1 + (loss_bug if on else 0)) * (1 + 0.003 * u1)) / f - 1
        gap_e = -(eval_gap if on else 0) + 0.01 * u2
        run_l = run_l + 1 if gap_l > 0.01 else 0
        run_e = run_e + 1 if gap_e < -0.05 else 0
        if stop_l is None and run_l >= 2: stop_l = pct
        if stop_e is None and run_e >= 2: stop_e = pct
    return stop_l, stop_e
show = lambda v: "no stop" if v is None else f"{v}% of the plan"
for name, lb, eg in (("healthy run", 0, 0), ("loud bug", 0.03, 0), ("faint bug", 0.005, 0), ("silent bug", 0, 0.08)):
    sl, se = watch(lb, eg)
    print(f"{name}: loss rule {show(sl)}; score rule {show(se)}")
