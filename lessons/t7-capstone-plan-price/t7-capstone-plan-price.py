# Capstone: plan and price a run (lesson 7.16): money to GPU-hours to FLOPs to sizes, a seeded cost spread, the MFU ladder,
# the reserve and the schedule. Standard library only. Every input marked "ours" is an assumption, not a measurement.
import math

SIX, RATIO = 6, 20
E, A, B, alpha, beta = 1.69, 406.4, 410.7, 0.34, 0.28        # Hoffmann et al.'s own fit (approach 3), as printed
loss = lambda n, d: E + A / n ** alpha + B / d ** beta
G = ((alpha * A) / (beta * B)) ** (1 / (alpha + beta))
n_opt = lambda c: G * (c / SIX) ** (beta / (alpha + beta))   # the loss-minimising size for a budget c, by calculus on that fit
fmt = lambda x: f"{int(x + 0.5):,}"
bil = lambda x: f"{x / 1e9:.1f}"

DOLLARS, RATE = 200000, 2.00           # ours: the pot and a placeholder price per GPU-hour
PEAK = 1979e12 / 2                     # H100 SXM dense BF16: the page's starred number divided by two
MFU, EFF = 0.4, 0.9                    # ours: inside the range Llama 3 reports; useful share of the clock
WEEKS, NODE, HOURS_WEEK, PILOTS = 8, 8, 168, 20
SMOL = [384 * 30 * 24, 192 * 15 * 24, 192 * 10 * 24, 384 * 3 * 24 + 192 * 4 * 24]    # the playbook's table, in GPU-hours
PILOT_H = 45e9 / 42e3 / 3600           # the playbook's baseline pilot on its own cluster

pot = DOLLARS / RATE
share = SMOL[0] / sum(SMOL)
main = pot * share
side = pot - main
print(f"pot: ${DOLLARS:,} at ${RATE:.2f} per GPU-hour = {fmt(pot)} GPU-hours; main run {fmt(main)} ({share:.1%}), side work {fmt(side)}")

flops = lambda hours, mfu, eff: hours * 3600 * PEAK * mfu * eff
C = flops(main, MFU, EFF)
per_gpu = PEAK * MFU
print(f"main run: {C:.2e} FLOPs at {per_gpu / 1e12:g} TFLOP/s per GPU (peak {PEAK / 1e12:g} x MFU {MFU}) and {EFF:.0%} useful time")

def size(c):
    n = math.sqrt(c / (SIX * RATIO))
    return n, RATIO * n, loss(n, RATIO * n)

n, d, l0 = size(C)
print(f"rule of {RATIO}: {bil(n)} billion parameters, {d / 1e9:.0f} billion tokens, loss {l0:.3f}")
nf = n_opt(C)
df = C / (SIX * nf)
print(f"fitted optimum: {bil(nf)} billion parameters, {df / 1e9:.0f} billion tokens ({df / nf:.1f} per parameter), loss {loss(nf, df):.3f}")

# the spread of the main run's GPU-hours when MFU and the useful share are unknown (Park-Miller, seeded)
x, MUL, MOD = 7, 48271, 2147483647
draws = []
for _ in range(1000):
    x = x * MUL % MOD; m = 0.3 + (0.5 - 0.3) * (x / MOD)
    x = x * MUL % MOD; e = 0.85 + (0.95 - 0.85) * (x / MOD)
    draws.append(C / (PEAK * m * e) / 3600)
draws.sort()
p10, med, p90 = draws[100], draws[500], draws[900]
print(f"1000 draws of MFU and useful time: GPU-hours p10 {fmt(p10)}, median {fmt(med)}, p90 {fmt(p90)}")

C90 = C * (main / p90)
n9, d9, l9 = size(C90)
print(f"planned for the p90: {C90:.2e} FLOPs ({1 - C90 / C:.1%} fewer), {bil(n9)} billion parameters, loss {l9:.3f}, +{l9 - l0:.3f}")

for m in (0.3, 0.4, 0.5):
    nm, dm, lm = size(flops(main, m, EFF))
    sign = "+" if lm - l0 >= 0 else ""
    print(f"MFU {m * 100:.0f}%: {bil(nm)} billion parameters, {dm / 1e9:.0f} billion tokens, loss {lm:.3f}, {sign}{lm - l0:.3f}")

pilots = PILOTS * PILOT_H
left = side - pilots
print(f"{PILOTS} pilots x {PILOT_H:.1f} = {fmt(pilots)} GPU-hours; left in the side work {fmt(left)}, a restart is affordable up to {left / main:.1%} of the main run")

exact = main / (WEEKS * HOURS_WEEK)
gpus = math.ceil(exact / NODE) * NODE
print(f"{WEEKS} weeks: {exact:.1f} GPUs, book {gpus} ({gpus // NODE} nodes of {NODE}), finishes in {main / gpus / HOURS_WEEK:.2f} weeks; {fmt(per_gpu / (SIX * n))} tokens per second per GPU at {MFU} MFU")
