# From FLOPs to dollars (lesson 7.9): price the Chinchilla run on H100 cards, check Llama 2's published GPU hours, and spread the bill. Standard library only.
SIX = 6
C = SIX * 70e9 * 1.4e12                                     # Chinchilla: 70e9 parameters, 1.4e12 tokens
PEAK_H100 = 1979e12 / 2                                     # the datasheet's starred (sparse) number divided by two = dense
PEAK_A100 = 312e12                                          # A100 dense BF16
EFF, RATE, GPUS = 0.9, 2.0, 4096                            # useful share, a placeholder price per GPU-hour, cluster size

def gpu_hours(c, peak, mfu, eff=1.0):
    return c / (peak * mfu) / 3600 / eff

print(f"Chinchilla: 6 x 70e9 x 1.4e12 = {C:.2e} FLOPs; H100 SXM dense BF16 peak {PEAK_H100 / 1e12} TFLOP/s")
for m in (0.3, 0.4, 0.5):
    h = gpu_hours(C, PEAK_H100, m, EFF)
    print(f"MFU {m * 100:.0f}%: {PEAK_H100 * m / 1e12:.1f} TFLOP/s per GPU, {round(h):,} GPU-hours with {EFF * 100:.0f}% useful time, ${round(h * RATE):,} at ${RATE:.2f} per GPU-hour, {h / GPUS / 24:.2f} days on {GPUS:,} GPUs")
hs = gpu_hours(C, PEAK_H100 * 2, 0.4, EFF)
print(f"sparse peak by mistake: {round(hs):,} GPU-hours, {(1 - hs / gpu_hours(C, PEAK_H100, 0.4, EFF)) * 100:.1f}% too low")
for name, n, hours in (("7B", 7e9, 184320), ("13B", 13e9, 368640), ("34B", 34e9, 1038336), ("70B", 70e9, 1720320)):
    mfu = SIX * n * 2e12 / (hours * 3600 * PEAK_A100)
    print(f"Llama 2 {name}: {hours:,} GPU-hours, implied MFU {mfu * 100:.1f}% on A100 dense BF16")

x = 7                                                       # Park-Miller random numbers, the same as the page's
def u():
    global x
    x = x * 48271 % 2147483647
    return x / 2147483647
bills = []
for _ in range(1000):
    m = 0.3 + (0.5 - 0.3) * u(); e = 0.8 + (0.95 - 0.8) * u(); r = 1.5 + (3.0 - 1.5) * u()
    bills.append(gpu_hours(C, PEAK_H100, m, e) * r)
bills.sort()
print(f"toy 1000 draws: p10 ${round(bills[100]):,}, median ${round(bills[500]):,}, p90 ${round(bills[900]):,}, min ${round(bills[0]):,}, max ${round(bills[-1]):,}")
