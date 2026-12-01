# A measured tuning run (lesson 5.52): the saved rounds from one Apple M1 Pro, the step model, and a small noise simulation. Standard library only.
total = {1: [56.0, 82.5, 76.9, 68.5, 55.3], 2: [68.4, 125.0, 109.4, 118.6, 131.7], 4: [146.0, 183.0, 179.3, 179.3, 212.6], 8: [181.4, 170.3, 176.0, 144.5, 184.5]}
wall = {1: [2.28, 1.55, 1.66, 1.87, 2.32], 2: [3.74, 2.05, 2.34, 2.16, 1.94], 4: [3.51, 2.80, 2.86, 2.86, 2.41], 8: [5.64, 6.01, 5.82, 7.09, 5.55]}
calls = {1: [129, 128, 129, 129, 129], 2: [129] * 5, 4: [130, 129, 129, 129, 129], 8: [258, 259, 258, 258, 259]}

def median(xs):
    s = sorted(xs); m = len(s) // 2
    return s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2

step = {}
for n in (1, 2, 4, 8):
    step[n] = median(wall[n]) / median(calls[n]) * 1000
    print(f"{n} requests: median {median(total[n]):.1f} tok/s, range {min(total[n]):.1f} to {max(total[n]):.1f}, step {step[n]:.1f} ms")

gain = median(total[4]) / median(total[1])
print(f"gain at 4 requests: {gain:.2f}x, {gain / 4:.0%} of 4x; worst pairing {min(total[4]) / max(total[1]):.2f}x")

floor_ms = 563036064 / 200e9 * 1000                # weight bytes / memory bandwidth (Apple: up to 200 GB/s)
print(f"floor {floor_ms:.2f} ms, measured step is {step[1] / floor_ms:.1f}x the floor")

per = (step[4] - step[1]) / 3                      # step = fixed + per * requests, fitted on 1 and 4 requests
fixed = step[1] - per
print(f"step model: fixed {fixed:.1f} ms + {per:.2f} ms per request; predicts {fixed + 2 * per:.1f} ms at 2 requests, measured {step[2]:.1f} ms")
pred8 = 8 * 128 / (2 * median(calls[4]) * step[4] / 1000)
print(f"8 requests, 4 slots: predicted {pred8:.1f} tok/s, measured {median(total[8]):.1f} tok/s")

# Fake rounds with +-20% noise: how often do two sets of 5 rounds look apart (lowest of one above highest of the other)?
x, MOD, trials, noise = 11, 2147483647, 4000, 0.2
def draw(base):
    global x
    x = x * 48271 % MOD
    return base * (1 + noise * (2 * (x / MOD) - 1))
for ratio in (1, 1.2, gain):
    apart = 0
    for _ in range(trials):
        a = [draw(1) for _ in range(5)]
        b = [draw(ratio) for _ in range(5)]
        if min(b) > max(a): apart += 1
    print(f"true ratio {ratio:.2f}: sets look apart in {apart:,} of {trials:,} repeats ({apart / trials:.1%})")
