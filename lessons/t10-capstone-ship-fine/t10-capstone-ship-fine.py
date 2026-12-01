# Capstone 10.14: the numbers behind "ship a fine-tuned model". Standard library only. Everything seeded is made up (Park-Miller random numbers, as on the page).
import math

# 1. The adapter for Qwen3-8B (config.json): rank 16 on all seven linear layers of all 36 blocks, two bytes a number (BF16).
layers, hidden, q, kv, inter, rank = 36, 4096, 32 * 128, 8 * 128, 12288, 16
mods = [(hidden, q), (hidden, kv), (hidden, kv), (q, hidden), (hidden, inter), (hidden, inter), (inter, hidden)]
na = layers * sum(rank * (i + o) for i, o in mods)
base_bytes = 16381470720                           # total_size in the safetensors index
print(f"adapter: {na:,} numbers = {na * 2:,} bytes in BF16, {na * 2 / base_bytes * 100:.2f}% of the base weights")

# 2. The scores. Job: bar 0.85; the prompted model scores 0.78; the fine-tuned model's hidden true rate is 0.88.
bar, base, tuned, margin, held, z = 0.85, 0.78, 0.88, 0.03, 400, 1.96
se = lambda p, n: math.sqrt(p * (1 - p) / n)
print(f"prompted model: {base} on {held} tickets, upper end of the 95% interval {base + z * se(base, held):.4f}, bar {bar}")
sized = math.ceil(z * z * tuned * (1 - tuned) / (margin * margin))
print(f"needed tickets: {sized}")

x = 7
def draw():
    global x
    x = x * 48271 % 2147483647
    return x / 2147483647
def reruns(n, runs=2000):
    global x
    x = 7
    point = lower = 0
    for _ in range(runs):
        c = sum(1 for _ in range(n) if draw() < tuned)
        s = c / n
        point += s >= bar
        lower += s - z * se(s, n) >= bar
    return point, lower
for n in (held, sized, sized * 4):
    point, lower = reruns(n)
    print(f"n = {n}: score at or above the bar in {point} of 2000 runs; lower end at or above the bar in {lower} of 2000")

# 3. The live alarm: 40 labelled tickets a day, a 7-day window, accuracy 0.88 falling to 0.78 on day 11.
def live_run(drift):
    per = []
    for d in range(1, 31):
        p = 0.78 if drift and d >= 11 else 0.88
        per.append(sum(1 for _ in range(40) if draw() < p))
        if d >= 7:
            n = 7 * 40
            s = sum(per[-7:]) / n
            if s + z * se(s, n) < bar:
                return d
    return 0
x = 7
drifted = [live_run(True) for _ in range(200)]
x = 11
quiet = [live_run(False) for _ in range(200)]
fired = sorted(d for d in drifted if d)
print(f"drift: first alarm on day {drifted[0]}; median day {fired[len(fired) // 2]}, earliest {fired[0]}, latest {fired[-1]}, missed {200 - len(fired)} of 200; false alarms {sum(1 for d in quiet if d)} of 200")

# 4. The canary: 10 percent of 400 labelled tickets a day; the interval must be no wider than a 0.05 drop.
nc, nk = 400 * 0.1, 400 - 400 * 0.1
d = 1
while z * math.sqrt(0.88 * 0.12 * (1 / (nc * d) + 1 / (nk * d))) > 0.05:
    d += 1
print(f"canary: {d} days at {nc:.0f} labelled canary tickets a day ({nc * d:.0f} canary, {nk * d:.0f} control)")
