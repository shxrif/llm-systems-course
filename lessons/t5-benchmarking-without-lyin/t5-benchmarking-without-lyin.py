# Benchmarking without lying (lesson 5.48): one toy server, three request counts; a few slow first requests; a warm cache;
# three ways to read a percentile; how far a p99 moves between runs; how many requests a tail percentile needs. Standard library only.
# Floors (lesson 5.12's model, Qwen3-8B on one H100) are inputs here, copied from the page's math.js. Every toy number is an input, not a measurement.
prefill_ms = 8.423740048105104     # the 600-token prompt in one step
step32_ms = 6.0886544811940295     # one decode step, 32 chats at once
hit_ms = 4.916401289552239         # the same prompt step when 450 of the 600 tokens are already cached
slots, answer = 32, 500

def pctl(s, p):                    # nearest rank: the smallest value with at least p percent at or below it
    return s[-(-p * len(s) // 100) - 1]
def mean(a):
    t = 0.0
    for v in a:
        t += v
    return t / len(a)

# 1. One server, three request counts. A request holds a slot for prefill + 499 steps; all at time 0, or spaced at half the capacity.
service = prefill_ms + (answer - 1) * step32_ms
capacity = (slots / service) * 1000
gap = service / (slots * 0.5)
print(f"a request holds a slot {service:.2f} ms; {slots} slots finish {capacity:.2f} requests/s")
def simulate(arrivals):
    free = [0.0] * slots
    out = []
    for a in arrivals:
        k = 0
        for j in range(1, slots):
            if free[j] < free[k]:
                k = j
        start = max(a, free[k])
        out.append(start - a + prefill_ms)
        free[k] = start + service
    return out
for n in (32, 100, 1000):
    a = simulate([0] * n)
    b = simulate([i * gap for i in range(n)])
    print(f"{n} requests: all at time 0, mean first-token {mean(a):.1f} ms, p99 {pctl(sorted(a), 99):.1f} ms; spaced, mean {mean(b):.2f} ms")

# 2. Two slow first requests, 20 times the floor each.
for n in (10, 100, 1000):
    v = [prefill_ms * 20 if i < 2 else prefill_ms for i in range(n)]
    print(f"{n} requests, two slow: mean x{mean(v) / prefill_ms:.2f}, p99 x{pctl(sorted(v), 99) / prefill_ms:.2f}")

# 3. A warm prefix cache.
print(f"first-token floor: cold {prefill_ms:.2f} ms, with 450 of 600 tokens cached {hit_ms:.2f} ms, {100 * (1 - hit_ms / prefill_ms):.0f}% less")

# 4. Three rules for p50 and p99 on ten values.
vals = list(range(1, 11))
def tgi(s, p):                     # TGI: index = floor(p / 100 x count)
    return s[int(p / 100 * len(s))]
def linear(s, p):                  # numpy's default: interpolate at q x (n - 1)
    pos = p / 100 * (len(s) - 1)
    j = int(pos)
    g = pos - j
    return (1 - g) * s[j] + g * s[j + 1] if j + 1 < len(s) else s[j]
for p in (50, 99):
    print(f"p{p} of 1..10: nearest rank {pctl(vals, p):g}, TGI index rule {tgi(vals, p):g}, numpy default {linear(vals, p):.2f}")

# 5. How far a p99 moves between runs. 5 requests in 100 wait 100 to 499 ms. 200 runs per count. Park-Miller random numbers.
x = 11
def nxt():
    global x
    x = x * 48271 % 2147483647
    return x
design = prefill_ms + next(w for w in range(100, 500) if (100 - 5) * 400 + 5 * (w - 100 + 1) >= 99 * 400)
print(f"by design the p99 is {design:.1f} ms")
for n in (100, 1000, 10000):
    p99s = []
    for _ in range(200):
        vs = []
        for _ in range(n):
            w = 0
            if nxt() % 100 < 5:
                w = 100 + nxt() % 400
            vs.append(prefill_ms + w)
        vs.sort()
        p99s.append(pctl(vs, 99))
    s = sorted(p99s)
    over = sum(1 for k in range(0, 200, 2) if max(p99s[k], p99s[k + 1]) / min(p99s[k], p99s[k + 1]) > 1 + 10 / 100)
    lo, hi = pctl(s, 5), pctl(s, 95)
    print(f"{n} requests per run: first run p99 {p99s[0]:.0f} ms; 5th to 95th percentile of 200 runs {lo:.0f} to {hi:.0f} ms (width {hi - lo:.0f}); pairs more than 10% apart {over} of 100")

# 6. How many requests a tail percentile needs: z x z x p x (1 - p) / (margin x margin), z for 99 in 100 confidence.
z = 2.5758293035489
for tail, margin in ((90, 0.5), (95, 0.25), (97, 0.15), (99, 0.05)):
    n = int(z * z * (tail / 100) * (1 - tail / 100) / ((margin / 100) ** 2) + 0.5)
    print(f"p{tail}, margin {margin}%: {n:,} requests, rounded up {-(-n // 8192) * 8192:,}")
print(f"{270336:,} requests at {capacity:.2f} requests/s take {270336 / capacity / 3600:.1f} hours")
