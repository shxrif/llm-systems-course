# Before you start (lesson 0.0): seeded numbers, and the memory sum for Qwen3-8B. Standard library only.
import sys

# 1. Seeded numbers (Park-Miller): the same seed always gives the same list.
MUL, MOD = 48271, 2147483647
def states(seed, n):
    out, x = [], seed
    for _ in range(n):
        x = x * MUL % MOD
        out.append(x)
    return out

print("seed 7 gives 5 numbers:", *states(7, 5))
print("seed 7 again: same 5 numbers:", states(7, 5) == states(7, 5))
print("seed 8 gives 5 numbers:", *states(8, 5))
print("12 rolls of a 6-sided die, seed 7:", *[x % 6 + 1 for x in states(7, 12)])

# 2. Memory: how many bytes do the weights take, and is that a lot?
TOTAL_BYTES = 16381470720      # total_size in Qwen3-8B's weights index
BYTES_PER_NUMBER = 2           # BF16
params = TOTAL_BYTES // BYTES_PER_NUMBER
print(f"Qwen3-8B weights: {TOTAL_BYTES:,} bytes / {BYTES_PER_NUMBER} bytes per BF16 number = {params:,} numbers")
gb, gib = TOTAL_BYTES / 10**9, TOTAL_BYTES / 2**30
print(f"in GB (10^9 bytes): {gb:.2f}; in GiB (2^30 bytes): {gib:.2f}")
H100_GB, BANDWIDTH_TBS = 80, 3.35   # H100 SXM, from NVIDIA's product page
print(f"share of {H100_GB} GB: {gb / H100_GB * 100:.1f}% (decimal GB), {TOTAL_BYTES / (H100_GB * 2**30) * 100:.1f}% (if GiB)")
print(f"reading every weight once at {BANDWIDTH_TBS} TB/s takes {TOTAL_BYTES / (BANDWIDTH_TBS * 1e12) * 1000:.2f} ms")

# 3. Latency and throughput with round numbers of ours (not a measurement).
TOKENS, MS_EACH = 100, 20
latency = TOKENS * MS_EACH / 1000
print(f"{TOKENS} tokens at {MS_EACH} ms each: {latency:.2f} s for one request, {TOKENS / latency:.1f} tokens per second")

# Which Python is running this? (Not compared by the test: the page and your computer differ.)
print("running on Python", sys.version.split()[0])
