# Hold the peak, plan for 10x (lesson 5.51): Qwen3-8B on one H100, floors by our model. Standard library only.
import math
layers, kv_heads, head_dim, hidden, vocab = 36, 8, 128, 4096, 151936          # Qwen3-8B config.json
weights = 16381470720                                                          # BF16 bytes (safetensors index)
bw, flops = 3.35e12, 989.5e12                                                  # H100 SXM: bytes/s; dense BF16 flops/s
params = weights / 2 - 2 * vocab * hidden                                      # parameters that multiply (not the embeddings)
prompt, answer, ctx = 600, 500, 850                                            # our chat; context half-way through the answer
full_len, block = prompt + answer, 16
budget = 69139339264                                                           # bytes left for the KV cache (lesson 5.8)
max_seqs, itl_ms, headroom, spare = 1024, 25, 0.7, 1
avg, peak_factor, growth = 8, 3, 10

def per_token(bytes_per_value): return 2 * kv_heads * head_dim * bytes_per_value * layers
def step(n, bv):                                                               # floor of one step with n chats at once
    per = per_token(bv)
    compute = 2 * n * params / flops
    memory = (weights + n * ctx * per + n * per) / bw
    return max(compute, memory)
def prefill(bv):
    return max(2 * prompt * params / flops, (weights + prompt * per_token(bv)) / bw)
def life(n, bv): return prefill(bv) + (answer - 1) * step(n, bv)               # seconds a chat holds its slot
def slots_for(rate, bv):                                                       # Little's law: L = rate x W(L)
    L = 1.0
    for _ in range(100000):
        nxt = rate * life(L, bv)
        if nxt > 1e5: return math.inf
        if abs(nxt - L) < 1e-9: return nxt
        L = nxt
    return math.inf

peak = avg * peak_factor
need = slots_for(peak, 2)
print(f"peak {peak} req/s needs {need:.1f} slots; a chat holds its slot {life(need, 2):.2f} s")

plans = {}
for name, bv in (('BF16', 2), ('FP8', 1)):
    per = per_token(bv)
    pool = int(budget // (per * block))
    kv = pool // -(-full_len // block)
    itl = max(n for n in range(1, 4097) if step(n, bv) <= itl_ms / 1000)
    limit = min(kv, itl, max_seqs)
    n = int(limit * headroom)
    rate = n / life(n, bv)
    gpus = math.ceil(peak * growth / rate)
    print(f"{name} cache: KV room {kv}, step-time room {itl}, max_num_seqs {max_seqs}; limit {limit}; plan {n} slots = {rate:.1f} req/s per GPU")
    print(f"{name} cache at {peak * growth} req/s: {gpus} GPUs + {spare} spare = {gpus + spare}")

# Random arrivals: Park-Miller numbers, one hour at the peak rate, each chat in a slot for W seconds; count the slots in use each second.
x, t, arrivals, seconds, warm = 7, 0.0, [], 3600, 60
W = life(need, 2)
while True:
    x = x * 48271 % 2147483647
    t += -math.log(x / 2147483647) / peak
    if t > seconds: break
    arrivals.append(t)
counts, i, j = [], 0, 0
for k in range(warm, seconds):
    at = k + 0.5
    while i < len(arrivals) and arrivals[i] <= at: i += 1
    while j < len(arrivals) and arrivals[j] + W <= at: j += 1
    counts.append(i - j)
counts.sort()
mean = sum(counts) / len(counts)
print(f"random arrivals at {peak} req/s, one hour: mean {mean:.1f} slots in use, busiest 1% of seconds {counts[math.ceil(0.99 * len(counts)) - 1]}, most {counts[-1]}")
