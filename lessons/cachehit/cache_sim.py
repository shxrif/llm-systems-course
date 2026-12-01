# Making the cache hit (lesson 5.24). Standard library only. Three small models:
# 1. prompt layout: how many tokens a request gets from the cache, given where its prompt first differs;
# 2. a toy GPU cache with vLLM v0.34.0's free-queue order, many customers, and an optional CPU tier;
# 3. the design doc's free-queue example, under the doc's rule and under the v0.34.0 code's rule.
# The toy is our model, not vLLM's code: requests come one at a time and finish before the next one.
from collections import OrderedDict

BLOCK = 64                                   # vLLM v0.34.0's default block size
HEAD, HEADER, ASK = 500, 12, 100             # system prompt, session header (ID and date), question
P = HEAD + HEADER + ASK
BLOCK_BYTES = BLOCK * 2 * 8 * 128 * 2 * 36   # Qwen3-8B, BF16: K and V, 8 KV heads of 128, 36 layers
POOL_BLOCKS = 7326                           # the GPU KV cache on one H100 for Qwen3-8B, in 64-token blocks (lesson 5.8)


def hit_tokens(prompt_len, same, block=BLOCK):
    """Whole blocks before the first difference, never the last token."""
    return min(min(same, prompt_len) // block, (prompt_len - 1) // block) * block


# 1. layout
first = hit_tokens(P, 0)                     # the header is the first thing in the prompt
after = hit_tokens(P, HEAD)                  # the header comes after the system prompt
print(f"header first: {first} from cache of {P}")
print(f"header after the system prompt: {after} from cache of {P} ({100 * after / P:.1f}%)")
docs = 3 * 300
print(f"documents in a fixed order: {hit_tokens(HEAD + docs + ASK, HEAD + docs)} from cache of {HEAD + docs + ASK}")
print(f"documents in score order: {hit_tokens(HEAD + docs + ASK, HEAD)} from cache of {HEAD + docs + ASK}")

# how often a start comes back (cache with no limit): each start misses once, the first time it is seen
for n in (10, 100, 500, 1000):
    r = 1000
    seen = n * (1 - (1 - 1 / n) ** r)
    print(f"{n} starts, {r} requests: {100 * (1 - seen / r):.1f}% find their start (shortcut says {100 * max(0, 1 - n / r):.1f}%)")


# 2. the toy cache
def simulate(n, header_first=False, gpu_blocks=POOL_BLOCKS, cpu=0, offload_shared=False, seed=7, warm=10000, runs=20000):
    full, total = P // BLOCK, -(-P // BLOCK)
    shared = 0 if header_first else HEAD // BLOCK
    cap = min(shared, (P - 1) // BLOCK)
    free, lru, tier = gpu_blocks, OrderedDict(), OrderedDict()
    gpu_tok = cpu_tok = tok = found = 0
    s = seed
    for i in range(warm + runs):
        s = s * 48271 % 2147483647           # Park and Miller's generator: the same numbers in JavaScript
        c = s % n
        keys = [f"{c}/{k}" if k < shared else f"u{i}/{k}" for k in range(full)]
        g = 0
        while g < cap and keys[g] in lru:    # the lookup stops at the first miss
            g += 1
        h = g
        while cpu and h < cap and keys[h] in tier:
            h += 1
        for k in keys[:g]:
            del lru[k]                       # a hit is in use: out of the free queue
        need = total - g
        take = min(need, free)
        free -= take
        for _ in range(need - take):
            lru.popitem(last=False)          # the head of the queue is evicted
        if cpu:
            for k in (keys[:shared] if offload_shared else keys):
                tier.pop(k, None)
                tier[k] = 1                  # copied to the CPU tier as soon as it is computed
                if len(tier) > cpu:
                    tier.popitem(last=False)
        free += total - full                 # the part-full block: to the front
        for k in reversed(keys):
            lru[k] = 1                       # full blocks: to the end, the request's last block first
        if i >= warm:
            gpu_tok += g * BLOCK
            cpu_tok += (h - g) * BLOCK
            tok += P
            found += shared > 0 and h == cap
    return gpu_tok / tok, cpu_tok / tok, found / runs


cpu = int(256e9 // BLOCK_BYTES)              # a 256 GB CPU tier
for label, kw in [("GPU only", {}), ("with a 256 GB CPU tier", {"cpu": cpu}), ("CPU tier, shared start only", {"cpu": cpu, "offload_shared": True})]:
    g, c, f = simulate(4000, **kw)
    print(f"4000 customers, {label}: {100 * g:.1f}% from GPU + {100 * c:.1f}% from CPU = {100 * (g + c):.1f}%; {100 * f:.1f}% of requests find their whole start")


# 3. the design doc's example: 10 blocks of 4 tokens, three requests
def doc_example(rule):
    q, hashed = list(range(10)), set()

    def take(n):
        out = q[:n]
        del q[:n]
        return out

    def free_req(blocks):
        front, end = [], []
        for b in reversed(blocks):
            (front if rule == "code" and b not in hashed else end).append(b)
        q[:0] = front
        q.extend(end)

    r0 = take(4); hashed.update(r0[:3])                       # 15-token prompt: three full blocks
    hashed.add(r0[3]); r0 += take(1)                          # one answer token fills block 3, takes block 4
    r1 = [r0[0], r0[1]] + take(2); hashed.add(r1[2])          # 14 tokens, the first 10 as request 0
    free_req(r0[2:])                                          # blocks 0 and 1 are still used by request 1
    free_req(r1)
    before = list(q)
    for b in r0[:3]:
        q.remove(b)                                           # request 2 hits blocks 0, 1, 2
    fresh = take(5)
    return before, fresh, [b for b in fresh if b in hashed]


for rule in ("doc", "code"):
    before, fresh, evicted = doc_example(rule)
    print(f"{rule} rule: queue {before}; request 2 takes {fresh}; evicted {evicted}")
