# Routing across replicas (lesson 5.43): a seeded toy of four Qwen3-8B copies. Standard library only.
# A MODEL, not a measurement: whole-prefix caches, a router that knows every cache, prefill speed chosen by us, no decode.
import math

MOD = 2147483647                                  # Park-Miller random numbers, the same as the page's
N, PREFIX, UNIQ, RATE = 4, 2000, 200, 30000      # copies; shared start and own tokens per prompt; prefill tokens per second (our choice)
REQS, SEED, POLICY_SEED, VNODES, KEYS = 12000, 11, 1, 150, 20000
WEIGHTS = 16381470720                             # Qwen3-8B weight bytes (safetensors index)
CARD = 81559 * 2**20                              # H100 80 GB as nvidia-smi shows it
PER_TOKEN = 2 * 36 * 8 * 128 * 2                  # K and V, 36 layers, 8 KV heads, 128 per head, 2 bytes
pool = CARD - WEIGHTS                             # all that is left after the weights: an upper bound
CAP = math.floor(pool / PER_TOKEN / PREFIX)       # whole prefixes one copy's cache holds
S_HIT, S_MISS = UNIQ / RATE, (PREFIX + UNIQ) / RATE
print(f"cache: {pool / 1e9:.1f} GB left after the weights = {round(pool / PER_TOKEN):,} tokens = {CAP} prefixes of {PREFIX:,} tokens")
print(f"a hit prefills {UNIQ} tokens in {S_HIT * 1000:.1f} ms, a miss prefills {PREFIX + UNIQ:,} tokens in {S_MISS * 1000:.1f} ms")

def pct(x, d=1): return f"{math.floor(x * 10 ** (d + 2) + 0.5) / 10 ** d:.{d}f}%"   # halves round up, as on the page

def mix(x):
    x ^= x >> 15; x = x * 48271 % MOD
    x ^= x >> 13; x = x * 69621 % MOD
    x ^= x >> 16
    return x
def hash_of(key, salt): return mix((key * 7919 + salt * 104729 + 12345) % MOD)
def lower_bound(a, v):
    lo, hi = 0, len(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] < v: lo = mid + 1
        else: hi = mid
    return lo
def make_ring(n):
    pts = sorted((hash_of(r * 1000 + v, 2), r) for r in range(n) for v in range(VNODES))
    return pts, [p[0] for p in pts], n
def first(ring, key):
    pts, keys, n = ring
    return pts[lower_bound(keys, hash_of(key, 3)) % len(pts)][1]
def walk(ring, key):                              # copies clockwise from the key, each once
    pts, keys, n = ring
    i, seen = lower_bound(keys, hash_of(key, 3)) % len(pts), []
    for j in range(len(pts)):
        if len(seen) >= n: break
        r = pts[(i + j) % len(pts)][1]
        if r not in seen: seen.append(r)
    return seen

def make_requests(K, hot, lam):                   # Poisson arrivals; prompt i has weight 1/(i+1); prompt 0 can be forced to a share
    x = SEED
    w, total = [1 / (i + 1) for i in range(K)], 0.0
    for v in w: total += v
    w = [v / total for v in w]
    if hot > 0:
        w0 = w[0]
        w = [hot] + [(1 - hot) * v / (1 - w0) for v in w[1:]]
    cum, a = [], 0.0
    for v in w:
        a += v; cum.append(a)
    out, t = [], 0.0
    for _ in range(REQS):
        x = x * 48271 % MOD; t += -math.log(x / MOD) / lam
        x = x * 48271 % MOD
        out.append((t, min(lower_bound(cum, x / MOD), K - 1)))
    return out

RING = make_ring(N)
def simulate(kind, par, reqs):
    x = POLICY_SEED
    free, q, head = [0.0] * N, [[] for _ in range(N)], [0] * N
    cache, busy, cnt = [dict() for _ in range(N)], [0.0] * N, [0] * N
    waits, hits, rr, tick = [], 0, 0, 0
    for t, p in reqs:
        load = []
        for r in range(N):
            while head[r] < len(q[r]) and q[r][head[r]] <= t: head[r] += 1
            load.append(len(q[r]) - head[r])
        tot = sum(load); mean = tot / N
        holds = [p in c for c in cache]
        if kind == 'round_robin': r = rr % N; rr += 1
        elif kind == 'least_load':
            m = min(load); c = [i for i in range(N) if load[i] == m]
            x = x * 48271 % MOD; r = c[x % len(c)]
        elif kind == 'prefix_hash': r = hash_of(p, 1) % N
        elif kind == 'ring': r = first(RING, p)
        elif kind == 'bounded':
            bound = math.ceil(par * (tot + 1) / N); order = walk(RING, p)
            r = next((y for y in order if load[y] + 1 <= bound), order[0])
        elif kind == 'score':
            best, c = -1e9, []
            for y in range(N):
                sc = (PREFIX if holds[y] else 0) / (PREFIX + UNIQ) - par * (load[y] - mean) / max(1, mean)
                if sc > best + 1e-12: best, c = sc, [y]
                elif abs(sc - best) <= 1e-12: c.append(y)
            x = x * 48271 % MOD; r = c[x % len(c)]
        else:                                     # sglang rule: follow the owner unless it is both twice as loaded and 4 requests more
            owners = [y for y in range(N) if holds[y]]
            others = [y for y in range(N) if not holds[y]] or list(range(N))
            if len(others) >= 2:
                x = x * 48271 % MOD; i = x % len(others)
                x = x * 48271 % MOD; j = x % (len(others) - 1)
                if j >= i: j += 1
                a, b = others[i], others[j]
            else: a = b = others[0]
            alt = a if load[a] <= load[b] else b
            if owners:
                A = owners[0]
                for y in owners:
                    if load[y] < load[A]: A = y
                r = alt if (load[A] > 2 * load[alt] and load[A] - load[alt] > 4) else A
            else: r = alt
        hit = holds[r]; hits += hit
        tick += 1; cache[r][p] = tick
        if len(cache[r]) > CAP: del cache[r][min(cache[r], key=cache[r].get)]
        start = max(t, free[r]); waits.append(start - t)
        svc = S_HIT if hit else S_MISS
        free[r] = start + svc; busy[r] += svc; cnt[r] += 1; q[r].append(free[r])
    end = max(reqs[-1][0], *free); waits.sort()
    util = max(busy) / end
    return hits / len(reqs), waits[math.floor(0.99 * len(waits))], util

SCENES = [('small', 20, 0, 120), ('big', 2000, 0, 120), ('hot', 20, 0.45, 360), ('both', 2000, 0.30, 100)]
POLICIES = [('round robin', 'round_robin', 0), ('least load', 'least_load', 0), ('prefix hash', 'prefix_hash', 0), ('hash ring', 'ring', 0),
            ('bounded c=1.25', 'bounded', 1.25), ('bounded c=2.0', 'bounded', 2.0),
            ('score beta=0.1', 'score', 0.1), ('score beta=0.5', 'score', 0.5), ('score beta=1.0', 'score', 1.0), ('sglang rule', 'sglang', 0)]
for sid, K, hot, lam in SCENES:
    reqs = make_requests(K, hot, lam)
    for name, kind, par in POLICIES:
        hit, p99, util = simulate(kind, par, reqs)
        wait = 'unstable' if util >= 0.99 else f"{p99 * 1000:.1f} ms"
        print(f"{sid} | {name}: hits {pct(hit)}, busiest copy {pct(util)} busy, p99 wait {wait}")

# A fifth copy joins four others: how many prompts change owner?
r4, r5 = make_ring(4), make_ring(5)
mod_moved = sum(1 for k in range(KEYS) if hash_of(k, 1) % 4 != hash_of(k, 1) % 5)
ring_moved = sum(1 for k in range(KEYS) if first(r4, k) != first(r5, k))
print(f"4 to 5 copies, {KEYS:,} prompts: hash mod N moves {pct(mod_moved / KEYS)}, the ring moves {pct(ring_moved / KEYS)}")

# By hand: 100 requests with one prompt, every cache big enough
print(f"100 requests, one prompt, {N} copies, round robin: {N} misses and {100 - N} hits")
print(f"5 prompts: {5 * N} first computations under round robin, 5 with perfect affinity, saving {pct(1 - 1 / N, 0)} of the first ones")
c, m = 1.25, 40
print(f"bounded loads, c={c}, {m} requests over {N} copies: cap ceil({c} x {m} / {N}) = {math.ceil(c * m / N)} against an even {m // N}")
