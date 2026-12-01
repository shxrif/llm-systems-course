# Forgetting tokens on Qwen3-8B (lesson 5.36): the cache per request under three policies, how many requests fit, the step floor,
# and a toy with made-up attention scores. Standard library only. Nothing here is measured: no GPU, no model, no eviction method run.
import math

layers, kv_heads, head_dim = 36, 8, 128                         # Qwen3-8B config.json
kv_tok = 2 * kv_heads * head_dim * layers * 2                   # BF16 K and V of one token, all layers
print(f"cache per token: {layers} layers x {kv_heads} KV heads x {head_dim} x 2 x 2 bytes = {kv_tok:,} bytes")

sinks, recent, budget_share = 4, 1020, 0.2                      # StreamingLLM's 4 + 1020 cache; H2O's 20% budget
win = sinks + recent
GB = 1e9
for n in (850, 4096, 32768, 40960):
    h = math.ceil(budget_share * n)
    print(f"context {n:,}: full {n * kv_tok / GB:.3f} GB, {sinks} + {recent} window {min(n, win) * kv_tok / GB:.3f} GB, 20% budget {h * kv_tok / GB:.3f} GB")

bf16_file = sum([3996250744, 3993160032, 3959604768, 3187841392, 1244659840])   # lesson 5.34: the Hub's listing
pool = 0.92 * 80 * 10**9 - bf16_file                            # 92 percent of the 80 GB card minus the file; reserve not subtracted
long = 40960
n_full, n_win, n_bud = (pool / (t * kv_tok) for t in (long, win, math.ceil(budget_share * long)))
print(f"pool {pool / GB:.2f} GB holds {n_full:.1f} requests of {long:,} tokens; with {win} kept: {n_win:.1f}; with a 20% budget: {n_bud:.1f}")

params = 8190735360                                             # Qwen3-8B, the Hub's parameter count
weights = params * 2                                            # every stored weight, BF16 (lesson 5.12's floor)
bw = 3.35e12                                                    # H100 SXM memory bandwidth, bytes per second
emb = 151936 * 4096 * 2                                         # embedding table parameters, untied (config vocabulary x hidden x 2)
layer_params = params - emb                                     # the matrix-multiply parameters the compute term counts
flops = 1979e12 / 2                                             # H100 BF16 dense FLOPS (sparse figure halved), lessons 5.12 and 5.28
def floor_s(reqs, tokens):                                      # lesson 5.12's floor: the larger of the compute time and the bytes time
    compute = 2 * reqs * layer_params / flops                   # 2 FLOPs per parameter per token; attention maths not counted
    memory = (weights + reqs * tokens * kv_tok + reqs * kv_tok) / bw   # every stored weight, every request's cache
    return max(compute, memory), 'compute' if compute > memory else 'memory'
def floor_ms(reqs, tokens):
    return floor_s(reqs, tokens)[0] * 1000
same = int(n_full)
print(f"step floor for {same} requests at {long:,} tokens: full {floor_ms(same, long):.1f} ms, {win} kept {floor_ms(same, win):.1f} ms")
whole = {'full': int(n_full), 'budget': int(n_bud), 'window': int(n_win)}
kept = {'full': long, 'budget': math.ceil(budget_share * long), 'window': win}
print(f"whole requests that fit: full {whole['full']}, 20% budget {whole['budget']}, window {whole['window']}")
cells = {k: floor_s(whole[k], kept[k]) for k in whole}
print("step floor with those requests: " + ", ".join(f"{k} {cells[k][0] * 1000:.1f} ms ({cells[k][1]})" for k in cells)
      + "; at most tokens per second by our floor: " + ", ".join(f"{k} {whole[k] / cells[k][0]:,.0f}" for k in cells))

# Toy: made-up attention scores over a 400-token context (sinks, a few heavy tokens, recent tokens, noise).
n, dim, heavy_n, obs, steady_q, needle_q, B, seed = 400, 4, 6, 32, 32, 32, 80, 5360
bonus = dict(sink=7, heavy=6, recent=4.5, span=16, needle=6)
x = seed
def rnd():
    global x
    x = x * 48271 % 2147483647
    return x / 2147483647
v = [[(rnd() * 2 - 1) * (0 if j < sinks else 1) for _ in range(dim)] for j in range(n)]   # a sink adds nothing: its value is zero
heavy = set()
while len(heavy) < heavy_n:
    heavy.add(sinks + math.floor(rnd() * (n - B - sinks)))
def logits(needle_pos):
    return [(rnd() * 2 - 1) + (bonus['sink'] if j < sinks else 0) + (bonus['heavy'] if j in heavy else 0)
            + (bonus['recent'] if j >= n - bonus['span'] else 0) + (bonus['needle'] if j == needle_pos else 0) for j in range(n)]
def soft(l):
    m = max(l); e = [math.exp(a - m) for a in l]; z = 0.0
    for a in e: z += a
    return [a / z for a in e]
acc = [0.0] * n
for _ in range(obs):
    for j, w in enumerate(soft(logits(-1))): acc[j] += w
steady = [(logits(-1), -1) for _ in range(steady_q)]
needles = []
for _ in range(needle_q):
    p = sinks + math.floor(rnd() * (n - B - sinks))
    needles.append((logits(p), p))
half = B // 2
order = sorted(range(n - half), key=lambda j: (-acc[j], j))
idx = list(range(n))
for i in range(B):
    r = i + math.floor(rnd() * (n - i))
    idx[i], idx[r] = idx[r], idx[i]
keep = {
    'full': set(range(n)),
    'recent': {j for j in range(n) if j >= n - B},
    'sinks + recent': {j for j in range(n) if j < sinks or j >= n - (B - sinks)},
    'heavy + recent': set(order[:half]) | {j for j in range(n) if j >= n - half},
    'random': set(idx[:B]),
}
def out(w):
    res = []
    for d in range(dim):
        a = 0.0
        for j in range(n): a += w[j] * v[j][d]
        res.append(a)
    return res
def norm(o):
    a = 0.0
    for b in o: a += b * b
    return math.sqrt(a)
def run(queries, name):
    err = mass = 0.0; kept = 0
    for l, p in queries:
        m = max(l); e = [math.exp(a - m) for a in l]; z = 0.0
        for a in e: z += a
        full = out([a / z for a in e])
        zk = 0.0
        for j, a in enumerate(e):
            if j in keep[name]: zk += a
        part = out([a / zk if j in keep[name] else 0 for j, a in enumerate(e)])
        err += norm([part[d] - full[d] for d in range(dim)]) / norm(full)
        mass += zk / z
        if p >= 0 and p in keep[name]: kept += 1
    return err / len(queries), mass / len(queries), kept
for name in keep:
    se, sm, _ = run(steady, name)
    ne, _, nk = run(needles, name)
    print(f"{name}: {len(keep[name])} kept; steady error {se:.3f}, attention kept {sm:.3f}; needle error {ne:.3f}, needle kept {nk} of {len(needles)}")
