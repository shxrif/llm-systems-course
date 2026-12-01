# Block tables for hybrid models (lesson 5.8a): groups, blocks held, and the prefix-cache scan. Standard library only.
BLOCK = 16                                        # tokens per block: our choice, as in the design doc's example
def blocks_for(n): return -(-n // BLOCK)
def freed(n, w): return max(0, n - w + 1) // BLOCK         # blocks wholly below the window
def held(n, w): return blocks_for(n) - freed(n, w)
def plan(full, sw):                               # the doc's rule: group size = the smaller layer count; the last group is padded
    size, groups = min(full, sw), []
    for kind, count in (('full', full), ('sw', sw)):
        while count > 0: groups.append((kind, min(size, count))); count -= size
    return size, groups
def fmt(x): return f"{x:,}"

full, sw, window, tokens = 10, 20, 32, 112        # the design doc's toy
size, groups = plan(full, sw)
per = [blocks_for(tokens) if k == 'full' else held(tokens, window) for k, _ in groups]
print(f"toy: {len(groups)} groups of {size} layers; blocks per group {' '.join(map(str, per))} = {sum(per)}; if every group kept all tokens: {len(groups) * blocks_for(tokens)}")
nid = 0
for g, (kind, _) in enumerate(groups):
    row = []
    for i in range(blocks_for(tokens)):
        if kind == 'sw' and i < freed(tokens, window): row.append('-')
        else: row.append(str(nid)); nid += 1
    print(f"group {g} ({kind}): {' '.join(row)}")
for n in (16, 32, 112, 1024, 32768):
    print(f"window {window}, {fmt(n)} tokens: full group holds {fmt(blocks_for(n))} blocks, window group holds {held(n, window)}")

def memory(full, sw, w, per_tok_layer, n):
    size, groups = plan(full, sw)
    page = size * BLOCK * per_tok_layer
    blocks = sum(blocks_for(n) if k == 'full' else held(n, w) for k, _ in groups)
    return len(groups), size, page, blocks, len(groups) * blocks_for(n)
for name, full, sw, w, ptl in (('Qwen3-8B shape (what-if)', 6, 30, 1024, 2 * 8 * 128 * 2), ('gpt-oss-20b', 12, 12, 128, 2 * 8 * 64 * 2)):
    g, size, page, blocks, naive = memory(full, sw, w, ptl, 32768)
    print(f"{name}, {full} full + {sw} windowed (window {fmt(w)}), 32,768 tokens: {g} groups of {size} layers; {fmt(blocks)} blocks of {fmt(page)} bytes = {fmt(blocks * page)} bytes; every group full: {fmt(naive)} blocks = {fmt(naive * page)} bytes")

size, groups = plan(10, 52)                       # Gemma-3-27b as the doc counts it
pad = sum(size - n for _, n in groups)
print(f"Gemma-3-27b as the doc counts it: {len(groups)} groups of {size} layers, {pad} padding layers in {len(groups) * size} slots")

state = 32 * 128 * 128 * 2 + (2 * 16 * 128 + 32 * 128) * 4 * 2     # Qwen3-Next config: temporal state + convolution state, BF16
per_tok = 2 * 2 * 256 * 2                         # one full-attention layer, one token: K and V, 2 heads of 256, BF16
print(f"Qwen3-Next-80B-A3B: a state of {fmt(state)} bytes = {-(-state // per_tok)} tokens of one full-attention layer ({fmt(per_tok)} bytes each)")

def valid(cached, n, w): return n >= 1 and all(t in cached for t in range(max(0, n - (w - 1)), n))
def scan(cached, max_len, w):                     # right to left, block size 1
    run = steps = 0
    for i in range(max_len - 1, -1, -1):
        steps += 1
        if i in cached:
            run += 1
            if run >= w - 1: return i + run, steps, True
        else: run = 0
    return run, steps, False
cached = {2, 3, 4, 5, 11, 12, 13}
print(f"window 4, 15-token prompt: the window group alone could serve hits of {' '.join(str(n) for n in range(1, 15) if valid(cached, n, 4))} tokens; the right-to-left scan stops at {scan(cached, 14, 4)[0]} after {scan(cached, 14, 4)[1]} checks")
hit, steps, _ = scan(cached, 10, 4)
print(f"full group cached for tokens 0-9: the window scan inside that gives {hit} after {steps} checks")

x, runs, T, w = 11, 5000, 30, 4                   # random cache states with made-up odds, Park-Miller numbers as in the page
sum_full = sum_hybrid = sum_steps = agree = 0
for _ in range(runs):
    fs, ss = set(), set()
    for t in range(T):
        x = x * 48271 % 2147483647
        if x % 16 != 0: fs.add(t)
        x = x * 48271 % 2147483647
        if x % 4 != 0: ss.add(t)
    f = 0
    while f < T - 1 and f in fs: f += 1
    hit, steps, _ = scan(ss, f, w)
    best = max([n for n in range(1, f + 1) if valid(ss, n, w)] or [0])
    agree += best == hit; sum_full += f; sum_hybrid += hit; sum_steps += steps
print(f"{fmt(runs)} random cache states, {T}-token prompts: full group alone {sum_full / runs:.2f} tokens on average, hybrid {sum_hybrid / runs:.2f}; window scan agrees with a brute-force search in {fmt(agree)} of {fmt(runs)}; it checked {sum_steps / runs:.2f} positions on average")
