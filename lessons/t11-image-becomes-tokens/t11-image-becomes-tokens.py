# How an image becomes tokens (lesson 11.1): a toy patch embedding, then the token and memory arithmetic for LLaVA-1.5-7B. Standard library only.
MUL, MOD = 48271, 2147483647                      # Park-Miller random numbers, the same as the page's

def stream(seed):
    x = seed
    while True:
        x = x * MUL % MOD
        yield x

side, patch, dim = 12, 4, 3                       # a 12 x 12 grey image, 4 x 4 patches, 3 numbers per patch vector
g = side // patch
n, flat = g * g, patch * patch
px = stream(5)
img = [[next(px) % 10 for _ in range(side)] for _ in range(side)]
wr = stream(9)
W = [[next(wr) % 5 - 2 for _ in range(dim)] for _ in range(flat)]
pr = stream(13)
pos = [[next(pr) % 11 - 5 for _ in range(dim)] for _ in range(n)]
patches = [[img[a * patch + r][b * patch + c] for r in range(patch) for c in range(patch)] for a in range(g) for b in range(g)]
embed = lambda p: [sum(p[i] * W[i][j] for i in range(flat)) for j in range(dim)]
E = [embed(p) for p in patches]
S = E[:]; S[0], S[8] = E[8], E[0]                 # swap patches 0 and 8
key = lambda L: sorted(tuple(v) for v in L)
add = lambda L: [[x + pos[i][j] for j, x in enumerate(v)] for i, v in enumerate(L)]
print(f"image {side}x{side}, patch {patch}: {n} patches of {flat} numbers, each embedded to {dim}")
print(f"patch 0 embeds to {E[0]}")
print(f"swap patches 0 and 8: same set of vectors without positions: {key(E) == key(S)}; with positions: {key(add(E)) == key(add(S))}")

# LLaVA-1.5-7B: llava-hf/llava-1.5-7b-hf vision_config, and the Vicuna-7B-v1.5 config for the language side
size, p, ch = 336, 14, 3
vis, llm, layers, heads, kv_heads = 1024, 4096, 32, 32, 32
grid = size // p
tokens = grid * grid
print(f"LLaVA-1.5-7B: {size} / {p} = {grid} per side, {tokens} patches, {p * p * ch} numbers per patch")
w = vis * llm + llm * llm
print(f"projector weights: {vis:,} x {llm:,} + {llm:,} x {llm:,} = {w:,}")
per_tok = 2 * layers * kv_heads * (llm // heads) * 2   # keys and values, every layer, 2 bytes each (fp16)
print(f"one image: {tokens} positions x {per_tok:,} bytes = {tokens * per_tok / 1048576:.0f} MiB of KV cache (fp16)")
