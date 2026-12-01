# Which kernel language? (lesson 3.7a): a CuTe-style layout and the tile-versus-SM count for Qwen3-8B's MLP. Standard library only.
# Reading-lesson demo: it runs no GPU code and no kernel language. The arithmetic is ours.
hidden, ffn, sms = 4096, 12288, 132               # Qwen3-8B config.json; H100 SXM5 SM count (NVIDIA Hopper blog)

def offsets(shape, stride):                       # CuTe's order: the first coordinate changes fastest
    return [i * stride[0] + j * stride[1] for j in range(shape[1]) for i in range(shape[0])]
for name, shape, stride in (('column-major', (2, 4), (1, 2)), ('row-major', (2, 4), (4, 1)), ('padded rows', (2, 4), (12, 1))):
    print(f"layout {name} ({shape[0]},{shape[1]}):({stride[0]},{stride[1]}) offsets {' '.join(map(str, offsets(shape, stride)))}")
print(f"Qwen3-8B weight ({ffn},{hidden}):({hidden},1): one step down a row = {hidden}, one step along a row = 1")

def cdiv(a, b): return -(-a // b)
def grid(tokens, bm, bn):                         # programs for the (tokens x ffn) output; one program per SM at a time
    programs = cdiv(tokens, bm) * cdiv(ffn, bn)
    rounds = cdiv(programs, sms)
    return programs, rounds, max(0, sms - programs), programs / (rounds * sms)
for tokens, bm, bn in ((1, 128, 256), (1, 128, 128), (1, 128, 64), (1, 128, 32), (2048, 128, 128)):
    programs, rounds, idle, fill = grid(tokens, bm, bn)
    print(f"{tokens} tokens, tile {bm} x {bn}: {programs:,} programs, {rounds} rounds, {idle} idle SMs, {fill:.0%} of slots used")
