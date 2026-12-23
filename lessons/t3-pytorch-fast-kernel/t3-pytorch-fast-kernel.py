# Lesson 3.7: trips to memory, fused or not, and how many 32-byte pieces one warp touches. Standard library only. No GPU is used.
bw = 3.35e12                                       # bytes per second: H100 SXM, NVIDIA's page

# 1. The Triton tutorial's count for softmax of an M x N matrix, operation by operation: (name, elements read, elements written)
M, N = 4096, 1024
soft = [('row max', M * N, M), ('subtract max', M * N + M, M * N), ('exp', M * N, M * N), ('row sum', M * N, M), ('divide', M * N + M, M * N)]
r = sum(o[1] for o in soft); w = sum(o[2] for o in soft)
print(f"softmax {M:,} x {N:,}: eager reads {r:,} writes {w:,} elements; fused reads {M * N:,} writes {M * N:,}; {(r + w) / (2 * M * N):.3f}x fewer")

# 2. Qwen3-8B's MLP line: down(silu(gate(x)) * up(x)). Eager runs silu, then the multiply.
T, inter, layers, b = 2048, 12288, 36, 2            # tokens (our pick), intermediate_size and layers (config.json), BF16 bytes
eager = [('silu', T * inter, T * inter), ('multiply', 2 * T * inter, T * inter)]
fused = [('silu*up', 2 * T * inter, T * inter)]
eb = sum(o[1] + o[2] for o in eager) * b; fb = sum(o[1] + o[2] for o in fused) * b
print(f"SwiGLU {T:,} tokens: eager {eb:,} bytes ({eb // (T * inter * b)} passes), fused {fb:,} bytes ({fb // (T * inter * b)} passes); per layer {eb / bw * 1e6:.1f} us vs {fb / bw * 1e6:.1f} us at 3.35 TB/s")
print(f"all {layers} layers: {eb / bw * layers * 1000:.2f} ms vs {fb / bw * layers * 1000:.2f} ms, {(eb - fb) / bw * layers * 1000:.2f} ms saved")

# 3. One warp (32 threads) loads one value each; the memory system moves 32-byte pieces.
def segs(addrs): return len({a // 32 for a in addrs})
def warp(stride, word, off=0): return [(k * stride + off) * word for k in range(32)]
for s in (1, 2, 4, 8, 32):
    g = segs(warp(s, 4)); print(f"4-byte words, stride {s}: {g} pieces, {32 * 4 / (g * 32) * 100:.1f}% useful")
g = segs(warp(1, 4, 1)); print(f"4-byte words, stride 1 but shifted by one word: {g} pieces, {32 * 4 / (g * 32) * 100:.1f}% useful")
row, col = segs(warp(1, 2)), segs(warp(4096, 2))
print(f"BF16 row read: {row} pieces, {64 / (row * 32) * 100:.1f}% useful; column read of a 4,096-wide matrix: {col} pieces, {64 / (col * 32) * 100:.2f}% useful")

# 4. Random reads from a 4,096-value table of 4-byte values, Park-Miller numbers (the same as the page's).
x, total, warps = 7, 0, 2000
for _ in range(warps):
    addrs = []
    for _ in range(32):
        x = x * 48271 % 2147483647; addrs.append(x % 4096 * 4)
    total += segs(addrs)
print(f"random reads: {total / warps:.2f} pieces per warp on average ({warps:,} warps; the table is {4096 * 4 // 32} pieces)")

# 5. The tutorial's vector add: size 98432, blocks of 1024.
size, block = 98432, 1024
progs = -(-size // block)
print(f"vector of {size:,} with blocks of {block:,}: {progs} programs, {progs * block - size} masked lanes")

# 6. The same MLP with its three matrix multiplies at the dense BF16 peak, and the small work done three ways (floors, added one after another).
mm = 2 * T * 4096 * inter / (1979e12 / 2)           # seconds for one multiply: 4,096 is Qwen3-8B's hidden size
for name, passes in (('separate', 5), ('fused together', 3), ('inside the multiplies', 1)):
    small = passes * T * inter * b / bw
    print(f"{name}: {passes} passes, {small * 1e6:.1f} us; whole MLP {(3 * mm + small) * 1e6:.0f} us")
print(f"one multiply {mm * 1e6:.0f} us; whole MLP {(3 * mm + 5 * T * inter * b / bw) / (3 * mm + T * inter * b / bw):.2f}x faster at best")
