# Fusion and FlashAttention (lesson 3.6): two seeded toys that prove the tricks give the same answer, and the trip counts for Qwen3-8B on one H100. Standard library only.
from math import exp, ceil

def park_miller(x):
    return x * 48271 % 2147483647

# 1. Online softmax: one running maximum m and running sum l, block by block, against the plain softmax.
x, scores = 7, []
for _ in range(16):
    x = park_miller(x)
    scores.append(x % 19 - 9)
top = max(scores)
plain = [exp(a - top) for a in scores]
z = sum(plain)
m, l = -float("inf"), 0.0
for i in range(0, 16, 4):
    blk = scores[i:i + 4]
    m_new = max(m, max(blk))
    l = l * exp(m - m_new) + sum(exp(a - m_new) for a in blk)   # the old sum, rescaled, plus this block
    m = m_new
diff = max(abs(exp(a - m) / l - p / z) for a, p in zip(scores, plain))
print(f"online softmax toy: 16 scores in 4 blocks; running max {m:g}, running sum {l:.4f}; same as the plain softmax to 1e-12: {diff < 1e-12}")

# 2. Tiled attention: 8 rows, head size 4, K and V taken 2 rows at a time, against plain attention.
x = 11
def nxt():
    global x
    x = park_miller(x)
    return (x % 9 - 4) / 4
mat = lambda: [[nxt() for _ in range(4)] for _ in range(8)]
Q, K, V = mat(), mat(), mat()
dot = lambda a, b: sum(p * q for p, q in zip(a, b))
ref, tiled = [], []
for q in Q:
    s = [dot(q, k) for k in K]
    mx = max(s)
    e = [exp(a - mx) for a in s]
    zz = sum(e)
    ref.append([sum(e[j] / zz * V[j][c] for j in range(8)) for c in range(4)])
    mm, ll, o = -float("inf"), 0.0, [0.0] * 4
    for j in range(0, 8, 2):
        sb = [dot(q, k) for k in K[j:j + 2]]
        mn = max(mm, *sb)
        f = exp(mm - mn)
        eb = [exp(a - mn) for a in sb]
        ll = ll * f + sum(eb)
        o = [acc * f + sum(w * V[j + jj][c] for jj, w in enumerate(eb)) for c, acc in enumerate(o)]
        mm = mn
    tiled.append([a / ll for a in o])
d2 = max(abs(a - b) for r, t in zip(ref, tiled) for a, b in zip(r, t))
print(f"tiled attention toy: 8 rows, head size 4, K and V in blocks of 2; same output as plain attention to 1e-12: {d2 < 1e-12}; score numbers written to memory: plain {2 * 8 * 8}, tiled 0")

# 3. Trip counts for Qwen3-8B, a 4096-token prompt, one H100 SXM (floors by our model, not measurements).
N, d, heads, layers, vb = 4096, 128, 32, 36, 2
sram_vals = 228 * 1024 // vb                      # one SM's shared memory, in BF16 values
bw, dense = 3.35e12, 1979e12 / 2                  # the NVIDIA H100 page: bytes per second; dense BF16 FLOPS
def plain_values(n, hd): return 4 * n * n + 4 * n * hd
def tiled_values(n, hd):
    passes = ceil(n / ceil(sram_vals / (4 * hd)))
    return 2 * n * hd + passes * (3 * n * hd + 4 * n), passes, ceil(sram_vals / (4 * hd))
p, (t, passes, bc) = plain_values(N, d), tiled_values(N, d)
p64, (t64, _, _) = plain_values(N, 64), tiled_values(N, 64)
print(f"Qwen3-8B, 4096-token prompt, one head: plain attention moves {p} values; Algorithm 1 moves {t} ({passes} passes over Q, tile width {bc}); {p / t:.2f}x fewer; with head size 64: {p64 / t64:.2f}x fewer")
mem = lambda v: v * vb * heads / bw
math_s = 4 * N * N * d * heads / dense
print(f"one layer, 32 heads, floors: plain memory {mem(p) * 1000:.2f} ms, tiled memory {mem(t) * 1000:.2f} ms, maths {math_s * 1000:.2f} ms")

# 4. A toy chain of three elementwise steps (scale, add, silu) on a tensor the size of the MLP middle (intermediate_size 12288).
tensor = N * 12288 * vb
print(f"toy chain of 3 elementwise steps on a 4096 x 12288 tensor: unfused 6 passes {6 * tensor / bw * 1e6:.0f} us, fused 2 passes {2 * tensor / bw * 1e6:.0f} us")

# 5. Shared memory against HBM on one H100, and one 128 x 128 x 128 attention tile on two chips (rates per SM and per clock: the FlashAttention-4 paper).
hz = dense / (132 * 4096)                         # the clock implied by the dense peak: 132 SMs, 4096 BF16 operations per clock each
sram = hz * 128 * 132                             # 128 bytes read per clock per SM
print(f"H100 shared memory: {hz / 1e9:.2f} GHz, {hz * 128 / 1e9:.0f} GB/s per SM, {sram / 1e12:.1f} TB/s for the card, {sram / bw:.1f}x HBM")
t = 128
print(f"one tile: multiplies {4 * t**3 // 4096} clocks on Hopper, {4 * t**3 // 8192} on B200; exponentials {t * t // 16} clocks on both")
