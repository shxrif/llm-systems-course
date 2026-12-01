# Matrix multiply for Qwen3-8B (lesson 0.2): shapes, FLOPs and rank. Standard library only.
from fractions import Fraction

x = 7                                             # Park-Miller random numbers, the same as the page's
def nxt():
    global x
    x = x * 48271 % 2147483647
    return x % 9                                  # whole numbers from 0 to 8
def mat(rows, cols): return [[nxt() for _ in range(cols)] for _ in range(rows)]
def matmul(A, B):
    macs = 0
    C = [[0] * len(B[0]) for _ in A]
    for i in range(len(A)):
        for j in range(len(B[0])):
            for t in range(len(B)):
                C[i][j] += A[i][t] * B[t][j]; macs += 1
    return C, macs
def rank(M):                                      # exact row reduction with fractions
    R = [[Fraction(v) for v in row] for row in M]; rk = 0
    for c in range(len(R[0])):
        p = next((i for i in range(rk, len(R)) if R[i][c] != 0), None)
        if p is None: continue
        R[rk], R[p] = R[p], R[rk]
        for i in range(rk + 1, len(R)):
            f = R[i][c] / R[rk][c]
            R[i] = [a - f * b for a, b in zip(R[i], R[rk])]
        rk += 1
        if rk == len(R): break
    return rk

m, k, n = 4, 3, 2
A, B = mat(m, k), mat(k, n)
C, macs = matmul(A, B)
print(f"toy: ({m}x{k}) times ({k}x{n}) gives {m}x{n}: {macs} multiply-adds, {2 * macs} FLOPs")
print(f"C = {C}")
d, r0 = 6, 2
U, V = mat(d, r0), mat(r0, d)
W, _ = matmul(U, V)
Rnd = mat(d, d)
print(f"rank of a random {d}x{d} matrix: {rank(Rnd)}; rank of ({d}x{r0}) times ({r0}x{d}): {rank(W)}; stored {d * d} against {2 * d * r0}")

# Qwen3-8B config.json: hidden_size 4096, intermediate_size 12288, 32 heads of size 128
h, ff, heads, hd, bpn = 4096, 12288, 32, 128, 2   # bpn: bytes per number in BF16
one = 2 * 1 * h * ff
print(f"feed-forward matrix {h}x{ff}: one token = {one:,} FLOPs; weights {h * ff * bpn:,} bytes (BF16); {1 * h * ff / (1 * h + h * ff + ff):.2f} FLOPs per byte")
T = 512
print(f"{T} tokens: {2 * T * h * ff:,} FLOPs; {T * h * ff / (T * h + h * ff + T * ff):.1f} FLOPs per byte")
q, rk = heads * hd, 16
print(f"query matrix {h}x{q} at rank {rk}: {h * q:,} numbers against {rk * (h + q):,} ({h * q // (rk * (h + q))}x fewer); per token {2 * h * q:,} against {2 * h * rk + 2 * rk * q:,} FLOPs")
