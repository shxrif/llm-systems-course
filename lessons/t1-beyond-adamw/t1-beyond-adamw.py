# Beyond AdamW (lesson 1.7): the Newton-Schulz steps of Muon on a 6 x 4 toy update matrix whose singular values we chose,
# plus the optimizer-memory and cost arithmetic for the Qwen3-8B shapes. Standard library only; no GPU, no PyTorch.
import math
rows, cols, seed, span, sv, eps = 6, 4, 1, 2001, [5, 1, 0.2, 0.05], 1e-7
a, b, c, steps = 3.4445, -4.7750, 2.0315, 5

def T(M): return [list(r) for r in zip(*M)]
def mm(A, B): return [[sum(A[i][k] * B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]
def fro(M): return math.sqrt(sum(sum(v * v for v in r) for r in M))

x = seed
def draw(n):
    global x
    out = []
    for _ in range(n):
        x = x * 48271 % 2147483647                 # Park-Miller
        out.append((x % span) / 1000 - 1)
    return out

def gs(vs):                                         # Gram-Schmidt, in order
    out = []
    for v in vs:
        w = v[:]
        for u in out:
            d = sum(wi * ui for wi, ui in zip(w, u)); w = [wi - d * ui for wi, ui in zip(w, u)]
        n = math.sqrt(sum(wi * wi for wi in w)); out.append([wi / n for wi in w])
    return out

k = len(sv)
P = gs([draw(rows) for _ in range(k)]); Q = gs([draw(cols) for _ in range(k)])
G = [[sum(sv[m] * P[m][i] * Q[m][j] for m in range(k)) for j in range(cols)] for i in range(rows)]

def step(X):
    wide = len(X) > len(X[0]); Y = T(X) if wide else X
    A = mm(Y, T(Y)); A2 = mm(A, A)
    B = [[b * v + c * A2[i][j] for j, v in enumerate(r)] for i, r in enumerate(A)]
    BX = mm(B, Y); Z = [[a * v + BX[i][j] for j, v in enumerate(r)] for i, r in enumerate(Y)]
    return T(Z) if wide else Z

def along(X): return [sum(P[j][i] * sum(X[i][cc] * Q[j][cc] for cc in range(cols)) for i in range(rows)) for j in range(k)]
def err(X):
    M = mm(T(X), X); return fro([[v - (1 if i == j else 0) for j, v in enumerate(r)] for i, r in enumerate(M)])
def rms(X): return math.sqrt(sum(v * v for r in X for v in r) / (len(X) * len(X[0])))

nrm = fro(G) + eps
print(f"toy {rows} x {cols}, singular values {', '.join(str(v) for v in sv)}; norm {nrm:.4f}")
X = [[v / nrm for v in r] for r in G]
for i in range(steps + 1):
    if i: X = step(X)
    s = along(X)
    print(f"NS step {i}: singular values {', '.join(f'{v:.4f}' for v in s)}; error {err(X):.4f}; spread {max(s) / min(s):.2f}")
print(f"orthogonal {rows} x {cols} update RMS = {1 / math.sqrt(rows):.4f}; after step {steps} RMS = {rms(X):.4f}")

# Qwen3-8B shapes (config.json)
hidden, inter, layers, heads, kv, hd, vocab = 4096, 12288, 36, 32, 8, 128, 151936
qd, kd = heads * hd, kv * hd
mat = layers * (hidden * qd + 2 * hidden * kd + qd * hidden + 3 * hidden * inter)
rest = 2 * vocab * hidden + layers * (2 * hidden + 2 * hd) + hidden
total = mat + rest
print(f"Qwen3-8B parameters: {total:,}; Muon matrices {mat:,} ({mat / total * 100:.1f}%); AdamW rest {rest:,}")
print(f"optimizer state (bytes): AdamW 32-bit {8 * total:,}; Muon + AdamW {4 * mat + 8 * rest:,}; AdamW 8-bit {2 * total:,}")
batch = 4194304
print(f"Muon FLOP overhead at most {steps} x {hidden} / {batch:,} = {steps * hidden / batch * 100:.2f}%")
for name, A, B in (('q_proj, o_proj', hidden, qd), ('k_proj, v_proj', kd, hidden), ('gate, up, down', inter, hidden)):
    print(f"{name}: {A} x {B}, orthogonal RMS {1 / math.sqrt(max(A, B)):.4f}, scale {0.2 * math.sqrt(max(A, B)):.2f}")
