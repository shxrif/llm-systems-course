# One transformer block (lesson 2.5): count Qwen3-8B's weights by part, then run a tiny block. Standard library only.
import math
H, FF, nQ, nKV, hd, L, V = 4096, 12288, 32, 8, 128, 36, 151936      # Qwen3-8B config.json

def block_params(H, FF, nQ, nKV, hd):
    attn = H * nQ * hd + 2 * H * nKV * hd + nQ * hd * H             # Q, K, V, O matrices (no biases)
    qk = 2 * hd                                                      # the two query/key norm weights
    mlp = 3 * H * FF                                                 # gate, up, down
    norms = 2 * H                                                    # the norm before attention and before the MLP
    return attn, qk, mlp, norms

attn, qk, mlp, norms = block_params(H, FF, nQ, nKV, hd)
block = attn + qk + mlp + norms
print(f"Qwen3-8B, one block: attention matrices {attn:,} + query/key norms {qk:,} + MLP {mlp:,} + block norms {norms:,} = {block:,}")
total = L * block + 2 * V * H + H
print(f"{L} blocks + two vocabulary tables + last norm = {total:,} parameters; x 2 bytes = {total * 2:,} (the saved index says 16,381,470,720)")

# The toy block: the same layer, tiny. Park-Miller random numbers, the same as the page's.
tH, tFF, tQ, tKV, thd, T = 8, 16, 4, 2, 2, 4
x, eps = 7, 1e-6
def draw():
    global x
    x = x * 48271 % 2147483647
    return (x / 2147483647 - 0.5) * 0.8
def mat(r, n): return [[draw() for _ in range(n)] for _ in range(r)]
X = mat(T, tH)
W = {'q': mat(tH, tQ * thd), 'k': mat(tH, tKV * thd), 'v': mat(tH, tKV * thd), 'o': mat(tQ * thd, tH), 'gate': mat(tH, tFF), 'up': mat(tH, tFF), 'down': mat(tFF, tH)}
ln1, ln2, qn, kn = [1.0] * tH, [1.0] * tH, [1.0] * thd, [1.0] * thd
new_row = [draw() for _ in range(tH)]
counted = sum(len(m) * len(m[0]) for m in W.values()) + len(ln1) + len(ln2) + len(qn) + len(kn)
formula = sum(block_params(tH, tFF, tQ, tKV, thd))
def mv(v, m): return [sum_(v[i] * m[i][j] for i in range(len(v))) for j in range(len(m[0]))]
def sum_(it):
    t = 0
    for e in it: t += e
    return t
def rms(v, w):
    r = 1 / math.sqrt(sum_(e * e for e in v) / len(v) + eps)
    return [e * r * w[i] for i, e in enumerate(v)]
def run(inp):
    h = [rms(r, ln1) for r in inp]
    q = [mv(r, W['q']) for r in h]; k = [mv(r, W['k']) for r in h]; v = [mv(r, W['v']) for r in h]
    heads = lambda r, n: [r[i * thd:(i + 1) * thd] for i in range(n)]
    qh = [[rms(e, qn) for e in heads(r, tQ)] for r in q]; kh = [[rms(e, kn) for e in heads(r, tKV)] for r in k]; vh = [heads(r, tKV) for r in v]
    att = []
    for t in range(len(inp)):
        cat = []
        for i in range(tQ):
            j = i // (tQ // tKV)
            s = [sum_(qh[t][i][e] * kh[u][j][e] for e in range(thd)) / math.sqrt(thd) for u in range(t + 1)]
            mx = max(s); ex = [math.exp(e - mx) for e in s]; z = sum_(ex)
            for e in range(thd): cat.append(sum_((ex[u] / z) * vh[u][j][e] for u in range(t + 1)))
        att.append(mv(cat, W['o']))
    x2 = [[e + att[t][j] for j, e in enumerate(r)] for t, r in enumerate(inp)]
    h2 = [rms(r, ln2) for r in x2]
    mlp_out = []
    for r in h2:
        g, u = mv(r, W['gate']), mv(r, W['up'])
        mlp_out.append(mv([(e / (1 + math.exp(-e))) * u[i] for i, e in enumerate(g)], W['down']))
    return [[e + mlp_out[t][j] for j, e in enumerate(r)] for t, r in enumerate(x2)], att, mlp_out, h
out, att, mlp_out, h = run(X)
out2 = run([r if t < T - 1 else new_row for t, r in enumerate(X)])[0]
diff = lambda rows: max(abs(out[t][j] - out2[t][j]) for t in rows for j in range(tH))
rebuilt = [[e + att[t][j] + mlp_out[t][j] for j, e in enumerate(r)] for t, r in enumerate(X)]
resid = max(abs(out[t][j] - rebuilt[t][j]) for t in range(T) for j in range(tH))
print(f"toy block: {tH} wide, {tQ} query heads, {tKV} key/value heads of {thd}, MLP width {tFF}, {T} tokens")
print(f"weights: {counted} counted in the matrices and norms, {formula} from the formula")
print(f"shape: {len(X)} x {len(X[0])} in, {len(out)} x {len(out[0])} out")
print(f"change the last token: earlier rows move by at most {diff(range(T - 1)):.4f}; the last row moves by {diff([T - 1]):.4f}")
print(f"residual check: out minus (x + attention + MLP) is at most {resid:.4f}")
print(f"norm check: the mean of squares of a normed row is {sum_(e * e for e in h[0]) / tH:.4f}")
print("first output row: " + " ".join(f"{e:.4f}" for e in out[0]))
