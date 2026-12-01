# Next-token training (lesson 2.6): a one-layer toy with random weights shows what the causal mask does, then the counts for a real
# sequence length. It does not learn anything; the weights are random on purpose. Standard library only.
import math

words = ["the", "cat", "sat", "on", "mat", "."]
ids = [0, 1, 2, 3, 0, 4, 5]                     # the cat sat on the mat .
d, edit, edit_to, last_to, ignore = 4, 3, 4, 0, 3

x = 7                                           # Park-Miller random numbers, the same as the page's
def nxt():
    global x
    x = x * 48271 % 2147483647
    return x / 2147483647 - 0.5
def mat(r, c): return [[nxt() for _ in range(c)] for _ in range(r)]
V = len(words)
E, Wq, Wk, Wv, U = mat(V, d), mat(d, d), mat(d, d), mat(d, d), mat(d, V)

def vec_mat(v, M):
    out = []
    for j in range(len(M[0])):
        s = 0
        for k in range(len(v)): s += v[k] * M[k][j]
        out.append(s)
    return out
def dot(a, b):
    s = 0
    for k in range(len(a)): s += a[k] * b[k]
    return s

def forward(tokens, causal):
    h0 = [E[t] for t in tokens]
    q, k, v = [[vec_mat(h, W) for h in h0] for W in (Wq, Wk, Wv)]
    logits = []
    for i in range(len(tokens)):
        last = i if causal else len(tokens) - 1
        sc = [dot(q[i], k[j]) / math.sqrt(d) for j in range(last + 1)]   # later positions are skipped: weight zero
        m = max(sc)
        ex = [math.exp(s - m) for s in sc]
        z = 0
        for e in ex: z += e
        w = [e / z for e in ex]
        out = [0] * d
        for j in range(last + 1):
            for c in range(d): out[c] += w[j] * v[j][c]
        logits.append(vec_mat([a + b for a, b in zip(h0[i], out)], U))
    return logits

def max_abs(A, B, upto):
    m = 0
    for i in range(upto):
        for j in range(len(A[i])): m = max(m, abs(A[i][j] - B[i][j]))
    return m
def rows_changed(A, B): return sum(1 for a, b in zip(A, B) if any(p != q for p, q in zip(a, b)))
def ce(row, target):
    m = max(row)
    z = 0
    for r in row: z += math.exp(r - m)
    return math.log(z) + m - row[target]
def mean(a):
    s = 0
    for t in a: s += t
    return s / len(a)

T = len(ids)
masked, open_ = forward(ids, True), forward(ids, False)
tail = [t if i < T - 1 else last_to for i, t in enumerate(ids)]
mid = [t if i != edit else edit_to for i, t in enumerate(ids)]
print(f"mask: {T * (T + 1) // 2} of {T * T} pairs are allowed for {T} tokens; {4096 * 4097 // 2:,} of {4096 * 4096:,} at 4,096 tokens ({4096 * 4097 / 2 / 4096 ** 2:.1%})")
print(f"one pass: {T - 1} labelled positions; every prefix on its own: {T * (T - 1) // 2} token-passes against {T} ({T * (T - 1) / 2 / T:.1f}x); at 4,096 tokens: {4096 * 4095 // 2:,} against 4,096 ({4096 * 4095 / 2 / 4096:.1f}x)")
print(f"change the last token: largest change at earlier positions {max_abs(masked, forward(tail, True), T - 1):.4f} with the mask, {max_abs(open_, forward(tail, False), T - 1):.4f} without")
print(f"change the token at index {edit}: outputs that changed: {rows_changed(masked, forward(mid, True))} of {T} with the mask, {rows_changed(open_, forward(mid, False))} of {T} without")
prefix = 0
for i in range(T):
    p = forward(ids[:i + 1], True)[i]
    prefix = max(prefix, max(abs(a - b) for a, b in zip(p, masked[i])))
print(f"prefix check: largest difference between the full pass and the prefix alone: {prefix:.6f}")
losses = [ce(masked[i], ids[i + 1]) for i in range(T - 1)]
print("loss per position: " + " ".join(f"{l:.4f}" for l in losses))
print(f"mean loss {mean(losses):.4f} against {math.log(V):.4f} for a uniform guess")
print(f"ignore the first {ignore} targets: mean over the other {T - 1 - ignore} = {mean(losses[ignore:]):.4f}")
print(f"logits at 4,096 tokens: {4096 * 151936 * 4:,} bytes = {4096 * 151936 * 4 / 1e9:.2f} GB in FP32")
