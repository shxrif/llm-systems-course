# Tensor parallel, column and row (lesson 4.5): the bytes of one Qwen3-8B MLP layer on 8 GPUs, and both splits run on a tiny matrix.
# Standard library only. Park-Miller random numbers, the same as the page's.
hidden, inter, bf16 = 4096, 12288, 2     # Qwen3-8B config: hidden_size, intermediate_size; BF16 = 2 bytes
tokens, n = 2048, 8                      # a prefill chunk (our pick); GPUs in one node
link = 100e9                             # bytes per second one GPU can send: a round number for teaching, not a hardware figure

weights = hidden * inter * bf16
up_out, down_out = tokens * inter * bf16, tokens * hidden * bf16
gather = (n - 1) / n * up_out            # each GPU sends this in an all-gather of the full up output
reduce_ = 2 * (n - 1) / n * down_out     # each GPU sends this in a ring all-reduce of the down output
print(f"one projection: {hidden} x {inter} x {bf16} bytes = {weights}; per GPU of {n}: {weights // n}")
print(f"column split: each GPU makes {inter // n} of {inter} output columns = {up_out // n} bytes for {tokens} tokens")
print(f"gather the wide output: each GPU sends {round(gather)} bytes = {gather / link * 1000:.3f} ms at {link / 1e9:.0f} GB/s")
print(f"row split, all-reduce: each GPU sends {round(reduce_)} bytes = {reduce_ / link * 1000:.3f} ms; gather is {gather / reduce_:.2f}x that")

# The two splits on a tiny matrix: 2 tokens, input width 4, output width 6, 2 GPUs. Entries are digits minus 5.
t, h, o, tp, x = 2, 4, 6, 2, 7
def gen():
    global x
    x = x * 48271 % 2147483647
    return x % 10 - 5
X = [[gen() for _ in range(h)] for _ in range(t)]
A = [[gen() for _ in range(o)] for _ in range(h)]
def mm(P, R): return [[sum(P[i][k] * R[k][j] for k in range(len(R))) for j in range(len(R[0]))] for i in range(len(P))]
def relu(M): return [[max(0, v) for v in r] for r in M]
def add(P, R): return [[a + b for a, b in zip(r, s)] for r, s in zip(P, R)]
def show(M): return " ".join("[" + ", ".join(map(str, r)) + "]" for r in M)
Y = mm(X, A)
print(f"X = {show(X)}")
print(f"Y = X A = {show(Y)}")
oc, hc = o // tp, h // tp
col = [mm(X, [r[i * oc:(i + 1) * oc] for r in A]) for i in range(tp)]
side = [sum((p[r] for p in col), []) for r in range(t)]
print(f"column split: {tp} pieces of {t * oc} numbers, side by side equal Y: {side == Y}")
row = [mm([r[i * hc:(i + 1) * hc] for r in X], A[i * hc:(i + 1) * hc]) for i in range(tp)]
total = add(row[0], row[1])
print(f"row split: {tp} partials of {t * o} numbers, added equal Y: {total == Y}")
padded = [r[:hc] + [0] * (h - hc) for r in X]     # GPU 0's input slice, filled with zeros to the full width
alone = mm(padded, A)                              # runs without an error, but it is only GPU 0's partial
print(f"zero-filled slice, no sum: equals GPU 0's partial: {alone == row[0]}; {sum(1 for r in range(t) for c in range(o) if alone[r][c] != Y[r][c])} of {t * o} places are not Y")
act = relu(Y)
col_act = [sum((relu(p)[r] for p in col), []) for r in range(t)]
row_act = add(relu(row[0]), relu(row[1]))
wrong = sum(1 for r in range(t) for c in range(o) if row_act[r][c] != act[r][c])
print(f"relu per piece, column split: {col_act == act}; relu per partial, row split: {wrong} of {t * o} places wrong")
print(f"all-gather: each GPU receives {t * o - t * oc} of {t * o} numbers; all-reduce: each GPU sends {2 * (tp - 1) * t * o // tp}")
