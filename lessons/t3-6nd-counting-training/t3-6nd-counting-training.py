# Counting training FLOPs (lesson 3.9): Qwen3-8B from its config, the cost of one token with the attention term, the time on one H100
# at its datasheet peak (a floor), and a tiny two-layer net whose FLOPs we count one matmul at a time. Standard library only.
V, h, L, heads, kv, hd, ff = 151936, 4096, 36, 32, 8, 128, 12288    # Qwen3-8B config.json
attn_w = h * heads * hd + 2 * h * kv * hd + heads * hd * h
layer_mat = attn_w + 3 * h * ff                                       # the matrices every token is multiplied by
embed = head = V * h                                                  # the input table is looked up; the output matrix is multiplied
body = L * layer_mat
mm = body + head
total = L * (layer_mat + 2 * h + 2 * hd) + h + embed + head
print(f"Qwen3-8B: {total:,} parameters; matmul weights {mm:,} (layers {body:,} + output matrix {head:,})")
print(f"6N with all parameters is {total / mm - 1:.1%} above the matmul count; with layers only it is {1 - body / mm:.1%} below")

T = 4096                                                              # sequence length for the example
attn = 12 * L * heads * hd * T                                        # PaLM: 12 x L x H x Q x T per token
per_tok = 6 * mm + attn
print(f"per token at {T:,} tokens of context: weights {6 * mm:,} + attention {attn:,} = {per_tok:,} FLOPs")
print(f"attention costs as much as the weight matmuls at {round(6 * mm / (12 * L * heads * hd)):,} tokens of context")
T2 = 2 * T                                                            # twice the length: only the attention part doubles
per_tok2 = 6 * mm + 12 * L * heads * hd * T2
print(f"at {T2:,} tokens of context: {per_tok2:,} FLOPs per token, {per_tok2 / per_tok - 1:.1%} more")

# Mixtral 8x7B from its config.json: a token uses 2 of the 8 experts in each layer. 2 trillion training tokens is our assumption.
def mixtral(experts): return 32 * (2 * 4096 * 4096 + 2 * 4096 * 1024 + experts * 3 * 4096 * 14336 + 4096 * 8 + 2 * 4096) + 2 * 32000 * 4096 + 4096
stored, active = mixtral(8), mixtral(2)
print(f"Mixtral 8x7B: {stored:,} parameters stored, {active:,} active; 6 x active x 2 trillion tokens = {6 * active * 2e12 / 1e21:.1f} thousand exaFLOPs, with the stored count {6 * stored * 2e12 / 1e21:.1f} ({stored / active:.2f}x)")

peak = 1979 / 2 * 1e12                                                # H100 SXM BF16 dense: the page's sparse number halved
tokens = 1e9
print(f"H100 at peak {peak / 1e12:.1f} TFLOP/s: at most {round(peak / per_tok):,} tokens per second; {tokens / 1e9:.0f} billion tokens = {per_tok * tokens / 1e18:.1f} exaFLOPs = {per_tok * tokens / peak / 3600:.1f} hours")

# The tiny net: X (4 tokens x 6) times W1 (6 x 8), ReLU, times W2 (8 x 5); the loss is the sum of the outputs.
B, d_in, d_h, d_out, x = 4, 6, 8, 5, 11
def nxt(m, off):
    global x
    x = x * 48271 % 2147483647                                        # Park-Miller random numbers, the same as the page's
    return x % m - off
def mat(r, c, m, off): return [[nxt(m, off) for _ in range(c)] for _ in range(r)]
X, W1, W2 = mat(B, d_in, 5, 2), mat(d_in, d_h, 7, 3), mat(d_h, d_out, 7, 3)
flops = 0
def mm_(A, M):
    global flops
    flops += 2 * len(A) * len(M) * len(M[0])                         # one multiply and one add per pair
    return [[sum(a * M[k][j] for k, a in enumerate(row)) for j in range(len(M[0]))] for row in A]
def tr(A): return [list(r) for r in zip(*A)]
z1 = mm_(X, W1); hh = [[max(0, v) for v in r] for r in z1]; out = mm_(hh, W2)
forward = flops
dout = [[1] * d_out for _ in range(B)]
gW2 = mm_(tr(hh), dout); gh = mm_(dout, tr(W2))
gz1 = [[v if z1[i][j] > 0 else 0 for j, v in enumerate(r)] for i, r in enumerate(gh)]
gW1 = mm_(tr(X), gz1)
backward = flops - forward
gX = mm_(gz1, tr(W1))
with_input = flops - forward
n = d_in * d_h + d_h * d_out
total_f = lambda a: sum(map(sum, a))
print(f"tiny net: {n} weights, {B} tokens: forward {forward:,} FLOPs, backward {backward:,} (the data needs no gradient), total {forward + backward:,}")
print(f"with the input gradient too: backward {with_input:,}, total {forward + with_input:,}; 6 x {n} x {B} = {6 * n * B:,}")
print(f"checksum of the weight gradients: {total_f(gW1) + total_f(gW2):,}")
