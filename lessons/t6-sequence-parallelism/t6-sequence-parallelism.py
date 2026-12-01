# Sequence parallelism for Qwen3-8B sizes (lesson 6.8): activation bytes per layer, the traffic, and a toy that gives the same result with fewer token rows per GPU.
# The paper's count is for its own GPT-style block, used here at Qwen3-8B's sizes (our arithmetic). Standard library only.
h, a, L = 4096, 32, 36                       # Qwen3-8B config: hidden_size, num_attention_heads, num_hidden_layers
s, b, t = 4096, 1, 8                         # tokens per sequence, sequences per GPU, GPUs in the tensor-parallel group
sbh = s * b * h
rep, spl = 10, 24                            # units of s*b*h: replicated by TP, split by TP
score = 5 * a * s / h                        # the attention-score term, in the same units
plain, tp, sp = (rep + spl) * sbh, (rep + spl / t) * sbh, (rep + spl) / t * sbh
print(f"shape: s = {s}, b = {b}, h = {h}, a = {a}, layers = {L}, t = {t}")
print(f"per layer, no parallelism: {plain / 1e6:.1f} MB")
print(f"per layer, tensor parallel only: {tp / 1e6:.1f} MB (replicated part {rep * sbh / 1e6:.1f} MB)")
print(f"per layer, with sequence parallel: {sp / 1e6:.1f} MB, plain divided by t: {'yes' if abs(sp * t - plain) < 1 else 'no'}")
print(f"all {L} layers: {plain * L / 1e9:.2f} GB, {tp * L / 1e9:.2f} GB, {sp * L / 1e9:.2f} GB")
print(f"with the score term: {(rep + spl / t + score / t) * sbh / 1e6:.1f} MB, {(rep + spl + score) / t * sbh / 1e6:.1f} MB")
tensor = sbh * 2                             # one activation tensor in BF16
ar = 2 * (t - 1) / t * tensor                # ring all-reduce, bytes sent per GPU
half = (t - 1) / t * tensor                  # all-gather or reduce-scatter
print(f"tensor {tensor / 1e6:.1f} MB: 4 all-reduces send {4 * ar / 1e6:.1f} MB, 4 all-gathers plus 4 reduce-scatters send {8 * half / 1e6:.1f} MB, {8 * half / 100e9 * 1000:.2f} ms at 100 GB/s")

# Toy: 4 GPUs each hold a partial result (8 tokens x 4 numbers). The per-token step subtracts the whole-number average of each row.
T, S, H = 4, 8, 4
rp, ln = S // T, S // T * H
x = 5                                        # Park-Miller random numbers, the same as the page's
data = []
for g in range(T):
    row = []
    for i in range(S * H):
        x = x * 48271 % 2147483647
        row.append(x % 10)
    data.append(row)

def rowop(flat):
    out = []
    for r in range(0, len(flat), H):
        row = flat[r:r + H]
        m = sum(row) // H
        out += [v - m for v in row]
    return out

ref = rowop([sum(d[i] for d in data) for i in range(S * H)])

def reduce_scatter(d, sent):                 # step k: GPU g sends chunk g-k to its right neighbour, which adds it
    for k in range(T - 1):
        msgs = []
        for g in range(T):
            ch = (g - k) % T
            sent[g] += ln
            msgs.append(((g + 1) % T, ch, d[g][ch * ln:(ch + 1) * ln]))
        for to, ch, vals in msgs:
            for i, v in enumerate(vals):
                d[to][ch * ln + i] += v

def all_gather(d, sent):                     # GPU g owns chunk g+1; step k: it sends chunk g+1-k, the neighbour copies it
    for k in range(T - 1):
        msgs = []
        for g in range(T):
            ch = (g + 1 - k) % T
            sent[g] += ln
            msgs.append(((g + 1) % T, ch, d[g][ch * ln:(ch + 1) * ln]))
        for to, ch, vals in msgs:
            for i, v in enumerate(vals):
                d[to][ch * ln + i] = v

d = [r[:] for r in data]; sent = [0] * T
reduce_scatter(d, sent); all_gather(d, sent)
tp_ok = all(rowop(r) == ref for r in d) and len(set(sent)) == 1
print(f"tensor parallel only: each GPU holds {S * H} numbers for the per-token step, handles {S} token rows, sends {sent[0]} numbers, same result as the plain sum: {'yes' if tp_ok else 'no'}")
d = [r[:] for r in data]; sent2 = [0] * T
reduce_scatter(d, sent2)
for g in range(T):
    ch = (g + 1) % T
    d[g][ch * ln:(ch + 1) * ln] = rowop(d[g][ch * ln:(ch + 1) * ln])
all_gather(d, sent2)
sp_ok = all(r == ref for r in d) and len(set(sent2)) == 1
print(f"with sequence parallel: each GPU holds {ln} numbers for the per-token step, handles {rp} token rows, sends {sent2[0]} numbers, same result as the plain sum: {'yes' if sp_ok else 'no'}")
print(f"result row 0 = {' '.join(str(v) for v in ref[:H])}")
