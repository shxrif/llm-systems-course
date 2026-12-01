# The map for Llama 3.1 70B (lesson 6.1): parameter count, bytes for one training step, and state per GPU for six layouts on 64 GPUs.
# Standard library only. Every number is arithmetic; nothing here ran on a GPU.
h, ff, L, heads, kv, V = 8192, 28672, 80, 64, 8, 128256        # Llama 3.1 70B config.json
index_bytes = 141107412992                                      # total_size in the saved safetensors index
hd = h // heads
layer = h * h + 2 * h * kv * hd + h * h + 3 * h * ff + 2 * h    # q, k, v, o, gate, up, down, two norms
embed = V * h
psi = L * layer + 2 * embed + h                                 # untied input and output embeddings, final norm
print(f"Llama 3.1 70B: {psi:,} parameters = {L:,} layers x {layer:,} + 2 x {embed:,} embedding + {h:,} final norm")
print(f"BF16 weights: {psi * 2:,} bytes; the saved index says {index_bytes:,}")

card, bpp = 80e9, 2 + 2 + 12                                    # H100 80 GB; weights + gradients + (FP32 copy, m, v)
state = psi * bpp
cards = -(-state // card)
print(f"training state at {bpp} bytes per parameter: {state / 1e9:.1f} GB = {state / card:.2f} cards of 80 GB, so at least {int(cards)} cards")

s, b = 8192, 1
base = (11 + 19 + 4) * s * b * h                                # the paper's 34 s b h bytes per layer
score = 5 * heads * s * s * b                                   # attention scores, the 5 a s^2 b term
none, sel, full = L * (base + score), L * base, L * 2 * s * b * h
print(f"activations for one {s:,}-token sequence: no recompute {none / 1e9:.1f} GB, attention scores dropped {sel / 1e9:.1f} GB, full recompute {full / 1e9:.1f} GB")

seqs, peak = 1024, 1979 / 2                                     # sequences per step (our pick); dense BF16 teraFLOPS
fl_seq = 6 * psi * s
one = fl_seq / (peak * 1e12)
print(f"compute: {fl_seq / 1e15:.2f} PFLOPs per sequence, {one:.2f} s on one GPU at {peak:.1f} teraFLOPS; {seqs:,} sequences: {one * seqs:.0f} s on one, {one * seqs / 64:.1f} s on 64")

def per_gpu(tp, pp, dp, zero):
    m = tp * pp
    if zero == 0: return 16 * psi / m
    if zero == 1: return (4 + 12 / dp) * psi / m
    if zero == 2: return (2 + 14 / dp) * psi / m
    return 16 * psi / (m * dp)
for tp, pp, dp, zero in [(1, 1, 64, 0), (1, 1, 64, 1), (1, 1, 64, 3), (8, 1, 8, 0), (8, 4, 2, 0), (8, 8, 1, 0)]:
    assert tp * pp * dp == 64
    g = per_gpu(tp, pp, dp, zero)
    print(f"TP {tp} x PP {pp} x DP {dp}, ZeRO {zero}: {g / 1e9:.1f} GB per GPU ({'fits' if g <= card else 'does not fit'} in 80 GB)")

msg = s * h * 2                                                 # one activation tensor: tokens x hidden x 2 bytes
n = 4 * L                                                       # all-reduces per sequence in tensor parallelism
print(f"message per layer boundary: {msg:,} bytes; tensor parallel sends {n} of them per sequence = {n * msg / 1e9:.1f} GB")
