# Llama 3 405B's real layout (lesson 6.12): parameter count, Table 4 checks, rank groups, memory per GPU, pipeline layers,
# context-parallel chunks and tensor-parallel traffic. Standard library only. Every number is arithmetic; nothing ran on a GPU.
L, h, ff, heads, kv, V = 126, 16384, 53248, 128, 8, 128000      # Table 3 of the paper
hd = h // heads
layer = h * h + 2 * h * kv * hd + h * h + 3 * h * ff + 2 * h    # q, k, v, o, gate, up, down, two norms
embed = V * h
psi = L * layer + 2 * embed + h
print(f"Llama 3 405B from Table 3: {psi:,} parameters = {L} layers x {layer:,} + 2 x {embed:,} embedding + {h:,} final norm")
budget, tokens_t = 3.8e25, 15.6
print(f"budget {budget:.1e} FLOPs / (6 x parameters) = {budget / (6 * psi) / 1e12:.1f} trillion tokens (paper: {tokens_t}T)")

peak = 1979 / 2                                                 # dense BF16 teraFLOPS (the datasheet's 1,979 is with sparsity)
table4 = [(8192, 8, 1, 16, 64, 8192, 32, 430, 43), (16384, 8, 1, 16, 128, 8192, 16, 400, 41), (16384, 8, 16, 16, 8, 131072, 16, 380, 38)]
for g, tp, cp, pp, dp, seq, bpd, tf, mfu in table4:
    assert tp * cp * pp * dp == g
    print(f"{g:,} GPUs: TP {tp} x CP {cp} x PP {pp} x DP {dp} = {tp * cp * pp * dp:,}; tokens per batch = {dp} x {bpd} x {seq:,} = {dp * bpd * seq:,}; MFU from {tf} TFLOPs = {tf / peak * 100:.1f}% (paper {mfu}%)")
for g, tp, cp, pp, dp, seq, bpd, tf, mfu in table4[:2]:
    flops = 6 * psi * dp * bpd * seq
    print(f"{g:,} GPUs: one step = {flops / 1e18:.1f} EFLOPs, {flops / (g * tf * 1e12):.1f} s at {tf} TFLOPs per GPU")

def rank_of(c, sz):                                             # order [TP, CP, PP, DP]; TP varies fastest
    return c[0] + sz[0] * (c[1] + sz[1] * (c[2] + sz[2] * c[3]))
def coords_of(r, sz):
    out = []
    for n in sz:
        out.append(r % n); r //= n
    return out
def group_of(r, d, sz):
    c = coords_of(r, sz)
    return [rank_of(c[:d] + [i] + c[d + 1:], sz) for i in range(sz[d])]
names = ['TP', 'CP', 'PP', 'DP']
fig = [2, 2, 2, 2]
print("Figure 5, 16 GPUs, GPU 0 groups: " + ", ".join(f"{n} [{', '.join(map(str, group_of(0, d, fig)))}]" for d, n in enumerate(names)))
for g, tp, cp, pp, dp, seq, bpd, tf, mfu in table4:
    sz = [tp, cp, pp, dp]
    srv = [len({r // 8 for r in group_of(0, d, sz)}) for d in range(4)]
    print(f"{g:,} GPUs, GPU 0 touches servers: TP {srv[0]}, CP {srv[1]}, PP {srv[2]}, DP {srv[3]}; one model copy spans {tp * cp * pp:,} GPUs")

for g, tp, cp, pp, dp, seq, bpd, tf, mfu in table4:
    m = tp * pp
    held, shard = 2 * psi / m, 14 * psi / (m * dp)
    print(f"{g:,} GPUs: weights kept {held / 1e9:.1f} GB + sharded rest {shard / 1e9:.1f} GB = {(held + shard) / 1e9:.1f} GB per GPU; full resharding {16 * psi / (m * dp) / 1e9:.1f} GB; no data-parallel sharding {16 * psi / m / 1e9:.1f} GB (card 80 GB)")

pp = 16
mid = (L + 2) // pp
print(f"pipeline: {pp} stages, {L} layers: {pp - 2} middle stages of {mid} layers and two end stages of {mid - 1}")
for g, tp, cp, pp_, dp, seq, bpd, tf, mfu in table4:
    print(f"{g:,} GPUs: bubble (PP-1)/(V x M) with M = {bpd}: " + ", ".join(f"V={v} {(pp_ - 1) / (v * bpd):.2f}" for v in (1, 2)))

CP, seq, tp = 16, 131072, 8                                     # the long-sequence row
chunks = 2 * CP
zig = [(2 * i + 1) + (2 * (chunks - 1 - i) + 1) for i in range(CP)]
contig = [(chunks // CP) ** 2 * (2 * j + 1) for j in range(CP)]   # a chunk twice as long does four times the attention work
print(f"CP {CP}: {chunks} chunks of {seq // chunks:,} tokens; rank 0 gets chunks 0 and {chunks - 1}, rank {CP - 1} gets {CP - 1} and {CP}; relative attention work per rank: zigzag {min(zig)} to {max(zig)}, contiguous {min(contig)} to {max(contig)}")
kv_bytes = 2 * seq * (kv // tp) * hd * 2
q_bytes = seq * (heads // tp) * hd * 2
print(f"K and V, whole sequence, one layer, one TP rank: {kv_bytes / 1e6:.1f} MB; Q: {q_bytes / 1e6:.1f} MB; Q is {q_bytes / (kv_bytes / 2):.0f}x K")

seq, tp, pp, tf = 8192, 8, 16, 400                              # the second row
msg = seq * h * 2
per = L / pp
total = 4 * per * msg                                           # four all-reduces per layer (lesson 4.6)
compute = 6 * psi * seq / (tp * pp) / (tf * 1e12)
nv, net = total / 900e9, total / (400 / 8 * 1e9)
print(f"TP message {msg / 1e6:.1f} MB; per GPU per sequence {total / 1e9:.1f} GB over {per} layers; compute {compute * 1000:.1f} ms; NVLink {nv * 1000:.1f} ms ({nv / compute * 100:.1f}%), network {net * 1000:.1f} ms ({net / compute * 100:.1f}%)")
