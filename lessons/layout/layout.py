# Choosing a TP x PP layout (lesson 5.40): cache room, step floors and the break-even for a cross-node sync. Standard library only.
# Everything is arithmetic on saved configs. Nothing was run on a GPU. Times are floors by our model: every stored weight (embedding table
# included) read once at the card's bandwidth, plus, where stated, a delay per sync.
HBM, BW, UTIL = 80e9, 3.35 * 1e12, 0.92            # H100 SXM 80 GB, 3.35 TB/s, our cautious share of the card (vLLM's CUDA default is 1.0)
CTX, GPUS_PER_NODE, NVLINK_DIR = 850, 8, 450e9     # chat length of the story; GPUs per DGX H100 node; bytes per second each way inside a node
NIC = 50e9                                         # bytes per second out of the node per GPU (400 Gb/s card, one per GPU by our reading)
# name: layers, hidden, query heads, KV heads, head size, weight bytes (safetensors index; the 405B is two bytes per counted parameter)
Q8 = (36, 4096, 32, 8, 128, 16381470720)
Q32 = (64, 5120, 64, 8, 128, 65524246528)
L70 = (80, 8192, 64, 8, 128, 141107412992)
L405 = (126, 16384, 128, 16, 128, 820162494464)

def partition(n, p):                               # vLLM's layer split: the extra layers go on the middle stages
    parts = [n // p] * p
    for i in range(2, n % p + 2):
        parts[-i] += 1
    return parts

def layout(m, dp=1, tp=1, pp=1, kv_bytes=2, util=UTIL):
    layers, hidden, heads, kv_heads, head, weights = m
    pool = util * HBM - weights / (tp * pp)
    if pool <= 0:
        return None
    per_tok = max(partition(layers, pp)) * max(1, kv_heads // tp) * head * 2 * kv_bytes
    tokens = pool / per_tok
    return dict(name=("%d x " % dp if dp > 1 else "") + "TP%d" % tp + (" x PP%d" % pp if pp > 1 else ""), pool=pool / 1e9,
                tokens=tokens, chats=int(tokens // CTX), total=dp * tokens, total_chats=int(dp * tokens // CTX), floor=weights / (tp * BW) * 1000)

print("Qwen3-32B on one node: room for the cache by TP size")
for tp in (1, 2, 4, 8):
    l = layout(Q32, tp=tp)
    print(f"{l['name']}: pool {l['pool']:.2f} GB, {l['tokens']:,.0f} tokens, {l['chats']:,} chats of {CTX}, floor {l['floor']:.2f} ms")

l = layout(Q32, tp=1, util=1.0)
print(f"Qwen3-32B on one GPU at the share 1.0: pool {l['pool']:.2f} GB, {l['tokens']:,.0f} tokens")

print("Qwen3-32B on 8 GPUs: copies against one wide group")
for dp, tp in ((1, 8), (2, 4), (4, 2), (8, 1)):
    l = layout(Q32, dp=dp, tp=tp)
    print(f"{l['name']}: {l['total']:,.0f} tokens in all, {l['total_chats']:,} chats of {CTX}, floor {l['floor']:.2f} ms per copy")

def step(m, tp, batch, lat_us):                    # weight read plus 2 all-reduces per layer and 2 per step, each at its best ring time plus a delay
    layers, hidden = m[0], m[1]
    n = 0 if tp == 1 else 2 * layers + 2
    ring = 0.0 if tp == 1 else (batch * hidden * 2 / NVLINK_DIR) * (2 * (tp - 1) / tp)
    return m[5] / tp / BW + n * (ring + lat_us * 1e-6)

print("Qwen3-8B, batch 32: floor of one step by TP size and by the delay of one all-reduce")
for lat in (10, 30, 60):
    cells = [f"TP{tp} {step(Q8, tp, 32, lat) * 1000:.2f} ms ({step(Q8, 1, 32, lat) / step(Q8, tp, 32, lat):.2f}x)" for tp in (1, 2, 4, 8)]
    print(f"delay {lat} us: " + " | ".join(cells))

need = 64 * 32768                                  # 64 chats of 32,768 tokens: our example target
print(f"Llama-3.1-70B on 16 GPUs, target {need:,} tokens")
for kw in (dict(dp=2, tp=8), dict(tp=8, pp=2), dict(tp=16)):
    l = layout(L70, **kw)
    print(f"{l['name']}: {l['total']:,.0f} tokens, floor {l['floor']:.2f} ms, holds the target: {'yes' if l['total'] >= need else 'no'}")

layers, weights = L405[0], L405[5]
n = 2 * layers + 2
wide, node = weights / (2 * GPUS_PER_NODE * BW), weights / (GPUS_PER_NODE * BW)
print(f"Llama-3.1-405B BF16 on 2 nodes: TP16 floor {wide * 1000:.2f} ms before its {n} cross-node syncs")
for lat in (10, 30, 60):
    print(f"in-node delay {lat} us: TP8 x PP2 floor {(node + n * lat * 1e-6) * 1000:.2f} ms; TP16 wins while the delay of a cross-node sync is under {(node + n * lat * 1e-6 - wide) / n * 1e6:.1f} us")

msg = 32 * L405[1] * 2                             # one all-reduce at batch 32, bytes
ring = lambda bw, k: msg / bw * (2 * (k - 1) / k) * 1e6
send = 2 * 32 * L405[1] * 2 / GPUS_PER_NODE / NIC * 1e6
be_ring = (node + n * 30e-6 - wide) / n * 1e6 + ring(NVLINK_DIR, GPUS_PER_NODE) - ring(NIC, 2 * GPUS_PER_NODE) + send / n
print(f"Llama-3.1-405B, batch 32: message {msg:,} bytes, ring time {ring(NIC, 2 * GPUS_PER_NODE):.1f} us across 16 GPUs on the cards, {ring(NVLINK_DIR, GPUS_PER_NODE):.1f} us inside a node, send {send:.1f} us")
print(f"with ring time and the send in both sides, the break-even at an in-node delay of 30 us is {be_ring:.1f} us")
print(f"layer splits: 126 layers on 2 stages {partition(126, 2)}, on 4 stages {partition(126, 4)}, 80 layers on 3 stages {partition(80, 3)}, 126 on 8 stages {partition(126, 8)}")

x, lengths = 7, []                                 # 64 made-up chat lengths, Park-Miller random numbers, the same as the page's
for _ in range(64):
    x = x * 48271 % 2147483647
    lengths.append(8192 + x % 49153)
def admit(pools):                                  # each chat goes to the pool with most room left and must fit whole
    free, taken = list(pools), 0
    for t in lengths:
        best = max(range(len(free)), key=lambda i: free[i])
        if t <= free[best]:
            free[best] -= t
            taken += 1
    return taken
one, wide_l, pp_l = layout(L70, tp=8), layout(L70, tp=16), layout(L70, tp=8, pp=2)
print(f"64 made-up chats, {sum(lengths):,} tokens in all, longest {max(lengths):,}: admitted by TP8 on one node {admit([one['tokens']])}, "
      f"2 x TP8 {admit([one['tokens']] * 2)}, TP8 x PP2 {admit([pp_l['tokens']])}, TP16 {admit([wide_l['tokens']])}")
