# Long-context parallelism (lesson 5.40a): what one 128K request costs, what splitting it buys, and a toy of decode context parallel.
# Standard library only. Nothing here is measured on a GPU: times are floors by our model (FLOPs over the card's dense peak), room leaves out
# every reserve except the weights and the memory share, and the start-up time per collective is Epoch AI's 30 microseconds (an all-reduce on
# one DGX H100, which we apply to the other collectives as an assumption) with two values around it, not our measurement.
import math
L70 = dict(layers=80, hidden=8192, heads=64, kv=8, hd=128, inter=28672, vocab=128256, w=141107412992)   # config.json and safetensors index
L405 = dict(layers=126, hidden=16384, heads=128, kv=16, hd=128, inter=53248, vocab=128256)               # the FP8 mirror's config (Meta's Table 9 says 8 KV heads)
Q32 = dict(layers=64, kv=8, hd=128, w=65524246528, limit=40960)
DSV3 = dict(layers=61, lora=512, rope=64, hidden=7168, moe=2048, experts=256, dense=3)
PEAK, META_PEAK, BW, CARD, UTIL, NIC, NVL = 989e12, 800e12, 3.35e12, 80e9, 0.92, 50e9, 450e9
UTIL_EXT, META_1M_TF = 1.0, 502
T, MILLION, LOW = 131072, 1000000, 0.40

def core(m):                                       # every weight except the two vocabulary matrices
    attn = m['hidden'] * m['heads'] * m['hd'] + 2 * m['hidden'] * m['kv'] * m['hd'] + m['heads'] * m['hd'] * m['hidden']
    return m['layers'] * (attn + 3 * m['hidden'] * m['inter'] + 2 * m['hidden']) + m['hidden']
def prefill(m, t):                                 # linear: 2 x weights x tokens; attention: 2 x T^2 x heads x head size x layers
    lin = 2 * core(m) * t + 2 * m['hidden'] * m['vocab']
    att = 2 * t * t * m['heads'] * m['hd'] * m['layers']
    return lin, att
kv_tok = lambda m: m['layers'] * m['kv'] * m['hd'] * 2 * 2

# 1. One request of 128K tokens on Llama-3.1-70B.
lin, att = prefill(L70, T)
kv = kv_tok(L70) * T
print(f"Llama-3.1-70B at {T:,} tokens: KV {kv / 1e9:.2f} GB per request, {kv / 8 / 1e9:.2f} GB per GPU at TP 8")
print(f"prefill: linear {lin / 1e15:.2f} PFLOP + attention {att / 1e15:.2f} PFLOP = {(lin + att) / 1e15:.2f} PFLOP ({att / (lin + att):.0%} attention)")

# 2. Tokens split over nodes: ideal 1/N of the compute, nothing else counted.
for n in (1, 2, 4):
    g = 8 * n
    print(f"{n} node(s) of 8 GPUs: floor {(lin + att) / (g * PEAK):.2f} s at 100% of peak, {(lin + att) / (g * PEAK * LOW):.1f} s at 40%")
lin5, att5 = prefill(L405, T)
print(f"Llama-3.1-405B at {T:,} tokens: one node at 40% {(lin5 + att5) / (8 * PEAK * LOW):.0f} s (Meta: about 60 s); 128 GPUs floor {(lin5 + att5) / (128 * PEAK):.2f} s, Meta took 3.8 s = {(lin5 + att5) / (128 * PEAK) / 3.8:.0%} of the dense peak, {(lin5 + att5) / (128 * META_PEAK) / 3.8:.0%} of 800 TFLOPS")

lin8, att8 = prefill(dict(L405, kv=8), T)
print(f"Llama-3.1-405B with 8 KV heads (Meta's Table 9): 128 GPUs floor {(lin8 + att8) / (128 * PEAK):.2f} s, Meta took 3.8 s = {(lin8 + att8) / (128 * PEAK) / 3.8:.0%} of the dense peak")
print(f"Meta's 1M run: {META_1M_TF} TF/s per GPU = {META_1M_TF * 1e12 / PEAK:.0%} of the dense peak, {META_1M_TF * 1e12 / META_PEAK:.0%} of {META_PEAK / 1e12:.0f} TFLOPS")

# 3. Who talks: the message of one transformer block, tensor parallel against context parallel (Meta's Table 2).
tp_el, cp_el = 2 * T * L70['heads'] * L70['hd'], T * L70['kv'] * L70['hd']
print(f"per block at {T:,} tokens: TP all-reduce message {tp_el * 2 / 1e9:.2f} GB, CP send/receive {cp_el * 2 / 1e9:.3f} GB, {tp_el / cp_el:.0f}x smaller")
print(f"head ratio {L70['heads'] / L70['kv']:.0f}x; with K and V both ({2 * cp_el * 2 / 1e9:.3f} GB) the CP message is {tp_el / (2 * cp_el):.0f}x smaller")
size = L70['heads'] // L70['kv']
print(f"ring blocks hide the transfer from {math.ceil(PEAK / NVL):,} tokens over NVLink and {math.ceil(PEAK / NIC):,} over a NIC (with {L70['kv']} KV heads of {L70['heads']}: {math.ceil(PEAK / NVL / size):,} and {math.ceil(PEAK / NIC / size):,})")

# 4. Causal balance: block i of 2C costs i + 0.5; contiguous gives each rank two neighbours, zigzag gives blocks r and 2C-1-r.
for c in (2, 4, 8):
    cont = [(2 * r + 0.5) + (2 * r + 1.5) for r in range(c)]
    zig = [(r + 0.5) + (2 * c - 1 - r + 0.5) for r in range(c)]
    print(f"CP {c}: contiguous busiest rank {max(cont) / (sum(cont) / c):.2f} times the mean, zigzag {max(zig) / (sum(zig) / c):.2f}")

# 5. Chunked pipeline: M chunks through P stages, idle share (P-1)/(M+P-1).
for t, ch in ((T, 12288), (T, 4096), (MILLION, 12288)):
    m = math.ceil(t / ch)
    print(f"{t:,} tokens in {ch:,}-token chunks ({m} chunks): idle " + ", ".join(f"PP {p} {100 * (p - 1) / (m + p - 1):.1f}%" for p in (2, 4, 8)))

# 6. Room for the KV cache per GPU: vLLM splits KV heads over TP, then copies them once TP passes their number.
def room(m, tp, dcp=1, util=UTIL):
    pool = util * CARD - m['w'] / tp
    return pool / (m['layers'] * max(1, m['kv'] // tp) * m['hd'] * 2 * 2 / dcp)
for tp in (1, 2, 8, 16):
    print(f"Qwen3-32B TP {tp}: room {room(Q32, tp):,.0f} tokens" + (f"; one request at the config limit of {Q32['limit']:,} tokens fits: {room(Q32, tp) >= Q32['limit']}" if tp == 1 else ""))
ext = room(Q32, 1, 1, UTIL_EXT)
print(f"Qwen3-32B TP 1 at share {UTIL_EXT} (extensible cache): room {ext:,.0f} tokens; one request at the config limit of {Q32['limit']:,} tokens fits: {ext >= Q32['limit']}")
copies = 16 // Q32['kv']
print(f"Qwen3-32B TP 16: {copies} copies of each KV head, room {room(Q32, 16):,.0f} tokens; with DCP {copies}: {room(Q32, 16, copies):,.0f}")

# 7. DeepSeek-V3 (MLA): one latent per token, copied on every TP rank; DCP stripes the positions.
mla = (DSV3['lora'] + DSV3['rope']) * 2 * DSV3['layers']
print(f"DeepSeek-V3 {mla:,} bytes per token")
for t in (T, MILLION):
    print(f"DeepSeek-V3 {t:,} tokens, TP 8: " + ", ".join(f"DCP {d} {mla * t / d / 1e9:.2f} GB" for d in (1, 2, 4, 8)))
experts = (DSV3['layers'] - DSV3['dense']) * DSV3['experts'] * 3 * DSV3['hidden'] * DSV3['moe']
print(f"DeepSeek-V3 routed experts alone: {experts / 1e9:.2f} GB at one byte per weight, one node of 8 cards holds {8 * CARD / 1e9:.0f} GB")

# 8. The price: extra collectives per step, each with a start-up time. Tokens in flight at which the cache reads saved equal that time.
base = 2 * Q32['layers'] + 2
added = 3 * Q32['layers']
print(f"Qwen3-32B: {base} collectives per step with TP, DCP adds {added}: {base + added}")
one_head = Q32['layers'] * 1 * Q32['hd'] * 2 * 2       # bytes per token per GPU at TP 16: one KV head
saved = one_head - one_head / copies                   # DCP keeps only a share of the tokens on each GPU
tokens16 = room(Q32, 16)
for lat in (10, 30, 60):
    be = math.ceil(((added * lat * 1e-6) * BW) / saved)
    print(f"{lat} us per collective: {added * lat / 1000:.2f} ms per step, break-even at {be:,} tokens in flight ({be / tokens16:.0%} of the room without DCP, {be / room(Q32, 16, copies):.0%} with DCP)")

# 9. Toy of decode context parallel: attention over 24 positions cut over 3 ranks (position p goes to rank p mod 3), merged by log-sum-exp.
x, n, d, ranks = 7, 24, 4, 3                       # Park-Miller random numbers, the same as the page's
def nxt():
    global x
    x = x * 48271 % 2147483647
    return ((x % 2001) - 1000) / 500
q = [nxt() for _ in range(d)]
K, V = [], []
for _ in range(n):
    K.append([nxt() for _ in range(d)])
    V.append([nxt() for _ in range(d)])
def attend(idx):
    s = [sum(K[i][j] * q[j] for j in range(d)) / math.sqrt(d) for i in idx]
    top = max(s)
    e = [math.exp(v - top) for v in s]
    z = sum(e)
    return [sum(e[t] * V[i][j] for t, i in enumerate(idx)) / z for j in range(d)], top + math.log(z)
full, _ = attend(range(n))
parts = [attend([p for p in range(n) if p % ranks == r]) for r in range(ranks)]
top = max(l for _, l in parts)
lse = top + math.log(sum(math.exp(l - top) for _, l in parts))
merged = [sum(math.exp(l - lse) * o[j] for o, l in parts) for j in range(d)]
naive = [sum(o[j] for o, _ in parts) / ranks for j in range(d)]
print(f"toy: {n} positions over {ranks} ranks, partial log-sum-exp values " + " ".join(f"{l:.3f}" for _, l in parts))
print(f"toy: merged result equals one-GPU attention: {max(abs(a - b) for a, b in zip(merged, full)) < 1e-9}")
print(f"toy: a plain average of the partial results is off by up to {max(abs(a - b) for a, b in zip(naive, full)):.4f}")
