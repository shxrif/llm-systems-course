# Expert parallel (lesson 4.8): experts per GPU, the bytes and time of one all-to-all call, and a routing run. Standard library only.
experts, k, hidden, layers = 128, 8, 2048, 48        # Qwen3-30B-A3B config
gpus, tokens = 8, 256                                # one node; tokens each GPU sends into one MoE layer (our pick)
nvlink = 450e9                                       # bytes per second each way per H100 (900 GB/s total, lesson 4.1)
print(f"experts per GPU: {experts} / {gpus} = {experts // gpus}")

def distinct(e, r, kk):                              # expected number of different GPUs that kk distinct random experts land on
    per, miss = e // r, 1.0
    for i in range(kk):
        miss *= (e - per - i) / (e - i)
    return r * (1 - miss)

dis = distinct(experts, gpus, k)
hi_c, lo_c = k * (gpus - 1) / gpus, dis * (gpus - 1) / gpus
print(f"one token reaches {dis:.2f} GPUs; copies to other GPUs: {hi_c:.2f} per expert, {lo_c:.2f} per GPU")
row = hidden * 2
hi, lo = tokens * row * hi_c, tokens * row * lo_c
print(f"bytes sent per GPU per call: {hi / 1e6:.2f} MB, {lo / 1e6:.2f} MB")
calls = 2 * layers
print(f"time per step ({calls} calls) at 450 GB/s: {hi * calls / nvlink * 1000:.2f} ms, {lo * calls / nvlink * 1000:.2f} ms")
ib, g2 = 50e9, 16                                    # InfiniBand bytes per second each way (400 Gb/s port), two nodes
dis2 = distinct(experts, g2, k)
ib_b, nv_b = tokens * row * dis2 * (g2 - gpus) / g2, tokens * row * dis2 * (gpus - 1) / g2
print(f"two nodes: IB part {ib_b / ib * 1e6:.1f} us, NVLink part {nv_b / nvlink * 1e6:.1f} us per call")
rack = 900e9                                         # fifth-generation NVLink, bytes per second each way (lesson 4.1)
print(f"same 16 GPUs in one NVL72 rack: {(ib_b + nv_b) / 1e6:.2f} MB, {(ib_b + nv_b) / rack * 1e6:.1f} us per call")

# Routing demo: 4 GPUs, 8 experts (2 per GPU), 8 tokens per GPU, 2 experts per token. Park-Miller random numbers (the same as the page's).
def route(skewed):
    g, e, kk, t = 4, 8, 2, 8
    w = [10000 // (i + 1) if skewed else 1 for i in range(e)]
    total, per, x = sum(w), e // g, 7
    sent = [[0] * g for _ in range(g)]
    for src in range(g):
        for _ in range(t):
            chosen = []
            while len(chosen) < kk:
                x = x * 48271 % 2147483647
                r, ex = x % total, 0
                while r >= w[ex]:
                    r -= w[ex]
                    ex += 1
                if ex not in chosen:
                    chosen.append(ex)
            for ex in chosen:
                sent[src][ex // per] += 1
    recv = [sum(row_[d] for row_ in sent) for d in range(g)]
    return sent, recv, g * t * kk
for name, skewed in (("even", False), ("skewed", True)):
    sent, recv, copies = route(skewed)
    for gi, r_ in enumerate(sent):
        print(f"{name} router: GPU {gi} sends {r_}")
    print(f"{name} router: received {recv}, stayed home {sum(sent[i][i] for i in range(4))} of {copies}, balance {copies / 4 / max(recv):.3f}")
