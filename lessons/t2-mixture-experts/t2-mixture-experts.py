# Mixture of experts (lesson 2.15): count the parameters of two real models from their config.json files, the weights a
# decode step reads at small batches (a floor by our model, not a measurement), and a small seeded router. Standard library only.
import math

def parts(H, FF, L, nQ, nKV, hd, E, K, V, qk):
    attn = H * nQ * hd + 2 * H * nKV * hd + nQ * hd * H + (2 * hd if qk else 0)
    expert = 3 * H * FF                       # gate, up and down matrices, no biases
    fixed = L * (attn + H * E + 2 * H) + 2 * V * H + H
    return expert, fixed + L * E * expert, fixed + L * K * expert, fixed

models = {                                    # H, FF, L, heads, kv heads, head width, experts, per token, vocab, qk-norm
    "Mixtral 8x7B": (4096, 14336, 32, 32, 8, 128, 8, 2, 32000, False),
    "Qwen3-30B-A3B": (2048, 768, 48, 32, 4, 128, 128, 8, 151936, True),
}
for name, c in models.items():
    expert, total, active, fixed = parts(*c)
    print(f"{name}: total {total:,}, active {active:,}, one expert {expert:,}")

bw = 3.35e12                                  # H100 SXM memory bandwidth, bytes per second (NVIDIA datasheet)
H, FF, L, nQ, nKV, hd, E, K, V, qk = models["Qwen3-30B-A3B"]
expert, total, active, fixed = parts(*models["Qwen3-30B-A3B"])
for B in (1, 4, 16, 64):
    touched = E * (1 - (1 - K / E) ** B)      # experts a batch of B touches, if every pick were uniform and independent
    read = (fixed + L * touched * expert) * 2 # BF16: 2 bytes per weight
    print(f"Qwen3-30B-A3B batch {B}: {touched:.1f} of {E} experts, floor {read / bw * 1000:.2f} ms")

# the toy router: 8 experts, 2 per token, 8-wide inputs, Park-Miller random numbers (the same as the page's)
d, TE, TK, T = 8, 8, 2, 2000
def run(shift):
    x = 7
    def draw():
        nonlocal x
        x = x * 48271 % 2147483647
        return x / 2147483647 - 0.5
    W = [[draw() * 4 for _ in range(TE)] for _ in range(d)]
    toks = [[draw() * 4 + shift for _ in range(d)] for _ in range(T)]
    load, imp, picks = [0] * TE, [0.0] * TE, []
    for t in toks:
        lg = [sum(t[i] * W[i][e] for i in range(d)) for e in range(TE)]
        idx = sorted(range(TE), key=lambda e: -lg[e])[:TK]
        m = max(lg[i] for i in idx)
        ex = [math.exp(lg[i] - m) for i in idx]
        z = sum(ex)
        for j, e in enumerate(idx):
            load[e] += 1
            imp[e] += ex[j] / z
        picks.append(idx)
    mean = sum(imp) / TE
    cv2 = sum((v - mean) ** 2 for v in imp) / TE / (mean * mean)
    return load, cv2, picks
for label, shift in (("varied inputs", 0), ("inputs sharing a direction", 1.5)):
    load, cv2, picks = run(shift)
    print(f"toy router, {label}: loads {load}, busiest expert {max(load) / (T * TK) * 100:.1f}% of picks, importance cv2 {cv2:.3f}")
load, cv2, picks = run(0)
for B in (1, 4, 16):
    sets = [len({e for p in picks[i:i + B] for e in p}) for i in range(0, T - B + 1, B)]
    print(f"toy batch {B}: {sum(sets) / len(sets):.2f} distinct experts (formula {TE * (1 - (1 - TK / TE) ** B):.2f})")
