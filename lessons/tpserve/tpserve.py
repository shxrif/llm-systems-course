# Tensor parallel for serving (lesson 5.38): a column-then-row toy, the syncs per decode step, the step floor, and the KV room per GPU.
# Standard library only. Nothing here is measured on a GPU: floors and room are our arithmetic, the start-up time per sync is Epoch AI's.
models = {                                         # each model's config.json; weight bytes from its safetensors index
    "Qwen3-8B": dict(layers=36, hidden=4096, heads=32, kv=8, hd=128, w=16381470720),
    "Qwen3-32B": dict(layers=64, hidden=5120, heads=64, kv=8, hd=128, w=65524246528),
    "Llama-3.1-70B": dict(layers=80, hidden=8192, heads=64, kv=8, hd=128, w=141107412992),
}
BW, NVL, CARD, UTIL, CTX, BATCH = 3.35e12, 450e9, 80e9, 0.92, 850, 32      # H100 bandwidth, NVLink each way, card bytes, vLLM share, tokens per chat, chats

# 1. Column then row, with whole numbers (Park-Miller random numbers, the same as the page's).
x, T, D, H, GPUS = 7, 2, 4, 6, 2
def nxt():
    global x
    x = x * 48271 % 2147483647
    return x % 7 - 3
def mat(r, c): return [[nxt() for _ in range(c)] for _ in range(r)]
def mul(A, B): return [[sum(a * B[k][j] for k, a in enumerate(row)) for j in range(len(B[0]))] for row in A]
def relu(A): return [[max(0, v) for v in row] for row in A]
def show(A): return " | ".join(" ".join(str(v) for v in row) for row in A)
X, W1, W2 = mat(T, D), mat(D, H), mat(H, D)
full = mul(relu(mul(X, W1)), W2)
per = H // GPUS
parts = [mul(relu(mul(X, [r[g * per:(g + 1) * per] for r in W1])), W2[g * per:(g + 1) * per]) for g in range(GPUS)]
total = [[sum(p[i][j] for p in parts) for j in range(D)] for i in range(T)]
half = D // GPUS
wrong = [mul(relu(mul([r[g * half:(g + 1) * half] for r in X], W1[g * half:(g + 1) * half])), W2) for g in range(GPUS)]
wrong_sum = [[sum(p[i][j] for p in wrong) for j in range(D)] for i in range(T)]
print(f"toy, one GPU: {show(full)}")
print(f"toy, GPU 0 alone: {show(parts[0])}; GPU 1 alone: {show(parts[1])}")
print(f"toy, sum of the two equals one GPU: {show(total) == show(full)}; first matrix cut by rows instead: {show(wrong_sum) == show(full)}")

# 2. Syncs per decode step: two all-reduces per layer, one in the embedding, one gather of the logits (vLLM v0.34.0).
for name, m in models.items():
    print(f"{name}: 2 x {m['layers']} + 2 = {2 * m['layers'] + 2} syncs per step")

# 3. Floor of one decode step: weight read per GPU + syncs x (message time + start-up time).
def floor(m, tp, lat_us):
    weights = m["w"] / tp / BW
    n = 0 if tp == 1 else 2 * m["layers"] + 2
    msg = BATCH * m["hidden"] * 2
    ring = 0 if tp == 1 else msg / NVL * 2 * (tp - 1) / tp
    return weights + n * (ring + lat_us * 1e-6), m["w"] / BW
q8 = models["Qwen3-8B"]
for lat in (10, 30, 60):
    cells = []
    for tp in (1, 2, 4, 8):
        t, base = floor(q8, tp, lat)
        cells.append(f"TP {tp} {t * 1000:.2f} ms ({base / t:.2f}x)")
    print(f"Qwen3-8B batch {BATCH}, {lat} us per sync: " + " | ".join(cells))

# 4. Room for the KV cache per tensor-parallel size: vLLM splits KV heads, and copies them once TP passes their number.
for name in ("Qwen3-32B", "Llama-3.1-70B"):
    m = models[name]
    for tp in (1, 2, 4, 8, 16):
        pool = UTIL * CARD - m["w"] / tp
        if pool <= 0:
            print(f"{name} TP {tp}: does not fit, room {pool / 1e9:.2f} GB")
            continue
        kv = max(1, m["kv"] // tp)
        copies = tp // m["kv"] if tp > m["kv"] else 1
        per_token = m["layers"] * kv * m["hd"] * 2 * 2
        tokens = pool / per_token
        print(f"{name} TP {tp}: {kv} KV heads per GPU, {copies} copies, room {pool / 1e9:.2f} GB, {int(tokens + 0.5):,} tokens, {tokens / CTX:.1f} chats of {CTX} tokens")
