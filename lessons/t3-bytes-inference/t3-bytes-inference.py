# Bytes for inference (lesson 3.2): weights in three Qwen3-8B files, the KV cache per token, and a toy of chats arriving. Standard library only.
layers, kv_heads, head_dim = 36, 8, 128             # Qwen3-8B config.json
files = {                                            # value counts and bytes per value, added up from each repo's tensor list
    "BF16": [(8190735360, 2)],
    "FP8": [(6945767424, 1), (1245391872, 2)],       # FP8 weights; BF16 for embeddings, norms and block scales
    "AWQ 4-bit": [(875003904, 4), (1299231744, 2)],  # 4-bit values packed into 32-bit integers; BF16 for the rest
}
size = {k: sum(n * b for n, b in v) for k, v in files.items()}
print(f"values: {size['BF16'] // 2:,} (BF16 file {size['BF16']:,} bytes / 2)")
for k, b in size.items():
    print(f"{k} file: {b:,} bytes = {b / 1e9:.2f} GB")

per = {"BF16": 2 * layers * kv_heads * head_dim * 2, "FP8": 2 * layers * kv_heads * head_dim * 1}   # key and value, every layer
print(f"KV per token: {per['BF16']:,} bytes (BF16), {per['FP8']:,} bytes (FP8)")

card = 81559 * 2 ** 20                               # nvidia-smi on an H100 80GB, MiB converted to bytes
room = card - size["BF16"]
print(f"card {card:,} bytes; room after BF16 weights: {room:,} bytes = {room // per['BF16']:,} tokens of BF16 cache")

# Toy: 400 chats of 256 to 8,192 tokens (Park-Miller random numbers, the same as the page's); admit each while its whole cache fits.
x, lens = 7, []
for _ in range(400):
    x = x * 48271 % 2147483647
    lens.append(256 + x % 7937)
for label, f, kv in [("BF16 weights, BF16 cache", "BF16", "BF16"), ("FP8 weights, BF16 cache", "FP8", "BF16"),
                     ("FP8 weights, FP8 cache", "FP8", "FP8"), ("AWQ weights, FP8 cache", "AWQ 4-bit", "FP8")]:
    budget, used, n, tokens = card - size[f], 0, 0, 0
    for L in lens:
        if used + L * per[kv] > budget: break
        used += L * per[kv]; n += 1; tokens += L
    print(f"{label}: {n} chats admitted, {tokens:,} tokens, {used / 1e9:.2f} GB of {budget / 1e9:.2f} GB")
