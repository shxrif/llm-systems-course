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

# gpt-oss-120b, rebuilt from its config.json: expert matrices at 4 + 8/32 bits, everything else at 2 bytes.
experts = 36 * 128 * 3 * 2880 * 2880                 # layers, experts, matrices per expert, their shape
file_bytes = 65248815744                             # total_size in its weights index
attention = (2880 * 4096 + 4096) + 2 * (2880 * 512 + 512) + (4096 * 2880 + 2880) + 64   # query, key and value, output, sinks
layer = attention + (2880 * 128 + 128) + 2 * 2880 + 128 * 3 * 2880                       # plus router, two norms, expert biases
rest = 2 * 201088 * 2880 + 36 * layer + 2880                                             # plus both vocabulary tables and the last norm
expert_bytes = experts * (4 + 8 / 32) / 8
print(f"gpt-oss-120b: {experts:,} expert values = {expert_bytes / 1e9:.2f} GB; the rest {rest:,} values = {rest * 2 / 1e9:.2f} GB; same as the index: {expert_bytes + rest * 2 == file_bytes}; all in BF16 {(experts + rest) * 2 / 1e9:.2f} GB")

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
