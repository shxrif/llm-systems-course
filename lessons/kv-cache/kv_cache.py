# Lesson 5.7: how many chats fit on one GPU?
# Shapes from Qwen3-8B's config.json; weight size from its safetensors index;
# GPU memory as nvidia-smi reports it (NVIDIA's MIG guide shows it for this card).
# Units: 1 GB = 10**9 bytes, 1 MiB = 2**20 bytes.

layers, kv_heads, head_dim = 36, 8, 128   # Qwen3-8B config.json
bytes_per_number = 2                      # BF16 (use 1 for an FP8 cache)
gpu_bytes = 81_559 * 2**20                # H100 SXM 80GB: nvidia-smi shows 81559MiB
weight_bytes = 16_381_470_720             # Qwen3-8B weights

per_token_one_layer = 2 * kv_heads * head_dim * bytes_per_number   # one K + one V
per_token = per_token_one_layer * layers
print(f"GPU memory           : {gpu_bytes / 10**9:.2f} GB")
print(f"per token, one layer : {per_token_one_layer:,} bytes")
print(f"per token, all layers: {per_token:,} bytes")

room = gpu_bytes - weight_bytes   # at most: the engine also needs working memory
print(f"room for the cache   : {room / 10**9:.2f} GB (at most)")

for tokens in (2_048, 8_192, 16_384, 32_768, 40_960):
    per_chat = per_token * tokens
    print(f"{tokens:>6,} tokens per chat: {per_chat / 10**9:5.2f} GB each, {room // per_chat:>3} chats fit")
