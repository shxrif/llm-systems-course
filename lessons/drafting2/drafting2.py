# EAGLE-3 and MTP drafters for Qwen3-8B (lesson 5.28). Standard library only. Shapes from Qwen3-8B's config.json.
d, ffn, heads, kv_heads, head_dim, V = 4096, 12288, 32, 8, 128, 151936
draft_V = 32000                     # the RedHat EAGLE-3 drafter's draft_vocab_size

# One decoder layer whose attention input is 2d wide (token embedding and fused feature side by side)
layer = 2 * d * heads * head_dim + 2 * (2 * d * kv_heads * head_dim) + heads * head_dim * d + 3 * d * ffn + 3 * d
parts = {"embedding copy": V * d, "fusing layer (3d -> d)": 3 * d * d, "decoder layer": layer, "final norm": d, "draft head": draft_V * d}
for name, n in parts.items():
    print(f"{name}: {n:,}")
print(f"total: {sum(parts.values()):,} parameters (the Hugging Face page says 1,021,853,696)")

# What one draft step reads (BF16, 2 bytes each), and its floor at 3.35 TB/s; the embedding is only looked up.
# Weights only: the lesson also counts the drafter's own small KV cache, so its figure is slightly higher.
for label, head_V in [("draft head of 32,000", draft_V), ("full head of 151,936", V)]:
    b = 2 * (layer + d + head_V * d)
    print(f"step with {label}: {b / 1e9:.2f} GB, at least {b / 3.35e12 * 1000:.3f} ms")

# What each extra guess adds on the card (coding, acceptance lengths for 1..7 guesses)
L = [1.72, 2.17, 2.39, 2.59, 2.60, 2.59, 2.69]
print("each guess adds:", ", ".join(f"{x - (L[i - 1] if i else 1):.2f}" for i, x in enumerate(L)))
