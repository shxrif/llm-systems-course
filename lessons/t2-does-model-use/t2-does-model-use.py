# Does the model use its context? (lesson 2.12): the cache of Qwen3-8B, a toy attention sink, and RULER's "effective length". Standard library only.
import math

layers, kv_heads, head_dim, bf16 = 36, 8, 128, 2           # Qwen3-8B config.json
positions = 40960                                          # max_position_embeddings in the same file
per = layers * 2 * kv_heads * head_dim * bf16
kept = 4 + 1020                                            # StreamingLLM: 4 first tokens + the most recent 1,020
print(f"Qwen3-8B cache: {per:,} bytes per token; {positions:,} positions = {positions * per / 1e9:.2f} GB; "
      f"{kept:,} kept = {kept * per / 1e6:.1f} MB ({positions / kept:.1f}x smaller)")

# Toy: one query looks at 12 keys. Key 1 is the sink: score 4, value 0. The other 11 scores and values are drawn (Park-Miller).
x, keys, sink_score = 5, 12, 4
def draw():
    global x
    x = x * 48271 % 2147483647
    return x
scores, values = [sink_score], [0]
for _ in range(keys - 1):
    scores.append((draw() % 7 - 3) / 2)
    values.append(draw() % 9 + 1)
def softmax(s):
    e = [math.exp(v) for v in s]
    t = sum(e)
    return [v / t for v in e]
w, wo = softmax(scores), softmax(scores[1:])
out_with = sum(a * b for a, b in zip(w, values))
out_without = sum(a * b for a, b in zip(wo, values[1:]))
rest = 1 - w[0]
print(f"sink kept: the sink holds {w[0]:.3f}, the other {keys - 1} keys share {rest:.3f}, output {out_with:.3f}")
print(f"sink dropped: the other {keys - 1} keys share {sum(wo):.3f}, output {out_without:.3f} ({1 / rest:.1f}x larger)")

# RULER Table 3: score (percent) at 4K ... 128K for each model; the bar is Llama2-7B at 4K.
lengths, bar = [4, 8, 16, 32, 64, 128], 85.6
rows = [("GPT-4", 128, 64, [96.6, 96.3, 95.2, 93.2, 87.0, 81.2]),
        ("Llama3.1 (8B)", 128, 32, [95.5, 93.8, 91.6, 87.4, 84.7, 77.0]),
        ("Qwen2 (72B)", 128, 32, [96.9, 96.1, 94.9, 94.1, 79.8, 53.7]),
        ("Mistral-v0.2 (7B)", 32, 16, [93.6, 91.2, 87.2, 75.4, 49.0, 13.8]),
        ("Together (7B)", 32, 4, [88.2, 81.1, 69.4, 63.0, 0.0, 0.0])]
for name, claimed, paper, sc in rows:
    eff = max(L for L, v in zip(lengths, sc) if v > bar)
    print(f"{name}: claimed {claimed}K, effective {eff}K (the paper's table: {paper}K), {eff / claimed * 100:.1f}% of the claim")
print(f"13 tasks x 6 lengths x 500 examples = {13 * 6 * 500:,} prompts per model")
