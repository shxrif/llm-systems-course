# Lesson 5.20: one engine step in vLLM v0.34.0's GPU model runner, for our batch.
# Qwen3-8B in BF16 on one H100 SXM; the floor as in lessons 5.2 and 5.12 (attention maths left out).
BATCH = [("A", 1020, 1), ("B", 300, 1), ("C", 0, 128)]   # name, tokens done before, new tokens this step
BLOCK = 64                                # vLLM v0.34.0's default block size
HIDDEN, VOCAB = 4096, 151_936             # Qwen3-8B
WEIGHTS = 16_381_470_720                  # bytes
LAYER_PARAMS = WEIGHTS / 2 - 2 * VOCAB * HIDDEN
PER_TOKEN = 2 * 36 * 8 * 128 * 2          # K and V bytes per token, all layers
FLOPS, BANDWIDTH = 1979e12 / 2, 3.35e12

reqs = sorted(BATCH, key=lambda r: (r[2] != 1, r[2]))   # decode first, then by size (model_runner.py)
qsl = [0]
for _, _, q in reqs:
    qsl.append(qsl[-1] + q)               # query_start_loc: a running sum
tokens = qsl[-1]
print(f"query_start_loc: {qsl}")
for (name, done, q), start, end in zip(reqs, qsl, qsl[1:]):
    first, last = done, done + q - 1
    print(f"{name}: rows {start}-{end - 1}, positions {first}-{last}, length {done + q}, "
          f"block {first // BLOCK} offset {first % BLOCK}, last block {last // BLOCK}")
print(f"logits_indices: {[end - 1 for end in qsl[1:]]}")
print(f"logits in BF16: {len(reqs) * VOCAB * 2 / 1e6:.1f} MB, FP32 copy {len(reqs) * VOCAB * 4 / 1e6:.1f} MB "
      f"(all {tokens} rows in BF16: {tokens * VOCAB * 2 / 1e6:.1f} MB)")

compute = 2 * tokens * LAYER_PARAMS / FLOPS
memory = (WEIGHTS + sum(done for _, done, _ in reqs) * PER_TOKEN + tokens * PER_TOKEN) / BANDWIDTH
floor = max(compute, memory)
print(f"floor: {floor * 1000:.2f} ms ({'compute' if compute > memory else 'memory'}), "
      f"maths alone {compute * 1000:.2f} ms, at most {1 / floor:,.0f} steps/s")
lower = max(compute, memory - (VOCAB * HIDDEN * 2 - tokens * HIDDEN * 2) / BANDWIDTH)   # only these rows of the embedding are read
print(f"floor without the unread embedding rows: {lower * 1000:.2f} ms")
