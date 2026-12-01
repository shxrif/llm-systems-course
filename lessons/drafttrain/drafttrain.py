# Sizes of an EAGLE-3 drafter training run for Qwen3-8B (lesson 5.28a). Standard library only.
hidden, n_layers = 4096, 36                       # Qwen3-8B config.json
layers = [2, n_layers // 2, n_layers - 3, n_layers]   # speculators' default list plus the last layer
per_token = len(layers) * hidden * 2              # BF16: two bytes per number
print(f"layers {layers}: {per_token:,} bytes per token")
print(f"one 8,192-token sample: {8192 * per_token / 1e6:.0f} MB; per million tokens: {per_token * 1e6 / 1e9:.2f} GB")
samples, avg_tokens = 5000, 1000                  # the example run; the average length is an assumption
print(f"{samples} samples of ~{avg_tokens} tokens: {samples * avg_tokens * per_token / 1e9:.2f} GB")

target_params = 8_190_735_360                     # Qwen3-8B, BF16 (16,381,470,720 bytes / 2)
trained = 399_523_840                             # the drafter without its frozen embedding copy (lesson 5.28)
target_flops, drafter_flops = 2 * target_params, 6 * trained * 3   # forward pass; training with 3 test-time steps
print(f"per training token: big model {target_flops / 1e9:.1f} GFLOP, drafter {drafter_flops / 1e9:.1f} GFLOP")

pos = [52.68, 24.46, 11.00]                       # the example run's per-position acceptance, MT-Bench
print(f"acceptance length = 1 + {' + '.join(f'{p / 100:.4f}' for p in pos)} = {1 + sum(pos) / 100:.2f}; mean {sum(pos) / 3:.2f}%")
