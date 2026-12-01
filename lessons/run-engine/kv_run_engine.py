# Lesson 5.18: read an engine's /metrics page the way a monitor would.
# SAVED is part of what our llama.cpp server (build b12359, -c 16384) returned on 25 Nov 2026.
# On your own computer, start the server with --metrics and set LIVE = True to read yours instead.
LIVE = False
URL = "http://127.0.0.1:9931/metrics"

SAVED = """
# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed, excluding cached tokens
llamacpp:prompt_tokens_total 4197
# HELP llamacpp:prompt_tokens_cached_total Number of prompt tokens reused from the cache
llamacpp:prompt_tokens_cached_total 2255
llamacpp:tokens_predicted_total 12870
llamacpp:tokens_predicted_seconds_total 265.257
llamacpp:n_decode_total 4462
# HELP llamacpp:n_tokens_max Largest observed sequence length (prompt + generation)
llamacpp:n_tokens_max 1972
llamacpp:requests_processing 0
llamacpp:requests_deferred 0
llamacpp:n_busy_slots_per_decode 2.90475
"""

if LIVE:
    import urllib.request
    text = urllib.request.urlopen(URL).read().decode()
else:
    text = SAVED

m = {}
for line in text.splitlines():
    if line and not line.startswith("#"):
        name, value = line.split()
        m[name.replace("llamacpp:", "")] = float(value)


def pct(x):                                   # two decimals below 1%
    return f"{x:.2%}" if x < 0.01 else f"{x:.1%}"


read, cached = m["prompt_tokens_total"], m["prompt_tokens_cached_total"]
print(f"prompt tokens read: {read:,.0f}, from the cache: {cached:,.0f} ({pct(cached / (read + cached))})")
print(f"tokens per second per busy slot: {m['tokens_predicted_total'] / m['tokens_predicted_seconds_total']:.1f}")
print(f"busy slots per step: {m['n_busy_slots_per_decode']:.2f}")
print(f"longest sequence seen: {m['n_tokens_max']:,.0f} tokens")
print(f"requests running: {m['requests_processing']:.0f}, waiting: {m['requests_deferred']:.0f}")

# How full can the cache be? K and V per token for this model: 2 x 2 heads x 256 x 2 bytes x 6 attention layers.
PER_TOKEN = 2 * 2 * 256 * 2 * 6
PEAK = 4 * 152                                # 4 slots, each ending at 25 + 128 - 1 tokens (from the log): an upper bound
print(f"K and V per token: {PER_TOKEN:,} bytes")
for ctx in (16384, 262144):
    print(f"-c {ctx:,}: {ctx * PER_TOKEN / 2**20:,.0f} MiB reserved, at most {pct(PEAK / ctx)} in use ({PEAK} tokens)")
