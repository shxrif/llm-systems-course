# What a token really costs (lesson 5.47): our floor for Qwen3-8B on one H100, the price per million tokens, and a seeded spot toy. Standard library only.
price = 4.89                                  # dollars per GPU-hour: Lambda's page, one H100 SXM, listed 27 Nov 2026
weights = 16381470720                         # Qwen3-8B BF16 weight bytes (safetensors index)
per_tok = 147456                              # bytes of K and V per token (36 layers x 8 heads x 128 x 2 x 2 bytes)
ctx = 850                                     # context half-way through a 600-in, 500-out chat
bw, dense = 3.35e12, 1979e12 / 2              # H100 SXM: bytes per second, dense BF16 operations per second
layers = weights / 2 - 151936 * 4096 * 2      # parameters in the layers (the two vocabulary matrices left out)
def step(tokens, kv_read, kv_write):          # the floor of one step: maths or reading, whichever is longer
    return max(2 * tokens * layers / dense, (weights + kv_read + kv_write) / bw)
def per_million(hourly, tps, busy=1.0):
    return hourly / (tps * 3600 * busy) * 1e6

for b in (1, 8, 32, 128, 551):                # 551 chats of 850 tokens fill the cache pool
    s = step(b, b * ctx * per_tok, b * per_tok)
    print(f"{b} chats: step {s * 1000:.2f} ms, {round(b / s):,} tokens/s, ${per_million(price, b / s):.3f} per million tokens")
s = step(8192, 0, 8192 * per_tok)
print(f"prefill 8192 tokens: step {s * 1000:.2f} ms, {round(8192 / s):,} tokens/s, ${per_million(price, 8192 / s):.3f} per million tokens")

power = 0.7 * (14.27 / 100)                   # H100 SXM 700 W, US commercial 14.27 cents per kWh
for capex in (10000, 20000, 30000, 40000):    # what-if purchase prices, 3 years of use
    own = capex / (3 * 8760) + power
    print(f"own ${capex:,}: ${own:.2f} an hour, break-even {own / price * 100:.0f}% busy")

# Spot toy: 720 hours, an interruption in an hour when a Park-Miller draw mod 1000 is below 125 (3 a day).
load = weights / (125 * 1048576)              # seconds to read the weights at a gp3 disk's baseline
x, hits = 7, 0
for _ in range(720):
    x = x * 48271 % 2147483647
    if x % 1000 < 125: hits += 1
share = hits * (load + 600) / (720 * 3600)    # 600 s waiting for new capacity each time
tps = 128 / step(128, 128 * ctx * per_tok, 128 * per_tok)
print(f"spot toy: {hits} interruptions in 720 hours ({720 * 125 // 1000} expected), {share * 100:.1f}% of the time lost, ${per_million(price * 0.4, tps, 1 - share):.3f} per million tokens at 60% off")
