# A small model in the browser and on a phone (lesson 5.37a): file sizes, first-load time, the tab's cache, storage room, the laptop floor,
# and a seeded simulation of "cloud first, local model when the cloud fails". Standard library only.
# Nothing here ran in a browser or on a phone. File sizes are the Hub's listings; everything else is arithmetic or a choice written in the code.
params, hidden, vocab, layers, kv_heads, head_dim = 751632384, 1024, 151936, 28, 8, 128    # Qwen3-0.6B: its config.json and the Hub's count
files = {'WebLLM 4-bit': 351517143, 'WebLLM 4-bit 1.7B': 984156278, 'ONNX q4': 919096585, 'ONNX no suffix': 315088888 + 2090336256,
         'GGUF 8-bit': 639446688, 'BF16': 1503300328, 'Qwen3-8B 4-bit file': 5027783488}
print(f"BF16 file {files['BF16']:,} bytes vs WebLLM files {files['WebLLM 4-bit']:,} bytes: {files['BF16'] / files['WebLLM 4-bit']:.1f}x smaller")

for name in ('WebLLM 4-bit', 'WebLLM 4-bit 1.7B', 'Qwen3-8B 4-bit file'):                  # first-load time = bytes x 8 / link speed
    row = ', '.join(f"{b * 8 / (mbit * 1e6):.1f} s at {mbit} Mbit/s" for b in [files[name]] for mbit in (8, 50, 300))
    print(f"{name}: {files[name] / 1e6:.1f} MB: {row}")

kv_tok = 2 * kv_heads * head_dim * layers * 2                                           # keys and values, 2 bytes each
window = 4096                                                                            # WebLLM's list sets this window for Qwen3-0.6B
print(f"cache: {kv_tok:,} bytes per token, {window * kv_tok / 1e6:.1f} MB for {window:,} tokens; the WebLLM file is {files['WebLLM 4-bit'] / 1.40334e9:.1%} of the listed 1403.34 MB")
print(f"logits matrix in 16 bit: {vocab * hidden * 2:,} bytes = {vocab * hidden * 2 / 2**20:.1f} MiB; WebGPU default buffer limit {268435456 / 2**20:.0f} MiB")

disk = 256 * 2**30                                                                       # an example disk: 256 GiB
ff = min(disk * 10 // 100, 10 * 2**30)
print(f"storage on a {disk // 2**30} GiB disk: Chromium {disk * 0.6 / 2**30:.1f} GiB, Firefox {ff / 2**30:.1f} GiB, Safari app {disk * 0.6 / 2**30:.1f} GiB, embedded view {disk * 0.15 / 2**30:.1f} GiB; "
      f"Firefox holds {ff // files['WebLLM 4-bit']} copies of the 0.6B file and {ff // files['Qwen3-8B 4-bit file']} of the 8B file")

bw = 200e9                                                                               # M1 Pro memory bandwidth, Apple's spec page
print(f"floor on the M1 Pro: 0.6B {files['WebLLM 4-bit'] / bw * 1000:.2f} ms ({bw / files['WebLLM 4-bit']:.1f} tokens/s); 8B 4-bit {files['Qwen3-8B 4-bit file'] / bw * 1000:.2f} ms ({bw / files['Qwen3-8B 4-bit file']:.1f} tokens/s)")
print(f"Apple on-device model: 3e9 parameters x 2 bits / 8 = {3e9 * 2 / 8 / 1e9:.2f} GB")
for web, native in ((41.1, 57.7), (71.1, 89.3)):
    print(f"WebLLM paper: {web} / {native} = {web / native:.1%}")

# The simulation. Park-Miller random numbers, the same as the page's.
users, per_user, p_down, p_up, scale = 100, 200, 20, 500, 10000                         # chance in 10,000 per request to go down / come back
rtt, local_ms, load_ms, link = 150, 3000, 3000, 50                                       # ms round trip, ms for a 60-token local reply, ms to load the model, Mbit/s
cloud_ms = rtt + 296                                                                     # 60 tokens x 4.93 ms (the course's H100 floor) = 296 ms
dl_ms = files['WebLLM 4-bit'] * 8 * 1000 // (link * 1000000)
for mode in ('cloud', 'warm', 'cold'):
    x, up, failed, dev, lat = 11, True, 0, 0, []
    for _ in range(users):
        loaded = False
        for _ in range(per_user):
            x = x * 48271 % 2147483647
            d = x % scale
            if up:
                if d < p_down: up = False
            elif d < p_up: up = True
            if up: lat.append(cloud_ms); continue
            if mode == 'cloud': failed += 1; continue
            ms = rtt + local_ms
            if not loaded: ms += load_ms + (dl_ms if mode == 'cold' else 0); loaded = True
            lat.append(ms); dev += 1
    n, s = users * per_user, sorted(lat)
    print(f"{mode}: {len(lat):,} of {n:,} answered, {failed:,} failed ({failed / n * 100:.1f}%), {dev:,} by the device ({dev / n * 100:.1f}%), "
          f"mean {sum(lat) // len(lat):,} ms, p99 {s[(len(s) - 1) * 99 // 100]:,} ms, slowest {s[-1]:,} ms")
