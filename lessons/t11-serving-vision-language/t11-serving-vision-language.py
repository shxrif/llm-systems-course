# Image tokens and the vision encoder for Qwen3-VL-8B on one H100 (lesson 11.4): token counts, floors by our model, memory. Standard library only.
patch, merge = 16, 2                               # Qwen3-VL-8B-Instruct config.json and preprocessor_config.json
depth, hidden, inter = 27, 1152, 4304              # its vision encoder
dense = 1979e12 / 2                                # H100 SXM BF16 maths speed without sparsity, flops per second
bw = 3.35e12                                       # H100 SXM memory bandwidth, bytes per second
weights = 16381470720                              # Qwen3-8B weights in BF16 (its safetensors index); same decoder shape as Qwen3-VL-8B
vocab, dim = 151936, 4096
layer_params = weights // 2 - 2 * vocab * dim      # the maths per token uses everything except the two vocab x hidden matrices
kv_per_tok = 2 * 8 * 128 * 2 * 36                  # K and V, 8 KV heads, 128 wide, BF16, 36 layers
text, special = 20, 2                              # question tokens (our assumption) and the two image marker tokens
R, L = 32, 8192                                    # 32 chats mid-answer, 8,192 tokens each (lesson 5.12's scene)

def floor(tokens, kv_read, kv_write):
    return max(2 * tokens * layer_params / dense, (weights + kv_read + kv_write) / bw)
enc_params = depth * (4 * hidden * hidden + 2 * hidden * inter)
def enc_floor(patches):
    return max(2 * enc_params * patches / dense, enc_params * 2 / bw)

for w, h in ((640, 480), (1024, 768), (2048, 1536)):
    patches = (w // patch) * (h // patch)
    tokens = patches // (merge * merge)
    prompt = tokens + special + text
    pre = floor(prompt, 0, prompt * kv_per_tok)
    print(f"{w}x{h}: {patches:,} patches, {tokens:,} tokens, prompt {prompt:,}; encoder {enc_floor(patches) * 1000:.2f} ms, prefill {pre * 1000:.2f} ms")
    if (w, h) == (1024, 768):
        main = (patches, tokens, prompt, pre)
patches, tokens, prompt, pre = main
print(f"encoder weights: {enc_params:,}; floor for {patches:,} patches: {enc_floor(patches) * 1000:.2f} ms")
print(f"KV for the image: {(tokens + special) * kv_per_tok / 1e6:.1f} MB; encoder output kept by vLLM: {tokens * dim * 2 / 1e6:.1f} MB")
alone = floor(R, R * L * kv_per_tok, 0)
step = floor(R + prompt, R * L * kv_per_tok, prompt * kv_per_tok)
print(f"{R} chats: step {alone * 1000:.2f} ms alone, {(step + enc_floor(patches)) * 1000:.2f} ms with the image request (encoder {enc_floor(patches) * 1000:.2f} ms)")
cached = (tokens + special) // 16 * 16
new = prompt - cached
rep = floor(new, cached * kv_per_tok, new * kv_per_tok)
print(f"same image again, image first: {cached:,} positions cached, {new} new tokens, {rep * 1000:.2f} ms instead of {(enc_floor(patches) + pre) * 1000:.2f} ms")
