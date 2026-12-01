# Lesson 5.21: vLLM v0.34.0's default CUDA graph sizes, and which graph a batch gets (no draft tokens).
# The rule is copied from vllm/config/vllm.py; the pick from vllm/v1/worker/gpu/cudagraph_utils.py.
GPU = {"H100 or H200": (1024, 8192), "other GPUs, such as A100": (256, 2048)}   # API server: max requests, max tokens
# (GPUs with 160 GiB or more, and data-center Blackwell, have other defaults and are not modelled here.)


def capture_sizes(max_seqs, max_tokens):
    ceiling = min(max_seqs * 2, 512)                      # 512, or 1024 on data-center Blackwell
    extra = [max_seqs] if max_seqs <= ceiling else []
    ceiling = min(max_tokens, ceiling)
    sizes = [n for n in (1, 2, 4) if n <= ceiling]
    if ceiling >= 8:
        sizes += list(range(8, min(ceiling + 1, 256), 8))  # every 8 below 256
    if ceiling >= 256:
        sizes += list(range(256, ceiling + 1, 16))        # every 16 from 256
    if max_tokens <= ceiling:
        sizes.append(max_tokens)
    sizes += [s for s in extra if s <= max_tokens]
    return sorted(set(sizes))


def pick(kind, n, max_seqs, max_tokens):
    sizes = capture_sizes(max_seqs, max_tokens)
    if kind == "decode":                                  # decode graphs are counted in requests
        decode = sorted({min(s, max_seqs) for s in sizes})
        fit = [s for s in decode if s >= n]
        if fit:
            return "FULL", fit[0]
    fit = [s for s in sizes if s >= n]                    # the rest in tokens
    return ("PIECEWISE", fit[0]) if fit else ("eager", None)


for name, (seqs, tokens) in GPU.items():
    sizes = capture_sizes(seqs, tokens)
    print(f"{name}: {len(sizes)} sizes, {sizes[:5]} ... {sizes[-3:]}")

seqs, tokens = GPU["H100 or H200"]
for n in (1, 3, 50, 257, 513):
    mode, size = pick("decode", n, seqs, tokens)
    print(f"decode {n}: {mode}" + (f" {size}, padding {size - n} ({(size - n) / size:.1%})" if size else ""))
for n in (130, 500, 3830):                                # lesson 5.20's step; a prompt read alone; lesson 5.16's busy step
    mode, size = pick("mixed", n, seqs, tokens)
    print(f"mixed {n:,} tokens: {mode}" + (f" {size}, padding {size - n}" if size else ""))
