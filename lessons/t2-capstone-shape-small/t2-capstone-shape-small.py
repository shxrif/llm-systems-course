# Capstone (lesson 2.23): count a model's weights the way a checkpoint lists them, then search a small design grid.
# Standard library only. Every size below is our own choice except the two Qwen3 configs, which are from their config.json files.
BF16 = 2

def shape(H, V, L, nKV=4, hd=64, ff_mult=3, tied=True):
    return dict(H=H, FF=ff_mult * H, nQ=H // hd, nKV=nKV, hd=hd, L=L, V=V, tied=tied)

def tensors(c):
    t = [("model.embed_tokens.weight", c["V"] * c["H"])]
    for i in range(c["L"]):
        p = f"model.layers.{i}."
        t += [(p + "input_layernorm.weight", c["H"]), (p + "post_attention_layernorm.weight", c["H"]),
              (p + "self_attn.q_proj.weight", c["nQ"] * c["hd"] * c["H"]), (p + "self_attn.k_proj.weight", c["nKV"] * c["hd"] * c["H"]),
              (p + "self_attn.v_proj.weight", c["nKV"] * c["hd"] * c["H"]), (p + "self_attn.o_proj.weight", c["H"] * c["nQ"] * c["hd"]),
              (p + "self_attn.q_norm.weight", c["hd"]), (p + "self_attn.k_norm.weight", c["hd"]),
              (p + "mlp.gate_proj.weight", c["FF"] * c["H"]), (p + "mlp.up_proj.weight", c["FF"] * c["H"]), (p + "mlp.down_proj.weight", c["H"] * c["FF"])]
    t.append(("model.norm.weight", c["H"]))
    if not c["tied"]:
        t.append(("lm_head.weight", c["V"] * c["H"]))
    return t

def count(c):
    block = c["H"] * c["nQ"] * c["hd"] + 2 * c["H"] * c["nKV"] * c["hd"] + c["nQ"] * c["hd"] * c["H"] + 2 * c["hd"] + 3 * c["H"] * c["FF"] + 2 * c["H"]
    table = c["V"] * c["H"]
    total = c["L"] * block + (1 if c["tied"] else 2) * table + c["H"]
    return total, table

def kv_per_token(c):
    return 2 * c["L"] * c["nKV"] * c["hd"] * BF16

qwen06 = shape(1024, 151936, 28, nKV=8, hd=128, ff_mult=3)
qwen06["nQ"] = 16
qwen8 = shape(4096, 151936, 36, nKV=8, hd=128, ff_mult=3, tied=False)
qwen8["nQ"] = 32
total06, table06 = count(qwen06)
t06 = tensors(qwen06)
print(f"Qwen3-0.6B: formula {total06:,} parameters; listing its {len(t06)} weight tensors gives {sum(k for _, k in t06):,}; the Hub says 751,632,384, which is {751632384 - total06:,} more, one table ({table06:,})")
t8 = tensors(qwen8)
print(f"Qwen3-8B: listing its {len(t8)} weight tensors gives {sum(k for _, k in t8):,} parameters; x 2 bytes = {2 * sum(k for _, k in t8):,} (the saved index says 16,381,470,720)")
print(f"cache per token: Qwen3-0.6B {kv_per_token(qwen06):,} bytes, Qwen3-8B {kv_per_token(qwen8):,} bytes")

BUDGET, TOL, MAX_TABLE, MIN_L, CHAT = 110_000_000, 0.05, 0.25, 12, 4096
rows = []
for H in (512, 768, 1024):
    for V in (32768, 65536, 151936):
        best = None
        for L in range(1, 65):
            d = abs(count(shape(H, V, L))[0] - BUDGET)
            if best is None or d < best[1]:
                best = (L, d)
        c = shape(H, V, best[0])
        total, table = count(c)
        ok = abs(total - BUDGET) <= TOL * BUDGET and table / total <= MAX_TABLE and best[0] >= MIN_L
        rows.append((H, V, best[0], total, table / total, kv_per_token(c), ok))
        print(f"width {H}, vocabulary {V:,}: blocks {best[0]}, {total:,} parameters, tables {table / total * 100:.1f}%, cache {kv_per_token(c):,} bytes per token, {'passes' if ok else 'fails'} our limits")
H, V, L, total, share, kv, _ = min((r for r in rows if r[6]), key=lambda r: r[5])
c = shape(H, V, L)
print(f"pick: width {H}, {L} blocks, {c['nQ']} query heads of {c['hd']}, {c['nKV']} KV heads, vocabulary {V:,}: {total:,} parameters, cache {kv:,} bytes per token, {kv * CHAT:,} bytes for a {CHAT:,}-token chat")
for k in (12, 4, 2, 1):
    v = shape(H, V, L, nKV=k)
    print(f"KV heads {k}: {count(v)[0]:,} parameters, cache {kv_per_token(v):,} bytes per token")
T = 5
elements = 0
for t in range(T):
    for layer in range(L):
        elements += 2 * c["nKV"] * c["hd"]
print(f"cache check: {T} tokens through {L} blocks store {elements:,} numbers = {elements * BF16:,} bytes = {elements * BF16 // T:,} bytes per token")
