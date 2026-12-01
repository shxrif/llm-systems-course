# TransformerLens (lesson 9.3): how big is a full cache for GPT-2 small, and what do the residual names mean? Standard library only.
layers, heads, d_model, vocab, n_ctx = 12, 12, 768, 50257, 1024      # GPT-2 small, from its Hugging Face config.json
d_head, d_mlp = d_model // heads, 4 * d_model
print(f"GPT-2 small: d_head = {d_head}, d_mlp = {d_mlp}")

# The activations we list for one block (kind: m = pos x d_model, h = pos x heads x d_head, f = pos x d_mlp, s = pos x 1, a = heads x pos x pos).
block = ['m', 's', 'm', 'h', 'h', 'h', 'a', 'a', 'h', 'm', 'm', 's', 'm', 'f', 'f', 'm', 'm']
names_per_block = len(block)
resid_post_index = 16                                                  # the last name in the list
glob = ['m', 'm', 'm', 'v']                                            # embed, pos_embed, ln_final normalized, logits
def size(kind, p):
    return {'m': p * d_model, 'h': p * heads * d_head, 'f': p * d_mlp, 's': p, 'a': heads * p * p, 'v': p * vocab}[kind]
print(f"names we list: {names_per_block} per block x {layers} blocks + {len(glob)} = {names_per_block * layers + len(glob)}")

def total(p, only_post=False):
    if only_post:
        return layers * size('m', p)
    return layers * sum(size(k, p) for k in block) + sum(size(k, p) for k in glob)
def maps(p):
    return layers * 2 * size('a', p)
bytes_each = 4                                                         # float32: our assumption
small, full, post = total(10), total(n_ctx), total(n_ctx, True)
print(f"10 tokens: {small:,} values = {small * bytes_each / 1e6:.1f} MB; {n_ctx:,} tokens: {full:,} values = {full * bytes_each / 1e6:.1f} MB (4 bytes each)")
print(f"attention maps at {n_ctx:,} tokens: {maps(n_ctx) / full * 100:.0f}% of the values; one map is {size('a', n_ctx):,} values, {size('a', n_ctx) / size('a', 10):.0f}x the 10-token size")
print(f"only resid_post at {n_ctx:,} tokens: {post:,} values = {post * bytes_each / 1e6:.1f} MB; one position only: {layers * d_model:,} values")

# Toy: a cache of whole numbers. 2 blocks, 3 positions, width 4. Park-Miller random numbers, the same as the page's.
blocks, pos, width, x = 2, 3, 4, 7
def rnd():
    global x
    x = x * 48271 % 2147483647
    return x % 7 - 3
def vec():
    return [rnd() for _ in range(pos * width)]
def add(a, b):
    return [u + v for u, v in zip(a, b)]
cache = {'hook_embed': vec()}
cache['hook_pos_embed'] = vec()
resid = add(cache['hook_embed'], cache['hook_pos_embed'])
branches = []
for b in range(blocks):
    cache[f'blocks.{b}.hook_resid_pre'] = resid
    attn = vec(); cache[f'blocks.{b}.hook_attn_out'] = attn
    resid = add(resid, attn); cache[f'blocks.{b}.hook_resid_mid'] = resid
    mlp = vec(); cache[f'blocks.{b}.hook_mlp_out'] = mlp
    resid = add(resid, mlp); cache[f'blocks.{b}.hook_resid_post'] = resid
    branches += [attn, mlp]
total_sum = add(cache['hook_embed'], cache['hook_pos_embed'])
for v in branches:
    total_sum = add(total_sum, v)
last = f'blocks.{blocks - 1}.hook_resid_post'
print(f"toy cache: {len(cache)} entries; {last} has shape (1, {pos}, {width})")
print(f"{last} = embed + pos_embed + {len(branches)} branch outputs: {cache[last] == total_sum}")
wrong = sum(1 for u, v in zip(cache['blocks.0.hook_resid_mid'], cache['blocks.0.hook_attn_out']) if u != v)
print(f"reading blocks.0.hook_attn_out as hook_resid_mid: {wrong} of {pos * width} values differ")
