# From checkpoint to endpoint (lesson 10.5): size from shapes, shard packing, a real safetensors header, a git blob id,
# and a small release checker run on a toy repo. Standard library only.
import hashlib, json, math, struct

# ---- Qwen3-8B (config.json): parameters, bytes, shards ----------------------------------------------------------------
hidden, layers, inter, vocab, heads, kv, head = 4096, 36, 12288, 151936, 32, 8, 128
q, k = heads * head, kv * head
tensors = [('model.embed_tokens.weight', vocab * hidden)]
for l in range(layers):
    p = f'model.layers.{l}.'
    for n, s in [('self_attn.q_proj.weight', hidden * q), ('self_attn.k_proj.weight', hidden * k), ('self_attn.v_proj.weight', hidden * k), ('self_attn.o_proj.weight', q * hidden),
                 ('self_attn.q_norm.weight', head), ('self_attn.k_norm.weight', head), ('mlp.gate_proj.weight', hidden * inter), ('mlp.up_proj.weight', hidden * inter),
                 ('mlp.down_proj.weight', hidden * inter), ('input_layernorm.weight', hidden), ('post_attention_layernorm.weight', hidden)]:
        tensors.append((p + n, s))
tensors += [('model.norm.weight', hidden), ('lm_head.weight', vocab * hidden)]
params = sum(s for _, s in tensors)
index_total = 16381470720                       # model.safetensors.index.json, metadata.total_size
print(f"Qwen3-8B: {params:,} parameters x 2 bytes = {params * 2:,} bytes (the index says {index_total:,})")
lm = vocab * hidden * 2
print(f"lm_head alone: {lm:,} bytes ({lm / (params * 2):.1%} of the weights)")

def pack(sizes, cap):                           # greedy: a new shard when the next tensor would not fit
    out = []
    for i, b in enumerate(sizes):
        if not out or out[-1][0] + b > cap: out.append([0, i, 0])
        out[-1][0] += b; out[-1][2] += 1
    return out
plan = pack([s * 2 for _, s in tensors], 4000000000)
print(f"shards at a cap of {4000000000:,} bytes: {len(plan)} shards of {len(tensors)} tensors, data bytes " + ' / '.join(f"{d:,}" for d, _, _ in plan))

# ---- the real header of the last shard (first 128 bytes, fetched with a range request) ----------------------------------
header = '{"__metadata__":{"format":"pt"},"lm_head.weight":{"dtype":"BF16","shape":[151936,4096],"data_offsets":[0,1244659712]}}  '
n = len(header)                                  # the 8 bytes before it hold this number
h = json.loads(header)['lm_head.weight']
data = h['data_offsets'][1] - h['data_offsets'][0]
print(f"real shard header: lm_head.weight {h['dtype']} {h['shape']}, data {data:,} bytes, header {n} bytes, file {8 + n + data:,} bytes")

# ---- a git blob id: how the Hub names one file's content ---------------------------------------------------------------
gen = '{\n    "bos_token_id": 151643,\n    "do_sample": true,\n    "eos_token_id": [\n        151645,\n        151643\n    ],\n    "pad_token_id": 151643,\n    "temperature": 0.6,\n    "top_k": 20,\n    "top_p": 0.95,\n    "transformers_version": "4.51.0"\n}'.encode()
print("git blob id of generation_config.json: " + hashlib.sha1(b'blob %d\0' % len(gen) + gen).hexdigest())

files = [1570, 11343, 16660, 728, 239, 1671853, 3996250744, 3993160032, 3959604768, 3187841392, 1244659840, 32878, 11422654, 9732, 2776833]
print(f"repo: {len(files)} files, {sum(files):,} bytes; at 1 Gbit/s that is {sum(files) * 8 / 1e9:.0f} s to download")

# ---- a toy "fine-tune" written as safetensors, then checked --------------------------------------------------------------
specs = [('embed.weight', [16, 8]), ('layers.0.w', [8, 8]), ('layers.0.b', [8]), ('layers.1.w', [8, 8]), ('layers.1.b', [8]), ('head.weight', [16, 8])]
def prod(a):
    r = 1
    for v in a: r *= v
    return r
def toy_values():
    x, out = 5, []                               # Park-Miller random numbers, the same as the page's
    for name, shape in specs:
        vals = []
        for _ in range(prod(shape)):
            x = x * 48271 % 2147483647
            vals.append(struct.unpack('<f', struct.pack('<f', x / 2147483647 - 0.5))[0])
        out.append([name, shape, vals])
    return out
def write_shard(part, tail=0):
    hdr, off = {'__metadata__': {'format': 'pt'}}, 0
    for name, shape, vals in part:
        hdr[name] = {'dtype': 'F32', 'shape': shape, 'data_offsets': [off, off + len(vals) * 4]}; off += len(vals) * 4
    text = json.dumps(hdr, separators=(',', ':'))
    while len(text) % 8: text += ' '
    body = b''.join(struct.pack('<f', v) for _, _, vals in part for v in vals)
    return struct.pack('<Q', len(text)) + text.encode() + body + b'\0' * tail
def read_header(b):
    n = struct.unpack('<Q', b[:8])[0]
    return n, json.loads(b[8:8 + n].decode())
def check_shard(file, b):
    n, hdr = read_header(b)
    buf, bad, pos = len(b) - 8 - n, [], 0
    for name, e in sorted(((k, v) for k, v in hdr.items() if k != '__metadata__'), key=lambda kv: kv[1]['data_offsets'][0]):
        a, z = e['data_offsets']
        if z - a != prod(e['shape']) * 4: bad.append(f"{name}: bytes do not match the shape")
        if a != pos: bad.append(f"{name}: a hole before it")
        pos = z
        non_finite = sum(1 for o in range(a, z - 3, 4) if not math.isfinite(struct.unpack('<f', b[8 + n + o:12 + n + o])[0]))
        if non_finite: bad.append(f"{name}: {non_finite} non-finite value(s)")
    if pos != buf: bad.append(f"{file}: {buf - pos} bytes at the end that the header does not index")
    return bad
def build(fault):
    vals = toy_values()
    if fault == 'nan': vals[3][2][3] = float('nan')
    shards = pack([len(v) * 4 for _, _, v in vals], 700)
    wmap, files = {}, []
    for i, (_, frm, cnt) in enumerate(shards):
        name = f"toy-0000{i + 1}-of-0000{len(shards)}.safetensors"
        part = vals[frm:frm + cnt]
        for t in part: wmap[t[0]] = name
        files.append((name, write_shard(part, 4 if fault == 'tail' and i == 1 else 0)))
    total = sum(len(v) * 4 for _, _, v in vals)
    if fault == 'drop': del wmap['head.weight']
    return files, wmap, (total // 2 if fault == 'total' else total)
def check_repo(files, wmap, total):
    bad, held, s = [], set(), 0
    for name, b in files:
        bad += check_shard(name, b)
        for kx, e in read_header(b)[1].items():
            if kx == '__metadata__': continue
            held.add(kx); s += e['data_offsets'][1] - e['data_offsets'][0]
            if kx not in wmap: bad.append(f"index lacks {kx}")
            elif wmap[kx] != name: bad.append(f"index puts {kx} in the wrong file")
    for kx in wmap:
        if kx not in held: bad.append(f"index names {kx} but no file holds it")
    if total != s: bad.append(f"index total_size {total} but tensors hold {s}")
    return bad
files_, wmap_, total_ = build(None)
print("toy shards: " + ' / '.join(f"{len(b):,}" for _, b in files_) + f" bytes; total_size {total_:,}; headers " + ' / '.join(str(read_header(b)[0]) for _, b in files_))
for label, fault in [('clean repo', None), ('one weight value broken', 'nan'), ('stray bytes at a shard end', 'tail'), ('one name dropped from the index', 'drop'), ('total_size from a half-size guess', 'total')]:
    found = check_repo(*build(fault))
    print(f"{label}: {len(found)} problem(s)" + (': ' + '; '.join(found) if found else ''))
