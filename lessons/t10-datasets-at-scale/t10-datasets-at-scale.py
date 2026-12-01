# Datasets at scale (lesson 10.2): size a token corpus, then run a toy of shuffling, crash-and-resume and shard hashes. Standard library only.
import hashlib

tokens, qwen_vocab, llama_vocab = 15 * 10**12, 151936, 32000       # FineWeb size; vocab_size from the two config.json files
def ids_bytes(vocab): return 2 if vocab <= 65536 else 4            # smallest whole bytes that hold ids 0 .. vocab-1
size = tokens * ids_bytes(qwen_vocab)
print(f"Qwen3-8B ids need {ids_bytes(qwen_vocab)} bytes (Llama-2: {ids_bytes(llama_vocab)}): 15 trillion tokens = {size // 10**12:,} TB, or {tokens * ids_bytes(llama_vocab) // 10**12:,} TB")
n_big, n_small = -(-size // (5 * 10**9)), -(-size // (1 * 10**9))
print(f"shards: {n_big:,} of 5 GB or {n_small:,} of 1 GB; folders of at most 10,000 entries: {-(-n_big // 10000)} or {-(-n_small // 10000)}")
lo, extra = divmod(n_big, 64)
print(f"{n_big:,} shards over 64 readers: {extra} readers get {lo + 1}, the rest get {lo}")

sources, shards_per, per_shard, buffer, window, crash = 8, 4, 250, 1000, 1000, 3000
n_shards, n_docs = sources * shards_per, sources * shards_per * per_shard
def rng(seed):                                   # Park-Miller random numbers, the same as the page's
    x = seed
    while True:
        x = x * 48271 % 2147483647
        yield x
def shuffled(items, nxt):                        # Fisher-Yates
    a = list(items)
    for i in range(len(a) - 1, 0, -1):
        j = nxt() % (i + 1); a[i], a[j] = a[j], a[i]
    return a
def buffer_shuffle(ids, b, nxt, stop=None):      # fill a buffer, draw one at random, replace it with the next example
    if b == 0:
        out = ids[:stop]; return out, len(out)
    buf, out, read = ids[:b], [], min(b, len(ids))
    while buf and (stop is None or len(out) < stop):
        i = nxt() % len(buf); out.append(buf[i])
        if read < len(ids): buf[i] = ids[read]; read += 1
        else:
            last = buf.pop()
            if i < len(buf): buf[i] = last
    return out, read
def ids_of(order): return [k * per_shard + i for k in order for i in range(per_shard)]
def mix(out):
    c = [0] * sources
    for d in out[:window]: c[d // (shards_per * per_shard)] += 1
    return sum(1 for x in c if x), max(c) / window
seq = list(range(n_shards))
rows = []
nxt = rng(7).__next__; rows.append(('file order', mix(ids_of(seq))))
nxt = rng(7).__next__; rows.append(('buffer only', mix(buffer_shuffle(ids_of(seq), buffer, nxt)[0])))
nxt = rng(7).__next__; order = shuffled(seq, nxt); rows.append(('shard order + buffer', mix(buffer_shuffle(ids_of(order), buffer, nxt)[0])))
nxt = rng(7).__next__; rows.append(('full shuffle', mix(shuffled(ids_of(seq), nxt))))
for label, (distinct, top) in rows:
    print(f"{label}: {distinct} of {sources} sources in the first {window:,} examples, largest share {top * 100:.1f}%")

def lost(b):                                     # crash after `crash` examples, restart from the saved read position
    ids = ids_of(seq)
    first, read = buffer_shuffle(ids, b, rng(7).__next__, crash)
    rest, _ = buffer_shuffle(ids[read:], b, rng(8).__next__)
    return n_docs - len(set(first) | set(rest))
l0, l1 = lost(0), lost(buffer)
print(f"crash after {crash:,} examples: no buffer loses {l0}, a buffer of {buffer:,} loses {l1:,} of {n_docs:,} ({l1 / n_docs * 100:.1f}%)")

def sha(s): return hashlib.sha256(s.encode()).hexdigest()
def cut(docs): return ['\n'.join(docs[i:i + per_shard]) for i in range(0, len(docs), per_shard)]
def hashes(docs): return [sha(f) for f in cut(docs)]
def version(h): return sha('\n'.join(f"shard-{k:05d} {x}" for k, x in enumerate(h)))[:12]
text = lambda d: f"{d}:{d * 48271 % 2147483647}"
base = [text(d) for d in range(n_docs)]
h0 = hashes(base); old = set(h0)
edited = list(base); edited[1300] = "1300:corrected"; h1 = hashes(edited)
h2 = hashes(["-1:new"] + base)
h3 = hashes(base + [text(n_docs + i) for i in range(per_shard)])
surv = lambda h: sum(1 for x in h if x in old)
print(f"edit one example: {sum(1 for a, b in zip(h0, h1) if a != b)} of {len(h0)} shard hashes change; version id {version(h0)} -> {version(h1)}")
print(f"insert one example at the front and re-cut: {surv(h2)} of {len(h0)} old shard hashes survive")
print(f"append a shard of new examples: {surv(h3)} of {len(h0)} old shard hashes survive")
