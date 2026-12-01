# How BPE builds a vocabulary (lesson 2.1): the merge loop on two tiny corpora, the merge order test, and Qwen3-8B's counts. Standard library only.
def train(words, n, eow=False):
    splits = [(f, list(w) + (['·'] if eow else [])) for w, f in words]
    base = sorted({c for _, s in splits for c in s})
    start = sum(f * len(s) for f, s in splits)
    merges = []
    for _ in range(n):
        counts = {}
        for f, s in splits:
            for j in range(len(s) - 1):
                counts[(s[j], s[j + 1])] = counts.get((s[j], s[j + 1]), 0) + f
        best, top = None, 0
        for pair, c in counts.items():             # a tie goes to the pair seen first
            if c > top: best, top = pair, c
        a, b = best
        new = []
        for f, s in splits:
            o, j = [], 0
            while j < len(s):
                if j + 1 < len(s) and s[j] == a and s[j + 1] == b: o.append(a + b); j += 2
                else: o.append(s[j]); j += 1
            new.append((f, o))
        splits = new
        merges.append((a, b, top, sum(f * len(s) for f, s in splits)))
    return base, merges, start

def encode(word, rules, base):                     # split into characters, then apply the rules in the order they were learned
    s = [c if c in base else '[UNK]' for c in word]
    for a, b in rules:
        o, j = [], 0
        while j < len(s):
            if j + 1 < len(s) and s[j] == a and s[j + 1] == b: o.append(a + b); j += 2
            else: o.append(s[j]); j += 1
        s = o
    return s

hug = [('hug', 10), ('pug', 5), ('pun', 12), ('bun', 4), ('hugs', 5)]
base, merges, start = train(hug, 3)
print(f"hug corpus: {start} symbols, {len(base)} base tokens")
for i, (a, b, c, left) in enumerate(merges, 1):
    print(f"merge {i}: {a} + {b} -> {a + b} ({c} times), {left} symbols left")
print(f"after {len(merges)} merges: {len(base) + len(merges)} tokens, {merges[-1][3]} symbols ({start / merges[-1][3]:.2f}x fewer)")

sb, sm, _ = train([('low', 5), ('lower', 2), ('newest', 6), ('widest', 3)], 10, True)
print("Sennrich dictionary, 10 merges: " + ", ".join(a + b for a, b, _, _ in sm))

rules = [(a, b) for a, b, _, _ in merges]
for w in ['bug', 'mug', 'unhug', 'hugs', 'pugs']:
    print(f"{w}: in order {' '.join(encode(w, rules, base))}; reversed {' '.join(encode(w, rules[::-1], base))}")

bytes_, merges_, entries = 256, 151387, 151643     # Qwen3-8B: base bytes, lines in merges.txt after the header, entries in vocab.json
print(f"Qwen3-8B: {bytes_} + {merges_:,} = {bytes_ + merges_:,} (vocab.json has {entries:,} entries)")
print(f"embedding table: {151936:,} x {4096:,} = {151936 * 4096:,}")
