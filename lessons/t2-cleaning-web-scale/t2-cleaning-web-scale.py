# Cleaning web-scale data (lesson 2.18): near-duplicate removal with MinHash buckets on a seeded toy corpus. Standard library only.
P = 2147483647                                   # prime for the hash functions
def rng(seed):                                   # Park-Miller random numbers, the same as the page's
    x = seed
    while True:
        x = x * 48271 % 2147483647
        yield x

base, copies, vocab, min_len, max_len = 300, 60, 2000, 60, 120
edits = [0, 20, 50, 100, 150, 250]               # changes per 1000 words in the copies
ngram, hashes, bands, rows, target = 5, 112, 14, 8, 0.75     # the FineWeb settings: 112 hashes = 14 buckets x 8
nxt = rng(7).__next__
docs = []                                        # (words, source, edits)
for _ in range(base):
    n = min_len + nxt() % (max_len - min_len + 1)
    docs.append(([nxt() % vocab for _ in range(n)], -1, -1))
for i in range(copies):
    src, pm = (i * 5) % base, edits[i % len(edits)]
    w = []
    for x in docs[src][0]:
        r = nxt()
        w.append(nxt() % vocab if r % 1000 < pm else x)
    docs.append((w, src, pm))
n = len(docs)

def shingles(w):                                 # the set of hashed word 5-grams
    out = set()
    for i in range(len(w) - ngram + 1):
        s = ' '.join('w' + str(x) for x in w[i:i + ngram]); h = 0
        for ch in s: h = (h * 131 + ord(ch)) % P
        out.add(h)
    return out
nh = rng(11).__next__
A, B = [], []
for _ in range(hashes):
    A.append(1 + nh() % (P - 1)); B.append(nh() % P)
sets = [shingles(d[0]) for d in docs]
sigs = [[min((a * x + b) % P for x in s) for a, b in zip(A, B)] for s in sets]
def jac(a, b): inter = len(a & b); return inter / (len(a) + len(b) - inter)
def p_match(s, b=bands, r=rows): return 1 - (1 - s ** r) ** b

seen, exact = set(), 0
for d in docs:
    k = tuple(d[0])
    if k in seen: exact += 1
    else: seen.add(k)
truth = {(i, j) for i in range(n) for j in range(i + 1, n) if jac(sets[i], sets[j]) >= target}
cand = set()
for b in range(bands):
    by = {}
    for i, sg in enumerate(sigs): by.setdefault(tuple(sg[b * rows:(b + 1) * rows]), []).append(i)
    for g in by.values():
        for x in range(len(g)):
            for y in range(x + 1, len(g)): cand.add((g[x], g[y]))
found = len(cand & truth)
print(f"{n} documents, {n * (n - 1) // 2:,} pairs for brute force")
print(f"exact copies: {exact}; near-duplicate pairs (Jaccard >= {target}): {len(truth)}")
print(f"buckets ({bands} x {rows}): {len(cand)} candidate pairs, {found} of {len(truth)} real pairs found, {len(cand) - found} below the line")
for pm in edits:
    idx = [i for i, d in enumerate(docs) if d[2] == pm]
    js = [jac(sets[docs[i][1]], sets[i]) for i in idx]
    f = sum((docs[i][1], i) in cand for i in idx)
    print(f"edits per 1000 words {pm}: mean Jaccard {sum(js) / len(js):.3f}, found {f} of {len(idx)}, curve predicts {sum(p_match(j) for j in js):.1f}")
root = list(range(n))
def find(x):
    while root[x] != x: root[x] = root[root[x]]; x = root[x]
    return x
for a, b in sorted(cand):
    ra, rb = find(a), find(b)
    if ra != rb: root[max(ra, rb)] = min(ra, rb)
print(f"kept {sum(find(i) == i for i in range(n))} of {n} documents after clustering")
pi = next(i for i, d in enumerate(docs) if d[2] == 20)
agree = sum(u == v for u, v in zip(sigs[docs[pi][1]], sigs[pi]))
gap = sum(abs(sum(u == v for u, v in zip(sigs[d[1]], sigs[i])) / hashes - jac(sets[d[1]], sets[i])) for i, d in enumerate(docs) if d[1] >= 0) / copies
print(f"probe pair: Jaccard {jac(sets[docs[pi][1]], sets[pi]):.3f}, {agree} of {hashes} signature hashes agree ({agree / hashes:.3f}); mean gap over the {copies} copies {gap:.3f}")
for s in (0.5, 0.6, 0.7, 0.75, 0.8, 0.9):
    print(f"similarity {s}: chance of a match {p_match(s):.2f} with {bands} x {rows}, {p_match(s, 450, 20):.2f} with 450 x 20")
big, us = 10 ** 9, 1                              # our assumption: a billion documents, one microsecond per comparison
pairs = big * (big - 1) / 2
print(f"{big:,} documents: {pairs:.2e} pairs, {pairs * us * 1e-6 / (365.25 * 86400):,.0f} years at {us} us per pair; {big * bands:,} bucket keys with {bands} buckets")
