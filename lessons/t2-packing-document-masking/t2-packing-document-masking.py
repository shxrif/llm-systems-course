# Packing and document masking (lesson 2.7): fill rows four ways, count the waste, the cuts and the cross-document looks, and
# build the position ids and cumulative lengths of one packed row. Standard library only.
seed, docs, max_len, row, batch = 7, 400, 3000, 2048, 8     # our seeded toy corpus (document lengths are uniform, real ones are not)
x, lens = seed, []
for _ in range(docs):
    x = x * 48271 % 2147483647                              # Park-Miller random numbers, the same as the page's
    lens.append(1 + x % max_len)

def wrapped(lens, L):                                       # concatenate everything, cut into rows of L
    rows, cur, room = [], [], L
    for d, n in enumerate(lens):
        while n > 0:
            take = min(n, room); cur.append((d, take)); n -= take; room -= take
            if room == 0: rows.append(cur); cur, room = [], L
    return rows + ([cur] if cur else [])

def best_fit(chunks, L):                                    # longest first, into the row with the least room that still fits
    rows, room = [], []
    for c in sorted(chunks, key=lambda c: -c[1]):           # sorted() is stable, like the page's tie rule
        best = -1
        for r in range(len(rows)):
            if room[r] >= c[1] and (best < 0 or room[r] < room[best]): best = r
        if best < 0: rows.append([]); room.append(L); best = len(rows) - 1
        rows[best].append(c); room[best] -= c[1]
    return rows

def bfd(lens, L): return best_fit([(d, min(n, L)) for d, n in enumerate(lens)], L)
def bfd_split(lens, L):
    chunks = []
    for d, n in enumerate(lens):
        while n > 0: chunks.append((d, min(n, L))); n -= L
    return best_fit(chunks, L)
def padded(lens, L, b):                                     # one document per row, padded to the longest in its batch of b
    rows = []
    for i in range(0, len(lens), b):
        g = [(i + k, min(n, L)) for k, n in enumerate(lens[i:i + b])]
        w = max(s[1] for s in g); rows += [([s], w) for s in g]
    return rows

def measure(rows, lens, L):                                 # rows: list of (segments, width)
    slots = real = mixed = foreign = masked = full = 0
    pieces, got = {}, {}
    for segs, w in rows:
        n = sum(s[1] for s in segs); slots += w; real += n; mixed += len(segs) > 1; foreign += n - segs[0][1]
        masked += sum(s[1] * (s[1] + 1) // 2 for s in segs); full += n * (n + 1) // 2
        for d, k in segs: pieces[d] = pieces.get(d, 0) + 1; got[d] = got.get(d, 0) + k
    cut = sum(1 for d, n in enumerate(lens) if pieces[d] > 1 or got[d] < n)
    return dict(rows=len(rows), slots=slots, pad=1 - real / slots, lost=sum(lens) - real, cut=cut, mixed=mixed, foreign=foreign / real, masked=masked, full=full)

fixed = lambda rs, L: [(r, L) for r in rs]
print(f"toy corpus: {docs} documents, {sum(lens):,} tokens, longest {max(lens):,}, {sum(1 for n in lens if n > row)} longer than the row of {row:,}")
for name, rs in (('padded to the longest in a batch of %d' % batch, padded(lens, row, batch)), ('concatenate, then split', fixed(wrapped(lens, row), row)),
                 ('best-fit, overflow dropped', fixed(bfd(lens, row), row)), ('best-fit, long documents split', fixed(bfd_split(lens, row), row))):
    m = measure(rs, lens, row)
    print(f"{name}: {m['rows']} rows, {m['pad']:.1%} padding, {m['lost']:,} tokens lost, {m['cut']} documents cut, {m['mixed']} rows mixing documents, {m['foreign']:.1%} of tokens can see another document")
    if m['mixed']: print(f"  attention pairs with a document mask: {m['masked']:,} of {m['full']:,}, {1 - m['masked'] / m['full']:.1%} fewer")

fig, L = [14, 7, 5, 2, 3], 8                                # Figure 1 of Ding et al.
w, s = measure(fixed(wrapped(fig, L), L), fig, L), measure(fixed(bfd_split(fig, L), L), fig, L)
print(f"Figure 1 ({', '.join(map(str, fig))} in rows of {L}): concatenate cuts {w['cut']} of {len(fig)} documents, best-fit with splitting cuts {s['cut']}; rows {[[c[1] for c in r] for r in bfd_split(fig, L)]}")

pos, label = [], []                                         # one packed row: documents of 5 and 3 tokens
for n in (5, 3):
    for i in range(n): pos.append(i); label.append(-100 if i == 0 else i)
cu = [i for i, p in enumerate(pos) if p == min(pos)] + [len(pos)]   # what prepare_fa_kwargs_from_position_ids does
print(f"row of 5 + 3: position_ids {' '.join(map(str, pos))}; cu_seq_lens {' '.join(map(str, cu))}; {label.count(-100)} labels set to -100")
