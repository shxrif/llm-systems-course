# Lesson 2.21: find test questions that leaked into training text, with word n-grams. Made-up word ids, standard library only.
# Park-Miller random numbers, the same as the page's.
vocab, ndocs, doc_len, q_len, nq, stem_len, stem_docs = 2000, 1500, 120, 20, 100, 5, 300
light_every, heavy_every, p_correct, cap, ns = 7, 3, 40, 10, (2, 4, 8, 13)
groups = {'exact': (0, 10), 'light': (10, 20), 'heavy': (20, 30), 'stem': (30, 50), 'plain': (50, 100)}   # question index ranges
leaked = 30
x = 7
def rng():
    global x
    x = x * 48271 % 2147483647
    return x
def group(i): return next(g for g, (a, b) in groups.items() if a <= i < b)

docs = [[rng() % vocab for _ in range(doc_len)] for _ in range(ndocs)]
stem = [vocab + j for j in range(stem_len)]                  # five words that begin many real questions
qs = []
for i in range(nq):
    q = [rng() % vocab for _ in range(q_len)]
    if group(i) == 'stem': q[:stem_len] = stem
    qs.append(q)
for _ in range(stem_docs):
    d = rng() % ndocs; p = rng() % (doc_len - stem_len + 1)
    docs[d][p:p + stem_len] = stem
for i in range(leaked):                                      # plant a copy: exact, or with every 7th / 3rd word changed
    d = rng() % ndocs; p = rng() % (doc_len - q_len + 1); w = qs[i][:]
    every = light_every if group(i) == 'light' else heavy_every if group(i) == 'heavy' else 0
    if every:
        for j in range(q_len):
            if j % every == every - 1: w[j] = rng() % vocab
    docs[d][p:p + q_len] = w
guess = [rng() % 100 < p_correct for _ in range(nq)]          # a toy model that guesses right 40 times in 100 ...
right = [i < leaked or g for i, g in enumerate(guess)]       # ... and has memorised every leaked question
whole = sum(right) / nq
clean_true = sum(right[leaked:]) / (nq - leaked)
print(f"{ndocs:,} documents of {doc_len} words, {nq} questions of {q_len} words, {leaked} of them planted in the documents")
for n in ns:
    index = {}
    for d, doc in enumerate(docs):
        for p in range(len(doc) - n + 1): index.setdefault(tuple(doc[p:p + n]), set()).add(d)
    raw, capped = [], []
    for q in qs:
        hits = [index.get(tuple(q[p:p + n])) for p in range(q_len - n + 1)]
        raw.append(any(h is not None for h in hits)); capped.append(any(h is not None and len(h) <= cap for h in hits))
    cnt = lambda flags, g: sum(1 for i, f in enumerate(flags) if f and group(i) == g)
    c = {g: cnt(raw, g) for g in groups}; cc = {g: cnt(capped, g) for g in groups}
    print(f"n={n}: caught exact {c['exact']}/10, light {c['light']}/10, heavy {c['heavy']}/10; clean flagged {c['stem'] + c['plain']} of 70, after the cap {cc['stem'] + cc['plain']}")
    kept = [r for r, f in zip(right, capped) if not f]
    rest = sum(kept) / len(kept)
    print(f"n={n}: {sum(capped)} flagged, score on the rest {rest * 100:.1f}%, estimated gain {(whole - rest) * 100:.1f} points")
print(f"score on all questions {whole * 100:.1f}%, on the {nq - leaked} never planted {clean_true * 100:.1f}%, true gain {(whole - clean_true) * 100:.1f} points")
