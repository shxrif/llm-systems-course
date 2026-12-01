# Quality filters and rephrased data (lesson 2.18a): a linear quality score fitted to noisy labels on a seeded toy corpus,
# plus the cost arithmetic from the papers' own numbers. Standard library only.
def rng(seed):                                   # Park-Miller random numbers, the same as the page's
    x = seed
    while True:
        x = x * 48271 % 2147483647
        yield x

seed, label_seed, topics, p_good = 5, 9, 6, [45, 35, 15, 10, 6, 4]
n_docs, pool, sample, min_len, max_len, noise, vocab = 6000, 1200, 300, 40, 80, 8, 2600
common, topic_words, markers, junk = 1000, 200, 200, 200
keep = [50, 20, 10, 5]
nxt = rng(seed).__next__
mark0 = common + topics * topic_words
junk0 = mark0 + markers
docs = []                                        # (topic, good, words)
for _ in range(n_docs):
    topic = nxt() % topics
    good = nxt() % 100 < p_good[topic]
    ln = min_len + nxt() % (max_len - min_len + 1)
    w = []
    for _ in range(ln):
        r = nxt() % 100
        if good:
            if r < 22: x = mark0 + nxt() % markers
            elif r < 42: x = common + topic * topic_words + nxt() % topic_words
            else: x = nxt() % common
        elif r < 2: x = mark0 + nxt() % markers
        elif r < 8: x = junk0 + nxt() % junk
        elif r < 38: x = common + topic * topic_words + nxt() % topic_words
        else: x = nxt() % common
        w.append(x)
    docs.append((topic, good, w))

ln_ = rng(label_seed).__next__                   # the "big model" labels the first documents and is wrong now and then
lab = [(not d[1]) if ln_() % 100 < noise else d[1] for d in docs[:pool]]
g, b, G, B, wrong = [0] * vocab, [0] * vocab, 0, 0, 0
for i in range(sample):
    wrong += lab[i] != docs[i][1]
    t = g if lab[i] else b
    for x in docs[i][2]: t[x] += 1
    if lab[i]: G += len(docs[i][2])
    else: B += len(docs[i][2])
wt = [(g[x] + 1) / (G + vocab) - (b[x] + 1) / (B + vocab) for x in range(vocab)]   # how much likelier a word is in good text
ev = list(range(pool, n_docs))
def score(i):
    s = 0
    for x in docs[i][2]: s += wt[x]
    return s / len(docs[i][2])
sc = [score(i) for i in ev]
order = sorted(range(len(ev)), key=lambda j: (-sc[j], j))
n_good = sum(docs[i][1] for i in ev)
g45 = sum(docs[i][1] and docs[i][0] >= topics - 2 for i in ev)
total_words = sum(len(docs[i][2]) for i in ev)
print(f"{len(ev)} held-out documents, {n_good} good, {g45} of them in the last two topics; {total_words} words")
print(f"labelled sample: {sample} documents, {wrong} labels wrong (annotator noise {noise}%)")
for p in keep:
    k = len(ev) * p // 100
    gk = g45k = skew = words = 0
    for j in order[:k]:
        d = docs[ev[j]]; words += len(d[2])
        if d[1]:
            gk += 1
            if d[0] >= topics - 2: g45k += 1
        if d[0] < 2: skew += 1
    print(f"keep top {p}%: {k} documents, {words} words, precision {gk / k:.3f}, recall {gk / n_good:.3f}, recall in last two topics {g45k / g45:.3f}, share from first two topics {skew / k:.3f}, passes {total_words / words:.2f}")

cls = 15 * 10 ** 12 / 6000                       # FineWeb-Edu: 15 trillion tokens scored in 6,000 H100 hours
gen = 3 * 10 ** 6                                # WRAP: tokens written per A100 hour with Mistral-7B
print(f"scorer reads {cls / 1e9:.1f} billion tokens per H100 hour; rewriter writes {gen / 1e6:.0f} million tokens per A100 hour; ratio {cls / gen:.0f}x")
print(f"WRAP rewrites of 85 billion tokens: {85 * 10 ** 9 / gen:,.0f} GPU hours by our arithmetic, about 25,000 in the paper")
train_h = 300 * 10 ** 9 / (0.5 * 10 ** 6) / 3600 * 64
print(f"WRAP training run, 300 billion tokens at 0.5 million tokens per second on 64 GPUs: {train_h:,.0f} GPU hours by our arithmetic ({train_h / 24:.1f} GPU days), about 6,000 hours (256 days) in the paper")
print(f"rewriting 15 trillion tokens at that rate: {15 * 10 ** 12 / gen:,.0f} GPU hours")
for name, u in (("FineWeb-Edu", 0.2), ("DCLM", 1.0), ("Nemotron-CC", 4.4)):
    print(f"{name}: {u} trillion unique tokens, {15 / u:.1f} passes to read 15 trillion")
