# What a token costs (lesson 2.2): the same sentence in six languages, bytes, a toy tokenizer trained on English only,
# and what the tokens cost on one H100 at our floor. Standard library only.
sentences = [
    ("English", "The weather is nice today, so we are going to the market.", 14),
    ("Spanish", "Hoy hace buen tiempo, así que vamos al mercado.", 12),
    ("Russian", "Сегодня хорошая погода, поэтому мы идём на рынок.", 17),
    ("Arabic", "الطقس جميل اليوم، لذلك سنذهب إلى السوق.", 12),
    ("Chinese", "今天天气很好，所以我们去市场。", 8),
    ("Hindi", "आज मौसम अच्छा है, इसलिए हम बाज़ार जा रहे हैं।", 45),
]                                   # the last number: Qwen3-8B tokens, counted with its real vocab.json and merges.txt (outside this cell)
corpus = "the weather is nice today and the market is open every day so we are going to the market to buy some fresh bread and some fruit the people at the market are kind and the weather is nice"
merges_wanted = 30
plain_ms = 4.927449485373135        # our floor for one decode step of one chat (lesson 5.12's model)
cache_bytes = 147456                # cache bytes one token adds: K and V, 36 layers, 8 heads, 128 wide, 2 bytes each

def split(text):                    # a space belongs to the word after it
    return [w if i == 0 else " " + w for i, w in enumerate(text.split(" "))]

def merge_pair(p, a, b, new):
    q, i = [], 0
    while i < len(p):
        if i < len(p) - 1 and p[i] == a and p[i + 1] == b:
            q.append(new); i += 2
        else:
            q.append(p[i]); i += 1
    return q

freq = {}
for w in split(corpus):
    freq[w] = freq.get(w, 0) + 1
words = [(n, list(w.encode("utf-8"))) for w, n in freq.items()]
merges = []
for m in range(merges_wanted):
    pairs = {}
    for n, p in words:
        for i in range(len(p) - 1):
            pairs[(p[i], p[i + 1])] = pairs.get((p[i], p[i + 1]), 0) + n
    cands = [(-n, a, b) for (a, b), n in pairs.items() if n >= 2]
    if not cands:
        break
    _, a, b = min(cands)            # most frequent pair; ties go to the smaller byte numbers
    merges.append((a, b))
    words = [(n, merge_pair(p, a, b, 255 + len(merges))) for n, p in words]

def toy_count(text):
    total = 0
    for w in split(text):
        p = list(w.encode("utf-8"))
        for m, (a, b) in enumerate(merges):
            p = merge_pair(p, a, b, 256 + m)
        total += len(p)
    return total

print(f"toy tokenizer trained on English only: {len(merges)} merges")
for name, text, qwen in sentences:
    print(f"{name}: {len(text)} chars, {len(text.encode('utf-8'))} bytes, {qwen} Qwen3 tokens, {toy_count(text)} toy tokens")
for name, text, qwen in sentences:
    print(f"{name}: {qwen} tokens x {plain_ms:.2f} ms = {qwen * plain_ms:.0f} ms, {qwen * cache_bytes / 1e6:.2f} MB of cache")
