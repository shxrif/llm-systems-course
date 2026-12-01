# What the sampler does (lesson 5.5): three requests in one batch, each with its own settings, on a toy vocabulary of 8 words.
# Then a toy beam search. Standard library only. The scores are made up; the stage order is vLLM's.
import math
words = ['the', 'a', 'cat', 'dog', 'sat', 'ran', 'on', 'zebra']
logits = [3.0, 2.6, 2.2, 1.8, 0.9, 0.5, 0.0, -1.0]
prompt, counts = ['dog'], {'the': 2, 'cat': 1}                       # what the chat has said so far
V = 151936                                                           # Qwen3-8B config.json
print(f"one row: {V:,} x 4 bytes = {V * 4:,} bytes in FP32")
NEG = float('-inf')
def softmax(l):
    m = max(l); e = [0.0 if x == NEG else math.exp(x - m) for x in l]; z = sum(e)
    return [x / z for x in e]
def log_softmax(l):
    m = max(l); z = sum(0.0 if x == NEG else math.exp(x - m) for x in l)
    return [NEG if x == NEG else x - m - math.log(z) for x in l]
reqs = [  # id, label, temperature, top_k, top_p, min_p, repetition, frequency, presence
    ('A', 'greedy', 0, 0, 1, 0, 1, 0, 0),
    ('B', 'chat', 0.8, 0, 0.9, 0, 1, 0.5, 0.5),
    ('C', 'tight', 1, 3, 1, 0.2, 1, 0, 0),
]
def run(t, k, p, mp, rep, freq, pres):
    l = []
    for w, x in zip(words, logits):                                   # 1. penalties
        c = counts.get(w, 0)
        if rep != 1 and (w in prompt or c > 0): x *= 1 / rep if x > 0 else rep
        l.append(x - freq * c - pres * (1 if c > 0 else 0))
    if t == 0:                                                        # greedy: the highest score, nothing else matters
        top = max(l)
        return [1.0 if x == top else 0.0 for x in l], log_softmax(l)
    if t != 1: l = [x / t for x in l]                                 # 2. temperature
    if mp: thr = max(l) + math.log(mp); l = [NEG if x < thr else x for x in l]   # 3. min_p
    if k: kth = sorted(l, reverse=True)[k - 1]; l = [NEG if x < kth else x for x in l]   # 4. top_k
    if p < 1:                                                         # 5. top_p: drop the low tail while it adds up to 1 - p or less
        order = sorted(range(len(l)), key=lambda i: l[i]); pr = softmax([l[i] for i in order]); cum = 0.0
        for j, i in enumerate(order):
            cum += pr[j]
            if cum <= 1 - p and j < len(order) - 1: l[i] = NEG
    return softmax(l), log_softmax(l)
def draw(probs, n=20000, x=7):                                        # Park-Miller random numbers, the same as the page's
    counts_ = [0] * len(probs)
    for _ in range(n):
        x = x * 48271 % 2147483647; u = x / 2147483647; c = 0.0; pick = len(probs) - 1
        for i, q in enumerate(probs):
            c += q
            if u < c: pick = i; break
        counts_[pick] += 1
    return counts_
for rid, label, *a in reqs:
    probs, lp = run(*a)
    kept = [i for i, q in enumerate(probs) if q > 0]
    print(f"request {rid} ({label}): {len(kept)} of {len(words)} words left: " + ', '.join(f"{words[i]} {probs[i]:.3f}" for i in kept))
    if rid != 'A':
        c = draw(probs)
        print(f"request {rid}: 20,000 draws: " + ', '.join(f"{words[i]} {c[i]:,}" for i in kept))
    top = max(range(len(probs)), key=lambda i: probs[i])
    raw = log_softmax(logits)[top]
    print(f"request {rid}, word {words[top]}: raw logprob {raw:.3f}, processed logprob {lp[top]:.3f}")

# Beam search on a toy tree: chances for the first word, then for the second word after each first word.
first = {'the': 0.5, 'a': 0.4, 'one': 0.1}
second = {'the': {'cat': 0.4, 'dog': 0.3, 'sat': 0.3}, 'a': {'cat': 0.9, 'dog': 0.05, 'sat': 0.05}, 'one': {'cat': 0.34, 'dog': 0.33, 'sat': 0.33}}
g1 = max(first, key=first.get); g2 = max(second[g1], key=second[g1].get)
width = 2
live = sorted(first.items(), key=lambda kv: -kv[1])[:width]
cands = sorted(((math.log(p) + math.log(q), f"{w} {v}") for w, p in live for v, q in second[w].items()), reverse=True)
best = cands[0]
print(f"greedy: {g1} {g2} {first[g1] * second[g1][g2]:.2f}; beam search of width {width}: {best[1]} {math.exp(best[0]):.2f}")
