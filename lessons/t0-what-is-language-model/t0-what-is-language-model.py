# What is a language model? (lesson 0.0b): the simplest one, a table of "which word comes after which". Standard library only.
import math
CORPUS = "the cat sat on the mat . the dog sat on the rug . the cat saw the dog . the dog saw the cat . the dog sat on the mat ."

# --- the model: ten lines ---
words = CORPUS.split()
table = {}
for a, b in zip(words, words[1:]):
    table.setdefault(a, {})
    table[a][b] = table[a].get(b, 0) + 1
def chances(w):
    total = sum(table[w].values())
    return {b: n / total for b, n in table[w].items()}
def best(w):
    return max(chances(w), key=chances(w).get)
# --- end of the model ---

vocab = list(dict.fromkeys(words))
print(f"words: {len(words)}, different words: {len(vocab)}")
for b, n in table["the"].items():
    print(f"the -> {b}: {n}/{sum(table['the'].values())} = {chances('the')[b]:.2f}")
for w in ("the", "sat", "on"):
    print(f"best after {w}: {best(w)}")

x = 7                                             # Park-Miller random numbers, the same as the page's
def draw():
    global x
    x = x * 48271 % 2147483647
    return x / 2147483647
def pick(w):
    u, run = draw(), 0.0
    for b, p in chances(w).items():
        run += p
        if u < run:
            return b
    return b
out = ["the"]
for _ in range(11):
    out.append(pick(out[-1]))
print("made up (seed 7): " + " ".join(out))

def chance_of(sentence):
    s, p = sentence.split(), 1.0
    for a, b in zip(s, s[1:]):
        p *= chances(a).get(b, 0.0) if a in table else 0.0
    return p
for t in ("the dog saw the cat .", "the mat saw the dog ."):
    print(f"chance of '{t}': {chance_of(t):.4f}")
tot = sum(table["mat"].values())
print(f"mat -> saw: counted {table['mat'].get('saw', 0)}/{tot}, add one to every count {(table['mat'].get('saw', 0) + 1)}/{tot + len(vocab)} = {(table['mat'].get('saw', 0) + 1) / (tot + len(vocab)):.2f}")
print(f"mat -> .: counted {table['mat']['.']}/{tot} = {table['mat']['.'] / tot:.2f}, add one to every count {table['mat']['.'] + 1}/{tot + len(vocab)} = {(table['mat']['.'] + 1) / (tot + len(vocab)):.2f}")

for n in (1, 2, 3):
    nxt = {}
    for i in range(len(words) - n):
        nxt.setdefault(tuple(words[i:i + n]), set()).add(words[i + n])
    one = sum(1 for v in nxt.values() if len(v) == 1)
    print(f"context of {n} words: {len(nxt)} seen, {one} with one next word, {len(vocab) ** n:,} possible")

V, C = 151936, 40960                              # vocab_size and max_position_embeddings in Qwen3-8B's config.json
print(f"Qwen3-8B: one-word table {V:,} x {V:,} = {V * V:,} entries; two-word table {V ** 3:,} entries")
print(f"Qwen3-8B: contexts of {C:,} tokens: a number with {math.floor(C * math.log10(V)) + 1:,} digits")
