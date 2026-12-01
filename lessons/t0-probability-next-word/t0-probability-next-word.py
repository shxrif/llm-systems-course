# Chance, conditional chance, the chain rule and expected value on a toy of eight made-up sentences (lesson 0.4a).
# Standard library only. The sentences are ours, not model output. Random numbers are Park-Miller, the same as the page's.
corpus = ["the cat sat down", "the cat sat still", "the cat ran home", "the dog sat down",
          "the dog ran home", "the dog ran away", "a cat sat down", "a dog ran home"]
sents = [c.split() for c in corpus]
fourth = ["down", "home", "still", "away"]
seed, big_n, mid_n, small_n = 7, 10000, 100, 8
step_chance, reply_len = 0.9, 20

def nxt(ctx):                                  # how often each word follows the whole context
    m = {}
    for s in sents:
        if s[:len(ctx)] == ctx and len(s) > len(ctx):
            m[s[len(ctx)]] = m.get(s[len(ctx)], 0) + 1
    total = sum(m.values())
    return total, sorted(m.items(), key=lambda kv: (-kv[1], kv[0]))

def draws(items, n):
    x, out = seed, []
    for _ in range(n):
        x = x * 48271 % 2147483647
        u = x / 2147483647; acc = 0.0; pick = len(items) - 1
        for j, v in enumerate(items):
            acc += v
            if u < acc: pick = j; break
        out.append(pick)
    return out

f3 = lambda v: f"{v:.3f}"
words = [w for s in sents for w in s]
print(f"sentences {len(sents)}, word slots {len(words)}, different words {len(set(words))}")
print(f'chance of "sat" anywhere: {words.count("sat")} of {len(words)} = {f3(words.count("sat") / len(words))}')
for name, ctx in [("(start)", []), ("the cat", ["the", "cat"]), ("the dog", ["the", "dog"]), ("the cat sat", ["the", "cat", "sat"])]:
    total, rows = nxt(ctx)
    print(f'after "{name}": ' + " ".join(f"{w} {c}/{total}={f3(c / total)}" for w, c in rows))
sent = "the cat sat down".split()
parts, prod = [], 1.0
for i, w in enumerate(sent):
    total, rows = nxt(sent[:i]); c = dict(rows).get(w, 0)
    parts.append(f"{c}/{total}"); prod *= c / total
print(f'chain for "{" ".join(sent)}": {" x ".join(parts)} = {f3(prod)}')
hit = sum(1 for s in sents if s == sent)
print(f"direct count: {hit} of {len(sents)} = {f3(hit / len(sents))}")
fp = [sum(1 for s in sents if s[3] == w) / len(sents) for w in fourth]
ln = [len(w) for w in fourth]
print("fourth word chances: " + " ".join(f"{w} {f3(p)}" for w, p in zip(fourth, fp)))
print(f"expected length of the fourth word: {f3(sum(p * l for p, l in zip(fp, ln)))}")
pick = draws(fp, big_n)
avg = lambda n: sum(ln[i] for i in pick[:n]) / n
print(f"average length over {small_n} draws: {f3(avg(small_n))}")
print(f"average length over {mid_n} draws: {f3(avg(mid_n))}")
print(f"average length over {big_n} draws: {f3(avg(big_n))}")
print(f"{big_n} draws: " + " ".join(f"{w} {pick.count(i)}" for i, w in enumerate(fourth)))
cs = sum(1 for s in sents if s[1] == "cat") / len(sents); st = sum(1 for s in sents if s[2] == "sat") / len(sents)
both = sum(1 for s in sents if s[1] == "cat" and s[2] == "sat")
print(f"cat second {f3(cs)}, sat third {f3(st)}, product {f3(cs * st)}, really both {both} of {len(sents)} = {f3(both / len(sents))}")
print(f"{reply_len} steps at {step_chance:.1f} each: {f3(step_chance ** reply_len)}")
