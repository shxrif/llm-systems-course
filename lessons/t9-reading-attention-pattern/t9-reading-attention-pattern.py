# Reading attention patterns (lesson 9.7): five small heads built by rule on a repeated prompt, the numbers that describe them,
# an average that hides a pattern, and a weight that does not equal a contribution. Standard library only.
# Nothing here ran on a model: the patterns are made by us, with random numbers from Park-Miller, the same as the page's.
import math

layers, heads, long_prompt = 36, 32, 1000           # Qwen3-8B config.json; the prompt length is our choice
print(f"patterns per prompt: {layers} layers x {heads} heads = {layers * heads:,}; weights per pattern at {long_prompt:,} tokens: {long_prompt * (long_prompt + 1) // 2:,}")

vocab, seed, period, peak, decay = "ABCDEFGHIJKL", 7, 4, 4, 0.8
x = seed
def nxt():
    global x
    x = x * 48271 % 2147483647
    return x
def draw(n):                                         # n distinct letters, without replacement
    pool, out = list(vocab), []
    for _ in range(n): out.append(pool.pop(nxt() % len(pool)))
    return out
def prompt(letters, n): return ["BOS"] + [letters[k % len(letters)] for k in range(n)]

def induction_target(tok, i):                        # the key after the latest earlier copy of token i (not BOS)
    for j in range(i - 1, 0, -1):
        if tok[j] == tok[i]: return j + 1
    return -1
def scores(kind, tok, i):
    sc = [0.0] * (i + 1)
    if kind == "previous" and i >= 1: sc[i - 1] = peak
    if kind == "first": sc[0] = peak
    if kind == "decay": sc = [-decay * (i - j) for j in range(i + 1)]
    if kind == "induction":
        t = induction_target(tok, i)
        if t >= 0: sc[t] = peak
    return sc
def softmax(a):
    m = max(a); e = [math.exp(v - m) for v in a]; t = sum(e)
    return [v / t for v in e]
def pattern(kind, tok):
    n = len(tok)
    return [softmax(scores(kind, tok, i)) + [0.0] * (n - 1 - i) for i in range(n)]
def bits(row): return -sum(p * math.log2(p) for p in row if p > 0)
def mean(a): return sum(a) / len(a)

tok = prompt(draw(period), 2 * period)
print("toy prompt: " + " ".join(tok))
rows = range(1, len(tok))
ind_rows = [i for i in rows if induction_target(tok, i) >= 0]
for h in ["previous", "first", "decay", "induction", "flat"]:
    A = pattern(h, tok)
    print(f"{h}: entropy {mean([bits(A[i]) for i in rows]):.2f} bits, max {mean([max(A[i]) for i in rows]):.2f}, self {mean([A[i][i] for i in rows]):.2f}, "
          f"previous {mean([A[i][i - 1] for i in rows]):.2f}, first {mean([A[i][0] for i in rows]):.2f}, "
          f"induction {mean([A[i][induction_target(tok, i)] for i in ind_rows]):.2f}")

# the same induction rule on three prompts whose repeats have different lengths
length, lasts = 10, []
for p in (3, 4, 5):
    t = prompt(draw(p), length)
    last = pattern("induction", t)[length]
    lasts.append(last)
    print(f"period {p}: last row peaks at column {last.index(max(last))} with {max(last):.2f}")
avg = [mean([l[j] for l in lasts]) for j in range(length + 1)]
print(f"average of the three: peak {max(avg):.2f}, entropy {bits(avg):.2f} bits (one prompt alone: {bits(lasts[0]):.2f} bits)")

# weight is not contribution: the first-token head's last row, with an assumed length for the first token's value
w0 = pattern("first", tok)[len(tok) - 1][0]
for r in (1, 0.1, 0.01):
    print(f"first-token value at {r} of the others: {w0:.0%} of the weight, about {w0 * r / (w0 * r + 1 - w0):.0%} of the weighted length")
