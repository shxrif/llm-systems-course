# Cross-entropy, perplexity and KL (lesson 0.6): a four-word toy guess, the loss from logits, and Qwen3-8B's even-guess loss. Standard library only.
import math
words = ['cat', 'dog', 'fish', 'bird']
p = [0.5, 0.25, 0.125, 0.125]                       # what really happens after "My favourite pet is a" (made up, ours)
guesses = {'even guess': [0.25, 0.25, 0.25, 0.25], 'sensible guess': [0.4, 0.3, 0.2, 0.1], 'sure and wrong': [0.01, 0.01, 0.01, 0.97]}
def surprise(x): return -math.log2(x)
def cross(a, b): return sum(x * surprise(y) for x, y in zip(a, b))
def kl(a, b): return sum(x * math.log2(x / y) for x, y in zip(a, b) if x > 0)

for x in (0.5, 0.25, 0.125, 0.01):
    print(f"surprise at p = {x}: {surprise(x):.2f} bits")
h = cross(p, p)
print(f"truth: entropy {h:.3f} bits, perplexity {2 ** h:.2f}")
for name, q in guesses.items():
    ce = cross(p, q)
    print(f"{name}: cross-entropy {ce:.3f} bits, KL {kl(p, q):.3f} bits, perplexity {2 ** ce:.2f}")
for name in ('sensible guess', 'sure and wrong'):
    q = guesses[name]
    print(f"{name}: KL(p||q) {kl(p, q):.3f}, KL(q||p) {kl(q, p):.3f}")

logits = [2, 1, 0, -1]                              # scores a model could output for the four words
lse = math.log(sum(math.exp(z) for z in logits))    # log-sum-exp, in nats
loss = lse - logits[0]                              # the true word is "cat"
print(f"logits {logits}: loss for the true word {loss:.3f} nats = {loss / math.log(2):.3f} bits")

V = 151936                                          # vocab_size in Qwen3-8B's config.json
print(f"even guess over {V:,} tokens: loss {math.log(V):.3f} nats = {math.log2(V):.3f} bits, perplexity {V:,}")
for n in (4, 12):
    print(f"12 bits over {n} tokens: perplexity {2 ** (12 / n):.2f} per token")

x, n = 7, 100000                                    # Park-Miller random numbers, the same as the page's
cum, c = [], 0.0
for v in p:
    c += v; cum.append(c)
tot = {k: 0.0 for k in guesses}
for _ in range(n):
    x = x * 48271 % 2147483647
    u = x / 2147483647
    w = next((i for i, v in enumerate(cum) if u < v), len(p) - 1)
    for k, q in guesses.items(): tot[k] += surprise(q[w])
for k, q in guesses.items():
    print(f"average surprise over {n:,} draws, {k}: {tot[k] / n:.3f} bits (formula {cross(p, q):.3f})")
