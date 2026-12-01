# Speculative sampling (lesson 5.25): the keep-or-redraw rule of Leviathan et al. and Chen et al. Standard library only.
# A drafter proposes a word from q; keep it with chance min(1, p/q); otherwise draw from the leftover norm(max(0, p - q)).
# The counts come out as the big model's p. The probabilities are made up. Random numbers come from Park and Miller's
# generator, so the counts are the same as the lesson's JavaScript.
WORDS = ["blue", "clear", "grey", "green"]   # the next word after "The sky is"
P = [0.45, 0.30, 0.20, 0.05]                 # the big model
Q = [0.25, 0.50, 0.10, 0.15]                 # the drafter


def accept(p, q, i):
    return 0 if q[i] == 0 else min(1, p[i] / q[i])


def residual(p, q):
    r = [max(0, pi - qi) for pi, qi in zip(p, q)]
    z = sum(r)
    return [x / z for x in r] if z > 0 else r


def sample_many(p, q, n=100000, seed=11):
    s = seed

    def u():
        nonlocal s
        s = s * 48271 % 2147483647
        return s / 2147483647

    def pick(dist):
        x, c = u(), 0
        for i, d in enumerate(dist):
            c += d
            if x < c:
                return i
        return len(dist) - 1

    counts, r, kept = [0] * len(p), residual(p, q), 0
    for _ in range(n):
        g = pick(q)                  # the drafter's guess
        if u() < accept(p, q, g):    # keep it with chance min(1, p/q)
            counts[g] += 1
            kept += 1
        else:                        # or redraw from the leftover
            counts[pick(r)] += 1
    return counts, kept / n


beta = sum(min(a, b) for a, b in zip(P, Q))
print(f"kept on average: {100 * beta:.1f}%")
print("leftover:", ", ".join(f"{w} {100 * x:.1f}%" for w, x in zip(WORDS, residual(P, Q))))
counts, kept = sample_many(P, Q)
print("drawn:", ", ".join(f"{w} {100 * c / 100000:.1f}%" for w, c in zip(WORDS, counts)), f"(kept {100 * kept:.1f}%)")
print("p:    ", ", ".join(f"{w} {100 * x:.1f}%" for w, x in zip(WORDS, P)))

top = Q.index(max(Q))                        # vLLM's default drafter: propose only its top word (q one-hot)
hot = [1 if i == top else 0 for i in range(len(Q))]
counts, kept = sample_many(P, hot, seed=23)
print("top-word drafter:", ", ".join(f"{w} {100 * c / 100000:.1f}%" for w, c in zip(WORDS, counts)), f"(kept {100 * kept:.1f}%)")

# Greedy: keep guesses while they match the big model's top word; then take its word.
draft = ["Paris", ".", "It", "has", "a"]
target = ["Paris", ".", "It", "is", "known", "for"]   # the big model's top word at each place, and one more
n = 0
while n < len(draft) and draft[n] == target[n]:
    n += 1
print(f"greedy: {n} guesses kept; this round writes {draft[:n] + [target[n]]}")
