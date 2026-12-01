# Drafting without a second model (lesson 5.27). Standard library only.
K = 5


def propose(tokens, k=K, n_min=1, n_max=3):   # the toy texts are short, so keys of 1 to 3 words; vLLM defaults to exactly 5
    """vLLM v0.34.0's n-gram rule: the longest key wins, then the latest earlier match; no match fills with the last token."""
    best = None
    for n in range(n_min, n_max + 1):
        if n > len(tokens) - 1:
            break
        key = tokens[-n:]
        for pos in range(0, len(tokens) - n):
            if tokens[pos:pos + n] == key and (best is None or n > best[0] or (n == best[0] and pos > best[1])):
                best = (n, pos)
    if best is None:
        return [tokens[-1]] * k
    start = best[0] + best[1]
    return [tokens[start + i] if start + i < len(tokens) else tokens[-1] for i in range(k)]


def lookup_run(prompt, answer, k=K):
    """The model writes `answer`; each round keeps the matching guesses and adds one word of its own."""
    hist, i, rounds = list(prompt), 0, 0
    while i < len(answer):
        draft = propose(hist, k)
        n = 0
        while n < k and i + n < len(answer) and draft[n] == answer[i + n]:
            n += 1
        add = min(n + 1, len(answer) - i)
        hist += answer[i:i + add]
        i += add
        rounds += 1
    return rounds, len(answer) / rounds


print("draft:", " ".join(propose("the cat sat on the mat . the cat sat on the".split())))
texts = {
    "Code edit": ("Rename total to sum in this function : def add ( a , b ) : total = a + b print ( total ) return total",
                  "def add ( a , b ) : sum = a + b print ( sum ) return sum"),
    "Summary with quotes": ("Summarise : the board said the new plant will open in May and will employ four hundred people in the first year",
                            "The board said the new plant will open in May and will employ four hundred people ."),
    "Fresh prose": ("Write one sentence about the sea at night .",
                    "Dark water folds over itself while distant lights tremble along the harbour wall ."),
}
for name, (prompt, answer) in texts.items():
    rounds, per = lookup_run(prompt.split(), answer.split())
    print(f"{name}: {rounds} rounds, {per:.2f} words per round")

# Medusa head size: d*d + d*V parameters per head; BF16 is 2 bytes each.
for model, d, V in [("Qwen3-8B", 4096, 151936), ("Vicuna-7B", 4096, 32000)]:   # Medusa used Vicuna v1.5
    per_head = d * d + d * V
    print(f"{model}: {per_head:,} parameters per head; 5 heads = {5 * per_head * 2 / 1e9:.2f} GB")

# Medusa's Table 1: speedup = acceleration rate / overhead
for model, rate, overhead in [("Vicuna-7B", 3.47, 1.22), ("Zephyr-7B", 3.14, 1.18), ("Vicuna-13B", 3.51, 1.23), ("Vicuna-33B", 3.01, 1.27)]:
    print(f"{model}: {rate} / {overhead} = {rate / overhead:.2f}")
