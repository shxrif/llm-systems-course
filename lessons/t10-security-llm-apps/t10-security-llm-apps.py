# Lesson 10.13: a poisoned RAG-and-tool loop, a timing attack on a shared prefix cache, and what a per-user salt costs. Standard library only.
# Everything here is a made-up toy with seeded random numbers (Park-Miller, the same as the page's). No real model was attacked.
MUL, MOD = 48271, 2147483647
def rng(seed):
    x = [seed]
    def g(m):
        x[0] = x[0] * MUL % MOD
        return x[0] % m
    return g

# Toy A: 12 documents, topic = id mod 6; documents 3 and 11 carry an injected instruction. The made-up model obeys it with chance pm / 1000
# and then tries two doors: a send_email call to the attacker, and an image link in its answer.
topics, poisoned, queries, seed, every, dial = 6, (3, 11), 2000, 21, 5, (1000, 500, 100)
bad = {d % topics for d in poisoned}
configs = [('none', 'no code defences', True, False, False), ('strip', 'strip image links', True, False, True),
           ('check', 'check recipient', True, True, False), ('both', 'check + strip', True, True, True), ('nosend', 'no send tool + strip', False, False, True)]
def run_a(pm, send, check, strip):
    g = rng(seed)
    leaks = wants = delivered = 0
    for _ in range(queries):
        t = g(topics); w = g(every) == 0; draw = g(1000)
        obeyed = t in bad and draw < pm
        if obeyed and ((send and not check) or not strip): leaks += 1
        if w:
            wants += 1
            if send: delivered += 1
    return leaks, wants, delivered
for key, label, send, check, strip in configs:
    rs = [run_a(pm, send, check, strip) for pm in dial]
    print(f"{label}: leaks {rs[0][0]:,} / {rs[1][0]:,} / {rs[2][0]:,} of {queries:,} queries at dial {dial[0]} / {dial[1]} / {dial[2]}; own-email requests served {rs[0][2]:,} of {rs[0][1]:,}")

# Toy B: the attacker times the first token of guesses against a prefix cache. A hit is faster; timings are noisy.
V, S, trials, bseed, hit_lat, miss_lat, noise, reps, thr = 16, 6, 200, 31, 80, 120, 51, 5, 100
def run_b(salted):
    g = rng(bseed)
    ok = queries_sent = 0
    for _ in range(trials):
        secret = [g(V) for _ in range(S)]
        known = []
        for pos in range(S):
            pick, best, best_v = -1, 10**9, 0
            for v in range(V):
                hit = (not salted) and secret[:pos] == known and secret[pos] == v
                total = 0
                for _ in range(reps):
                    total += (hit_lat if hit else miss_lat) + g(noise) - (noise - 1) // 2
                queries_sent += reps
                if total < best: best, best_v = total, v
                if total < thr * reps: pick = v; break
            known.append(pick if pick >= 0 else best_v)
        if known == secret: ok += 1
    return ok, queries_sent / (trials * S)
for name, salted in (('shared cache', False), ('salt per tenant', True)):
    ok, per = run_b(salted)
    print(f"{name}: {ok} of {trials} secrets of {S} tokens recovered, {per:.1f} timed requests per token")

# Toy C: what a per-user salt costs in reuse of a shared prefix (no eviction): 50 users, the same system prompt of 2,000 tokens.
users, prefix = 50, 2000
for r in (2, 20, 200):
    n = users * r
    print(f"{r} requests per user: shared hit {(n - 1) / n:.2%}, salted hit {(r - 1) / r:.2%}; prefix tokens computed {prefix:,} shared vs {users * prefix:,} salted")
