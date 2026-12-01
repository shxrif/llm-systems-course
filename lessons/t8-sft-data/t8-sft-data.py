# SFT data (lesson 8.4): a made-up pool of 5,000 SFT examples, cleaned (copies, rules, grader score) and then mixed by topic with a temperature.
# Standard library only. Every number is made up (nothing here is measured on real data or a GPU); it shows how the steps work.
POOL, BUDGET = 5000, 100
TOPICS = ["cooking", "code", "science", "travel", "writing", "math"]
TOPIC_WEIGHT = [34, 24, 18, 12, 8, 4]
SCORE_RANGE = [(10, 25), (30, 16), (42, 9)]
THRESHOLDS = [30, 40, 45]
KEEP = 45

x = 7
def nxt():
    global x
    x = x * 48271 % 2147483647
    return x

pool = []
for i in range(POOL):
    rt, rq, rd, rp, rc, rf, rs, rm, rms = nxt() % 100, nxt() % 100, nxt() % 100, nxt(), nxt() % 5000, nxt() % 100, nxt(), nxt() % 100, nxt()
    if rd < 15 and i > 0:
        e = dict(pool[rp % i])
        e["id"] = i
        pool.append(e)
        continue
    cum = 0
    t = 0
    while t < len(TOPIC_WEIGHT):
        cum += TOPIC_WEIGHT[t]
        if rt < cum:
            break
        t += 1
    q = 0 if rq < 35 else 1 if rq < 75 else 2
    sc = SCORE_RANGE[q][0] + rs % SCORE_RANGE[q][1]
    if rm < 8:
        sc = 10 + rms % 41
    pool.append({"id": i, "key": i, "t": t, "q": q, "chars": 100 + rc, "fp": rf < 12, "sc": sc})

def good(a):
    return sum(1 for e in a if e["q"] == 2)

seen = set()
deduped = []
for e in pool:
    if e["key"] not in seen:
        seen.add(e["key"])
        deduped.append(e)
ruled = [e for e in deduped if 300 <= e["chars"] <= 4096 and not e["fp"]]
for label, a in (("pool", pool), ("after dedup", deduped), ("after rules", ruled)):
    print(f"{label}: {len(a)} examples, {good(a)} good, {100 * good(a) / len(a):.1f}% good")

for th in THRESHOLDS:
    k = [e for e in ruled if e["sc"] >= th]
    print(f"cut {th / 10:.1f}: kept {len(k)}, {good(k)} good, precision {100 * good(k) / len(k):.1f}%, recall {100 * good(k) / good(ruled):.1f}%")

kept = [e for e in ruled if e["sc"] >= KEEP]
counts = [sum(1 for e in kept if e["t"] == t) for t in range(len(TOPICS))]
print("kept per topic: " + ", ".join(f"{n} {name}" for n, name in zip(counts, TOPICS)))

def icbrt(m):
    r = 0
    while (r + 1) ** 3 <= m:
        r += 1
    return r

def allocate(counts, budget, tau):
    w = [n if tau == 1 else icbrt(n * 1000000) for n in counts]
    total = sum(w)
    out = [budget * v // total for v in w]
    rem = [budget * v % total for v in w]
    order = sorted(range(len(w)), key=lambda i: (-rem[i], i))
    for k in range(budget - sum(out)):
        out[order[k]] += 1
    return out

for tau in (1, 3):
    alloc = allocate(counts, BUDGET, tau)
    chosen = []
    for t, n in enumerate(alloc):
        chosen += sorted([e for e in kept if e["t"] == t], key=lambda e: (-e["sc"], e["id"]))[:n]
    print(f"T={tau}: " + ", ".join(f"{n} {name}" for n, name in zip(alloc, TOPICS)) + f"; {len(chosen)} chosen, {100 * good(chosen) / len(chosen):.1f}% good")

first = pool[:BUDGET]
print(f"first {BUDGET} of the raw pool: {good(first)} good, {100 * good(first) / len(first):.1f}% good")
