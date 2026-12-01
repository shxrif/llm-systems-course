# Serving agents (lesson 5.16a): how much of an agent's prompt is repeated history, a four-program scheduling toy,
# and a small cache pool that a tool pause can empty. Standard library only. Every size is an example, not a measurement.
sys_, task, act, res, calls = 2000, 300, 100, 800, 10            # tokens: system prompt + tools, the task, a tool call, a tool result; model calls
prompts = [sys_ + task + c * (act + res) for c in range(calls)]
fresh = [p if c == 0 else res for c, p in enumerate(prompts)]
print(f"{calls} calls: prompts add up to {sum(prompts):,} tokens, new tokens {sum(fresh):,}, {sum(prompts) / sum(fresh):.2f}x")

# Four programs, calls in decode steps each, two lanes, one decode step per tick.
PROGRAMS = {"A": [4, 3, 1, 1], "B": [3, 3, 4], "C": [1, 2], "D": [4]}
LANES, QUANTUM = 2, 2
def programs(policy):
    st = {p: dict(i=0, left=v[0], arrive=0, served=0, done=None, running=False, level=0, q=0, seq=n) for n, (p, v) in enumerate(PROGRAMS.items())}
    t = wait = 0
    while any(s["done"] is None for s in st.values()):
        ready = [(p, s) for p, s in st.items() if s["done"] is None]
        if policy == "fcfs":
            order = [x for x in ready if x[1]["running"]] + sorted([x for x in ready if not x[1]["running"]], key=lambda x: (x[1]["arrive"], x[1]["seq"]))
        elif policy == "mlfq":
            order = sorted(ready, key=lambda x: (x[1]["level"], x[1]["arrive"], x[1]["seq"]))
        else:
            order = sorted(ready, key=lambda x: (x[1]["served"], x[1]["seq"]))
        chosen = {p for p, _ in order[:LANES]}
        for p, s in ready:
            if p in chosen:
                s["running"] = True; s["left"] -= 1; s["served"] += 1; s["q"] += 1
            else:
                s["running"] = False; wait += 1
        t += 1
        for p, s in ready:
            if p not in chosen: continue
            if s["left"] == 0:
                s["i"] += 1
                if s["i"] >= len(PROGRAMS[p]): s["done"] = t
                else: s["left"] = PROGRAMS[p][s["i"]]; s["arrive"] = t; s["running"] = False; s["level"] = 0; s["q"] = 0
            elif policy == "mlfq" and s["q"] >= QUANTUM * (s["level"] + 1):
                s["level"] += 1; s["q"] = 0
    return wait, {p: s["done"] for p, s in st.items()}
for policy in ("fcfs", "mlfq", "plas"):
    wait, done = programs(policy)
    print(f"{policy}: finish " + ", ".join(f"{p} {d}" for p, d in done.items()) + f"; calls waited {wait} steps in total; mean finish {sum(done.values()) / len(done):.2f}")

# A small block pool. Agents pause between calls (a tool runs) while one-shot chats arrive and need room.
# lru: evict the least recently used block (the tail of a prompt first). protect: blocks of open sessions go last.
AGENTS, POOL, CHAT_BLOCKS, CHAT_PER_MILLE, BLOCK = 8, 1000, 16, 250, 64
def pool(policy, pause):
    x = 7
    def rnd():
        nonlocal x
        x = x * 48271 % 2147483647
        return x
    blocks_at = lambda c: -(-(sys_ + task + c * (act + res)) // BLOCK)
    key = lambda sid, idx: sid * 100000 + idx
    ent = {}
    chats = hit = total = ideal = now = 0
    def insert(items):
        over = len(ent) + len(items) - POOL
        if over > 0:
            order = sorted(ent.items(), key=lambda kv: (kv[1]["prot"] if policy == "protect" else 0, kv[1]["last"], -kv[1]["idx"], kv[0]))
            for k, _ in order[:over]: del ent[k]
        for e in items: ent[e["k"]] = e
    ag = [dict(sid=i + 1, call=0, next=i, done=False) for i in range(AGENTS)]
    while any(not a["done"] for a in ag):
        if rnd() % 1000 < CHAT_PER_MILLE:
            chats += 1; sid = -chats
            insert([dict(k=key(sid, i), idx=i, last=now, prot=0) for i in range(CHAT_BLOCKS)])
        for a in ag:
            if a["done"] or a["next"] != now: continue
            n = blocks_at(a["call"]); prev = blocks_at(a["call"] - 1) if a["call"] > 0 else 0
            h = 0
            if a["call"] > 0:
                while h < prev and key(a["sid"], h) in ent: h += 1
                hit += h; total += n; ideal += prev
            for i in range(h): ent[key(a["sid"], i)]["last"] = now
            for i in range(h, prev): ent.pop(key(a["sid"], i), None)
            insert([dict(k=key(a["sid"], h + j), idx=h + j, last=now, prot=1) for j in range(n - h)])
            a["call"] += 1
            if a["call"] >= calls:
                a["done"] = True
                for i in range(n):
                    if key(a["sid"], i) in ent: ent[key(a["sid"], i)]["prot"] = 0
            else:
                a["next"] = now + 1 + pause + rnd() % pause
        now += 1
    return hit, total, ideal
for pause in (20, 100, 400):
    for policy in ("lru", "protect"):
        hit, total, ideal = pool(policy, pause)
        print(f"pause {pause}, {policy}: {hit:,} of {total:,} prompt blocks reused ({100 * hit // total}%), at most {ideal:,}")
