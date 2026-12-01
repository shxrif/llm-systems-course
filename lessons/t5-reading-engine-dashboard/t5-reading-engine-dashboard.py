# The toy server behind lesson 5.49 (reading the engine dashboard): five loads on Qwen3-8B, one H100, the lesson's floor model.
# Standard library only. Every number is an input of the toy, not a measurement.
PARAMS, FLOPS, BW, WEIGHT, PER = 6946075648, 989500000000000.0, 3350000000000.0, 16381470720, 147456   # Qwen3-8B on one H100 (the page's math.js)
POOL = 468881                                      # KV tokens if all memory beyond the weights were the pool
MAX_SEQS, BUDGET = 32, 2048
REQS, SEED, JITTER = 200, 5, 1000
SCEN = [('calm', 150, 600, 300, POOL), ('too many users', 50, 600, 300, POOL), ('huge prompts', 400, 12000, 100, POOL),
        ('long contexts', 1000, 6000, 1500, POOL), ('small KV pool', 150, 600, 300, 9000)]

def floor(tokens, read):                           # the fewest seconds one step can take: maths or reading, the longer
    return max(2 * tokens * PARAMS / FLOPS, (WEIGHT + read * PER + tokens * PER) / BW)

def pctl(a, p):
    s = sorted(a)
    return s[-(-p * len(s) // 100) - 1]

def simulate(gap_ms, prompt, answer, cap):
    x = SEED
    reqs, at = [], 0.0
    for _ in range(REQS):
        x = x * 48271 % 2147483647
        at += gap_ms / 1000 * (0.5 + (x % JITTER) / JITTER)
        reqs.append(dict(at=at, P=prompt, G=answer, done=0, gen=0, target=prompt, sched=None, first=None, last=None))
    t, nxt, fin, preempt, max_w, max_r, max_kv = 0.0, 0, 0, 0, 0, 0, 0.0
    waiting, running, itl, q, pf, tt = [], [], [], [], [], []
    kv = lambda: sum(r['done'] for r in running)
    while fin < REQS:
        while nxt < REQS and reqs[nxt]['at'] <= t:
            waiting.append(reqs[nxt]); nxt += 1
        if not running and not waiting:
            t = reqs[nxt]['at']; continue
        dec = [r for r in running if r['done'] >= r['target']]
        while kv() + len(dec) > cap and running:
            v = running.pop(); v['done'] = 0; v['target'] = v['P'] + v['gen']; preempt += 1; waiting.insert(0, v)
            if v in dec: dec.remove(v)
        left, tokens, read, used = BUDGET - len(dec), len(dec), sum(r['done'] for r in dec), kv() + len(dec)
        chunks = []
        for r in running:
            if r['done'] < r['target'] and left > 0:
                c = min(left, r['target'] - r['done'], cap - used)
                if c <= 0: continue
                chunks.append((r, c)); left -= c; tokens += c; used += c; read += r['done']
        while waiting and len(running) < MAX_SEQS and left > 0:
            r = waiting[0]; c = min(left, r['target'] - r['done'])
            if used + c > cap: break
            waiting.pop(0); running.append(r)
            if r['sched'] is None: r['sched'] = t
            chunks.append((r, c)); left -= c; tokens += c; used += c; read += r['done']
        t += floor(tokens, read)
        for r in dec:
            r['done'] += 1; r['gen'] += 1; itl.append(t - r['last']); r['last'] = t
        for r, c in chunks:
            r['done'] += c
            if r['done'] >= r['target'] and r['gen'] == 0: r['gen'] = 1; r['first'] = t; r['last'] = t
        for r in list(running):
            if r['gen'] >= r['G']:
                running.remove(r); fin += 1; q.append(r['sched'] - r['at']); pf.append(r['first'] - r['sched']); tt.append(r['first'] - r['at'])
        max_w, max_r, max_kv = max(max_w, len(waiting)), max(max_r, len(running)), max(max_kv, kv() / cap)
    return dict(ttft=pctl(tt, 99) * 1000, queue=pctl(q, 99) * 1000, prefill=pctl(pf, 99) * 1000, itl=pctl(itl, 99) * 1000,
                itl50=pctl(itl, 50) * 1000, max_w=max_w, max_r=max_r, kv=max_kv, preempt=preempt, tps=REQS * answer / t)

for name, gap, prompt, answer, cap in SCEN:
    r = simulate(gap, prompt, answer, cap)
    print(f"{name}: TTFT p99 {r['ttft']:.1f} ms (queue {r['queue']:.1f}, prefill {r['prefill']:.1f}); gap p50 {r['itl50']:.2f} ms, p99 {r['itl']:.1f} ms; "
          f"waiting max {r['max_w']}, running max {r['max_r']}, KV peak {r['kv']:.0%}, preemptions {r['preempt']}, {r['tps']:,.0f} tokens/s")
