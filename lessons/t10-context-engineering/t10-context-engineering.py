# Lesson 10.10: a toy agent loop under three ways of handling a growing context. Standard library only.
# Every size is an assumption of the lesson, not a measurement. The same toy runs in the page's math.js.
layers, kv_heads, head_dim = 36, 8, 128           # Qwen3-8B config.json
per_token = layers * kv_heads * head_dim * 2 * 2  # keys and values, 2 bytes each (BF16)
print(f"KV per token: {per_token:,} bytes ({layers} layers x {kv_heads} KV heads x {head_dim} x 2 x 2)")

seed, turns, system, task, out = 7, 40, 2000, 300, 120
res_min, res_span, stub, summary = 500, 4501, 20, 1500
trigger, keep, clear_at_least = 30000, 3, 5000     # the example values in Anthropic's context-editing docs
limit, cached_ratio = 40960, 0.1                   # Qwen3-8B max_position_embeddings; 0.30 / 3

x, res = seed, []
for _ in range(turns):                             # Park-Miller random numbers, the same as the page's
    x = x * 48271 % 2147483647
    res.append(res_min + x % res_span)

def run(key):
    items = [{'id': 'sys', 'n': system}, {'id': 'task', 'n': task}]
    prev = None
    r = dict(turns=0, peak=0, sent=0, fresh=0, breaks=0, edits=0)
    for t in range(turns):
        if key == 'clear' and sum(i['n'] for i in items) > trigger:
            results = [i for i in items if i.get('kind') == 'res']
            cand = [i for i in results[:max(0, len(results) - keep)] if not i.get('cleared')]
            if cand and sum(i['n'] - stub for i in cand) >= clear_at_least:
                for i in cand:
                    i['n'], i['cleared'], i['id'] = stub, True, i['id'] + 'x'
                r['edits'] += 1
        if key == 'compact' and sum(i['n'] for i in items) > trigger:
            items = [items[0], items[1], {'id': f"sum{r['edits']}", 'n': summary, 'kind': 'sum'}]
            r['edits'] += 1
        size = sum(i['n'] for i in items)
        if size > limit:
            break
        lcp = 0
        if prev:
            for a, b in zip(prev, items):
                if a == {'id': b['id'], 'n': b['n']}: lcp += a['n']
                else: break
            if lcp < sum(i['n'] for i in prev): r['breaks'] += 1
        r['sent'] += size; r['fresh'] += size - lcp; r['peak'] = max(r['peak'], size); r['turns'] += 1
        items.append({'id': f'o{t}', 'n': out})
        prev = [{'id': i['id'], 'n': i['n']} for i in items]
        items.append({'id': f'r{t}', 'n': res[t], 'kind': 'res'})
    r['cost'] = r['fresh'] + cached_ratio * (r['sent'] - r['fresh'])
    return r

for key, name in (('append', 'append only'), ('clear', 'clear old results'), ('compact', 'compaction')):
    r = run(key)
    print(f"{name}: {r['turns']} of {turns} calls, peak {r['peak']:,} tokens, sent {r['sent']:,}, fresh {r['fresh']:,}, cache breaks {r['breaks']}, cost {r['cost']:,.0f}")
