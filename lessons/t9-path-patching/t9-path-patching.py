# Path patching (lesson 9.15): a five-node network, patching one route at a time, path sets and edge counts. Standard library only.
eo, en, runs, seed = 1, -1, 200, 7                      # original input, new input, seeded input pairs, seed
NODES = ['s', 'a', 'b', 'c']
W = {'s': {'e': 2}, 'a': {'s': 1}, 'b': {'e': 1}, 'c': {'s': 1, 'a': 1}, 'y': {'s': 1, 'b': 1, 'c': 2}}
BIAS = {'s': 0, 'a': 0, 'b': 0, 'c': -1}
relu = lambda v: max(0, v)
ACT = {'s': lambda v: v, 'a': relu, 'b': relu, 'c': relu}
def read(node, st): return sum(w * st[k] for k, w in W[node].items()) + BIAS.get(node, 0)
def run(e, inputs=None, outputs=None):                  # one forward pass; inputs / outputs replace what a node reads / writes
    inputs, outputs = inputs or {}, outputs or {}
    st, inp = {'e': e}, {}
    for n in NODES:
        inp[n] = inputs[n] if n in inputs else read(n, st)
        st[n] = outputs[n] if n in outputs else ACT[n](inp[n])
    y = inputs['y'] if 'y' in inputs else read('y', st)
    return st, y
def patch_write(h, e0, e1): return run(e0)[1] - run(e0, outputs={h: run(e1)[0][h]})[1]
def path_effect(senders, r, e0, e1):                   # senders' new writes go into receiver r only; all other heads stay frozen
    so, yo = run(e0); sn, _ = run(e1)
    stream = dict(so)
    for h in senders: stream[h] = sn[h]
    return yo - run(e0, inputs={r: read(r, stream)})[1]
PATHS = ['input, s, y', 'input, s, c, y', 'input, s, a, c, y', 'input, b, y']
def hyp(P, e0, e1):                                     # P[i] True: path i keeps the original input
    x = [e0 if p else e1 for p in P]
    return 2 * x[0] + relu(x[3]) + 2 * relu(2 * x[1] + relu(2 * x[2]) - 1)
so, yo = run(eo); sn, yn = run(en); ate = yo - yn
print(f"worked pair: original input {eo}, new input {en}; score {yo} against {yn}; total input effect {ate}")
tot = patch_write('s', eo, en)
print(f"patching the sender's write everywhere: the score drops by {tot} ({tot / ate * 100:.1f}% of {ate})")
p = {r: path_effect(['s'], r, eo, en) for r in ['y', 'a', 'b', 'c']}
print(f"path patching from the sender: to the score {p['y']}, to head a {p['a']}, to head b {p['b']}, to head c {p['c']}; these add to {sum(p.values())}")
d = {k: path_effect([k], 'y', eo, en) for k in NODES}
print(f"direct effect on the score by head: s {d['s']}, a {d['a']}, b {d['b']}, c {d['c']}; they add to {sum(d.values())}")
cs, ca, cb = path_effect(['s'], 'c', eo, en), path_effect(['a'], 'c', eo, en), path_effect(['s', 'a'], 'c', eo, en)
print(f"into head c: from s {cs}, from a {ca}, from both {cb}; the first two add to {cs + ca}")
for i, name in enumerate(PATHS):
    g = hyp([j != i for j in range(len(PATHS))], eo, en); u = abs(yo - g)
    print(f"path set without ({name}): score {g}, unexplained {u}, explained {(1 - u / ate) * 100:.1f}%")
g1, g2 = hyp([True, True, True, False], eo, en), hyp([False, False, False, True], eo, en)
print(f"only the routes from s kept: score {g1}, explained {(1 - abs(yo - g1) / ate) * 100:.1f}%; only head b kept: score {g2}, explained {(1 - abs(yo - g2) / ate) * 100:.1f}%")
x = seed
def nxt():
    global x
    x = x * 48271 % 2147483647
    return x
S = dict(ate=0, total=0, direct=0, viaA=0, viaB=0, viaC=0); zero_b = sums_ok = 0
for _ in range(runs):
    e0 = 1 + nxt() % 3; e1 = -(1 + nxt() % 3)
    a = run(e0)[1] - run(e1)[1]
    S['ate'] += a; S['total'] += patch_write('s', e0, e1)
    S['direct'] += path_effect(['s'], 'y', e0, e1); S['viaA'] += path_effect(['s'], 'a', e0, e1)
    b = path_effect(['s'], 'b', e0, e1); S['viaB'] += b; zero_b += b == 0
    S['viaC'] += path_effect(['s'], 'c', e0, e1)
    sums_ok += sum(path_effect([k], 'y', e0, e1) for k in NODES) == a
m = {k: v / runs for k, v in S.items()}
print(f"over {runs} seeded input pairs: mean total input effect {m['ate']:.2f}; patching s everywhere {m['total']:.2f}; to the score {m['direct']:.2f}; via a {m['viaA']:.2f}; via b {m['viaB']:.2f}; via c {m['viaC']:.2f}")
print(f"the route to head b was exactly zero in {zero_b} of {runs} pairs; the heads' direct effects added to the total input effect in {sums_ok} of {runs} pairs")
pairs = lambda n: n * (n - 1) // 2
gl, gh, ql, qh, qkv = 12, 12, 36, 32, 8
ge, qe = pairs(gl) * gh * gh * 3, pairs(ql) * qh * (qh + 2 * qkv)
print(f"GPT-2 small: {gl * gh} heads; {pairs(gl)} layer pairs x {gh} senders x {gh * 3} inputs = {ge:,} edges; the circuit has 26 heads ({26 / (gl * gh) * 100:.1f}%)")
print(f"Qwen3-8B: {ql * qh:,} heads; {pairs(ql)} layer pairs x {qh} senders x {qh + 2 * qkv} inputs = {qe:,} edges; {qh // qkv} query heads share each key-value head")
