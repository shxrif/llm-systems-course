# Lesson 8.13, PPO: a toy policy with 4 possible replies, noisy rewards and a batch that is reused for many gradient steps.
# Stdlib only. Run: python3 t8-ppo.py   (change LR, STEPS or EPS below and run again)
import math

MUL, MOD = 48271, 2147483647              # Park-Miller random numbers, the same as in the lesson's JavaScript
MU = [0.0, 0.2, 0.4, 0.6]                 # true mean reward of each reply
SIGMA, N, SEED, RUNS, ITERS, STEPS, LR, EPS = 1.0, 16, 11, 50, 20, 20, 2, 0.2
K = len(MU)
TRACE = [0, 1, 2, 5, 10, 20]
EPSS = [0.1, 0.2, 0.3]
LRS = [0.5, 1, 2]
LLAMA = dict(batch=512, clip=0.2, mini=64)
PAPER = dict(horizon=2048, epochs=10, mini=64)
TOKEN = dict(p_old=0.2, p_new=0.3, A=0.8)

f2 = lambda x: f'{x:.2f}'
f3 = lambda x: f'{x:.3f}'
pct = lambda x: f'{x * 100:.0f}%'

class Rng:
    def __init__(self, seed): self.x = seed
    def nxt(self):
        self.x = (self.x * MUL) % MOD
        return self.x
    def u(self): return ((self.nxt() % 2001) - 1000) / 1000

def soft(t):
    m = max(t)
    e = [math.exp(v - m) for v in t]
    s = 0
    for v in e: s += v
    return [v / s for v in e]

def j_of(p):
    s = 0
    for k, v in enumerate(p): s += v * MU[k]
    return s

def kl_of(o, p):
    s = 0
    for k, v in enumerate(o): s += v * math.log(v / p[k])
    return s

def entropy(p):
    s = 0
    for v in p:
        if v > 0: s += v * math.log(v)
    return -s

def clamp(r, lo, hi): return min(hi, max(lo, r))

def term(r, A, eps):
    return r * A if eps is None else min(r * A, clamp(r, 1 - eps, 1 + eps) * A)

def alive(r, A, eps):
    return eps is None or not ((A > 0 and r > 1 + eps) or (A < 0 and r < 1 - eps))

def grad_r(r, A, eps): return A if alive(r, A, eps) else 0

J0 = j_of([1 / K] * K)
JBEST = max(MU)

def sample(g, p):
    acts, R = [], []
    for _ in range(N):
        r = (g.nxt() % 1000000) / 1000000
        c, a = 0, 0
        while a < K - 1:
            c += p[a]
            if r < c: break
            a += 1
        acts.append(a)
        R.append(MU[a] + SIGMA * g.u())
    m = 0
    for v in R: m += v
    m /= N
    return acts, [v - m for v in R]

def train_on(theta0, batch, lr, steps, eps, trace=False):
    acts, A = batch
    th = list(theta0)
    old = soft(th)
    dead = seen = 0
    max_ratio = lambda p: max(p[a] / old[a] for a in acts)
    rows = []
    def snap():
        p = soft(th)
        rows.append(dict(max_ratio=max_ratio(p)))
    if trace: snap()
    for _ in range(steps):
        p = soft(th)
        g = [0.0] * K
        for i in range(N):
            a, Ai = acts[i], A[i]
            r = p[a] / old[a]
            seen += 1
            if not alive(r, Ai, eps):
                dead += 1
                continue
            for k in range(K): g[k] += r * Ai * ((1 if k == a else 0) - p[k]) / N
        th = [v + lr * g[k] for k, v in enumerate(th)]
        if trace: snap()
    p = soft(th)
    top = max(p)
    return dict(theta=th, p=p, kl=kl_of(old, p), J=j_of(p), max_ratio=max_ratio(p), dead_share=dead / seen, top=top, top_action=p.index(top), rows=rows)

def loop(g, lr, steps, iters, eps):
    th = [0.0] * K
    for _ in range(iters):
        b = sample(g, soft(th))
        th = train_on(th, b, lr, steps, eps)['theta']
    p = soft(th)
    top = max(p)
    return dict(J=j_of(p), top=top, top_action=p.index(top), H=entropy(p))

def loop_stats(lr, steps, eps):
    g = Rng(SEED)
    sj = sh = 0
    locked = best = 0
    for _ in range(RUNS):
        r = loop(g, lr, steps, ITERS, eps)
        sj += r['J']; sh += r['H']
        if r['top'] > 0.9 and r['top_action'] != K - 1: locked += 1
        if r['top'] > 0.9 and r['top_action'] == K - 1: best += 1
    return dict(lr=lr, mean_j=sj / RUNS, mean_h=sh / RUNS, locked=locked, best=best)

def one_round_stats(lr, steps, eps):
    g = Rng(SEED)
    th0 = [0.0] * K
    kl = gain = mr = 0
    fell = 0
    for _ in range(RUNS):
        b = sample(g, soft(th0))
        r = train_on(th0, b, lr, steps, eps)
        kl += r['kl']; gain += r['J'] - J0; mr += r['max_ratio']
        if r['J'] < J0: fell += 1
    return dict(mean_kl=kl / RUNS, mean_gain=gain / RUNS, mean_mr=mr / RUNS, fell=fell)

def show(x): return str(x)
row = lambda p: ' '.join(f3(v) for v in p)

g0 = Rng(SEED)
th0 = [0.0] * K
p0 = soft(th0)
b = sample(g0, p0)
none = train_on(th0, b, LR, STEPS, None, True)
clip = train_on(th0, b, LR, STEPS, EPS, True)
one = train_on(th0, b, LR, 1, None)
one_clip = train_on(th0, b, LR, 1, EPS)
counts = [b[0].count(k) for k in range(K)]

print(f'toy: {K} replies, true mean rewards {" ".join(f2(v) for v in MU)}, noise up to {f2(SIGMA)}, {N} samples per batch; a uniform policy scores {f2(J0)}, the best reply {f2(JBEST)}')
print(f'one batch, {STEPS} steps at rate {show(LR)}: sampled replies per action {" ".join(str(c) for c in counts)}')
print(f'  start: {row(p0)}')
print(f'  no clip: {row(none["p"])}, KL {f3(none["kl"])}, largest ratio {f2(none["max_ratio"])}, score {f3(none["J"])}')
print(f'  clip {show(EPS)}: {row(clip["p"])}, KL {f3(clip["kl"])}, largest ratio {f2(clip["max_ratio"])}, score {f3(clip["J"])}, {pct(clip["dead_share"])} of terms had zero gradient')
print(f'  one step: no clip and clip give the same policy: {str(all(v == one_clip["p"][k] for k, v in enumerate(one["p"]))).lower()}')
for t in TRACE:
    print(f'  step {t}: largest ratio {f2(none["rows"][t]["max_ratio"])} (no clip), {f2(clip["rows"][t]["max_ratio"])} (clip)')
print(f'one round on {RUNS} fresh batches:')
for name, eps in [('no clip', None), (f'clip {show(EPS)}', EPS)]:
    r = one_round_stats(LR, STEPS, eps)
    print(f'  {name}: mean KL {f3(r["mean_kl"])}, mean score gain {f3(r["mean_gain"])}, score fell in {r["fell"]} batches, mean largest ratio {f2(r["mean_mr"])}')
print(f'{ITERS} rounds in a row, {RUNS} runs (rate {show(LR)}):')
for name, eps in [('no clip', None)] + [(f'clip {show(e)}', e) for e in EPSS]:
    r = loop_stats(LR, STEPS, eps)
    print(f'  {name}: mean score {f3(r["mean_j"])}, locked on a wrong reply {r["locked"]}, on the best {r["best"]}, mean entropy {f2(r["mean_h"])}')
print(f'rate sweep ({ITERS} rounds, {RUNS} runs):')
for lr in LRS:
    a, c = loop_stats(lr, STEPS, None), loop_stats(lr, STEPS, EPS)
    print(f'  rate {show(lr)}: no clip {f3(a["mean_j"])} (locked wrong {a["locked"]}), clip {show(EPS)} {f3(c["mean_j"])} (locked wrong {c["locked"]})')
lo, hi = 1 - EPS, 1 + EPS
print(f'six cases at clip {show(EPS)} (band {f2(lo)} to {f2(hi)}): advantage, ratio, term, gradient')
for A in [1, -1]:
    for r in [0.5, 1, 1.5]:
        band = 'below' if r < lo else 'above' if r > hi else 'inside'
        gr = grad_r(r, A, EPS)
        print(f'  {"+1" if A > 0 else "-1"} {f2(r)} {band}: {f2(term(r, A, EPS))} {"zero" if gr == 0 else "up" if gr > 0 else "down"}')
ratio = TOKEN['p_new'] / TOKEN['p_old']
tok_term = term(ratio, TOKEN['A'], EPS)
print(f'token: ratio = {show(TOKEN["p_new"])} ÷ {show(TOKEN["p_old"])} = {ratio:.2f}; ratio × advantage = {ratio:.2f} × {show(TOKEN["A"])} = {ratio * TOKEN["A"]:.2f}; clipped ratio × advantage = {1 + EPS:.2f} × {show(TOKEN["A"])} = {(1 + EPS) * TOKEN["A"]:.2f}; the term is {f2(tok_term)}, gradient {show(grad_r(ratio, TOKEN["A"], EPS))}')
steps_l = LLAMA['batch'] // LLAMA['mini']
per_epoch = PAPER['horizon'] // PAPER['mini']
print(f'Llama 2: {LLAMA["batch"]} ÷ {LLAMA["mini"]} = {steps_l} gradient steps per batch; PPO paper, MuJoCo: {PAPER["horizon"]} ÷ {PAPER["mini"]} = {per_epoch} mini-batches × {PAPER["epochs"]} epochs = {per_epoch * PAPER["epochs"]} gradient steps per batch')
