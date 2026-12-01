# Softmax, temperature, top-k and top-p on a toy next-word choice (lesson 0.5). Standard library only.
# The scores are made up (ours, not model output). Random numbers are Park-Miller, the same as the page's.
import math

prompt = "The capital of France is"
tokens = [" Paris", " Lyon", " a", " the", " known", " Rome"]
scores = [6.0, 3.5, 3.0, 2.5, 1.0, 0.5]
tail_n, tail_start, tail_step = 1000, -2.0, 0.001      # 1,000 made-up rare words
draws_n, seed = 10000, 7
top_k, top_p = 3, 0.9

def softmax(a):                                         # subtract the highest score first: only gaps matter
    m = max(a); e = [math.exp(x - m) for x in a]; t = sum(e)
    return [x / t for x in e]

def apply(sc, T=1.0, k=0, p=1.0):                       # temperature, then top-k, then top-p; each renormalises
    pr = softmax([x / T for x in sc])
    if k > 0:
        kth = sorted(pr, reverse=True)[min(k, len(pr)) - 1]
        pr = [0.0 if x < kth else x for x in pr]
        t = sum(pr); pr = [x / t for x in pr]
    if p < 1.0:
        order = sorted(range(len(pr)), key=lambda i: -pr[i])
        cum, keep = 0.0, set()
        for i in order:
            keep.add(i); cum += pr[i]
            if cum >= p: break
        pr = [x if i in keep else 0.0 for i, x in enumerate(pr)]
        t = sum(pr); pr = [x / t for x in pr]
    return pr

def draws(pr):
    x = seed; c = [0] * len(pr)
    last = max(i for i, v in enumerate(pr) if v > 0)
    for _ in range(draws_n):
        x = x * 48271 % 2147483647
        u = x / 2147483647; acc = 0.0; pick = last
        for j, v in enumerate(pr):
            acc += v
            if u < acc: pick = j; break
        c[pick] += 1
    return c

kept = lambda pr: sum(1 for v in pr if v > 0)
f3 = lambda v: f"{v:.3f}"

big, small = [1000, 999, 998], [2, 1, 0]
print(f"stable softmax of {' '.join(map(str, big))}: {' '.join(f3(v) for v in softmax(big))}")
try:
    math.exp(big[0]); over = False
except OverflowError:
    over = True
print(f"naive exp({big[0]}) overflows in doubles: {'yes' if over else 'no'}")

temps = [0.1, 0.5, 1.0, 2.0]
for T in temps:
    print(f"T={T:.1f}: {' '.join(f3(v) for v in softmax([x / T for x in scores]))}")
base = softmax(scores)
k_pr, p_pr = apply(scores, k=top_k), apply(scores, p=top_p)
print(f"top-k {top_k}: keeps {f3(sum(base[:top_k]))} of the chance; new chances {' '.join(f3(v) for v in k_pr[:top_k])}")
print(f"top-p {top_p:.2f}: keeps {kept(p_pr)} tokens with {f3(sum(base[:kept(p_pr)]))} of the chance")
for T in temps:
    print(f"top-p {top_p:.2f} at T={T:.1f} keeps {kept(apply(scores, T=T, p=top_p))} tokens")
print(f"{draws_n} draws, T=1.0: {' '.join(map(str, draws(base)))}")

full = scores + [tail_start - i * tail_step for i in range(tail_n)]
settings = [dict(T=1.0), dict(T=1.0, p=top_p), dict(T=1.0, k=20), dict(T=0.6), dict(T=0.6, k=20, p=0.95)]
for st in settings:
    pr = apply(full, **st); c = draws(pr)
    label = f"T {st['T']:.1f}" + (f", top-k {st['k']}" if st.get('k', 0) > 0 else "") + (f", top-p {st['p']:.2f}" if st.get('p', 1.0) < 1.0 else "")
    print(f"{label}: {kept(pr)} tokens kept, rare-word chance {f3(sum(pr[len(scores):]))}, rare-word draws {sum(c[len(scores):])} of {draws_n}")
