# Advantages and GAE (lesson 8.12): a six-token reply, a seeded chain, a two-reply buffer. Standard library only.
# Every number is ours (made-up values and seeded noise), not measured on a language model.
import math

def gae(V, r, gamma, lam):                        # the backward loop: one pass from the last token to the first
    T = len(V); delta = [0.0] * T; adv = [0.0] * T; last = 0.0
    for t in range(T - 1, -1, -1):
        nxt = V[t + 1] if t < T - 1 else 0.0      # after the last token the reply is over: no value left
        delta[t] = r[t] + gamma * nxt - V[t]
        last = delta[t] + gamma * lam * last
        adv[t] = last
    return delta, adv

def show(xs): return ' '.join(f"{x:.2f}" for x in xs)

V, score, gamma, lam = [3.2, 5.1, 5.5, 6.8, 7.2, 7.4], 7.5, 1, 0.95
r = [0.0] * (len(V) - 1) + [score]                # one score, at the end
print("TD errors (lambda 0):", show(gae(V, r, gamma, 0)[1]))
print(f"GAE gamma={gamma} lambda={lam}:", show(gae(V, r, gamma, lam)[1]))
print("lambda 1 (return minus value):", show(gae(V, r, gamma, 1)[1]))
adv = gae(V, r, gamma, lam)[1]
n = len(adv); mean = sum(adv) / n; var = sum((a - mean) * (a - mean) for a in adv) / n
print(f"whitened: mean {mean:.2f}, std {math.sqrt(var):.2f} -> {show([(a - mean) / math.sqrt(var + 1e-8) for a in adv])}")
print("weights:", ' '.join(f"{l}:{(gamma * lam) ** l:.3f}" for l in (0, 1, 5, 20, 100)))

# The chain: 20 steps; action 1 pays 0.6 a step on average; the value network always expects 0.5 a step.
T, m1, c, noise, episodes, x = 20, 0.6, 0.5, 1, 4000, 7
eps = []
for _ in range(episodes):
    d = []
    for _ in range(T):
        x = x * 48271 % 2147483647
        d.append(m1 + noise * (2 * (x / 2147483647) - 1) - c)   # the TD error of one step: reward minus 0.5
    eps.append(d)
truth = (m1 - c) * T
print(f"true advantage of action 1: {truth:.2f}")
for lam_c in (0, 0.5, 0.9, 0.95, 1):
    est = []
    for d in eps:
        w, s = 1.0, 0.0
        for l in range(T): s += w * d[l]; w *= lam_c
        est.append(s)
    tot = 0.0
    for e in est: tot += e
    mean = tot / len(est); vs = ms = 0.0
    for e in est: vs += (e - mean) * (e - mean); ms += (e - truth) * (e - truth)
    print(f"lambda {lam_c}: mean {mean:.2f}, std {math.sqrt(vs / len(est)):.2f}, bias {truth - mean:.2f}, rmse {math.sqrt(ms / len(est)):.2f}")

# Two replies in one buffer: with a stop at the end of each, and without.
a, b = ([2.0, 3.0, 3.5], 4.0), ([5.0, 6.0, 7.0], 8.0)
ra = [0.0, 0.0, a[1]]; rb = [0.0, 0.0, b[1]]
print("first reply alone:", show(gae(a[0], ra, gamma, lam)[1]), "| stacked with no stop:", show(gae(a[0] + b[0], ra + rb, gamma, lam)[1][:3]))
