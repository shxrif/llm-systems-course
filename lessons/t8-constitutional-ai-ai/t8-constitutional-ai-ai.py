# Lesson 8.24: an AI judge against a human voter on five answers (the hidden scores of lesson 8.9), soft and clamped labels, and what a budget buys.
# Our toy with made-up dials; nothing here ran a language model. Standard library only.
import math
truth = [2, 1, 0, -0.5, -2.5]                     # hidden scores of the five answers, best first (lesson 8.9)
skill, bias = 0.8, 1                              # the judge is a little less sharp than a human and likes the first answer shown
items, seed = 2000, 7
sig = lambda x: 1 / (1 + math.exp(-x))
pairs = [(i, j) for i in range(5) for j in range(i + 1, 5)]
gaps = [truth[i] - truth[j] for i, j in pairs]
p1 = [sig(skill * g + bias) for g in gaps]        # chance the judge names the better answer when it is shown first
p2 = [sig(skill * g - bias) for g in gaps]        # ... when it is shown second
mean = lambda a: sum(a) / len(a)
human = mean([sig(g) for g in gaps])
single = mean([(a + b) / 2 for a, b in zip(p1, p2)])
first = mean([(a + 1 - b) / 2 for a, b in zip(p1, p2)])
right = mean([a * b for a, b in zip(p1, p2)])
keep = right + mean([(1 - a) * (1 - b) for a, b in zip(p1, p2)])
print(f"exact: human picks the better answer {human:.1%}; AI judge, one ask {single:.1%}, names the first-shown answer {first:.1%}")
print(f"exact: asking in both orders and keeping agreeing pairs keeps {keep:.1%} of pairs, {right / keep:.1%} of them right")

x = seed
def nxt():
    global x
    x = x * 48271 % 2147483647
    return x
hum = one = fst = kept = kept_ok = 0
for _ in range(items):
    a = nxt() % 5; b = nxt() % 4
    if b >= a: b += 1
    flip = nxt() % 2; h = nxt() % 1000000; v1 = nxt() % 1000000; v2 = nxt() % 1000000
    w, l = min(a, b), max(a, b); g = truth[w] - truth[l]
    q1 = sig(skill * g + bias) if flip else sig(skill * g - bias)
    q2 = sig(skill * g - bias) if flip else sig(skill * g + bias)
    hw, w1, w2 = h < sig(g) * 1000000, v1 < q1 * 1000000, v2 < q2 * 1000000
    hum += hw; one += w1
    fst += w1 if flip else (not w1)
    if w1 == w2:
        kept += 1; kept_ok += w1
print(f"seeded run of {items:,}: human right {hum:,}; AI one ask right {one:,}, named first {fst:,}; both orders kept {kept:,}, right {kept_ok:,}")

la, lb = -0.2, -2.5                               # the feedback model's log-probabilities for (A) and (B)
pa = math.exp(la) / (math.exp(la) + math.exp(lb))
logit = lambda p: math.log(p / (1 - p))
print(f"soft label from log-probabilities {la} and {lb}: {pa:.1%} for (A), score gap {logit(pa):.3f}; clamped to 0.6: gap {logit(0.6):.3f}; clamped to 0.8: gap {logit(0.8):.3f}")

human_cost, ai_cost, budget = 0.67, 0.06, 100     # dollars per example (the RLAIF paper's estimate) and a made-up budget
hn, an = int(budget // human_cost), int(budget // ai_cost)
print(f"${budget} buys {hn:,} human labels or {an:,} AI labels; {an:,} AI labels x {keep:.1%} kept = {an * keep:,.0f} usable")
