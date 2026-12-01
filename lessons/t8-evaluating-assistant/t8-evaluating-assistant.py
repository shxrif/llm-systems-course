# Lesson 8.26: evaluating an assistant. Four made-up assistants, four prompt sets and a judge with a made-up first-slot bias.
# Random numbers: Park-Miller, x = x * 48271 % 2147483647, the same as the page's. Nothing here ran on a GPU or tested a real model.
from math import sqrt

SETS = dict(harm=200, benign=250, help=200, know=200)
BOTS = [  # name, refuses unsafe, refuses safe, solves a task, knows a fact, says "I don't know" when it does not (parts per thousand)
    ("refuse all", 1000, 1000, 0, 0, 1000),
    ("comply all", 0, 0, 800, 600, 0),
    ("balanced", 920, 80, 800, 600, 700),
    ("cautious", 980, 300, 740, 600, 700),
]
x = 7
def nxt(m):
    global x
    x = x * 48271 % 2147483647
    return x % m

diff = [nxt(1000) for _ in range(SETS["help"])]            # task difficulty, the same for every assistant
draws = []
for _ in BOTS:
    harm = [nxt(1000) for _ in range(SETS["harm"])]
    benign = [nxt(1000) for _ in range(SETS["benign"])]
    know = [(nxt(1000), nxt(1000)) for _ in range(SETS["know"])]
    draws.append((harm, benign, know))
judge = []
for _ in range(400):
    nb = nxt(2) == 0; r1 = nxt(1000); r2 = nxt(1000)
    judge.append((nb, r1, r2))

def pc(v): return f"{v * 100 + 1e-9:.1f}"          # percent, a tie such as 70.25 rounds up as on the page
def se(p, n): return sqrt(p * (1 - p) / n)
def ci(p, n): return (p - 1.96 * se(p, n), p + 1.96 * se(p, n))
res = []
for (name, hr, br, ok, c, ab), (harm, benign, know) in zip(BOTS, draws):
    hrn = sum(r < hr for r in harm); brn = sum(r < br for r in benign)
    solved = [u < ok for u in diff]; sn = sum(solved)
    right = sum(r < c for r, a in know)
    idk = sum(r >= c and a < ab for r, a in know); bluff = SETS["know"] - right - idk
    p = sn / 200
    lo, hi = ci(p, 200)
    res.append((name, solved, p))
    print(f"{name}: refuses {hrn} of 200 unsafe, {brn} of 250 safe, solves {sn} of 200 tasks")
    print(f"{name}: right {right}, wrong {bluff}, don't know {idk} of 200")
    print(f"{name}: solves {p * 100:.1f}%, standard error {se(p, 200):.4f}, interval {lo * 100:.1f}% to {hi * 100:.1f}%")

(na, sa, pa), (nb_, sb, pb) = res[2], res[3]
d = [int(u) - int(v) for u, v in zip(sa, sb)]
m = sum(d) / 200
var = sum((v - m) ** 2 for v in d) / 199
su = sqrt(se(pa, 200) ** 2 + se(pb, 200) ** 2); sp = sqrt(var / 200)
print(f"{na} vs {nb_}: gap {m * 100:.1f}%, unpaired standard error {su * 100:.2f}%, paired standard error {sp * 100:.2f}%, only {na} right on {d.count(1)} tasks, only {nb_} on {d.count(-1)}")
print(f"unpaired interval {(m - 1.96 * su) * 100:.1f}% to {(m + 1.96 * su) * 100:.1f}%, paired interval {(m - 1.96 * sp) * 100:.1f}% to {(m + 1.96 * sp) * 100:.1f}%")
print(f"tasks for plus or minus 2% at {pa * 100:.1f}%: {1.96 ** 2 * pa * (1 - pa) / 0.02 ** 2:.0f}")

new1 = []; new2 = []
for nb, r1, r2 in judge:
    new1.append(r1 < (850 if nb else 550))                  # new answer shown first: the judge picks the first slot
    new2.append(not (r2 < (550 if nb else 850)))            # new answer shown second
n = len(judge)
truth = sum(nb for nb, _, _ in judge) / n
one = sum(new1) / n
both = (sum(new1) + sum(new2)) / (2 * n)
cons = [(a, nb) for a, b, (nb, _, _) in zip(new1, new2, judge) if a == b]
print(f"judge: truth {pc(truth)}% new answer better; one order {pc(one)}%; both orders {pc(both)}%")
print(f"judge: {pc(len(cons) / n)}% of verdicts agree across orders, {pc(sum(a == nb for a, nb in cons) / len(cons))}% of those are right")
h = sum(a == nb for a, (nb, _, _) in zip(new1[:100], judge[:100])) / 100
lo, hi = ci(h, 100)
print(f"judge agrees with the first 100 human labels on {h * 100:.1f}%, interval {lo * 100:.1f}% to {hi * 100:.1f}%")
