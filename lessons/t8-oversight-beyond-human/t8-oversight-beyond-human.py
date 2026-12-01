# Oversight beyond human labels (lesson 8.25): two toys, standard library only. Every setting is made up by us.
# Toy one: a proof with steps, a judge who may only check a few, and debate where a critic names one step.
# Toy two: a weak teacher labels points on a line; two strong students learn from those labels.
MUL, MOD = 48271, 2147483647                       # Park-Miller random numbers, the same as the page's

def f2(x): return f"{x:.2f}"
def f3(x): return f"{x:.3f}"
def num(x):                                         # print 0.8 as 0.8 and 1.0 as 1 (the page prints numbers this way)
    return str(int(x)) if x == int(x) else str(x)

# ---- toy one ----
N, M, FLAWED, JOINT, Q, TRIALS, SEED = 20, 3, 0.5, 0.25, 0.8, 4000, 7
QS = [0, 0.2, 0.5, 0.8, 1]

def exact(q):
    p_step = FLAWED * (1 - JOINT)
    return (M / N, (1 - FLAWED) + p_step * (M / N), (1 - FLAWED) + p_step * (q + (1 - q) / N), (M - 1) / (N - 1))

seen, direct, debate, even = exact(Q)
print(f"proof of {N} steps; the direct judge checks {M} at random and sees a wrong step with chance {f3(seen)}")
print(f"exact accuracy: direct judge {f3(direct)}, debate with critic skill {num(Q)} {f3(debate)}; debate beats direct once critic skill is above {f3(even)}")
print("exact accuracy for each critic skill:")
for q in QS:
    print(f"  critic skill {num(q)}: debate {f3(exact(q)[2])}")

x = SEED
def nxt():
    global x
    x = x * MUL % MOD
    return x / MOD

d_ok = b_ok = bad = c_direct = c_debate = 0
for _ in range(TRIALS):
    is_flawed = nxt() < FLAWED
    is_joint = nxt() < JOINT
    bad_step = int(nxt() * N)
    arr = list(range(N))
    for j in range(M):
        r = j + int(nxt() * (N - j))
        arr[j], arr[r] = arr[r], arr[j]
    uq = nxt()
    rnd = int(nxt() * N)
    has_step = is_flawed and not is_joint
    direct_flags = has_step and bad_step in arr[:M]
    named = bad_step if (has_step and uq < Q) else rnd
    debate_flags = has_step and named == bad_step
    if direct_flags == is_flawed: d_ok += 1
    if debate_flags == is_flawed: b_ok += 1
    if has_step:
        bad += 1
        if direct_flags: c_direct += 1
        if debate_flags: c_debate += 1
print(f"{TRIALS:,} seeded proofs: direct {f3(d_ok / TRIALS)}, debate {f3(b_ok / TRIALS)}; wrong-step proofs {bad:,}, direct caught {c_direct:,}, debate caught {c_debate:,}")

# ---- toy two ----
WN, WT, CUT, NOISE, LO, HI, WSEED = 200, 2000, 0.5, 0.25, 0.5, 0.7, 13

def run(mode):
    state = [WSEED]
    def nx():
        state[0] = state[0] * MUL % MOD
        return state[0] / MOD
    xs = [nx() for _ in range(WN)]
    un = [nx() for _ in range(WN)]
    tx = [nx() for _ in range(WT)]
    tu = [nx() for _ in range(WT)]
    truth = lambda v: 1 if v >= CUT else 0
    def weak(v, u):
        if mode == "noise":
            return truth(v) ^ (1 if u < NOISE else 0)
        return 0 if LO <= v < HI else truth(v)
    wl = [weak(xs[i], un[i]) for i in range(WN)]
    tl = [truth(v) for v in xs]
    def fit(labels):
        best_t, best_e = 0, float("inf")
        for t in [0.0] + sorted(xs):
            e = sum(1 for i in range(WN) if (1 if xs[i] >= t else 0) != labels[i])
            if e < best_e:
                best_e, best_t = e, t
        return best_t
    def near(v, labels):
        bi, bd = 0, float("inf")
        for i in range(WN):
            d = abs(xs[i] - v)
            if d < bd:
                bd, bi = d, i
        return labels[bi]
    def acc(pred):
        return sum(1 for i in range(WT) if pred(tx[i], tu[i]) == truth(tx[i])) / WT
    t_w, t_t = fit(wl), fit(tl)
    weak_acc = acc(lambda v, u: weak(v, u))
    stu = {"threshold": acc(lambda v, u: 1 if v >= t_w else 0), "copier": acc(lambda v, u: near(v, wl))}
    ceil = {"threshold": acc(lambda v, u: 1 if v >= t_t else 0), "copier": acc(lambda v, u: near(v, tl))}
    return weak_acc, stu, ceil

print(f"{WN:,} weakly labelled training points, {WT:,} test points")
for mode in ("noise", "blind"):
    weak_acc, stu, ceil = run(mode)
    print(f"weak supervisor {mode}: accuracy {f3(weak_acc)}")
    for s in ("threshold", "copier"):
        print(f"  {s} student: {f3(stu[s])}, ceiling {f3(ceil[s])}, PGR {f2((stu[s] - weak_acc) / (ceil[s] - weak_acc))}")
