# Small models from big ones (lesson 7.13a): two seeded toy demos and the cost arithmetic. Standard library only.
import math
SIX, INF, RATIO = 6, 2, 20                                  # FLOPs per parameter per token (train, serve), tokens per parameter rule (lesson 7.13)

def pm(seed):                                               # Park-Miller random numbers
    x = [seed]
    def nxt():
        x[0] = x[0] * 48271 % 2147483647
        return x[0] / 2147483647
    return nxt

def softmax(z, t=1.0):
    m = max(z); e = [math.exp((v - m) / t) for v in z]; s = sum(e)
    return [v / s for v in e]
def kl(p, q): return sum(pi * math.log(pi / qi) for pi, qi in zip(p, q))

# demo A: train a student table on soft targets or on sampled hard labels
V, C, SCALE, LR, TEMP = 5, 6, 3, 0.2, 4
r = pm(1)
Z = [[(r() * 2 - 1) * SCALE for _ in range(V)] for _ in range(C)]
P = [softmax(z) for z in Z]
mean_kl = lambda S: sum(kl(P[c], softmax(S[c])) for c in range(C)) / C
def run(soft, K):
    S = [[0.0] * V for _ in range(C)]; g = pm(2)
    for _ in range(K):
        for c in range(C):
            q = softmax(S[c])
            if soft: target = P[c]
            else:
                u = g(); acc = 0; y = V - 1
                for v in range(V):
                    acc += P[c][v]
                    if u < acc: y = v; break
                target = [1.0 if v == y else 0.0 for v in range(V)]
            for v in range(V): S[c][v] -= LR * (q[v] - target[v])
    return mean_kl(S)
print(f"soft targets: untrained KL {mean_kl([[0.0] * V for _ in range(C)]):.4f}")
for k in (5, 20, 80):
    hard, soft = run(False, k), run(True, k)
    print(f"{k} examples per context: hard-label KL {hard:.4f}, soft-target KL {soft:.4f}, ratio {hard / soft:.1f}")
print(f"teacher context 0: top share {max(P[0]):.3f} at T=1, {max(softmax(Z[0], TEMP)):.3f} at T={TEMP}")

# demo B: keep 8 of 16 hidden neurons; error of the layer output, no retraining
DIN, H, DOUT, KEEP, NC, NT, RUNS = 8, 16, 4, 8, 64, 256, 20
sums = {"act": 0.0, "rnd": 0.0, "low": 0.0}; wins = 0
for seed in range(1, RUNS + 1):
    r = pm(seed); W1 = []; W2 = []
    for j in range(H):
        sc = 0.1 + 1.9 * r(); W1.append([(r() * 2 - 1) * sc for _ in range(DIN)])
    for k in range(DOUT): W2.append([r() * 2 - 1 for _ in range(H)])
    hid = lambda x: [max(0.0, sum(w * xi for w, xi in zip(row, x))) for row in W1]
    def draw(n): return [[r() * 2 - 1 for _ in range(DIN)] for _ in range(n)]
    Cal = draw(NC); T = draw(NT)
    score = [0.0] * H
    for x in Cal:
        for j, v in enumerate(hid(x)): score[j] += v / NC
    order = sorted(range(H), key=lambda j: -score[j])
    perm = list(range(H))
    for i in range(H - 1, 0, -1):
        j = int(r() * (i + 1)); perm[i], perm[j] = perm[j], perm[i]
    def err(kept):
        on = [False] * H
        for j in kept: on[j] = True
        num = den = 0.0
        for x in T:
            hv = hid(x)
            for k in range(DOUT):
                full = cut = 0.0
                for j in range(H):
                    t = W2[k][j] * hv[j]; full += t
                    if on[j]: cut += t
                num += (full - cut) ** 2; den += full ** 2
        return math.sqrt(num / den)
    e = {"act": err(order[:KEEP]), "rnd": err(perm[:KEEP]), "low": err(order[H - KEEP:])}
    for k in sums: sums[k] += e[k] / RUNS
    if e["act"] < e["rnd"]: wins += 1
print(f"pruning {KEEP} of {H} neurons, mean over {RUNS} networks: keep most active {sums['act'] * 100:.1f}% error, keep random {sums['rnd'] * 100:.1f}%, keep least active {sums['low'] * 100:.1f}%; most active beats random in {wins} of {RUNS}")

# cost of the teacher: forward passes on every training token, per student training FLOP (our assumption: the teacher runs live)
g_t = 1180237824 + 26047480320; g_s = 917962752 + 8324201984; g_2 = 590118912 + 2024517888
cost = lambda nt, ns: INF * nt / (SIX * ns)
print(f"teacher cost per student FLOP: Gemma 27B to 9B {cost(g_t, g_s):.2f}; Chinchilla 70B to 8B {cost(70e9, 8e9):.2f}")
fam = (4.4e17, 2.5e17, 1.2e17); scratch = sum(fam); distil = fam[0] + (fam[1] + fam[2]) / 40
print(f"family saving {scratch / distil:.2f}x, bound if extra models were free {scratch / fam[0]:.2f}x")
print(f"Gemma 2B: {2e12 / g_2:.0f} tokens per parameter, {2e12 / g_2 / RATIO:.0f}x the rule of {RATIO}")
print(f"GPU hours, reinforcement learning over on-policy distillation: {17920 / 1800:.2f}x")
