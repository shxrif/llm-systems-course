# Features and superposition (lesson 9.10): two small demos, standard library only. Nothing is trained; the layouts are set by hand.
import math

MUL, MOD = 48271, 2147483647                      # Park-Miller random numbers, the same as the page's

def make_rng(seed):
    state = [seed]
    def r():
        state[0] = state[0] * MUL % MOD
        return state[0] / MOD
    return r

# Demo 1: random arrows in a space of d dimensions are almost at right angles (d = 4096 is Qwen3-8B's hidden size).
r = make_rng(11)
for d in (3, 64, 4096):
    vs = []
    for _ in range(40):
        v = []; n = 0.0
        for _ in range(d):
            t = 0.0
            for _ in range(12): t += r()
            g = t - 6; v.append(g); n += g * g
        ln = math.sqrt(n); vs.append([g / ln for g in v])
    tot = mx = 0.0; pairs = 0
    for i in range(40):
        for j in range(i + 1, 40):
            dot = 0.0
            for k in range(d): dot += vs[i][k] * vs[j][k]
            a = abs(dot); tot += a; mx = max(mx, a); pairs += 1
    print(f"d = {d}: mean |cosine| {tot / pairs:.3f} (1 / sqrt(d) = {1 / math.sqrt(d):.3f}), largest {mx:.3f} over {pairs} pairs")

# Demo 2: five features in two dimensions. Output = ReLU(W^T W x + b). Each feature is 0 with chance S, else uniform on [0, 1].
N, SAMPLES = 5, 1000
pent = [(math.cos(2 * math.pi * i / N), math.sin(2 * math.pi * i / N)) for i in range(N)]
print(f"pentagon cosines: neighbours {pent[0][0] * pent[1][0] + pent[0][1] * pent[1][1]:.2f}, next ones {pent[0][0] * pent[2][0] + pent[0][1] * pent[2][1]:.2f}")
ded = [(1, 0), (0, 1), (0, 0), (0, 0), (0, 0)]

def g_of(W, v):
    h0 = h1 = 0.0
    for j in range(N): h0 += W[j][0] * v[j]; h1 += W[j][1] * v[j]
    return [w[0] * h0 + w[1] * h1 for w in W]

r = make_rng(7)
for S in (0, 0.3, 0.8, 0.95):
    data = []
    for _ in range(SAMPLES):
        v = []
        for _ in range(N):
            a = r(); u = r(); v.append(0 if a < S else u)
        data.append(v)
    mean = (1 - S) / 2; B = [0, 0, mean, mean, mean]
    ld = 0.0
    for v in data:
        g = g_of(ded, v)
        for i in range(N): ld += (v[i] - max(0, g[i] + B[i])) ** 2
    ld /= SAMPLES
    gs = [g_of(pent, v) for v in data]
    best_r = best_l = float('inf')
    for a in range(14):
        c = (2 + a) / 10; c2 = c * c
        for b in range(19):
            bias = (b - 8) / 20
            lr = ll = 0.0
            for k in range(SAMPLES):
                gk = gs[k]; vk = data[k]
                for i in range(N):
                    o = c2 * gk[i] + bias; x = vk[i]
                    lr += (x - max(0, o)) ** 2; ll += (x - o) ** 2
            best_r = min(best_r, lr / SAMPLES); best_l = min(best_l, ll / SAMPLES)
    print(f"sparsity {S}: two dedicated {ld:.3f}, five arrows with ReLU {best_r:.3f}, five arrows linear {best_l:.3f}")
