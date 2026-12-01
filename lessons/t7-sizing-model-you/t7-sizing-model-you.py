# Sizing a model you will serve (lesson 7.13): when serving passes training, and the cheapest model at a fixed loss. Standard library only.
import math
SIX, INF = 6, 2                                            # FLOPs per parameter per token: training, serving
E, A, B, ALPHA, BETA = 1.69, 406.4, 410.7, 0.34, 0.28      # Chinchilla's fitted loss surface, as printed (lesson 7.5)
loss = lambda n, d: E + A / n ** ALPHA + B / d ** BETA
l = loss(70e9, 1.4e12)                                     # the loss of Chinchilla 70B on 1.4e12 tokens
n_min = (A / (l - E)) ** (1 / ALPHA)                       # below this size no data amount reaches loss l
d_train = lambda n: (B / (l - E - A / n ** ALPHA)) ** (1 / BETA)
cost = lambda n, demand: SIX * n * d_train(n) + INF * n * demand

def solve(demand):                                         # golden-section search over ln N
    a, b, g = math.log(n_min * 1.0001), math.log(1e13), (math.sqrt(5) - 1) / 2
    for _ in range(120):
        c, d = b - g * (b - a), a + g * (b - a)
        if cost(math.exp(c), demand) < cost(math.exp(d), demand): b = d
        else: a = c
    return math.exp((a + b) / 2)

T, M = 1e12, 1e9
real = (("Chinchilla 70B", 1.4e12), ("Llama 2 7B", 2e12), ("Llama 3 8B", 15e12))
print("break-even served tokens (3 x training tokens): " + "; ".join(f"{name} {SIX / INF * d:.2e}" for name, d in real))
n0 = solve(0); d0 = d_train(n0)
print(f"target loss {l:.4f}; train-only optimum {n0 / M:.2f}B parameters on {d0 / T:.2f}T tokens ({d0 / n0:.0f} tokens per parameter)")
def row(prefix, demand, w, word):
    n = solve(demand * w); d = d_train(n)
    best = cost(n, demand * w); base = cost(n0, demand * w)
    print(f"{prefix}served {demand / T:.0f}T tokens: {n / M:.2f}B parameters on {d / T:.2f}T tokens ({d / n:.0f} per parameter), {(1 - best / base) * 100:.1f}% {word} than the train-only optimum")
for demand in (1e12, 1e13, 1e14): row("", demand, 1, "fewer FLOPs")
w = 0.4 / 0.1                                              # training utilization / assumed serving utilization
for demand in (1e12, 1e13, 1e14): row(f"weight {w:g}, ", demand, w, "less cost")
for m in (0.4, 0.1, 0.05):
    print(f"serving utilization {m:.2f}: dollar break-even at {SIX / INF * 1.4e12 * m / 0.4 / T:.2f}T served tokens")
for sized in (0, 1e13, 1e14):
    for actual in (1e12, 1e14):
        extra = cost(solve(sized), actual) / cost(solve(actual), actual) - 1
        print(f"sized for {sized / T:.0f}T, demand {actual / T:.0f}T: {extra * 100:.1f}% more FLOPs than the best size")
