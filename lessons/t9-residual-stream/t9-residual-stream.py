# The residual stream (lesson 9.8): a tiny seeded toy model, the logit lens on it, and a cut-one-write check. Standard library only.
# The toy is ours, not a trained model: 8 numbers per position, 6 tokens, 4 layers. Park-Miller random numbers, as on the page.
import math
D, LAYERS, SEED = 8, 4, 11
vocab = ['Paris', 'Rome', 'cat', 'the', 'of', 'is']
INPUT, ANSWER, DECOY = 5, 0, 1
EMBED, NOISE_ATTN, NOISE_LAST, STORE, DECOY_GAIN, READ_GAIN, CLEAN_GAIN = 0.6, 0.15, 0.1, 2.0, 1.6, 1.5, 1.0

print(f"Qwen3-8B writes: 1 + 2 x 36 = {1 + 2 * 36}; stream width 4096")

x = SEED
def nxt():
    global x
    x = x * 48271 % 2147483647
    return 2 * x / 2147483647 - 1
def vec(k): return [nxt() * k for _ in range(D)]
def dot(a, b):
    t = 0
    for i in range(len(a)): t += a[i] * b[i]
    return t
def scale(a, k): return [v * k for v in a]
def add(a, b): return [v + b[i] for i, v in enumerate(a)]
def unit(a): return scale(a, 1 / math.sqrt(dot(a, a)))
def rms(a): return math.sqrt(dot(a, a) / len(a))

U = [vec(1) for _ in vocab]                       # the unembedding, one row per token
basis = []
for row in U:                                     # Gram-Schmidt: a private direction the unembedding cannot see
    v = row[:]
    for b in basis: v = add(v, scale(b, -dot(v, b)))
    basis.append(unit(v))
r = vec(1)
for b in basis: r = add(r, scale(b, -dot(r, b)))
r_hat = unit(r)
noise = [vec(NOISE_LAST if l == LAYERS else NOISE_ATTN) for l in range(LAYERS + 1)]
U_hat = [unit(u) for u in U]

def writes(skip=()):
    zero, out = [0.0] * D, []
    h = scale(U[INPUT], EMBED)
    def put(v, i):
        nonlocal h
        w = zero[:] if i in skip else v
        out.append(w); h = add(h, w)
    put(h, 0); put(noise[0], 1); put(scale(r_hat, STORE), 2); put(noise[1], 3)
    put(scale(U_hat[DECOY], DECOY_GAIN), 4); put(noise[2], 5)
    put(add(scale(U_hat[ANSWER], READ_GAIN * dot(h, r_hat)), scale(U_hat[DECOY], -CLEAN_GAIN * dot(h, U_hat[DECOY]))), 6)
    put(noise[3], 7); put(noise[4], 8)
    return out
def stream(W, k):
    h = [0.0] * D
    for w in W[:k + 1]: h = add(h, w)
    return h
def readout(h):                                   # final norm (gain one), then the unembedding
    s = rms(h)
    return [dot(scale(h, 1 / s), u) for u in U]
def rank(lg, i): return 1 + sum(1 for v in lg if v > lg[i])
def top(lg): return vocab[lg.index(max(lg))]

W = writes()
for name, k in [('the embedding', 0), ('layer 1', 2), ('layer 2', 4), ('layer 3', 6), ('layer 4', 8)]:
    lg = readout(stream(W, k))
    print(f"lens after {name}: top {top(lg)}, rank of Paris {rank(lg, ANSWER)}, Paris minus Rome {lg[ANSWER] - lg[DECOY]:.2f}")
final = stream(W, 8); s = rms(final); lg = readout(final)
pieces = [dot(scale(w, 1 / s), U[ANSWER]) - dot(scale(w, 1 / s), U[DECOY]) for w in W]
print(f"pieces add to {sum(pieces):.3f}; the model's own Paris minus Rome is {lg[ANSWER] - lg[DECOY]:.3f}")
for label, i in [('the layer 1 MLP write', 2), ('the decoy write', 4)]:
    lg = readout(stream(writes([i]), 8))
    print(f"zero {label}: top {top(lg)}, rank of Paris {rank(lg, ANSWER)}, Paris minus Rome {lg[ANSWER] - lg[DECOY]:.3f}")
