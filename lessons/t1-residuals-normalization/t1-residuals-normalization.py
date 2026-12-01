# Residuals and normalization (lesson 1.10): a deep stack of blocks in four layouts, gradient sizes through depth,
# and RMSNorm on four numbers. Standard library only; no PyTorch is run here.
import math

depth, width, seed, half, eps = 100, 16, 3, 50, 1e-6
xs = [2, -4, 6, -8]
state = seed

def u():
    global state
    state = state * 48271 % 2147483647            # Park-Miller
    return state / 2147483647

def gauss():
    a = u(); b = u()
    return math.sqrt(-2 * math.log(a)) * math.cos(2 * math.pi * b)

def dot(a, b):
    s = 0
    for i in range(len(a)): s += a[i] * b[i]
    return s

Ws = []
for _ in range(depth):
    W = []
    for i in range(width):
        W.append([gauss() / math.sqrt(width) for _ in range(width)])
    Ws.append(W)
inp = [gauss() for _ in range(width)]

mv = lambda W, h: [dot(r, h) for r in W]
def mtv(W, g):
    o = [0] * len(g)
    for i in range(len(W)):
        for j in range(len(W[i])): o[j] += W[i][j] * g[i]
    return o
rms = lambda h: math.sqrt(dot(h, h) / len(h))
nrm = lambda h: math.sqrt(dot(h, h))
tanhv = lambda v: [math.tanh(x) for x in v]
add = lambda a, b: [x + y for x, y in zip(a, b)]

def norm(h, e=eps):
    r = math.sqrt(dot(h, h) / len(h) + e)
    return [v / r for v in h]

def norm_back(g, h):
    n = len(h); r = math.sqrt(dot(h, h) / n + eps); d = dot(g, h)
    return [g[j] / r - (d * h[j]) / (n * r * r * r) for j in range(n)]

def block(kind, W, h):
    if kind == 'plain':
        t = tanhv(mv(W, h)); return t, t
    if kind == 'res':
        t = tanhv(mv(W, h)); return add(h, t), t
    if kind == 'pre':
        t = tanhv(mv(W, norm(h))); return add(h, t), t
    t = tanhv(mv(W, h)); return norm(add(h, t)), t

def block_back(kind, W, h, g):
    def through(inp_, gg):
        p = mv(W, inp_)
        return mtv(W, [v * (1 - math.tanh(p[i]) * math.tanh(p[i])) for i, v in enumerate(gg)])
    if kind == 'plain': return through(h, g)
    if kind == 'res': return add(g, through(h, g))
    if kind == 'pre': return add(g, norm_back(through(norm(h), g), h))
    s = add(h, tanhv(mv(W, h))); gs = norm_back(g, s)
    return add(gs, through(h, gs))

def run(kind, zero=False):
    Wz = [[[0] * width for _ in range(width)] for _ in range(depth)] if zero else Ws
    h = inp; hs = [h]; share = []
    for l in range(depth):
        nxt, br = block(kind, Wz[l], h)
        share.append(rms(br) / rms(h)); h = nxt; hs.append(h)
    g = [1] * width; gn = [nrm(g)]
    for l in range(depth - 1, -1, -1):
        g = block_back(kind, Wz[l], hs[l], g); gn.insert(0, nrm(g))
    return hs, gn, share

f = lambda x: f"{x:.4f}"
print(f"toy: depth {depth}, width {width}, seed {seed}; loss = sum of the last vector")
names = [('plain', 'plain stack: h = F(h)'), ('res', 'residual: h = h + F(h)'), ('pre', 'pre-norm: h = h + F(norm(h))'), ('post', 'post-norm: h = norm(h + F(h))')]
shares = None
for k, name in names:
    hs, gn, share = run(k)
    if k == 'pre': shares = share
    print(f"{name}: stream RMS at blocks 1, {half}, {depth} = {f(rms(hs[1]))}, {f(rms(hs[half]))}, {f(rms(hs[depth]))}; gradient norm at block 0, {half}, {depth} = {f(gn[0])}, {f(gn[half])}, {f(gn[depth])}; first / last = {f(gn[0] / gn[depth])}")
_, gz, _ = run('res', True)
print(f"residual with every branch zero: first / last = {f(gz[0] / gz[depth])}")
print(f"pre-norm branch size / stream size: block 1 = {f(shares[0])}, block {depth} = {f(shares[-1])}")

n = len(xs); ms = dot(xs, xs) / n; y = norm(xs, 0)
print(f"RMSNorm of [{', '.join(map(str, xs))}]: mean square {f(ms)}, RMS {f(math.sqrt(ms))}, output {', '.join(map(f, y))}, output RMS {f(rms(y))}")
mean = 0
for v in xs: mean += v
mean /= n
c = [v - mean for v in xs]; spread = math.sqrt(dot(c, c) / n)
print(f"LayerNorm of the same: mean {f(mean)}, spread {f(spread)}, output {', '.join(f(v / spread) for v in c)}")
layers = 36
print(f"Qwen3-8B: {layers} layers x 2 adds = {layers * 2}; norms = {layers * 2 + 1}; norm weights = {(layers * 2 + 1) * 4096:,}")
