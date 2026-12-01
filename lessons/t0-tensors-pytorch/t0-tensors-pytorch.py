# Tensors in PyTorch (lesson 0.10): our own toy versions of a strided tensor, autograd, no_grad and a forward hook,
# plus the size of Qwen3-8B's embedding table. Standard library only. This is not PyTorch code.
x = 7                                    # Park-Miller random numbers, the same as the page's
storage = []
for _ in range(6):
    x = x * 48271 % 2147483647
    storage.append(x % 10)
print(f"storage (seed 7): {storage}")

def default_strides(shape):
    out = []
    for i in range(len(shape)):
        n = 1
        for d in shape[i + 1:]: n *= d
        out.append(n)
    return tuple(out)
def at(t, i, j): return t[0][i * t[2][0] + j * t[2][1]]
def rows(t): return [[at(t, i, j) for j in range(t[1][1])] for i in range(t[1][0])]
def contig(t): return t[2] == default_strides(t[1])
def show(t): return "[" + ", ".join("[" + ", ".join(map(str, r)) + "]" for r in rows(t)) + "]"

a = (storage, (2, 3), default_strides((2, 3)))
print(f"tensor: shape {a[1]}, strides {a[2]}, contiguous {contig(a)}, rows {show(a)}")
t = (storage, (a[1][1], a[1][0]), (a[2][1], a[2][0]))
print(f"transpose: shape {t[1]}, strides {t[2]}, contiguous {contig(t)}, same storage {t[0] is a[0]}, rows {show(t)}")
v = (storage, (3, 2), default_strides((3, 2)))
print(f"view as (3, 2): strides {v[2]}, contiguous {contig(v)}, rows {show(v)}")

grad_on = True
class V:
    def __init__(self, data, req=False):
        self.data = data; self.req = req; self.grad = 0.0; self.parents = []; self.back = None
def make(data, parents, back):
    req = grad_on and any(p.req for p in parents)
    v = V(data, req)
    if req: v.parents = parents; v.back = back
    return v
def add(p, q):
    def b(o):
        if p.req: p.grad += o.grad
        if q.req: q.grad += o.grad
    return make(p.data + q.data, [p, q], b)
def mul(p, q):
    def b(o):
        if p.req: p.grad += o.grad * q.data
        if q.req: q.grad += o.grad * p.data
    return make(p.data * q.data, [p, q], b)
def loss_of(w1, w2):                      # loss = (w1 - 3)^2 + 10 * (w2 + 1)^2, the bowl of lesson 0.4
    t1 = add(w1, V(-3)); t2 = add(w2, V(1))
    return add(mul(t1, t1), mul(V(10), mul(t2, t2)))
def ops_in(root):
    seen = set(); n = [0]
    def walk(u):
        if id(u) in seen: return
        seen.add(id(u))
        if u.back: n[0] += 1
        for p in u.parents: walk(p)
    walk(root); return n[0]
def backward(root):
    order = []; seen = set()
    def topo(u):
        if id(u) in seen: return
        seen.add(id(u))
        for p in u.parents: topo(p)
        order.append(u)
    topo(root); root.grad = 1.0
    for u in reversed(order):
        if u.back: u.back(u)

w1 = V(0, True); w2 = V(0, True)
l = loss_of(w1, w2)
print(f"forward at (0, 0): loss {l.data:.2f}, operations recorded {ops_in(l)}")
backward(l)
print(f"after one backward: w.grad = ({w1.grad:.2f}, {w2.grad:.2f})")
backward(loss_of(w1, w2))
print(f"after a second backward without zeroing: w.grad = ({w1.grad:.2f}, {w2.grad:.2f})")
w1.grad = 0.0; w2.grad = 0.0
backward(loss_of(w1, w2))
print(f"after zeroing, then backward: w.grad = ({w1.grad:.2f}, {w2.grad:.2f})")
grad_on = False                           # no_grad: the update and the check are not recorded
w1.data -= 0.05 * w1.grad; w2.data -= 0.05 * w2.grad
after = loss_of(w1, w2)
grad_on = True
print(f"update under no_grad at lr 0.05: w = ({w1.data:.2f}, {w2.data:.2f}), loss {after.data:.2f}, operations recorded {ops_in(after)}, requires grad {after.req}")

hooks = []
def forward(xx): return 2 * xx + 1
def call(xx):
    out = forward(xx)
    for h in hooks:
        r = h(xx, out)
        if r is not None: out = r
    return out
saw = []
hooks.append(lambda xx, out: saw.append(out))   # watch: returns nothing
hooks.append(lambda xx, out: out * 10)          # change: returns a new output
got = call(3)
print(f"forward hook: forward gave {forward(3)}, first hook saw {saw[0]}, caller got {got}")

vocab, hidden = 151936, 4096
table = vocab * hidden
print(f"Qwen3-8B embedding table: ({vocab}, {hidden}) = {table:,} numbers, {table * 2:,} bytes in BF16")
