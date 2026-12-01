# Hooks (lesson 9.2): a tiny network with PyTorch's hook rules, and the memory bill for saved layer outputs. Standard library only.
seed, width, spread, shift, runs = 3, 4, 7, 3, 5        # Park-Miller random whole numbers, the same as the page's
x = seed
W = []
for _ in range(3):
    M = []
    for _ in range(width):
        row = []
        for _ in range(width):
            x = x * 48271 % 2147483647
            row.append(x % spread - shift)
        M.append(row)
    W.append(M)
matvec = lambda M, v: [sum(w * a for w, a in zip(r, v)) for r in M]
relu = lambda v: [max(0, a) for a in v]
vec = lambda v: '[' + ', '.join(str(a) for a in v) + ']'

class Handle:
    def __init__(self, lst, hook): self.lst, self.hook = lst, hook
    def remove(self):
        if self.hook in self.lst: self.lst.remove(self.hook)

class Mod:                                               # the call rules of torch.nn.Module
    def __init__(self, name, forward): self.name, self.forward, self.pre, self.post = name, forward, [], []
    def add_pre(self, hook, prepend=False):
        self.pre.insert(0, hook) if prepend else self.pre.append(hook); return Handle(self.pre, hook)
    def add_post(self, hook, prepend=False):
        self.post.insert(0, hook) if prepend else self.post.append(hook); return Handle(self.post, hook)
    def __call__(self, x):
        args = (x,)
        for h in list(self.pre):
            r = h(self, args)
            if r is not None: args = r if isinstance(r, tuple) else (r,)
        out = self.forward(*args)
        for h in list(self.post):
            r = h(self, args, out)
            if r is not None: out = r                    # a returned value replaces the output
        return out

def build():
    l1 = Mod('l1', lambda v: relu(matvec(W[0], v)))
    l2 = Mod('l2', lambda v: relu(matvec(W[1], v)))
    l3 = Mod('l3', lambda v: matvec(W[2], v))
    def run(v):
        h1 = l1(v); d = l2(h1)
        return l3([a + b for a, b in zip(h1, d)])        # the skip add is plain code, not a module
    return l1, l2, l3, run

l1d = lambda a, b: sum(abs(p - q) for p, q in zip(a, b))
clean_in, corrupt_in = [2, -1, 3, 1], [-1, 3, 1, 2]
l1, l2, l3, run = build()
clean, corrupt = run(clean_in), run(corrupt_in)
print(f"clean input {vec(clean_in)} gives {vec(clean)}; corrupt input {vec(corrupt_in)} gives {vec(corrupt)}; they differ by {l1d(clean, corrupt)}")

l1, l2, l3, run = build(); cache = {}
for m in (l1, l2, l3): m.add_post(lambda self, args, out: cache.__setitem__(self.name, out))
same = vec(run(clean_in)) == vec(clean)
print(f"read: l1 {vec(cache['l1'])}, l2 {vec(cache['l2'])}, l3 {vec(cache['l3'])}; output unchanged: {same}")

l1, l2, l3, run = build(); seen = []
l2.add_pre(lambda self, args: seen.append(args))
run(clean_in)
print(f"pre-hook on l2: len(args) = {len(seen[0])}, len(args[0]) = {len(seen[0][0])}")

l1, l2, l3, run = build(); l2.add_post(lambda self, args, out: [0, 0, 0, 0])
zero = run(clean_in)
print(f"replace: zero l2 gives {vec(zero)}, moved by {l1d(zero, clean)}")

l1, l2, l3, run = build(); saved = []
h = l2.add_post(lambda self, args, out: saved.append(out)); run(corrupt_in); h.remove()
l2.add_post(lambda self, args, out: saved[0])
patch = run(clean_in)
print(f"patch: l2 from the corrupt run {vec(saved[0])} gives {vec(patch)}, {l1d(patch, clean)} from clean and {l1d(patch, corrupt)} from corrupt")

l1, l2, l3, run = build(); after = []
l2.add_post(lambda self, args, out: [0, 0, 0, 0]); l2.add_post(lambda self, args, out: after.append(out)); run(clean_in)
l1, l2, l3, run = build(); before = []
l2.add_post(lambda self, args, out: [0, 0, 0, 0]); l2.add_post(lambda self, args, out: before.append(out), prepend=True); run(clean_in)
print(f"order: a capture after the zeroing hook sees {vec(after[0])}; with prepend it sees {vec(before[0])}")

l1, l2, l3, run = build(); keep = []
h = l2.add_post(lambda self, args, out: keep.append(out))
for _ in range(runs): run(clean_in)
no_remove = len(keep)
h.remove()
for _ in range(runs): run(clean_in)
print(f"handles: {no_remove} entries after {runs} runs; {len(keep)} after remove and {runs} more runs; hooks left {len(l2.post)}")

batch, ctx, emb, layers, passes = 8, 1024, 768, 12, 1000      # GPT-2 small config.json; batch is our choice
row = batch * ctx * emb
layer_b = row * 4                                              # float32
all_b = layer_b * layers
print(f"bill: {row:,} numbers = {layer_b:,} bytes per layer, {all_b:,} bytes for {layers} layers per pass")
gb = lambda b: f"{b / 1e9:.2f} GB"
print(f"kept for {passes:,} passes: {gb(all_b * passes)}; float16 {gb(all_b // 2 * passes)}; last position only {gb(all_b / ctx * passes)}")
