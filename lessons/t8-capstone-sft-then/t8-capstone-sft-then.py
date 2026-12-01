# Capstone SFT then DPO (lesson 8.27): the memory bill on one H100, then a seeded paired evaluation of two models on the same
# made-up problems. Standard library only. Nothing here ran on a GPU; the problems and chances are made up.
import math

# ---- memory (our arithmetic) ----
layers, hidden, heads, kv_heads, head_dim, inter, vocab = 36, 4096, 32, 8, 128, 12288, 151936
weight_bytes = 16381470720          # Qwen3-8B, BF16, from the safetensors index
rank, gpu_gb = 16, 80
pairs_per_step, max_len, logit_bytes = 4, 1024, 2
q, kv = heads * head_dim, kv_heads * head_dim
mods = [(hidden, q), (hidden, kv), (hidden, kv), (q, hidden), (hidden, inter), (hidden, inter), (inter, hidden)]
na = layers * sum(rank * (i + o) for i, o in mods)            # adapter numbers: B (out x r) and A (r x in) per wrapped layer
per_number = 4 * (1 + 1 + 2)                                  # fp32 weight + gradient + two Adam numbers
adapter_state = na * per_number
tokens = pairs_per_step * 2 * max_len
logits = tokens * vocab * logit_bytes
card = gpu_gb * 1e9
sft = weight_bytes + adapter_state
dpo = sft + logits
dpo_copy = weight_bytes + dpo
gb = lambda b: '%.2f GB' % (b / 1e9)
print('weights %s; adapter at rank %d on all linear layers: %s numbers, state %s' % (gb(weight_bytes), rank, format(na, ','), gb(adapter_state)))
print('SFT step before activations: %s, %.1f%% of the card' % (gb(sft), sft / card * 100))
print('DPO step: %d sequences of up to %d tokens, one BF16 copy of the logits %s; total %s, %.1f%% of the card' % (tokens // max_len, max_len, gb(logits), gb(dpo), dpo / card * 100))
print('with a second full copy as the reference: %s, %.1f%% of the card' % (gb(dpo_copy), dpo_copy / card * 100))

# ---- the toy evaluation ----
n, seed, base, spread, gain_t, gain_g, many, reruns, z = 164, 7, 0.15, 0.7, 0.05, -0.02, 10, 200, 1.96

def rng(s):
    x = [s]
    def nxt():
        x[0] = x[0] * 48271 % 2147483647
        return x[0]
    for _ in range(20): nxt()
    return lambda: (nxt() % 1000000) / 1000000

def total(a):
    t = 0.0
    for v in a: t += v
    return t
def mean(a): return total(a) / len(a)
def var(a):
    m = mean(a)
    return total([(v - m) * (v - m) for v in a]) / (len(a) - 1)
clip = lambda p: min(1, max(0, p))

def evalpair(pa, pb, k, s):
    u = rng(s); a = []; b = []
    for i in range(len(pa)):
        ca = cb = 0
        for _ in range(k): ca += 1 if u() < pa[i] else 0
        for _ in range(k): cb += 1 if u() < pb[i] else 0
        a.append(ca / k); b.append(cb / k)
    m = len(a); d = [b[i] - a[i] for i in range(m)]; diff = mean(d)
    se_un = math.sqrt(var(a) / m + var(b) / m); se_p = math.sqrt(var(d) / m)
    return dict(ma=mean(a), mb=mean(b), diff=diff, se_un=se_un, se_p=se_p, lo=diff - z * se_p, hi=diff + z * se_p,
                only_b=len([v for v in d if v > 0]), only_a=len([v for v in d if v < 0]))

u = rng(seed)
draw = lambda: base + spread * u()
target = [draw() for _ in range(n)]; guard = [draw() for _ in range(n)]
pb_t = [clip(p + gain_t) for p in target]; pb_g = [clip(p + gain_g) for p in guard]

pts = lambda x, d=1: ('+' if x >= 0 else '−') + ('%.*f' % (d, abs(x * 100)))
pc = lambda x: '%.1f%%' % (x * 100)
def report(name, r, k):
    print('%s, %d sample%s per problem: SFT %s, DPO %s, difference %s points, 95%% paired interval %s to %s' % (name, k, '' if k == 1 else 's', pc(r['ma']), pc(r['mb']), pts(r['diff']), pts(r['lo']), pts(r['hi'])))
one = evalpair(target, pb_t, 1, 11)
report('target set', one, 1)
print('standard error: unpaired %.2f points, paired %.2f points; DPO only solved %d, SFT only solved %d' % (one['se_un'] * 100, one['se_p'] * 100, one['only_b'], one['only_a']))
report('guard set', evalpair(guard, pb_g, 1, 13), 1)
mn = evalpair(target, pb_t, many, 17)
report('target set', mn, many)
print('standard error: unpaired %.2f points, paired %.2f points' % (mn['se_un'] * 100, mn['se_p'] * 100))

rs = [evalpair(target, pb_t, 1, 1000 + r) for r in range(reruns)]
rm = [evalpair(target, pb_t, many, 1000 + r) for r in range(reruns)]
ds = [r['diff'] for r in rs]
print('%d reruns, one sample: difference from %s to %s points; proved better in %d, wrong sign in %d' % (reruns, pts(min(ds)), pts(max(ds)), len([r for r in rs if r['lo'] > 0]), len([r for r in rs if r['diff'] < 0])))
print('%d reruns, %d samples: proved better in %d' % (reruns, many, len([r for r in rm if r['lo'] > 0])))
