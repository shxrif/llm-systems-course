# The KL leash (lesson 8.14): a toy with six possible replies, standard library only.
# The reward model is right about five replies and far too generous about one that repeats praise.
# We score one reply with a KL penalty, find the best policy for several betas, compare two ways to estimate the KL
# from samples, and run training steps with a fixed and with an adaptive beta.
# It is a toy, not a language model: every number is made up by us.
import math

MUL, MOD = 48271, 2147483647                       # Park-Miller random numbers, the same as the page's
REF = [0.40, 0.25, 0.15, 0.10, 0.07, 0.03]         # the reference model's chance of each reply
PROXY = [0.5, 1.5, 1.0, 0.6, 1.2, 2.2]             # what the reward model says
TRUTH = [0.5, 1.5, 1.0, 0.6, 1.2, -1.0]            # what a careful human would say
EXPLOIT = 5                                        # the reply that repeats praise
N = len(REF)

def total(a):
    s = 0.0
    for v in a:
        s += v
    return s

def expect(p, v):
    return total([p[i] * v[i] for i in range(N)])

def kl_of(p):
    return total([p[i] * math.log(p[i] / REF[i]) if p[i] > 0 else 0 for i in range(N)])

def optimum(beta):                                  # best policy for "reward minus beta times KL"
    w = [REF[i] * math.exp(PROXY[i] / beta) for i in range(N)]
    z = total(w)
    return [x / z for x in w]

# one reply, scored token by token (made-up log-probabilities)
tokens, lp, lref, reward, beta = 20, -3.0, -3.2, 5.0, 0.1
per = round((lp - lref) * 1e9) / 1e9
kl = round(per * tokens * 1e9) / 1e9
pen = round(beta * kl * 1e9) / 1e9
net = round((reward - pen) * 1e9) / 1e9

print(f"the reference model answers with one of {N} replies; the last one repeats praise: reference {REF[EXPLOIT] * 100:.0f}%, reward model {PROXY[EXPLOIT]:.2f}, careful human {TRUTH[EXPLOIT]:.2f}")
print(f"one reply: {tokens} tokens x {per:.2f} = {kl:.2f} nats; penalty {beta} x {kl:.2f} = {pen:.2f}; net {reward:.2f} - {pen:.2f} = {net:.2f}")
print("best policy for each beta (reward model score, careful-human score, KL in nats, share on the repeated-praise reply):")
for b in (0.1, 0.3, 0.5, 1, 2, 5, 50):
    p = optimum(b)
    print(f"  beta {b}: reward model {expect(p, PROXY):.2f}, human {expect(p, TRUTH):.2f}, KL {kl_of(p):.2f}, repeated {p[EXPLOIT] * 100:.0f}%")

# two sample-based estimates of the KL, from replies the policy writes
SB, SN, x = 0.5, 2000, 7
p = optimum(SB)
k1 = k3 = 0.0
neg1 = neg3 = 0
for _ in range(SN):
    x = x * MUL % MOD
    u = x / MOD
    c, a = 0.0, 0
    while a < N - 1:
        c += p[a]
        if u < c:
            break
        a += 1
    lr = math.log(p[a] / REF[a])
    r = REF[a] / p[a]
    t3 = r - math.log(r) - 1
    k1 += lr
    k3 += t3
    neg1 += lr < 0
    neg3 += t3 < -1e-12
print(f"{SN:,} samples at beta {SB}: exact KL {kl_of(p):.2f}, mean of log-ratios {k1 / SN:.2f}, mean of the other estimate {k3 / SN:.2f}; log-ratio below zero in {neg1:,} samples, other estimate in {neg3}")

# training: gradient steps on "reward minus beta times KL"
LR, STEPS, SHOW, TARGET, GAIN, CLIP = 1, 300, [0, 10, 25, 50, 100, 300], 0.5, 0.1, 0.2

def train(b0, adaptive):
    th = [math.log(v) for v in REF]
    b = b0
    rows = []
    for s in range(STEPS + 1):
        m = max(th)
        e = [math.exp(t - m) for t in th]
        z = total(e)
        p = [v / z for v in e]
        k = kl_of(p)
        rows.append((s, k, b, expect(p, TRUTH)))
        a = [PROXY[i] - b * math.log(p[i] / REF[i]) for i in range(N)]
        ab = total([p[i] * a[i] for i in range(N)])
        th = [th[j] + LR * p[j] * (a[j] - ab) for j in range(N)]
        if adaptive:
            err = max(-CLIP, min(CLIP, (k - TARGET) / TARGET))
            b *= 1 + GAIN * err
    return rows

print("training steps shown: " + ", ".join(str(i) for i in SHOW))
for b0, adaptive in ((0.1, False), (1, False), (5, False), (0.3, True)):
    rows = train(b0, adaptive)
    name = f"adaptive, start beta {b0}, target KL {TARGET}" if adaptive else f"fixed beta {b0}"
    print(f"{name}: KL {', '.join(f'{rows[i][1]:.2f}' for i in SHOW)}; human {rows[-1][3]:.2f} at the end")
    if adaptive:
        print(f"  adaptive beta: {', '.join(f'{rows[i][2]:.2f}' for i in SHOW)}; highest KL {max(r[1] for r in rows):.2f}")

total_bytes = 16381470720                           # "total_size" in Qwen3-8B's saved weight index (BF16 files)
print(f"frozen reference copy of Qwen3-8B: {total_bytes:,} bytes = {total_bytes / 1e9:.1f} GB")
