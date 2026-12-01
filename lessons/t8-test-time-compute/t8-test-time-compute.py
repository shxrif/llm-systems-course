# Lesson 8.22, Test-time compute: a toy with samples, a checker, a majority vote and a verifier, then the cost of N samples.
# Stdlib only. Run: python3 t8-test-time-compute.py   (change P, TPR, FPR, NS or REPS below and run again)
MUL, MOD = 48271, 2147483647              # Park-Miller random numbers, the same as in the lesson's JavaScript
NAMES = ['easy', 'fairly easy', 'middle', 'hard', 'very hard']
P = [0.8, 0.5, 0.25, 0.1, 0.02]           # chance that ONE sample is right, per difficulty group
WRONG = [0.4, 0.3, 0.2, 0.1]              # how the wrong samples spread over four wrong answers
TPR, FPR = 0.9, 0.1                       # the verifier accepts a right sample / a wrong sample with these chances
NS = [1, 4, 16, 64]
PER_BIN, REPS, SEED = 20, 50, 7

x = SEED
def nxt():
    global x
    x = x * MUL % MOD
    return x / MOD

total = PER_BIN * REPS
right = [[[0, 0, 0] for _ in NS] for _ in P]          # per group, per N: checker, vote, verifier
for rep in range(REPS):
    for b, p in enumerate(P):
        for q in range(PER_BIN):
            ans, acc = [], []
            for k in range(NS[-1]):
                u1, u2 = nxt(), nxt()
                a = 0
                if u1 >= p:
                    r = (u1 - p) / (1 - p)
                    cum = 0.0
                    a = len(WRONG)
                    for j, w in enumerate(WRONG):
                        cum += w
                        if r < cum:
                            a = j + 1
                            break
                ans.append(a)
                acc.append(u2 < (TPR if a == 0 else FPR))
            for ni, n in enumerate(NS):
                cnt = [0] * (len(WRONG) + 1)
                first = [-1] * (len(WRONG) + 1)
                anyr, pick = False, -1
                for k in range(n):
                    if ans[k] == 0:
                        anyr = True
                    cnt[ans[k]] += 1
                    if first[ans[k]] < 0:
                        first[ans[k]] = k
                    if pick < 0 and acc[k]:
                        pick = k
                best = -1
                for a in range(len(cnt)):
                    if cnt[a] > 0 and (best < 0 or cnt[a] > cnt[best] or (cnt[a] == cnt[best] and first[a] < first[best])):
                        best = a
                cell = right[b][ni]
                cell[0] += anyr
                cell[1] += best == 0
                cell[2] += (ans[0] if pick < 0 else ans[pick]) == 0

def rate(b, ni, m):
    return right[b][ni][m] / total
pc = lambda v: f"{v * 100:.1f}%"
for ni, n in enumerate(NS):
    avg = [sum(rate(b, ni, m) for b in range(len(P))) / len(P) for m in range(3)]
    print(f"{n} samples: checker {pc(avg[0])}, vote {pc(avg[1])}, verifier {pc(avg[2])}")
for b, name in enumerate(NAMES):
    ni = len(NS) - 1
    print(f"{name} at {NS[ni]} samples: checker {pc(rate(b, ni, 0))}, vote {pc(rate(b, ni, 1))}, verifier {pc(rate(b, ni, 2))}")

# The cost of N samples on Qwen3-8B and one H100 SXM: lesson 5.12's floor (the longer of the maths and the reading).
WEIGHT_BYTES = 16381470720                # "total_size" of the Qwen3-8B weight index (bfloat16 files)
VOCAB, HIDDEN, LAYERS, KV_HEADS, HEAD_DIM = 151936, 4096, 36, 8, 128        # Qwen3-8B config.json
FLOPS = 1979e12 / 2                       # H100 BF16 dense (the datasheet number is with sparsity)
BANDWIDTH = 3.35e12                       # bytes per second
PROMPT, ANSWER = 600, 500                 # tokens (lesson 5.25's chat)
CTX = PROMPT + ANSWER / 2
per_tok = 2 * KV_HEADS * HEAD_DIM * 2 * LAYERS                # bytes of K and V per token, bfloat16
params = WEIGHT_BYTES / 2
layer_params = params - VOCAB * HIDDEN * 2
for n in NS:
    compute = 2 * n * layer_params / FLOPS
    memory = (WEIGHT_BYTES + n * CTX * per_tok + n * per_tok) / BANDWIDTH
    step = max(compute, memory)
    print(f"{n} samples: step {step * 1000:.2f} ms, reply {step * ANSWER:.2f} s, {n * ANSWER * 2 * params / 1e12:.1f} TFLOP")
M = 14
for R in (0.16, 0.79, 22):
    print(f"R = {R}: {M + 3 * (M - 1) / R:.2f}x")
