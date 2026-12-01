# Modern MoE (lesson 2.17): count DeepSeek-V3's expert weights from its config.json, count how many expert sets a router can
# choose from, and run a small seeded router with the loss-free bias rule. Standard library only.
import math

# DeepSeek-V3 (config.json): hidden 7168, expert width 2048, 61 layers of which 3 are dense, 256 routed + 1 shared, 8 routed per token
H, FF, L, DENSE, E, K, SHARED = 7168, 2048, 61, 3, 256, 8, 1
expert = 3 * H * FF                           # gate, up and down matrices, no biases
moe = L - DENSE
stored = moe * (E + SHARED) * expert
used = moe * (K + SHARED) * expert
print(f"DeepSeek-V3: one expert {expert:,}, {moe} MoE layers, expert weights stored {stored:,}, used per token {used:,}")
print(f"paper says 671B stored and 37B used; the rest outside experts: {671e9 - stored:,.0f} from the first, {37e9 - used:,.0f} from the second")

# how many different sets of experts can the router pick? (N choose K)
print(f"sets: top-2 of 16 = {math.comb(16, 2):,}; split in 4, top-8 of 64 = {math.comb(64, 8):,}; Mixtral {math.comb(8, 2):,}; Qwen3-30B-A3B {math.comb(128, 8):,}; DeepSeek-V3 {math.comb(256, 8):,}")

# the weights on disk (safetensors counts by type in the saved model info)
disk = 3918786560 * 2 + 680571043840 * 1 + 15104 * 4
print(f"DeepSeek-V3 files hold {disk:,} bytes; one H100 shows 81559 MiB, so at least {math.ceil(disk / (81559 * 1024 * 1024))} cards for the weights alone")

# the toy router: 8 experts, 2 per token, 8-wide inputs, Park-Miller random numbers (the same as the page's)
d, TE, TK = 8, 8, 2
BATCH, STEPS, WINDOW, EARLY, SHIFT = 64, 300, 50, 10, 1.5

def vio(c):
    m = sum(c) / len(c)
    return (max(c) - m) / m                   # (busiest - even) / even

def run(u):
    x = 7
    def draw():
        nonlocal x
        x = x * 48271 % 2147483647
        return x / 2147483647 - 0.5
    W = [[draw() * 4 for _ in range(TE)] for _ in range(d)]
    b = [0.0] * TE
    early, late, per_batch = [0] * TE, [0] * TE, []
    changed = tokens = 0
    wmin, wmax = 9.0, -9.0
    even = BATCH * TK / TE
    for s in range(STEPS):
        c = [0] * TE
        for _ in range(BATCH):
            t = [draw() * 4 + SHIFT for _ in range(d)]
            lg = [sum(t[i] * W[i][e] for i in range(d)) for e in range(TE)]
            idx = sorted(range(TE), key=lambda e: -(lg[e] + b[e]))[:TK]       # the bias decides who is picked
            m = max(lg[i] for i in idx)
            ex = [math.exp(lg[i] - m) for i in idx]
            z = sum(ex)
            ws = sum(e / z for e in ex)                                      # the gate weights use the scores without it
            wmin, wmax = min(wmin, ws), max(wmax, ws)
            for e in idx:
                c[e] += 1
            if s >= STEPS - WINDOW:
                tokens += 1
                plain = sorted(range(TE), key=lambda e: -lg[e])[:TK]
                if any(e not in idx for e in plain):
                    changed += 1
        per_batch.append(vio(c))
        for e in range(TE):
            if s < EARLY:
                early[e] += c[e]
            if s >= STEPS - WINDOW:
                late[e] += c[e]
        for e in range(TE):
            b[e] += u * ((even > c[e]) - (even < c[e]))                      # b = b + u * sign(average - count)
    tail = per_batch[-WINDOW:]
    return vio(early), vio(late), sum(tail) / len(tail), changed / tokens, wmin, wmax

for u in (0, 0.01, 0.2, 3):
    e0, l0, lb, ch, wmin, wmax = run(u)
    print(f"toy rate {u}: first {EARLY} steps MaxVio {e0:.3f}, last {WINDOW} steps MaxVio {l0:.3f}, per-batch MaxVio {lb:.3f}, picks changed by the bias {ch * 100:.1f}%, gate weights sum {wmin:.3f} to {wmax:.3f}")
