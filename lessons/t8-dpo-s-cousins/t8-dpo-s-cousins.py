# DPO's cousins (lesson 8.18): one made-up preference pair, scored by five losses. Standard library only.
# Every log-probability here is made up by us. It is a toy, not a language model.
import math

# the pair: totals over the reply's tokens
W_TOK, W_LP, W_REF = 12, -18.0, -21.6
L_TOK, L_LP, L_REF = 40, -62.0, -60.0
BETA, TAU = 0.1, 0.1                 # DPO beta, IPO tau
SIM_BETA, GAMMA = 2, 0.5             # SimPO
LAM = 0.5                            # ORPO weight on the odds term
KTO_BETA, Z0 = 0.1, 1                # KTO (z0: a made-up KL estimate)
LAM_D, LAM_U = 1, 1

def r9(x):
    return round(x * 1e9) / 1e9

def sig(x):
    return 1 / (1 + math.exp(-x))

def nll(z):                           # -log sigmoid(z)
    return math.log1p(math.exp(-z))

def dpo_loss(d, beta=BETA):
    return nll(beta * d)

def dpo_push(d, beta=BETA):           # how hard DPO still pushes the gap up
    return sig(-beta * d)

def ipo_target(tau=TAU):
    return 1 / (2 * tau)

def ipo_loss(d, tau=TAU):
    return (d - ipo_target(tau)) ** 2

rw = r9(W_LP - W_REF)
rl = r9(L_LP - L_REF)
delta = r9(rw - rl)
avg_w, avg_l = W_LP / W_TOK, L_LP / L_TOK
z = r9(BETA * delta)
target = ipo_target()
past = r9(delta - target)
sum_gap = r9(W_LP - L_LP)
avg_gap = r9(avg_w - avg_l)
sw, sl = SIM_BETA * avg_w, SIM_BETA * avg_l
margin = r9(sw - sl)
arg = r9(margin - GAMMA)
p_w, p_l = math.exp(avg_w), math.exp(avg_l)
odds_w, odds_l = p_w / (1 - p_w), p_l / (1 - p_l)
log_or = math.log(odds_w) - math.log(odds_l)
l_or = nll(log_or)
l_sft = -avg_w
kw = sig(KTO_BETA * (rw - Z0))
kl = sig(KTO_BETA * (Z0 - rl))

print(f"one pair: winner {W_TOK} tokens, policy {W_LP:.2f}, reference {W_REF:.2f}; loser {L_TOK} tokens, policy {L_LP:.2f}, reference {L_REF:.2f}")
print(f"gap policy minus reference: winner {rw:.2f}, loser {rl:.2f}; difference {delta:.2f}")
print(f"DPO: beta {BETA} x {delta:.2f} = {z:.2f}; loss {dpo_loss(delta):.3f}; push {dpo_push(delta):.3f}")
print(f"IPO: target 1 / (2 x {TAU}) = {target:.2f}; {delta:.2f} is {past:.2f} past it; loss {ipo_loss(delta):.3f}")

print("growing gap (DPO loss, DPO push, IPO loss):")
for d in [0, 2, 5, 8, 20, 50]:
    print(f"  gap {d}: {dpo_loss(d):.3f}, {dpo_push(d):.3f}, {ipo_loss(d):.2f}")

# move the gap down each loss's slope; DPO's slope never reaches zero, IPO's does at the target
DPO_LR, IPO_LR = 10, 0.1
SHOW = [0, 10, 100, 1000, 10000]
dpo_run, ipo_run = [0.0], [0.0]
for _ in range(SHOW[-1]):
    d = dpo_run[-1]
    dpo_run.append(d + DPO_LR * BETA * dpo_push(d))
    e = ipo_run[-1]
    ipo_run.append(e - IPO_LR * 2 * (e - target))
print("steps shown: " + ", ".join(str(i) for i in SHOW))
print("DPO gap: " + ", ".join(f"{dpo_run[i]:.2f}" for i in SHOW))
print("IPO gap: " + ", ".join(f"{ipo_run[i]:.2f}" for i in SHOW))

print(f"summed log-prob: winner {W_LP:.2f}, loser {L_LP:.2f}, difference {sum_gap:.2f}; per token: winner {avg_w:.3f}, loser {avg_l:.3f}, difference {avg_gap:.3f}")
print(f"SimPO: reward winner {sw:.2f}, loser {sl:.2f}, margin {margin:.2f}, minus gamma {GAMMA} = {arg:.2f}; loss {nll(arg):.3f} ({nll(margin):.3f} without gamma)")
print(f"ORPO: chance {p_w:.3f} and {p_l:.3f}; odds {odds_w:.3f} and {odds_l:.3f}; log odds ratio {log_or:.3f}; odds loss {l_or:.3f}; reading loss {l_sft:.3f}; total {l_sft + LAM * l_or:.3f} at lambda {LAM}")
print(f"KTO: winner alone {kw:.3f} so loss {LAM_D * (1 - kw):.3f}; loser alone {kl:.3f} so loss {LAM_U * (1 - kl):.3f}")

# KTO weights: how much each kind of example counts
for lam_d, lam_u in [(1, 1), (10, 1), (15, 1), (13.33, 1)]:
    n_d, n_u = 100, 1000
    print(f"  weights {lam_d} and {lam_u} with {n_d} good and {n_u} bad: ratio {(lam_d * n_d) / (lam_u * n_u):.2f}")

TOTAL_BYTES = 16381470720            # saved Qwen3-8B weight files (bfloat16), from the model's own index
print(f"frozen reference copy of Qwen3-8B: {TOTAL_BYTES:,} bytes = {TOTAL_BYTES / 1e9:.1f} GB; forward passes per batch: 4 with a reference, 2 without")
