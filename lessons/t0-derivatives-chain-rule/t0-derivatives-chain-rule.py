# Derivatives and the chain rule (lesson 0.3): a chain of four small steps, the chain-rule slope, and nudge estimates. Standard library only.
x, w1, w2, t = 2, 0.6, 0.75, 1.5            # our toy numbers

def run(w1=w1, w2=w2):
    a = w1 * x; s = a * a; o = w2 * s; e = o - t
    return a, s, o, e, e * e                 # the four steps, then the loss

a, s, o, e, L = run()
print(f"forward: a = {a:.2f}, s = {s:.2f}, o = {o:.2f}, loss = {L:.4f}")

d_o, d_s, d_a, d_w = 2 * e, w2, 2 * a, x     # the slope of each step on its own
slope = d_o * d_s * d_a * d_w                # the chain rule: multiply them
slope_w2 = d_o * s                           # the same first factor serves w2 too
print(f"local slopes: dL/do = {d_o:.4f}, do/ds = {d_s:.4f}, ds/da = {d_a:.4f}, da/dw1 = {d_w:.4f}")
print(f"chain rule: dL/dw1 = {slope:.4f}, dL/dw2 = {slope_w2:.4f}")

nudge = 0.01
moved = run(w1 + nudge)[4] - L
print(f"nudge w1 by {nudge}: loss moves by {moved:.4f}; slope x nudge predicts {slope * nudge:.4f}")

a0 = 1.2
for d in (0.1, 0.01, 0.001):
    print(f"nudge {d} at a = {a0}: ratio {((a0 + d) * (a0 + d) - a0 * a0) / d:.3f} (slope {2 * a0:.3f})")

def sci(v):                                   # 1.23e-05 style
    return f"{v:.2e}"
for k in range(1, 13):
    h = 1 / 10 ** k
    fwd = (run(w1 + h)[4] - L) / h
    cen = (run(w1 + h)[4] - run(w1 - h)[4]) / (2 * h)
    print(f"h = 1e-{k}: forward error {sci(abs(fwd - slope))}, central error {sci(abs(cen - slope))}")

layers = 36                                   # num_hidden_layers in Qwen3-8B's config.json
for f in (0.9, 1.1):
    print(f"{layers} layers at {f} each: {f ** layers:.4f}")

print(f"Qwen3-8B numbers: {16381470720 // 2:,}")   # total_size in its weight index, 2 bytes per BF16 number
