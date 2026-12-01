# AWQ (lesson 5.32): the byte count of the real Qwen3-8B AWQ file, the decode floor, one hand example, and the activation-aware scaling search
# on a made-up layer. Standard library only; the layer is made up (Park-Miller random numbers, the same as the page's); nothing here ran on a GPU.

# ---- Qwen3-8B (config.json) and the real file Qwen/Qwen3-8B-AWQ (Hub listing and safetensors headers) ----------------------------
d, ffn, heads, kv_heads, head_dim, layers, vocab = 4096, 12288, 32, 8, 128, 36, 151936
mats = [(d, heads * head_dim), (d, kv_heads * head_dim), (d, kv_heads * head_dim), (heads * head_dim, d), (d, ffn), (d, ffn), (ffn, d)]   # (inputs, outputs)
lin = layers * sum(i * o for i, o in mats)
rest = (2 * vocab * d + layers * (2 * d + 2 * head_dim) + d) * 2            # embedding, output layer and norms stay in BF16
group, headers = 128, 102760                                                # headers: 8-byte length + JSON of each of the two files
codes, scales, zeros = lin * 4 // 8, lin // group * 2, lin // group * 4 // 8   # 4-bit codes, one 16-bit scale and one 4-bit zero point per group
est = codes + scales + zeros + rest + headers
real = 4853922024 + 1244659840
bf16_file = 3996250744 + 3993160032 + 3959604768 + 3187841392 + 1244659840
gptq_file = 3977460544 + 2126456480                                         # the community GPTQ file of lesson 5.31
print(f"quantized weights {lin:,}; BF16 rest (embedding, output layer, norms) {rest:,} bytes")
print(f"AWQ file estimate: codes {codes:,} + scales {scales:,} + zero points {zeros:,} + rest {rest:,} + headers {headers:,} = {est:,} bytes")
print(f"real file {real:,} bytes, estimate off by {real - est} bytes; {bf16_file / real:.2f}x smaller than the BF16 files ({bf16_file:,}); {4 + 16 / group + 4 / group:.3f} bits per quantized weight")
print(f"layers.0.mlp.up_proj: qweight [{4096}, {12288 // 8}], qzeros [{4096 // group}, {12288 // 8}], scales [{4096 // group}, {12288}]")

# decode floor: read the file, the K and V of the context, write one token's K and V, at 3.35 TB/s (a floor by our model, not a measurement; it counts every stored weight, embedding table included)
ctx, kv = 600 + 250, 2 * kv_heads * head_dim * layers * 2
def floor_ms(b): return (b + ctx * kv + kv) / 3.35e12 * 1000
bf16_weights = (lin + rest // 2) * 2
print(f"decode floor at context {ctx}: BF16 {floor_ms(bf16_weights):.2f} ms, AWQ file {floor_ms(real):.2f} ms ({floor_ms(bf16_weights) / floor_ms(real):.2f}x, {1000 / floor_ms(real):.0f} steps/s, floors by our model), GPTQ file {floor_ms(gptq_file):.2f} ms")
emb = vocab * d * 2                                                         # the embedding table, BF16
print(f"without the embedding table ({emb:,} bytes): BF16 {floor_ms(bf16_weights - emb):.2f} ms, AWQ file {floor_ms(real - emb):.2f} ms ({floor_ms(bf16_weights - emb) / floor_ms(real - emb):.2f}x)")

# ---- grid helpers: symmetric four-bit, step = absmax / 7.5, codes clamped to -8..7, round half to even ----------------------------
def qrow(row):
    am = 0.0
    for v in row: am = max(am, abs(v))
    step = am / 7.5
    return step, [min(7, max(-8, round(v / step))) * step for v in row]

# ---- one hand example: one group of eight weights, scale the fourth one up by s -------------------------------------------------
w, at, x = [0.12, -0.18, 0.07, 0.29, 0.21, -0.09, 0.15, 0.40], 3, 10
for s in [1, 1.25, 1.5, 2, 3, 4]:
    scaled = [v * s if i == at else v for i, v in enumerate(w)]
    step, vals = qrow(scaled)
    back = [v / s if i == at else v for i, v in enumerate(vals)]
    others = 0.0
    for i, b in enumerate(back):
        if i != at: others += (w[i] - b) * (w[i] - b)
    print(f"s = {s}: step {step:.4f}, worst error of the salient weight {step / 2 / s:.4f}, squared error of the other seven {others:.5f}, (w * s) * (x / s) = {scaled[at] * (x / s):.1f} against w * x = {w[at] * x:.1f}")

# ---- the made-up layer: 24 rows of 32 weights, 4 bits, one group per row; two input channels carry 10x bigger inputs ----------
state = 532
def uni():
    global state
    state = state * 48271 % 2147483647
    return state / 2147483647
def gauss():
    s = 0.0
    for _ in range(12): s += uni()
    return s - 6
IN, OUT, NCAL, NTEST, SAL, BOOST = 32, 24, 64, 64, [5, 21], 10
W = [[gauss() * 0.02 for _ in range(IN)] for _ in range(OUT)]
mag = [0.5 + 1.5 * uni() for _ in range(IN)]
for j in SAL: mag[j] *= BOOST
def draw(n): return [[gauss() * mag[j] for j in range(IN)] for _ in range(n)]
Xc = draw(NCAL); Xt = draw(NTEST)
def err(Wq, X):                                    # sum of squared output error over sum of squared output
    tot = 0.0; var = 0.0
    for xv in X:
        for r in range(OUT):
            y = 0.0; yq = 0.0
            for j in range(IN):
                y += W[r][j] * xv[j]; yq += Wq[r][j] * xv[j]
            tot += (y - yq) * (y - yq); var += y * y
    return tot / var
def awq(s):                                        # Q(W diag(s)) diag(s)^-1: the scale is folded back, so only the rounding differs
    out = []
    for row in W:
        _, v = qrow([a * b for a, b in zip(row, s)])
        out.append([a / b for a, b in zip(v, s)])
    return out
def mean_abs(rows):
    m = []
    for j in range(IN):
        t = 0.0
        for r in rows: t += abs(r[j])
        m.append(t / len(rows))
    return m
rtn = [qrow(r)[1] for r in W]
mixed = []
for row in W:
    _, v = qrow([0.0 if j in SAL else a for j, a in enumerate(row)])
    mixed.append([a if j in SAL else v[j] for j, a in enumerate(row)])
e_rtn_c, e_rtn_t = err(rtn, Xc), err(rtn, Xt)
print(f"made-up layer: {OUT} rows x {IN} inputs, {NCAL} calibration tokens, {NTEST} test tokens; inputs {SAL[0]} and {SAL[1]} are {BOOST}x bigger")
print(f"plain rounding: calibration error {e_rtn_c:.5f}, test error {e_rtn_t:.5f}")
print(f"the two big channels kept in FP16: calibration error {err(mixed, Xc):.5f}, test error {err(mixed, Xt):.5f}")
def search(stat):
    best, curve = None, []
    for i in range(20):                            # the paper's grid: 20 values of alpha from 0 to 1
        a = i / 19
        s = [m ** a for m in stat]
        e = err(awq(s), Xc)
        curve.append(e)
        if best is None or e < best[1]: best = (a, e, s)
    return best, curve
(best_a, best_c, best_s), curve = search(mean_abs(Xc))
print("calibration error for alpha = 0 to 1 in 20 steps: " + " ".join(f"{c:.5f}" for c in curve))
test_best = err(awq(best_s), Xt)
srt = sorted(best_s)
median = (srt[IN // 2 - 1] + srt[IN // 2]) / 2                              # 32 channels: the mean of the two middle ones
print(f"best alpha {best_a:.3f}: calibration error {best_c:.5f}, test error {test_best:.5f}, {test_best / e_rtn_t:.2f}x the plain-rounding error; scale of a big channel over the median scale {best_s[SAL[0]] / median:.2f}")
x0 = Xt[0]; y0 = 0.0; y1 = 0.0
for j in range(IN):
    y0 += W[0][j] * x0[j]; y1 += (W[0][j] * best_s[j]) * (x0[j] / best_s[j])
print(f"before rounding, (W s)(x / s) equals W x: {'yes' if abs(y0 - y1) < 1e-9 else 'no'}")
for sv in [1, 1.25, 1.5, 2, 3, 4, 8, 16]:
    ss = [float(sv) if j in SAL else 1.0 for j in range(IN)]
    print(f"scale only the two big channels by s = {sv}: test error {err(awq(ss), Xt):.5f}")
(wa, wc, ws), _ = search(mean_abs(W))
print(f"scaling by weight size instead: best alpha {wa:.3f}, test error {err(awq(ws), Xt):.5f} (plain rounding {e_rtn_t:.5f})")

# ---- the Qwen3-8B reasoning table (Quantization Hurts Reasoning?, Table 5): average of five benchmarks --------------------------
bf16_avg, awq4, gptq4, awq3, gptq3 = 75.8, 74.5, 74.3, 62.8, 61.3
print(f"Qwen3-8B reasoning average: BF16 {bf16_avg}, four-bit AWQ {awq4} ({awq4 - bf16_avg:+.1f}) and GPTQ {gptq4} ({gptq4 - bf16_avg:+.1f}), three-bit AWQ {awq3} ({awq3 - bf16_avg:+.1f}) and GPTQ {gptq3} ({gptq3 - bf16_avg:+.1f})")
print(f"kept of the BF16 average: four-bit AWQ {awq4 / bf16_avg:.1%}, GPTQ {gptq4 / bf16_avg:.1%}, three-bit AWQ {awq3 / bf16_avg:.1%}")
