// Lesson 1.7, "Beyond AdamW": the single source of truth for every fact and number.
// Facts: saved files under sources/t1-beyond-adamw/ (README.txt says how each was saved), plus the Qwen3-8B config files saved earlier.
// tests/check-t1-beyond-adamw.mjs finds every quote below, word for word, in its saved file.
export const CHECKED = '27 Nov 2026';
const D = 't1-beyond-adamw/';
const JB = D + 'keller-jordan-muon-blog.txt', MO = D + 'arxiv-2502.16982-muon-scalable.txt', K2 = D + 'arxiv-2507.20534-kimi-k2.txt', B8 = D + 'arxiv-2110.02861-8bit-optimizers.txt', WN = D + 'arxiv-2509.02046-fantastic-optimizers.txt';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  jDef: ['Muon is an optimizer for 2D parameters of neural network hidden layers.', JB],
  jLowRank: ['they are almost low-rank matrices, with the updates for all neurons being dominated by just a few directions.', JB],
  jRare: ['We speculate that orthogonalization effectively increases the scale of other', JB],
  jOrtho: ['The function of the NS iteration is to approximately orthogonalize the update matrix', JB],
  jSvd: ['is easy to understand, but we don’t use it because it’s far too slow.', JB],
  jLoose: ['without harming the loss curve for Muon-based trainings.', JB],
  jTuned: ['We use an ad-hoc gradient based approach and end up with the coefficients', JB],
  jCoef: ['a, b, c = ( 3.4445 , - 4.7750 , 2.0315 )', JB],
  jBf16: ['Newton-Schulz iterations (Bernstein & Newhouse, 2024; Higham, 2008; Björck and Bowie, 1971; Kovarik, 1970) can be stably run in bfloat16.', JB],
  jScalars: ['scalar and vector parameters of the network, as well as the input and output layers, should be optimized by a standard method such as AdamW.', JB],
  jMem: ['Before the NS iteration is applied, Muon is just standard SGD-momentum, so it has the same memory requirement.', JB],
  jOver: ['We conclude that for typical LM training scenarios, at both the small and large scale, Muon has a FLOP overhead below 1%.', JB],
  jHours: ['Trained a 1.5B parameter transformer to GPT-2 XL level performance on HellaSwag in 10 8xH100-hours . Using AdamW to achieve the same result takes 13.3 hours.', JB],
  mTwo: ['We identify two crucial techniques for scaling up Muon: (1) adding weight decay and (2) carefully adjusting the per-parameter update scale.', MO],
  mHalf: ['Muon uses only one momentum buffer, while AdamW uses two momentum buffers.', MO],
  mAdamw: ['AdamW is used in couple with Muon to handle non-matrix based parameters, like RMSNorm, LM head, and embedding parameters.', MO],
  mRms: ['update RMS varies depending on the shape of the parameters', MO],
  mRange: ['update RMS is usually around 0.2 to 0.4.', MO],
  mReuse: ['Muon can directly reuse the learning rate and weight decay tuned for AdamW.', MO],
  mGrow: ['exceeding the high-precision range of bf16', MO],
  mTwice: ['Scaling law experiments indicate that Muon achieves ∼ 2 × computational efficiency compared to AdamW with compute optimal training.', MO],
  kLogits: ['training instability due to exploding attention logits, an issue that occurs more frequently with Muon but less with AdamW in our experiments.', K2],
  kMla: ['is not applicable to multi-head latent attention (MLA), because its Key matrices are not fully materialized during inference.', K2],
  kRun: ['K2 was pre-trained on 15.5 trillion tokens with zero loss spike.', K2],
  eBytes: ['For 32-bit states, Momentum and Adam consume 4 and 8 bytes per parameter.', B8],
  eShare: ['these optimizer states use 33-75% of the total memory footprint during training.', B8],
  eSame: ['we develop the first optimizers that use 8-bit statistics while maintaining the performance levels of using 32-bit optimizer states.', B8],
  eCut: ['Our 8-bit non-linear quantization reduces these costs to 1 GB and 2 GB.', B8],
  wBase: ['Many reported speedups of 2 × simply reflect a weak baseline.', WN],
  wCap: ['Against our well-tuned AdamW baseline, the speedup of alternative optimizers does not exceed 1.4 × ( Figure 3 ).', WN],
  wMeth: ['We estimate the speedup of different optimizers by fitting a scaling law for AdamW and then map the loss of different optimizers to the corresponding equivalent data budget.', WN],
  wKimi: ['the Kimi version utilizes a notably low learning rate for AdamW', WN],
  wEss: ['Muon’s token efficiency compared to AdamW is only 1.1 to 1.2 × .', WN],
  wDecay: ['decreasing from 1.4 × over AdamW for 0.1B parameter models to merely 1.1 × for 1.2B parameter models.', WN],
  wSmall: ['the greatest gains occur on the 130M model, after which the speedup decreases to roughly 1.3× for larger model sizes.', WN],
  wAt: ['the speedups diminish to around 1.1 × for 1.2B parameter models at 8 × Chinchilla Ratio', WN],
  wSeven: ['our scaling law predicts that Muon will result in a slightly higher loss than AdamW in the 7 B and 1 × Chinchilla regime.', WN],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  jordan: { label: 'Keller Jordan, Muon: An optimizer for hidden layers in neural networks (blog post)', url: 'https://kellerjordan.github.io/posts/muon/' },
  moonlight: { label: 'Liu et al., Muon is Scalable for LLM Training (arXiv, v1, Moonshot AI)', url: 'https://arxiv.org/abs/2502.16982' },
  k2: { label: 'Kimi Team, Kimi K2: Open Agentic Intelligence (arXiv)', url: 'https://arxiv.org/abs/2507.20534' },
  bit8: { label: 'Dettmers et al., 8-bit Optimizers via Block-wise Quantization (arXiv)', url: 'https://arxiv.org/abs/2110.02861' },
  wen: { label: 'Wen et al., Fantastic Pretraining Optimizers and Where to Find Them (arXiv)', url: 'https://arxiv.org/abs/2509.02046' },
  qwenConfig: { label: 'Qwen3-8B config.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
};

export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const f4 = (x) => x.toFixed(4);
export const fGB = (b) => `${(b / 1e9).toFixed(1)} GB`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;

// ---- our toy (ours, for teaching; no GPU, no PyTorch run) ---------------------------------------------------------------
// A 6 × 4 "update matrix" built so we know its singular values: G = sum of s_k × p_k × q_kᵀ, with p, q from Park-Miller
// (x = x × 48271 mod 2147483647) and Gram-Schmidt. Then we run the Newton-Schulz steps from the Jordan post in 64-bit.
export const TOY = { rows: 6, cols: 4, seed: 1, span: 2001, sv: [5, 1, 0.2, 0.05], eps: 1e-7 };
export const NS = { a: 3.4445, b: -4.7750, c: 2.0315, steps: 5, lo: 0.7, hi: 1.3, loose: 0.3 };   // lo, hi, loose: the band the post allows for the limit values
export const FORMULA = {
  ns: 'A = X × Xᵀ;  B = b × A + c × A × A;  X = a × X + B × X',
  poly: 'x → a × x + b × x³ + c × x⁵',
  adam: 'AdamW state = 2 numbers per weight',
  muon: 'Muon state = 1 number per weight',
  over: 'extra FLOPs ÷ training FLOPs ≤ T × m ÷ B',
  rms: 'update RMS of an orthogonal A × B matrix = 1 ÷ √max(A, B)',
  scale: 'scale = 0.2 × √max(A, B)',
};
export const CMD = { zero: 'weight_decay', mom: 'momentum', ns: 'newtonschulz5', bf16: 'bfloat16' };

export const pm = (x) => (x * 48271) % 2147483647;
export const T = (M) => M[0].map((_, j) => M.map((r) => r[j]));
export const mm = (A, B) => A.map((r) => B[0].map((_, j) => r.reduce((s, v, k) => s + v * B[k][j], 0)));
export const fro = (M) => Math.sqrt(M.reduce((s, r) => s + r.reduce((u, v) => u + v * v, 0), 0));
const gs = (vs) => { // Gram-Schmidt, in order
  const out = [];
  for (const v of vs) {
    let w = v.slice();
    for (const u of out) { const d = w.reduce((s, x, i) => s + x * u[i], 0); w = w.map((x, i) => x - d * u[i]); }
    const n = Math.sqrt(w.reduce((s, x) => s + x * x, 0)); out.push(w.map((x) => x / n));
  }
  return out;
};
export function toy() {
  let x = TOY.seed; const draw = (len) => Array.from({ length: len }, () => { x = pm(x); return (x % TOY.span) / 1000 - 1; });
  const k = TOY.sv.length, P = gs(Array.from({ length: k }, () => draw(TOY.rows))), Qv = gs(Array.from({ length: k }, () => draw(TOY.cols)));
  const G = Array.from({ length: TOY.rows }, (_, i) => Array.from({ length: TOY.cols }, (_, j) => TOY.sv.reduce((s, sv, m) => s + sv * P[m][i] * Qv[m][j], 0)));
  return { G, P, Qv };
}
// One Newton-Schulz step, as in the post (we do not transpose: A is built from the small side).
export function nsStep(X) {
  const wide = X.length > X[0].length, Y = wide ? T(X) : X;
  const A = mm(Y, T(Y)), A2 = mm(A, A);
  const B = A.map((r, i) => r.map((v, j) => NS.b * v + NS.c * A2[i][j]));
  const BX = mm(B, Y), Z = Y.map((r, i) => r.map((v, j) => NS.a * v + BX[i][j]));
  return wide ? T(Z) : Z;
}
export const poly = (x) => NS.a * x + NS.b * x ** 3 + NS.c * x ** 5;
// the singular values of X_k along p_j, q_j (a matrix step acts on each as the polynomial does)
const along = (X, P, Qv) => P.map((p, j) => p.reduce((s, pv, i) => s + pv * X[i].reduce((u, xv, c) => u + xv * Qv[j][c], 0), 0));
export const orthoErr = (X) => { const M = mm(T(X), X); return fro(M.map((r, i) => r.map((v, j) => v - (i === j ? 1 : 0)))); };
export const rmsOf = (X) => Math.sqrt(X.reduce((s, r) => s + r.reduce((u, v) => u + v * v, 0), 0) / (X.length * X[0].length));

// ---- Qwen3-8B shapes (config.json); tests compare these with the saved config and the safetensors index ---------------------
export const CFG = { hidden: 4096, inter: 12288, layers: 36, heads: 32, kv: 8, headDim: 128, vocab: 151936, tied: false, bytesBf16: 2 };
export const BATCH_TOKENS = 4194304;      // our assumption for one step's batch, in tokens (not Qwen's)
export const STATE = { adam32: 8, mom32: 4, adam8: 2 };   // bytes per parameter: the 8-bit paper's accounting for 32-bit and 8-bit states
// Speed-up of Muon-like (matrix-based) optimizers over a well-tuned AdamW, as the Wen et al. text states it (not a table in the paper;
// the rows are our collection of its stated numbers). 'claimed' is the speed-up they say many papers report.
export const SPEEDUP = [
  { model: '130M', mil: 130, x: 1.4, note: 'best matrix-based' },
  { model: '300M', mil: 300, x: 1.3, note: 'roughly' },
  { model: '520M', mil: 520, x: 1.3, note: 'roughly' },
  { model: '1.2B', mil: 1200, x: 1.1, note: 'about, at 8 x Chinchilla' },
];
export const CLAIMED = 2, CHIN = 8;
export const fx = (x) => `${x.toFixed(1)}x`;
export const JB_NUM = { muonHours: 10, adamHours: 13.3, record: '1.35x', nsSteps: 5 };

export function story() {
  const t = toy(), sv0 = TOY.sv, nrm = fro(t.G) + TOY.eps;
  let X = t.G.map((r) => r.map((v) => v / nrm));
  const rows = [{ k: 0, sv: along(X, t.P, t.Qv), err: orthoErr(X), rms: rmsOf(X) }];
  let sc = sv0.map((v) => v / nrm); const scal = [sc.slice()];
  for (let k = 1; k <= NS.steps; k++) { X = nsStep(X); sc = sc.map(poly); scal.push(sc.slice()); rows.push({ k, sv: along(X, t.P, t.Qv), err: orthoErr(X), rms: rmsOf(X) }); }
  const first = rows[0], last = rows[NS.steps];
  const spread = (r) => Math.max(...r.sv) / Math.min(...r.sv);
  const exactRms = 1 / Math.sqrt(TOY.rows);
  // Qwen3-8B parameter counts, from the config shapes
  const c = CFG, qd = c.heads * c.headDim, kd = c.kv * c.headDim;
  const attn = c.hidden * qd + 2 * c.hidden * kd + qd * c.hidden, mlp = 3 * c.hidden * c.inter;
  const perLayerMat = attn + mlp, perLayerNorm = 2 * c.hidden + 2 * c.headDim;
  const emb = c.vocab * c.hidden, mat = c.layers * perLayerMat, rest = 2 * emb + c.layers * perLayerNorm + c.hidden, total = mat + rest;
  const mem = { adamw: STATE.adam32 * total, hybrid: STATE.mom32 * mat + STATE.adam32 * rest, bit8: STATE.adam8 * total, mom: STATE.mom32 * total };
  const shapes = [['q_proj, o_proj', c.hidden, qd], ['k_proj, v_proj', kd, c.hidden], ['gate, up, down', c.inter, c.hidden]].map(([name, A, B]) => ({ name, A, B, rms: 1 / Math.sqrt(Math.max(A, B)), scale: 0.2 * Math.sqrt(Math.max(A, B)) }));
  const over = (NS.steps * c.hidden) / BATCH_TOKENS;
  return {
    rows, scal, first, last, spread, exactRms, nrm, perLayerMat, emb, mat, rest, total, matShare: mat / total, mem,
    savedHybrid: 1 - mem.hybrid / mem.adamw, shapes, over, weightsBytes: c.bytesBf16 * total,
    speed: SPEEDUP, claimed: CLAIMED, chin: CHIN, spreads: rows.map(spread), restShare: 1 - mat / total, hoursRatio: JB_NUM.adamHours / JB_NUM.muonHours, tied: c.tied,
  };
}

// The lines the Python cell prints (the test compares them with its output).
export function lines() {
  const s = story(), out = [];
  out.push(`toy ${TOY.rows} x ${TOY.cols}, singular values ${TOY.sv.join(', ')}; norm ${f4(s.nrm)}`);
  for (const r of s.rows) out.push(`NS step ${r.k}: singular values ${r.sv.map(f4).join(', ')}; error ${f4(r.err)}; spread ${f2(s.spread(r))}`);
  out.push(`orthogonal ${TOY.rows} x ${TOY.cols} update RMS = ${f4(s.exactRms)}; after step ${NS.steps} RMS = ${f4(s.last.rms)}`);
  out.push(`Qwen3-8B parameters: ${fmtInt(s.total)}; Muon matrices ${fmtInt(s.mat)} (${pct(s.matShare)}); AdamW rest ${fmtInt(s.rest)}`);
  out.push(`optimizer state (bytes): AdamW 32-bit ${fmtInt(s.mem.adamw)}; Muon + AdamW ${fmtInt(s.mem.hybrid)}; AdamW 8-bit ${fmtInt(s.mem.bit8)}`);
  out.push(`Muon FLOP overhead at most ${NS.steps} x ${CFG.hidden} / ${fmtInt(BATCH_TOKENS)} = ${pct(s.over, 2)}`);
  for (const x of s.shapes) out.push(`${x.name}: ${x.A} x ${x.B}, orthogonal RMS ${f4(x.rms)}, scale ${f2(x.scale)}`);
  return out;
}

export const WORK = {
  lead: 'Use this when you choose an optimizer for a new training run, or when optimizer memory decides how big a model fits on your GPUs.',
  rows: [
    { want: 'Know which weights an optimizer like Muon would own.', do: 'List the parameters by shape. Two-dimensional hidden matrices go to Muon; embeddings, the output layer, norms and biases stay with AdamW.', check: 'Add up both groups and confirm they equal the model total from its config.' },
    { want: 'Know what the optimizer state costs you.', do: 'Count bytes per parameter for each group (two numbers per weight for AdamW, one for Muon) and multiply by the group sizes.', check: 'Compare your sum with the optimizer memory your framework reports at the first step.' },
    { want: 'Move a tuned recipe to Muon without a new search.', do: 'Rescale each matrix update to the size AdamW updates have, so the learning rate and weight decay carry over, and keep weight decay on.', check: 'Plot the update size per matrix for a few steps; it should be similar across shapes.' },
    { want: 'Watch for the failure the big runs reported.', do: 'Log the largest attention score per layer. If it grows without bound, add a guard before the run is lost.', check: 'A flat or slowly rising maximum is fine; a steady climb is the warning.' },
    { want: 'Judge a claimed speed-up before you plan around it.', do: 'Ask which AdamW it beat and how that run was tuned. Tune your own AdamW first (learning rate, weight decay, warmup), then compare.', check: 'Give both optimizers the same tuning effort; trust the gap only if it holds against your tuned baseline.' },
  ],
};

export const DEEPER = [
  { title: 'Wen et al., Fantastic Pretraining Optimizers', url: SOURCES.wen.url, why: 'A fair comparison of ten optimizers against a tuned AdamW, and how the speed-up changes with model size.' },
  { title: 'Keller Jordan, the Muon post', url: SOURCES.jordan.url, why: 'The definition, the Newton-Schulz code, the cost analysis and the design reasoning, from the author.' },
  { title: 'Liu et al., Muon is Scalable for LLM Training', url: SOURCES.moonlight.url, why: 'Weight decay, the update-size fix, the scaling comparison with AdamW and the memory comparison.' },
  { title: 'Kimi K2 technical report', url: SOURCES.k2.url, why: 'Exploding attention scores under Muon and the QK-Clip guard used in a large run.' },
  { title: 'Dettmers et al., 8-bit Optimizers', url: SOURCES.bit8.url, why: 'How to store AdamW state in a byte per number, and the memory share optimizer state takes.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'What does Newton-Schulz do to the update matrix?',
      a: `It pushes every singular value toward the same size (the stretch of the matrix along each of its directions). In our toy the spread between the largest and smallest fell from ${f2(s.spread(s.first))} to ${f2(s.spread(s.last))} after ${NS.steps} steps (our arithmetic, 64-bit). The post puts it this way: "${say('jOrtho')}".` },
    { q: 'Why is the final toy matrix not exactly orthogonal?',
      a: `The three numbers a, b, c are tuned for speed, not for landing exactly on one. In our toy the leftover error ${f4(s.last.err)} is not zero, and the singular values sit between ${f4(Math.min(...s.last.sv))} and ${f4(Math.max(...s.last.sv))}. The post runs it in ${CMD.bf16}, where this is good enough (our reading).` },
    { q: `For Qwen3-8B, how much optimizer memory does Muon save over AdamW with 32-bit states, and why not half?`,
      a: `Muon keeps one buffer per weight instead of two, but only for the matrices, which are ${pct(s.matShare)} of the parameters. The rest still uses AdamW. Our arithmetic: ${fGB(s.mem.adamw)} for AdamW, ${fGB(s.mem.hybrid)} for the mix, a saving of ${pct(s.savedHybrid)}.` },
    { q: 'What does Muon cost in compute?',
      a: `The post bounds the extra FLOPs by T × m ÷ B. With T = ${NS.steps}, m = ${CFG.hidden} and a batch of ${fmtInt(BATCH_TOKENS)} tokens (our assumption), that is at most ${pct(s.over, 2)} (our arithmetic). The post concludes: "${say('jOver')}"` },
    { q: 'What went wrong when Muon was scaled up, and what fixed it?',
      a: `Two things were reported. Weights grew past what bf16 holds well, and weight decay fixed that (Moonlight paper). Attention scores exploded, and Kimi K2 added QK-Clip: "${say('kLogits')}"` },
  ];
}
