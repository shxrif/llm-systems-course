// Lesson 1.13, "Stability by design": the single source of truth for every fact and number.
// Facts: saved files under sources/ (sources/t1-stability-by-design/README.txt says how each was saved).
// tests/check-t1-stability-by-design.mjs finds every quote below, word for word, in its saved file.
// Our running example is lesson 1.8's: Adam on four weights with seeded noise (imported, not edited).
import { CFG, pm, mult } from '../t1-warmup-schedules/math.js';

export const CHECKED = '27 Nov 2026';
const D = 't1-stability-by-design/';
const PALM = D + 'arxiv-2204.02311-palm.txt', VIT = D + 'arxiv-2302.05442-dehghani-vit22b.txt', WORT = D + 'arxiv-2309.14322-wortsman-small-proxies.txt';
const OLMO = D + 'arxiv-2501.00656-olmo2.txt', CLIP = D + 'pytorch-2.9-clip_grad_norm.txt';
const SMOL = 't1-warmup-schedules/smol-training-playbook.txt', QCODE = 't1-residuals-normalization/transformers-v4.57.0-modeling_qwen3.py';
const KIMI = D + 'arxiv-2507.20534-kimi-k2.txt';
const ADAMW = 't1-adam-adamw/pytorch-2.9-optim-AdamW.txt';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  palmSpikes: ['we observed spikes in the loss roughly 20 times during training, despite the fact that gradient clipping was enabled.', PALM],
  palmRewind: ['We re-started training from a checkpoint roughly 100 steps before the spike started, and skipped roughly 200–500 data batches, which cover the batches that were seen before and during the spike.', PALM],
  palmCombo: ['spikes only occur due to the combination of specific data batches with a particular model parameter state.', PALM],
  palmZ: ['which we found increases the stability of training.', PALM],
  smolKinds: ['Recoverable spikes: These may recover either quickly (immediately after the spike) or slowly (requiring several more training steps to return to the pre-spike trajectory). You can usually continue training through them.', SMOL],
  smolSlow: ['If recovery is very slow, you can try rewinding to a previous checkpoint to skip problematic batches.', SMOL],
  smolNon: ['Non-recoverable spikes: With these, the model either diverges or plateaus at worse performance than before the spike.', SMOL],
  smolMore: ['They require more significant intervention than simply rewinding to a previous checkpoint.', SMOL],
  smolSkip: ['Skip problematic batches: Rewind to before the spike and skip the problematic batches. This is the most common fix for spikes.', SMOL],
  smolClip: ['Tighten gradient clipping: Reduce the gradient norm threshold temporarily.', SMOL],
  smolKit: ['Z-loss regularization keeps output logits from growing too large without affecting performance. Excluding embeddings from weight decay also helps.', SMOL],
  smolMarin: ['the Marin team found that it can even be applied mid-run to fix divergence issues.', SMOL],
  smolNoZ: ['For SmolLM3, we ended up not using it because our Z-loss implementation introduced some training overhead that we hadn’t optimized by the time we started training.', SMOL],
  smolZAbl: ['The ablation results on our 1B model show that adding Z-loss doesn’t impact the training loss or downstream performance.', SMOL],
  smolQkLong: ['However, B. Yang et al. (2025) found that QK-norm degrades performance on long context tasks.', SMOL],
  smolNoQk: ['For this reason, we didn’t use QK-norm in SmolLM3.', SMOL],
  smolSmall: ['(Additionally, as a small 3B-parameter model, it faces less risk of training instability compared to the larger models where QK-norm has proven most beneficial.)', SMOL],
  vitCause: ['It was caused by extremely large values in attention logits, which lead to (almost one-hot) attention weights with near-zero entropy.', VIT],
  vitFix: ['applies LayerNorm ( Ba et al., 2016 ) to the queries and keys before the dot-product attention computation.', VIT],
  vitGrow: ['Without normalization, attention logits quickly grow to over 50000 in magnitude, resulting in one-hot attention weights after the softmax, and subsequently unstable training losses and gradients.', VIT],
  wortDiverge: ['This instability occurs when the logits diverge and become very negative', WORT],
  wortFix: ['we find that instability related to output logit divergence occurs in models with no weight decay regardless of scale, and z-loss resolves this instability.', WORT],
  olmoQk: ['we normalize the key and query projections with RMSNorm before calculating attention. This avoids attention logits being too large, which can lead to training loss divergence.', OLMO],
  olmoZ: ['we adopt z-loss regularization, as it has been empirically shown to improve run stability.', OLMO],
  olmoWd: ['This regularization term discourages parameters from growing too large, but in the case of token embeddings it overshoots the mark and results in very small embeddings.', OLMO],
  olmoNorm: ['Weight decay applied to token embeddings leads to a gradual decrease in the embedding norm and a corresponding increase in the gradient norm.', OLMO],
  olmoSpike: ['Decaying embeddings also has a modest negative impact on stability, producing more spikes than a comparable run without (spike scores of 0.16 and 0.092 respectively).', OLMO],
  olmoOff: ['we simply turn off weight decay for embeddings and observe that embedding norms settle in a healthy region as training progresses.', OLMO],
  kimiWhy: ['training instability due to exploding attention logits, an issue that occurs more frequently with Muon but less with AdamW in our experiments.', KIMI],
  kimiSoft: ['logit soft-cap [ 70 ] directly clips the attention logits, but the dot products between queries and keys can still grow excessively before capping is applied.', KIMI],
  kimiNoQkNorm: ['Query-Key Normalization (QK-Norm) [ 12 , 82 ] is not applicable to multi-head latent attention (MLA), because its Key matrices are not fully materialized during inference.', KIMI],
  kimiClip: ['QK-Clip works by rescaling the query and key projection weights post-update to bound the growth of attention logits.', KIMI],
  kimiNoChange: ['this operation does not alter the forward/backward computation in the current step', KIMI],
  kimiSubset: ['only a small subset of heads exhibit exploding logits.', KIMI],
  kimiPerHead: ['we determine a per-head scaling factor', KIMI],
  qwenQ: ['self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)', QCODE],
  qwenK: ['self.k_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)', QCODE],
  qwenUse: ['query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)', QCODE],
  clipDoc: ['Clip the gradient norm of an iterable of parameters.', CLIP],
  clipNorm: ['The norm is computed over the norms of the individual gradients of all parameters, as if the norms of the individual gradients were concatenated into a single vector.', CLIP],
  groups: ['iterable of parameters or named_parameters to optimize or iterable of dicts defining parameter groups.', ADAMW],
  wdDefault: ['weight_decay ( float , optional ) – weight decay coefficient (default: 1e-2)', ADAMW],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  palm: { label: 'Chowdhery et al., PaLM: Scaling Language Modeling with Pathways (arXiv 2204.02311)', url: 'https://arxiv.org/abs/2204.02311' },
  vit: { label: 'Dehghani et al., Scaling Vision Transformers to 22 Billion Parameters (arXiv 2302.05442)', url: 'https://arxiv.org/abs/2302.05442' },
  wortsman: { label: 'Wortsman et al., Small-scale proxies for large-scale Transformer training instabilities (arXiv 2309.14322, version 2)', url: 'https://arxiv.org/abs/2309.14322' },
  olmo: { label: 'OLMo et al., 2 OLMo 2 Furious (arXiv 2501.00656)', url: 'https://arxiv.org/abs/2501.00656' },
  smol: { label: 'Hugging Face, The Smol Training Playbook (web page)', url: 'https://huggingfacetb-smol-training-playbook.hf.space/' },
  kimi: { label: 'Kimi Team, Kimi K2: Open Agentic Intelligence (arXiv 2507.20534)', url: 'https://arxiv.org/abs/2507.20534' },
  qwenCode: { label: 'Hugging Face Transformers v4.57.0, models/qwen3/modeling_qwen3.py', url: 'https://github.com/huggingface/transformers/blob/v4.57.0/src/transformers/models/qwen3/modeling_qwen3.py' },
  qwenConfig: { label: 'Qwen3-8B config.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
  clip: { label: 'PyTorch 2.9 documentation, torch.nn.utils.clip_grad_norm_', url: 'https://docs.pytorch.org/docs/2.9/generated/torch.nn.utils.clip_grad_norm_.html' },
  adamw: { label: 'PyTorch 2.9 documentation, AdamW', url: 'https://docs.pytorch.org/docs/2.9/generated/torch.optim.AdamW.html' },
};

export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const f4 = (x) => x.toFixed(4);
export const f6 = (x) => x.toFixed(6);
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;

// ---- numbers from the Qwen3-8B config (the test checks each against sources/Qwen_Qwen3-8B-config.json) ----------------
export const QW = { headDim: 128, layers: 36, vocab: 151936, hidden: 4096, heads: 32, eps: 1e-6 };
export const QW_NORM_PER_LAYER = 2;   // q_norm and k_norm, each with one weight per head dimension (modeling_qwen3.py)

// ---- toy 1: QK-norm. Attention logits from seeded random vectors whose size we scale (as if the weights had grown) -------
// One query and `keys` keys per trial, entries uniform in [-1, 1]; the logit is q·k ÷ √d; "normalised" divides each vector by its
// root-mean-square first (RMSNorm without a learned gain: our simplification).
export const QK = { keys: 32, trials: 200, scales: [1, 4, 16, 64], seed: 3 };
const u01 = (x) => (x % 2001) / 1000 - 1;
export function qk() {
  const d = QW.headDim, rows = [];
  for (const s of QK.scales) {
    let x = QK.seed;   // the same vectors for every scale, the same in Python
    const acc = { plainLogit: 0, plainMax: 0, normLogit: 0, normMax: 0 };
    for (let n = 0; n < QK.trials; n++) {
      const vec = () => { const v = []; for (let i = 0; i < d; i++) { x = pm(x); v.push(u01(x)); } return v; };
      const q = vec(), ks = []; for (let j = 0; j < QK.keys; j++) ks.push(vec());
      const go = (normalise) => {
        const scaled = (v) => v.map((a) => a * s);
        const prep = (v) => { const u = scaled(v); if (!normalise) return u; const r = Math.sqrt(u.reduce((a, b2) => a + b2 * b2, 0) / d + QW.eps); return u.map((a) => a / r); };
        const qq = prep(q);
        const logits = ks.map((k) => {
          const kk = prep(k);
          let dot = 0; for (let i = 0; i < d; i++) dot += qq[i] * kk[i];
          return dot / Math.sqrt(d);
        });
        const top = Math.max(...logits), den = logits.reduce((a, l) => a + Math.exp(l - top), 0);
        return { top, maxW: 1 / den };
      };
      const p = go(false), r = go(true);
      acc.plainLogit += p.top; acc.plainMax += p.maxW; acc.normLogit += r.top; acc.normMax += r.maxW;
    }
    rows.push({ s, plainLogit: acc.plainLogit / QK.trials, plainMax: acc.plainMax / QK.trials, normLogit: acc.normLogit / QK.trials, normMax: acc.normMax / QK.trials });
  }
  return rows;
}

// ---- toy 2: z-loss. Cross-entropy cannot see a shift added to every score; log Z can ------------------------------------
export const ZL = { vocab: 16, seed: 5, target: 0, lambda: 0.0001, shifts: [0, 20, -20] };
export function zloss() {
  let x = ZL.seed; const base = []; for (let i = 0; i < ZL.vocab; i++) { x = pm(x); base.push((x % 4001) / 1000 - 2); }
  return ZL.shifts.map((c) => {
    const l = base.map((b) => b + c), top = Math.max(...l), logZ = top + Math.log(l.reduce((a, v) => a + Math.exp(v - top), 0));
    return { c, logZ, ce: logZ - l[ZL.target], pen: ZL.lambda * logZ * logZ, push: 2 * ZL.lambda * logZ };
  });
}
export const OLMO_Z = { text: 0.0001, table: 0.00001 };   // 2 OLMo 2 Furious: section 3.3.3 says one, its Table 1 says the other

// ---- toy 3: weight decay on a token row that gets no gradient -----------------------------------------------------------
export const ED = { lr: 0.0005, wd: 0.1, steps: [1000, 10000, 100000] };   // lr 5e-4 is one of the Smol playbook's learning-rate runs; 0.1 is OLMo's decay
export function decay() {
  const keep = 1 - ED.lr * ED.wd;
  return { keep, half: Math.log(0.5) / Math.log(keep), rows: ED.steps.map((n) => { const r = Math.pow(keep, n); return { n, norm: r, grad: 1 / r }; }) };
}
export const tableParams = () => QW.vocab * QW.hidden;
export const normParams = () => QW_NORM_PER_LAYER * QW.headDim * QW.layers;

// ---- toy 4: a bad batch hits the Adam toy of lesson 1.8, then four treatments ---------------------------------------------
// Same four weights, WSD schedule, 400 steps, 8 seeds. At step `at`, `len` batches arrive with noise `F` times larger.
export const SP = { at: 150, len: 3, F: 1000, clip: 5, ck: 50, back: 2 };
export function spikeRun({ seed, spike = true, clip = 0, skip = false }) {
  const { H, start, sigma, peak, b1, b2, eps, T } = CFG;
  let x = seed; const w = H.map(() => start), m = H.map(() => 0), v = H.map(() => 0), L = [];
  for (let t = 1; t <= T; t++) {
    const lr = peak * mult('wsd', t - 1, T);
    const bad = spike && t >= SP.at && t < SP.at + SP.len;
    if (spike && skip && t === SP.at) for (let k = 0; k < SP.len * H.length; k++) x = pm(x);   // the bad batches are read and thrown away
    const sc = bad && !skip ? SP.F : 1;
    let g = H.map((h, i) => { x = pm(x); return h * w[i] + sigma * sc * u01(x); });
    if (clip) { const n = Math.sqrt(g.reduce((a, b) => a + b * b, 0)); if (n > clip) g = g.map((a) => (a * clip) / n); }
    for (let i = 0; i < H.length; i++) {
      m[i] = b1 * m[i] + (1 - b1) * g[i]; v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i];
      w[i] = w[i] - lr * (m[i] / (1 - b1 ** t)) / (Math.sqrt(v[i] / (1 - b2 ** t)) + eps);
    }
    L.push(H.reduce((a, h, i) => a + 0.5 * h * w[i] * w[i], 0) / H.length);
  }
  return L;
}
const meanCurve = (opts) => { const all = CFG.seeds.map((seed) => spikeRun({ seed, ...opts })); return all[0].map((_, i) => all.reduce((a, l) => a + l[i], 0) / all.length); };
const tailMean = (c) => c.slice(-CFG.tail).reduce((a, b) => a + b, 0) / CFG.tail;
export function spikes() {
  const clean = meanCurve({ spike: false }), cleanClip = meanCurve({ spike: false, clip: SP.clip });
  const treat = (name, opts, base) => {
    const c = meanCurve(opts); let back = null;
    for (let i = SP.at; i < c.length; i++) if (c[i] <= SP.back * base[i]) { back = i + 1 - SP.at; break; }
    return { name, peak: Math.max(...c.slice(SP.at - 1)), end: tailMean(c), back, same: c.slice(0, SP.at - 1).every((v, i) => v === base[i]) };
  };
  const lastCk = Math.floor((SP.at - 1) / SP.ck) * SP.ck;
  return {
    clean: { end: tailMean(clean) }, cleanClip: { end: tailMean(cleanClip) },
    through: treat('through', {}, clean), clip: treat('clip', { clip: SP.clip }, cleanClip), skip: treat('skip', { skip: true }, clean),
    lastCk, redo: SP.at + SP.len - 1 - lastCk, redoShare: (SP.at + SP.len - 1 - lastCk) / CFG.T, T: CFG.T,
  };
}

// ---- toy 1b: QK-clip on one head. Take the plain largest score of the toy at one scale and apply the Kimi K2 rule:
// gamma = min(1, tau / S); queries and keys are each scaled by gamma^0.5 (alpha = 0.5), so the score is scaled by gamma.
export const QC = { scaleIdx: 2, tau: 10, alpha: 0.5 };
export function qclip() {
  const r = qk()[QC.scaleIdx], S = r.plainLogit, gamma = Math.min(1, QC.tau / S), each = Math.pow(gamma, QC.alpha);
  return { scale: r.s, S, gamma, each, after: S * each * each };
}

export function story() {
  const z = zloss(), dc = decay(), sp = spikes();
  return { qk: qk(), qc: qclip(), z, dc, sp, embed: tableParams(), norms: normParams(), embedOverNorm: tableParams() / normParams(), headDim: QW.headDim, layers: QW.layers, T: CFG.T };
}

// The lines the Python cell prints (the test compares them with its output).
export function lines() {
  const s = story(), o = [];
  for (const r of s.qk) o.push(`weights x${r.s}: plain largest score ${f2(r.plainLogit)}, largest weight ${f3(r.plainMax)}; normalised largest score ${f2(r.normLogit)}, largest weight ${f3(r.normMax)}`);
  for (const r of s.z) o.push(`shift ${r.c}: log Z ${f4(r.logZ)}, cross-entropy ${f6(r.ce)}, z-loss term ${f6(r.pen)}, push ${f6(r.push)}`);
  o.push(`decay: a row with no gradient keeps ${f6(s.dc.keep)} of its size per step; half after ${f2(s.dc.half)} steps`);
  for (const r of s.dc.rows) o.push(`after ${r.n} steps: size x${f4(r.norm)}, gradient scale x${f2(r.grad)}`);
  const p = s.sp;
  o.push(`clean end loss ${f6(p.clean.end)}, with clipping ${f6(p.cleanClip.end)}`);
  for (const k of ['through', 'clip', 'skip']) o.push(`${p[k].name}: peak after the bad batches ${f3(p[k].peak)}, end loss ${f6(p[k].end)}, within ${SP.back}x of clean ${p[k].back === null ? 'not by the last step' : 'after ' + p[k].back + ' step(s)'}`);
  o.push(`rewind from the checkpoint at step ${p.lastCk}: ${p.redo} steps redone`);
  return o;
}

export const FORMULA = {
  logit: 'score = (query · key) ÷ √(head size)',
  z: 'z-loss term = weight × (log Z)²',
  decay: 'each step: weight × (1 − learning rate × weight decay)',
  cost: 'steps redone = steps from the last checkpoint to the end of the bad batches',
};
export const CMD = {
  qclip: 'gamma = min(1, tau / S);  W_q *= gamma ** 0.5;  W_k *= gamma ** 0.5',
  qn: 'q_norm', kn: 'k_norm',
  clip: 'torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)',
  groups: `AdamW([{"params": decayed, "weight_decay": 0.1}, {"params": embeddings, "weight_decay": 0.0}])`,
  zloss: 'loss = cross_entropy + weight * logsumexp(logits).pow(2).mean()',
};
export const EXPR = {
  embed: `${fmtInt(QW.vocab)} × ${fmtInt(QW.hidden)} = ${fmtInt(tableParams())}`,
  norm: `${QW_NORM_PER_LAYER} × ${QW.headDim} × ${QW.layers} = ${fmtInt(normParams())}`,
  redo: `${SP.at + SP.len - 1} − ${Math.floor((SP.at - 1) / SP.ck) * SP.ck} = ${SP.at + SP.len - 1 - Math.floor((SP.at - 1) / SP.ck) * SP.ck}`,
};

export const WORK = {
  lead: 'Use this when you plan a pre-training run of a transformer language model, or when you read someone else\'s training recipe.',
  rows: [
    { want: 'Decide which guards your run gets before the first step.', do: 'List the three: normalised queries and keys (or, where the attention design rules that out, clipping their weights), a z-loss term, and no weight decay on the embedding table. Run each as a short ablation (a run with one change) and keep it if the loss and your evaluations do not get worse.', check: 'The Smol playbook skipped two of them for a small model and says why; write down your reason for each choice.' },
    { want: 'Turn weight decay off for the embeddings.', do: 'Pass optimizer parameter groups so the embedding table has a weight decay of zero and the rest keep theirs.', check: 'Print each group\'s weight decay after you build the optimizer, and log the embedding norm during training: it should settle, not shrink steadily.' },
    { want: 'Watch for a spike early.', do: 'Log the loss, the gradient norm before clipping and the learning rate at every step, and set an alert on a jump in the gradient norm.', check: 'A spike you can see in the gradient norm a few steps before the loss moves is the one you can still catch.' },
    { want: 'Be able to rewind.', do: 'Save checkpoints often enough that a rewind costs little, with the optimizer state and the data position in them, so the replay can skip the bad batches.', check: 'Resume once from a checkpoint on purpose, before you need it, and compare the next few losses with the original run.' },
    { want: 'Decide whether to rewind or push on.', do: 'If the loss comes back by itself, keep going. If recovery is very slow, rewind and skip. If the run plateaus worse or diverges, change something (learning rate, data, an architecture guard) before you resume.', check: 'After a rewind, check that the loss does not spike again at the same place.' },
  ],
};

export const DEEPER = [
  { title: 'PaLM, the training instability section', url: SOURCES.palm.url, why: 'The first large-scale account of spikes at irregular intervals, the z-loss term, and the rewind-and-skip fix with its numbers.' },
  { title: 'Wortsman et al., small-scale proxies', url: SOURCES.wortsman.url, why: 'Reproduces two big-run instabilities (growing attention scores, drifting output scores) in small models, and shows the fixes working there.' },
  { title: 'Kimi technical report', url: SOURCES.kimi.url, why: 'Where QK-clip comes from: why normalising queries and keys did not fit their attention design, and the per-head weight rescaling they used instead.' },
  { title: 'The OLMo model report', url: SOURCES.olmo.url, why: 'A fully open recipe that adopts all three guards, with a figure for each one.' },
  { title: 'Hugging Face, The Smol Training Playbook', url: SOURCES.smol.url, why: 'Practical advice for a small team: which guards to use, which to skip, and what to do when a spike comes.' },
];

export function quiz() {
  const s = story(), p = s.sp, hi = s.qk[s.qk.length - 1], lo = s.qk[0], dc = s.dc;
  return [
    { q: 'Why does a plain cross-entropy loss not notice when every output score drifts up together, and what does z-loss add?',
      a: `Softmax divides by the sum of all the exponentiated scores, so adding the same number to every score changes nothing. In our toy, shifts of ${s.z.map((r) => r.c).join(', ')} gave the same cross-entropy (${f6(s.z[0].ce)}), while log Z moved from ${f2(s.z[0].logZ)} to ${f2(s.z[1].logZ)}. Z-loss adds ${FORMULA.z}, so the drift now costs something (our arithmetic).` },
    { q: 'What goes wrong in attention when the query and key weights grow, and how does QK-norm help?',
      a: `The scores are query · key, so their size grows with both vectors. In our toy, scaling the vectors by ${hi.s} lifted the largest weight from ${f3(lo.plainMax)} to ${f3(hi.plainMax)}: attention became one-hot. With each vector divided by its own root-mean-square first, the largest weight stayed at ${f3(hi.normMax)} (our toy, not a measurement of a real model).` },
    { q: 'How is weight decay on the embedding table different from weight decay on other weights?',
      a: `A token row gets a gradient only when its token appears, but decay shrinks it every step. In our arithmetic, a row with no gradient halves after ${f2(dc.half)} steps at the toy's settings. OLMo reports that decayed embeddings gave "${say('olmoNorm')}"` },
    { q: 'A spike hit. When do you keep going, and when do you rewind?',
      a: `Keep going if the loss returns by itself; rewind to a checkpoint and skip the bad batches if recovery is very slow ("${say('smolSlow')}"); if the run diverges or plateaus worse, "${say('smolMore')}" In our toy the bad batches took the run to a peak of ${f3(p.through.peak)} and it ended at ${f6(p.through.end)}, against ${f6(p.clean.end)} for a clean run; the rewind ended at ${f6(p.skip.end)}.` },
    { q: 'What does a rewind cost in our toy, and what does it depend on?',
      a: `Work done again: ${EXPR.redo} = ${p.redo} steps, ${pct(p.redoShare, 0)} of the ${p.T}-step run, because the last checkpoint was at step ${p.lastCk}. It depends on how often you save checkpoints (our arithmetic, a toy).` },
  ];
}
