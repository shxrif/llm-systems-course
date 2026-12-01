// Lesson 1.12, "Reading curves and first fixes": the single source of truth for every fact and number.
// Facts: saved files under sources/t1-reading-curves-first/ (README.txt says how each was saved).
// tests/check-t1-reading-curves-first.mjs finds every quote below, word for word, in its saved file.
// The running example is lesson 1.3's two-weight chain (imported, not edited): a = w1 × x, o = w2 × a, loss = mean of (o − t)².
import { data, DATA, INIT, pm } from '../t1-gradient-bugs/math.js';

export { DATA, INIT, pm };
export const CHECKED = '27 Nov 2026';
const D = 't1-reading-curves-first/';
const HF = D + 'hf-llm-course-ch8-4-debugging-training-pipeline.mdx', PALM = D + 'arxiv-2204.02311-palm.txt', CLIPF = D + 'pytorch-2.9-clip_grad_norm.txt';
const SMOL = 't1-warmup-schedules/smol-training-playbook.txt';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  initLoss: ['If the loss/metric you get on your initial model is very different from the loss/metric you would expect for random predictions, double-check the way your loss or metric is computed, as there is probably a bug there.', HF],
  oneBatch: ['trying to train your model on one batch over and over again is a good test to check if the problem as you framed it can be solved by the model you are attempting to train.', HF],
  lrHigh: ['It will also help you see if your initial learning rate is too high.', HF],
  noFit: ["If you don't manage to have your model obtain perfect results like this, it means there is something wrong with the way you framed the problem or your data, so you should fix that.", HF],
  baseline: ["Don't tune anything until you have a first baseline", HF],
  fewRuns: ['compare a couple of runs with different values for one hyperparameter to get an idea of which has the greatest impact.', HF],
  recover: ['as the model obtained probably won\'t be able to recover and learn something useful on your full dataset.', HF],
  oneThing: ['Change one thing at a time. Keep everything else identical between experiments.', SMOL],
  interact: ['Some changes can interact with each other in unexpected ways, so you want to assess the individual contribution of each change first', SMOL],
  logMetrics: ['training loss, gradient norm, node health', SMOL],
  totalNorm: ['This function is equivalent to torch.nn.utils.get_total_norm() followed by torch.nn.utils.clip_grads_with_norm_() with the total_norm returned by get_total_norm', CLIPF],
  oneVector: ['as if the norms of the individual gradients were concatenated into a single vector.', CLIPF],
  inPlace: ['Gradients are modified in-place.', CLIPF],
  palmClip: ['We use global norm gradient clipping ( Pascanu et al. (2012) ) with a value of 1.0 for all models.', PALM],
  palmSpikes: ['we observed spikes in the loss roughly 20 times during training, despite the fact that gradient clipping was enabled.', PALM],
  palmRewind: ['We re-started training from a checkpoint roughly 100 steps before the spike started, and skipped roughly 200–500 data batches', PALM],
  palmNotData: ['We do not believe that the spikes were caused by “bad data” per se', PALM],
  palmCombo: ['This implies that spikes only occur due to the combination of specific data batches with a particular model parameter state.', PALM],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  hf: { label: 'Hugging Face LLM Course, chapter 8: Debugging the training pipeline', url: 'https://huggingface.co/learn/llm-course/chapter8/4' },
  smol: { label: 'Hugging Face, The Smol Training Playbook', url: 'https://huggingfacetb-smol-training-playbook.hf.space/' },
  palm: { label: 'Chowdhery et al., PaLM: Scaling Language Modeling with Pathways (arXiv 2204.02311)', url: 'https://arxiv.org/abs/2204.02311' },
  clip: { label: 'PyTorch 2.9 documentation, torch.nn.utils.clip_grad_norm_', url: 'https://docs.pytorch.org/docs/2.9/generated/torch.nn.utils.clip_grad_norm_.html' },
  qwen3Config: { label: 'Qwen3-8B config.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
};

// ---- formatting -------------------------------------------------------------------------------------------------------------
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const f4 = (x) => x.toFixed(4);
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const times = (x, d = 1) => `${x.toFixed(d)}×`;

// ---- settings (ours, for teaching; no GPU, no PyTorch run) ----------------------------------------------------------------------
export const VOCAB = 151936;                  // Qwen3-8B config.json: vocab_size
export const LR = { ok: 0.03, tiny: 0.0005, big: 0.5 };
export const STEPS = 20, SHOW = [0, 5, 10, 20];
export const CUT = 4;                          // the schedule that ends too early: LR falls to zero over this many steps
export const CLIP = 1.0;                       // clip the gradient norm at this value (the value PaLM used for every model)
export const BATCH = 4;                        // rows in the one-batch test
export const BATCH_STEPS = 20;
export const RULE = { win: 10, blow: 1000, fall: 0.1, flat: 0.9, gone: 0.01, low: 0.01, ups: 3 };   // our reading rules, below
export const FORMULA = {
  step: 'step length = LR × gradient norm',
  chance: 'loss at the start ≈ ln(vocabulary size)',
  clip: 'clipped gradient = gradient × min(1, max_norm ÷ norm)',
};
export const CMD = { clip: 'torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)' };

// ---- the toy: five runs of one model --------------------------------------------------------------------------------------------
// Same data and start as lesson 1.3. Every run is full-batch, so each curve is clean; real curves also carry noise from the batch (lesson 1.5).
function gradsOn(w1, w2, xs, ts) {
  const n = xs.length; let L = 0, g1 = 0, g2 = 0;
  for (let i = 0; i < n; i++) {
    const a = w1 * xs[i], o = w2 * a, e = o - ts[i];
    L += (e * e) / n; const go = (2 * e) / n;
    g2 += go * a; g1 += go * w2 * xs[i];
  }
  return { L, g1, g2 };
}
export const rotate = (a) => [...a.slice(1), a[0]];
const lrCut = (k) => LR.ok * Math.max(0, 1 - k / CUT);
export const CASES = [
  { key: 'ok', name: 'healthy', lr: () => LR.ok },
  { key: 'tiny', name: 'LR too small', lr: () => LR.tiny },
  { key: 'big', name: 'LR too big', lr: () => LR.big },
  { key: 'cut', name: 'schedule ended', lr: lrCut },
  { key: 'wrong', name: 'wrong labels', lr: () => LR.ok, rotated: true },
];
// One run. rec[k] = {L, gn, lr} measured at step k, before that step's update. gn is the norm of both gradients as one vector,
// taken before clipping. A run that overflows stops: `blew` is the first step where the loss is over RULE.blow times its start.
export function run({ lr, rotated = false, clip = 0, steps = STEPS, rows = DATA.n }, d = data()) {
  const xs = d.xs.slice(0, rows), ts = rotated ? rotate(d.ts.slice(0, rows)) : d.ts.slice(0, rows);
  let w1 = INIT.w1, w2 = INIT.w2; const rec = []; let blew = -1;
  for (let k = 0; k <= steps; k++) {
    let { L, g1, g2 } = gradsOn(w1, w2, xs, ts);
    const gn = Math.hypot(g1, g2), l = lr(k);
    rec.push({ L, gn, lr: l });
    if (blew < 0 && (!isFinite(L) || L > RULE.blow * rec[0].L)) blew = k;
    if (!isFinite(w1) || !isFinite(w2)) break;
    if (clip && gn > clip) { g1 *= clip / gn; g2 *= clip / gn; }
    w1 -= l * g1; w2 -= l * g2;
  }
  return { rec, blew, w1, w2 };
}
// Our reading rules: three signals over the last RULE.win steps -> a label and a first change.
export function read(r) {
  const rec = r.rec, n = rec.length - 1, a = rec[n], b = rec[Math.max(0, n - RULE.win)], first = rec[0];
  if (r.blew >= 0) return { label: 'blow-up', fix: 'lower the LR' };
  const lossFall = a.L / b.L, gnRatio = a.gn / first.gn, lowLoss = a.L / first.L < RULE.low;
  if (gnRatio < RULE.gone) return lowLoss ? { label: 'converged', fix: 'nothing to fix' } : { label: 'stuck at a minimum', fix: 'check the data, labels and model' };
  let ups = 0; for (let k = n - RULE.win + 1; k <= n; k++) if (rec[k].L > rec[k - 1].L) ups++;
  if (ups >= RULE.ups) return { label: 'bouncing', fix: 'lower the LR' };
  if (lossFall < RULE.flat) return { label: 'still falling', fix: 'wait' };
  if (a.lr === 0) return { label: 'LR is zero', fix: 'check the schedule' };
  return { label: 'crawling', fix: 'raise the LR' };
}

let memo = null;
export function story() {
  if (memo) return memo;
  const d = data(), runs = {};
  for (const c of CASES) runs[c.key] = run({ lr: c.lr, rotated: !!c.rotated }, d);
  const reads = Object.fromEntries(CASES.map((c) => [c.key, read(runs[c.key])]));
  const at = (key, k) => runs[key].rec[k];
  const L0 = at('ok', 0).L, base = at('ok', STEPS).L, wrongL = at('wrong', STEPS).L;
  // step zero: what would a model that knows nothing score? (cross-entropy over the vocabulary; lesson 0.6)
  const chance = Math.log(VOCAB);
  // one-batch test: the first BATCH rows, 20 steps; the labels rotated inside the batch are the wrong-label case
  const batch = { ok: run({ lr: () => LR.ok, steps: BATCH_STEPS, rows: BATCH }, d), wrong: run({ lr: () => LR.ok, rotated: true, steps: BATCH_STEPS, rows: BATCH }, d) };
  const single = run({ lr: () => LR.ok, rotated: true, steps: BATCH_STEPS, rows: 1 }, d);
  // clipping the blow-up run
  const clipped = run({ lr: () => LR.big, clip: CLIP }, d);
  // a halving ladder from the blown-up LR, one change at a time
  const ladder = [LR.big, LR.big / 2, LR.big / 4].map((lr) => { const r = run({ lr: () => lr }, d); return { lr, r, read: read(r) }; });
  // two bugs at once (LR too big and wrong labels), then fix one at a time
  const two = run({ lr: () => LR.big, rotated: true }, d);
  const fixLr = run({ lr: () => LR.ok, rotated: true }, d);
  const fixBoth = run({ lr: () => LR.ok }, d);
  const bigFirst = at('big', 1), bigSecond = at('big', 2);
  const stepLen = (key, k) => at(key, k).lr * at(key, k).gn;
  return {
    d, runs, reads, at, L0, base, wrongL, chance, batch, single, clipped, ladder, two, fixLr, fixBoth, bigFirst, bigSecond, stepLen,
    zeroLoss: d.ts.reduce((s, t) => s + t * t, 0) / d.ts.length,   // loss with both weights at zero: the do-nothing predictor
    wrongRatio: wrongL / L0, gnFirst: at('ok', 0).gn,
    bigGrow: bigFirst.L / at('big', 0).L, steps: STEPS, n: DATA.n,
    cutFlat: at('cut', STEPS).L, tinyDrop: 1 - at('tiny', STEPS).L / at('tiny', 0).L,
  };
}

// The lines the Python cell prints (the test compares them with its output).
export function lines() {
  const s = story(), out = [];
  out.push(`data: ${DATA.n} inputs ${s.d.xs.map(f3).join(' ')}; target slope ${DATA.target}`);
  out.push(`chance loss for a vocabulary of ${fmtInt(VOCAB)}: ${f2(s.chance)}; our toy's loss with both weights at zero: ${f2(s.zeroLoss)}`);
  for (const c of CASES) {
    const r = s.runs[c.key];
    const cell = (k) => r.rec[k] && (r.blew < 0 || k <= r.blew) ? `${f4(r.rec[k].L)}/${f4(r.rec[k].gn)}/${f4(r.rec[k].lr)}` : 'blown';
    out.push(`${c.name}: loss/norm/LR at steps ${SHOW.join(', ')} = ${SHOW.map(cell).join(' ; ')}; reading: ${s.reads[c.key].label}, first change: ${s.reads[c.key].fix}`);
  }
  out.push(`LR too big, first steps: loss ${f2(s.at('big', 0).L)}, ${f2(s.at('big', 1).L)}, ${fmtInt(s.at('big', 2).L)}; over ${fmtInt(RULE.blow)} times the start at step ${s.runs.big.blew}`);
  out.push(`LR too big with the norm clipped at ${f1(CLIP)}: loss at step ${STEPS} = ${f4(s.clipped.rec[STEPS].L)}, norm ${f4(s.clipped.rec[STEPS].gn)}; reading: ${read(s.clipped).label}`);
  out.push(`one batch of ${BATCH} rows, ${BATCH_STEPS} steps: right labels loss ${f4(s.batch.ok.rec[BATCH_STEPS].L)}, wrong labels loss ${f4(s.batch.wrong.rec[BATCH_STEPS].L)}; one row with wrong labels: ${f4(s.single.rec[BATCH_STEPS].L)}`);
  for (const x of s.ladder) out.push(`halving ladder, LR ${x.lr}: loss at step ${STEPS} = ${x.r.blew >= 0 ? 'blown' : f4(x.r.rec[STEPS].L)}; reading: ${x.read.label}`);
  out.push(`two bugs: loss ${f4(s.two.rec[2].L)} at step 2 (blew at step ${s.two.blew}); fix the LR only: loss ${f4(s.fixLr.rec[STEPS].L)}, norm ${f4(s.fixLr.rec[STEPS].gn)}, reading: ${read(s.fixLr).label}; then fix the labels: loss ${f4(s.fixBoth.rec[STEPS].L)}`);
  return out;
}

// ---- the reading table (our reading; each row is checked against a run above) -------------------------------------------------------
export const TABLE = [
  { loss: 'falls, fast', norm: 'falls too', lr: 'as planned', says: 'healthy', first: 'change nothing', key: 'ok' },
  { loss: 'jumps up, then overflows', norm: 'grows', lr: 'large', says: 'LR too big', first: 'lower the LR', key: 'big' },
  { loss: 'flat', norm: 'stays large', lr: 'zero', says: 'schedule ended', first: 'fix the schedule', key: 'cut' },
  { loss: 'barely moves', norm: 'stays large', lr: 'tiny', says: 'LR too small', first: 'raise the LR', key: 'tiny' },
  { loss: 'flat, still high', norm: 'near zero', lr: 'as planned', says: 'wrong problem', first: 'check data, labels, model', key: 'wrong' },
];

export const WORK = {
  lead: 'Use this when a run looks wrong and you have to choose the first change, or before you launch a run you cannot afford to restart.',
  rows: [
    { want: 'Log the three signals every step.', do: 'Record the loss, the total gradient norm and the current LR in the same log line, so each point on a curve has its two partners.', check: 'The clipping function returns the norm it measured, so one call gives the number for the log.' },
    { want: 'Check the first loss.', do: 'Compare the loss at step zero with the loss of a model that knows nothing (for next-token training, the log of the vocabulary size).', check: 'A first loss far from that value points at the loss function or the data, not the optimizer.' },
    { want: 'Prove the setup can learn at all.', do: 'Train on one small batch until the loss is near zero before you launch the full run, then rebuild the model.', check: 'If it cannot fit that batch, stop and look at the labels, the loss and the model, not the LR schedule.' },
    { want: 'Name the pattern before you touch a setting.', do: 'Read loss, gradient norm and LR together against the table, write down the reading, then make one change that the reading predicts.', check: 'Run the changed setup next to the old one and compare the same three signals.' },
    { want: 'Keep a baseline.', do: 'Keep one known-good run and change a single thing per new run, keeping everything else identical.', check: 'If two things must change together, run each alone first.' },
  ],
};

export const DEEPER = [
  { title: 'Hugging Face LLM Course, debugging the training pipeline', url: SOURCES.hf.url, why: 'The one-batch test, checking the first loss, and the advice not to tune before a baseline exists.' },
  { title: 'The Smol Training Playbook', url: SOURCES.smol.url, why: 'How a team that trains small models changes one thing at a time, and what it logs and does when spikes happen.' },
  { title: 'The PaLM paper (arXiv)', url: SOURCES.palm.url, why: 'A real run with loss spikes in spite of clipping, and the rewind-and-skip fix the authors used.' },
  { title: 'PyTorch, torch.nn.utils.clip_grad_norm_', url: SOURCES.clip.url, why: 'What the clipping function measures and returns, and how it scales gradients in place.' },
];

export function quiz() {
  const s = story(), w = s.runs.wrong.rec[STEPS], t = s.runs.tiny.rec[STEPS], c = s.runs.cut.rec[STEPS];
  return [
    { q: 'The loss has stopped falling. What do you look at before you change anything?',
      a: `The gradient norm and the LR, next to the loss. In our toy, two runs both had a flat loss and a large norm: a schedule that ended (LR ${f4(c.lr)}, norm ${f2(c.gn)}) and a tiny LR (${LR.tiny}, norm ${f2(t.gn)}). A third had a flat loss and a norm near zero (${f4(w.gn)}): a different problem. Our reading, from our toy.` },
    { q: 'The loss is flat at a high value and the gradient norm is near zero. Is it the LR?',
      a: `Probably not. A near-zero gradient means the weights sit at the bottom of the problem as framed. In our toy with wrong labels the loss stopped at ${f2(s.wrongL)} while the healthy run reached ${f4(s.base)}. Raising the LR would not help; check the data, labels and model (our reading).` },
    { q: 'Why try the one-batch test before a long run?',
      a: `If the setup cannot fit a few rows, the full run cannot succeed. In our toy, ${BATCH} rows with right labels reached loss ${f4(s.batch.ok.rec[BATCH_STEPS].L)}; with wrong labels, ${f4(s.batch.wrong.rec[BATCH_STEPS].L)}. One row with wrong labels also reached ${f4(s.single.rec[BATCH_STEPS].L)}, so the batch needs several rows. The HF course: "${say('noFit')}"` },
    { q: 'Your run has two bugs: an LR that is too big and wrong labels. You fix the LR first. What do you see?',
      a: `The loss now falls and then stops at ${f2(s.fixLr.rec[STEPS].L)} with a norm of ${f4(s.fixLr.rec[STEPS].gn)}: the signature of a wrong problem. Each change showed one effect, which is why you change one thing at a time. The Smol Playbook: "${say('oneThing')}"` },
    { q: 'Gradient clipping is on and the loss still spikes in a very large run. What does that tell you?',
      a: `Clipping is a limit on the step, not a cure. PaLM's authors saw spikes about twenty times with clipping on, restarted about a hundred steps before a spike and skipped batches. They also found that the same batches from an earlier checkpoint did not spike (lesson 1.13 covers guards against spikes).` },
  ];
}
