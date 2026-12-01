// Lesson 8.3, "SFT and its dials": the single source of truth for every fact and number.
// Facts: the saved files under sources/t8-sft-its-dials/ (README.txt says how each was saved).
// tests/check-t8-sft-its-dials.mjs finds every quote below, word for word, in its saved file.
// The demo is a toy (a small softmax model on seeded random data, plain SGD). Its numbers are made up by a generator, not measured on a language model.

export const CHECKED = '1 Dec 2026';
export const TF_VERSION = 'v5.24.1', TRL_VERSION = 'v1.19.0';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const f2 = (x) => x.toFixed(2);
export const fmtLr = (x) => x.toExponential();           // 2e-5, 9.65e-6
export const RNG = { mul: 48271, mod: 2147483647 };       // Park-Miller, the same in the Python cell

// ---- published recipes (values checked against the saved files by the test) -----------------------------------------------------
export const RECIPES = {
  llama2: { name: 'Llama 2 SFT', lr: 2e-5, epochs: 2, batch: 64, schedule: 'cosine', decay: 0.1, seq: 4096 },
  gpt13: { name: 'InstructGPT SFT, 1.3B and 6B', lr: 9.65e-6, epochs: 16, batch: 32, schedule: 'cosine to 10% of the start, no warmup' },
  gpt175: { name: 'InstructGPT SFT, 175B', lr: 5.03e-6, epochs: 16, batch: 8, schedule: 'cosine to 10% of the start, no warmup' },
  trl: { name: 'TRL SFTConfig defaults', lr: 2e-5, epochs: 3.0, perDevice: 8, schedule: 'linear', warmup: 0, clip: 1.0, decay: 0, maxLength: 1024 },
  adapter: { lr: 1e-4 },
  hfLr: 5e-5,                                              // the Transformers default that TRL replaces
};

// ---- the toy ---------------------------------------------------------------------------------------------------------------------
// A softmax classifier with D features and K classes. "Pretraining" gave it weights Wg that know an old task (labels = argmax of Wg x).
// The SFT task is a different rule Ws = mix*Wg + Dl; its labels are argmax of Ws x with some labels wrong. We train on N examples and
// measure three losses: train (the examples it trains on), val (200 fresh examples of the SFT task) and old (200 examples of the old task).
export const TOY = { D: 12, K: 3, N: 40, valN: 200, oldN: 200, wrong: 20, scaleG: 1.0, scaleD: 1.5, mix: 0.5, seed: 5, shuffleSeed: 99 };
let toyData = null;
function data() {
  if (toyData) return toyData;
  let x = TOY.seed;
  const nxt = () => { x = (x * RNG.mul) % RNG.mod; return x; };
  const u = () => ((nxt() % 2001) - 1000) / 1000;
  const { D, K } = TOY;
  const mat = (s) => Array.from({ length: D }, () => Array.from({ length: K }, () => u() * s));
  const logits = (W, v) => { const o = []; for (let k = 0; k < K; k++) { let a = 0; for (let i = 0; i < D; i++) a += v[i] * W[i][k]; o.push(a); } return o; };
  const arg = (l) => { let b = 0; for (let k = 1; k < K; k++) if (l[k] > l[b]) b = k; return b; };
  const Wg = mat(TOY.scaleG), Dl = mat(TOY.scaleD);
  const Ws = Wg.map((r, i) => r.map((v, k) => TOY.mix * v + Dl[i][k]));
  const vec = () => Array.from({ length: D }, () => u());
  let flips = 0;
  const noisy = (y) => { if (nxt() % 100 < TOY.wrong) { flips++; return (y + 1 + (nxt() % (K - 1))) % K; } return y; };
  const old = Array.from({ length: TOY.oldN }, () => { const v = vec(); return { v, y: arg(logits(Wg, v)) }; });
  const mk = (n) => Array.from({ length: n }, () => { const v = vec(); return { v, y: noisy(arg(logits(Ws, v))) }; });
  const train = mk(TOY.N), wrongTrain = flips, val = mk(TOY.valN), wrongVal = flips - wrongTrain;
  return (toyData = { Wg, train, val, old, wrongTrain, wrongVal });
}
const logitsOf = (W, v) => { const { D, K } = TOY; const o = []; for (let k = 0; k < K; k++) { let a = 0; for (let i = 0; i < D; i++) a += v[i] * W[i][k]; o.push(a); } return o; };
const softmax = (l) => { let m = l[0]; for (const t of l) if (t > m) m = t; const e = l.map((t) => Math.exp(t - m)); let s = 0; for (const t of e) s += t; return e.map((t) => t / s); };
const ce = (W, set) => { let a = 0; for (const e of set) a -= Math.log(softmax(logitsOf(W, e.v))[e.y]); return a / set.length; };
// The learning-rate multiplier at update `s` of `total`: a linear warmup over the first `warm` share, then constant, linear or cosine decay to zero.
export function mult(s, total, sched, warm = 0) {
  if (s < warm * total) return s / (warm * total);
  const q = (s / total - warm) / (1 - warm);
  return sched === 'cosine' ? 0.5 * (1 + Math.cos(Math.PI * q)) : sched === 'const' ? 1 : 1 - q;
}
// One SFT run. Returns the three losses after every epoch (index 0 = before training), the updates taken and the highest val loss seen.
export function run({ lr, epochs, batch, sched = 'cosine', warm = 0 }) {
  const { D, K } = TOY, d = data();
  const W = d.Wg.map((r) => r.slice());
  let y = TOY.shuffleSeed;
  const r = () => { y = (y * RNG.mul) % RNG.mod; return y; };
  const per = Math.ceil(d.train.length / batch), total = per * epochs;
  let step = 0, peak = 0;
  const snap = () => { const o = { train: ce(W, d.train), val: ce(W, d.val), old: ce(W, d.old) }; peak = Math.max(peak, o.val); return o; };
  const hist = [snap()];
  for (let e = 1; e <= epochs; e++) {
    const idx = d.train.map((_, i) => i);
    for (let i = idx.length - 1; i > 0; i--) { const j = r() % (i + 1); [idx[i], idx[j]] = [idx[j], idx[i]]; }
    for (let b = 0; b < per; b++) {
      const g = Array.from({ length: D }, () => Array(K).fill(0));
      const bt = idx.slice(b * batch, (b + 1) * batch);
      for (const id of bt) {
        const ex = d.train[id], p = softmax(logitsOf(W, ex.v));
        for (let i = 0; i < D; i++) for (let k = 0; k < K; k++) g[i][k] += (p[k] - (k === ex.y ? 1 : 0)) * ex.v[i] / bt.length;
      }
      const l = lr * mult(step, total, sched, warm); step++;
      for (let i = 0; i < D; i++) for (let k = 0; k < K; k++) W[i][k] -= l * g[i][k];
    }
    hist.push(snap());
  }
  return { hist, updates: total, perEpoch: per, peak, final: hist[hist.length - 1] };
}

// ---- the experiments (every setting is a constant here) -------------------------------------------------------------------------
export const LRS = [0.01, 0.1, 0.3, 2, 10];
export const BASE = { lr: 0.3, epochs: 5, batch: 4 };                 // the "good" setting we found by the sweep
export const LONG = { lr: 0.3, epochs: 20, batch: 4, sched: 'const' };   // a long run at constant lr, to see the epochs
export const SHOW_EPOCHS = [0, 1, 3, 5, 12, 20];
export const SCHEDS = [{ name: 'constant', sched: 'const', warm: 0 }, { name: 'linear', sched: 'linear', warm: 0 }, { name: 'cosine', sched: 'cosine', warm: 0 }, { name: 'cosine + warmup', sched: 'cosine', warm: 0.1 }];
export const MULT_AT = [0, 0.25, 0.5, 0.75, 1];
export const BATCHES = [1, 4, 40];
// Our plan for fine-tuning Qwen3-8B on chats like lesson 8.2's: made-up sizes, only the arithmetic is real.
export const PLAN = { chats: 10000, perDevice: 4, accum: 8, devices: 1, epochs: 2 };

export function story() {
  const eff = PLAN.perDevice * PLAN.devices * PLAN.accum, stepsEpoch = Math.ceil(PLAN.chats / eff);
  const dd = data(), long = run(LONG), start = long.hist[0];
  const best = long.hist.reduce((b, h, i) => (h.val < long.hist[b].val ? i : b), 0);
  const scheds = SCHEDS.map((x) => ({ name: x.name, ...run({ ...BASE, sched: x.sched, warm: x.warm }) }));
  return {
    start, D: TOY.D, K: TOY.K, N: TOY.N, valN: TOY.valN, oldN: TOY.oldN, wrong: TOY.wrong, wrongTrain: dd.wrongTrain, wrongVal: dd.wrongVal,
    sweep: LRS.map((lr) => ({ lr, ...run({ ...BASE, lr }) })),
    base: run(BASE),
    long, best, bestRow: long.hist[best], lastRow: long.hist[LONG.epochs],
    epochRows: SHOW_EPOCHS.map((e) => ({ e, ...long.hist[e] })),
    scheds,
    mults: MULT_AT.map((p) => ({ p, linear: mult(p * 1000, 1000, 'linear'), cosine: mult(p * 1000, 1000, 'cosine') })),
    batches: BATCHES.map((b) => ({ b, ...run({ ...BASE, batch: b }) })),
    plan: { ...PLAN, eff, stepsEpoch, steps: stepsEpoch * PLAN.epochs },
    constVsCosineOld: scheds[0].final.old / scheds[2].final.old,
  };
}

// The lines the Python cell prints (the test compares them).
export function demoLines() {
  const s = story(), L = [];
  const t = (h) => `train ${f2(h.train)}, val ${f2(h.val)}, old ${f2(h.old)}`;
  L.push(`before training: ${t(s.start)}`);
  L.push(`learning-rate sweep (batch ${BASE.batch}, ${BASE.epochs} epochs, cosine):`);
  for (const r of s.sweep) L.push(`  lr ${r.lr}: ${t(r.final)}, highest val ${f2(r.peak)}`);
  L.push(`constant lr ${LONG.lr}, ${LONG.epochs} epochs: best val at epoch ${s.best} (${f2(s.bestRow.val)})`);
  for (const r of s.epochRows) L.push(`  epoch ${r.e}: ${t(r)}`);
  L.push(`schedules (lr ${BASE.lr}, ${BASE.epochs} epochs):`);
  for (const r of s.scheds) L.push(`  ${r.name}: ${t(r.final)}`);
  L.push(`batch sizes (lr ${BASE.lr}, ${BASE.epochs} epochs, cosine):`);
  for (const r of s.batches) L.push(`  batch ${r.b}: ${r.updates} updates, ${t(r.final)}`);
  L.push(`plan: ${EXPR.eff}; ${EXPR.steps}; ${s.plan.steps} updates in ${PLAN.epochs} epochs`);
  return L;
}

// ---- formatting --------------------------------------------------------------------------------------------------------------------
export const CMD = {
  args: 'SFTConfig(learning_rate=..., num_train_epochs=..., per_device_train_batch_size=..., gradient_accumulation_steps=..., lr_scheduler_type=..., warmup_steps=..., max_grad_norm=...)',
  evalEpoch: 'eval_strategy="epoch"',
  bestEnd: 'load_best_model_at_end=True',
  evalKey: 'eval_strategy',
  gradNorm: 'grad_norm',
  lossKey: 'loss',
};
export const FORMULA = { eff: 'per-device batch × devices × accumulation steps', steps: 'chats ÷ effective batch, rounded up' };
export const EXPR = {
  eff: `${PLAN.perDevice} × ${PLAN.devices} × ${PLAN.accum} = ${PLAN.perDevice * PLAN.devices * PLAN.accum}`,
  steps: `${fmtInt(PLAN.chats)} ÷ ${PLAN.perDevice * PLAN.devices * PLAN.accum} = ${Math.ceil(PLAN.chats / (PLAN.perDevice * PLAN.devices * PLAN.accum))} (rounded up)`,
};

// ---- quotes: [text, file under sources/] ----
const D = 't8-sft-its-dials/', LL = D + 'llama2-2307.09288.txt', IG = D + 'instructgpt-2203.02155.txt', TA = D + 'transformers-v5.24.1-src-training_args.py', TC = D + 'trl-v1.19.0-trl-trainer-sft_config.py', TD = D + 'trl-v1.19.0-docs-sft_trainer.md';
export const Q = {
  llamaSft: ['For supervised fine-tuning, we use a cosine learning rate schedule with an initial learning rate of', LL],
  llamaMask: ['zero-out the loss on tokens from the user prompt, so as a result, we backpropagate only on answer tokens.', LL],
  igOverfit: ['we find that our SFT models overfit on validation loss after 1 epoch; however, we find that training for more epochs helps both the RM score and human preference ratings, despite this overfitting.', IG],
  igSelect: ["Our final models were selected based on the RM score, which we've found to be more predictive of human preference results compared to validation loss.", IG],
  igSched: ['We use a cosine LR schedule down to 10% of the original learning rate, with no learning rate warmup.', IG],
  igSearch: ['To select learning rates, we did a geometric search over 7 LRs for 1.3B and 6B, and 5 LRs for 175B.', IG],
  hfEff: ['Simulates larger batch sizes without additional memory. Effective batch size = `per_device_train_batch_size × num_devices × gradient_accumulation_steps`.', TA],
  hfWarm: ['Warmup helps stabilize training in the initial phase.', TA],
  hfClip: ['Prevents gradient explosion by scaling down gradients when their global norm exceeds this threshold.', TA],
  hfEvalEpoch: ['Evaluate at the end of each epoch', TA],
  hfBest: ['Load the best checkpoint at the end of training. Requires `eval_strategy` to be set.', TA],
  trlLr: ['`learning_rate`: Defaults to `2e-5` instead of `5e-5`.', TC],
  trlAdapter: ['When training adapters, you typically use a higher learning rate', TD],
  trlLoss: ['The average cross-entropy loss computed over non-masked tokens in the current logging interval.', TD],
  trlGrad: ['The L2 norm of the gradients, computed before gradient clipping.', TD],
};
export const say = (k) => Q[k][0];

const GH = (org, repo, ver, path) => `https://github.com/${org}/${repo}/blob/${ver}/${path}`;
export const SOURCES = {
  llama2: { label: 'Touvron et al., Llama 2: Open Foundation and Fine-Tuned Chat Models (section 3.1, supervised fine-tuning)', url: 'https://arxiv.org/abs/2307.09288' },
  instructgpt: { label: 'Ouyang et al., Training language models to follow instructions with human feedback (section 3.5 and appendix C.1)', url: 'https://arxiv.org/abs/2203.02155' },
  hfArgs: { label: `Transformers ${TF_VERSION}: TrainingArguments (training_args.py)`, url: GH('huggingface', 'transformers', TF_VERSION, 'src/transformers/training_args.py') },
  trlConfig: { label: `TRL ${TRL_VERSION}: SFTConfig (sft_config.py)`, url: GH('huggingface', 'trl', TRL_VERSION, 'trl/trainer/sft_config.py') },
  trlSft: { label: `TRL ${TRL_VERSION} docs: SFT trainer`, url: GH('huggingface', 'trl', TRL_VERSION, 'docs/source/sft_trainer.md') },
};

export const WORK = {
  lead: 'Use this when you set up a supervised fine-tuning run with Hugging Face tools and want to know whether it is going well.',
  rows: [
    { want: 'Start from a known recipe, not a guess.', do: 'Begin with the library defaults or a published recipe for a model of your size, and write down every dial you set.', check: 'Compare your learning rate, epochs and effective batch with the recipes in this lesson. If one is far away, you should be able to say why.' },
    { want: 'See overfitting while it happens.', do: 'Hold out examples the model never trains on, turn evaluation on every epoch, and log the training loss beside the evaluation loss.', check: 'Plot both. Training loss that keeps falling while evaluation loss rises means the model is memorizing.' },
    { want: 'Catch a learning rate that is too high.', do: 'Log the gradient norm and the loss at every logging step, and keep gradient clipping on.', check: 'A sudden spike in loss or gradient norm in the first steps can mean the peak learning rate is too high: try a lower one or add warmup.' },
    { want: 'Notice damage to old skills.', do: 'Keep a small fixed set of prompts from before the fine-tune and score it at every evaluation.', check: 'If that score drops while the new-task loss improves, you are paying for the new skill with an old one.' },
    { want: 'Compare runs fairly.', do: 'Change one dial at a time, keep the same data and the same evaluation set, and record the effective batch, not the per-device batch.', check: 'Two runs that differ in more than one dial cannot tell you which dial mattered.' },
  ],
};

export const DEEPER = [
  { title: 'Transformers: TrainingArguments', url: SOURCES.hfArgs.url, why: 'Every training dial with its default, including batch size, accumulation, scheduler, warmup, clipping and evaluation.' },
  { title: 'TRL: SFTConfig', url: SOURCES.trlConfig.url, why: 'Which defaults TRL changes for supervised fine-tuning, and the options for sequence length and packing.' },
  { title: 'TRL: SFT trainer docs', url: SOURCES.trlSft.url, why: 'The logged metrics and tips such as the higher learning rate for adapters.' },
  { title: 'InstructGPT paper', url: SOURCES.instructgpt.url, why: 'A real SFT recipe with many epochs, and how the authors chose the final model by a task score instead of validation loss.' },
];

export function quiz() {
  const s = story(), b = s.base.final, sw = s.sweep;
  return [
    { q: 'What is the effective batch size, and why does it matter more than the per-device batch?',
      a: `${FORMULA.eff}. ${say('hfEff')} In our plan that is ${EXPR.eff}. Each update averages that many chats, so the effective batch sets how noisy one update is and how many updates one epoch has.` },
    { q: 'In our toy, what happens when the learning rate is far too high?',
      a: `The model overshoots. At the highest rate we tried, val loss ends at ${f2(sw[sw.length - 1].final.val)} against ${f2(s.start.val)} before training, and old-task loss at ${f2(sw[sw.length - 1].final.old)}. A very low rate hardly moves: val ${f2(sw[0].final.val)}. Our toy; real rates are not comparable.` },
    { q: 'Training loss keeps falling and evaluation loss starts to rise. What is happening?',
      a: `The model is fitting the training examples, noise included, instead of the task. In our long toy run training loss goes from ${f2(s.start.train)} to ${f2(s.lastRow.train)} while val loss is lowest at epoch ${s.best} (${f2(s.bestRow.val)}) and ends at ${f2(s.lastRow.val)}.` },
    { q: 'InstructGPT trained its SFT models for many epochs even though validation loss got worse after the first. Why?',
      a: `Their words: "${say('igOverfit')}" They also wrote: "${say('igSelect')}" Our reading: validation loss is a warning light, not the goal; check the score you care about too.` },
    { q: 'Our learning-rate sweep gave the lowest val loss at one setting, but old-task loss was higher there than before training. What does that tell you?',
      a: `The best setting for the new task cost some of the old one: old-task loss went from ${f2(s.start.old)} to ${f2(b.old)} at the setting we call good. Keeping a fixed old-skills check beside the new-task loss shows this price (lesson 8.6). Our toy, not a language model.` },
  ];
}
