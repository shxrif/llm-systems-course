// Lesson 1.5, "Batches, noise and accumulation": the single source of truth for every fact and number.
// Facts: the saved files under sources/t1-batches-noise-accumulatio/ (README.txt says how each was saved).
// The toy (one weight, 4,096 made-up examples) and every number from it are our own arithmetic, seeded Park-Miller;
// the Python cell repeats all of it. Nothing here is a GPU run.
// tests/check-t1-batches-noise-accumulatio.mjs finds every quote below, word for word, in its saved file.
import { fmtInt } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
const D = 't1-batches-noise-accumulatio/';
const MC = D + 'arxiv-1812.06162-mccandlish-large-batch.txt', GO = D + 'arxiv-1706.02677-goyal-large-minibatch.txt';
const US = D + 'ultrascale-playbook.txt', HF = D + 'hf-blog-gradient-accumulation-fix.txt', TR = D + 'transformers-v4.57.0-trainer.py';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  noisy: ['The key point here is that the minibatch gradient gives a noisy estimate of the true gradient, and that larger batches give higher quality estimates.', MC],
  varInv: ['Its variance scales inversely with the batch size', MC],
  snr: ['essentially a measure of the signal-to-noise ratio of gradient across training examples', MC],
  parallel: ['training should parallelize almost linearly up to a batch size equal to the noise scale, after which there should be a smooth but relatively rapid switch to a regime where further parallelism provides minimal benefits.', MC],
  half: ['where the training speed drops to 50% of the maximum possible', MC],
  twice: ['training takes twice as many passes through the training data as an optimally data-efficient (small-batch) run would take, and twice as many optimization steps as an optimally time-efficient (large-batch) run would take.', MC],
  grows: ['we expect that the noise scale should increase during training as models get more accurate', MC],
  sqrtAdam: ['this implies a square-root scaling rule', MC],
  linear: ['Linear Scaling Rule: When the minibatch size is multiplied by k , multiply the learning rate by k . All other hyper-parameters (weight decay, etc . ) are kept unchanged.', GO],
  upTo: ['we show no loss of accuracy when training with large minibatch sizes up to 8192 images', GO],
  warmFail: ['for large minibatches ( e.g . , 8k) the linear scaling rule breaks down when the network is changing rapidly, which commonly occurs in early stages of training.', GO],
  gradual: ['gradually ramps up the learning rate from a small to a large value', GO],
  limit: ['minibatch size cannot be scaled indefinitely: while results are stable for a large range of sizes, beyond a certain point accuracy degrades rapidly.', GO],
  refSetup: ['With k=8 workers (GPUs) and n=32 samples per worker', GO],
  aggNorm: ['Normalize the per-worker loss by total minibatch size', GO],
  accum: ['Gradient accumulation is a very straightforward method to avoid memory explosion that consists of splitting a batch into micro-batches.', US],
  accumAvg: ['In practice, the optimization step is conducted not on the sum but on the average of the gradients, so that the result is independent of the number of gradient accumulation steps.', US],
  accumCost: ['thereby increasing the compute overhead and slowing down training', US],
  memConst: ['while the memory footprint stays constant', US],
  tokens: ['In the LLM pretraining community, batch sizes are commonly reported in terms of tokens rather than number of samples', US],
  bstDef: ['bst=bs *seq', US],
  gaSupposed: ['Gradient accumulation is supposed to be mathematically equivalent to full batch training; however, losses did not match between training runs where the setting was toggled on and off.', HF],
  hfCorrect: ['the correct loss should be computed by the total loss across all batches in a gradient accumulation step divided by the total number of all non padding tokens in those batches. This is not the same as the average of the per-batch loss values.', HF],
  hfFix: ['loss = nn.functional.cross_entropy(shift_logits, shift_labels, ignore_index=-100, reduction="sum")', HF],
  count: ['num_items_in_batch = sum((batch["labels"].ne(-100)).sum() for batch in batch_samples)', TR],
  oldNorm: ['we need to normalize the loss by the number of gradient accumulation steps', TR],
  adds: ['Gradients by default add up; to prevent double-counting, we explicitly zero them at each iteration.', 't1-layer-loss-step/pytorch-tutorial-optimization.txt'],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  mccandlish: { label: 'McCandlish et al., An Empirical Model of Large-Batch Training (arXiv 1812.06162)', url: 'https://arxiv.org/abs/1812.06162' },
  goyal: { label: 'Goyal et al., Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour (arXiv 1706.02677)', url: 'https://arxiv.org/abs/1706.02677' },
  ultrascale: { label: 'Hugging Face, The Ultra-Scale Playbook: Training LLMs on GPU Clusters', url: 'https://huggingface.co/spaces/nanotron/ultrascale-playbook' },
  hfblog: { label: 'Hugging Face blog, Fixing Gradient Accumulation (16 Oct 2024)', url: 'https://huggingface.co/blog/gradient_accumulation' },
  trainer: { label: 'Transformers v4.57.0, trainer.py (the Trainer)', url: 'https://github.com/huggingface/transformers/blob/v4.57.0/src/transformers/trainer.py' },
  tutorial: { label: 'PyTorch tutorial, Optimizing Model Parameters', url: 'https://pytorch.org/tutorials/beginner/basics/optimization_tutorial.html' },
};

// ---- the toy (ours): one weight w, model y = w x, loss per example = half of (w x - y) squared --------------------------------
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell
export const DATA = { n: 4096, wTrue: 2, noise: 5, seed: 2024 };      // x uniform in (-1, 1); y = 2 x + noise uniform in (-5, 5)
export const SPREAD = { sizes: [1, 4, 16, 64], draws: 2000, seed: 99 };
export const AT = [0, 1, 1.5];                                         // weights at which we measure the noise scale
export const CURVE = [1, 8, 64, 512];                                  // batch sizes for the progress-per-step table
export const RUN = { budget: 2048, reps: 200, seed: 7, base: [8, 0.1], configs: [[8, 0.1], [64, 0.1], [64, 0.8], [512, 3.2], [512, 6.4]] };
export const GOYAL = { refLr: 0.1, refBatch: 256, big: 8192 };         // eta = 0.1 x batch / 256 (Goyal et al., ResNet-50, ImageNet, SGD)
export const ACC = { micro: 4, tokensEach: 6, seed: 31, w0: 0.5, lens: [5, 12, 3, 9], seed2: 57 };
export const RECIPE = { mbs: 4, seq: 4096, acc: 8, dp: 8 };            // a made-up counting example, not a real recipe

export const FORMULA = {
  grad: 'batch gradient = average of the examples\' gradients',
  noiseScale: 'noise scale = variance of one example\'s gradient ÷ (true gradient)²',
  steps: 'steps needed = fewest steps × (1 + noise scale ÷ batch)',
  examples: 'examples needed = fewest examples × (1 + batch ÷ noise scale)',
  linear: 'new learning rate = old learning rate × (new batch ÷ old batch)',
  stable: 'stable only if the learning rate is below 2 ÷ curvature',
  accum: 'global batch = micro-batch × accumulation steps × data-parallel copies',
  tokensPer: 'tokens per step = sequences per micro-batch × length × accumulation steps × copies',
  naive: 'wrong: average of the micro-batch averages',
  right: 'right: sum of all token gradients ÷ total tokens',
};
export const CMD = {
  zero: 'optimizer.zero_grad()', back: 'loss.backward()', step: 'optimizer.step()',
  sumLoss: 'loss(reduction="sum") / total_tokens',
};

// ---- the maths (the Python cell repeats every line of it) -------------------------------------------------------------------
const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
const rng = (seed) => { let x = seed; return () => { x = x * RNG.mul % RNG.mod; return x / RNG.mod; }; };
let popMemo;
export function population() {
  if (popMemo) return popMemo;
  const next = rng(DATA.seed), X = [], Y = [];
  for (let i = 0; i < DATA.n; i++) {
    const x = 2 * next() - 1, e = DATA.noise * (2 * next() - 1);
    X.push(x); Y.push(DATA.wTrue * x + e);
  }
  const h = mean(X.map((v) => v * v)), wStar = mean(X.map((v, i) => v * Y[i])) / h;
  const loss = (w) => mean(X.map((v, i) => 0.5 * (w * v - Y[i]) * (w * v - Y[i])));
  return (popMemo = { X, Y, h, wStar, loss, lossMin: loss(wStar) });
}
export const gradAt = (P, w, i) => P.X[i] * (w * P.X[i] - P.Y[i]);
export function noiseAt(w) {
  const P = population(), g = P.X.map((_, i) => gradAt(P, w, i)), G = mean(g), V = mean(g.map((v) => (v - G) * (v - G)));
  return { w, G, V, scale: V / (G * G) };
}
export function spread() {
  const P = population(), g0 = P.X.map((_, i) => gradAt(P, 0, i)), n0 = noiseAt(0), next = rng(SPREAD.seed);
  return SPREAD.sizes.map((B) => {
    const gs = [];
    for (let r = 0; r < SPREAD.draws; r++) { let s = 0; for (let k = 0; k < B; k++) s += g0[Math.floor(next() * DATA.n)]; gs.push(s / B); }
    const m = mean(gs), sd = Math.sqrt(mean(gs.map((v) => (v - m) * (v - m)))), pred = Math.sqrt(n0.V / B);
    return { B, sd, pred, ratio: sd / pred };
  });
}
export function curve(Bn) { return CURVE.map((B) => ({ B, steps: 1 + Bn / B, examples: 1 + B / Bn, speed: 1 / (1 + Bn / B) })); }
export function runs() {
  const P = population(), next = rng(RUN.seed), start = P.loss(0) - P.lossMin;
  const out = RUN.configs.map(([B, lr]) => {
    let tot = 0, bad = 0;
    for (let r = 0; r < RUN.reps; r++) {
      let w = 0;
      for (let t = 0; t < RUN.budget / B; t++) { let s = 0; for (let k = 0; k < B; k++) s += gradAt(P, w, Math.floor(next() * DATA.n)); w -= lr * s / B; }
      const ex = P.loss(w) - P.lossMin; tot += ex; if (!(ex < start)) bad++;
    }
    return { B, lr, steps: RUN.budget / B, excess: tot / RUN.reps, worse: bad };
  });
  return { rows: out, start, limit: 2 / P.h };
}
// accumulation equals the big batch (equal micro-batches), and the padding trap (unequal ones)
export function accumulation() {
  const next = rng(ACC.seed), K = ACC.micro, m = ACC.tokensEach, all = [];
  for (let j = 0; j < K; j++) { const row = []; for (let t = 0; t < m; t++) row.push(ACC.w0 - (2 * next() - 1)); all.push(row); }
  const big = mean(all.flat()), acc = mean(all.map((row) => mean(row)));
  const next2 = rng(ACC.seed2), uneven = ACC.lens.map((n) => { const row = []; for (let t = 0; t < n; t++) row.push(ACC.w0 - (2 * next2() - 1)); return row; });
  const total = uneven.reduce((s, r) => s + r.length, 0), flatAll = uneven.flat();
  const bigU = flatAll.reduce((s, v) => s + v, 0) / total, naive = mean(uneven.map((r) => mean(r)));
  const right = uneven.reduce((s, r) => s + r.reduce((a, v) => a + v, 0), 0) / total;
  const kShort = Math.min(...ACC.lens), kLong = Math.max(...ACC.lens);
  return {
    K, m, big, acc, same: Math.abs(big - acc) < 1e-12, tokens: K * m,
    lens: ACC.lens, total, bigU, naive, right, rightSame: Math.abs(bigU - right) < 1e-12, off: Math.abs(naive - bigU) / Math.abs(bigU),
    weightShort: 1 / (ACC.lens.length * kShort), weightLong: 1 / (ACC.lens.length * kLong), weightRight: 1 / total, kShort, kLong,
    ratio: (1 / (ACC.lens.length * kShort)) / (1 / (ACC.lens.length * kLong)),
  };
}
export function story() {
  const P = population(), n0 = noiseAt(0), at = AT.map(noiseAt), sp = spread(), cv = curve(n0.scale), rn = runs(), ac = accumulation();
  const seqs = RECIPE.mbs * RECIPE.acc * RECIPE.dp, toks = seqs * RECIPE.seq;
  const [bB, bLr] = RUN.base;
  return {
    h: P.h, wStar: P.wStar, n0, at, sp, cv, rn, ac, seqs, toks, microToks: RECIPE.mbs * RECIPE.seq,
    refAtBig: GOYAL.refLr * GOYAL.big / GOYAL.refBatch, scaleK: GOYAL.big / GOYAL.refBatch, speedAtNoise: 1 / (1 + n0.scale / n0.scale),
    lrFor: (B) => bLr * B / bB, base: { B: bB, lr: bLr }, spreadDrop: sp[0].sd / sp[3].sd,
    microCount: ac.K, perExample: (rn.rows[0].lr / rn.rows[0].B),
    stepsRatio: rn.rows[0].steps / rn.rows[2].steps,
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const f4 = (x) => x.toFixed(4);
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;

// The lines the Python cell prints, built here from the JS numbers (the test compares them).
export function report() {
  const s = story(), L = [];
  L.push(`population: ${fmtInt(DATA.n)} examples, true slope ${DATA.wTrue}, at w=0 the true gradient is ${f3(s.n0.G)}, one example's gradient has variance ${f3(s.n0.V)}, noise scale ${f2(s.n0.scale)}`);
  s.sp.forEach((r) => L.push(`batch ${r.B}: measured spread ${f3(r.sd)}, predicted ${f3(r.pred)}, ratio ${f3(r.ratio)}`));
  s.at.forEach((r) => L.push(`w=${r.w}: gradient ${f3(r.G)}, variance ${f3(r.V)}, noise scale ${f2(r.scale)}`));
  s.cv.forEach((r) => L.push(`batch ${r.B}: steps x ${f2(r.steps)}, examples x ${f2(r.examples)}, progress per step ${pct(r.speed)}`));
  s.rn.rows.forEach((r) => L.push(`batch ${r.B}, lr ${r.lr}: ${r.steps} steps, excess loss ${f4(r.excess)}, worse than the start in ${r.worse} of ${RUN.reps} runs`));
  L.push(`start excess loss ${f2(s.rn.start)}, stability limit lr < ${f2(s.rn.limit)}`);
  L.push(`${s.ac.K} micro-batches of ${s.ac.m} tokens: accumulated gradient equals the big-batch gradient: ${s.ac.same ? 'yes' : 'no'}`);
  L.push(`micro-batch tokens ${s.ac.lens.join(', ')}: big batch ${f4(s.ac.bigU)}, mean of means ${f4(s.ac.naive)}, divide by total tokens ${f4(s.ac.right)}`);
  L.push(`a token in the shortest micro-batch counts ${f2(s.ac.ratio)}x a token in the longest`);
  L.push(`${RECIPE.mbs} x ${fmtInt(RECIPE.seq)} x ${RECIPE.acc} x ${RECIPE.dp} = ${fmtInt(s.toks)} tokens per step`);
  return L;
}

export const WORK = {
  lead: 'Use this when you change the batch size of a training run, or when one GPU cannot hold the batch you want.',
  rows: [
    { want: 'Change the batch size and keep training stable.', do: 'Scale the learning rate with the batch (linear for SGD, a gentler rule for Adam), and add a warmup before you trust it.', check: 'Run a short test at the new batch and compare the loss curve with the old one at the same number of examples seen, not the same number of steps.' },
    { want: 'Pick a batch size that is worth its cost.', do: 'Estimate the noise scale from your own gradient measurements (the noise paper explains how) and treat it as the point where more batch stops paying.', check: 'If doubling the batch no longer cuts the steps you need, you are past the noise scale.' },
    { want: 'Fit a big batch in a small memory.', do: 'Split it into micro-batches and accumulate the gradients, then take one optimizer step.', check: 'Run one step both ways on the same data and compare the gradients: they should match to rounding.' },
    { want: 'Train on text with padding and uneven lengths.', do: 'Add up the loss over all real tokens of every micro-batch and divide once by the total token count.', check: 'Log the token count per micro-batch. If the counts differ and you divide each micro-batch by its own count, the loss is wrong.' },
    { want: 'Report one batch size that others can compare.', do: 'Write it in tokens per optimizer step, from micro-batch, length, accumulation steps and data-parallel copies.', check: 'Multiply the four numbers and check the product against the logged tokens per step.' },
  ],
};

export const DEEPER = [
  { title: 'An Empirical Model of Large-Batch Training', url: SOURCES.mccandlish.url, why: 'Defines the gradient noise scale, shows how it predicts the largest useful batch across many tasks, and gives the caveats.' },
  { title: 'Accurate, Large Minibatch SGD', url: SOURCES.goyal.url, why: 'The linear scaling rule and the gradual warmup in one worked ImageNet run, with where it stops working.' },
  { title: 'The Ultra-Scale Playbook', url: SOURCES.ultrascale.url, why: 'Gradient accumulation and global batch size in tokens, then how data parallelism does the same thing across GPUs.' },
  { title: 'Fixing Gradient Accumulation', url: SOURCES.hfblog.url, why: 'The bug where accumulation did not match one big batch, why it happened, and the fix in the loss.' },
];

export function quiz() {
  const s = story(), r = s.rn.rows;
  return [
    { q: 'You make the batch four times bigger. What happens to the noise in the batch gradient?',
      a: `It falls to half: the spread goes with one over the square root of the batch. In our toy the spread was ${f3(s.sp[0].sd)} at batch ${s.sp[0].B}, ${f3(s.sp[1].sd)} at batch ${s.sp[1].B}, and ${f3(s.sp[2].sd)} at batch ${s.sp[2].B}.` },
    { q: 'What does the noise scale tell you?',
      a: `The batch size where more batch stops paying: below it, doubling the batch nearly halves the steps; above it, you add examples for little gain. In our toy it is ${f2(s.n0.scale)} at the start, and it grows to ${f2(s.at[2].scale)} near the end as the true gradient shrinks. Our arithmetic, one weight, not a language model.` },
    { q: `You raise the batch from ${s.base.B} to ${r[2].B}. What learning rate does the linear rule give, and what did it do in our toy?`,
      a: `Multiply by ${r[2].B / s.base.B}: from ${s.base.lr} to ${r[2].lr}. After the same ${fmtInt(RUN.budget)} examples the excess loss was ${f4(r[2].excess)}, close to ${f4(r[0].excess)} at batch ${r[0].B}; keeping ${r[1].lr} gave ${f4(r[1].excess)}.` },
    { q: 'Gradient accumulation gives the same gradient as one big batch. When does it not?',
      a: `When you divide each micro-batch by its own token count. With micro-batches of ${s.ac.lens.join(', ')} real tokens, the mean of means was ${f4(s.ac.naive)} against ${f4(s.ac.bigU)} for the real batch. Add the loss over all tokens and divide once by the total (${s.ac.total}): ${f4(s.ac.right)}.` },
    { q: `A run uses ${RECIPE.mbs} sequences of ${fmtInt(RECIPE.seq)} tokens per micro-batch, ${RECIPE.acc} accumulation steps and ${RECIPE.dp} copies. How many tokens per optimizer step?`,
      a: `${RECIPE.mbs} × ${fmtInt(RECIPE.seq)} × ${RECIPE.acc} × ${RECIPE.dp} = ${fmtInt(s.toks)} tokens (${fmtInt(s.seqs)} sequences). A made-up recipe, to practise counting.` },
  ];
}
