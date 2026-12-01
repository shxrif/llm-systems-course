// Lesson 1.8, "Warmup and schedules": the single source of truth for every fact and number.
// Facts: saved files under sources/ (sources/t1-warmup-schedules/README.txt says how each was saved).
// tests/check-t1-warmup-schedules.mjs finds every quote below, word for word, in its saved file.
export const CHECKED = '27 Nov 2026';
const D = 't1-warmup-schedules/';
const GOYAL = 't1-batches-noise-accumulatio/arxiv-1706.02677-goyal-large-minibatch.txt';
const RADAM = D + 'arxiv-1908.03265v4-radam.txt', SGDR = D + 'arxiv-1608.03983v5-sgdr.txt', MINI = D + 'arxiv-2404.06395-minicpm.txt';
const HAG = D + 'arxiv-2405.18392v3-hagele-beyond-fixed-durations.txt', SMOL = D + 'smol-training-playbook.txt';
const HF = D + 'transformers-v4.57.0-optimization.py', TORCH = D + 'pytorch-2.9-CosineAnnealingLR.txt';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  goyalRamp: ['We present an alternative warmup that gradually ramps up the learning rate from a small to a large value.', GOYAL],
  goyalWhy: ['This ramp avoids a sudden increase of the learning rate, allowing healthy convergence at the start of training.', GOYAL],
  radamVar: ['its variance is problematically large in the early stage, and presume warmup works as a variance reduction technique.', RADAM],
  radamSmall: ['it is better to use smaller learning rates in the first few epochs of training, which justifies the warmup heuristic.', RADAM],
  smolFixed: ['Most modern LLMs use a fixed number of warmup steps (for example, 2,000) regardless of model size and length of training', SMOL],
  smolShort: ['Using 1–5% of training steps is common for very short training runs.', SMOL],
  smolLonger: ['For longer runs, we’ve found that increasing the number of warmup steps doesn’t generally affect performance.', SMOL],
  smolCosine: ['Its main disadvantage is inflexibility; we need to know how many steps we’re going to train for up front, as the cosine cycle length must match the total training duration.', SMOL],
  smolWsd: ['You maintain a constant high learning rate for most of training, then either sharply decay in the final phase (typically the last 10–20% of tokens) for WSD', SMOL],
  smolShare: ['In general, it is recommended to allocate 10–20% of total tokens to the decay phase', SMOL],
  smolMatch: ['studies show that both WSD and multi-step match the performance of cosine decay', SMOL],
  smolGlm: ['WSD performs worse than cosine decay on general benchmarks (SimpleQA, MMLU), but they don’t provide any results.', SMOL],
  hagNeed: ['scale and training research has been needlessly complex due to reliance on the cosine schedule, which prevents training across different lengths for the same model size.', HAG],
  hagAlt: ['constant learning rate and cooldowns — and find that it scales predictably and reliably similar to cosine.', HAG],
  hagTen: ['then gradually decreases, typically to 10% of the maximum LR', HAG],
  miniWsd: ['we propose to explicitly divide the training stage into the high learning rate stage and learning rate decay stage.', MINI],
  miniReuse: ['makes the reusing of model intermediate checkpoints highly feasible.', MINI],
  sgdrCos: ['we decay the learning rate with a cosine annealing for each batch', SGDR],
  torchCos: ['Set the learning rate of each parameter group using a cosine annealing schedule.', TORCH],
  hfCos: ['decreases following the values of the cosine function between the initial lr set in the optimizer to 0, after a warmup period during which it increases linearly between 0 and the initial lr set in the optimizer.', HF],
  hfWsd: ['1. warmup: increase from min_lr_ratio times the initial learning rate to the initial learning rate following a warmup_type. 2. stable: constant learning rate. 3. decay: decrease from the initial learning rate to min_lr_ratio times the initial learning rate following a decay_type.', HF],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  goyal: { label: 'Goyal et al., Accurate, Large Minibatch SGD (arXiv, ResNet-50 on ImageNet)', url: 'https://arxiv.org/abs/1706.02677' },
  radam: { label: 'Liu et al., On the Variance of the Adaptive Learning Rate and Beyond (arXiv, version 4)', url: 'https://arxiv.org/abs/1908.03265' },
  sgdr: { label: 'Loshchilov and Hutter, SGDR: Stochastic Gradient Descent with Warm Restarts (arXiv, version 5)', url: 'https://arxiv.org/abs/1608.03983' },
  minicpm: { label: 'Hu et al., MiniCPM: Unveiling the Potential of Small Language Models (arXiv)', url: 'https://arxiv.org/abs/2404.06395' },
  hagele: { label: 'Hägele et al., Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations (arXiv, version 3)', url: 'https://arxiv.org/abs/2405.18392' },
  smol: { label: 'Hugging Face, The Smol Training Playbook (web page)', url: 'https://huggingfacetb-smol-training-playbook.hf.space/' },
  hf: { label: 'Hugging Face Transformers v4.57.0, src/transformers/optimization.py', url: 'https://github.com/huggingface/transformers/blob/v4.57.0/src/transformers/optimization.py' },
  torch: { label: 'PyTorch 2.9 documentation, CosineAnnealingLR', url: 'https://docs.pytorch.org/docs/2.9/generated/torch.optim.lr_scheduler.CosineAnnealingLR.html' },
};

export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const f6 = (x) => x.toFixed(6);
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const pct = (x) => `${Math.round(x * 100)}%`;

// ---- our running example (ours, for teaching; no GPU, no PyTorch run) -------------------------------------------------------
// Four weights with different curvature h, loss = mean of (h × w × w / 2), every gradient gets seeded noise, Adam does the step.
// The noise comes from the Park-Miller generator (x = x × 48271 mod 2147483647), the same in JavaScript and Python.
export const CFG = {
  H: [1, 4, 16, 64], start: 1, sigma: 0.5, seeds: [7, 11, 13, 17, 19, 23, 29, 31],
  T: 400, warm: 20, peak: 0.3, floor: 0.1, decay: 0.2, cut: 200, tail: 5,
  b1: 0.9, b2: 0.999, eps: 1e-8,
  noise: { trials: 200, seed0: 1001, stride: 7, at: [1, 5, 20, 100] },
};
export const FORMULA = {
  lr: 'lr(step) = peak × mult(step)',
  warm: 'mult = (step + 1) / W   for step below W',
  cos: 'mult = floor + (1 − floor) × 0.5 × (1 + cos(π × progress))',
  wsd: 'mult = 1 from the end of warmup until step T − D, then a straight line down to floor over D steps',
  adam1: 'first Adam update = lr × m̂ / (√v̂ + ε), and with one gradient m̂ / √v̂ is +1 or −1',
};
export const CMD = { cosine: 'get_cosine_schedule_with_warmup', wsd: 'get_wsd_schedule', cosAnneal: 'CosineAnnealingLR' };

export const pm = (x) => (x * 48271) % 2147483647;
const round = (x) => Math.floor(x + 0.5);
export const decaySteps = (T) => round(CFG.decay * T);
const warm = (t) => Math.min(1, (t + 1) / CFG.warm);
// the learning-rate multiplier (0 to 1) at step index t of a run that lasts T steps
export function mult(kind, t, T = CFG.T) {
  const { warm: W, floor } = CFG;
  if (kind === 'none') return 1;
  if (t < W) return warm(t);
  if (kind === 'const') return 1;
  if (kind === 'cos') return floor + (1 - floor) * 0.5 * (1 + Math.cos(Math.PI * (t - W) / (T - W)));
  const Dd = decaySteps(T);
  return t < T - Dd ? 1 : 1 - (1 - floor) * (t - (T - Dd)) / Dd;
}
export function run(kind, T, seed) {
  const { H, start, sigma, peak, b1, b2, eps } = CFG;
  let x = seed; const w = H.map(() => start), m = H.map(() => 0), v = H.map(() => 0), L = [];
  for (let t = 1; t <= T; t++) {
    const lr = peak * mult(kind, t - 1, T);
    const g = H.map((h, i) => { x = pm(x); return h * w[i] + sigma * ((x % 2001) / 1000 - 1); });
    for (let i = 0; i < H.length; i++) {
      m[i] = b1 * m[i] + (1 - b1) * g[i]; v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i];
      w[i] = w[i] - lr * (m[i] / (1 - b1 ** t)) / (Math.sqrt(v[i] / (1 - b2 ** t)) + eps);
    }
    L.push(H.reduce((a, h, i) => a + 0.5 * h * w[i] * w[i], 0) / H.length);
  }
  return L;
}
// mean over the seeds of the mean loss of the last `tail` steps among the first `stop` steps
export function endLoss(kind, T, stop = T) {
  let a = 0;
  for (const sd of CFG.seeds) { const L = run(kind, T, sd).slice(0, stop).slice(-CFG.tail); a += L.reduce((p, q) => p + q, 0) / L.length; }
  return a / CFG.seeds.length;
}
// size of one Adam update in units of the learning rate, when every gradient is pure noise (rms over trials)
export function noiseSteps() {
  const { sigma, b1, b2, eps, noise } = CFG, last = Math.max(...noise.at), acc = noise.at.map(() => 0);
  for (let k = 0; k < noise.trials; k++) {
    let x = noise.seed0 + k * noise.stride, m = 0, v = 0;
    for (let t = 1; t <= last; t++) {
      x = pm(x); const g = ((x % 2001) / 1000 - 1) * sigma;
      m = b1 * m + (1 - b1) * g; v = b2 * v + (1 - b2) * g * g;
      const j = noise.at.indexOf(t);
      if (j >= 0) { const s = (m / (1 - b1 ** t)) / (Math.sqrt(v / (1 - b2 ** t)) + eps); acc[j] += s * s; }
    }
  }
  return noise.at.map((t, j) => ({ t, rms: Math.sqrt(acc[j] / noise.trials) }));
}

export function story() {
  const { H, T, warm: W, peak, floor, cut, tail, seeds, start } = CFG;
  const Dd = decaySteps(T), D2 = decaySteps(cut);
  const L0 = H.reduce((a, h) => a + 0.5 * h * start * start, 0) / H.length;
  const noise = noiseSteps();
  const rows = [0, W - 1, T / 4, T / 2, T - Dd, T - 1].map((t) => ({ t, cos: peak * mult('cos', t), wsd: peak * mult('wsd', t) }));
  const end = { none: endLoss('none', T), const: endLoss('const', T), cos: endLoss('cos', T), wsd: endLoss('wsd', T) };
  const part = { cosCut: endLoss('cos', T, cut), cosOwn: endLoss('cos', cut), wsdCut: endLoss('wsd', T, cut), wsdBranch: endLoss('wsd', cut) };
  const a = run('wsd', T, seeds[0]), b = run('wsd', cut, seeds[0]);
  let same = 0; const shared = cut - D2;
  for (let t = 0; t < shared; t++) same = Math.max(same, Math.abs(a[t] - b[t]));
  return {
    H, T, W, Dd, D2, peak, floor, cut, tail, nSeeds: seeds.length, L0, noise, rows, end, part, shared, same,
    warmPct: W / T, decayPct: CFG.decay, nWeights: H.length,
    cosOverWsd: end.wsd / end.cos, constOverWsd: end.const / end.wsd, constOverCos: end.const / end.cos,
    warmGain: end.none / end.const,
    cutOverOwn: part.cosCut / part.cosOwn, wsdCutOverBranch: part.wsdCut / part.wsdBranch,
    first: noise[0].rms, later: noise[noise.length - 1].rms, firstOverLater: noise[0].rms / noise[noise.length - 1].rms,
  };
}

// The lines the Python cell prints (the test compares them with its output).
export function lines() {
  const s = story(), o = [];
  o.push(`toy: ${s.nWeights} weights, curvature ${CFG.H.join(', ')}, start ${CFG.start}, noise ${CFG.sigma}, peak lr ${CFG.peak}, ${s.T} steps, warmup ${s.W}, start loss ${f3(s.L0)}`);
  o.push(`Adam update size in lr units on pure noise (rms of ${CFG.noise.trials} trials): ${s.noise.map((n) => `step ${n.t} = ${f3(n.rms)}`).join(', ')}`);
  for (const r of s.rows) o.push(`lr at step ${r.t}: cosine ${f3(r.cos)}, WSD ${f3(r.wsd)}`);
  o.push(`end loss (mean of last ${s.tail} steps, ${s.nSeeds} seeds), ${s.T} steps: no warmup ${f6(s.end.none)}, constant ${f6(s.end.const)}, cosine ${f6(s.end.cos)}, WSD ${f6(s.end.wsd)}`);
  o.push(`stop at step ${s.cut}: cosine planned for ${s.T} ${f6(s.part.cosCut)}, cosine planned for ${s.cut} ${f6(s.part.cosOwn)}, WSD still flat ${f6(s.part.wsdCut)}, WSD cooled down ${f6(s.part.wsdBranch)}`);
  o.push(`WSD for ${s.T} steps and WSD for ${s.cut} steps share the first ${s.shared} steps: largest loss difference ${f6(s.same)}`);
  return o;
}

export const WORK = {
  lead: 'Use this when you set the learning-rate schedule for a training run, or when a run has to stop earlier or later than planned.',
  rows: [
    { want: 'Pick a warmup that is long enough and not a big share of the run.', do: 'Use a fixed number of warmup steps, in the range the Smol playbook reports for modern models, and keep it short when the run is short.', check: 'Plot the learning rate for the first steps and confirm it reaches the peak by the step you chose.' },
    { want: 'Match the schedule to what you know about the run length.', do: 'If the length is fixed in advance, a cosine schedule is a safe default; if you may extend or stop early, choose constant then cooldown.', check: 'Write down the planned total steps next to the schedule, and change both together.' },
    { want: 'Leave enough room for the final decay.', do: 'Give the cooldown a share of the run, in the range the playbook recommends, and end at a small fraction of the peak, not at zero by habit.', check: 'Read the learning rate on the last step and confirm it equals the floor you meant.' },
    { want: 'Keep a resumable checkpoint.', do: 'Save a checkpoint at the end of the flat phase, so a later cooldown branches from it and the earlier steps are not repeated.', check: 'Start a cooldown from the saved checkpoint and confirm its first losses match the original run.' },
  ],
};

export const DEEPER = [
  { title: 'Goyal et al., Accurate, Large Minibatch SGD', url: SOURCES.goyal.url, why: 'The gradual warmup that avoids a sudden jump in the learning rate, with large minibatches on an image model.' },
  { title: 'Liu et al., On the Variance of the Adaptive Learning Rate', url: SOURCES.radam.url, why: 'Why the adaptive step is noisy early and how that links to warmup.' },
  { title: 'Hägele et al., Beyond Fixed Training Durations', url: SOURCES.hagele.url, why: 'Constant learning rate with a cooldown compared with cosine, on decoder-only language models.' },
  { title: 'Hugging Face, The Smol Training Playbook', url: SOURCES.smol.url, why: 'Practical advice on warmup length, cosine, WSD and the share of the run used for decay.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'Why do many recipes start the learning rate near zero and not at the peak?',
      a: `Early steps are the least reliable. The Adam paper analysis says: "${say('radamVar')}" In our toy, the first Adam update moves each weight by exactly the learning rate (size ${f3(s.first)} in lr units), and by step ${s.noise[s.noise.length - 1].t} the typical size is ${f3(s.later)} (our arithmetic, pure noise).` },
    { q: 'What does a cosine schedule need to know before the run starts?',
      a: `The total number of steps. The Smol playbook: "${say('smolCosine')}" In our toy, a cosine run planned for ${s.T} steps and stopped at step ${s.cut} ended at ${f6(s.part.cosCut)}, ${times(s.cutOverOwn, 1)} the loss of a run planned for ${s.cut} (our arithmetic).` },
    { q: 'What are the three phases of WSD?',
      a: `Warmup, stable and decay. The Transformers docstring lists them: "${say('hfWsd')}" In our toy the flat phase ends at step ${s.T - s.Dd} and the decay lasts ${s.Dd} steps, ${pct(s.decayPct)} of the run.` },
    { q: 'What is the practical gain of WSD in our toy, and what did it cost?',
      a: `A checkpoint from the flat phase can be cooled down at any time. Stopping the ${s.T}-step WSD run at step ${s.cut} with no cooldown gave ${f6(s.part.wsdCut)}; branching a cooldown from the saved checkpoint gave ${f6(s.part.wsdBranch)}, ${times(s.wsdCutOverBranch, 1)} lower. But with the full ${s.T} steps, cosine ended at ${f6(s.end.cos)} and WSD at ${f6(s.end.wsd)}, ${times(s.cosOverWsd, 1)} higher (our arithmetic, our toy).` },
    { q: 'Do the papers say WSD always matches cosine?',
      a: `No. The Smol playbook says "${say('smolMatch')}" and also notes a report that "${say('smolGlm')}" Our toy shows cosine ahead at the same length, so treat the match as something to test on your own setup.` },
  ];
}
