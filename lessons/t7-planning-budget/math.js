// Lesson 7.10, "Planning a budget": the single source of truth for every fact and number.
// Facts: the saved files under sources/t7-planning-budget/ (README.txt says how each was saved).
// tests/check-t7-planning-budget.mjs finds every quote below, word for word, in its saved file.
import { fmtInt, SIX, RATIO, FIT, loss, nOpt } from '../t7-chinchilla/math.js';

export { fmtInt, SIX, RATIO };
export const CHECKED = '1 Dec 2026';
const PB = 't7-planning-budget/smol-training-playbook.txt';
const HOF = 't7-planning-budget/2203.15556.txt';

// ---- quotes: [text, path under sources/] ----------------------------------------------------------------------------------
export const Q = {
  sixND: ['\\text{FLOPs}(N,D)\\approx 6ND', HOF],                          // test only: never shown (it is LaTeX)
  equal: ['model size and the amount of training data should be increased in approximately equal proportions', HOF],
  plan: ['Plan for training cost plus ablations plus a buffer for surprises.', PB],
  table: ['Main pretraining run 384 30 276,480 Ablations (pretraining) 192 15 69,120 Ablations (mid-training) 192 10 46,080 Training reset / debugging 384 / 192 3 / 4 46,080 Total cost - - 437,760', PB],
  half: ['Ablations and debugging consumed a total of 161,280 GPU hours, more than half the cost of our main training run', PB],
  hundred: ['We ran over 100 ablations across SmolLM3', PB],
  cost: ['ablations become a substantial cost center rather than minor experiments.', PB],
  newArch: ['implementing new architecture changes', PB],
  evalCost: ['We estimate evaluation costs to be slightly under 10,000 GPU hours.', PB],
  inputs: ['Model size: 3B parameters Training tokens: 11T tokens Target training time: ~4 weeks Expected MFU: 30% (based on similar-scale experiments)', PB],
  flops: ['Total FLOPs = 6 × 3 × 1 0 9 params × 11 × 1 0 12 tokens = 1.98 × 1 0 23 FLOPs', PB],
  eff: ['Effective throughput = 720 × 10 12 FLOPs/sec × 0.30 = 216 × 10 12 FLOPs/sec', PB],
  booked: ['This calculation pointed us toward 375–400 H100s, and we secured 384', PB],
  pilot: ['Our main setup is a 1B transformer following the Llama 3.2 1B architecture trained on 45B tokens. This takes about a day and a half to train on a node of eight H100s using this Nanotron config (42k tokens per second per GPU).', PB],
  overtrain: ['choosing to overtrain means you have to decide on these factors yourself.', PB],
  restarted: ['Given that we restarted our run after 1T tokens', PB],
  twice: ['but cost almost twice as much to train. Restarting made sense.', PB],
  fixFly: ['However, many issues can be course-corrected mid-run to avoid wasting compute.', PB],
  notLoss: ['The reason we caught the tensor parallelism bug was not the loss curve, which looked fine, but the fact that downstream evaluations were lagging behind expectations.', PB],
  reference: ['having evaluations from SmolLM2’s intermediate checkpoints was critical, as they gave us an early indication that the 3B model wasn’t on the right track.', PB],
  throughput: ['we expected stable throughput between 13,500–14,000 tokens/sec across the run, and any sustained deviation was a red flag.', PB],
  spikes: ['Non-recoverable spikes: With these, the model either diverges or plateaus at worse performance than before the spike.', PB],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  playbook: { label: 'Hugging Face, The Smol Training Playbook (live page, no version shown)', url: 'https://huggingfacetb-smol-training-playbook.hf.space/' },
  hoffmann: { label: 'Hoffmann et al., Training Compute-Optimal Large Language Models (arXiv 2203.15556)', url: 'https://arxiv.org/abs/2203.15556' },
};

// ---- the borrowed case: SmolLM3 (3B parameters, 11 trillion tokens, H100 GPUs, the authors' own cluster) -------------------------
export const CASE = { n: 3e9, d: 11e12, weeks: 4, mfu: 0.30, perGpu: 720e12, secWeek: 604800, booked: 384, restartAtTokens: 1e12 };
export const PHASES = [          // the playbook's table: GPUs and days per row (the reset row has two parts)
  { name: 'main run', parts: [[384, 30]] },
  { name: 'pretraining ablations', parts: [[192, 15]] },
  { name: 'mid-training ablations', parts: [[192, 10]] },
  { name: 'reset and debugging', parts: [[384, 3], [192, 4]] },
];
export const PILOT = { n: 1e9, d: 45e9, tokPerSecGpu: 42e3, gpusInNode: 8, count: 100 };   // the playbook's baseline ablation: 1B model, 45B tokens, 42k tokens/s per GPU
export const POT = 1e23;                         // a pot of compute for the price table: our round example
export const MINE = { gpuHours: 100000 };        // our example team's pot: an assumption, not a source number

// ---- our toy: does a stop rule catch a bad run? (seeded, on the paper's fitted loss surface; nothing here was run on a GPU) ------
export const RNG = { mul: 48271, mod: 2147483647 };       // Park-Miller, the same in the Python cell
export const WATCH = {
  n: 3e9, dTotal: 11e12, everyPct: 2, onsetPct: 20, lossBand: 0.01, evalBand: 0.05, lossNoise: 0.003, evalNoise: 0.01, inARow: 2, seed: 7,
  scenarios: [
    { name: 'healthy run', loss: 0, evalGap: 0 },
    { name: 'loud bug', loss: 0.03, evalGap: 0 },
    { name: 'faint bug', loss: 0.005, evalGap: 0 },
    { name: 'silent bug', loss: 0, evalGap: 0.08 },
  ],
};
export function watch() {
  const W = WATCH, steps = 100 / W.everyPct;
  return W.scenarios.map((sc) => {
    let x = W.seed, runL = 0, runE = 0, stopLoss = null, stopEval = null, worstLoss = 0, worstEval = 0;
    for (let k = 1; k <= steps; k++) {
      const pct = k * W.everyPct, on = pct >= W.onsetPct;
      const f = loss(W.n, (pct / 100) * W.dTotal);
      x = (x * RNG.mul) % RNG.mod; const u1 = (x / RNG.mod) * 2 - 1;
      x = (x * RNG.mul) % RNG.mod; const u2 = (x / RNG.mod) * 2 - 1;
      const gapL = (f * (1 + (on ? sc.loss : 0)) * (1 + W.lossNoise * u1)) / f - 1;      // loss above the forecast (a fraction)
      const gapE = -(on ? sc.evalGap : 0) + W.evalNoise * u2;                              // score against a reference run (negative = behind)
      worstLoss = Math.max(worstLoss, gapL); worstEval = Math.min(worstEval, gapE);
      runL = gapL > W.lossBand ? runL + 1 : 0; runE = gapE < -W.evalBand ? runE + 1 : 0;
      if (stopLoss === null && runL >= W.inARow) stopLoss = pct;
      if (stopEval === null && runE >= W.inARow) stopEval = pct;
    }
    return { name: sc.name, stopLoss, stopEval, worstLoss, worstEval };
  });
}

export function story() {
  const flops = SIX * CASE.n * CASE.d, perGpu = CASE.perGpu * CASE.mfu, secs = CASE.weeks * CASE.secWeek;
  const gpus = flops / (perGpu * secs);
  const rows = PHASES.map((p) => ({ name: p.name, hours: p.parts.reduce((t, [g, d]) => t + g * d * 24, 0) }));
  const total = rows.reduce((t, r) => t + r.hours, 0);
  rows.forEach((r) => { r.share = r.hours / total; });
  const main = rows[0].hours, side = total - main, abl = rows[1].hours + rows[2].hours;
  const pilotHours = PILOT.d / PILOT.tokPerSecGpu / 3600, pilotFlops = SIX * PILOT.n * PILOT.d;
  const price = [0, abl / total, side / total].map((sh) => {
    const c = POT * (1 - sh), n = nOpt(c), d = c / (SIX * n);
    return { share: sh, n, d, loss: loss(n, d) };
  });
  price.forEach((r) => { r.dLoss = r.loss - price[0].loss; r.nRatio = r.n / price[0].n; });
  const mainMine = MINE.gpuHours * rows[0].share, cMine = mainMine * 3600 * perGpu, nMine = Math.sqrt(cMine / (SIX * RATIO));
  const restartShare = CASE.restartAtTokens / CASE.d;
  return {
    flops, perGpu, secs, gpus, rows, total, main, side, abl, sideOverMain: side / main, ablShare: abl / total, sideShare: side / total,
    evalShare: 10000 / total,
    pilot: { hours: pilotHours, flops: pilotFlops, ofMainFlops: pilotFlops / flops, ofMainHours: pilotHours / main, hundred: PILOT.count * pilotHours, hundredOfMain: (PILOT.count * pilotHours) / main, hundredOfAbl: (PILOT.count * pilotHours) / abl, ratio: PILOT.d / PILOT.n },
    price, tokPerParam: CASE.d / CASE.n,
    restart: { share: restartShare, hours: restartShare * main },
    watch: watch(),
    mine: { pot: MINE.gpuHours, main: mainMine, side: MINE.gpuHours - mainMine, flops: cMine, n: nMine, d: RATIO * nMine },
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const sci = (x) => { const e = Math.floor(Math.log10(x)); return `${(x / Math.pow(10, e)).toFixed(2)}e${e}`; };
export const fmtCount = (n) => (n >= 1e12 ? `${+(n / 1e12).toFixed(1)} trillion` : n >= 1e9 ? `${+(n / 1e9).toFixed(1)} billion` : `${+(n / 1e6).toFixed(0)} million`);
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const f1 = (x) => x.toFixed(1);
export const f3 = (x) => x.toFixed(3);
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const gph = (x) => `${fmtInt(x)} GPU-hours`;

export const FORMULA = {
  gpus: 'GPUs = 6 × N × D ÷ (effective FLOPs per GPU per second × seconds)',
  six: 'training FLOPs ≈ 6 × N × D',
  reserve: 'reserve ≥ (share of the run lost) × main run + debugging',
};
const s0 = story();
export const EXPR = {
  flops: `6 × ${fmtCount(CASE.n)} × ${fmtCount(CASE.d)} = ${sci(s0.flops)} FLOPs`,
  eff: `${CASE.perGpu / 1e12} TFLOPs × ${CASE.mfu} = ${s0.perGpu / 1e12} TFLOPs`,
  gpus: `${sci(s0.flops)} ÷ (${s0.perGpu / 1e12} TFLOPs × ${CASE.weeks} weeks × ${fmtInt(CASE.secWeek)} s) = ${s0.gpus.toFixed(1)}`,
  pilot: `${fmtCount(PILOT.d)} tokens ÷ ${fmtInt(PILOT.tokPerSecGpu)} tokens/s per GPU ÷ 3,600 s = ${s0.pilot.hours.toFixed(1)} GPU-hours`,
  hours: '384 GPUs × 30 days × 24 hours',
};
export const CMD = { run: '~/.local/bin/python3.13 -I lessons/t7-planning-budget/t7-planning-budget.py' };

export const WORK = {
  lead: 'Use this when you must decide how a fixed pile of GPU time is split before a large training run starts.',
  rows: [
    { want: 'Know how many GPUs the main run needs.', do: 'Work out the training FLOPs from parameters and tokens, then divide by what one GPU really delivers over the weeks you can wait.', check: 'Use a measured fraction of peak from a similar run, name it, and state the model, hardware and engine it came from.' },
    { want: 'Price the pilots before you fund them.', do: 'Time one pilot recipe on your own cluster and multiply by the number of pilots you expect.', check: 'Compare the total with the main run in GPU-hours; if pilots cost more than a few percent, say what they buy.' },
    { want: 'Set the reserve.', do: 'Pick the latest point at which you would restart, and keep that share of the main run plus debugging time in hand.', check: 'A reserve smaller than one restart means one bug ends the project.' },
    { want: 'Decide when to stop a run.', do: 'Write the checks before launch: throughput against plan, loss against the forecast band, and downstream scores against a reference run.', check: 'Rehearse each check on a small run with a fault you plant yourself.' },
    { want: 'Choose the split.', do: 'Start from a proven recipe with a small pilot share, and raise it when the architecture or data is new.', check: 'Treat any published split as one case, not a rule.' },
  ],
};

export const DEEPER = [
  { title: 'The Smol Training Playbook', url: SOURCES.playbook.url, why: 'A real team shows its GPU-hours table, its sizing sum, its monitoring and the bug that forced a restart.' },
  { title: 'Hoffmann et al., Training Compute-Optimal Large Language Models', url: SOURCES.hoffmann.url, why: 'The source of the rule that compute is about six times parameters times tokens, and of the fitted loss surface used here to price a pilot.' },
];

export function quiz() {
  const s = story(), w = s.watch;
  return [
    { q: `A run must train a ${fmtCount(CASE.n)}-parameter model on ${fmtCount(CASE.d)} tokens in ${CASE.weeks} weeks at ${pct(CASE.mfu, 0)} of ${CASE.perGpu / 1e12} TFLOPs per GPU. How many GPUs?`,
      a: `${EXPR.gpus}, so about ${fmtInt(Math.ceil(s.gpus))}. The authors booked ${CASE.booked}, which leaves room for restarts. Our arithmetic on their inputs.` },
    { q: 'In the SmolLM3 table, which was bigger: all ablations and debugging, or the main run?',
      a: `The main run: ${gph(s.main)} against ${gph(s.side)} for ablations, the reset and debugging together, which is ${pct(s.sideOverMain, 0)} of it. The authors call that more than half of the main run.` },
    { q: 'Why can the price of a pilot be small and still not be worth skipping?',
      a: `One baseline pilot costs about ${s.pilot.hours.toFixed(0)} GPU-hours, ${pct(s.pilot.ofMainHours, 2)} of the main run, and a reset cost ${gph(s.rows[3].hours)}. The payout of a pilot is a bug found cheaply, which no formula gives in advance.` },
    { q: 'A bug leaves the loss on the forecast. Which signal can still catch it?',
      a: `A downstream score against a reference run. In our toy the silent bug never crosses the loss band (${w[3].stopLoss === null ? 'no stop' : 'stop'}) but the score rule stops the run at ${w[3].stopEval}% of the plan. The authors caught their real bug that way: "${say('notLoss')}"` },
    { q: `Why do the stop rules in our toy need ${WATCH.inARow} breaches in a row?`,
      a: `One checkpoint can be noise. The toy's noise is up to ${pct(WATCH.lossNoise)} on the loss, and a single breach is cheap to check again at the next checkpoint. The cost of waiting is ${WATCH.everyPct}% of the run per extra check.` },
  ];
}
