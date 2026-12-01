// Lesson 7.13, "Sizing a model you will serve": the single source of truth for every fact and number in the lesson.
// Facts: the saved files under sources/t7-sizing-model-you/ (README.txt says how each was made) and earlier saved files named there.
// tests/check-t7-sizing-model-you.mjs finds every quote below, word for word, in its saved file.
// Running example for Track 7: the Chinchilla run (70B parameters, 1.4T tokens, lesson 7.5): which smaller model reaches the same loss?
import { fmtInt } from '../chunking/math.js';
import { Q as Q75, FIT, MODELS, SIX, loss } from '../t7-chinchilla/math.js';
import { Q as Q79, ASSUME } from '../t7-flops-dollars/math.js';

export { fmtInt, SIX };
export const CHECKED = '1 Dec 2026';
const D = 't7-sizing-model-you/', SP = D + '2401.00448.txt';

// ---- quotes: [text, path under sources/] --------------------------------------------------------------------------------------------
export const Q = {
  flops: ['We use the standard approximation of FLOPs for transformer models with N parameters: 6N per training token and 2N per inference token', SP],
  goal: ['we are interested in minimizing the sum of our training and inference FLOPs under the constraint', SP],
  converse: ['Our objective is to fix pre-training loss and find', SP],
  coef: ['We use the coefficient values from the Chinchilla paper in our analysis here', SP],
  demand: ['our analysis is predicated on the assumption that LLM practitioners can estimate their inference demand prior to training', SP],
  sameDemand: ['we assume that conditioned on pre-training loss, inference demand is independent of model size and token count', SP],
  l2: ['Llama 2 7B was trained on 2 trillion tokens', SP],
  l3: ['Llama 3 8B was trained on 15 trillion tokens', SP],
  mfuInf: ['MFU can be as low as ~ 1% for inference', SP],
  smallBatch: ['inference hardware utilization can be much lower than training utilization, since small batch size computation can result in low Model FLOPs Utilization (MFU)', SP],
  mfuTr: ['but is typically 40-60% during training', SP],
  quant: ['inference operations can sometimes be cheaper than training FLOPs, since models can be quantized before inference time', SP],
  extra: ['a Chinchilla-70B model requires only 1.3% extra FLOPs compared to an equal-quality compute-optimal model, but costs 36% more than a cost-optimal model', SP],
  fifty: ['This difference is attributable to the 50 × lower MFU of each inference output token compared to training', SP],
  theirs: ['can reduce their total FLOPs by 28% by training a 13.6B model on 2.84 × the data', SP],
  models: ['we train 47 models ranging from 150M to 6B parameters, on various data budgets from 10 to 10,000 tokens per parameter', SP],
  plateau: ['loss does not plateau as we scale to 10,000 tokens per parameter for our 150M model', SP],
  tested: ['For models larger than 150M, we only test up to a maximum of 1,000 tokens per parameter', SP],
  overest: ['this formula overestimates the impact of additional training data as we move to the extreme ratio regime', SP],
  chinchilla: Q75.chinchilla, eqFit: Q75.eqFit, eqForm: Q75.eqForm, sixND: Q75.sixND,
  l3Mfu: Q79.l3Mfu,
  l2Table1: Q79.l2Table1,
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  sardana: { label: 'Sardana et al., Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws (arXiv 2401.00448, v3)', url: 'https://arxiv.org/abs/2401.00448' },
  hoffmann: { label: 'Hoffmann et al., Training Compute-Optimal Large Language Models (arXiv 2203.15556)', url: 'https://arxiv.org/abs/2203.15556' },
  llama2: { label: 'Touvron et al., Llama 2: Open Foundation and Fine-Tuned Chat Models (arXiv 2307.09288), Table 1', url: 'https://arxiv.org/abs/2307.09288' },
  llama3: { label: 'Llama Team, The Llama 3 Herd of Models (arXiv 2407.21783), training utilization', url: 'https://arxiv.org/abs/2407.21783' },
};

// ---- what the paper reports -------------------------------------------------------------------------------------------------------
export const INF = 2;                                           // FLOPs per served token per parameter (the paper's rule; training is SIX)
export const PAPER = { mfuInf: 1, trainLo: 40, trainHi: 60, extraFlops: 1.3, extraCost: 36, lower: 50, trials: 47, ratioMax: 10000, tested: 1000, small: '150M', smallM: 150, n0: 30e9, dinf: 1e13, n: 13.6e9, mult: 2.84, save: 28 };
export const REAL = [
  { name: 'Chinchilla 70B', n: MODELS.chinchilla.n, d: MODELS.chinchilla.d },
  { name: 'Llama 2 7B', n: 7e9, d: 2e12 },
  { name: 'Llama 3 8B', n: 8e9, d: 15e12 },
];
export const RATIO = 20;                                        // tokens per parameter, lesson 7.5's rule of thumb

// ---- our assumptions (labelled as ours in the lesson; not measurements, not quotes) -----------------------------------------------------
export const ASSUMED = { trainMfu: ASSUME.mid, serveMfu: [0.4, 0.1, 0.05], pick: 1, demands: [1e12, 1e13, 1e14], sized: [0, 1e13, 1e14], actual: [1e12, 1e14] };
// pick = index of the serving utilization used for the dollar column (0.1). Same price per GPU-hour for training and serving.
export const weight = (serveMfu) => ASSUMED.trainMfu / serveMfu;

// ---- the solver (our code, the paper's equation 3 on the paper's fitted surface) --------------------------------------------------------
export const TARGET = { n: MODELS.chinchilla.n, d: MODELS.chinchilla.d };
export const targetLoss = () => loss(TARGET.n, TARGET.d);
const nMin = (l) => Math.pow(FIT.A / (l - FIT.E), 1 / FIT.alpha);               // below this size no amount of data reaches loss l
export const dTrain = (n, l) => Math.pow(FIT.B / (l - FIT.E - FIT.A / Math.pow(n, FIT.alpha)), 1 / FIT.beta);
// total cost in training-FLOP equivalents: 6 N D + 2 N (demand x w); w = 1 is plain FLOPs
export const cost = (n, l, demand, w = 1) => SIX * n * dTrain(n, l) + INF * n * demand * w;
export const SEARCH = { hi: 1e13, steps: 120, pad: 1.0001 };
export function solve(l, demand) {
  let a = Math.log(nMin(l) * SEARCH.pad), b = Math.log(SEARCH.hi);
  const g = (Math.sqrt(5) - 1) / 2, f = (x) => cost(Math.exp(x), l, demand);
  for (let i = 0; i < SEARCH.steps; i++) {
    const c = b - g * (b - a), d = a + g * (b - a);
    if (f(c) < f(d)) b = d; else a = c;
  }
  return Math.exp((a + b) / 2);
}
export const breakEven = (dTr, mult = 1) => (SIX / INF) * dTr * mult;      // served tokens at which serving costs as much as training

function point(l, demand, w, base) {
  const n = solve(l, demand * w), d = dTrain(n, l);
  const total = cost(n, l, demand, w), baseTotal = base ? cost(base.n, l, demand, w) : total;
  return { demand, n, d, ratio: d / n, total, saving: 1 - total / baseTotal, dMult: base ? d / base.d : 1, nMult: base ? n / base.n : 1, beyond: d / n > PAPER.tested };
}
export function story() {
  const l = targetLoss(), base = point(l, 0, 1, null);
  const w = weight(ASSUMED.serveMfu[ASSUMED.pick]);
  const flops = ASSUMED.demands.map((x) => point(l, x, 1, base));
  const dollars = ASSUMED.demands.map((x) => point(l, x, w, base));
  const real = REAL.map((r) => ({ ...r, ratio: r.d / r.n, over: r.d / r.n / RATIO, even: breakEven(r.d), evenOfTrain: SIX / INF }));
  const evenMfu = ASSUMED.serveMfu.map((m) => ({ mfu: m, w: weight(m), tokens: breakEven(TARGET.d, m / ASSUMED.trainMfu) }));
  const opt = (x) => solve(l, x);
  const regret = ASSUMED.sized.map((sz) => ({ sized: sz, n: opt(sz), rows: ASSUMED.actual.map((a) => ({ actual: a, extra: cost(opt(sz), l, a) / cost(opt(a), l, a) - 1 })) }));
  const rk = (sz) => regret.find((r) => r.sized === sz);
  const ours = flops[1];
  return {
    l, base, w, flops, dollars, real, evenMfu, regret, serveShare: INF / SIX, trainTokens: TARGET.d, trainFlops: SIX * TARGET.n * TARGET.d,
    even: breakEven(TARGET.d), hurt: rk(ASSUMED.sized[0]).rows[1].extra, overSized: rk(ASSUMED.sized[2]).rows[0].extra,
    nMin: nMin(l), theirs: PAPER, ours, oursVsTheirs: { n: ours.n / PAPER.n, save: ours.saving },
    oneThird: 1 / (SIX / INF), tok20: RATIO * TARGET.n,
  };
}

// ---- formatting --------------------------------------------------------------------------------------------------------------------
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const f4 = (x) => x.toFixed(4);
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const bn = (n, d = 2) => `${(n / 1e9).toFixed(d)}B`;
export const tn = (n, d = 2) => `${(n / 1e12).toFixed(d)}T`;
export const sci = (n) => n.toExponential(2);
export const FORMULA = {
  train: 'training FLOPs = 6 × N × D', serve: 'serving FLOPs = 2 × N × (tokens served)', even: 'tokens served = 3 × tokens trained',
  goal: 'least 6 × N × D + 2 × N × served, at one fixed loss', loss: 'L(N, D) = E + A ÷ N^0.34 + B ÷ D^0.28', dollars: 'weight = training utilization ÷ serving utilization',
};
export const EXPR = {
  even: `${SIX} ÷ ${INF} = ${SIX / INF}`,
  evenChin: `${SIX / INF} × ${tn(TARGET.d, 1)} = ${tn(breakEven(TARGET.d), 1)}`,
  wExample: `${ASSUMED.trainMfu} ÷ ${ASSUMED.serveMfu[ASSUMED.pick]} = ${weight(ASSUMED.serveMfu[ASSUMED.pick])}`,
};

// ---- lines the Python cell prints (the test checks them) ---------------------------------------------------------------------------------
export function lines() {
  const s = story(), out = [];
  out.push(`break-even served tokens (3 x training tokens): ${s.real.map((r) => `${r.name} ${sci(r.even)}`).join('; ')}`);
  out.push(`target loss ${s.l.toFixed(4)}; train-only optimum ${bn(s.base.n)} parameters on ${tn(s.base.d)} tokens (${s.base.ratio.toFixed(0)} tokens per parameter)`);
  for (const r of s.flops) out.push(`served ${tn(r.demand, 0)} tokens: ${bn(r.n)} parameters on ${tn(r.d)} tokens (${r.ratio.toFixed(0)} per parameter), ${(r.saving * 100).toFixed(1)}% fewer FLOPs than the train-only optimum`);
  for (const r of s.dollars) out.push(`weight ${s.w}, served ${tn(r.demand, 0)} tokens: ${bn(r.n)} parameters on ${tn(r.d)} tokens (${r.ratio.toFixed(0)} per parameter), ${(r.saving * 100).toFixed(1)}% less cost than the train-only optimum`);
  for (const e of s.evenMfu) out.push(`serving utilization ${e.mfu.toFixed(2)}: dollar break-even at ${tn(e.tokens)} served tokens`);
  for (const g of s.regret) for (const r of g.rows) out.push(`sized for ${tn(g.sized, 0)}, demand ${tn(r.actual, 0)}: ${(r.extra * 100).toFixed(1)}% more FLOPs than the best size`);
  return out;
}

// ---- boxes (no digits at all, except names) ----------------------------------------------------------------------------------------
export const WORK = {
  lead: 'Use this when you must pick a model size and a token count for a model that many people will use.',
  rows: [
    { want: 'Know whether serving will matter at all.', do: 'Estimate the tokens you will serve over the model\'s life and compare them with three times the tokens you train on.', check: 'Below that line training is the bigger bill in FLOPs; above it serving is. Redo the line with your own serving utilization for dollars.' },
    { want: 'Price serving honestly.', do: 'Measure the utilization of your own serving setup (batch, engine, hardware) and divide your training utilization by it.', check: 'Use the result as the weight on served tokens. Do not borrow a utilization from a different setup.' },
    { want: 'Choose a size and a data budget.', do: 'Fix the loss you need, then search over model sizes for the least total cost with the weighted demand. Use the fitted loss formula your own pilot runs gave you.', check: 'Plot total cost against model size: if the bottom is wide and flat, a wrong demand guess costs little.' },
    { want: 'Avoid leaving the tested range.', do: 'Compare the tokens-per-parameter your plan needs with the range the papers tested.', check: 'If it is above the tested range, run a small pilot at that ratio before you trust the fit.' },
  ],
};
export const DEEPER = [
  { title: 'Beyond Chinchilla-Optimal', url: SOURCES.sardana.url, why: 'The paper behind this lesson: the objective, the utilization-weighted cost, and the trial runs at extreme token counts.' },
  { title: 'Chinchilla', url: SOURCES.hoffmann.url, why: 'The fitted loss formula and the rule of thumb this lesson starts from.' },
  { title: 'Llama 2', url: SOURCES.llama2.url, why: 'A real model trained far past the rule of thumb: the token counts in its first table.' },
  { title: 'The Llama 3 Herd of Models', url: SOURCES.llama3.url, why: 'Training utilization at large scale, the number to divide by your own serving utilization.' },
];
export function quiz() {
  const s = story();
  return [
    { q: 'A trained token costs six FLOPs per parameter and a served token two. After how many served tokens does serving cost as much as training?',
      a: `${EXPR.even}: after three times the training tokens, in FLOPs. For the ${tn(TARGET.d, 1)}-token Chinchilla run that is ${tn(s.even, 1)}. Our arithmetic.` },
    { q: 'Why does serving pass training sooner in dollars than in FLOPs?',
      a: `A served token often runs at a lower utilization than a trained one: the paper says as low as about ${PAPER.mfuInf}% for inference against ${PAPER.trainLo}-${PAPER.trainHi}% in training. At our assumed ${ASSUMED.serveMfu[ASSUMED.pick]} against ${ASSUMED.trainMfu}, each served FLOP costs ${s.w} times a trained one, so the break-even drops to ${tn(s.evenMfu[ASSUMED.pick].tokens)} tokens.` },
    { q: 'Fix the loss of Chinchilla 70B. What happens to the cheapest model as the served tokens grow?',
      a: `It gets smaller and is trained on more tokens. On the paper's fitted surface (our solver): ${bn(s.base.n)} on ${tn(s.base.d)} with no serving, ${bn(s.flops[0].n)} on ${tn(s.flops[0].d)} at ${tn(s.flops[0].demand, 0)} served, ${bn(s.flops[2].n)} on ${tn(s.flops[2].d)} at ${tn(s.flops[2].demand, 0)} served.` },
    { q: 'You size for the demand you expect and the real demand is different. How bad is it?',
      a: `Less bad than you might fear near the target, worse far from it. Sized for ${tn(ASSUMED.sized[1], 0)}, a demand of ${tn(ASSUMED.actual[1], 0)} costs ${pct(s.regret[1].rows[1].extra)} more FLOPs than the best size, and ${tn(ASSUMED.actual[0], 0)} costs ${pct(s.regret[1].rows[0].extra)} more. A model sized for no serving at all and then served ${tn(ASSUMED.actual[1], 0)} tokens costs ${pct(s.hurt)} more. Our arithmetic.` },
    { q: 'How far past the rule of thumb has anyone checked that quality keeps improving?',
      a: `The paper trained ${PAPER.trials} models and saw no plateau up to ${fmtInt(PAPER.ratioMax)} tokens per parameter for its ${PAPER.small} model; larger models were tested only up to ${fmtInt(PAPER.tested)}. Beyond that the fit is an extrapolation, and the paper warns it overstates the gain from extra data there.` },
  ];
}
