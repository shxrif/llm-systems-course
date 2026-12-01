// Lesson 10.1, "Should you train this at all?": the single source of truth for every fact and number.
// Facts: the saved files under sources/ named in sources/t10-should-you-train/README.txt.
// tests/check-t10-should-you-train.mjs finds every quote below, word for word, in its saved file.
// Running example for Track 10: one made-up job (sort support tickets correctly; bar = 0.85 right), with Qwen3-8B as the open model.
import { fmtInt } from '../chunking/math.js';
import { PEAK, ASSUME, params, sixN, Q as Q310 } from '../t3-mfu/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
const PB = 't2-choosing-evals-you/smol-training-playbook.txt', EM = 't2-choosing-evals-you/arxiv-2411.00640.txt', QP = 't2-mid-training/arxiv-2505.09388.txt';

// ---- quotes: [text, path under sources/] ----------------------------------------------------------------------------------
export const Q = {
  gpus: ['We have 100 H100s for three months. Let’s train a model!', PB],
  nobody: ['sits unused because nobody ever asked why.', PB],
  shouldWe: ['Should we even be training this model?', PB],
  waste: ['Without clear answers, you may waste months of compute and engineering time building something the world already has, or worse, something nobody needs.', PB],
  firstFind: ['you should essentially first find out if there’s an existing model that you can either prompt or fine-tune to do the job', PB],
  reasons: ['There are basically three common areas where custom pretraining can make sense: you want to do novel research, you have very specific needs for your production use case, or you want to fill a gap in the open model ecosystem.', PB],
  domain: ['when your data or tasks involve highly specialized vocabulary or structure that existing models can’t handle well', PB],
  deploy: ['when you need a model tailored to your hardware, latency, or privacy requirements', PB],
  govern: ['You need complete control over training data, model behavior, and update cycles because you’re in a regulated industry or high-stakes application.', PB],
  test: ['Spend a few days building on top of Qwen3, Gemma 3, or another current state-of-the-art (SOTA) model. Can you reach your performance goals through prompting, tool use, or post-training? If not, it’s probably time to train your own.', PB],
  ftCheaper: ['Fine-tuning your model for 1T tokens is more economical than starting from scratch to train for 10T+ tokens.', PB],
  midTraining: ['At this point, LLM trainers start to miraculously call it mid-training instead of post-training.', PB],
  evalsFirst: ['The very first step in post-training—just like in pretraining—is to decide on the right set of evals.', PB],
  worksWell: ['aiming for a model that “works well” is a better goal than chasing abstract benchmarks', PB],
  qwenTokens: ['All Qwen3 models are trained on a large and diverse dataset consisting of 119 languages and dialects, with a total of 36 trillion tokens.', QP],
  immense: ['Even if the post-training budget needed to meet your requirements is immense, it might still be cheaper than starting from scratch.', PB],
  h100Bf16: Q310.h100Bf16, h100Star: Q310.h100Star, l3Mfu: Q310.l3Mfu,
  seBern: ['\\mathrm{SE}_{\\rm Bernoulli}=\\sqrt{\\bar{s}(1-\\bar{s})/n}', EM],
  ci95: ['A 95% confidence interval may be computed from such a table as', EM],
  diffSe: ['\\mathrm{SE}_{A-B}=\\sqrt{\\mathrm{SE}_{A}^{2}+\\mathrm{SE}_{B}^{2}}', EM],
  reportN: ['including the number of questions in each eval, and the standard error of each estimate in parentheses', EM],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  playbook: { label: 'Hugging Face, The Smol Training Playbook (sections "Training Compass: Why, What, How", "Superpower: Speed and Data" and "First Things First: Evals Before Everything Else")', url: 'https://huggingfacetb-smol-training-playbook.hf.space/' },
  miller: { label: 'Miller, Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations (arXiv 2411.00640)', url: 'https://arxiv.org/abs/2411.00640' },
  qwen3: { label: 'Qwen Team, Qwen3 Technical Report (arXiv 2505.09388)', url: 'https://arxiv.org/abs/2505.09388' },
  llama3: { label: 'Llama Team, The Llama 3 Herd of Models (arXiv 2407.21783), Table 4 on model FLOPs utilization', url: 'https://arxiv.org/abs/2407.21783' },
  h100: { label: 'NVIDIA H100 Tensor Core GPU page (H100 SXM column, footnote "with sparsity")', url: 'https://www.nvidia.com/en-us/data-center/h100/' },
  qwenConfig: { label: 'Qwen3-8B config.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
};

// ---- our picks and assumptions (not measurements) --------------------------------------------------------------------------
export const PLAY = { gpus: 100, days: 90 };                    // the playbook's sketch; "three months" taken as ninety days (our assumption)
export const QTOK = 36e12;                                      // Qwen3 paper: tokens every Qwen3 model was trained on
export const FT = { tokens: 1e9, util: ASSUME.careful };       // our pick for a fine-tune; utilisation inside Llama 3's reported 38-43 percent
export const BAR = { bar: 0.85, base: 0.78 };                   // our made-up job: success bar and what the prompted open model scored
export const EV = { p: 0.80, n: 100, z: 1.96, conf: 0.95, half2: 0.02, runs: 2000, seed: 7, gapQ: 5, bigN: 0 };   // bigN is filled below
export const RNG = { mul: 48271, mod: 2147483647 };             // Park-Miller, the same in the Python cell
export const DAY_S = 86400, MONTH_D = 30;

export const se = (p, n) => Math.sqrt((p * (1 - p)) / n);
export const half = (p, n) => EV.z * se(p, n);
export const nFor = (p, h) => Math.ceil((EV.z * EV.z * p * (1 - p)) / (h * h));
EV.bigN = nFor(EV.p, EV.half2);

// Two models that are exactly as good (each answers a question right with chance p), scored on n questions each.
let simMemo = null;
export function sim() {
  if (simMemo) return simMemo;
  let x = EV.seed;
  const draw = () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod < EV.p ? 1 : 0; };
  let better = 0, either = 0, widest = 0;
  for (let r = 0; r < EV.runs; r++) {
    let a = 0, b = 0;
    for (let i = 0; i < EV.n; i++) a += draw();
    for (let i = 0; i < EV.n; i++) b += draw();
    const d = a - b;
    if (d >= EV.gapQ) better++;
    if (Math.abs(d) >= EV.gapQ) either++;
    widest = Math.max(widest, Math.abs(d));
  }
  return (simMemo = { better, either, widest });
}

// Where does the bar sit against the interval around a measured score?
export function verdict(p, n, bar = BAR.bar) {
  const h = half(p, n), lo = p - h, hi = p + h;
  return { p, n, se: se(p, n), half: h, lo, hi, say: hi < bar ? 'below' : lo > bar ? 'above' : 'unclear' };
}

export function story() {
  const prm = params(), N = prm.mm, F = sixN(N), peak = PEAK.h100;
  const rate = PLAY.gpus * peak * FT.util, budgetS = PLAY.days * DAY_S, budgetTok = (rate * budgetS) / F;
  const scratchS = (F * QTOK) / rate, scratchDays = scratchS / DAY_S;
  const ftFlops = F * FT.tokens, ftMin = ftFlops / rate / 60;
  const v1 = verdict(BAR.base, EV.n), v2 = verdict(BAR.base, EV.bigN);
  const sm = sim();
  return {
    N, F, peakT: peak / 1e12, rate, rateT: rate / 1e12, budgetTok, budgetShare: budgetTok / QTOK,
    scratch: { flops: F * QTOK, days: scratchDays, months: scratchDays / MONTH_D, ratio: scratchDays / PLAY.days },
    ft: { flops: ftFlops, min: ftMin, ratio: QTOK / FT.tokens, share: FT.tokens / QTOK },
    ev: { se: se(EV.p, EV.n), half: half(EV.p, EV.n), halfPts: half(EV.p, EV.n) * 100, nFor2: EV.bigN, bigHalfPts: half(EV.p, EV.bigN) * 100, diffSe: Math.sqrt(2) * se(EV.p, EV.n), gapPts: (EV.gapQ / EV.n) * 100 },
    sim: { ...sm, betterShare: sm.better / EV.runs, eitherShare: sm.either / EV.runs },
    v1, v2,
  };
}

// The lines the Python cell prints (the test compares them with its output).
export function lines() {
  const s = story(), f1 = (x) => x.toFixed(1), f2 = (x) => x.toFixed(2);
  return [
    `weights multiplied per token: ${fmtInt(s.N)}; FLOPs per token (6 x N): ${fmtInt(s.F)}`,
    `${PLAY.gpus} GPUs at ${(FT.util * 100).toFixed(0)}% of ${f1(s.peakT)} TFLOP/s = ${f1(s.rateT)} TFLOP/s; ${PLAY.days} days cover ${f2(s.budgetTok / 1e12)} trillion tokens`,
    `from scratch on ${fmtInt(QTOK)} tokens: ${s.scratch.days.toFixed(0)} days, ${f1(s.scratch.ratio)}x the budget`,
    `fine-tune on ${fmtInt(FT.tokens)} tokens: ${f1(s.ft.min)} minutes`,
    `n=${EV.n}, p=${f2(EV.p)}: standard error ${(s.ev.se * 100).toFixed(1)} points, 95% half-width ${f1(s.ev.halfPts)} points`,
    `questions for a half-width of ${(EV.half2 * 100).toFixed(0)} points: ${fmtInt(s.ev.nFor2)}`,
    `identical models, ${fmtInt(EV.runs)} pairs, ${EV.n} questions each: ${EV.gapQ} or more ahead ${fmtInt(s.sim.better)} times, either way ${fmtInt(s.sim.either)} times, widest gap ${s.sim.widest}`,
    ...[s.v1, s.v2].map((v) => `score ${f2(v.p)} on ${fmtInt(v.n)} questions: 95% interval ${f2(v.lo)} to ${f2(v.hi)}, bar ${f2(BAR.bar)}: ${v.say}`),
  ];
}

// ---- formatting ------------------------------------------------------------------------------------------------------------
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const trillion = (x) => `${Number.isInteger(x / 1e12) ? x / 1e12 : (x / 1e12).toFixed(2)} trillion`;
export const pts = (x) => `${(x * 100).toFixed(1)} points`;

export const FORMULA = {
  flops: '6 × N × D',
  se: 'standard error = √(score × (1 − score) ÷ questions)',
  ci: 'score ± 1.96 × standard error',
  need: 'questions = 1.96² × score × (1 − score) ÷ half-width²',
  diff: 'standard error of a gap = √(error A² + error B²)',
};
export const EXPR = {
  rate: `${PLAY.gpus} GPUs × ${f1(PEAK.h100 / 1e12)} TFLOP/s × ${pct(FT.util)}`,
  need: `1.96² × ${f2(EV.p)} × ${f2(1 - EV.p)} ÷ ${f2(EV.half2)}²`,
};
export const CMD = { bar: `${f2(BAR.bar)} right`, name: 'Qwen3-8B' };

// ---- "Use it at work" and "Go deeper": no digits in this text (tests/check-boxes.mjs and our own test fail on them) -----------------------------
export const WORK = {
  lead: 'Use this when someone proposes to train or fine-tune a model, and before any GPU time is booked.',
  rows: [
    { want: 'Say why the model is needed.', do: 'Write one sentence: what the model must do, for whom, and which limit (data, speed, cost, rules) rules out the models that already exist.', check: 'If the sentence names no limit, the first step is to try an existing model.' },
    { want: 'Test an existing model first.', do: 'Spend a few days with a current open model: prompts, tools, then post-training on a small set of your own examples.', check: 'Score every attempt on the same fixed questions and keep the table, including the attempts that failed.' },
    { want: 'Fix the bar before the first run.', do: 'Write the target score, the question set and who wrote the answers, and save them before any model is scored.', check: 'Nobody changes the bar after seeing a result without writing down why.' },
    { want: 'Size the question set.', do: 'Pick the width of the interval you can live with, then compute the number of questions it needs from the expected score.', check: 'Report each score with its number of questions and its standard error, and say whether the bar sits inside the interval.' },
    { want: 'Price the next rung before you climb it.', do: 'Count training FLOPs as six times the weights times the tokens, divide by the rate your GPUs reach, and add the people time for data and evaluation.', check: 'Compare the price of a fine-tune with the price of the gap you are closing, not with the price of a model from scratch.' },
  ],
};

export const DEEPER = [
  { title: 'The Smol Training Playbook, training compass', url: SOURCES.playbook.url, why: 'A team that has trained real models asks why and what before how, and lists when a custom model is worth it.' },
  { title: 'Adding Error Bars to Evals', url: SOURCES.miller.url, why: 'How to put a standard error and an interval on a benchmark score, how to compare two models fairly, and how to size a question set.' },
  { title: 'The Qwen3 Technical Report', url: SOURCES.qwen3.url, why: 'What a modern open model family was trained on, and in which stages, which is the bar a from-scratch project would have to match.' },
  { title: 'The Llama 3 paper, training section', url: SOURCES.llama3.url, why: 'A real large run with its hardware, its utilisation and its failures, to set against a paper estimate.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'A team has a hundred GPUs free for three months. Is that a reason to train a model?',
      a: `No. The playbook asks why before how, and its first test is a few days of work on an existing open model: prompts, tools, post-training. If that reaches the goal, nothing needs training. Free hardware is a means, not a goal.` },
    { q: `Why can ${PLAY.gpus} H100 cards not repeat Qwen3-8B's pre-training in ${PLAY.days} days?`,
      a: `Our arithmetic: ${FORMULA.flops} with N = ${fmtInt(s.N)} and D = ${trillion(QTOK)} tokens, at ${pct(FT.util)} of the card's dense peak, takes about ${s.scratch.days.toFixed(0)} days, ${times(s.scratch.ratio)} the budget. The budget covers ${trillion(s.budgetTok)} tokens, ${pct(s.budgetShare)} of the run.` },
    { q: 'Two models are exactly equally good and take the same questions. Can one still look clearly better?',
      a: `Yes. In our seeded toy (${fmtInt(EV.runs)} pairs, ${EV.n} questions each, same true score), one model finished ${EV.gapQ} questions or more ahead in ${fmtInt(s.sim.better)} pairs, and one of the two was ahead by that much in ${fmtInt(s.sim.either)}. The widest gap was ${s.sim.widest} questions.` },
    { q: `How many questions do you need to know a score near ${f2(EV.p)} to within ${pts(EV.half2)} either way?`,
      a: `${EXPR.need} = ${fmtInt(s.ev.nFor2)} (our arithmetic: Miller's interval, solved for the number of questions). With ${EV.n} questions the half-width is ${f1(s.ev.halfPts)} points.` },
    { q: `A prompted open model scores ${f2(BAR.base)} on ${EV.n} questions and the bar is ${f2(BAR.bar)}. Can you decide to train?`,
      a: `Not yet: the interval runs from ${f2(s.v1.lo)} to ${f2(s.v1.hi)} and the bar sits inside it. On ${fmtInt(EV.bigN)} questions the same score gives ${f2(s.v2.lo)} to ${f2(s.v2.hi)}, entirely below the bar, and the case for the next rung becomes real. This is our reading of the rule, not a published one.` },
  ];
}
