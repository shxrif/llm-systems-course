// Lesson 10.11, "Cheap model first": the single source of truth for every fact and number.
// Facts: the saved files under sources/t10-cheap-model-first/ (README.txt says how each was saved).
// tests/check-t10-cheap-model-first.mjs finds every quote below, word for word, in its saved file.
// Step times are FLOORS by our model (lessons 5.12 and 5.25): the fewest milliseconds a step can take on one H100.
import { fmtInt, M, G, DRAFT, CHAT, CTX, bigStep, draftFloor, VERSION } from '../specdec/math.js';
import { SOURCES as SC } from '../chunking/math.js';

export { fmtInt, VERSION };
export const CHECKED = '1 Dec 2026';
export const BIG = 'Qwen3-8B', SMALL = DRAFT.name;

// ---- the cost side: one chat alone on the H100, decode only (our arithmetic on lessons 5.12 and 5.25) -------------------
// Cost is GPU time at the floor. The prompt is not counted: an escalated query would read it a second time.
export function costs() {
  const big = bigStep(1).s, small = draftFloor(CTX).s, reply = CHAT.answer;
  return { big, small, ratio: big / small, breakEven: 1 - small / big, reply, bigReply: reply * big, smallReply: reply * small,
    escalatedReply: reply * (big + small), extra: reply * small, extraShare: small / big };
}

// ---- the toy workload: every number below is OUR ASSUMPTION, not a measurement of any model ---------------------------------
export const RNG = { mul: 48271, mod: 2147483647 };   // Park–Miller, the same in the Python cell
export const TOY = {
  n: 20000, seed: 7,
  hard: 0.30,                                         // share of queries that are hard
  smallOk: { easy: 0.95, hard: 0.35 },                // chance the small model answers correctly
  bigOk: { easy: 0.97, hard: 0.80 },                  // chance the big model answers correctly
  routerFlag: { easy: 0.10, hard: 0.80 },             // chance a router sends the query to the big model
  levels: 10,                                         // the small model's confidence score is a whole number 0 to 9
  threshold: 7,                                       // accept the small answer when its score is at least this
  thresholds: [3, 5, 7, 9],
  confidentShares: [0, 0.25, 0.5, 0.75, 1],           // share of WRONG small answers that get a score as high as a right one's
};
let simMemo = {};
export function sim(confident, threshold) {
  const key = `${confident}/${threshold}`;
  if (simMemo[key]) return simMemo[key];
  let x = TOY.seed;
  const rnd = () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod; };
  const r = { n: TOY.n, confident, threshold, escalated: 0, keptRight: 0, keptWrong: 0, right: 0, bigRight: 0, smallRight: 0, flagged: 0, routerRight: 0, hardN: 0 };
  for (let i = 0; i < TOY.n; i++) {
    const k = rnd() < TOY.hard ? 'hard' : 'easy';
    const sOk = rnd() < TOY.smallOk[k], bOk = rnd() < TOY.bigOk[k], looksSure = rnd() < confident, u = rnd(), flag = rnd() < TOY.routerFlag[k];
    const score = (sOk || looksSure) ? Math.floor(TOY.levels * Math.sqrt(u)) : Math.floor(TOY.levels * u * u);
    if (k === 'hard') r.hardN++;
    r.bigRight += bOk; r.smallRight += sOk;
    if (score >= threshold) { if (sOk) r.keptRight++; else r.keptWrong++; r.right += sOk; } else { r.escalated++; r.right += bOk; }
    if (flag) { r.flagged++; r.routerRight += bOk; } else r.routerRight += sOk;
  }
  const c = costs(), n = TOY.n;
  r.escRate = r.escalated / n; r.accuracy = r.right / n; r.kept = r.keptRight + r.keptWrong; r.keptWrongShare = r.keptWrong / r.kept;
  r.relCost = (c.small * n + c.big * r.escalated) / (c.big * n); r.saved = 1 - r.relCost;
  r.bigAcc = r.bigRight / n; r.smallAcc = r.smallRight / n; r.lost = r.bigAcc - r.accuracy;
  r.router = { rate: r.flagged / n, accuracy: r.routerRight / n, relCost: (c.big * r.flagged + c.small * (n - r.flagged)) / (c.big * n) };
  return (simMemo[key] = r);
}

// ---- what the papers report (each checked by a quote below) ---------------------------------------------------------------------
export const PRICE_10M_INPUT = { gptj: 0.2, gpt4: 30 };                       // FrugalGPT Table 1, USD, March 2023
export const API_PER_M = { gpt4: 24.7, mixtral: 0.24 };                       // RouteLLM, USD per million tokens, their estimate
export const ROUTELLM_T6 = [                                                    // Table 6: cost saving of the best router over GPT-4, and the quality kept
  { name: 'MT Bench', cpt50: 3.66, quality: 0.95, cpt80: 2.49 },
  { name: 'MMLU', cpt50: 1.41, quality: 0.92, cpt80: 1.14 },
  { name: 'GSM8K', cpt50: 1.49, quality: 0.87, cpt80: 1.27 },
];
export const ROUTELLM_BERT = { cpt50: 78.09, cpt80: 87.64, apgr: 0.391, change: -21.8, worse: 21.8, randomCpt50: 49.03 };   // Table 1: a router worse than random
export const FRUGAL = { upTo: 98, accuracyUp: 4 };

export function story() {
  const c = costs(), base = sim(0, TOY.threshold);
  return {
    c, base, bigAcc: base.bigAcc, smallAcc: base.smallAcc,
    sweep: TOY.thresholds.map((t) => sim(0, t)),
    drift: TOY.confidentShares.map((f) => sim(f, TOY.threshold)),
    sure: sim(1, TOY.threshold),
    router: base.router,
    apiRatio: API_PER_M.gpt4 / API_PER_M.mixtral,
    priceRatio: PRICE_10M_INPUT.gpt4 / PRICE_10M_INPUT.gptj,
    hardShare: TOY.hard,
  };
}

// ---- formatting --------------------------------------------------------------------------------------------------------------------
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const fmtS = (s, d = 2) => `${s.toFixed(d)} s`;
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const usd = (x) => `$${x}`;
export const FORMULA = {
  cost: 'cost per query = small + escalated share × big',
  breakEven: 'escalated share < 1 − small ÷ big',
  confidence: 'accept the small answer when its score ≥ threshold',
};
export const EXPR = {
  reply: `${CHAT.answer} tokens × (big step + small step)`,
};

// ---- quotes: [text, file under sources/] ----
const D = 't10-cheap-model-first/';
const FG = D + '2305.05176.txt', RL = D + '2406.18665.txt', GUO = D + '1706.04599.txt', KAD = D + '2207.05221.txt', GUP = D + '2404.10136.txt';
export const Q = {
  frugalPrice: ["to process 10M input tokens, GPT-J from Textsynth costs only $0.2, but OpenAI's GPT-4 needs $30.", FG],
  frugalAbs: ['FrugalGPT can match the performance of the best individual LLM (e.g. GPT-4) with up to 98% cost reduction or improve the accuracy over GPT-4 by 4% with the same cost.', FG],
  frugalMistake: ['Sometimes GPT-4 makes a mistake, but FrugalGPT learns to use the correct answers by J-1 and GPT-J.', FG],
  frugalLabels: ['To train the LLM cascade strategy in FrugalGPT, we need some labeled examples. And in order for the cascade to work well, the training examples should be from the same or similar distribution as the test examples.', FG],
  frugalUnsure: ['FrugalGPT is unsure if the first LLMs are correct, resulting in the need to query all LLMs in the chain.', FG],
  routePrice: ['We estimate the average cost of using GPT-4 and Mixtral 8x7B to be $24.7 per million tokens and $0.24 per million tokens respectively', RL],
  routeAbs: ['our approach can reduce costs by over 2 times without sacrificing response quality.', RL],
  routeT6: ['MT Bench 3.66 (95% GPT-4 quality) 2.49 MMLU 1.41 (92% GPT-4 quality) 1.14 GSM8K 1.49 (87% GPT-4 quality) 1.27', RL],
  routeHow: ['we calculate the inverse of the ratio of GPT-4 calls made by our top-performing router relative to the random baseline because the cost of GPT-4 is the dominant factor in our analysis.', RL],
  routeBert: ['BERT 78.09% 87.64% 0.391 (-21.8%)', RL],
  routeMmlu: ['all routers perform poorly at the level of the random router when trained only on Arena dataset, which we attribute to most MMLU questions being out-of-distribution', RL],
  routeClose: ['our BERT and causal LLM classifiers perform close to random when trained on the Arena dataset', RL],
  routeOverhead: ['As compared to the cost of LLM generation, the cost of deploying a router is small', RL],
  guoPoor: ['We discover that modern neural networks, unlike those from a decade ago, are poorly calibrated.', GUO],
  guoDef: ['the problem of predicting probability estimates representative of the true correctness likelihood', GUO],
  kadWell: ['larger models are well-calibrated on diverse multiple choice and true/false questions when they are provided in the right format.', KAD],
  kadNew: ['Models perform well at predicting P(IK) and partially generalize across tasks, though they struggle with calibration of P(IK) on new tasks.', KAD],
  guptaClass: ['with deferral based on predicted class uncertainty favored theoretically and practically', GUP],
  routeRandom: ['Random (95% CI) 49.03( \\pm 4)%', RL],
  guptaIdea: ['a small model is invoked for most “easy” instances, while a few “hard” instances are deferred to the large model.', GUP],
  guptaLength: ['this suffers from a length bias issue: one tends to defer longer predictions, regardless of quality.', GUP],
  guptaOver: ['simply normalizing the probability by sequence length tends to over-correct this bias, and defer shorter predictions.', GUP],
  specExact: ['an algorithm to sample from autoregressive models faster without any changes to the outputs', 'specdec/leviathan-2211.17192v2.txt'],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  frugal: { label: 'Chen, Zaharia and Zou, FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance (arXiv 2305.05176)', url: 'https://arxiv.org/abs/2305.05176' },
  routellm: { label: 'Ong et al., RouteLLM: Learning to Route LLMs with Preference Data (arXiv 2406.18665, v4)', url: 'https://arxiv.org/abs/2406.18665' },
  guo: { label: 'Guo et al., On Calibration of Modern Neural Networks (arXiv 1706.04599)', url: 'https://arxiv.org/abs/1706.04599' },
  kadavath: { label: 'Kadavath et al., Language Models (Mostly) Know What They Know (arXiv 2207.05221)', url: 'https://arxiv.org/abs/2207.05221' },
  gupta: { label: 'Gupta et al., Language Model Cascades: Token-level uncertainty and beyond (arXiv 2404.10136)', url: 'https://arxiv.org/abs/2404.10136' },
  leviathan: { label: 'Leviathan, Kalman and Matias, Fast Inference from Transformers via Speculative Decoding (arXiv 2211.17192)', url: 'https://arxiv.org/abs/2211.17192' },
  qwen3Config: SC.qwen3Config,
  qwen3SmallConfig: { label: 'Qwen3-0.6B config.json (the small model)', url: 'https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json' },
};

export const WORK = {
  lead: 'Use this when you can send a request to a cheap model first and want to know what it saves and what it risks.',
  rows: [
    { want: 'Know the upper limit of the saving before you build anything.', do: 'Measure the cost of one reply on the small and the big model on your own hardware, then compute the break-even escalated share.', check: 'If the small model costs most of what the big one does, no threshold can save much.' },
    { want: 'Pick a threshold you can defend.', do: 'Label a sample of real queries, run the small model on all of them, and plot accuracy against the share you escalate.', check: 'Keep the sample from the same traffic you will serve, as the FrugalGPT authors warn, and re-check it with fresh traffic.' },
    { want: 'Find answers that are wrong and sure.', do: 'Send a small random sample of accepted answers to the big model or a judge and count the disagreements.', check: 'A falling escalation rate with a rising disagreement count means the score has stopped telling right from wrong.' },
    { want: 'Compare a cascade with a router.', do: 'Run both on the same labeled sample and compare accuracy and GPU time per query, including the second reply on escalated queries.', check: 'A router trained on data unlike your traffic can do worse than random, so test it against a random split.' },
    { want: 'Keep tail latency honest.', do: 'Time escalated queries separately from accepted ones.', check: 'An escalated query waits for both models, so its latency is the sum, not the big model alone.' },
  ],
};

export const DEEPER = [
  { title: 'FrugalGPT', url: SOURCES.frugal.url, why: 'The paper that named the cascade: a learned scorer decides after each model whether to stop, with real prices and its own limits.' },
  { title: 'RouteLLM', url: SOURCES.routellm.url, why: 'Routers that choose before any answer exists, trained on human preference data, with cost saved per benchmark and a router worse than random.' },
  { title: 'Language model cascades: token-level uncertainty', url: SOURCES.gupta.url, why: 'Why the obvious score, the probability of the whole answer, favours the wrong length, and what to use instead.' },
  { title: 'On calibration of modern neural networks', url: SOURCES.guo.url, why: 'What it means for a confidence to be honest, how to measure it, and why bigger networks were worse at it.' },
];

export function quiz() {
  const s = story(), c = s.c;
  return [
    { q: `The small model costs ${fmtMs(c.small)} per token and the big one ${fmtMs(c.big)} on our floors. How much of the traffic can you escalate before the cascade costs more than the big model alone?`,
      a: `Up to ${pct(c.breakEven)} of it. The small model runs on every query, so the cost is the small step plus the escalated share times the big step. That equals the big step when the share reaches one minus the small step over the big step, ${pct(c.breakEven)}. Our arithmetic on floors; real servers differ.` },
    { q: 'Escalation fell and the bill fell, yet users complain. What happened?',
      a: `The score may have stopped separating right from wrong. In our toy, raising the share of wrong answers that look sure from ${pct(s.drift[0].confident, 0)} to ${pct(s.sure.confident, 0)} cut escalation from ${pct(s.drift[0].escRate)} to ${pct(s.sure.escRate)} and accuracy from ${pct(s.drift[0].accuracy)} to ${pct(s.sure.accuracy)}.` },
    { q: 'What does a router see that a cascade does not, and the other way round?',
      a: 'A router sees only the query, so it needs no small answer and pays no second reply, but it cannot know whether the small model would have got it right. A cascade sees the small answer and its score, so it can tell, but every escalated query pays for both models.' },
    { q: 'Speculative decoding also uses a small model first. Why can it promise the big model\'s output and a cascade cannot?',
      a: `Speculative decoding checks every guess with the big model and keeps only what the big model would have produced: "${say('specExact')}". A cascade accepts the small answer on a score alone and never asks the big model.` },
    { q: `An escalated query on our floors: how much longer does it take than sending it straight to the big model?`,
      a: `${EXPR.reply} = ${fmtS(c.escalatedReply)}, against ${fmtS(c.bigReply)} for the big model alone: ${fmtS(c.extra)} more, the price of asking the small model first. Our arithmetic, decode only.` },
  ];
}
