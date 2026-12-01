// Lesson 7.4, "Kaplan 2020": the single source of truth for every fact and number.
// Facts: the saved files under sources/t7-kaplan-2020/ (README.txt says how each was saved).
// tests/check-t7-kaplan-2020.mjs finds every quote below, word for word, in its saved file.
import { fmtInt } from '../chunking/math.js';
import { fitLine } from '../t0-logs-power-laws/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
const D = 't7-kaplan-2020/';
const KAP = D + '2001.08361.txt', HOF = D + '2203.15556.txt';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  allocation: ['These relationships allow us to determine the optimal allocation of a fixed compute budget.', KAP],
  modest: ['optimally compute-efficient training involves training very large models on a relatively modest amount of data and stopping significantly before convergence.', KAP],
  spent: ['As the computational budget C increases, it should be spent primarily on larger models, without dramatic increases in training time or dataset size', KAP],
  eightx: ['every time we increase the model size 8x, we only need to increase the data by roughly 5x to avoid a penalty.', KAP],
  sizeDef: ['We use N to denote the model size, which we define as the number of non-embedding parameters', KAP],
  range: ['Model size (ranging in size from 768 to 1.5 billion non-embedding parameters)', KAP],
  dataRange: ['Dataset size (ranging from 22 million to 23 billion tokens)', KAP],
  sample: ['Larger models are significantly more sample-efficient', KAP],
  critical: ['Training at the critical batch size provides a roughly optimal compromise between time and compute efficiency.', KAP],
  level: ['Our trends must eventually level off, though, since natural language has non-zero entropy.', KAP],
  noTheory: ['At present we do not have a solid theoretical understanding for any of our proposed scaling laws.', KAP],
  reading: ['the size of the model should increase 5.5× while the number of training tokens should only increase 1.8 ×', HOF],
  equal: ['Instead, we find that model size and the number of training tokens should be scaled in equal proportions.', HOF],
  following: ['many of the recently trained large models have been trained for approximately 300 billion tokens', HOF],
  gpt3: ['GPT-3 ( Brown et al., 2020 ) 175 Billion 300 Billion', HOF],
  chin: ['Chinchilla 70 Billion 1.4 Trillion', HOF],
  smaller: ['the majority of runs in Kaplan et al. (2020) are significantly smaller—many being less than 100M parameters.', HOF],
  curve: ['there is slight curvature in the FLOP-loss frontier', HOF],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  kaplan: { label: 'Kaplan et al., Scaling Laws for Neural Language Models (arXiv 2001.08361)', url: 'https://arxiv.org/abs/2001.08361' },
  hoffmann: { label: 'Hoffmann et al., Training Compute-Optimal Large Language Models (arXiv 2203.15556)', url: 'https://arxiv.org/abs/2203.15556' },
};

// ---- what the papers print ------------------------------------------------------------------------------------------------
// Kaplan et al., Table 5 (compute-efficient training): N_opt = Ne * Cmin^pN, B = Be * Cmin^pB, S = Se * Cmin^pS, D_opt = De * Cmin^pD (1 epoch); Cmin in PF-days.
export const K = { pN: 0.73, pB: 0.24, pS: 0.03, pD: 0.27, Ne: 1.3e9, De: 2e10 };
export const FIT = { alphaN: 0.076, alphaD: 0.095, alphaC: 0.050, over: 5e3, overExp: 0.74 };   // sections 1.2 and 4: L(N), L(D), L(Cmin); D >= 5e3 N^0.74
export const PFDAY = 1e15 * 24 * 3600;                                                          // 8.64e19 floating-point operations (the paper's unit)
export const RANGE = { lo: 768, hi: 1.5e9, dataLo: 22e6, dataHi: 23e9, webText2: 2.29e10 };      // sizes and tokens Kaplan et al. tried; WebText2 in tokens (section 2.3)
export const GPT3 = { N: 175e9, D: 300e9 };                                                     // Table 1 of Hoffmann et al.
export const CHIN = { N: 70e9, D: 1.4e12 };
export const READ = { n: 5.5, d: 1.8 };                                                          // Hoffmann et al.'s reading of Kaplan: 10x budget -> 5.5x size, 1.8x tokens
export const GRID = [1, 10, 100, 1000, 10000];                                                   // compute budgets in PF-days for the frontier table
export const TEN = 10, TWO = 2, EIGHT = 8, SIX = 6;
export const RNG = { mul: 48271, mod: 2147483647 };                                              // Park-Miller, the same in the Python cell
export const DEMO = { seed: 11, points: 8, noise: 0.3, few: 3 };                                  // noisy sizes on the frontier; 8 budgets, 1 to 10^7 PF-days (ours)

export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const sci = (n) => { const e = Math.floor(Math.log10(n)); return `${(n / 10 ** e).toFixed(1).replace(/\.0$/, '')} × 10^${e}`; };
export const big = (n) => n >= 1e12 ? `${(n / 1e12).toFixed(1)} T` : n >= 1e9 ? `${(n / 1e9).toFixed(1)} B` : `${(n / 1e6).toFixed(1)} M`;
export const perParam = (x) => x.toFixed(1);

export const FORMULA = {
  law: 'N = Ne × C^0.73, D = De × C^0.27',
  fl: 'C = 6 × N × D',
  rule: 'tokens per parameter = D ÷ N',
  over: 'D ≥ 5,000 × N^0.74',
  pf: 'one PF-day = 10^15 × 24 × 3600 FLOPs',
};
export const EXPR = {
  law: `N = ${sci(K.Ne)} × C^${K.pN}, D = ${sci(K.De)} × C^${K.pD}`,
  tenN: `${TEN}^${K.pN}`, tenD: `${TEN}^${K.pD}`,
  eight: `${EIGHT}^${FIT.overExp}`,
  gpt3: `${SIX} × ${GPT3.N / 1e11} × 10^11 × ${GPT3.D / 1e11} × 10^11`,
};
export const CMD = { seed: 'x = x × 48271 mod 2147483647', fit: 'slope, intercept = least_squares(log(C), log(N))' };

const rng = (seed) => { let x = seed; return () => { x = x * RNG.mul % RNG.mod; return x / RNG.mod; }; };
export const nOpt = (c) => K.Ne * c ** K.pN;
export const dOpt = (c) => K.De * c ** K.pD;
export const overfitD = (n) => FIT.over * n ** FIT.overExp;

export function story() {
  // 1. what ten times the budget buys, from the exponents
  const tenN = TEN ** K.pN, tenD = TEN ** K.pD, tenB = TEN ** K.pB, tenS = TEN ** K.pS;
  // 2. the frontier table (Table 5), one epoch: tokens per parameter fall as the budget grows
  const frontier = GRID.map((c) => ({ c, n: nOpt(c), d: dOpt(c), tpp: dOpt(c) / nOpt(c) }));
  // 3. GPT-3's budget on the same table. C = 6ND; at the critical batch size C = 2 Cmin (section 6.3), so Cmin = 3ND (our reading)
  const gptC = SIX * GPT3.N * GPT3.D / PFDAY, gptCmin = gptC / TWO;
  const gptTpp = GPT3.D / GPT3.N, chinTpp = CHIN.D / CHIN.N;
  const gptK = { n: nOpt(gptCmin), d: dOpt(gptCmin), tpp: dOpt(gptCmin) / nOpt(gptCmin) };
  const beyond = GPT3.N / RANGE.hi;
  // 4. the overfitting rule: how many tokens a model needs to avoid a penalty
  const over = [1e8, 1e9, RANGE.hi, GPT3.N].map((n) => ({ n, d: overfitD(n), tpp: overfitD(n) / n }));
  const eight = EIGHT ** FIT.overExp;
  const webRatio = overfitD(1e9) / RANGE.webText2;
  // 5. a noisy fit: sizes on the frontier at 8 budgets, each off by up to +-30 percent
  const r = rng(DEMO.seed);
  const pts = Array.from({ length: DEMO.points }, (_, k) => { const c = TEN ** k; return { c, n: nOpt(c) * (1 + DEMO.noise * (2 * r() - 1)) }; });
  const fitAll = fitLine(pts.map((p) => Math.log10(p.c)), pts.map((p) => Math.log10(p.n)));
  const few = pts.slice(0, DEMO.few);
  const fitFew = fitLine(few.map((p) => Math.log10(p.c)), few.map((p) => Math.log10(p.n)));
  return {
    tenN, tenD, tenB, tenS, sum: K.pN + K.pD, frontier, gptC, gptCmin, gptTpp, chinTpp, gptK, beyond, over, eight, webRatio,
    pts, fitAll: fitAll.slope, fitFew: fitFew.slope, chinRatio: chinTpp / gptTpp, readN: READ.n, readD: READ.d,
    noisePct: DEMO.noise * 100, budgets: DEMO.points, lo: RANGE.lo, hi: RANGE.hi, gptN: GPT3.N, gptD: GPT3.D, chinN: CHIN.N, chinD: CHIN.D,
  };
}

export const WORK = {
  lead: 'Use this when you read a scaling paper, or when someone quotes "the scaling law" to justify a model size or a token count.',
  rows: [
    { want: 'Read what a scaling paper recommends.', do: 'Find the table of compute-efficient values. Note the exponent for model size and the one for data, and the unit of compute.', check: 'Check that the two exponents add up to one when compute is 6 × parameters × tokens. If they do not, a term is missing.' },
    { want: 'Turn the recommendation into numbers.', do: 'Pick a compute budget in the paper\'s unit and put it into the formulas. Write down tokens per parameter too.', check: 'Compare with what the paper tried: if your model is far larger than its largest, you are extrapolating.' },
    { want: 'Judge how much to trust it.', do: 'List the sizes and token counts of the paper\'s own runs, what it counted as a parameter, and what it says about where the fit breaks.', check: 'Look for a caveats section and for later papers that tested the same question.' },
    { want: 'Compare a model with the rule.', do: 'Divide its tokens by its parameters and compare with the paper\'s ratio at the same budget.', check: 'Use the same parameter count as the paper (here: without the embedding table).' },
  ],
};

export const DEEPER = [
  { title: 'Scaling Laws for Neural Language Models (arXiv 2001.08361)', url: SOURCES.kaplan.url, why: 'The paper itself: Table 5 for the allocation, section 4 for overfitting, section 6 for the budget rule and where it breaks.' },
  { title: 'Training Compute-Optimal Large Language Models (arXiv 2203.15556)', url: SOURCES.hoffmann.url, why: 'The follow-up that tested the allocation again and found a different answer; the next lesson reads it.' },
];

export function quiz() {
  const s = story();
  const f = s.frontier;
  return [
    { q: `By Kaplan et al.'s Table 5, the compute budget grows ${s.frontier[1].c} times. By what factors do the best model size and the data grow?`,
      a: `Model size by ${EXPR.tenN} = ${f2(s.tenN)} times, data by ${EXPR.tenD} = ${f2(s.tenD)} times (our arithmetic). The two exponents add to ${f2(s.sum)}, because the budget is ${FORMULA.fl}.` },
    { q: 'Why did that advice give big models with relatively few tokens?',
      a: `Because most of each extra budget went to size. Table 5 gives ${f1(f[0].tpp)} tokens per parameter at ${f[0].c} PF-day but only ${f1(f[2].tpp)} at ${fmtInt(f[2].c)} PF-days (our arithmetic). The abstract says it: "${say('modest')}"` },
    { q: `GPT-3 had ${big(s.gptN)} parameters and ${big(s.gptD)} tokens. How many tokens per parameter is that, and what does Chinchilla use?`,
      a: `GPT-3: ${f1(s.gptTpp)} tokens per parameter. Chinchilla (${big(s.chinN)}, ${big(s.chinD)}): ${f1(s.chinTpp)}. Both are from Table 1 of Hoffmann et al.; the division is ours.` },
    { q: `Is a "${Math.round(K.pN * 100)} percent" share of the budget going to model size a correct reading of the exponent?`,
      a: `No. ${K.pN} is the growth rate of the best model size with the budget, not a share. Size and data always use the whole budget between them, since ${FORMULA.fl}.` },
    { q: 'Name two reasons not to treat the 0.73 as a law of nature.',
      a: `The runs were small (${fmtInt(s.lo)} to ${big(s.hi)} non-embedding parameters), and the authors write: "${say('noTheory')}" Hoffmann et al. also found a different allocation with larger runs; lesson 7.5 reads that paper.` },
  ];
}
