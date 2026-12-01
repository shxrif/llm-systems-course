// Lesson 2.19, "Mixing the training data": the single source of truth for every fact and number.
// Facts: saved files under sources/t2-mixing-training-data/ (README.txt there says how each was saved).
// tests/check-t2-mixing-training-data.mjs finds every quote below, word for word, in its saved file.
import { fmtInt } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
export const RNG = { mul: 48271, mod: 2147483647 };    // Park-Miller, the same in the Python cell

// ---- running example: SmolLM2's published mixtures (Allal et al.). Shares are percent of a stage's tokens; sizes are the paper's ----
export const SMOL = {
  stageT: [6, 2, 2, 1], totalT: 11,                                  // tokens per stage in trillions (0-6T, 6-8T, 8-10T, 10-11T)
  webT: 5.1, codeB: 250, owmB: 12, cosmoB: 30,                       // pool sizes: web (FineWeb-Edu + DCLM), StarCoderData, OpenWebMath, Cosmopedia v2
  s1: { web: 90, code: 10, math: 0 },                                // web is the rest after code 10% and no math (our arithmetic)
  s2: { web: 75, code: 20, math: 5 },
  s4: { web: 58, code: 24, math: 14, synth: 4 },
  mathS3: 10, claimEpochs: 4,
};
export const EVAL = [                                                // SmolLM2 Table 3, average score after each stage
  { name: 'knowledge and reasoning', v: [55.50, 56.76, 57.47, 60.24] },
  { name: 'math', v: [3.21, 3.7, 7.27, 22.07] },
  { name: 'code', v: [8.87, 10.56, 16.75, 23.21] },
];
export const LLAMA = { tokensT: 15.6, shares: [['general knowledge', 50], ['math and reasoning', 25], ['code', 17], ['multilingual', 8]] };
export const MUEN = { R: 15.387756, safeEpochs: 4 };                // Muennighoff et al.'s fit (their setup)
export const DOREMI = { proxyM: 280, bigB: 8, points: 6.5, faster: 2.6 };
export const TOY = { seed: 7, batches: 20000, batch: 32, w: [75, 20, 5], names: ['web', 'code', 'math'] };

// effective fresh tokens per unique token when a source is seen `epochs` times: 1 + R(1 - e^(-(epochs-1)/R))
export const effective = (epochs, R = MUEN.R) => 1 + R * (1 - Math.exp(-(epochs - 1) / R));

export function sampler() {                                          // draw rows by weight, count what lands in each batch
  let x = TOY.seed; const counts = [0, 0, 0]; let zero = 0, most = 0;
  for (let b = 0; b < TOY.batches; b++) {
    let m = 0;
    for (let r = 0; r < TOY.batch; r++) {
      x = (x * RNG.mul) % RNG.mod; const k = x % 100, i = k < TOY.w[0] ? 0 : k < TOY.w[0] + TOY.w[1] ? 1 : 2;
      counts[i]++; if (i === 2) m++;
    }
    if (m === 0) zero++; if (m > most) most = m;
  }
  const rows = TOY.batches * TOY.batch;
  return { rows, shares: counts.map((c) => c / rows), zero: zero / TOY.batches, most };
}

let memo = null;
export function story() {
  if (memo) return memo;
  const S = SMOL, webB = S.webT * 1000, st = S.stageT.map((t) => t * 1000);
  const code1 = (S.s1.code / 100) * st[0] / S.codeB, code2 = (S.s2.code / 100) * st[1] / S.codeB;
  const web = ((S.s1.web / 100) * st[0] + (S.s2.web / 100) * st[1]) / webB;
  const owmTokens = (S.s2.math / 100) * st[1], owm = owmTokens / S.owmB;
  const pool = webB + S.codeB + S.owmB, natCode = S.codeB / pool, natOwm = S.owmB / pool;
  const eC = effective(code1 + code2), eO = effective(owm);
  const zeroExact = Math.pow(1 - TOY.w[2] / 100, TOY.batch), meanMath = (TOY.batch * TOY.w[2]) / 100;
  memo = {
    code1, code2, codeTotal: code1 + code2, claim: ((S.s1.code / 100) * S.totalT * 1000) / S.codeB, web, owmTokens, owm,
    natCode, natOwm, upCode1: S.s1.code / 100 / natCode, upCode2: S.s2.code / 100 / natCode, upOwm: S.s2.math / 100 / natOwm,
    effCode: { epochs: code1 + code2, eff: eC, ratio: eC / (code1 + code2) }, effOwm: { epochs: owm, eff: eO, ratio: eO / owm },
    zeroExact, meanMath, sim: sampler(),
    llama: LLAMA.shares.map(([name, p]) => ({ name, p, tokens: (LLAMA.tokensT * p) / 100 })),
    evalGain: EVAL.map((e) => ({ name: e.name, from: e.v[0], to: e.v[3] })),
    mathLast: EVAL[1].v[3] / EVAL[1].v[0],
  };
  return memo;
}

// ---- formatting ----
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const FORMULA = { epochs: 'weight × stage tokens ÷ source size', up: 'chosen share ÷ natural share', eff: '1 + R × (1 − e^(−(epochs − 1) ÷ R))' };
export const EXPR = { codeClaim: `10% × ${SMOL.totalT}T ÷ ${SMOL.codeB}B`, batch: `0.95^${TOY.batch}`, mix: TOY.w.join(' / ') };

// ---- quotes: [text, file under sources/] ----
const D = 't2-mixing-training-data/';
const SM = D + 'arxiv-2502.02737.txt', LL = D + 'arxiv-2407.21783.txt', DR = D + 'arxiv-2305.10429.txt', MU = D + 'arxiv-2305.16264.txt', ML = D + 'arxiv-2403.16952.txt';
export const Q = {
  llamaMix: ['Our final data mix contains roughly 50% of tokens corresponding to general knowledge, 25% of mathematical and reasoning tokens, 17% code tokens, and 8% multilingual tokens.', LL],
  llamaScale: ['we perform scaling law experiments in which we train several small models on a data mix and use that to predict the performance of a large model on that mix', LL],
  llamaDown: ['We use this classifier to downsample data categories that are over-represented on the web, for example, arts and entertainment.', LL],
  llamaTokens: ['we pre-trained a flagship model with 405B trainable parameters on 15.6T text tokens.', LL],
  doremiRef: ['First, DoReMi trains a small reference model (e.g., 280M parameters) in a standard way.', DR],
  doremiExcess: ['The excess loss is the loss gap between the model being evaluated and a pretrained reference model.', DR],
  doremiWorst: ['minimizing the worst-case excess loss over domains', DR],
  doremiProxy: ['to set the domain weights for training an 8B-parameter model (30x larger) more efficiently.', DR],
  doremiResult: ['DoReMi improves average few-shot downstream accuracy by 6.5% points over a baseline model trained using The Pile’s default domain weights and reaches the baseline accuracy with 2.6x fewer training steps.', DR],
  mixLaw: ['we discover the quantitative predictability of model performance regarding the mixture proportions in function forms, which we refer to as the data mixing laws', ML],
  muenFour: ['training with up to 4 epochs of repeated data yields negligible changes to loss compared to having unique data.', MU],
  muenZero: ['However, with more repetition, the value of adding compute eventually decays to zero.', MU],
  muenNoMatter: ['no matter how many times we repeat the data, we will not get a better loss than could be obtained with a single epoch on', MU],
  smolWeb: ['we found that a 60% FineWeb-Edu and 40% DCLM mix works well', SM],
  smolPool: ['Combining these datasets yields 5.1T tokens of (English) text.', SM],
  smolCode: ['limited it to 10% of the total mixture to ensure approximately 4 epochs over 11T tokens with room for upsampling in later stages.', SM],
  smolNoMath: ['We did not include math data in stage 1 due to our math datasets’ relatively small size.', SM],
  smolPoor: ['we observed generally poor coding and mathematics performance.', SM],
  smolStage2: ['The final mixture for stage 2 consisted of 75% English web data (keeping the 60/40 FineWeb-Edu to DCLM ratio from stage 1), 20% code data, and 5% math data', SM],
  smolOwm: ['Including OWM at a low percentage reflects the dataset’s small size (12B tokens) and our gradual approach to incorporating math content.', SM],
  smolOwmNo: ['OWM integration had no significant impact on math performance, underscoring the need for larger, higher-quality math datasets in later stages.', SM],
  smolMath4: ['Overall, mathematical content totaled 14% of the mixture.', SM],
  smolStack: ['set the dataset’s contribution to 24% of the mixture', SM],
  smolRest: ['The remaining mixture consisted of English web data at 58%', SM],
  smolTable: ['Stage 1 Stage 2 Stage 3 Stage 4 Tokens 0-6T 6-8T 8-10T 10-11T Knowledge/Reasoning 55.50 56.76 57.47 60.24 Math 3.21 3.7 7.27 22.07 Code 8.87 10.56 16.75 23.21', SM],
  smolMath3: ['bringing the total proportion of math data to approximately 10%', SM],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  smollm2: { label: 'Allal et al., SmolLM2: When Smol Goes Big (arXiv 2502.02737)', url: 'https://arxiv.org/abs/2502.02737' },
  llama3: { label: 'Llama Team, The Llama 3 Herd of Models (arXiv 2407.21783)', url: 'https://arxiv.org/abs/2407.21783' },
  doremi: { label: 'Xie et al., DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining (arXiv 2305.10429)', url: 'https://arxiv.org/abs/2305.10429' },
  muen: { label: 'Muennighoff et al., Scaling Data-Constrained Language Models (arXiv 2305.16264)', url: 'https://arxiv.org/abs/2305.16264' },
  mixlaw: { label: 'Ye et al., Data Mixing Laws (arXiv 2403.16952)', url: 'https://arxiv.org/abs/2403.16952' },
};

export const WORK = {
  lead: 'Use this when you plan a pre-training run and have more than one data source: web, code, maths, books, other languages.',
  rows: [
    { want: 'Write the mix down as weights.', do: 'List every source, its size in tokens and the share of the run you give it. For each source compute weight times run tokens divided by source size: that is how many times it is read.', check: 'No source should be read many more times than the rest without a reason you can state.' },
    { want: 'Keep repeats in the range the papers tested.', do: 'Treat a few passes over a source as safe and many passes as costly. Past that, find more data, add a second source, or accept that the extra reads are worth less.', check: 'Print the epoch count of every source next to its weight before you launch.' },
    { want: 'Choose weights by small runs, not by taste.', do: 'Train small models on a few candidate mixes, compare them on your own evaluations, and only then train the large run on the best one. A proxy model that sets the weights is the same idea, automated.', check: 'Keep the small-run results in a table with the mix that produced each.' },
    { want: 'Do not trust a batch to match the mix.', do: 'Small batches see the mix with noise, and a rare source is missing from many of them. Check the share you really sampled over many batches, not one.', check: 'Sample a few thousand batches with your sampler and count the share of each source.' },
  ],
};

export const DEEPER = [
  { title: 'SmolLM2: the staged mixtures', url: SOURCES.smollm2.url, why: 'A small model with every stage mix written out, with the reasons for each change.' },
  { title: 'The Llama 3 Herd of Models: determining the data mix', url: SOURCES.llama3.url, why: 'How a large lab chose its mix with classifiers and small scaling-law runs.' },
  { title: 'DoReMi: domain weights from a small proxy', url: SOURCES.doremi.url, why: 'The method, the loss it minimises and the results on the Pile.' },
  { title: 'Scaling Data-Constrained Language Models', url: SOURCES.muen.url, why: 'What happens when the same tokens are read again and again, with the fitted decay.' },
];

export function quiz() {
  const s = story(), S = SMOL;
  return [
    { q: 'What is a data mix, and what makes it more than a list of sources?',
      a: `It is a set of weights: the share of the run's tokens drawn from each source. A weight is a choice, not the size of the source. In our reading of SmolLM2, code is ${pct(s.natCode, 1)} of the pool of web, code and OpenWebMath tokens but gets ${S.s1.code}% in the first stage, so it is upsampled ${times(s.upCode1)} (our arithmetic: ${FORMULA.up}).` },
    { q: 'How many times is a source read?',
      a: `${FORMULA.epochs}. SmolLM2's code: ${f2(s.code1)} reads in the first stage and ${f2(s.code2)} in the second, ${f2(s.codeTotal)} in all (our arithmetic); the paper's own rough figure is ${S.claimEpochs} (${EXPR.codeClaim} gives ${f2(s.claim)}).` },
    { q: 'Is it harmful to read a source several times?',
      a: `Little, up to a point. Muennighoff et al. found negligible change up to ${MUEN.safeEpochs} epochs in their setup and falling value beyond. By their fitted curve (their curve, not our test), ${f2(s.effCode.epochs)} reads are worth about ${f2(s.effCode.eff)} fresh ones and ${f2(s.effOwm.epochs)} reads about ${f2(s.effOwm.eff)}.` },
    { q: 'Why does a batch not match the mix?',
      a: `Each row is drawn at random. With ${TOY.w[2]}% math and ${TOY.batch} rows per batch, the chance of no math row is ${EXPR.batch} = ${pct(s.zeroExact, 1)}; our seeded run of ${fmtInt(TOY.batches)} batches gave ${pct(s.sim.zero, 1)}. The share over many batches does match.` },
    { q: 'How do labs find good weights?',
      a: `By small experiments: Llama 3's authors train several small models on a mix to predict a large model on it; DoReMi lets a ${DOREMI.proxyM}M proxy model set weights that helped an ${DOREMI.bigB}B model on the Pile (their setup). Data mixing laws fit loss as a function of the proportions.` },
  ];
}
