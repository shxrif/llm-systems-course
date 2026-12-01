// Lesson 7.5, "Chinchilla": the single source of truth for every fact and number.
// Facts: the saved files under sources/t7-chinchilla/ (README.txt says how each was saved).
// tests/check-t7-chinchilla.mjs finds every quote below, word for word, in its saved file.
import { fmtInt } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
const HOF = 't7-chinchilla/2203.15556.txt';

// ---- quotes: [text, path under sources/] ----------------------------------------------------------------------------------
export const Q = {
  question: ['This allows us to directly answer the question: For a given FLOP budget, what is the optimal parameter count?', HOF],
  parabola: ['We fit a parabola to each IsoFLOPs curve to directly estimate at what model size the minimum loss is achieved', HOF],
  valley: ['we ensure that we have trained a diverse enough set of model sizes to see a clear minimum in the loss', HOF],
  range: ['In approach 2, model size varies up to 16B as opposed to approach 1 where we only used models up to 10B.', HOF],
  gopher: ['Gopher ( Rae et al., 2021 ) 280 Billion 300 Billion', HOF],
  gpt3: ['GPT-3 ( Brown et al., 2020 ) 175 Billion 300 Billion', HOF],
  fourTimes: ['an optimal model should be 4 times smaller, while being training on 4 times more tokens', HOF],
  chinchilla: ['We verify this by training a more compute-optimal 70B model, called Chinchilla , on 1.4 trillion tokens.', HOF],
  equal: ['All three approaches suggest that as compute budget increases, model size and the amount of training data should be increased in approximately equal proportions.', HOF],
  smaller: ['smaller models should have been trained on more tokens', HOF],
  a1: ['We find that a=0.50 and b=0.50', HOF],
  a2: ['a=0.49 and b=0.51', HOF],
  a3: ['a=0.46 and b=0.54', HOF],
  kaplan: ['Kaplan et al. (2020) 0.73 0.27', HOF],
  eqFit: ['with E=1.69 , A=406.4 , B=410.7', HOF],
  eqForm: ['L(N,D)=E+\\frac{A}{N^{0.34}}+\\frac{B}{D^{0.28}}', HOF],     // test only: never shown (it is LaTeX)
  sixND: ['\\text{FLOPs}(N,D)\\approx 6ND', HOF],                          // test only: never shown
  t3: ['Parameters FLOPs FLOPs (in Gopher unit) Tokens 400 Million 1.92e+19 1/29,968 8.0 Billion 1 Billion 1.21e+20 1/4,761 20.2 Billion 10 Billion 1.23e+22 1/46 205.1 Billion 67 Billion 5.76e+23 1 1.5 Trillion', HOF],
  tA3: ['Approach 2 Approach 3 Parameters FLOPs Tokens FLOPs Tokens 400 Million 1.84e+19 7.7 Billion 2.21e+19 9.2 Billion 1 Billion 1.20e+20 20.0 Billion 1.62e+20 27.1 Billion 10 Billion 1.32e+22 219.5 Billion 2.46e+22 410.1 Billion', HOF],
  nine: ['for a fixed set of 9 different training FLOP counts', HOF],
  outperform: ['Not only does Chinchilla outperform its much larger counterpart', HOF],
  advantage: ['using the model size we predict has a clear advantage', HOF],
  grid: ['ranging from 6× 10^{18} to 3× 10^{21} FLOPs', HOF],               // test only
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  hoffmann: { label: 'Hoffmann et al., Training Compute-Optimal Large Language Models (arXiv 2203.15556)', url: 'https://arxiv.org/abs/2203.15556' },
  kaplan: { label: 'Kaplan et al., Scaling Laws for Neural Language Models (arXiv 2001.08361)', url: 'https://arxiv.org/abs/2001.08361' },
};

// ---- what the paper reports --------------------------------------------------------------------------------------------------
export const FIT = { E: 1.69, A: 406.4, B: 410.7, alpha: 0.34, beta: 0.28 };       // the paper's own parametric fit (approach 3), as printed
export const EXPONENTS = [                                                           // N_opt ~ C^a, D_opt ~ C^b (the paper's table of exponents)
  { name: 'Approach 1', a: 0.50, b: 0.50 }, { name: 'Approach 2', a: 0.49, b: 0.51 }, { name: 'Approach 3', a: 0.46, b: 0.54 }, { name: 'Kaplan et al.', a: 0.73, b: 0.27 },
];
export const MODELS = {
  gopher: { n: 280e9, d: 300e9 }, gpt3: { n: 175e9, d: 300e9 }, chinchilla: { n: 70e9, d: 1.4e12 },
};
export const ROWS = [                                                                // tokens (in the paper's tables) for a model of each size
  { n: 0.4e9, a1: 8.0e9, a2: 7.7e9, a3: 9.2e9 },
  { n: 1e9, a1: 20.2e9, a2: 20.0e9, a3: 27.1e9 },
  { n: 10e9, a1: 205.1e9, a2: 219.5e9, a3: 410.1e9 },
];
export const PAPER_ROW = { n: 67e9, d: 1.5e12 };          // the approach 1 table row nearest Gopher's budget
export const GRID = { count: 9, lo: 6e18, hi: 3e21 };   // the paper's IsoFLOP budgets (approach 2)
export const SIX = 6;                         // FLOPs per parameter per token: the paper's rule C = 6 N D
export const RATIO = 20;                      // tokens per parameter, the rule of thumb
export const TENFOLD = 10;                    // a budget ten times bigger, for the Kaplan comparison

// ---- our toy: IsoFLOP curves on the paper's own fitted loss surface, with a little seeded noise --------------------------------
export const RNG = { mul: 48271, mod: 2147483647 };       // Park-Miller, the same in the Python cell
export const TOY = { budgets: [1e19, 1e20, 1e21], n0: 3e7, ratio: 2, sizes: 11, noise: 0.003, seed: 7, side: 2 };
export const loss = (n, d) => FIT.E + FIT.A / Math.pow(n, FIT.alpha) + FIT.B / Math.pow(d, FIT.beta);

// least-squares parabola y = c0 + c1 x + c2 x^2 through points, by the normal equations (Cramer's rule)
function parabola(xs, ys) {
  const S = [0, 1, 2, 3, 4].map((p) => xs.reduce((t, x) => t + Math.pow(x, p), 0));
  const T = [0, 1, 2].map((p) => xs.reduce((t, x, i) => t + Math.pow(x, p) * ys[i], 0));
  const det = (m) => m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
  const M = [[S[0], S[1], S[2]], [S[1], S[2], S[3]], [S[2], S[3], S[4]]];
  const col = (k) => M.map((r, i) => r.map((v, j) => (j === k ? T[i] : v)));
  const D = det(M);
  return [det(col(0)) / D, det(col(1)) / D, det(col(2)) / D];
}
// slope of a straight line through (x, y) points, least squares
export function slope(xs, ys) {
  const n = xs.length, mx = xs.reduce((a, b) => a + b, 0) / n, my = ys.reduce((a, b) => a + b, 0) / n;
  return xs.reduce((t, x, i) => t + (x - mx) * (ys[i] - my), 0) / xs.reduce((t, x) => t + (x - mx) * (x - mx), 0);
}
let toyMemo = null;
export function toy() {
  if (toyMemo) return toyMemo;
  let x = TOY.seed;
  const curves = TOY.budgets.map((C) => {
    const pts = [];
    for (let j = 0; j < TOY.sizes; j++) {
      const n = TOY.n0 * Math.pow(TOY.ratio, j), d = C / (SIX * n);
      x = (x * RNG.mul) % RNG.mod;
      const u = (x / RNG.mod) * 2 - 1;
      pts.push({ n, d, clean: loss(n, d), l: loss(n, d) * (1 + TOY.noise * u) });
    }
    let best = 0;
    pts.forEach((p, j) => { if (p.l < pts[best].l) best = j; });
    const lo = Math.max(0, best - TOY.side), hi = Math.min(TOY.sizes - 1, best + TOY.side);
    const win = pts.slice(lo, hi + 1), nc = pts[best].n;
    const [, c1, c2] = parabola(win.map((p) => Math.log(p.n / nc)), win.map((p) => p.l));
    const nStar = nc * Math.exp(-c1 / (2 * c2)), dStar = C / (SIX * nStar);
    return { C, pts, best, lo, hi, nStar, dStar, ratio: dStar / nStar, lStar: loss(nStar, dStar), bestN: nc };
  });
  const lc = curves.map((c) => Math.log(c.C));
  const a = slope(lc, curves.map((c) => Math.log(c.nStar))), b = slope(lc, curves.map((c) => Math.log(c.dStar)));
  return (toyMemo = { curves, a, b });
}

export const closed = () => {                        // N_opt and D_opt of the paper's fitted surface, worked out by calculus (our arithmetic)
  const { alpha, beta, A, B } = FIT, G = Math.pow((alpha * A) / (beta * B), 1 / (alpha + beta));
  return { a: beta / (alpha + beta), b: alpha / (alpha + beta), G };
};
export const nOpt = (C) => { const c = closed(); return c.G * Math.pow(C / SIX, c.a); };

export function story() {
  const t = toy(), cl = closed();
  const cFlops = (m) => SIX * m.n * m.d;
  const gC = cFlops(MODELS.gopher), cC = cFlops(MODELS.chinchilla), g3 = cFlops(MODELS.gpt3);
  const rule = (C) => { const n = Math.sqrt(C / (SIX * RATIO)); return { n, d: RATIO * n }; };
  const ex = Math.floor(Math.log10(gC)), mant = gC / Math.pow(10, ex);
  return {
    toy: t, closed: cl, gC, cC, g3, gMant: mant, gExp: ex, cMant: cC / Math.pow(10, ex),
    ratios: { gopher: MODELS.gopher.d / MODELS.gopher.n, gpt3: MODELS.gpt3.d / MODELS.gpt3.n, chinchilla: MODELS.chinchilla.d / MODELS.chinchilla.n },
    grid: GRID, swap: [1, 0.5, 0.25].map((k) => ({ n: MODELS.gopher.n * k, d: gC / (SIX * MODELS.gopher.n * k) })),
    chinOverG: cC / gC, shrink: MODELS.gopher.n / MODELS.chinchilla.n, grow: MODELS.chinchilla.d / MODELS.gopher.d,
    rows: ROWS.map((r) => ({ n: r.n, a1: r.a1 / r.n, a2: r.a2 / r.n, a3: r.a3 / r.n })),
    tenKaplan: { n: Math.pow(TENFOLD, 0.73), d: Math.pow(TENFOLD, 0.27) },
    tenEqual: Math.pow(TENFOLD, 0.5),
    atGopher: rule(gC), atBudget: TOY.budgets.map((C) => ({ C, ...rule(C), closed: nOpt(C) })),
    bestIsEdge: t.curves.some((c) => c.best === 0 || c.best === TOY.sizes - 1),
  };
}

// ---- formatting -----------------------------------------------------------------------------------------------------------------
export const fmtCount = (n) => (n >= 1e12 ? `${+(n / 1e12).toFixed(2)} trillion` : n >= 1e9 ? `${+(n / 1e9).toFixed(1)} billion` : `${+(n / 1e6).toFixed(0)} million`);
export const fmtSci = (c) => `${c.toExponential(0).replace('e+', 'e')}`;     // 1e20, for diagram labels
export const fmtExp = (c) => { const e = Math.floor(Math.log10(c)), m = c / Math.pow(10, e); return m === 1 ? `10<sup>${e}</sup>` : `${m.toFixed(2)} × 10<sup>${e}</sup>`; };
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const FORMULA = { c: 'C = 6 × N × D', d: 'D = C ÷ (6 × N)', dShort: 'D = C ÷ (6N)', dIso: 'data = budget ÷ (6 × size)', rule: 'N = √(C ÷ 120)', loss: 'L(N, D) = E + A ÷ N^0.34 + B ÷ D^0.28' };
export const EXPR = {
  gopher: `6 × ${fmtCount(MODELS.gopher.n)} × ${fmtCount(MODELS.gopher.d)}`, chinchilla: `6 × ${fmtCount(MODELS.chinchilla.n)} × ${fmtCount(MODELS.chinchilla.d)}`,
};

export const WORK = {
  lead: 'Use this when you must split a fixed training budget between a model\'s size and the amount of data it reads.',
  rows: [
    { want: 'Turn a budget into a first guess.', do: `Write the budget as total FLOPs, then use ${FORMULA.c} with D about twenty times N to get N and D.`, check: 'Multiply six, N and D back together: you should get your budget.' },
    { want: 'Check the guess with your own runs.', do: 'Train a handful of model sizes at the same budget, with the data set by the budget, and plot final loss against size.', check: 'There must be a clear valley with sizes on both sides. If the lowest point is the smallest or largest size, extend the grid.' },
    { want: 'Read the answer off.', do: 'Fit a parabola to the points around the valley in log size and take its lowest point; repeat at three or more budgets.', check: 'Fit a straight line to log size against log budget. The slope near one half means size and data grow together.' },
    { want: 'Stay inside what was measured.', do: 'Note the sizes and the data your runs covered, and write the ratio you got as a range with those limits beside it.', check: 'A ratio fitted on small models is a forecast for a large one, not a measurement.' },
  ],
};
export const DEEPER = [
  { title: 'Hoffmann et al., Training Compute-Optimal Large Language Models', url: SOURCES.hoffmann.url, why: 'The three ways the authors found the best split, the tables of sizes against tokens, and the Chinchilla model that tested it.' },
  { title: 'Kaplan et al., Scaling Laws for Neural Language Models', url: SOURCES.kaplan.url, why: 'The earlier paper whose split of a budget this one overturned. A later lesson asks why the two disagreed.' },
];

export function quiz() {
  const s = story(), t = s.toy;
  return [
    { q: 'What does one IsoFLOP curve hold fixed, and what does it vary?',
      a: `It holds the budget fixed and varies the model size. The number of tokens follows from the two (${FORMULA.c}), so a bigger model reads less data. Final loss plotted against size makes a valley.` },
    { q: 'In our toy, how many tokens per parameter does the parabola give at the middle budget?',
      a: `${f1(t.curves[1].ratio)}, with the model at ${fmtCount(t.curves[1].nStar)} parameters and the data at ${fmtCount(t.curves[1].dStar)} tokens. Our arithmetic on the paper's fitted loss surface plus small noise, not a training run.` },
    { q: `Gopher had ${fmtCount(MODELS.gopher.n)} parameters and ${fmtCount(MODELS.gopher.d)} tokens. What is its tokens-per-parameter ratio, and what did the authors train instead for the same compute?`,
      a: `${f2(s.ratios.gopher)} tokens per parameter. They trained Chinchilla: ${fmtCount(MODELS.chinchilla.n)} parameters on ${fmtCount(MODELS.chinchilla.d)} tokens, ${f1(s.ratios.chinchilla)} tokens per parameter, with compute within ${pct(Math.abs(s.chinOverG - 1), 0)} of Gopher's by our 6ND arithmetic.` },
    { q: 'The three approaches in the paper agree on "about twenty". Do they agree exactly?',
      a: `No. For a ${fmtCount(ROWS[1].n)} parameter model the paper's tables give ${f1(s.rows[1].a1)}, ${f1(s.rows[1].a2)} and ${f1(s.rows[1].a3)} tokens per parameter, and the third approach drifts upward with size: ${f1(s.rows[0].a3)} at ${fmtCount(ROWS[0].n)}, ${f1(s.rows[2].a3)} at ${fmtCount(ROWS[2].n)}. Our arithmetic on the table rows.` },
    { q: 'With a budget ten times bigger, how much more model and more data does each paper suggest?',
      a: `Chinchilla's exponents give about ${times(s.tenEqual)} for both. Kaplan et al.'s give about ${times(s.tenKaplan.n)} for the model and ${times(s.tenKaplan.d)} for the data. Our arithmetic on the printed exponents.` },
  ];
}
