// Lesson 9.11, "Polysemantic neurons": the single source of truth for every fact and number.
// The toy is ours: a tiny layer with random feature directions, seeded with Park-Miller, no training and no GPU.
// tests/check-t9-polysemantic-neurons.mjs finds every quote below, word for word, in its saved file under sources/.
export const CHECKED = '1 Dec 2026';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell

// ---- the toy: k features stored as directions in a layer of d neurons; each input switches every feature on with chance pOn ----
export const TOY = { d: 3, k: 6, samples: 5000, pOn: 0.05, top: 20, thr: 0.3, seed: 3, sweepSeeds: 100 };
export const FEATURES = ['A', 'B', 'C', 'D', 'E', 'F'];

const sum = (a) => a.reduce((x, y) => x + y, 0);
function corr(a, b) {
  const ma = sum(a) / a.length, mb = sum(b) / b.length;
  let c = 0, va = 0, vb = 0;
  for (let n = 0; n < a.length; n++) { c += (a[n] - ma) * (b[n] - mb); va += (a[n] - ma) ** 2; vb += (b[n] - mb) ** 2; }
  return va === 0 || vb === 0 ? null : c / Math.sqrt(va * vb);
}

// One neuron i of a layer whose feature directions are V (k vectors of length d), over inputs S (rows of 0/1 per feature).
export function neuron(V, S, i) {
  const k = V.length, N = S.length;
  const h = S.map((a) => Math.max(0, sum(V.map((v, j) => v[i] * a[j]))));        // the neuron: ReLU of the weighted sum
  const w = V.map((v) => v[i]);
  const prim = w.reduce((b, x, j) => (x > w[b] ? j : b), 0);                      // the feature with the largest weight
  const drivers = w.map((x, j) => (x > TOY.thr ? j : -1)).filter((j) => j >= 0);
  const firing = []; for (let n = 0; n < N; n++) if (h[n] >= TOY.thr) firing.push(n);
  const order = Array.from({ length: N }, (_, n) => n).sort((p, q) => (h[q] - h[p]) || (p - q));
  const top = order.slice(0, TOY.top);
  const on = (list, j) => list.reduce((c, n) => c + S[n][j], 0);
  const share = (list) => (list.length ? on(list, prim) / list.length : null);
  return {
    i, w, prim, drivers, nDrivers: drivers.length, firing: firing.length,
    topShare: share(top), fireShare: share(firing),
    topOn: Array.from({ length: k }, (_, j) => on(top, j)), fireOn: Array.from({ length: k }, (_, j) => on(firing, j)),
    corrAlone: corr(S.map((a) => a[prim]), h),
    corrDrivers: corr(S.map((a) => (drivers.some((j) => a[j]) ? 1 : 0)), h),
    alone: w.map((x) => Math.max(0, x)),                                          // the value if only this feature is on
    peak: Math.max(...h),
  };
}

export function make(seed) {
  let x = seed;
  const u = () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod; };
  const V = [];
  for (let j = 0; j < TOY.k; j++) {
    const v = []; for (let i = 0; i < TOY.d; i++) v.push(2 * u() - 1);
    const len = Math.sqrt(sum(v.map((a) => a * a))); V.push(v.map((a) => a / len));
  }
  const S = [];
  for (let n = 0; n < TOY.samples; n++) { const row = []; for (let j = 0; j < TOY.k; j++) row.push(u() < TOY.pOn ? 1 : 0); S.push(row); }
  return { V, S, neurons: Array.from({ length: TOY.d }, (_, i) => neuron(V, S, i)) };
}

let memo = null;
export function story() {
  if (memo) return memo;
  const t = make(TOY.seed), N = t.neurons;
  const poly = N.reduce((b, a) => (a.nDrivers > b.nDrivers ? a : b));
  const mono = N.find((a) => a.nDrivers === 1);
  // a layer with one neuron per feature (k equals d): the labels are exact
  const I = [[1, 0, 0], [0, 1, 0], [0, 0, 1]], Si = t.S.map((a) => a.slice(0, TOY.d));
  const ident = Array.from({ length: TOY.d }, (_, i) => neuron(I, Si, i));
  // how many features are on at once
  const count = [0, 0, 0, 0];
  t.S.forEach((a) => { count[Math.min(3, sum(a))]++; });
  // the same questions over many seeds, for neurons with two or more drivers
  const rows = [];
  for (let sd = 1; sd <= TOY.sweepSeeds; sd++) for (const a of make(sd).neurons) {
    if (a.nDrivers >= 2 && a.fireShare !== null && a.corrAlone !== null && a.corrDrivers !== null) rows.push(a);
  }
  const mean = (f) => sum(rows.map(f)) / rows.length;
  const sweep = {
    neurons: rows.length, topHigher: rows.filter((a) => a.topShare > a.fireShare).length,
    meanTop: mean((a) => a.topShare), meanFire: mean((a) => a.fireShare), meanAlone: mean((a) => a.corrAlone), meanDrivers: mean((a) => a.corrDrivers),
    driversHigher: rows.filter((a) => a.corrDrivers > a.corrAlone).length,
  };
  return (memo = {
    t, N, poly, mono, ratio: TOY.k / TOY.d, count, noneOn: count[0] / TOY.samples, expectedOn: TOY.k * TOY.pOn,
    identCorr: ident.map((a) => a.corrAlone), sweep,
    twoPlus: N.filter((a) => a.nDrivers >= 2).length,
    others: poly.fireOn.map((c, j) => ({ j, share: c / poly.firing })).filter((o) => o.j !== poly.prim && poly.drivers.includes(o.j)),
  });
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const f2 = (x) => x.toFixed(2);
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const wt = (x) => (x < 0 ? '-' : '') + Math.abs(x).toFixed(2);
export const EXPR = {
  ratio: `${TOY.k} features ÷ ${TOY.d} neurons`,
  neuron: 'neuron = max(0, sum of weight × feature)',
  fireEvery: `${TOY.samples} inputs, each feature on with chance ${TOY.pOn}`,
};
export const FORMULA = { corr: 'correlation of predicted and real activations', share: 'share of examples where the label\'s feature is on' };

// ---- quotes: [text, file under sources/] ----
const D = 't9-polysemantic-neurons/', SC = D + 'arxiv-2210.01892.txt', TM = D + 'toy-models-of-superposition.txt', OAI = D + 'repo/openai-automated-interpretability-e4aa21bc-scoring.py';
export const Q = {
  mixture: ['Individual neurons in neural networks often represent a mixture of unrelated features.', SC],
  harder: ['This phenomenon, called polysemanticity, can make interpreting neural networks more difficult and so we aim to understand its causes.', SC],
  mixed: ['many polysemantic neurons which appear to respond to unrelated mixtures of inputs', TM],
  superposition: ['neural networks "want to represent more features than they have neurons"', TM],
  primary: ['many neurons appear to be associated with a single "primary" feature – encoded by a relatively large weight – coupled with one or more "secondary" features encoded with smaller-magnitude weights to that neuron.', TM],
  lowerMore: ['the largest activations of that neuron were all or nearly-all associated with the presence of the "primary" feature, but that the lower-magnitude activations were much more polysemantic.', TM],
  both: ['Our third model exhibits both polysemantic and non-polysemantic neurons, often at the same time.', TM],
  earlyMlp: ['Our experience is that neurons in the first MLP layer in Transformer language models are often extremely polysemantic.', TM],
  sparsity: ['A major prediction of our model is that superposition and polysemanticity increase as sparsity increases.', TM],
  kurtosis: ['Polysemanticity is more prevalent when the inputs have higher kurtosis or sparsity', SC],
  sixThree: ['toy model with 6 features and 3 neurons', SC],
  score: ['Score an explanation of a neuron by how well it predicts activations on the given text sequences.', OAI],
  corrcoef: ['np.corrcoef(real_activations, predicted_activations)[0, 1]', OAI],
  allAtOnce: ['we want to calculate the correlation over all activations from all sequences at once rather than simply averaging per-sequence correlations.', OAI],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  toyModels: { label: 'Elhage et al., Toy Models of Superposition (Anthropic, Transformer Circuits Thread, 2022; arXiv 2209.10652)', url: 'https://transformer-circuits.pub/2022/toy_model/index.html' },
  scherlis: { label: 'Scherlis et al., Polysemanticity and Capacity in Neural Networks (arXiv 2210.01892, version 4)', url: 'https://arxiv.org/abs/2210.01892' },
  scoring: { label: 'openai/automated-interpretability, commit e4aa21bc: the scoring code', url: 'https://github.com/openai/automated-interpretability/blob/e4aa21bc8baf26ff141ccf2e6f4444dcf120193f/neuron-explainer/neuron_explainer/explanations/scoring.py' },
  explainPaper: { label: 'Bills et al., Language models can explain neurons in language models (OpenAI, 9 May 2023; page text not saved, see sources README)', url: 'https://openaipublic.blob.core.windows.net/neuron-explainer/paper/index.html' },
};

export const WORK = {
  lead: 'Use this when you have a neuron (or any single unit) and a sentence that says what it does, and you want to know whether to trust the sentence.',
  rows: [
    { want: 'Write a label you can test.', do: 'Run the model on a large, varied set of texts and save the neuron\'s value at every token. Read the strongest examples, then also read examples from the middle of its range and from random text.', check: 'If the strongest examples share one idea but the middle ones do not, call the label partial.' },
    { want: 'Score the label with a number.', do: 'Turn the label into a prediction (one where it says the neuron fires, zero elsewhere) and compute the correlation with the real values over all tokens together, not only the top ones.', check: 'Score a label you know is wrong too, so you can see what a bad score looks like.' },
    { want: 'Test that the label is a cause.', do: 'Change the input by hand (swap the word the label names) or silence the neuron, and see whether the behaviour changes the way the label predicts.', check: 'A label that predicts the neuron but not the behaviour describes a correlation only.' },
    { want: 'Handle a mixed neuron.', do: 'Do not force one sentence. Write the separate parts and score the combined label, or move to a view built from features instead of single neurons.', check: 'Compare the combined label\'s score with the best single part\'s score.' },
  ],
};

export const DEEPER = [
  { title: 'Toy Models of Superposition', url: SOURCES.toyModels.url, why: 'The setting where polysemantic neurons were shown to form on purpose, with the phase change from clean to mixed neurons as features get rarer.' },
  { title: 'Polysemanticity and Capacity in Neural Networks', url: SOURCES.scherlis.url, why: 'A second toy model that asks which features get a neuron of their own, which share, and which are dropped.' },
  { title: 'The scoring code of the neuron-explainer project', url: SOURCES.scoring.url, why: 'The exact formula for scoring a written label against real activations, in a few lines.' },
];

export function quiz() {
  const s = story(), p = s.poly, F = FEATURES;
  return [
    { q: 'A neuron\'s strongest examples all show the same idea. Does that prove its label is right?',
      a: `No. In our toy, the strongest ${TOY.top} examples of neuron ${p.i + 1} have feature ${F[p.prim]} on in ${pct(p.topShare)} of cases, yet across all ${fmtInt(p.firing)} clearly firing inputs only ${pct(p.fireShare)} have it on. The rest fire it through other features. Our arithmetic on our seeded toy.` },
    { q: `Why does a layer of ${TOY.d} neurons end up with neurons that serve several of its ${TOY.k} features?`,
      a: `${EXPR.ratio} = ${s.ratio.toFixed(0)} features per neuron. When a layer holds more features than neurons, each feature is a direction spread over several neurons, so a neuron gets a share of several features (superposition, lesson 9.10).` },
    { q: 'What does the score of a label mean, and why compute it over all tokens at once?',
      a: `It is the ${FORMULA.corr}: one means the label predicts every rise and fall. The OpenAI scoring code computes it over every activation from every sequence together, not by averaging per-sequence scores. In our toy, "feature ${F[p.prim]} alone" scores ${f2(p.corrAlone)} and the combined label (any of its ${p.nDrivers} drivers) scores ${f2(p.corrDrivers)}.` },
    { q: 'Are all neurons in a layer polysemantic?',
      a: `No. The sources describe a mix in one layer, and so does our toy: ${s.twoPlus} of its ${TOY.d} neurons have two or more drivers, while neuron ${s.mono.i + 1} has one and its label scores ${f2(s.mono.corrAlone)}. Over ${fmtInt(TOY.sweepSeeds)} seeds the picture repeats for the neurons with two or more drivers: the strongest examples beat the whole range in ${fmtInt(s.sweep.topHigher)} of ${fmtInt(s.sweep.neurons)}.` },
    { q: 'Setting one feature on by hand makes the neuron fire. What does that add to the correlation score?',
      a: `It shows cause: the feature can drive the neuron, not only go along with it. In our toy, ${p.nDrivers} of the ${TOY.k} features each fire neuron ${p.i + 1} on their own, so no single label covers it. On a real model you cannot set a feature by hand; ablation and patching (lessons 9.13, 9.14) are the tools.` },
  ];
}
