// Lesson 9.5, "Control tasks": the single source of truth for every fact and number.
// Facts: sources/t9-control-tasks/ (README.txt says how each was saved). The toy is ours: seeded, no model, no GPU.
// tests/check-t9-control-tasks.mjs finds every quote below, word for word, in its saved file.
export const CHECKED = '1 Dec 2026';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const HID = 4096;                         // Qwen3-8B hidden_size (sources/Qwen_Qwen3-8B-config.json)

// ---- the toy: a small world of word types ---------------------------------------------------------------------------
// Each word type has a fixed random vector. The "model" shows a probe one noisy copy of it per token. The real task is
// a rule on the first two numbers of the vector (a property the representation really holds). The control task gives
// each type a coin-flip label. The probe is a perceptron (a linear probe) that reads the first `m` numbers.
export const TOY = { types: 100, dim: 96, train: 500, test: 500, noise: 0.15, epochs: 300, widths: [2, 8, 32, 96], realDims: 2, chance: 0.5, seed: 7 };
export const RNG = { mul: 48271, mod: 2147483647 };   // Park–Miller, the same in the Python cell
let toyMemo = null;
export function toy() {
  if (toyMemo) return toyMemo;
  const T = TOY;
  let x = T.seed;
  const rnd = () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod; };
  const vec = [];
  for (let v = 0; v < T.types; v++) { const a = []; for (let d = 0; d < T.dim; d++) a.push(rnd() * 2 - 1); vec.push(a); }
  const real = vec.map((a) => (a[0] + a[1] > 0 ? 1 : -1));
  const ctl = vec.map(() => (rnd() < 0.5 ? 1 : -1));
  const tokens = (n) => { const t = []; for (let i = 0; i < n; i++) { const ty = Math.floor(T.types * rnd() * rnd()); t.push({ ty, h: vec[ty].map((c) => c + (rnd() * 2 - 1) * T.noise) }); } return t; };
  const tr = tokens(T.train), te = tokens(T.test);
  const seen = new Set(tr.map((t) => t.ty));
  const seenShare = te.filter((t) => seen.has(t.ty)).length / T.test;
  const fit = (m, lab) => {
    const w = new Array(m + 1).fill(0);
    for (let e = 0; e < T.epochs; e++) {
      let err = 0;
      for (const t of tr) {
        let s = w[m];
        for (let d = 0; d < m; d++) s += w[d] * t.h[d];
        const y = lab[t.ty];
        if (y * s <= 0) { err++; for (let d = 0; d < m; d++) w[d] += y * t.h[d]; w[m] += y; }
      }
      if (!err) break;
    }
    let c = 0;
    for (const t of te) { let s = w[m]; for (let d = 0; d < m; d++) s += w[d] * t.h[d]; if ((s > 0 ? 1 : -1) === lab[t.ty]) c++; }
    return c / T.test;
  };
  const rows = T.widths.map((m) => { const r = fit(m, real), c = fit(m, ctl); return { m, weights: m + 1, real: r, ctl: c, sel: r - c }; });
  const posReal = real.filter((y) => y > 0).length, posCtl = ctl.filter((y) => y > 0).length;
  return (toyMemo = { rows, seenShare, ceiling: seenShare + (1 - seenShare) * T.chance, posReal, posCtl });
}

// ---- published numbers: Hewitt and Liang 2019, Table 1 and section 4 (ELMo, Penn Treebank part-of-speech tagging, development set) ----
export const PAPER = {
  linear: { acc: 97.2, ctl: 71.2, sel: 26.0 },
  mlp1: { acc: 97.3, ctl: 92.8, sel: 4.5 },
  linearDrop: { acc: 97.1, ctl: 67.3, sel: 29.8 },
  mlp1Drop: { acc: 97.5, ctl: 93.4, sel: 4.1 },
  linearSmall: { acc: 97.0, ctl: 64.0, sel: 33.0 },
  mlp1Small: { acc: 97.2, ctl: 80.6, sel: 16.6 },
  layers: { elmo1: { acc: 97.2, sel: 26.0 }, elmo2: { acc: 96.6, sel: 31.4 } },
  tags: 45, dropoutP: 0.4, hidden: 10, billion: 5.5,
};

export function story() {
  const t = toy(), P = PAPER;
  const first = t.rows[0], last = t.rows[t.rows.length - 1];
  const best = t.rows.reduce((a, b) => (b.sel > a.sel ? b : a));
  return {
    t, first, last, best, hid: HID, hidWeights: HID + 1,
    gap: { mlp: P.mlp1.acc - P.mlp1.ctl, lin: P.linear.acc - P.linear.ctl },
    accGain: last.real - first.real, selLoss: first.sel - last.sel,
    layerAccDiff: P.layers.elmo1.acc - P.layers.elmo2.acc, layerSelDiff: P.layers.elmo2.sel - P.layers.elmo1.sel,
    mlpGain: P.mlp1.acc - P.linear.acc, ctlGap: P.mlp1.ctl - P.linear.ctl,
    smallGain: P.mlp1Small.sel - P.mlp1.sel,
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const pts = (x, d = 1) => `${(x * 100).toFixed(d)} points`;
export const p1 = (x) => x.toFixed(1);
export const FORMULA = { sel: 'selectivity = real accuracy − control accuracy', ceiling: 'ceiling = seen share + (1 − seen share) × chance' };
export const EXPR = {
  weights: 'weights = inputs + 1 bias',
  ceiling: `${pct(toy().seenShare)} + ${pct(1 - toy().seenShare)} × ${pct(TOY.chance, 0)} = ${pct(toy().ceiling)}`,
};

// ---- quotes: [text, file under sources/] ----
const HL = 't9-control-tasks/arxiv-1909.03368.txt';
export const Q = {
  question: ['But does this mean that the representations encode linguistic structure or just that the probe has learned the linguistic task?', HL],
  onlyProbe: ['By construction, these tasks can only be learned by the probe itself.', HL],
  selective: ['achieving high linguistic task accuracy and low control task accuracy', HL],
  anyTask: ['as long as a representation is a lossless encoding, a sufficiently expressive probe with enough training data can learn any task on top of it.', HL],
  structure: ['structure: The output for a word token is a deterministic function of the word type', HL],
  randomness: ['randomness: The output for each word type is sampled independently at random.', HL],
  ceiling: ['the ceiling on performance is the fraction of tokens in the evaluation set whose types occur in the training set', HL],
  selDef: ['Selectivity is defined as the difference between linguistic task accuracy and control task accuracy', HL],
  rowLinear: ['Linear 97.2 97.2 71.2 71.2 26.0 26.0', HL],
  rowMlp: ['MLP-1 97.3 97.3 92.8 92.8 4.5 4.5', HL],
  rowLinearDrop: ['Linear 97.1 97.1 67.3 67.3 29.8 29.8', HL],
  rowMlpDrop: ['MLP-1 97.5 97.5 93.4 93.4 4.1 4.1', HL],
  rowLinearSmall: ['Linear 97.0 97.0 64.0 64.0 33.0 33.0', HL],
  rowMlpSmall: ['MLP-1 97.2 97.2 80.6 80.6 16.6 16.6', HL],
  dropout: ['dropout, commonly used to control probe complexity, is ineffective for improving selectivity of MLPs', HL],
  small: ['constraining the hidden state dimensionality of MLPs is an effective way to encourage selectivity at little cost to linguistic task accuracy', HL],
  nonTrivial: ['finding selective MLP probes is non-trivial', HL],
  layerAcc: ['( 97.2 97.2 compared to 96.6 96.6 , for a loss of 0.6 0.6 )', HL],
  layerSel: ['31.4 31.4 compared to 26.0 26.0 , for a gain of 5.4 5.4', HL],
  layerQuestion: ['which raises the question of which layer better represents parts-of-speech', HL],
  elmo: ['We use the 5.5 billion-word pre-trained ELMo representations', HL],
  ptb: ['We use the Penn Treebank (PTB) dataset', HL],
  tags: ['so we sample from 45 behaviors', HL],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  hewitt: { label: 'Hewitt and Liang, Designing and Interpreting Probes with Control Tasks (arXiv 1909.03368, version 1, EMNLP 2019)', url: 'https://arxiv.org/abs/1909.03368' },
  qwen3Config: { label: 'Qwen3-8B config.json (hidden_size)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
};

export const WORK = {
  lead: 'Use this whenever you report that a probe finds some property in a model, and you want the number to mean something.',
  rows: [
    { want: 'Say what the probe score is worth.', do: 'Build a control task for the same inputs: give each word type a random label from the same label set, keep it fixed across the dataset, and train the same probe on it.', check: 'Report the real accuracy, the control accuracy and their difference together.' },
    { want: 'Pick a probe that is not just a lookup table.', do: 'Start with a linear probe, then try narrower or more regularised ones, and keep the one with high real accuracy and the largest gap to its control.', check: 'Compare each probe on its selectivity, not on real accuracy alone; dropout alone may not help.' },
    { want: 'Compare two layers or two models.', do: 'Run the control task on each and compare selectivity as well as accuracy.', check: 'If the layer with the higher accuracy has the lower selectivity, say that the comparison is not settled.' },
    { want: 'Check the control task is fair.', do: 'Make sure the test tokens come from word types the probe saw in training, so the control task can be learned at all.', check: 'Compute the share of test tokens whose type was seen: it caps the control accuracy.' },
    { want: 'Go from "encoded" to "used".', do: 'A good selectivity only says the probe reads the representation. To show the model relies on it, change the activation and watch the output (lesson 9.6).', check: 'Do not write "the model uses it" from a probe result alone.' },
  ],
};

export const DEEPER = [
  { title: 'Hewitt and Liang, control tasks (arXiv 1909.03368)', url: SOURCES.hewitt.url, why: 'The paper that defines control tasks and selectivity, with the full study of probe sizes, dropout, weight decay and layers.' },
  { title: 'Qwen3-8B config.json', url: SOURCES.qwen3Config.url, why: 'The model shape the course keeps using: the width of the vectors a probe would read.' },
];

export function quiz() {
  const s = story(), t = s.t;
  return [
    { q: 'A probe gets a high accuracy on a property. What else do you need before you say the model holds that property?',
      a: `A control task: the same inputs with a random label per word type, learned by the same probe. If the probe also does well there, it can just memorize word types. The paper's MLP-1 probe: ${p1(PAPER.mlp1.acc)} real, ${p1(PAPER.mlp1.ctl)} control, ${p1(PAPER.mlp1.sel)} selectivity.` },
    { q: 'How is a control task built, and why is each label a function of the word type?',
      a: `Each word type gets one random label from the real task's label set, and every token of that type gets it. So the label can only be learned by remembering the word type; there is no pattern in the representation to find.` },
    { q: `In our toy, why does the control accuracy rise from ${pct(s.first.ctl)} to ${pct(s.last.ctl)} as the probe reads more numbers?`,
      a: `A wider probe has more weights (${s.last.weights} against ${s.first.weights}), so it has room to store one random label per type for ${TOY.types} types. Real accuracy also rises, from ${pct(s.first.real)} to ${pct(s.last.real)}, but selectivity falls from ${pts(s.first.sel)} to ${pts(s.last.sel)}. This is our toy, not a model.` },
    { q: 'What caps the control accuracy on the test set?',
      a: `The share of test tokens whose word type was seen in training, plus chance on the rest (the paper's words: the ceiling). In our toy: ${EXPR.ceiling}.` },
    { q: 'A probe has high selectivity. Does that show the model uses the property?',
      a: `No. It shows the probe is reading the representation rather than memorizing types. Whether the model relies on the property needs an intervention (lesson 9.6). The paper itself leaves open which ELMo layer better represents parts of speech.` },
  ];
}
