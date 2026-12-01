// Lesson 9.10, "Features and superposition": the single source of truth for every fact and number.
// Facts: the saved files under sources/t9-features-superposition/ (README.txt says how each was made) and sources/Qwen_Qwen3-8B-config.json.
// tests/check-t9-features-superposition.mjs finds every quote below, word for word, in its saved file.
// The two demos are our own arithmetic with hand-set layouts. Nothing was trained and nothing ran on a GPU.

export const CHECKED = '1 Dec 2026';
export const PAPER = { year: 2022 };
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell

// Qwen3-8B's own shapes (config.json, saved in sources/).
// Qwen3-8B config.json (sources/Qwen_Qwen3-8B-config.json): hidden_size and intermediate_size. The page runs in a browser,
// so the values are written here and the test checks them against the saved file.
export const QW = { hidden: 4096, mlp: 12288 };

// ---- demo 1: random directions are almost at right angles -----------------------------------------------------------------
export const GEOM = { vectors: 40, dims: [3, 64, QW.hidden], seed: 11 };
function makeRng(seed) { let x = seed; return () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod; }; }
// a bell-shaped number from twelve uniform ones (no log or cos, so JS and Python agree to the last bit)
const bell = (r) => { let t = 0; for (let k = 0; k < 12; k++) t += r(); return t - 6; };
let geomMemo = null;
export function geom() {
  if (geomMemo) return geomMemo;
  const r = makeRng(GEOM.seed);
  return (geomMemo = GEOM.dims.map((d) => {
    const vs = [];
    for (let i = 0; i < GEOM.vectors; i++) {
      const v = []; let n = 0;
      for (let j = 0; j < d; j++) { const g = bell(r); v.push(g); n += g * g; }
      const len = Math.sqrt(n); vs.push(v.map((g) => g / len));
    }
    let sum = 0, max = 0, pairs = 0;
    for (let i = 0; i < vs.length; i++) for (let j = i + 1; j < vs.length; j++) {
      let dot = 0; for (let k = 0; k < d; k++) dot += vs[i][k] * vs[j][k];
      const a = Math.abs(dot); sum += a; if (a > max) max = a; pairs++;
    }
    const mean = sum / pairs;
    return { d, pairs, mean, max, ref: 1 / Math.sqrt(d), ratio: mean * Math.sqrt(d) };
  }));
}

// ---- demo 2: five features in two dimensions, two hand-set layouts ---------------------------------------------------------
// x has FEATURES entries; each is 0 with probability S, else uniform on [0,1] (the paper's data). Output: ReLU(W^T W x + b).
export const TOY = { features: 5, dims: 2, samples: 1000, seed: 7, sparsities: [0, 0.3, 0.8, 0.95], scaleSteps: 14, biasSteps: 19 };
const scaleAt = (j) => (2 + j) / 10;            // 0.2 .. 1.5
const biasAt = (j) => (j - 8) / 20;             // -0.4 .. 0.5
export const GRID = { scaleFrom: scaleAt(0), scaleTo: scaleAt(TOY.scaleSteps - 1), biasFrom: biasAt(0), biasTo: biasAt(TOY.biasSteps - 1) };
export const pentagon = () => Array.from({ length: TOY.features }, (_, i) => [Math.cos(2 * Math.PI * i / TOY.features), Math.sin(2 * Math.PI * i / TOY.features)]);
const dedicated = () => [[1, 0], [0, 1], [0, 0], [0, 0], [0, 0]];
let toyMemo = null;
export function toy() {
  if (toyMemo) return toyMemo;
  const r = makeRng(TOY.seed), N = TOY.features, pent = pentagon(), ded = dedicated();
  // g[i] for one sample: w_i . (sum_j w_j x_j)
  const gOf = (W, v) => { let h0 = 0, h1 = 0; for (let j = 0; j < N; j++) { h0 += W[j][0] * v[j]; h1 += W[j][1] * v[j]; } return W.map((w) => w[0] * h0 + w[1] * h1); };
  const rows = TOY.sparsities.map((S) => {
    const data = [];
    for (let k = 0; k < TOY.samples; k++) { const v = []; for (let i = 0; i < N; i++) { const a = r(), u = r(); v.push(a < S ? 0 : u); } data.push(v); }
    // dedicated: features 0 and 1 get their own axis; the other three are set to their mean (1-S)/2 through the bias
    const mean = (1 - S) / 2, B = [0, 0, mean, mean, mean];
    let ld = 0;
    for (const v of data) { const g = gOf(ded, v); for (let i = 0; i < N; i++) { const o = Math.max(0, g[i] + B[i]); ld += (v[i] - o) ** 2; } }
    ld /= TOY.samples;
    // pentagon: one shared scale c and one shared bias b searched on a grid; with and without the ReLU
    const gs = data.map((v) => gOf(pent, v));
    let best = { relu: [Infinity], lin: [Infinity] };
    for (let a = 0; a < TOY.scaleSteps; a++) for (let b = 0; b < TOY.biasSteps; b++) {
      const c2 = scaleAt(a) * scaleAt(a), bias = biasAt(b);
      let lr = 0, ll = 0;
      for (let k = 0; k < TOY.samples; k++) for (let i = 0; i < N; i++) {
        const o = c2 * gs[k][i] + bias, x = data[k][i];
        lr += (x - Math.max(0, o)) ** 2; ll += (x - o) ** 2;
      }
      lr /= TOY.samples; ll /= TOY.samples;
      if (lr < best.relu[0]) best.relu = [lr, scaleAt(a), bias];
      if (ll < best.lin[0]) best.lin = [ll, scaleAt(a), bias];
    }
    return { S, density: 1 - S, both: (1 - S) * (1 - S), dedicated: ld, pentRelu: best.relu[0], pentLin: best.lin[0], pentScale: best.relu[1], pentBias: best.relu[2],
      pentWins: best.relu[0] < ld, linWins: best.lin[0] < ld };
  });
  return (toyMemo = rows);
}

export function story() {
  const g = geom(), t = toy();
  const pent = pentagon();
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1];
  const cosNear = dot(pent[0], pent[1]), cosFar = dot(pent[0], pent[2]);
  const first = t[0], last = t[t.length - 1], mid = t[2];
  return {
    cosFarAbs: Math.abs(cosFar), qw: QW, mlpRatio: QW.mlp / QW.hidden, g, t, cosNear, cosFar,
    extra: TOY.features - TOY.dims, perDim: TOY.features / TOY.dims,
    first, mid, last, dedDense: first.dedicated, dropped: TOY.features - TOY.dims,
    droppedLoss: (TOY.features - TOY.dims) / 12,
    gainLast: last.dedicated / last.pentRelu,
    linWinsAny: t.some((r) => r.linWins),
    gains: t.map((r) => r.dedicated / r.pentRelu), denseTie: Math.max(Math.abs(t[0].dedicated / t[0].pentRelu - 1), Math.abs(t[1].dedicated / t[1].pentRelu - 1)),
    lowSparse: { S: t[1].S, density: t[1].density },
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const fmtInt = (x) => Math.round(x).toLocaleString('en-US');
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const f4 = (x) => x.toFixed(4);
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const FORMULA = {
  model: 'output = ReLU(Wᵀ W x + b)',
  loss: 'sum over features of importance × (x − output)²',
  cos: 'cosine = dot product of two unit-length arrows',
  both: 'chance both are on = (1 − S) × (1 − S)',
  typical: 'typical cosine ≈ 1 ÷ √(dimensions)',
};
export const EXPR = {
  mlp: `${fmtInt(QW.mlp)} ÷ ${fmtInt(QW.hidden)}`,
  perDim: `${TOY.features} features ÷ ${TOY.dims} dimensions`,
  dropped: `${TOY.features - TOY.dims} dropped features × 1/12`,
};

// ---- quotes: [text, file under sources/] ----
const D = 't9-features-superposition/', TM = D + 'toy-models-of-superposition.txt', AB = D + 'arxiv-2209.10652-abstract.txt';
export const Q = {
  abstract: ['arising as a result of models storing additional sparse features in "superposition."', AB],
  hypothesis: ['neural networks "want to represent more features than they have neurons"', TM],
  almost: ["Although it's only possible to have n orthogonal vectors in an n-dimensional space", TM],
  interf: ['one feature activating looks like other features slightly activating', TM],
  sparsityCost: ['sparsity greatly reduces the costs since sparse features are rarely active to interfere with each other', TM],
  sparseDef: ['many features seem to be sparse in the sense that they only rarely occur.', TM],
  direction: ['each column W_i corresponds to the direction in the lower-dimensional space that represents a feature x_i.', TM],
  data: ['We let x_i=0 with probability S_i, but it is otherwise uniformly distributed between [0,1].', TM],
  loss: ['weighted mean squared error weighted by the feature importances', TM],
  reluKey: ['This turns out to be critical to whether superposition occurs.', TM],
  linear: ['the linear model always learns the top-m most important features, analogous to learning the top principal components.', TM],
  needSparse: ['sparsity is necessary for superposition to occur', TM],
  notLearned: ['the feature may simply not be learned', TM],
  inSuper: ['the feature may be learned, and represented in superposition', TM],
  dedicatedDim: ['the model may represent a feature with a dedicated dimension', TM],
  sharp: ['The transitions between these three outcomes seem sharp.', TM],
  mono: ['Monosemantic neurons do exist in some regimes! Polysemantic neurons exist in others.', TM],
  firstMlp: ['neurons in the first MLP layer in Transformer language models are often extremely polysemantic.', TM],
  unclear: ["it's very unclear what to generalize to real networks.", TM],
  generalize: ['some of the phenomena we observe (superposition, monosemantic vs polysemantic neurons, perhaps the relationship to adversarial examples) are likely to generalize, while other phenomena (especially the geometry and learning dynamics results) are much more uncertain.', TM],
  enormous: ['There are an enormous number of potentially useful features a model might represent.', TM],
  biasNoise: ['it allows models to discard small amounts of noise.', TM],
  toyOnly: ['Our toy models are simple ReLU networks', TM],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  toy: { label: 'Elhage et al., Toy Models of Superposition (Transformer Circuits, 2022)', url: 'https://transformer-circuits.pub/2022/toy_model/index.html' },
  arxiv: { label: 'The same paper on arXiv (2209.10652)', url: 'https://arxiv.org/abs/2209.10652' },
  qwen3Config: { label: 'Qwen3-8B config.json (hidden size, MLP width)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
};

export const WORK = {
  lead: 'Use this when someone says "this neuron means X" or "the model stores feature Y here" and you want to know how far that can be trusted.',
  rows: [
    { want: 'Judge a claim that one neuron stands for one idea.', do: 'Ask first how rare the idea is and how many ideas the layer has to hold; many rare ideas in few dimensions is where the toy model predicts shared neurons.', check: 'Look at what else makes the neuron fire, not only its top examples.' },
    { want: 'Think of a feature as a direction, not a neuron.', do: 'Write the feature as an arrow in the layer\'s space and ask which neurons it points along and which other arrows it leans on.', check: 'Compute the cosine between two feature arrows: near zero means little interference.' },
    { want: 'Say how much interference a layout costs.', do: 'Count how often two features are on together: for independent features it is the product of their chances, so rarer features interfere much less.', check: 'Re-run the lesson\'s demo with another sparsity and see which layout wins.' },
    { want: 'Avoid over-claiming from the toy model.', do: 'Quote the paper\'s own limit: its toy models are small ReLU networks, and what carries over to real networks is open.', check: 'Write "in the toy model" beside every result that comes from it.' },
  ],
};

export const DEEPER = [
  { title: 'Toy Models of Superposition', url: SOURCES.toy.url, why: 'The full paper: the setup, the phase change, the shapes features take, and what the authors say about real models.' },
  { title: 'The abstract on arXiv', url: SOURCES.arxiv.url, why: 'The authors\' own short summary and the version history of the paper.' },
  { title: 'Qwen3-8B config', url: SOURCES.qwen3Config.url, why: 'The sizes used in this lesson: the width of the residual stream and of the MLP.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'What does it mean to say a layer stores more features than it has dimensions?',
      a: `Each feature is an arrow in the layer's space, and the arrows are almost, not exactly, at right angles. In our demo ${EXPR.perDim} = ${s.perDim.toFixed(1)} features per dimension.` },
    { q: 'Why do sparse features make this cheap?',
      a: `Two features only disturb each other when both are on. For independent features, ${FORMULA.both}. At our sparsity of ${s.mid.S}, a feature is on for ${pct(s.mid.density)} of inputs, so two are on together ${pct(s.mid.both, 1)} of the time.` },
    { q: 'In our demo, what happens to the five-arrow layout as features get rarer?',
      a: `When features are always on (sparsity ${s.first.S}) it is no better than two dedicated features: loss ${f3(s.first.pentRelu)} against ${f3(s.first.dedicated)}. At sparsity ${s.last.S} it wins: ${f3(s.last.pentRelu)} against ${f3(s.last.dedicated)}, ${times(s.gainLast)} lower. Our hand-set layouts, not a trained network.` },
    { q: 'Why does the paper put a ReLU on the output?',
      a: `The paper says it is critical to whether superposition occurs. In our demo the same five arrows with a plain linear output never beat the two dedicated features; with the ReLU they win once features are rare.` },
    { q: 'Does the toy model show that real language models work this way?',
      a: `No. The paper itself says it is very unclear what to generalize to real networks. It expects superposition and shared neurons to carry over more than the geometry and learning results.` },
  ];
}
