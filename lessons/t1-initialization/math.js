// Lesson 1.9, "Initialization": the single source of truth for every fact and number.
// Facts: saved files under sources/t1-initialization/ (README.txt says how each was saved).
// tests/check-t1-initialization.mjs finds every quote below, word for word, in its saved file.
export const CHECKED = '27 Nov 2026';
const D = 't1-initialization/';
const GLO = D + 'glorot-2010-aistats.txt', HE = D + 'he-2015-delving-deep-1502.01852.txt', INIT = D + 'pytorch-2.9-nn-init.txt', HFU = D + 'transformers-v4.57.0-modeling_utils.py';
const CFG = 'Qwen_Qwen3-8B-config.json';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  gMult: ['The normalization factor may therefore be important when initializing deep networks because of the multiplicative effect through layers', GLO],
  gLinear: ['We will also start by studying the linear regime.', GLO],
  gCompromise: ['As a compromise between these two constraints, we might want to have', GLO],
  gSameWidth: ['Note how both constraints are satisfied when all layers have the same width.', GLO],
  gName: ['We call it the normalized initialization', GLO],
  heAvoid: ['A proper initialization method should avoid reducing or magnifying the magnitudes of input signals exponentially.', HE],
  heKey: ['This product is the key to the initialization design.', HE],
  heLinear: ['Its derivation is based on the assumption that the activations are linear. This assumption is invalid for ReLU and PReLU.', HE],
  heStd: ['This leads to a zero-mean Gaussian distribution whose standard deviation (std) is', HE],
  heFirst: ['But the factor 1/2 does not matter if it just exists on one layer.', HE],
  ptXavier: ['Fill the input Tensor with values using a Xavier normal distribution.', INIT],
  ptModes: ["Choosing 'fan_in' preserves the magnitude of the variance of the weights in the forward pass. Choosing 'fan_out' preserves the magnitudes in the backwards pass.", INIT],
  ptGain: ['Return the recommended gain value for the given nonlinearity function.', INIT],
  hfStd: ['0.02 is the standard default value across the library', HFU],
  hfNormal: ['module.weight.data.normal_(mean=0.0, std=std)', HFU],
  cfgInit: ['"initializer_range": 0.02,', CFG],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  glorot: { label: 'Glorot and Bengio (2010), Understanding the difficulty of training deep feedforward neural networks (AISTATS)', url: 'https://proceedings.mlr.press/v9/glorot10a.html' },
  he: { label: 'He, Zhang, Ren and Sun (2015), Delving Deep into Rectifiers, arXiv 1502.01852 (v1)', url: 'https://arxiv.org/abs/1502.01852' },
  nnInit: { label: 'PyTorch 2.9 documentation, torch.nn.init', url: 'https://pytorch.org/docs/2.9/nn.init.html' },
  hfUtils: { label: 'Hugging Face Transformers v4.57.0, src/transformers/modeling_utils.py', url: 'https://github.com/huggingface/transformers/blob/v4.57.0/src/transformers/modeling_utils.py' },
  qwen: { label: 'Qwen/Qwen3-8B config.json, Hugging Face', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
};

export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const f4 = (x) => x.toFixed(4);
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
// A number in scientific notation: parts for the text (mant, exp) and the same as a string for the printed lines.
export const sciParts = (x) => { const [m, e] = x.toExponential(1).split('e'); return { mant: m, exp: Number(e) }; };
const SUP = '⁰¹²³⁴⁵⁶⁷⁸⁹⁻';
export const sci = (x) => { const { mant, exp } = sciParts(x); return `${mant} × 10${String(exp).split('').map((c) => SUP['0123456789-'.indexOf(c)]).join('')}`; };
export const sciLine = (x) => { const { mant, exp } = sciParts(x); return `${mant}e${exp < 0 ? '-' : '+'}${String(Math.abs(exp)).padStart(2, '0')}`; };

// ---- the real model's own numbers (Qwen3-8B config, saved) -------------------------------------------------------------------
export const QWEN = { hidden: 4096, inter: 12288, layers: 36, std: 0.02 };

// ---- our running example (ours, for teaching; no GPU, no PyTorch run) ---------------------------------------------------------
// A stack of equal-width layers. Signal: BATCH random vectors of WIDTH numbers with a mean square of about one.
// Weights: uniform on [-a, a] with a = std × root 3, so the weights have exactly the standard deviation we ask for.
// The numbers come from the Park-Miller generator (x = x × 48271 mod 2147483647), the same in JavaScript and Python.
export const NET = { width: 128, depth: 20, batch: 16, seed: 1 };
export const QUIZ = { fanIn: 512 };
export const SHOW = [1, 5, 10, 20];
export const SEEDS = [1, 2, 3, 4, 5, 6, 7, 8];   // other seeds, to see how much one run wobbles
export const FORMULA = {
  layer: 'mean square out = n × Var(W) × mean square in',
  product: 'after L layers: (n × Var(W)) ^ L',
  relu: 'mean square out = ½ × n × Var(W) × mean square in',
  xavier: 'Var(W) = 2 / (fan_in + fan_out)',
  he: 'Var(W) = 2 / fan_in',
  stdX: 'std = sqrt(2 / (fan_in + fan_out))',
  stdH: 'std = sqrt(2 / fan_in)',
};
export const CMD = { xavier: 'nn.init.xavier_normal_(w)', kaiming: "nn.init.kaiming_normal_(w, nonlinearity='relu')", trunc: 'nn.init.trunc_normal_(w, std=0.02)' };

// The five cases. std is a number or a function of the width n. relu: put a ReLU between layers.
export const CASES = [
  { key: 'big', name: 'std 1.0, linear', short: 'std 1.0', relu: false, std: () => 1.0 },
  { key: 'small', name: 'std 0.02, linear', short: 'std 0.02', relu: false, std: () => QWEN.std },
  { key: 'xavier', name: 'Xavier, linear', short: 'Xavier', relu: false, std: (n) => Math.sqrt(2 / (n + n)) },
  { key: 'xreLU', name: 'Xavier, ReLU', short: 'Xavier + ReLU', relu: true, std: (n) => Math.sqrt(2 / (n + n)) },
  { key: 'he', name: 'He, ReLU', short: 'He + ReLU', relu: true, std: (n) => Math.sqrt(2 / n) },
];

// Bar length for a number that spans many powers of ten: its power of ten, shifted so every bar is positive.
export const logBar = (x) => Math.log10(x) + 28;
export const pm = (x) => (x * 48271) % 2147483647;
export function run(c, seed = NET.seed) {
  const { width: n, depth: L, batch: B } = NET;
  let x = seed; const u = () => { x = pm(x); return x / 2147483647; };
  const r3 = Math.sqrt(3), std = c.std(n), a = std * r3;
  let H = []; for (let b = 0; b < B; b++) { const v = []; for (let j = 0; j < n; j++) v.push(r3 * (2 * u() - 1)); H.push(v); }
  const ms = (M) => { let s = 0; for (const v of M) for (const e of v) s += e * e; return s / (B * n); };
  const m0 = ms(H), measured = [];
  for (let k = 1; k <= L; k++) {
    const W = []; for (let i = 0; i < n; i++) { const w = []; for (let j = 0; j < n; j++) w.push(a * (2 * u() - 1)); W.push(w); }
    const Y = H.map((h) => W.map((w) => { let s = 0; for (let j = 0; j < n; j++) s += w[j] * h[j]; return s; }));
    measured.push(ms(Y));
    H = c.relu ? Y.map((y) => y.map((e) => (e > 0 ? e : 0))) : Y;
  }
  // our arithmetic: the first layer sees the raw input (no ReLU before it), every later layer sees the previous output
  const first = n * std * std, g = c.relu ? 0.5 * first : first;
  const pred = (k) => m0 * first * g ** (k - 1);
  const predicted = measured.map((_, i) => pred(i + 1)), ratios = measured.map((v, i) => v / predicted[i]);
  return { key: c.key, name: c.name, short: c.short, std, first, g, m0, measured, predicted, ratios, pred, at: (k) => measured[k - 1], ratio: (k) => measured[k - 1] / pred(k) };
}

// Our arithmetic for the real shapes: fan_in and fan_out of the two kinds of MLP matrices in Qwen3-8B.
export function qwen() {
  const { hidden: h, inter: m, std } = QWEN;
  const xav = Math.sqrt(2 / (h + m)), heIn = Math.sqrt(2 / h), fwd = Math.sqrt(1 / h);
  return {
    xav, heIn, fwd, std,
    nVarUp: h * std * std, nVarDown: m * std * std,
    widthOne: 1 / (std * std),            // the fan_in at which n × Var(W) is one for the fixed std
    pile: (h * std * std) ** QWEN.layers,
    ratioX: std / xav, ratioF: std / fwd,
  };
}

export function story() {
  const runs = {}; for (const c of CASES) runs[c.key] = run(c);
  const q = qwen();
  const last = (r) => r.at(NET.depth);
  const rat = SEEDS.map((sd) => run(CASES[4], sd).ratio(NET.depth));
  const spread = { min: Math.min(...rat), max: Math.max(...rat), below: rat.filter((v) => v < 1).length, seeds: SEEDS.length };
  return { runs, q, last, spread, n: NET.width, depth: NET.depth, batch: NET.batch };
}

// The lines the Python cell prints (the test compares them with its output).
export function lines() {
  const s = story(), out = [];
  out.push(`net: width ${NET.width}, depth ${NET.depth}, ${NET.batch} input vectors, mean square in = ${f4(s.runs.big.m0)}`);
  for (const c of CASES) {
    const r = s.runs[c.key];
    out.push(`${c.name}: std ${f4(r.std)}, n x Var(W) = ${f4(r.first)}, per layer ${f4(r.g)}`);
    out.push(`  layer ${SHOW.join(', ')} measured = ${SHOW.map((k) => sciLine(r.at(k))).join(', ')}`);
    out.push(`  layer ${SHOW.join(', ')} predicted = ${SHOW.map((k) => sciLine(r.pred(k))).join(', ')}`);
  }
  const sp = s.spread;
  out.push(`He, ReLU, ${sp.seeds} seeds: measured / predicted at layer ${NET.depth} from ${f2(sp.min)} to ${f2(sp.max)}; below one in ${sp.below} of ${sp.seeds}`);
  const q = s.q;
  out.push(`Qwen3-8B shapes: Xavier std ${f4(q.xav)}, He std ${f4(q.heIn)}, fixed std ${q.std}; n x Var(W) = ${f4(q.nVarUp)} and ${f4(q.nVarDown)}`);
  return out;
}

export const WORK = {
  lead: 'Use this when you build or port a model and want to know that its first forward pass starts with signals of a sane size.',
  rows: [
    { want: 'Know the starting scale of every layer you write.', do: 'For each weight matrix, write down its fan_in and the standard deviation you give it, and multiply fan_in by the variance.', check: 'The product should be near one for a linear layer and near two for a layer followed by ReLU, or something you can explain.' },
    { want: 'See the signal size through depth before training.', do: 'Run one batch through the fresh model and print the mean square of the activations after each block.', check: 'A steady line is fine; a line that climbs or falls by a constant factor per block is the bug this lesson describes.' },
    { want: 'Pick the rule that fits the layer.', do: 'Use the Xavier rule for layers without a rectifier and the He rule for layers followed by a ReLU-like activation, or copy the one flat standard deviation your reference model uses.', check: 'Compare your numbers with the reference model\'s config file and code rather than from memory.' },
    { want: 'Keep the initial loss honest.', do: 'Check that the first loss is close to what a model that knows nothing would score.', check: 'A huge or not-a-number first loss points at the starting scale before it points at the data.' },
  ],
};

export const DEEPER = [
  { title: 'Glorot and Bengio, deep feedforward networks', url: SOURCES.glorot.url, why: 'The paper behind Xavier initialization: the forward and backward conditions and the compromise between them.' },
  { title: 'He and co-authors, Delving Deep into Rectifiers', url: SOURCES.he.url, why: 'Why a rectifier needs twice the variance, derived step by step.' },
  { title: 'PyTorch, torch.nn.init', url: SOURCES.nnInit.url, why: 'What each built-in initializer computes, with the fan_in and fan_out modes.' },
  { title: 'Transformers, modeling_utils', url: SOURCES.hfUtils.url, why: 'The default weight initialization that Hugging Face models use when built from a config.' },
];

export function quiz() {
  const s = story(), r = s.runs, q = s.q;
  return [
    { q: 'A layer has fan_in n and weights with variance Var(W). By what factor does it scale the mean square of a signal that has no ReLU after it?',
      a: `By n × Var(W) (Glorot and Bengio start with the linear case: "${say('gLinear')}"). Over L layers the factors multiply. In our toy with std ${f2(r.small.std)} and width ${s.n}, n × Var(W) is ${f4(r.small.first)}, so after ${s.depth} layers the measured mean square was ${sci(r.small.at(s.depth))} (our arithmetic).` },
    { q: 'Why does the plain Xavier rule shrink the signal in a ReLU network?',
      a: `ReLU sets the negative half to zero, which about halves the mean square at each layer. Xavier was derived for the linear case: "${say('heLinear')}" In our toy, Xavier with ReLU gave a factor of ${f4(r.xreLU.g)} per layer, and the measured mean square after ${s.depth} layers was ${sci(r.xreLU.at(s.depth))}.` },
    { q: `What std does the He rule give for fan_in ${QUIZ.fanIn}?`,
      a: `${FORMULA.he}, so ${FORMULA.stdH}. With fan_in ${QUIZ.fanIn} that is ${f4(Math.sqrt(2 / QUIZ.fanIn))} (our arithmetic). In our toy at width ${s.n} the same rule gives ${f4(r.he.std)}; the mean square went from ${f2(r.he.m0)} at the input to ${f2(r.he.at(s.depth))} after ${s.depth} layers, with some wobble from run to run.` },
    { q: 'Qwen3-8B uses one standard deviation for its weights. What does that mean for n × Var(W) in a matrix with fan_in 4096?',
      a: `The config says initializer_range ${q.std}, and the library applies it to every linear layer. Then n × Var(W) is ${f4(q.nVarUp)} for fan_in ${QWEN.hidden} and ${f4(q.nVarDown)} for fan_in ${QWEN.inter} (our arithmetic). The same number would give ${f4(r.small.first)} at width ${s.n}. One flat std means a different product at each width.` },
    { q: 'Does the number in the config describe the weights in the downloaded Qwen3-8B?',
      a: `No. It describes where a fresh build from that config starts, before any training. Our reading of the library code: it draws every linear weight from a normal distribution with that std. The downloaded weights are the trained values.` },
  ];
}
