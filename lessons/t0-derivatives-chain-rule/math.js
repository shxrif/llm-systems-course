// Lesson 0.3, "Derivatives and the chain rule": the single source of truth for every fact and number.
// Facts: saved files under sources/t0-derivatives-chain-rule/ (README.txt says how each was saved) and the Qwen3-8B config and weight index.
// tests/check-t0-derivatives-chain-rule.mjs finds every quote below, word for word, in its saved file.
export const CHECKED = '27 Nov 2026';
const D = 't0-derivatives-chain-rule/';
const AD = D + 'baydin2015-autodiff-survey-1502.05767.txt', MECH = D + 'pytorch-2.9-autograd-mechanics.txt', GC = D + 'pytorch-2.9-gradcheck-mechanics.txt';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  chainAD: ['combining the derivatives of the constituent operations through the chain rule gives the derivative of the overall composition.', AD],
  numBad: ['numerical differentiation is simple to implement but can be highly inaccurate due to round-off and truncation errors', AD],
  numScale: ['it scales poorly for gradients, rendering it inappropriate for machine learning where gradients with respect to millions of parameters are commonly needed.', AD],
  center: ['where the first-order errors cancel and one effectively moves the truncation error from first-order to second-order', AD],
  reverse: ['An important advantage of the reverse mode is that it is significantly less costly to evaluate (in terms of operation count) than the forward mode for functions with a large number of inputs.', AD],
  overhead: ['automatic differentiation (lower left) is as accurate as symbolic differentiation with only a constant factor of overhead', AD],
  backprop: ['The required gradient is obtained by the backward propagation of the sensitivity of the objective value at the output', AD],
  graph: ['giving you a directed acyclic graph whose leaves are the input tensors and roots are the output tensors.', MECH],
  trace: ['By tracing this graph from roots to leaves, you can automatically compute the gradients using the chain rule.', MECH],
  gcBoth: ['The analytical version uses our backward mode AD while the numerical version uses finite difference.', GC],
  gcCentral: ['We use the “central difference” for better numerical properties', GC],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  baydin: { label: 'Baydin et al., Automatic Differentiation in Machine Learning: a Survey (arXiv 1502.05767)', url: 'https://arxiv.org/abs/1502.05767' },
  autograd: { label: 'PyTorch 2.9 documentation, Autograd mechanics', url: 'https://pytorch.org/docs/2.9/notes/autograd.html' },
  gradcheck: { label: 'PyTorch 2.9 documentation, Gradcheck mechanics', url: 'https://pytorch.org/docs/2.9/notes/gradcheck.html' },
  qwen3Config: { label: 'Qwen3-8B config.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
  qwen3Index: { label: 'Qwen3-8B model.safetensors.index.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/model.safetensors.index.json' },
};

export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const f4 = (x) => x.toFixed(4);
// 1.23e-5 style, the same text as the Python cell prints (it pads the exponent, so we do too)
export const sci = (x) => { const [m, e] = x.toExponential(2).split('e'); const sg = e[0], d = e.slice(1); return `${m}e${sg}${d.length < 2 ? '0' + d : d}`; };
export const times = (x, d = 1) => `${x.toFixed(d)}×`;

// ---- our running example: a chain of four small steps (ours, for teaching; not from any model) ---------------------------
// a = w1 × x ; s = a × a ; o = w2 × s ; loss = (o - t)². Only + and ×, so JavaScript and Python give the same digits.
export const CH = { x: 2, w1: 0.6, w2: 0.75, t: 1.5 };
export const NUDGE = 0.01;                  // the nudge to w1 in the opening
export const RATIO = { a: 1.2, nudges: [0.1, 0.01, 0.001] };   // slope of s = a × a at a = 1.2, as a ratio of nudges
export const HS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];       // step sizes are one over ten to this power
export const SHOW = [2, 4, 6, 8, 12];
export const DEEP = { factors: [0.9, 1.1], layers: 36 };           // layers = num_hidden_layers in Qwen3-8B's config.json
export const QW = { layers: 36, bytes: 16381470720, bytesPer: 2 }; // config.json; model.safetensors.index.json total_size; BF16
export const hOf = (k) => 1 / Math.pow(10, k);
export const hText = (k) => `1e-${k}`;

export function run(w1 = CH.w1, w2 = CH.w2) {
  const a = w1 * CH.x, s = a * a, o = w2 * s, e = o - CH.t, L = e * e;
  return { a, s, o, e, L };
}
export const FORMULA = {
  slope: 'slope = change in output ÷ change in input',
  chain: 'dL/dw1 = dL/do × do/ds × ds/da × da/dw1',
  square: 'd(a × a)/da = 2 × a',
  fwd: 'slope ≈ (f(w + h) − f(w)) / h',
  cen: 'slope ≈ (f(w + h) − f(w − h)) / (2 × h)',
  steps: 'a = w1 × x;  s = a × a;  o = w2 × s;  loss = (o − t) × (o − t)',
  deep: 'nudge after n layers = factor^n × nudge',
};
export const EXPR = {
  chain: '',      // filled below
  params: `${fmtInt(QW.bytes)} ÷ ${QW.bytesPer}`,
};
export const CMD = { cmdGrad: 'torch.autograd.gradcheck', backward: 'loss.backward()' };

export function story() {
  const r = run(), { a, s, o, e, L } = r;
  const local = { dLdo: 2 * e, dods: CH.w2, dsda: 2 * a, dadw: CH.x };
  const slope = local.dLdo * local.dods * local.dsda * local.dadw;
  const slopeW2 = local.dLdo * s;
  const near = run(CH.w1 + NUDGE);
  const moved = near.L - L, predicted = slope * NUDGE;
  // how far the nudge travels: change at each stage (ours: re-run with the nudged w1)
  const travel = { a: near.a - a, s: near.s - s, o: near.o - o, L: moved };
  const ratios = RATIO.nudges.map((d) => ({ d, ratio: ((RATIO.a + d) * (RATIO.a + d) - RATIO.a * RATIO.a) / d }));
  const exact = 2 * RATIO.a;
  const fd = HS.map((k) => {
    const h = hOf(k);
    const fwd = (run(CH.w1 + h).L - L) / h;
    const cen = (run(CH.w1 + h).L - run(CH.w1 - h).L) / (2 * h);
    return { k, h, fwdErr: Math.abs(fwd - slope), cenErr: Math.abs(cen - slope) };
  });
  const bestF = fd.reduce((u, v) => (v.fwdErr < u.fwdErr ? v : u)), bestC = fd.reduce((u, v) => (v.cenErr < u.cenErr ? v : u));
  const deep = DEEP.factors.map((f) => ({ f, after: Math.pow(f, DEEP.layers) }));
  const params = QW.bytes / QW.bytesPer;
  return { r, local, slope, slopeW2, moved, predicted, travel, ratios, exact, fd, bestF, bestC, deep, params, layers: DEEP.layers, nudge: NUDGE };
}
EXPR.chain = (() => { const s = story().local; return `${s.dLdo.toFixed(2)} × ${s.dods.toFixed(2)} × ${s.dsda.toFixed(2)} × ${s.dadw.toFixed(2)}`; })();

// The lines the Python cell prints (the test compares them with its output).
export function lines() {
  const s = story(), { a, s: sq, o, L } = s.r, l = s.local;
  const out = [];
  out.push(`forward: a = ${a.toFixed(2)}, s = ${sq.toFixed(2)}, o = ${o.toFixed(2)}, loss = ${f4(L)}`);
  out.push(`local slopes: dL/do = ${f4(l.dLdo)}, do/ds = ${f4(l.dods)}, ds/da = ${f4(l.dsda)}, da/dw1 = ${f4(l.dadw)}`);
  out.push(`chain rule: dL/dw1 = ${f4(s.slope)}, dL/dw2 = ${f4(s.slopeW2)}`);
  out.push(`nudge w1 by ${NUDGE}: loss moves by ${f4(s.moved)}; slope x nudge predicts ${f4(s.predicted)}`);
  s.ratios.forEach((x) => out.push(`nudge ${x.d} at a = ${RATIO.a}: ratio ${f3(x.ratio)} (slope ${f3(s.exact)})`));
  s.fd.forEach((x) => out.push(`h = ${hText(x.k)}: forward error ${sci(x.fwdErr)}, central error ${sci(x.cenErr)}`));
  s.deep.forEach((x) => out.push(`${s.layers} layers at ${x.f} each: ${f4(x.after)}`));
  out.push(`Qwen3-8B numbers: ${fmtInt(s.params)}`);
  return out;
}

export const WORK = {
  lead: 'Use this when you write or debug a training step and need to trust a gradient, or read a model\'s code and meet loss.backward().',
  rows: [
    { want: 'Check that a hand-written gradient is right.', do: 'Compare it with a central-difference estimate (nudge up, nudge down, divide), as PyTorch\'s gradcheck does, using a step that is neither huge nor tiny.', check: 'Try two step sizes a few orders of magnitude apart; the agreement should be best in the middle and worse at both ends.' },
    { want: 'Find out why a deep model trains badly from the start.', do: 'Look at how much a nudge shrinks or grows as it passes each layer; a per-layer factor below one vanishes, above one blows up.', check: 'Print the size of the gradient at the first and last layers and compare them.' },
    { want: 'Get the slope with respect to many weights cheaply.', do: 'Use automatic differentiation (loss.backward()) rather than nudging each weight; it reuses the shared part of every chain.', check: 'On a tiny model, compare the autograd gradient with a nudge estimate for a few weights.' },
    { want: 'Know what each step of your function contributes.', do: 'Write the function as small steps and list each step\'s local slope; the full slope is their product.', check: 'Multiply the local slopes and compare with a numerical estimate.' },
  ],
};

export const DEEPER = [
  { title: 'Automatic Differentiation in Machine Learning: a Survey (arXiv 1502.05767)', url: SOURCES.baydin.url, why: 'The chain rule on a computation graph, forward and reverse mode, and why nudging every input does not scale.' },
  { title: 'PyTorch, Autograd mechanics', url: SOURCES.autograd.url, why: 'How PyTorch records the graph while it runs the steps and walks it backward.' },
  { title: 'PyTorch, Gradcheck mechanics', url: SOURCES.gradcheck.url, why: 'How PyTorch checks a gradient against a nudge estimate with a central difference.' },
];

export function quiz() {
  const s = story(), l = s.local;
  return [
    { q: 'What is a derivative, in plain words?',
      a: `The ratio of how much the output moves to how much the input was nudged, for a very small nudge. In our example at a = ${RATIO.a}, squaring gives ratios ${s.ratios.map((x) => f3(x.ratio)).join(', ')} for nudges ${RATIO.nudges.join(', ')}, closing in on ${f3(s.exact)} (that is, 2 × ${RATIO.a}).` },
    { q: 'How does the chain rule give dL/dw1 in our example?',
      a: `Multiply the local slopes of the four steps: ${EXPR.chain} = ${f3(s.slope)}. So a nudge to w1 of ${NUDGE} moves the loss by about ${f4(s.predicted)}; the real change was ${f4(s.moved)}.` },
    { q: 'Why is the nudge estimate bad at a very small step?',
      a: `The computer rounds every number, and dividing a tiny difference by a tiny step magnifies that rounding. In our run the forward estimate was best at a step of ${hText(s.bestF.k)} (error ${sci(s.bestF.fwdErr)}) and worse at ${hText(s.fd[s.fd.length - 1].k)} (error ${sci(s.fd[s.fd.length - 1].fwdErr)}), our arithmetic.` },
    { q: `Why is nudging each weight not used to train Qwen3-8B?`,
      a: `Each nudge needs another full forward run, and the model has ${fmtInt(s.params)} numbers (${EXPR.params}, from its weight index; BF16 is ${QW.bytesPer} bytes each). Reverse mode gets all the slopes from one backward pass. Baydin et al. say it is "significantly less costly" for functions with many inputs.` },
    { q: `If every one of ${s.layers} layers multiplied a nudge by ${DEEP.factors[0]}, what would be left at the start?`,
      a: `${DEEP.factors[0]} to the power ${s.layers} = ${f4(s.deep[0].after)}: the nudge nearly vanishes. At ${DEEP.factors[1]} per layer it would grow to ${f2(s.deep[1].after)}. (Our toy: real layers do not all use one factor.)` },
  ];
}
