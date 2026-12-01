// Lesson 9.14, "Activation patching": the single source of truth for every fact and number.
// Facts: sources/t9-activation-patching/ (README.txt says how each file was saved). The two toys are our own code:
// a three-node gate (the AND and OR example of the first paper) and the three-layer network of lesson 9.2.
// tests/check-t9-activation-patching.mjs finds every quote below in its saved file.
import { fmtInt } from '../chunking/math.js';
import { Mod, NET, build, vec } from '../t9-hooks/math.js';

export { fmtInt, vec };
export const CHECKED = '1 Dec 2026';

// ---- toy one: a gate. Two inputs a and b feed c; c is the only node that reaches the output. ----
// Clean input: both facts present (1, 1). Corrupt input: both absent (0, 0). The output is a score for the right answer
// minus the score for the wrong one (a "logit difference"), made from c by a linear map we chose.
export const GATE = { clean: [1, 1], corrupt: [0, 0], gain: 6, bias: -2, nodes: ['a', 'b', 'c'] };
function gateNet(kind) {
  const a = new Mod('a', (x) => x), b = new Mod('b', (x) => x);
  const c = new Mod('c', (v) => (kind === 'and' ? Math.max(0, v[0] + v[1] - 1) : Math.min(1, v[0] + v[1])));
  const run = (inp) => c.call([a.call(inp[0]), b.call(inp[1])]);
  return { a, b, c, run, mods: [a, b, c] };
}
const gateLD = (cOut) => GATE.gain * cOut + GATE.bias;
function gateCache(kind, inp) {
  const m = gateNet(kind), cache = {};
  m.mods.forEach((mod) => mod.addPost((self, args, out) => { cache[self.name] = out; }));
  m.run(inp);
  return cache;
}
// a patched run: run `inp` with node `name` overwritten by `value`, return the logit difference
function gatePatched(kind, inp, name, value) {
  const m = gateNet(kind);
  m[name].addPost(() => value);
  return gateLD(m.run(inp));
}
// the fraction of the clean-minus-corrupt gap that a patch restores (denoising) or removes (noising)
const restored = (ld, ldClean, ldCorrupt) => (ld - ldCorrupt) / (ldClean - ldCorrupt);
const broken = (ld, ldClean, ldCorrupt) => (ldClean - ld) / (ldClean - ldCorrupt);

let gateMemo;
export function gate() {
  if (gateMemo) return gateMemo;
  const r = {};
  for (const kind of ['and', 'or']) {
    const clean = gateLD(gateNet(kind).run(GATE.clean)), corrupt = gateLD(gateNet(kind).run(GATE.corrupt));
    const cc = gateCache(kind, GATE.clean), ck = gateCache(kind, GATE.corrupt);
    const den = {}, noi = {};
    for (const n of GATE.nodes) {
      den[n] = restored(gatePatched(kind, GATE.corrupt, n, cc[n]), clean, corrupt);
      noi[n] = broken(gatePatched(kind, GATE.clean, n, ck[n]), clean, corrupt);
    }
    // zero ablation of a in the clean run, for comparison
    const zeroA = broken(gatePatched(kind, GATE.clean, 'a', 0), clean, corrupt);
    r[kind] = { clean, corrupt, den, noi, zeroA, cc, ck };
  }
  return (gateMemo = r);
}
export const sc = (x) => x.toFixed(2);                      // a score shown to two places
const scs = (o) => GATE.nodes.map((n) => `${n} ${sc(o[n])}`).join(' ');

// ---- toy two: the network of lesson 9.2, swept one neuron at a time ----
export const SWEEP = { plus: 0, minus: 1, layers: ['l1', 'l2'] };    // metric: output[0] minus output[1]
const ld2 = (y) => y[SWEEP.plus] - y[SWEEP.minus];
function netCache(inp) {
  const m = build(), cache = {};
  m.mods.forEach((mod) => mod.addPost((self, args, out) => { cache[self.name] = out; }));
  m.run(inp);
  return cache;
}
function netPatched(inp, layer, idx, source) {      // idx null patches the whole layer output
  const m = build();
  m[layer].addPost((self, args, out) => (idx === null ? source.slice() : out.map((v, i) => (i === idx ? source[i] : v))));
  return ld2(m.run(inp));
}
let sweepMemo;
export function sweep() {
  if (sweepMemo) return sweepMemo;
  const r = {};
  r.clean = ld2(build().run(NET.clean)); r.corrupt = ld2(build().run(NET.corrupt)); r.gap = r.clean - r.corrupt;
  const cc = netCache(NET.clean), ck = netCache(NET.corrupt);
  r.rows = [];
  for (const L of SWEEP.layers) for (let i = 0; i < NET.width; i++) {
    r.rows.push({ layer: L, idx: i, den: restored(netPatched(NET.corrupt, L, i, cc[L]), r.clean, r.corrupt), noi: broken(netPatched(NET.clean, L, i, ck[L]), r.clean, r.corrupt) });
  }
  r.l2All = { den: restored(netPatched(NET.corrupt, 'l2', null, cc.l2), r.clean, r.corrupt), noi: broken(netPatched(NET.clean, 'l2', null, ck.l2), r.clean, r.corrupt) };
  const l2 = r.rows.filter((x) => x.layer === 'l2');
  r.l2DenSum = l2.reduce((a, x) => a + x.den, 0); r.l2NoiSum = l2.reduce((a, x) => a + x.noi, 0);
  r.over = r.rows.filter((x) => x.den > 1 || x.noi > 1).length; r.under = r.rows.filter((x) => x.den < 0 || x.noi < 0).length;
  r.zero = r.rows.filter((x) => x.den === 0 && x.noi === 0).length;
  r.hi = r.rows.reduce((a, x) => (x.den > a.den ? x : a), r.rows[0]);
  r.lo = r.rows.reduce((a, x) => (x.den < a.den ? x : a), r.rows[0]);
  r.differ = r.rows.filter((x) => sc(x.den) !== sc(x.noi)).length;
  return (sweepMemo = r);
}

// ---- why the metric matters: a patch that adds the same number of logit points, from two starting points ----
export const PROB = { add: 2, lowBase: -4, highBase: 0 };
const sigmoid = (x) => 1 / (1 + Math.exp(-x));
export function prob() {
  const p = (x) => sigmoid(x) * 100;
  const low = p(PROB.lowBase + PROB.add) - p(PROB.lowBase), high = p(PROB.highBase + PROB.add) - p(PROB.highBase);
  return { low, high, lowFrom: p(PROB.lowBase), lowTo: p(PROB.lowBase + PROB.add), highFrom: p(PROB.highBase), highTo: p(PROB.highBase + PROB.add) };
}
export const pt = (x) => x.toFixed(1);                      // percent or percentage points to one place

// ---- what a sweep costs, on GPT-2 small ----
export const GPT2 = { layers: 12, heads: 12 };              // sources/t9-hooks/gpt2-config.json: n_layer, n_head
export const SWEEPCOST = { tokens: 16, base: 2 };           // a prompt of 16 tokens is our choice; two runs make the cache and the corrupt baseline
export function cost() {
  const resid = GPT2.layers * SWEEPCOST.tokens;
  const heads = GPT2.layers * GPT2.heads * SWEEPCOST.tokens;
  return { resid, heads, all: SWEEPCOST.base + resid + heads, perPosHeads: GPT2.layers * GPT2.heads };
}

export function story() { return { g: gate(), s: sweep(), p: prob(), c: cost(), width: NET.width }; }

// The lines the Python cell prints (the test compares them).
export function pyLines() {
  const g = gate(), s = sweep(), p = prob(), c = cost();
  const rowTxt = (layer, key) => s.rows.filter((x) => x.layer === layer).map((x) => sc(x[key])).join(', ');
  return [
    `AND gate: logit difference ${g.and.clean} clean and ${g.and.corrupt} corrupt; denoise ${scs(g.and.den)}; noise ${scs(g.and.noi)}`,
    `OR gate: logit difference ${g.or.clean} clean and ${g.or.corrupt} corrupt; denoise ${scs(g.or.den)}; noise ${scs(g.or.noi)}`,
    `zero a in the clean run: the AND gate loses ${sc(g.and.zeroA)}, the OR gate loses ${sc(g.or.zeroA)}`,
    `toy network: logit difference ${s.clean} clean and ${s.corrupt} corrupt, a gap of ${s.gap}`,
    `denoise l1 [${rowTxt('l1', 'den')}], l2 [${rowTxt('l2', 'den')}]`,
    `noise l1 [${rowTxt('l1', 'noi')}], l2 [${rowTxt('l2', 'noi')}]`,
    `whole l2: denoise ${sc(s.l2All.den)}, noise ${sc(s.l2All.noi)}; the four single denoise scores add to ${sc(s.l2DenSum)}`,
    `out of range: ${s.over} of ${s.rows.length} neurons score above 1 in some direction, ${s.under} below 0; ${s.differ} differ between directions`,
    `probability: ${PROB.add} more logit points from ${PROB.lowBase} moves it ${pt(p.lowFrom)} to ${pt(p.lowTo)}, ${pt(p.low)} points; from ${PROB.highBase} it moves ${pt(p.highFrom)} to ${pt(p.highTo)}, ${pt(p.high)} points`,
    `sweep: ${c.resid} residual-stream patches, ${c.heads} head patches, ${c.all} runs in all`,
  ];
}

// ---- strings that hold digits ----
export const EXPR = {
  cleanIn: vec(NET.clean), corruptIn: vec(NET.corrupt),
  gateClean: vec(GATE.clean), gateCorrupt: vec(GATE.corrupt),
  gateMap: `${GATE.gain} × c − ${Math.abs(GATE.bias)}`,
  score: '(patched − corrupt) ÷ (clean − corrupt)',
  scoreNoise: '(clean − patched) ÷ (clean − corrupt)',
  gateAnd: 'c = max(0, a + b − 1)', gateOr: 'c = min(1, a + b)',
  netLD: `output[${SWEEP.plus}] − output[${SWEEP.minus}]`,
  gapSum: `${sweep().clean} − ${sweep().corrupt}`,
  runs: `${GPT2.layers} layers × ${SWEEPCOST.tokens} tokens`,
  headRuns: `${GPT2.layers} layers × ${GPT2.heads} heads × ${SWEEPCOST.tokens} tokens`,
  sig: `1 ÷ (1 + e^−x)`,
};
export const FORMULA = { sweep: 'layers × heads × tokens' };

// ---- quotes: [text, file under sources/] ----
const D = 't9-activation-patching/', HN = D + 'arxiv-2404.15255.txt', ZN = D + 'arxiv-2309.16042.txt';
export const Q = {
  what: ['Activation patching (also referred to as Interchange Intervention, Causal Tracing, Resample Ablation, or Causal Mediation Analysis) is the technique of replacing internal activations of a neural net.', HN],
  ablation: ['Ablation is the common technique of zeroing out activations. Activation patching is more targeted and controlled: We replace activations with other activations rather than zeroing them out.', HN],
  threeRuns: ['it involves 3 forward passes of the model', ZN],
  cleanRun: ['on a clean prompt while caching the latent activations', ZN],
  patchRun: ['on the corrupted prompt but replacing the activation of a specific model component by its clean cache', ZN],
  restore: ['Intuitively, corruption hurts model performance while patching restores it.', ZN],
  sensitivity: ['A positive patching result implies you have found activations dealing with the difference between the clean and corrupt prompt', HN],
  narrow: ['As a rule of thumb you want to choose small (narrow) variations for exploratory patching', HN],
  gn: ['We are concerned that GN corruption puts the model off distribution by introducing noise never seen during training.', ZN],
  str: ['we recommend STR whenever possible', ZN],
  normal: ['where 1 corresponds to fully restored performance and 0 to the corrupted run performance', ZN],
  denoise: ['We observe which patch restores the clean-prompt behaviour, i.e. patching which activations were sufficient to restore the behaviour.', HN],
  noise: ['We observe which patch breaks the clean-prompt behaviour, i.e. patching which activations were necessary to maintain for the behaviour.', HN],
  mirrors: ['these two directions can be very different, and are not just symmetric mirrors of each other', HN],
  andDen: ['Denoising either A or B has no effect on the output, only denoising C restores the output.', HN],
  andNoi: ['Noising either A or B has an effect, as well as noising C.', HN],
  orNoi: ['noising A still leaves B at the clean (correct) baseline, and vice versa', HN],
  seen: ['If you patch component A in layer N, it has seen clean versions of every component in layers 0 to N-1.', HN],
  backup: ['Despite the name mover heads being important, if we ablate them then, due to backup heads compensating, the name movers look less important.', HN],
  negative: ['attention heads that consistently negatively affected performance, and noising them would increase performance', HN],
  logitDiff: ['Where they disagree, we personally trust logit difference (or equivalently logprob difference) the most.', HN],
  probNonlinear: ['a model component adding +2 to a given logit can create a 1 or 40 percentage point probability increase, just depending on what the baseline was', HN],
  probAvoid: ['We generally recommend avoiding using probability as the metric, given that it may fail to detect negative model components.', ZN],
  falsePos: ['any patch that indiscriminately damages the model and gets it closer to uniform will damage the incorrect answer logprob and so boost the logit diff', HN],
  exploratory: ['In exploratory patching we typically patch components one at a time, often in a sweep over the model (layers, positions, model components).', HN],
  lowGran: ['you want to start with low-granularity patching (e.g. residual stream patching), then increase granularity, and finally use path patching to test which components interact with each other', HN],
  scope: ['activation patching is always based on prompt distributions, and does not make statements for model behaviour outside these specific distributions', HN],
  minimal: ['We typically make no claims that we have found the smallest such collection of components, we only test that this collection is sufficient.', HN],
  zeroMeaning: ['there is no special meaning to activations being zero', HN],
  window: ['one should be aware of the possibility of multiple layers working together', ZN],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  hn: { label: 'Heimersheim and Nanda, "How to use and interpret activation patching" (arXiv 2404.15255, version 1, 23 Apr 2024)', url: 'https://arxiv.org/abs/2404.15255v1' },
  zn: { label: 'Zhang and Nanda, "Towards Best Practices of Activation Patching in Language Models: Metrics and Methods" (arXiv 2309.16042, version 2, 17 Jan 2024)', url: 'https://arxiv.org/abs/2309.16042v2' },
  gpt2: { label: 'openai-community/gpt2 config.json (Hugging Face, revision 607a30d7)', url: 'https://huggingface.co/openai-community/gpt2/blob/607a30d783dfa663caf39e06633721c8d4cfcd7e/config.json' },
};

export const WORK = {
  lead: 'Use this when you want to find which part of a model carries one specific fact or behaviour, by copying a value from one run into another.',
  rows: [
    { want: 'Set up the pair of inputs.', do: 'Write a clean prompt and a corrupted prompt that differ in one thing only (one name, one number), with the same length and grammar. Say in words what the pair changes and what it leaves alone.', check: 'Run both. The model must give the right answer on the clean one and a different answer on the corrupted one, or there is nothing to restore.' },
    { want: 'Pick a metric and its two ends.', do: 'Use the score for the right answer minus the score for the wrong answer (logit difference). Record it for the clean run and the corrupted run before any patch.', check: 'The clean value must be well above the corrupted one. A patch that lands outside the two ends is a finding to read, not an error to clip.' },
    { want: 'Run a sweep in both directions.', do: 'Copy each saved value, one component at a time, into the other run: clean into corrupt (denoising) and corrupt into clean (noising). Start with coarse parts such as a layer\'s residual stream, then go finer.', check: 'Patch every component with its own source value as a control: the result must equal the unpatched run exactly.' },
    { want: 'Read the two maps together.', do: 'Our reading: a part that scores high only when denoising may be sufficient but replaceable; high only when noising may be necessary but not alone enough. Write down which direction each claim came from.', check: 'List the parts that scored high in one direction and near zero in the other, and test those next with a different pair of prompts.' },
    { want: 'Check the metric does not mislead.', do: 'Compute the logit difference and also the two logits on their own, or the probability, for the top few components.', check: 'If the logit difference rose because the wrong answer fell and the right one did not rise, treat the result as a damaged model, not a restored one.' },
  ],
};

export const DEEPER = [
  { title: 'How to use and interpret activation patching', url: SOURCES.hn.url, why: 'The practical guide: noising against denoising, the AND and OR example, how to choose the corrupted prompt, and the pitfalls of each metric. Read sections two to four.' },
  { title: 'Towards Best Practices of Activation Patching', url: SOURCES.zn.url, why: 'Tests how the choice of corruption method and metric changes the result on real language models, and gives recommendations. Read the discussion section first.' },
  { title: 'GPT-2 config.json', url: SOURCES.gpt2.url, why: 'Where the layer and head counts for the sweep cost come from.' },
];

export function quiz() {
  const s = story(), g = s.g, w = s.s, p = s.p, c = s.c;
  return [
    { q: 'What is the difference between denoising and noising, and which one asks whether a part is sufficient?',
      a: `Denoising copies a value from the clean run into the corrupted run and asks what gets restored: it tests whether that value is sufficient. Noising copies a value from the corrupted run into the clean run and asks what breaks: it tests whether the value is necessary.` },
    { q: `In our AND gate (${EXPR.gateAnd}), which nodes does denoising find, and which does noising find?`,
      a: `Denoising: only ${GATE.nodes[2]}, scoring ${sc(g.and.den.c)}; ${GATE.nodes[0]} scores ${sc(g.and.den.a)} and ${GATE.nodes[1]} scores ${sc(g.and.den.b)}. Noising: all three, ${sc(g.and.noi.a)}, ${sc(g.and.noi.b)} and ${sc(g.and.noi.c)}. Breaking either input breaks the AND, but restoring one input still leaves the other corrupt.` },
    { q: 'A patch scores more than one on a normalised scale. Is that a mistake?',
      a: `Not by itself. In our toy network ${w.over} of ${w.rows.length} neurons scored above one in at least one direction and ${w.under} below zero (the best denoising score was ${sc(w.hi.den)}). The clean-minus-corrupt gap is only ${w.gap}, and a single value can move the answer by more than that, in either direction. It means this part pushes the metric further than the whole difference between the two inputs does.` },
    { q: `A patch adds ${PROB.add} logit points to the right answer. How many percentage points of probability is that?`,
      a: `It depends on where you start (our arithmetic, two answers only). From a logit difference of ${PROB.lowBase} the probability goes from ${pt(p.lowFrom)} to ${pt(p.lowTo)} percent, ${pt(p.low)} points. From ${PROB.highBase} it goes from ${pt(p.highFrom)} to ${pt(p.highTo)} percent, ${pt(p.high)} points. The same patch looks nearly four times as big on probability in the second case.` },
    { q: `How many patched runs does a sweep over every head and every position of GPT-2 small take, for a prompt of ${SWEEPCOST.tokens} tokens?`,
      a: `${FORMULA.sweep}: ${EXPR.headRuns} = ${fmtInt(c.heads)} patched runs. With the ${fmtInt(c.resid)} residual-stream patches and the ${SWEEPCOST.base} baseline runs, ${fmtInt(c.all)} runs. Our arithmetic; the prompt length is our choice and we ran none of them.` },
  ];
}
