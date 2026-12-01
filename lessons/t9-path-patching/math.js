// Lesson 9.15, "Path patching": the single source of truth for every fact and number.
// Facts: the saved files under sources/ (sources/t9-path-patching/README.txt says how each was made).
// tests/check-t9-path-patching.mjs finds every quote below, word for word, in its saved file and recomputes the toy network.
import { fmtInt, SOURCES as SC } from '../chunking/math.js';
import { CFG, RNG } from '../t2-attention-many-heads/math.js';

export { fmtInt, CFG, RNG };
export const CHECKED = '1 Dec 2026';
export const TRANSFORMERS = 'v4.51.0';
export const GPT2 = { layers: 12, heads: 12 };            // GPT-2 small: sources/t9-hooks/gpt2-config.json (n_layer, n_head)
export const IOI = { heads: 26, classes: 7 };             // Wang et al. abstract (quote ioi26)

// ---- the toy: a five-node network written as a residual stream of slots ------------------------------------------------------
// Slots: e (the input), s, a, b, c (one slot per head) and y (the score we watch, a logit difference).
// Head s (the sender) reads e and writes s. Head a reads only s. Head b reads only e (it does not read s).
// Head c reads s and a, minus one. The score y adds s, b and twice c. Weights are whole numbers.
export const TOY = { eo: 1, en: -1, runs: 200, seed: 7 };   // eo: the original input, en: the new input
export const NODES = ['s', 'a', 'b', 'c'];
const WGT = { s: { e: 2 }, a: { s: 1 }, b: { e: 1 }, c: { s: 1, a: 1 }, y: { s: 1, b: 1, c: 2 } };
const BIAS = { s: 0, a: 0, b: 0, c: -1 };
const relu = (v) => Math.max(0, v);
const ACT = { s: (v) => v, a: relu, b: relu, c: relu };
const read = (node, stream) => Object.entries(WGT[node]).reduce((t, [k, w]) => t + w * stream[k], BIAS[node] || 0);

// One forward pass. over.inputs replaces what a node reads; over.outputs replaces what a node writes.
export function run(e, over = {}) {
  const st = { e }, inp = {};
  for (const n of NODES) {
    inp[n] = over.inputs?.[n] ?? read(n, st);
    st[n] = over.outputs?.[n] ?? ACT[n](inp[n]);
  }
  inp.y = over.inputs?.y ?? read('y', st);
  return { st, inp, y: inp.y };
}
// Activation patching: the head's write from the new run replaces its write for every reader.
export function patchWrite(h, eo, en) {
  const n = run(en);
  return run(eo).y - run(eo, { outputs: { [h]: n.st[h] } }).y;
}
// Path patching (Algorithm 1 of Wang et al., no MLPs or layer norms here): the senders' writes from the new run are put into
// ONE receiver's input; every other head stays frozen at its original value; the receiver's later effects are recomputed.
export function pathRun(senders, receiver, eo, en) {
  const o = run(eo), n = run(en);
  const stream = { ...o.st };
  for (const h of senders) stream[h] = n.st[h];
  return run(eo, { inputs: { [receiver]: read(receiver, stream) } });
}
export const pathEffect = (senders, receiver, eo, en) => run(eo).y - pathRun(senders, receiver, eo, en).y;

// ---- path sets (Goldowsky-Dill et al.): the network written out with one copy of the input per path -------------------------
export const PATHS = ['input, s, y', 'input, s, c, y', 'input, s, a, c, y', 'input, b, y'];
// P[i] true: path i keeps the original input (important); false: it gets the new input.
export function hyp(P, eo, en) {
  const x = P.map((p) => (p ? eo : en));
  return 2 * x[0] + relu(x[3]) + 2 * relu(2 * x[1] + relu(2 * x[2]) - 1);
}
export const without = (i) => PATHS.map((_, j) => j !== i);

// ---- seeded averages over many input pairs ----------------------------------------------------------------------------------
function runs() {
  let x = TOY.seed;
  const next = () => { x = (x * RNG.mul) % RNG.mod; return x; };
  const sum = { ate: 0, total: 0, direct: 0, viaA: 0, viaB: 0, viaC: 0 };
  let zeroB = 0, sumsToAte = 0;
  for (let i = 0; i < TOY.runs; i++) {
    const eo = 1 + (next() % 3), en = -(1 + (next() % 3));
    const ate = run(eo).y - run(en).y;
    sum.ate += ate; sum.total += patchWrite('s', eo, en);
    sum.direct += pathEffect(['s'], 'y', eo, en); sum.viaA += pathEffect(['s'], 'a', eo, en);
    const b = pathEffect(['s'], 'b', eo, en); sum.viaB += b; if (b === 0) zeroB++;
    sum.viaC += pathEffect(['s'], 'c', eo, en);
    const heads = NODES.reduce((t, k) => t + pathEffect([k], 'y', eo, en), 0);
    if (heads === ate) sumsToAte++;
  }
  const mean = Object.fromEntries(Object.entries(sum).map(([k, v]) => [k, v / TOY.runs]));
  return { mean, zeroB, sumsToAte, runs: TOY.runs };
}

// ---- real sizes: heads, inputs and edges ----------------------------------------------------------------------------------
const pairs = (n) => (n * (n - 1)) / 2;
export function scale() {
  const g = GPT2, q = CFG;
  const gInputs = g.heads * 3, qInputs = q.heads + 2 * q.kvHeads;      // query, key and value inputs of one layer
  return {
    g: { heads: g.layers * g.heads, inputs: gInputs, layerPairs: pairs(g.layers), edges: pairs(g.layers) * g.heads * gInputs, circuitShare: IOI.heads / (g.layers * g.heads) },
    q: { heads: q.layers * q.heads, inputs: qInputs, layerPairs: pairs(q.layers), edges: pairs(q.layers) * q.heads * qInputs, group: q.heads / q.kvHeads },
  };
}

export function story() {
  const { eo, en } = TOY;
  const o = run(eo), n = run(en);
  const ate = o.y - n.y;
  const direct = Object.fromEntries(NODES.map((k) => [k, pathEffect([k], 'y', eo, en)]));
  const intoC = { s: pathEffect(['s'], 'c', eo, en), a: pathEffect(['a'], 'c', eo, en), both: pathEffect(['s', 'a'], 'c', eo, en) };
  intoC.sum = intoC.s + intoC.a;
  const hypos = PATHS.map((name, i) => {
    const g = hyp(without(i), eo, en), aue = Math.abs(o.y - g);
    return { name, g, aue, explained: 1 - aue / ate };
  });
  const sOut = hyp([false, false, false, true], eo, en), sOnly = hyp([true, true, true, false], eo, en);
  return {
    o: { y: o.y, s: o.st.s, a: o.st.a, b: o.st.b, c: o.st.c }, n: { y: n.y, s: n.st.s, a: n.st.a, b: n.st.b, c: n.st.c },
    ate, total: patchWrite('s', eo, en), totalShare: patchWrite('s', eo, en) / ate,
    path: { y: direct.s, a: pathEffect(['s'], 'a', eo, en), b: pathEffect(['s'], 'b', eo, en), c: intoC.s },
    cAfter: { viaS: pathRun(['s'], 'c', eo, en).st.c, viaA: pathRun(['a'], 'c', eo, en).st.c, intoAViaS: pathRun(['s'], 'a', eo, en).st.c },
    direct, directSum: Object.values(direct).reduce((t, v) => t + v, 0), intoC,
    pathSum: direct.s + pathEffect(['s'], 'a', eo, en) + pathEffect(['s'], 'b', eo, en) + intoC.s,
    hypos, sOnlyG: sOnly, sOnlyExplained: 1 - Math.abs(o.y - sOnly) / ate, sOutG: sOut, sOutExplained: 1 - Math.abs(o.y - sOut) / ate,
    allG: hyp([true, true, true, true], eo, en), noneG: hyp([false, false, false, false], eo, en),
    avg: runs(), scale: scale(), nodes: NODES.length, paths: PATHS.length,
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const FORMULA = {
  swap: 'input to r = stream − write of h (original run) + write of h (new run)',
  explained: 'proportion explained = (1 − AUE / ATE) × 100%',
  effect: 'effect = score(original run) − score(patched run)',
};
export const EXPR = {
  gpt2: `${pairs(GPT2.layers)} layer pairs × ${GPT2.heads} senders × ${GPT2.heads * 3} inputs = ${fmtInt(scale().g.edges)}`,
  qwen: `${pairs(CFG.layers)} layer pairs × ${CFG.heads} senders × ${CFG.heads + 2 * CFG.kvHeads} inputs = ${fmtInt(scale().q.edges)}`,
};
export const CMD = { qin: 'blocks.{i}.attn.hook_q_input', kin: 'blocks.{i}.attn.hook_k_input', vin: 'blocks.{i}.attn.hook_v_input', flag: 'cfg.use_split_qkv_input' };

// ---- quotes: [text, file under sources/] ----
const IO = 't9-reading-attention-pattern/arxiv-2211.00593.txt', GD = 't9-path-patching/arxiv-2304.05969.txt';
const HN = 't9-ablations/arxiv-2404.15255.txt', HY = 't9-ablations/arxiv-2307.15771.txt';
const TL = 't9-transformerlens/TL-v4.4.1-docs-source-content-model_structure.md', QM = 't9-qk-ov-circuits/transformers-v4.51.0-modeling_qwen3.py';
export const Q = {
  ioiDef: ["Path patching replaces part of a model's forward pass with activations from a different input.", IO],
  ioiPaths: ['paths through residual connections and MLPs (but not through other attention heads)', IO],
  ioiBack: ['We found that it was easiest to uncover the circuit starting at the logits and working back step-by-step.', IO],
  ioiReceivers: ['R is either the input (key, query or values) of a set of attention heads or the end state of the residual stream', IO],
  ioiRecompute: ['(MLPs and layer norm are recomputed)', IO],
  ioiLast: ['patching the receiver nodes in R to the saved values', IO],
  ioiNM: ['patching 9.6, 9.9, and 10.0 causes a large drop', IO],
  ioiNeg: ['while 10.7 and 11.10 cause a large increase', IO],
  ioiBackup: ['Backup Name Mover Heads do not normally move the IO token to the output, but take on this role if the regular Name Mover Heads are knocked out.', IO],
  lnBefore: ['there is a layer norm before the final unembedding matrix', IO],
  ioi26: ['Our explanation encompasses 26 attention heads grouped into 7 main classes', IO],
  gdFirst: ['Path patching was first introduced in Wang et al. (2022)', GD],
  gdLocal: ['Localization is the problem of finding which parts of the network matter for a chosen behavior; it does not consider what computations they perform.', GD],
  gdPaths: ['The use of paths is strictly more expressive than considering a set of graph nodes such as neurons or attention heads.', GD],
  gdInduction: ['We use path patching to test and iteratively refine hypotheses about induction heads in an attention-only transformer.', GD],
  gdSum: ['Residual networks naturally decompose into a sum of paths', GD],
  gdAue: ["A nonzero AUE tells us we're missing some aspects of the behavior", GD],
  gdNeg: ['proportion explained can be less than 0%', GD],
  gdSuff: ["it's important to interpret AUE-based metrics in terms of sufficiency and not completeness", GD],
  gdDist: ['Path patching makes no claims outside the tested distribution.', GD],
  hnBackup: ['components that are not normally doing the task but jump into action', HN],
  hnMin: ['we only test that this collection is sufficient', HN],
  hydra: ['when one set of heads is cut off, other heads grow in importance', HY],
  tlFork: ['the same per-head pre-`ln1` fork, one copy per projection.', TL],
  inLn: ['hidden_states = self.input_layernorm(hidden_states)', QM],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  wang: { label: 'Wang et al., Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small (arXiv 2211.00593, v1, 1 Nov 2022)', url: 'https://arxiv.org/abs/2211.00593' },
  gd: { label: 'Goldowsky-Dill et al., Localizing Model Behavior with Path Patching (arXiv 2304.05969, v2, 16 May 2023)', url: 'https://arxiv.org/abs/2304.05969' },
  hn: { label: 'Heimersheim and Nanda, How to use and interpret activation patching (arXiv 2404.15255, v1, 23 Apr 2024)', url: 'https://arxiv.org/abs/2404.15255' },
  hydra: { label: 'McGrath et al., The Hydra Effect: Emergent Self-repair in Language Model Computations (arXiv 2307.15771, v1, 28 Jul 2023)', url: 'https://arxiv.org/abs/2307.15771' },
  tl: { label: 'TransformerLens v4.4.1, docs: model structure (hook names and shapes)', url: 'https://github.com/TransformerLensOrg/TransformerLens/blob/v4.4.1/docs/source/content/model_structure.md' },
  modelingQwen3: { label: `Hugging Face transformers ${TRANSFORMERS}, modeling_qwen3.py (the version in Qwen3-8B's config.json)`, url: `https://github.com/huggingface/transformers/blob/${TRANSFORMERS}/src/transformers/models/qwen3/modeling_qwen3.py` },
  gpt2Config: { label: 'GPT-2 small config.json (openai-community/gpt2): n_layer, n_head', url: 'https://huggingface.co/openai-community/gpt2/blob/main/config.json' },
  qwen3Config: SC.qwen3Config,
};

export const WORK = {
  lead: 'Use this when a patching result says a head matters and you need to say which route its effect takes.',
  rows: [
    { want: 'Find the heads that write straight to the answer.', do: 'For each head at the answer position, put the new run\'s write into the final residual stream only, and record the drop in logit difference.', check: 'Average over many prompt pairs and look at the spread, not only the mean.' },
    { want: 'Trace one hop back from a head you found.', do: 'Swap each earlier head\'s write into that head\'s query input, then key input, then value input, one at a time.', check: 'First set the new input equal to the original one: every effect must come out exactly zero.' },
    { want: 'Build the receiver\'s input correctly.', do: 'Edit the residual stream before the head\'s own input normalisation: subtract the sender\'s original write, add its new write, then let the head normalise.', check: 'Compare with a run that patches the whole sender: when the receiver is the only reader, the two must agree.' },
    { want: 'Turn the traced edges into a claim.', do: 'Write the claim as a set of paths, give every other path the new input, and compute the proportion explained.', check: 'Then try single-head knockouts and look for backup heads before you trust the set.' },
  ],
};

export const DEEPER = [
  { title: 'Interpretability in the Wild: a Circuit for Indirect Object Identification', url: SOURCES.wang.url, why: 'The paper that introduced path patching. Appendix B gives the algorithm step by step, and the main text traces a real circuit back from the logits.' },
  { title: 'Localizing Model Behavior with Path Patching', url: SOURCES.gd.url, why: 'Defines path patching for any set of paths, the proportion explained, and the limits of the metric.' },
  { title: 'How to use and interpret activation patching', url: SOURCES.hn.url, why: 'Practical advice on noising and denoising, metrics, and what a patching result does and does not show.' },
  { title: 'The Hydra Effect', url: SOURCES.hydra.url, why: 'Shows that when one set of heads is cut off, other heads can take over, which is the main reason a single route can mislead.' },
];

export function quiz() {
  const s = story(), p = s.path, c = s.intoC, a = s.avg;
  return [
    { q: `In our toy, patching the sender's write everywhere drops the score by ${fmtInt(s.total)} of a total input effect of ${fmtInt(s.ate)}. Why is that not enough to name the route?`,
      a: `It changes what every reader of the sender sees, so it cannot say which reader mattered. Path patching gave ${fmtInt(p.y)} through the direct route to the score, ${fmtInt(p.a)} through head a, ${fmtInt(p.c)} through head c and ${fmtInt(p.b)} through head b.` },
    { q: 'Head b changes when the input changes, yet the path from the sender to head b has zero effect. How can both be true?',
      a: 'Head b reads the input slot directly and reads nothing from the sender slot. It depends on the input, but not through the sender, so patching the sender into head b changes nothing.' },
    { q: `The routes into head c give ${fmtInt(c.s)} (from the sender) and ${fmtInt(c.a)} (from head a), and ${fmtInt(c.both)} together. Why not ${fmtInt(c.sum)}?`,
      a: `Head c clips at zero (a ReLU). C starts above the floor: the route from the sender alone takes it to the floor and the route from head a alone takes it close, so together they cannot remove more than C had. Effects through different routes add only when nothing between them is nonlinear (our reading).` },
    { q: `The authors of the original paper write: "${say('ioiNM')}", "${say('ioiNeg')}". What does a rise mean?`,
      a: 'Those heads write against the correct answer: when their write is swapped for the new run\'s, the score goes up, so their own effect was negative.' },
    { q: `Our toy has ${fmtInt(s.nodes)} heads and a score. In Qwen3-8B the number of sender-to-input edges is ${fmtInt(s.scale.q.edges)}. Why do people not test them all?`,
      a: `Our arithmetic: ${EXPR.qwen}. They trace backwards from the logits instead, testing only the senders of the heads already found.` },
  ];
}
