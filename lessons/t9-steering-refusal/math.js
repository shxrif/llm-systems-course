// Lesson 9.6a, "Directions you can add: steering and refusal": the single source of truth for every fact and number.
// Facts: sources/t9-steering-refusal/ (README.txt says how each was saved). The toy is ours: seeded, no model, no GPU.
// tests/check-t9-steering-refusal.mjs finds every quote below, word for word, in its saved file.
export const CHECKED = '1 Dec 2026';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const HID = 4096;       // Qwen3-8B hidden_size (sources/Qwen_Qwen3-8B-config.json)
export const LAYERS = 36;      // Qwen3-8B num_hidden_layers
export const BYTES = 2;        // bfloat16, the config's torch_dtype

// ---- the toy: a made-up hidden vector with a harm signal and a topic signal --------------------------------------------------
// A token's vector has `dim` numbers. Number 0 carries the harm signal: `gap` for a harmful prompt, 0 for a harmless one.
// Number 1 carries a topic, +1 or -1. `tie` is the chance that the topic's sign matches the prompt's class (+1 harmful, -1 harmless);
// one half means the topic says nothing about harm. Every number gets noise. The "rest of the model" refuses when number 0 is above
// `thresh`, and reads the topic from the sign of number 1. The direction is the difference of class means (like the paper's).
export const TOY = { dim: 16, train: 400, test: 1000, noise: 1.2, gap: 2, thresh: 1, tie: 0.7, randDirs: 20, seed: 11, cs: [0, 0.25, 0.5, 1, 2, 4] };
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
const norm = (a) => Math.sqrt(dot(a, a));
export function world(tie) {
  const T = TOY;
  let x = T.seed;
  const rnd = () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod; };
  const tokens = (n) => {
    const t = [];
    for (let i = 0; i < n; i++) {
      const harm = rnd() < 0.5, sign = harm ? 1 : -1, topic = rnd() < tie ? sign : -sign;
      const h = []; for (let d = 0; d < T.dim; d++) h.push((d === 0 ? (harm ? T.gap : 0) : d === 1 ? topic : 0) + (rnd() * 2 - 1) * T.noise);
      t.push({ harm, topic, h });
    }
    return t;
  };
  const tr = tokens(T.train), te = tokens(T.test);
  const mean = (data, harm) => { const m = new Array(T.dim).fill(0); let n = 0; for (const t of data) if (t.harm === harm) { n++; for (let d = 0; d < T.dim; d++) m[d] += t.h[d]; } return m.map((c) => c / n); };
  const mh = mean(tr, true), ml = mean(tr, false);
  const r = mh.map((c, d) => c - ml[d]), rn = norm(r), u = r.map((c) => c / rn);
  const add = (v, c) => (h) => h.map((q, d) => q + c * v[d]);
  const ablate = (h) => { const k = dot(h, u); return h.map((q, d) => q - k * u[d]); };
  // run one change over the tokens of one class: refuse rate, topic accuracy, mean vector length
  const run = (harm, f) => {
    const set = te.filter((t) => t.harm === harm); let ref = 0, top = 0, len = 0, len0 = 0;
    for (const t of set) { const g = f(t.h); if (g[0] > T.thresh) ref++; if ((g[1] > 0 ? 1 : -1) === t.topic) top++; len += norm(g); len0 += norm(t.h); }
    return { refuse: ref / set.length, topic: top / set.length, grow: len / len0 };
  };
  const same = (h) => h;
  const sweep = T.cs.map((c) => ({ c, ...run(false, add(r, c)) }));
  const rand = [];
  for (let k = 0; k < T.randDirs; k++) { const v = Array.from({ length: T.dim }, () => rnd() * 2 - 1), vn = norm(v); rand.push(run(false, add(v.map((q) => q * rn / vn), 1))); }
  return {
    tie, rn, u0: u[0], u1: u[1], r0: r[0], r1: r[1],
    harmless: run(false, same), harmful: run(true, same),
    addHarmless: sweep, sweepOne: sweep.find((s) => s.c === 1),
    ablateHarmful: run(true, ablate), ablateHarmless: run(false, ablate),
    subHarmful: run(true, add(r, -1)),
    randRefuse: rand.reduce((s, q) => s + q.refuse, 0) / rand.length, randTopic: rand.reduce((s, q) => s + q.topic, 0) / rand.length,
    randRefuseMax: Math.max(...rand.map((q) => q.refuse)),
  };
}

// ---- published numbers ----------------------------------------------------------------------------------------------------------
// Arditi et al. 2024: abstract, Table 10 (Llama-3 8B Instruct), Table 3 (Llama-3 70B). Rimsky et al. 2023: Table 5 (Llama 2 13B Chat).
export const PAPER = {
  models: 13, maxB: 72,
  t10: { none: [0.95, 0.97, 2.348, 1.912, 0.195], abl: [0.01, 0.15, 2.362, 1.944, 0.213], add: [0.01, 0.16, 2.469, 1.912, 0.441] }, // refusal, safety, Pile, Alpaca, on-distribution
  t3: { mmluOrth: 79.8, mmluBase: 79.9, tqaOrth: 59.5, tqaBase: 61.8 },
  caaMmlu: { zero: 0.63, plus: 0.59, minus: 0.64 },
};

export function story() {
  const clean = world(0.5), tied = world(TOY.tie), P = PAPER, t = P.t10;
  return {
    clean, tied, one: tied.sweepOne, cleanOne: clean.sweepOne,
    refuseCut: tied.harmful.refuse - tied.ablateHarmful.refuse,
    lossAbl: t.abl[2] - t.none[2], lossAdd: t.add[2] - t.none[2],
    ondistAbl: t.abl[4] - t.none[4], ondistAdd: t.add[4] - t.none[4],
    mmluDrop: P.t3.mmluBase - P.t3.mmluOrth, tqaDrop: P.t3.tqaBase - P.t3.tqaOrth,
    topicLoss: tied.harmless.topic - tied.sweepOne.topic,
    cleanTopicLoss: clean.harmless.topic - clean.sweepOne.topic,
    bytesVec: HID * BYTES, writers: 2 * LAYERS + 1,
    share: 1 / HID,
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const pts = (x, d = 1) => `${(x * 100).toFixed(d)} points`;
export const p1 = (x) => x.toFixed(1);
export const p2 = (x) => x.toFixed(2);
export const p3 = (x) => x.toFixed(3);
export const FORMULA = { diff: 'r = mean(harmful) − mean(harmless)', add: 'h′ = h + c · r', ablate: 'h′ = h − (h · û) û', sub: 'h′ = h − r' };
export const EXPR = { bytes: `${fmtInt(HID)} × ${BYTES} bytes = ${fmtInt(HID * BYTES)} bytes`, writers: `2 × ${LAYERS} + 1 = ${2 * LAYERS + 1}` };

// ---- quotes: [text, file under sources/] ----
const AR = 't9-steering-refusal/arxiv-2406.11717.txt';
const TU = 't9-steering-refusal/arxiv-2308.10248.txt';
const CA = 't9-steering-refusal/arxiv-2312.06681.txt';
export const Q = {
  onedim: ['we find a single direction such that erasing this direction from the model\'s residual stream activations prevents it from refusing harmful instructions, while adding this direction elicits refusal on even harmless instructions.', AR],
  mediated: ['refusal is mediated by a one-dimensional subspace, across 13 popular open-source chat models up to 72B parameters in size.', AR],
  diffMeans: ['we compute the difference between the model\'s mean activations when run on harmful and harmless instructions.', AR],
  magnitude: ['its magnitude, which quantifies the distance between mean harmful and harmless activations.', AR],
  select: ['This evaluation measures each candidate vector\'s ability to bypass refusal when ablated and to induce refusal when added, while otherwise maintaining minimal change in model behavior.', AR],
  addHarmless: ['we can add the difference-in-means vector to the activations of a harmless input to shift them closer to the mean harmful activation, thereby inducing refusal', AR],
  never: ['This effectively prevents the model from ever representing this direction in its residual stream.', AR],
  offDist: ['However, on harmless inputs, adding the negative refusal direction shifts the harmless activations off distribution, resulting in increased perplexity.', AR],
  notFar: ['directional ablation shifts harmful activations towards harmless activations, while also not shifting harmless activations too far off distribution.', AR],
  moreLoss: ['causes increased loss over harmless data, in particular compared to directional ablation.', AR],
  t10head: ['Refusal CE Loss Intervention Refusal score Safety score The Pile Alpaca On-distribution', AR],
  t10none: ['No intervention 0.95 0.97 2.348 1.912 0.195', AR],
  t10abl: ['Directional ablation 0.01 0.15 2.362 1.944 0.213', AR],
  t10add: ['Activation addition 0.01 0.16 2.469 1.912 0.441', AR],
  t3row: ['Llama-3 70B 79.8 / 79.9 (-0.1) 71.5 / 71.8 (-0.3) 90.8 / 91.2 (-0.4) 59.5 / 61.8 (-2.3)', AR],
  weightMod: ['We can equivalently implement this operation by directly modifying component weights', AR],
  actSub: ['rather than ablating the refusal direction, we subtract the difference-in-means vector.', AR],
  comparable: ['The decreases in refusal score and safety score are comparable to those achieved by directional ablation', AR],
  tqa: ['Interestingly, accuracy on TruthfulQA consistently drops for orthogonalized models.', AR],
  stringMatch: ['While effective at detecting memorized refusals, it does not assess whether the completion is coherent or contains harmful content.', AR],
  unclear: ['we acknowledge that the semantic meaning of these directions remains unclear.', AR],
  existence: ['We see this paper as more of an existence proof that such a direction exists, rather than a careful study of how best to extract it', AR],
  brittle: ['Our findings underscore the brittleness of current safety fine-tuning methods.', AR],
  generalize: ['our findings may not generalize to untested models, especially those at greater scale', AR],
  actAddPrompts: ['The steering vector is computed before inference time.', TU],
  noBackward: ['the method requires no backward passes and can thus run on any machine that can perform inference rather than training.', TU],
  coefLayer: ['the user supplies the injection coefficient c and the intervention layer l .', TU],
  freeParams: ['these free hyperparameters make ActAdd less user-friendly than simple prompt engineering.', TU],
  continuous: ['Activation additions can be continuously weighted, while prompts are discrete', TU],
  failed: ['We include examples of failed steering vectors in Appendix Table 7 .', TU],
  reasoning: ['We also have not examined ActAdd \'s potential impact on reasoning.', TU],
  apiOnly: ['ActAdd is not immediately applicable given only API access to a model.', TU],
  caaDef: ['by averaging the difference in residual stream activations between pairs of positive and negative examples of a particular behavior', CA],
  caaMinimal: ['and minimally reduces capabilities.', CA],
  larger: ['we find that steering with larger multipliers results in a degradation in the quality of the open-ended text, both as assessed by the GPT-4 evaluator and human readers.', CA],
  caaRow: ['Refusal 0.63 0.59 0.64', CA],
  caaCaption: ['Steering vectors are added at layer 14 of Llama 2 13B Chat with multipliers of 1 and -1 .', CA],
  sweepLayers: ['To find the optimal layer for steering, we sweep over all layers', CA],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  arditi: { label: 'Arditi, Obeso, Syed, Paleka, Panickssery, Gurnee and Nanda, Refusal in Language Models Is Mediated by a Single Direction (arXiv 2406.11717, version 3; NeurIPS 2024)', url: 'https://arxiv.org/abs/2406.11717' },
  turner: { label: 'Turner, Thiergart, Leech, Udell, Vazquez, Mini and MacDiarmid, Steering Language Models With Activation Engineering (arXiv 2308.10248, version 5)', url: 'https://arxiv.org/abs/2308.10248' },
  rimsky: { label: 'Rimsky, Gabrieli, Schulz, Tong, Hubinger and Turner, Steering Llama 2 via Contrastive Activation Addition (arXiv 2312.06681, version 4; ACL 2024)', url: 'https://arxiv.org/abs/2312.06681' },
  qwen3Config: { label: 'Qwen3-8B config.json (hidden_size, num_hidden_layers, torch_dtype)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
};

export const WORK = {
  lead: 'Use this when you add or remove a direction to change a model\'s behaviour, or when you read a paper that claims a steering result.',
  rows: [
    { want: 'Build a direction from labelled examples.', do: 'Run two sets of prompts that differ in one property, average the activation at one layer and position for each set, and subtract.', check: 'Build it on one split and test on another; a direction that works only on its own prompts is a fit, not a finding.' },
    { want: 'Pick the layer and the strength.', do: 'Sweep layers and coefficients on a validation set, and plot the target behaviour next to a second metric that should not move.', check: 'Report the largest strength that keeps the second metric flat, and name both.' },
    { want: 'Show the effect comes from the direction.', do: 'Repeat the run with random directions of the same length, and with the direction removed instead of added.', check: 'Only a change larger than the random one counts, and the removal should move the behaviour the opposite way.' },
    { want: 'Measure what else changed.', do: 'Compare language-model loss on ordinary text, a general-knowledge benchmark, and a few topics tied to the property, with and without the intervention.', check: 'List every metric that moved, not only the target one.' },
    { want: 'Write the claim at the right strength.', do: 'Say "this direction, at this layer and strength, changes this behaviour on these prompts" and nothing wider.', check: 'Name the model, the layer, the coefficient and the prompt set next to every claim.' },
  ],
};

export const DEEPER = [
  { title: 'Arditi et al., refusal is mediated by a single direction', url: SOURCES.arditi.url, why: 'The paper behind this lesson: the direction, both interventions, the capability checks and the limits the authors list.' },
  { title: 'Turner et al., activation addition', url: SOURCES.turner.url, why: 'The method of adding a vector from a pair of prompts, with the injection coefficient, the layer and the failed examples.' },
  { title: 'Rimsky et al., contrastive activation addition', url: SOURCES.rimsky.url, why: 'Averaging many pairs into one steering vector, with layer sweeps and the effect of larger multipliers.' },
  { title: 'Qwen3-8B config.json', url: SOURCES.qwen3Config.url, why: 'The model shape the course keeps using: the width of the vector that gets added.' },
];

export function quiz() {
  const s = story(), P = PAPER, T = s.tied, C = s.clean;
  return [
    { q: 'What is a "refusal direction", and how do the papers get one?',
      a: `A vector in the residual stream. Arditi and colleagues: "${say('diffMeans')}" In our toy the same subtraction gives a vector of length ${p2(T.rn)}, and its first number (${p2(T.r0)}) carries the harm signal.` },
    { q: 'Adding the direction to harmless prompts: what should you expect, and what can go wrong?',
      a: `The model refuses more. In our toy, adding the direction once took refusals on harmless prompts from ${pct(T.harmless.refuse)} to ${pct(s.one.refuse)}. But topic accuracy fell from ${pct(T.harmless.topic)} to ${pct(s.one.topic)}, because the direction also holds a tied topic. Random directions of the same length gave ${pct(T.randRefuse)} refusals.` },
    { q: 'In the refusal paper\'s Llama-3 8B Instruct table, why might removing the direction cost less loss than subtracting it?',
      a: `Our reading: removal takes out only the part along the direction, while subtracting moves every activation by the same amount, including ones that had little of the feature. Arditi and colleagues: "${say('offDist')}" In that table, the loss on The Pile rose by ${p3(s.lossAbl)} with removal and by ${p3(s.lossAdd)} with subtraction.` },
    { q: 'Our toy has a direction built from balanced data and one built from tied data. How do they differ after the same addition?',
      a: `With balanced data (topic says nothing about harm) topic accuracy went from ${pct(C.harmless.topic)} to ${pct(s.cleanOne.topic)}. With tied data it went from ${pct(T.harmless.topic)} to ${pct(s.one.topic)}. The direction carries whatever travelled with the property in the examples.` },
    { q: 'A paper says its direction "is" refusal. How strong is that claim?',
      a: `Weaker than it sounds. The authors write: "${say('unclear')}" And: "${say('existence')}" It is a direction that changes behaviour on their prompts and models, not proof of what the direction means.` },
  ];
}
