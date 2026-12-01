// Lesson 9.6, "Encoded is not used": the single source of truth for every fact and number.
// Facts: sources/t9-encoded-not-used/ (README.txt says how each was saved). The toy is ours: seeded, no model, no GPU.
// tests/check-t9-encoded-not-used.mjs finds every quote below, word for word, in its saved file.
export const CHECKED = '1 Dec 2026';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const HID = 4096;                         // Qwen3-8B hidden_size (sources/Qwen_Qwen3-8B-config.json)

// ---- the toy: a made-up hidden vector with two written features, A and B -------------------------------------------------------
// A token's vector has `dim` numbers. Number 0 carries feature A (+1 or -1), number 1 carries feature B, every number gets noise.
// The "rest of the model" (the readout) looks at number 0 only: it reads A and ignores B. A probe is a difference-of-class-means
// direction. "Erase" removes the probe's direction from the vector; "flip" reflects the vector across it.
// `tie` is the chance that B equals A: one half means independent features.
export const TOY = { dim: 16, train: 400, test: 1000, noise: 1.2, tie: 0.9, randDirs: 20, seed: 11 };
export const RNG = { mul: 48271, mod: 2147483647 };   // Park–Miller, the same in the Python cell
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
const unit = (w) => { const n = Math.sqrt(dot(w, w)); return w.map((c) => c / n); };
export function world(tie) {
  const T = TOY;
  let x = T.seed;
  const rnd = () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod; };
  const tokens = (n) => {
    const t = [];
    for (let i = 0; i < n; i++) {
      const a = rnd() < 0.5 ? 1 : -1, b = rnd() < tie ? a : -a;
      const h = []; for (let d = 0; d < T.dim; d++) h.push((d === 0 ? a : d === 1 ? b : 0) + (rnd() * 2 - 1) * T.noise);
      t.push({ a, b, h });
    }
    return t;
  };
  const tr = tokens(T.train), te = tokens(T.test);
  const probe = (key, data) => {
    const mp = new Array(T.dim).fill(0), mn = new Array(T.dim).fill(0); let np = 0, nn = 0;
    for (const t of data) { const m = t[key] > 0 ? mp : mn; t[key] > 0 ? np++ : nn++; for (let d = 0; d < T.dim; d++) m[d] += t.h[d]; }
    const w = mp.map((c, d) => c / np - mn[d] / nn);
    const b = -dot(w, mp.map((c, d) => c / np + mn[d] / nn)) / 2;
    return { w, u: unit(w), b };
  };
  const probeAcc = (p, key, data) => data.filter((t) => (dot(p.w, t.h) + p.b > 0 ? 1 : -1) === t[key]).length / data.length;
  const modelAcc = (data, u, k) => data.filter((t) => { const c = k * dot(t.h, u); return ((t.h[0] - c * u[0]) > 0 ? 1 : -1) === t.a; }).length / data.length; // k = 0 none, 1 erase, 2 flip
  const none = (data) => modelAcc(data, new Array(T.dim).fill(0), 0);
  const pa = probe('a', tr), pb = probe('b', tr);
  const out = (p) => ({ erase: modelAcc(te, p.u, 1), flip: modelAcc(te, p.u, 2), u0: p.u[0], u1: p.u[1] });
  const rand = [];
  for (let r = 0; r < T.randDirs; r++) { const u = unit(Array.from({ length: T.dim }, () => rnd() * 2 - 1)); rand.push({ erase: modelAcc(te, u, 1), flip: modelAcc(te, u, 2) }); }
  const base = none(te);
  // the probe for the erased feature, refit on the erased data, to see what one removal leaves behind
  const refit = (p, key) => { const ers = (data) => data.map((t) => { const c = dot(t.h, p.u); return { ...t, h: t.h.map((v, d) => v - c * p.u[d]) }; }); const q = probe(key, ers(tr)); return probeAcc(q, key, ers(te)); };
  return {
    tie, base,
    probeA: probeAcc(pa, 'a', te), probeB: probeAcc(pb, 'b', te),
    A: { ...out(pa), left: refit(pa, 'a') }, B: { ...out(pb), left: refit(pb, 'b') },
    randMean: rand.reduce((s, r) => s + r.erase, 0) / rand.length, randWorst: Math.min(...rand.map((r) => r.erase)),
    randFlipMean: rand.reduce((s, r) => s + r.flip, 0) / rand.length,
  };
}

// ---- published numbers: Elazar et al. 2021, Table 1 and section 4 (BERT bert-base-uncased, masked-word prediction, amnesic probing) ----
export const PAPER = {
  props: ['dep', 'f-pos', 'c-pos', 'ner', 'phrase start', 'phrase end'],
  dirs: [738, 585, 264, 133, 36, 22],
  classes: [41, 45, 12, 19, 2, 2],
  majority: [11.44, 13.22, 31.76, 86.09, 59.25, 58.51],
  probe: [76.00, 89.50, 92.34, 93.53, 85.12, 83.09],
  vanilla: [94.12, 94.12, 94.12, 94.00, 94.00, 94.00],
  amnesic: [7.05, 12.31, 61.92, 83.14, 94.21, 94.32],
  drops: { dep: 87.0, fpos: 81.8, cpos: 32.2, ner: 10.8 },
  gains: { start: 0.21, end: 0.32 },
};

export function story() {
  const ind = world(0.5), tied = world(TOY.tie), P = PAPER;
  const margin = P.probe.map((v, i) => v - P.majority[i]);
  const drop = P.vanilla.map((v, i) => v - P.amnesic[i]);
  return {
    ind, tied, base: ind.base,
    margin, drop, dirsShare: P.dirs[0] / HID, oneShare: 1 / HID,
    marginStart: margin[4], marginNer: margin[3], marginCpos: margin[2],
    tiedDrop: tied.base - tied.B.erase, indDrop: ind.base - ind.A.erase,
    randDrop: ind.base - ind.randMean,
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const pts = (x, d = 1) => `${(x * 100).toFixed(d)} points`;
export const p1 = (x) => x.toFixed(1);
export const p2 = (x) => x.toFixed(2);
export const FORMULA = { erase: 'erased = h − (h · u) u', flip: 'flipped = h − 2 (h · u) u', drop: 'drop = accuracy before − accuracy after' };
export const EXPR = { share: `${PAPER.dirs[0]} / ${fmtInt(HID)} = ${pct(PAPER.dirs[0] / HID)}`, one: `1 / ${fmtInt(HID)} = ${pct(1 / HID, 3)}` };

// ---- quotes: [text, file under sources/] ----
const EL = 't9-encoded-not-used/arxiv-2006.00995.txt';
const IN = 't9-encoded-not-used/arxiv-2004.07667.txt';
export const Q = {
  inability: ['we point out the inability to infer behavioral conclusions from probing results', EL],
  intuition: ['follows the intuition that the utility of a property for a given task can be assessed by measuring the influence of a causal intervention that removes it from the representation.', EL],
  notCorrelated: ['conventional probing performance is not correlated to task importance', EL],
  naive: ['A naive interpretation of these results may conclude that since information can be easily extracted by the probing model, this information is being used for predictions.', EL],
  notCase: ['We show that this is not the case.', EL],
  phraseMarkers: ['we also find some properties, such as phrase markers, which the model does not make use of when predicting tokens, in contrast to what one can naively deduce from probing results.', EL],
  remove: ['we selectively remove this information from the representation and observe the change in the behavior of the model on the main task.', EL],
  inlp: ['INLP neutralizes the ability to linearly predict Z from H', EL],
  inlpMethod: ['Our method is based on repeated training of linear classifiers that predict a certain property we aim to remove, followed by projection of the representations on their null-space.', IN],
  anyChange: ['Any modification to the representation, regardless of whether it removes information necessary to the task, may cause a decrease in performance.', EL],
  correlating: ['The removal of any property using INLP may also cause the removal of correlating properties.', EL],
  rand: ['we make use of a baseline that removes the same number of directions as INLP does, but randomly.', EL],
  randLower: ['If the Rand impact on performance is lower than the impact of amnesic probing for some property, we conclude that we removed important directions for the main task.', EL],
  randSame: ['Otherwise, when the Rand control has a similar or higher impact, we conclude that there is no evidence for property usage by the main task.', EL],
  restore: ['Restoring the original performance is taken as evidence that the property we aimed to remove is enough to account for the damage sustained by the amnesic intervention', EL],
  coupled: ['thus some non-related features must have been coupled and removed with the dependency features.', EL],
  drops: ['observe a major drop for dep and f-pos information (decrease of 87.0 and 81.8 accuracy points respectively), and a moderate drop for c-pos and ner information (decrease of 32.2 and 10.8 accuracy points respectively).', EL],
  small: ['we observe a small improvement in accuracy of 0.21 and 0.32 points respectively.', EL],
  header: ['dep f-pos c-pos ner phrase start phrase end', EL],
  rowMajority: ['Majority 11.44 13.22 31.76 86.09 59.25 58.51', EL],
  rowProbe: ['Probing Vanilla 76.00 89.50 92.34 93.53 85.12 83.09', EL],
  rowVanilla: ['LM-Acc Vanilla 94.12 94.12 94.12 94.00 94.00 94.00', EL],
  rowAmnesic: ['Amnesic 7.05 12.31 61.92 83.14 94.21 94.32', EL],
  rowDirs: ['N. dir 738 585 264 133 36 22', EL],
  bert: ['bert-base-uncased', EL],
  conclude: ['We conclude that dependency information, POS, and NER are important for word prediction.', EL],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  elazar: { label: 'Elazar, Ravfogel, Jacovi and Goldberg, Amnesic Probing: Behavioral Explanation with Amnesic Counterfactuals (arXiv 2006.00995, version 3; TACL 2021)', url: 'https://arxiv.org/abs/2006.00995' },
  ravfogel: { label: 'Ravfogel, Elazar, Gonen, Twiton and Goldberg, Null It Out: Guarding Protected Attributes by Iterative Nullspace Projection (arXiv 2004.07667, version 2; ACL 2020)', url: 'https://arxiv.org/abs/2004.07667' },
  qwen3Config: { label: 'Qwen3-8B config.json (hidden_size)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
};

export const WORK = {
  lead: 'Use this when a probe says a feature is in the activations and you want to know whether the model uses it.',
  rows: [
    { want: 'Show a feature matters to the output.', do: 'Pick the feature direction with a probe, remove it from the activation at one layer, run the rest of the model, and compare the output with the unchanged run.', check: 'Report the output metric before and after, on the same inputs.' },
    { want: 'Rule out "any change hurts".', do: 'Run the same removal with random directions, as many as you removed for the feature, and compare.', check: 'Only a drop that is larger than the random one is evidence of use.' },
    { want: 'Check you removed one thing.', do: 'List the features that correlate with yours in the data, and test whether the damage goes away when you give the model the feature back.', check: 'If the damage stays, other information left with the direction.' },
    { want: 'Show the direction is read, not only present.', do: 'Reflect the activation across the direction instead of removing it, and see whether the output moves the other way.', check: 'A feature the model reads gives an output that follows the flip; one it ignores gives no change.' },
    { want: 'Write the claim at the right strength.', do: 'Say "the probe reads it" for a probe result and "the output depends on it, at this layer" for an intervention result.', check: 'Name the layer, the inputs and the metric next to every claim.' },
  ],
};

export const DEEPER = [
  { title: 'Elazar et al., amnesic probing', url: SOURCES.elazar.url, why: 'The paper that removes a property from BERT and measures what changes in word prediction, with the random-direction control.' },
  { title: 'Ravfogel et al., iterative nullspace projection', url: SOURCES.ravfogel.url, why: 'The method the amnesic paper uses to remove a linear property from a representation.' },
  { title: 'Qwen3-8B config.json', url: SOURCES.qwen3Config.url, why: 'The model shape the course keeps using: the width of the vector a removal would act on.' },
];

export function quiz() {
  const s = story(), P = PAPER;
  return [
    { q: 'A probe finds a feature with a high score. What does that show, and what does it not show?',
      a: `It shows the feature can be read from the activation. It does not show the model uses it. The amnesic paper says: "${say('naive')}" and then "${say('notCase')}"` },
    { q: 'What is the experiment that tests use, in one line?',
      a: `Change the activation along the feature's direction (remove it or flip it), run the rest of the model, and compare the output with the unchanged run. In our toy, erasing feature A took model accuracy from ${pct(s.base)} to ${pct(s.ind.A.erase)}; erasing B left it at ${pct(s.ind.B.erase)}.` },
    { q: 'Why remove random directions as well?',
      a: `Any change to an activation can hurt the output. The paper's control removes the same number of directions at random. In our toy, random single directions took accuracy from ${pct(s.base)} to ${pct(s.ind.randMean)} on average and ${pct(s.ind.randWorst)} at worst, so a drop to ${pct(s.ind.A.erase)} is not just damage.` },
    { q: `In the paper, phrase start probes ${p1(s.marginStart)} points above the majority baseline. What happened when the feature was removed?`,
      a: `Word-prediction accuracy went from ${p2(P.vanilla[4])} to ${p2(P.amnesic[4])}: no loss. The feature is readable and the model does not use it in the representation tested (BERT, masked-word prediction). NER probed only ${p1(s.marginNer)} points above its baseline, and removing it cost ${p1(P.drops.ner)} points.` },
    { q: 'You erase feature B and the output drops. Does that prove the model uses B?',
      a: `Not alone. B may be tied to a feature the model does use. In our toy, with B equal to A ${pct(TOY.tie, 0)} of the time, erasing B's probe direction cut accuracy from ${pct(s.base)} to ${pct(s.tied.B.erase)}, though the readout ignores B. The paper warns: "${say('correlating')}"` },
  ];
}
