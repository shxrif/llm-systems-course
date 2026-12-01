// Lesson 9.1, "Five ways to look inside": the single source of truth for every fact and number.
// Facts: the saved files under sources/t9-five-ways-look/ (its README.txt says how each was made).
// tests/check-t9-five-ways-look.mjs finds every quote below, word for word, in its saved file and recomputes the toy.
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const CHECKED = '1 Dec 2026';

// ---- the running example for Track 9: a two-unit toy network (our own; no real model was run) -------------------------------
// Two inputs a and b (whole numbers 0 to 9). Unit h_sum = a + b; unit h_diff = a - b. The output reads only h_sum: one when it is 10 or more.
export const RNG = { mul: 48271, mod: 2147483647 };        // Park-Miller, the same in the Python cell
export const TOY = { seed: 11, pairs: 2000, top: 9, cut: 10 };
const units = (a, b) => [a + b, a - b];
const run = (hs, hd) => (hs >= TOY.cut ? 1 : 0);   // the network's last step: it reads h_sum and never looks at h_diff
const outOf = (hs) => run(hs, 0);
let memo = null;
export function toy() {
  if (memo) return memo;
  let x = TOY.seed;
  const draw = () => { x = (x * RNG.mul) % RNG.mod; return x; };
  const pairs = [];
  for (let i = 0; i < TOY.pairs; i++) { const a = draw() % 10; pairs.push([a, draw() % 10]); }
  const n = pairs.length;
  const ones = pairs.filter(([a, b]) => outOf(units(a, b)[0]) === 1).length;
  const rule = pairs.every(([a, b]) => outOf(units(a, b)[0]) === (a + b >= TOY.cut ? 1 : 0));
  // saliency: how far each unit moves when one input goes up by one (at a = b = 5)
  const move = (k, which) => Math.abs((which === 'a' ? units(6, 5) : units(5, 6))[k] - units(5, 5)[k]);
  const sal = { sumA: move(0, 'a'), sumB: move(0, 'b'), diffA: move(1, 'a'), diffB: move(1, 'b') };
  // feature visualisation: the input (scan order a, then b) that makes each unit largest
  const grid = []; for (let a = 0; a <= TOY.top; a++) for (let b = 0; b <= TOY.top; b++) grid.push([a, b]);
  const argmax = (k) => grid.reduce((m, p) => (units(...p)[k] > units(...m)[k] ? p : m), grid[0]);
  const pSum = argmax(0), pDiff = argmax(1);
  // probe: predict t = (a > b) from one unit with the best single threshold (either direction)
  const t = pairs.map(([a, b]) => a > b), nT = t.filter(Boolean).length;
  const common = Math.max(nT, n - nT) / n;
  const best = (vals) => { let top = 0; for (let cut = -TOY.cut; cut <= 2 * TOY.cut; cut++) { const hit = vals.reduce((c, v, i) => c + ((v >= cut) === t[i] ? 1 : 0), 0); top = Math.max(top, hit, n - hit); } return top / n; };
  const probeSum = best(pairs.map(([a, b]) => units(a, b)[0])), probeDiff = best(pairs.map(([a, b]) => units(a, b)[1]));
  // patching: copy one unit's value from the next pair into this pair's run, then read the output
  let chgSum = 0, chgDiff = 0;
  for (let i = 0; i < n; i++) {
    const [s, d] = units(...pairs[i]), [s2, d2] = units(...pairs[(i + 1) % n]);
    const base = run(s, d);
    if (run(s2, d) !== base) chgSum++;
    if (run(s, d2) !== base) chgDiff++;
  }
  return (memo = { n, ones, zeros: n - ones, onesShare: ones / n, rule, sal, pSum, pDiff, topSum: units(...pSum)[0], topDiff: units(...pDiff)[1], common, probeSum, probeDiff, chgSum, chgDiff, chgShare: chgSum / n });
}

// ---- published numbers (the IOI paper's own measurements on GPT-2 small) ----
export const IOI = { heads: 26, headShare: 1.1, classes: 7, ioOverS: 99.3, logitDiff: 3.56, ioProb: 49, examples: 100000 };

export function story() {
  const t = toy();
  return { t, ioi: IOI };
}

// ---- formatting ----
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const f2 = (x) => x.toFixed(2);
export const FORMULA = { toy: 'h_sum = a + b, h_diff = a - b, output = 1 if h_sum ≥ 10', patch: 'clean run, patched run, compare outputs' };
export const EXPR = {
  toyRun: `${fmtInt(TOY.pairs)} pairs of whole numbers from 0 to ${TOY.top}`,
  ioi: 'When Mary and John went to the store, John gave a drink to',
};
export const CMD = { sentence: EXPR.ioi };

// ---- quotes: [text, file under sources/] ----
const P = 't9-five-ways-look/papers/';
const AB = P + 'arxiv-1610.01644.txt', HL = P + 'arxiv-1909.03368.txt', SV = P + 'arxiv-1312.6034.txt', SC = P + 'arxiv-1810.03292.txt', IO = P + 'arxiv-2211.00593.txt';
export const Q = {
  probeMeasure: ['These probes do not affect the model training. They only measure the level of linear separability of the features at a given layer.', AB],
  probeGood: ['So a good probe, (one that reflects the representation), should be selective, achieving high linguistic task accuracy and low control task accuracy.', HL],
  probeAsk: ['But does this mean that the representations encode linguistic structure or just that the probe has learned the linguistic task?', HL],
  controlBy: ['By construction, these tasks can only be learned by the probe itself.', HL],
  maximise: ['The first one generates an image, which maximises the class score [5], thus visualising the notion of the class, captured by a ConvNet.', SV],
  saliencyMap: ['The second technique computes a class saliency map, specific to a given image and class.', SV],
  indep: ['some existing saliency methods are independent both of the model and of the data generating process.', SC],
  visual: ['This goes to show that visual inspection is a poor guide in judging whether an explanation is sensitive to the underlying model and data.', SC],
  causal: ['which we discovered using a combination of interpretability approaches relying on causal interventions.', IO],
  ioiTask: ['should be completed with “Mary”.', IO],
  ioiNums: ['Over 100,000 dataset examples, GPT-2 small has mean logit difference of 3.56 (IO predicted over S 99.3% of the time), and mean IO probability of 49%.', IO],
  circuit: ['We discover a circuit of 26 attention heads–1.1% of the total number of (head, token position) pairs–that completes the bulk of this task.', IO],
  patch: ['we patch the output of a set of heads and recompute the forward pass of the model after this modification.', IO],
  misleading: ['Explanations for model behavior can easily be misleading or non-rigorous', IO],
  criteria: ['faithfulness (the circuit can perform the task as well as the whole model), completeness (the circuit contains all the nodes used to perform the task)', IO],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  alain: { label: 'Alain and Bengio, Understanding intermediate layers using linear classifier probes (arXiv 1610.01644)', url: 'https://arxiv.org/abs/1610.01644' },
  hewitt: { label: 'Hewitt and Liang, Designing and Interpreting Probes with Control Tasks (arXiv 1909.03368)', url: 'https://arxiv.org/abs/1909.03368' },
  simonyan: { label: 'Simonyan, Vedaldi and Zisserman, Deep Inside Convolutional Networks: Visualising Image Classification Models and Saliency Maps (arXiv 1312.6034)', url: 'https://arxiv.org/abs/1312.6034' },
  adebayo: { label: 'Adebayo et al., Sanity Checks for Saliency Maps (arXiv 1810.03292)', url: 'https://arxiv.org/abs/1810.03292' },
  ioi: { label: 'Wang et al., Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small (arXiv 2211.00593)', url: 'https://arxiv.org/abs/2211.00593' },
};

export const WORK = {
  lead: 'Use this when someone shows you an explanation of what a model does inside, and you must decide how much to trust it.',
  rows: [
    { want: 'Read a claim about a model.', do: 'Name the method behind it (behaviour, saliency, feature visualisation, probe, intervention) and write down the one question that method answers.', check: 'If the claim is about cause ("this part makes the model do it"), only an intervention can support it.' },
    { want: 'Trust a probe score.', do: 'Ask what the same probe scores on a control: a control task (random outputs for each word type) or a model with random weights.', check: 'A high score with a high control score says the probe memorised, not that the model holds the feature.' },
    { want: 'Trust a saliency map.', do: 'Run the same method on the same model with its weights randomised, and compare the maps.', check: 'If the two maps look alike, the map does not depend on what the model learned.' },
    { want: 'Show that a part matters.', do: 'Copy that part\'s value from a different run into this run, rerun the rest, and compare the output with the clean run.', check: 'No change in the output means the rest of the model does not read that part for this task.' },
  ],
};

export const DEEPER = [
  { title: 'Linear classifier probes', url: SOURCES.alain.url, why: 'Where the word "probe" comes from: a classifier trained on a layer, kept apart from the model.' },
  { title: 'Control tasks for probes', url: SOURCES.hewitt.url, why: 'The test that tells a probe that reads the model from a probe that learned the task itself.' },
  { title: 'Sanity checks for saliency maps', url: SOURCES.adebayo.url, why: 'Randomise the model, and see which maps do not change.' },
  { title: 'A circuit for indirect object identification', url: SOURCES.ioi.url, why: 'A full example of tracing one behaviour in GPT-2 small with causal interventions.' },
];

export function quiz() {
  const { t } = story();
  return [
    { q: 'Which of the five methods can show that a part of the model causes an output, and why only that one?',
      a: 'The intervention. It changes one value inside the model and watches the output. The other four only look: at outputs, at input gradients, at the inputs a unit likes, or at what a probe can read.' },
    { q: `In our toy, the probe reads "a is larger than b" from the unit h_diff with ${pct(t.probeDiff, 0)} accuracy. Does the model use that unit?`,
      a: `No. Patching h_diff from another run changed the output ${fmtInt(t.chgDiff)} of ${fmtInt(t.n)} times, while patching h_sum changed it ${fmtInt(t.chgSum)} of ${fmtInt(t.n)} times. The probe says the information is there; the patch says whether it is read.` },
    { q: `A probe scores ${pct(t.probeSum)} on a question where always giving the common answer scores ${pct(t.common)}. What does that tell you?`,
      a: `Nothing: it did no better than the baseline. A probe score means something only against a baseline (our toy's common answer, or a control task in Hewitt and Liang's paper).` },
    { q: 'The saliency numbers for h_sum and h_diff in our toy are the same. What can saliency not tell you here?',
      a: `Which unit the output reads. Both units respond to a step of one in either input by the same amount (${fmtInt(t.sal.sumA)}), but only one of them reaches the output.` },
    { q: 'A saliency map looks sensible. Is that enough to trust it?',
      a: 'No. Adebayo et al. found that some saliency methods give maps independent of the model and of the data, and that looking at the picture is a poor guide. Randomise the model and compare.' },
  ];
}
