// Lesson 8.23, "Merging models": the single source of truth for every fact and number.
// Facts: the saved files under sources/t8-merging-models/ (README.txt says how each was saved).
// tests/check-t8-merging-models.mjs finds every quote below, word for word, in its saved file.
// The demos are ours: a toy with 400 weights and two skills, and a four-unit network. Their numbers are computed, not measured on any real model.

export const CHECKED = '1 Dec 2026';
export const MERGEKIT_VERSION = 'v0.1.5';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);

// ---- toy 1: two fine-tunes of one base, as two task vectors --------------------------------------------------------------------------
export const RNG = { mul: 48271, mod: 2147483647 };       // Park-Miller, the same in the Python cell
export const TOY = {
  n: 400,                       // weights in the toy model
  a: 1,                         // size of a real change on a weight a skill needs
  noise: 0.6,                   // every weight also drifts by a random amount in (-noise, noise) during fine-tuning
  supA: [0, 60], supB: [40, 100],   // the weights each skill needs: index ranges [from, to)
  seedA: 11, seedB: 23,
  density: 0.2,                 // TIES keeps this share of each task vector, the biggest by size
  lamSteps: 10,                 // scale grid: 1/10, 2/10, ... 10/10
};
const lcg = (seed) => { let x = seed; return () => { x = (x * RNG.mul) % RNG.mod; return (x / RNG.mod) * 2 - 1; }; };   // a number in (-1, 1)
const inSup = (i, [lo, hi]) => i >= lo && i < hi;
export function vectors() {
  const make = (seed, sup) => { const r = lcg(seed); const v = []; for (let i = 0; i < TOY.n; i++) { const s = r(), z = r() * TOY.noise; v.push((inSup(i, sup) ? (s < 0 ? -TOY.a : TOY.a) : 0) + z); } return v; };
  return { A: make(TOY.seedA, TOY.supA), B: make(TOY.seedB, TOY.supB) };
}
// How much of skill k a merged change d gives: 1 means d equals that skill's own task vector on the weights the skill needs, 0 means no help, below 0 means worse than the base.
export function gain(d, tau, sup) {
  let err = 0, tot = 0;
  for (let i = sup[0]; i < sup[1]; i++) { const e = d[i] - tau[i]; err += e * e; tot += tau[i] * tau[i]; }
  return 1 - err / tot;
}
export const scores = (d, A, B) => ({ a: gain(d, A, TOY.supA), b: gain(d, B, TOY.supB) });
export const mean = (s) => (s.a + s.b) / 2;
const add = (A, B, la, lb) => A.map((x, i) => la * x + lb * B[i]);
export function trim(v, density) {                           // keep the biggest entries by size, zero the rest (ties go to the lower index)
  const k = Math.round(density * v.length);
  const order = v.map((x, i) => i).sort((p, q) => Math.abs(v[q]) - Math.abs(v[p]) || p - q);
  const out = v.map(() => 0);
  for (let j = 0; j < k; j++) out[order[j]] = v[order[j]];
  return out;
}
export function tiesMerge(vs, density) {                     // trim, elect the sign with more total movement, mean of the entries that agree
  const t = vs.map((v) => trim(v, density));
  return t[0].map((_, i) => {
    const sum = t.reduce((s, v) => s + v[i], 0), sign = Math.sign(sum);
    const agree = t.map((v) => v[i]).filter((x) => x !== 0 && Math.sign(x) === sign);
    return agree.length ? agree.reduce((s, x) => s + x, 0) / agree.length : 0;
  });
}
export function bestScale(make, A, B) {                      // the toy has no held-out set: we pick the scale on its own score (optimistic, for every method alike)
  let best = null;
  for (let j = 1; j <= TOY.lamSteps; j++) { const lam = j / TOY.lamSteps, d = make().map((x) => lam * x), sc = scores(d, A, B); if (!best || mean(sc) > mean(best.sc) + 1e-12) best = { lam, sc }; }
  return best;
}

// ---- toy 2: why the same start matters: two copies of one network with the hidden units in a different order ----------------------------
export const NET = { inputs: 2, hidden: 4, seed: 5, points: 50, seedX: 9 };
export function net() {
  const r = lcg(NET.seed);
  const W1 = Array.from({ length: NET.hidden }, () => Array.from({ length: NET.inputs }, () => r()));
  const w2 = Array.from({ length: NET.hidden }, () => r());
  const rx = lcg(NET.seedX), xs = Array.from({ length: NET.points }, () => Array.from({ length: NET.inputs }, () => rx()));
  const out = (W, w, x) => W.reduce((s, row, h) => s + w[h] * Math.max(0, row.reduce((t, a, j) => t + a * x[j], 0)), 0);
  const order = Array.from({ length: NET.hidden }, (_, h) => (h + 1) % NET.hidden);       // second copy: hidden unit h sits where unit h+1 was
  const W1b = order.map((h) => W1[h]), w2b = order.map((h) => w2[h]);
  const W1m = W1.map((row, h) => row.map((a, j) => (a + W1b[h][j]) / 2)), w2m = w2.map((a, h) => (a + w2b[h]) / 2);
  const gap = (W, w) => xs.reduce((s, x) => s + (out(W, w, x) - out(W1, w2, x)) ** 2, 0) / xs.length;
  const spread = xs.reduce((s, x) => s + out(W1, w2, x) ** 2, 0) / xs.length;
  return { copy: gap(W1b, w2b), merged: gap(W1m, w2m), spread };
}

// ---- the real measurements, as printed in the saved papers (named setups; none is ours) -----------------------------------------------
export const PUB = {
  taPair: 98.9, taAll: 91.2,                            // Ilharco et al.: CLIP image classifiers, eight tasks, normalised accuracy (%)
  soup: { best: 90.78, soup: 90.94, ft: 90.47 },        // Wortsman et al.: ViT-G/14 (JFT-3B) on ImageNet, top-1 (%)
  ties: { vitB: { ft: 90.5, ta: 70.1, ties: 73.6 }, vitL: { ft: 94.2, ta: 84.5, ties: 86.0 } },   // Yadav et al., Table 1, with validation set, average over eight tasks (%)
  dareP: 0.9,                                           // the rate in the DARE paper's example
};
export const CFG = { totalBytes: 16381470720, bytesPerParam: 2, models: 3 };

export function story() {
  const { A, B } = vectors(), n = TOY.n;
  const alone = { a: scores(A, A, B), b: scores(B, A, B) };
  const avg = scores(add(A, B, 0.5, 0.5), A, B);
  const sum1 = scores(add(A, B, 1, 1), A, B);
  const taBest = bestScale(() => add(A, B, 1, 1), A, B);
  const trimmed = [trim(A, TOY.density), trim(B, TOY.density)];
  const trimBest = bestScale(() => add(trimmed[0], trimmed[1], 1, 1), A, B);
  const tiesBest = bestScale(() => tiesMerge([A, B], TOY.density), A, B);
  const lamCurve = []; for (let j = 1; j <= TOY.lamSteps; j++) { const lam = j / TOY.lamSteps, sc = scores(add(A, B, lam, lam), A, B); lamCurve.push({ lam, a: sc.a, b: sc.b, mean: mean(sc) }); }
  // overlap and conflicts
  let overlap = 0, conflict = 0, keptSignal = 0, keptNoise = 0;
  for (let i = TOY.supB[0]; i < TOY.supA[1]; i++) { overlap++; if (Math.sign(A[i]) !== Math.sign(B[i])) conflict++; }
  const k = Math.round(TOY.density * n);
  for (const v of [A, B]) { const t = trim(v, TOY.density); const sup = v === A ? TOY.supA : TOY.supB; t.forEach((x, i) => { if (x !== 0) { if (inSup(i, sup)) keptSignal++; else keptNoise++; } }); }
  const supSize = TOY.supA[1] - TOY.supA[0];
  const total = CFG.totalBytes / CFG.bytesPerParam;
  const p = PUB.dareP;
  const rows = [
    { id: 'a', label: 'A alone', a: alone.a.a, b: alone.a.b },
    { id: 'b', label: 'B alone', a: alone.b.a, b: alone.b.b },
    { id: 'avg', label: 'average', a: avg.a, b: avg.b },
    { id: 'sum', label: 'add, scale 1', a: sum1.a, b: sum1.b },
    { id: 'ta', label: 'add, tuned', a: taBest.sc.a, b: taBest.sc.b, lam: taBest.lam },
    { id: 'trim', label: 'trim, add', a: trimBest.sc.a, b: trimBest.sc.b, lam: trimBest.lam },
    { id: 'ties', label: 'TIES', a: tiesBest.sc.a, b: tiesBest.sc.b, lam: tiesBest.lam },
  ].map((r) => ({ ...r, mean: (r.a + r.b) / 2 }));
  const by = Object.fromEntries(rows.map((r) => [r.id, r]));
  const nt = net();
  return {
    rows, by, lamCurve, overlap, conflict, agree: overlap - conflict, supSize, keep: k, keptSignal, keptNoise,
    keptPerTask: [keptSignal, keptNoise],
    soupLift: PUB.soup.soup - PUB.soup.best, soupOverFt: PUB.soup.soup - PUB.soup.ft,
    tiesGapB: PUB.ties.vitB.ties - PUB.ties.vitB.ta, tiesGapL: PUB.ties.vitL.ties - PUB.ties.vitL.ta,
    tiesLeftB: PUB.ties.vitB.ft - PUB.ties.vitB.ties, tiesLeftL: PUB.ties.vitL.ft - PUB.ties.vitL.ties,
    net: nt,
    dare: { p, keep: 1 - p, rescale: 1 / (1 - p), expected: (1 - p) * (1 / (1 - p)) },
    total, perModelBytes: CFG.totalBytes, readBytes: CFG.totalBytes * CFG.models, trimmedNumbers: Math.round(TOY.density * total),
    perModelGB: CFG.totalBytes / 1e9, readGB: (CFG.totalBytes * CFG.models) / 1e9, trimmedB: Math.round(TOY.density * total) / 1e9,
    barsMean: rows.map((r) => ({ label: r.label, v: r.mean })),
  };
}

// ---- formatting ---------------------------------------------------------------------------------------------------------------------
export const EXPR = {
  taskVector: 'fine-tuned weights − base weights',
  merged: 'base weights + scale × (sum of the task vectors)',
  average: 'sum of the models ÷ number of models',
  gain: '1 − (squared error on the weights the skill needs) ÷ (squared size of its task vector)',
  dare: 'keep each change with chance (1 − p), then multiply the kept ones by 1 ÷ (1 − p)',
  size: 'weights × 2 bytes',
};
export const FORMULA = { merge: 'base + scale × (task vector A + task vector B)' };
export const CMD = { run: 'mergekit-yaml', method: 'merge_method', base: 'base_model', density: 'density', lambda: 'lambda' };

// ---- quotes: [text, file under sources/] ----
const D = 't8-merging-models/';
const TA = D + '2212.04089.txt', SOUP = D + '2203.05482.txt', TIES = D + '2306.01708.txt', DARE = D + '2311.03099.txt', MK = D + '2403.13257.txt';
const MKR = D + 'mergekit-v0.1.5-README.md', MKD = D + 'mergekit-v0.1.5-docs-merge_methods.md', SMOL = D + 'smol-training-playbook.txt';
export const Q = {
  smol: ['as well as the dark arts and alchemy of model merging.', SMOL],
  taDef: ['We build task vectors by subtracting the weights of a pre-trained model from the weights of the same model after fine-tuning on a task.', TA],
  taDir: ['A task vector specifies a direction in the weight space of a pre-trained model, such that movement in that direction improves performance on the task.', TA],
  taValid: ['In our experiments, the scaling term is determined using held-out validation sets.', TA],
  taLimit: ['Task vectors are restricted to models with the same architecture, since they depend on element-wise operations on model weights.', TA],
  taInit: ['in all of our experiments we perform arithmetic operations only on models fine-tuned from the same pre-trained initialization', TA],
  taPair: ['adding pairs of task vectors leads to a single model that outperforms the zero-shot model by a large margin, and is competitive with using two specialized models (98.9% normalized accuracy on average).', TA],
  taAll: ['When all task vectors are available, the best model produced by adding task vectors reaches an average performance of 91.2%, despite compressing several models into one.', TA],
  taNorm: ['we normalize accuracy on each task by the accuracy of the model fine-tuned on that task.', TA],
  taOrtho: ['We observe that vectors from different tasks are typically close to orthogonal, and speculate that this enables the combination of task vectors via addition with minimal interference.', TA],
  soupAbs: ['we may average many models without incurring any additional inference or memory costs', SOUP],
  soupBasin: ['fine-tuned models optimized independently from the same pre-trained initialization lie in the same basin of the error landscape', SOUP],
  soupGreedy: ['The greedy soup adds models sequentially to the model soup, keeping a model in the soup if accuracy on the held-out validation set does not decrease.', SOUP],
  soupTable: ['ViT-G (reevaluated) 90.47 82.06 Best model in 90.78 84.68 hyperparam search Greedy soup 90.94 85.02', SOUP],
  soupSetup: ['fine-tuning a JFT-3B pre-trained ViT-G/14 model on ImageNet.', SOUP],
  tiesTwo: ['interference due to redundant parameter values and (b) disagreement on the sign of a given parameter\'s values across models.', TIES],
  tiesRedundant: ['This shows that many parameter changes introduced during fine-tuning are redundant.', TIES],
  tiesSign: ['Different fine-tuned models might introduce opposing changes to a parameter in their task vectors, causing interference due to conflicting signs', TIES],
  tiesConflicts: ['sign conflicts occur even when merging only 2 models from different tasks', TIES],
  tiesElect: ['we choose the sign with the highest total magnitude across all relevant models.', TIES],
  tiesZero: ['Note that the disjoint mean always ignores the zero values.', TIES],
  tiesAblate: ['Table 12 shows that all components of the method are crucial for optimal performance.', TIES],
  tiesFT: ['Fine-tuned - 71.4 82.8 88.8 90.5 94.2', TIES],
  tiesRow: ['Task Arithmetic [ 29 ] ✓ 63.9 73.2 73.3 70.1 84.5 Ties-Merging ✓ 66.4 [ +2.5 ] 73.9 [ +0.7 ] 76.9 [ +3.6 ] 73.6 [ +1.8 ] 86.0 [ +1.5 ]', TIES],
  tiesVit: ['We employ two variants of the CLIP model', TIES],
  dare90: ['DARE can effectively eliminate 90% or even 99% delta parameters of WizardMath on GSM8K.', DARE],
  dareDef: ['randomly sets certain delta parameters to zeros with a drop rate p and subsequently rescales the remaining ones by a factor of 1/(1-p)', DARE],
  dareBig: ['DARE can eliminate up to 99% delta parameters with minimal impact on the performance when the LM\'s parameters reach 70 billion', DARE],
  dareSft: ['SFT delta parameter value ranges are typically small (within 0.002) with extreme redundancy', DARE],
  dareRescale: ['The rescale operation is crucial to guarantee the success of DARE, and dropping 30% or 40% delta parameters without rescaling would noticeably lead to worse results.', DARE],
  dareNoGpu: ['can acquire new capabilities by assimilating parameters from homologous models without retraining or GPUs.', DARE],
  dareAvg: ['For decoder-based LMs, simply averaging the parameters can already yield satisfactory results.', DARE],
  mkCpu: ['Merges can be run entirely on CPU or accelerated with as little as 8 GB of VRAM.', MKR],
  mkLoad: ['By loading only the tensors necessary for each individual operation into working memory, MergeKit can scale from a high-end research cluster all the way down to a personal laptop with no GPU and limited Random-Access Memory (RAM).', MK],
  mkYaml: ['The primary interface for MergeKit is through YAML configuration files', MK],
  mkTa: ['Computes "task vectors" for each model by subtracting a `base_model`.', MKD],
  mkTies: ['Builds on Task Arithmetic by sparsifying task vectors and applying a sign consensus algorithm.', MKD],
  mkLinear: ['Computes a simple weighted average of the parameters from the input models.', MKD],
  mkSlerp: ['Performs Spherical Linear Interpolation in the weight space between two models.', MKD],
  mkDare: ['DARE uses random pruning with a novel rescaling technique', MKD],
  mkKeys: ['Specifies the base model used in some merging methods.', MKR],
  mkDensity: ['Fraction of weights to retain in each sparsified task vector', MKD],
  cfgBytes: ['"total_size": 16381470720', D + 'Qwen_Qwen3-8B-safetensors-index.json'],
};
export const say = (k) => Q[k][0];

const GH = (org, repo, ver, path) => `https://github.com/${org}/${repo}/blob/${ver}/${path}`;
export const SOURCES = {
  ta: { label: 'Ilharco et al., "Editing Models with Task Arithmetic" (arXiv, CLIP image models)', url: 'https://arxiv.org/abs/2212.04089' },
  soup: { label: 'Wortsman et al., "Model soups" (arXiv, CLIP, ALIGN and ViT-G on ImageNet)', url: 'https://arxiv.org/abs/2203.05482' },
  ties: { label: 'Yadav et al., "TIES-Merging: Resolving Interference When Merging Models" (arXiv, CLIP, T5 and (IA)3)', url: 'https://arxiv.org/abs/2306.01708' },
  dare: { label: 'Yu et al., "Language Models are Super Mario" (arXiv, DARE, WizardLM and WizardMath)', url: 'https://arxiv.org/abs/2311.03099' },
  mk: { label: 'Goddard et al., "Arcee\'s MergeKit: A Toolkit for Merging Large Language Models" (arXiv)', url: 'https://arxiv.org/abs/2403.13257' },
  mkdocs: { label: `mergekit ${MERGEKIT_VERSION}: README and merge method guide (GitHub)`, url: GH('arcee-ai', 'mergekit', MERGEKIT_VERSION, 'docs/merge_methods.md') },
  smol: { label: 'Hugging Face, "The Smol Training Playbook" (the post-training chapter names model merging)', url: 'https://huggingfacetb-smol-training-playbook.hf.space/' },
  qwen: { label: 'Qwen3-8B weight index (file size)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/model.safetensors.index.json' },
};

export const WORK = {
  lead: 'Use this when you have two or more fine-tunes of the same base model and want one model, without another training run.',
  rows: [
    { want: 'Check the models can be merged.', do: 'Confirm they were all fine-tuned from the same base checkpoint and have the same architecture.', check: 'The tensor names and shapes match one for one.' },
    { want: 'Set a score for each skill.', do: 'Score the base and each fine-tune on held-out tests for every skill you want to keep, before merging.', check: 'You have a table of scores to compare the merge with.' },
    { want: 'Start with the simplest merge.', do: 'Average, or add the task vectors with a scale, and sweep the scale on the held-out tests.', check: 'Each skill stays close to its own fine-tune, and no skill falls below your floor.' },
    { want: 'Try trimming only if the simple merge interferes.', do: 'Run TIES or DARE with a density sweep, using the same held-out tests.', check: 'The scores beat the simple merge on the skill that was hurt.' },
    { want: 'Keep the recipe.', do: 'Save the merge configuration file with the base, the models, the method and the numbers.', check: 'Someone else can repeat the merge and get the same weights.' },
  ],
};

export const DEEPER = [
  { title: 'Editing Models with Task Arithmetic', url: SOURCES.ta.url, why: 'Task vectors, adding and negating them, and the limits on architecture and starting point.' },
  { title: 'TIES-Merging', url: SOURCES.ties.url, why: 'Why redundant changes and sign conflicts hurt a merge, and the trim, elect and merge steps.' },
  { title: 'Language Models are Super Mario', url: SOURCES.dare.url, why: 'Dropping most of the fine-tuning changes at random and rescaling the rest, on language models.' },
  { title: 'mergekit merge method guide', url: SOURCES.mkdocs.url, why: 'Every method the toolkit offers, with its settings and when to use it.' },
];

export function quiz() {
  const s = story(), b = s.by;
  return [
    { q: 'What is a task vector, and why does merging need a shared base?',
      a: `It is ${EXPR.taskVector}. Merging adds these differences back onto one base, so every model must start from that same base and share its architecture. The paper says: "${say('taLimit')}" Our toy: ${EXPR.merged}.` },
    { q: 'In the toy, why does the plain average give each skill less than its own fine-tune?',
      a: `Each task vector is cut in half. Averaging two models is the same as adding their task vectors with a scale of one half, so in our toy skill A gets ${f2(b.avg.a)} and skill B gets ${f2(b.avg.b)}, against ${f2(b.a.a)} for each model on its own skill. The paper chooses the scale on held-out tests: "${say('taValid')}"` },
    { q: 'Two fine-tunes change the same weight in opposite directions. What does each method do with it?',
      a: `Adding lets the two changes cancel. TIES picks the sign with more total movement and keeps only the changes that agree with it, so one skill gets its change and the other loses it. In our toy ${s.conflict} of the ${s.overlap} shared weights have opposite signs. TIES scored ${f2(b.ties.mean)} on average against ${f2(b.ta.mean)} for adding with its best scale, but that is one toy, not a ranking.` },
    { q: 'DARE drops most of the changes. Why does it rescale the rest?',
      a: `So the expected change stays the same. With a drop rate of ${s.dare.p}, a change survives with chance ${s.dare.keep.toFixed(1)} and is multiplied by ${s.dare.rescale.toFixed(0)}, so on average it is ${s.dare.expected.toFixed(1)} times the original. The paper: "${say('dareRescale')}"` },
    { q: 'In our demo, a copy of a network with its hidden units in a different order computes the same function. Why does averaging the two still break it?',
      a: `The two copies compute the same function (mean squared output gap ${f3(s.net.copy)}), but averaging weights position by position mixes unit one of one copy with unit two of the other. The merged network's output gap is ${f3(s.net.merged)}, against an output spread of ${f3(s.net.spread)}. Fine-tunes from one base keep their units in place, which is why a shared base matters.` },
  ];
}
