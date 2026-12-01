// Lesson 9.12, "Sparse autoencoders": the single source of truth for every fact and number.
// Facts: the saved files under sources/t9-sparse-autoencoders/ (README.txt says how each was made).
// The toy (three features in two neurons, a small sparse autoencoder trained by plain gradient descent) is our own arithmetic;
// lessons/t9-sparse-autoencoders/t9-sparse-autoencoders.py prints the same lines. tests/check-t9-sparse-autoencoders.mjs finds every quote below, word for word, in its saved file.
export const CHECKED = '1 Dec 2026';

// ---- the toy -----------------------------------------------------------------------------------------------------------------
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell
export const S3 = Math.sqrt(3) / 2;
export const TRUE = [[0, 1], [-S3, -0.5], [S3, -0.5]];   // three feature directions, 120 degrees apart, in a layer of two neurons
export const TOY = { neurons: 2, features: 3, samples: 500, p: 0.2, steps: 400, lr: 0.3, dataSeed: 7, initSeed: 11, lambdas: [0, 0.1, 0.3, 1], wide: 12, wideLambdas: [0.3, 1] };
const uniform = (st) => { st.x = (st.x * RNG.mul) % RNG.mod; return st.x / RNG.mod; };

let dataMemo = null;
function data() {
  if (dataMemo) return dataMemo;
  const rng = { x: TOY.dataSeed }, X = [], alone = [];
  for (let n = 0; n < TOY.samples; n++) {
    const x = [0, 0], on = [];
    TRUE.forEach((d, i) => { if (uniform(rng) < TOY.p) { x[0] += d[0]; x[1] += d[1]; on.push(i); } });
    X.push(x); alone.push(on.length === 1 ? on[0] : -1);
  }
  return (dataMemo = { X, alone });
}
export function train(k, lam) {
  const { X } = data(), N = X.length, rng = { x: TOY.initSeed }, Wd = [];
  for (let j = 0; j < k; j++) { const a = uniform(rng) - 0.5, b = uniform(rng) - 0.5, n = Math.sqrt(a * a + b * b); Wd.push([a / n, b / n]); }
  const We = Wd.map((r) => r.slice()), be = new Array(k).fill(0);
  for (let it = 0; it < TOY.steps; it++) {
    const gWe = Wd.map(() => [0, 0]), gWd = Wd.map(() => [0, 0]), gbe = new Array(k).fill(0);
    for (const x of X) {
      const h = [], f = [];
      for (let j = 0; j < k; j++) { const v = We[j][0] * x[0] + We[j][1] * x[1] + be[j]; h.push(v); f.push(v > 0 ? v : 0); }
      let s0 = 0, s1 = 0;
      for (let j = 0; j < k; j++) s0 += Wd[j][0] * f[j];
      for (let j = 0; j < k; j++) s1 += Wd[j][1] * f[j];
      const r0 = s0 - x[0], r1 = s1 - x[1];
      for (let j = 0; j < k; j++) {
        gWd[j][0] += 2 * r0 * f[j]; gWd[j][1] += 2 * r1 * f[j];
        if (h[j] > 0) { const dh = 2 * (Wd[j][0] * r0 + Wd[j][1] * r1) + lam; gWe[j][0] += dh * x[0]; gWe[j][1] += dh * x[1]; gbe[j] += dh; }
      }
    }
    for (let j = 0; j < k; j++) {
      for (let c = 0; c < 2; c++) { We[j][c] -= (TOY.lr * gWe[j][c]) / N; Wd[j][c] -= (TOY.lr * gWd[j][c]) / N; }
      be[j] -= (TOY.lr * gbe[j]) / N;
      const n = Math.sqrt(Wd[j][0] * Wd[j][0] + Wd[j][1] * Wd[j][1]);
      Wd[j][0] /= n; Wd[j][1] /= n;
    }
  }
  return { We, be, Wd };
}
const runMemo = new Map();
export function measure(k, lam) {
  const key = `${k}/${lam}`;
  if (runMemo.has(key)) return runMemo.get(key);
  const { X, alone: who } = data(), N = X.length, { We, be, Wd } = train(k, lam);
  let mse = 0, active = 0;
  const fires = new Array(k).fill(0), sumAlone = [0, 0, 0], count = [0, 0, 0];
  X.forEach((x, n) => {
    const f = [];
    for (let j = 0; j < k; j++) f.push(Math.max(0, We[j][0] * x[0] + We[j][1] * x[1] + be[j]));
    let s0 = 0, s1 = 0;
    for (let j = 0; j < k; j++) s0 += Wd[j][0] * f[j];
    for (let j = 0; j < k; j++) s1 += Wd[j][1] * f[j];
    const r0 = s0 - x[0], r1 = s1 - x[1];
    mse += r0 * r0 + r1 * r1;
    for (let j = 0; j < k; j++) if (f[j] > 0) { active++; fires[j]++; }
    if (who[n] >= 0) { sumAlone[who[n]] += Math.max(...f); count[who[n]]++; }
  });
  const dot = (j, t) => Wd[j][0] * t[0] + Wd[j][1] * t[1];
  const res = {
    k, lam, mse: mse / N, active: active / N, dead: fires.filter((c) => c === 0).length,
    match: TRUE.map((t) => Math.max(...Wd.map((_, j) => dot(j, t)))),
    near: TRUE.map((t) => Wd.filter((_, j) => dot(j, t) > 0.95).length),
    alone: sumAlone.map((s, i) => s / count[i]),
  };
  runMemo.set(key, res);
  return res;
}

// ---- a hierarchy: B only ever appears together with A (hand-built dictionaries, not trained) -----------------------------------
export const HIER = { a: [1, 0], b: [0.5, S3], pa: 0.3, pb: 0.5 };
export function hierarchy() {
  const { a, b, pa, pb } = HIER, ab = Math.sqrt((a[0] + b[0]) * (a[0] + b[0]) + (a[1] + b[1]) * (a[1] + b[1]));
  const sep = pa * 1 + pa * pb * 1, mix = pa * (1 - pb) * 1 + pa * pb * ab;
  return { ab, sep, mix, saved: sep - mix, recall: 1 - pb, pa, pb, both: 1 + 1 };
}

// ---- numbers read from the papers (checked against the quotes in the test) ------------------------------------------------------
export const PPL = { before: 25, after: 40 };           // Cunningham et al.: Pythia-70M, layer 2 residual stream, the Pile
export const DEAD = { totalM: 34, aliveM: 12, upTo: 90 }; // Gao et al.: Templeton et al.'s 34 million latents, 12 million alive; "up to 90%" in Gao's own ablations
export const SHRINK_PAPER = { lam: 1, got: '1/2', want: 1 };

export function story() {
  const h = hierarchy(), s = TOY;
  const sweep = s.lambdas.map((l) => measure(s.features, l));
  const wide = s.wideLambdas.map((l) => measure(s.wide, l));
  const at = (l) => sweep.find((r) => r.lam === l), wideAt = (l) => wide.find((r) => r.lam === l);
  const lost = (r) => r.match.filter((m) => m < 0.9).length;
  return {
    ...s, s3: S3, half: 0.5, one: 1, sweep, wideRuns: wide, hier: h,
    neuronRows: TRUE.map((d) => ({ n1: Math.abs(d[0]), n2: Math.abs(d[1]) })),
    formula: s.lambdas.slice(1).map((l) => ({ lam: l, best: 1 - l / 2 })),
    plain: at(0), good: at(0.1), mid: at(0.3), strong: at(1),
    lostStrong: lost(at(1)), wideMid: wideAt(0.3), wideStrong: wideAt(1),
    shrinkMid: at(0.3).alone[0], shrinkStrong: at(1).alone[0],
    ppl: PPL, dead: { ...DEAD, deadM: DEAD.totalM - DEAD.aliveM, deadShare: (DEAD.totalM - DEAD.aliveM) / DEAD.totalM },
    expectActive: s.p * s.features,
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const FORMULA = {
  loss: 'rebuild error + λ × sum of activations',
  best: 'best size = 1 − λ ÷ 2',
  enc: 'f = ReLU(W_enc x + b)',
  dec: 'x̂ = W_dec f',
};
export const CMD = { loss: 'loss = |x − x̂|² + λ · Σ f' };
export const EXPR = {
  absorbed: 'one latent along A+B, size |A+B|',
  perSample: 'mean total activation per sample',
};

// ---- quotes: [text, file under sources/] ----
const D = 't9-sparse-autoencoders/';
const AXB = D + 'arxiv-2501.17148.txt', GDM = D + 'af-4uXCAJNuPKtKBsi28.txt';
const CUN = D + 'arxiv-2309.08600.txt', GAT = D + 'arxiv-2404.16014.txt', GAO = D + 'arxiv-2406.04093.txt', CHA = D + 'arxiv-2409.14507.txt';
export const Q = {
  cunLearn: ['These autoencoders learn sets of sparsely activating features that are more interpretable and monosemantic than directions identified by alternative approaches, where interpretability is measured by automated methods.', CUN],
  cunSparse: ['Features must be sufficiently sparsely activating for superposition to arise because, without high sparsity, interference between non-orthogonal features prevents any performance gain from superposition.', CUN],
  cunRecon: ["we do not achieve 0 reconstruction loss (Equation 4 ), indicating that our dictionaries fail to capture all the information in a layer's activations.", CUN],
  cunPpl: ['replacing the residual stream activations in layer 2 of Pythia-70M with our reconstruction of those activations increases the perplexity on the Pile ( Gao et al., 2020 ) from 25 to 40.', CUN],
  gatBias: ['In SAEs, the L1 penalty used to encourage sparsity introduces many undesirable biases, such as shrinkage – systematic underestimation of feature activations.', GAT],
  gatHalf: ['a single-feature SAE (with L1 coefficient ) reconstructs 1/2 rather than 1 when minimizing Equation 4', GAT],
  gatSeparate: ['The key insight of Gated SAEs is to separate the functionality of (a) determining which directions to use and (b) estimating the magnitudes of those directions', GAT],
  gaoShrink: ['A major drawback of the L 1 penalty is that it tends to shrink all activations toward zero', GAO],
  gaoTopK: ['Our proposed TopK activation function prevents activation shrinkage, as it entirely removes the need for an L 1 penalty.', GAO],
  gaoDead: ['In larger autoencoders, an increasingly large proportion of latents stop activating entirely at some point in training.', GAO],
  gaoAlive: ['Templeton et al. (2024) train a 34 million latent autoencoder with only 12 million alive latents', GAO],
  gaoNinety: ['in our ablations we find up to 90% dead latents', GAO],
  chaCoin: ['We coin this phenomenon feature absorption , and show that it is caused by optimizing for sparsity in SAEs whenever the underlying features form a hierarchy.', CHA],
  chaSplit: ['a feature represented in a single latent in a smaller SAE can split into two or more latents in a larger SAE.', CHA],
  axDetect: ['For concept detection, representation-based methods such as difference-in-means, perform the best.', AXB],
  axDiff: ['DiffMean uses the difference between averaged representations from two classes of inputs as a steering vector', AXB],
  axProbe: ['The linear probe learns to classify tokens as concept-relevant by projecting representations onto a learned direction just as in DiffMean.', AXB],
  gdmNeg: ['Sadly, our core results are negative: Dense linear probes perform nearly perfectly, including out of distribution.', GDM],
  gdmHalf: ['Finetuning SAEs on specialised chat data helps, but only closes about half the gap to dense linear probes.', GDM],
  gdmLoss: ['Linear probes trained only on the SAE reconstruction are also significantly worse than linear probes on the residual stream OOD, suggesting that SAEs are discarding information relevant to the target concept', GDM],
  chaRobust: ['we show that sparse decomposition and splitting of hierarchical features is not robust.', CHA],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  cunningham: { label: 'Cunningham, Ewart, Riggs, Huben and Sharkey, Sparse Autoencoders Find Highly Interpretable Features in Language Models (arXiv 2309.08600, v3)', url: 'https://arxiv.org/abs/2309.08600' },
  gated: { label: 'Rajamanoharan et al., Improving Dictionary Learning with Gated Sparse Autoencoders (arXiv 2404.16014, v2)', url: 'https://arxiv.org/abs/2404.16014' },
  gao: { label: 'Gao et al., Scaling and evaluating sparse autoencoders (arXiv 2406.04093, v1)', url: 'https://arxiv.org/abs/2406.04093' },
  chanin: { label: 'Chanin, Wilken-Smith, Dulka, Bhatnagar, Golechha and Bloom, A is for Absorption: Studying Feature Splitting and Absorption in Sparse Autoencoders (arXiv 2409.14507, v6)', url: 'https://arxiv.org/abs/2409.14507' },
  axbench: { label: 'Wu et al., AxBench: Steering LLMs? Even Simple Baselines Outperform Sparse Autoencoders (arXiv 2501.17148)', url: 'https://arxiv.org/abs/2501.17148' },
  gdm: { label: 'Smith, Rajamanoharan, Conmy, McDougall, Lieberum, Kramar, Shah and Nanda, Negative Results for SAEs On Downstream Tasks and Deprioritising SAE Research (Alignment Forum post, Google DeepMind mech interp team, progress update two)', url: 'https://www.alignmentforum.org/posts/4uXCAJNuPKtKBsi28/sae-progress-update-2-draft' },
};

export const WORK = {
  lead: 'Use this when you are handed a trained sparse autoencoder (a "dictionary") for some layer of a model and want to know how far to trust its features.',
  rows: [
    { want: 'Know what you are looking at.', do: 'Write down the layer, the number of latents, the penalty or top-k setting, and the data it was trained on. A feature name means nothing without them.', check: 'Ask whether you could rebuild the exact dictionary from that note.' },
    { want: 'See how much the dictionary loses.', do: 'Put the rebuilt activations back into the model and compare the loss or perplexity with the original run, not only the rebuild error.', check: 'Compare with a baseline such as zeroing the layer, so the gap has a scale.' },
    { want: 'Look for dead and crowded latents.', do: 'Count latents that never fire on a large sample, and list latents whose decoder directions are nearly the same.', check: 'A large dead share wastes the dictionary; a crowd of near copies may be one feature split in pieces.' },
    { want: 'Check the size of the activations.', do: 'Find a feature that is clearly on, and compare the dictionary\'s activation with the size the model really uses (for example by patching the true value back in).', check: 'A steady shortfall points to shrinkage from the penalty.' },
    { want: 'Test a feature before you name it.', do: 'Read its top examples, then ablate or patch it and see if the behaviour you claim changes.', check: 'A label that came from examples alone is a guess about what the feature does. Also try a linear probe or a difference-in-means direction on the same task; if it does as well, the dictionary added little.' },
  ],
};

export const DEEPER = [
  { title: 'Sparse Autoencoders Find Highly Interpretable Features in Language Models', url: SOURCES.cunningham.url, why: 'The paper that set up the recipe on a small language model: the dictionary view, automatic scoring of features, and a plain list of what was lost.' },
  { title: 'Improving Dictionary Learning with Gated Sparse Autoencoders', url: SOURCES.gated.url, why: 'Why the penalty shrinks activations, and a design that separates which features are on from how big they are.' },
  { title: 'Scaling and evaluating sparse autoencoders', url: SOURCES.gao.url, why: 'Dead latents at large size, the top-k rule that removes the penalty, and ways to score a dictionary.' },
  { title: 'A is for Absorption', url: SOURCES.chanin.url, why: 'How a latent can go quiet exactly where a more specific latent takes over, shown in a toy and measured on real dictionaries.' },
];

export function quiz() {
  const s = story();
  return [
    { q: `The toy has ${s.features} features in ${s.neurons} neurons. Why look at latents instead of neurons?`,
      a: `${s.features} directions cannot each have their own axis in ${s.neurons} dimensions, so every neuron responds to several features. The dictionary has its own directions, so it can give each feature one.` },
    { q: 'What two things does the training loss trade off?',
      a: `${FORMULA.loss}. Rebuild error pushes for an exact copy; the sum of activations pushes most latents to zero. The weight λ sets the balance.` },
    { q: `In the toy, ${s.features} latents, λ = ${s.lambdas[0]}: no pull to be sparse. What happens?`,
      a: `Rebuild error is about zero (${f3(s.plain.mse)}) but ${f2(s.plain.active)} latents fire per sample and the best match to the true features is only ${f2(Math.min(...s.plain.match))} at worst. Without the sparsity pull, the latents mix the features.` },
    { q: `A feature of size ${s.one} is on, λ = ${s.strong.lam}. What size does a penalised dictionary settle on, and why?`,
      a: `${FORMULA.best} = ${f2(1 - s.strong.lam / 2)}. Each unit of activation costs λ, and the rebuild error only grows with the square of the gap, so a small gap is cheaper than the penalty. The Gated SAE paper's one-feature example ends at ${SHRINK_PAPER.got} of the true size, the same effect (the paper's coefficient is not in our saved text). In the toy, two of the ${s.features} features sit at about ${f2(s.strong.alone[0])}, and one is lost.` },
    { q: 'What is feature absorption?',
      a: `When a feature B always comes with a feature A, one latent along A+B can be cheaper than two. Then the A latent stays quiet whenever B is on. In our hand-built example it fires on ${pct(s.hier.recall)} of the samples where A is on. Reading that latent as "A" would be wrong.` },
  ];
}
EXPR.derive = '(1 − a)² + λ × a is smallest where −2 × (1 − a) + λ = 0';
