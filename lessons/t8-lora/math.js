// Lesson 8.7, "LoRA": the single source of truth for every fact and number.
// Facts: the saved files under sources/t8-lora/ (README.txt says how each was saved) and sources/Qwen_Qwen3-8B-*.json.
// tests/check-t8-lora.mjs finds every quote below, word for word, in its saved file.
// Parameter counts and the toy are our arithmetic. Nothing here ran on a GPU and no PEFT code was run.

export const CHECKED = '1 Dec 2026';
export const PEFT_VERSION = 'v0.22.0';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const f2 = (x) => x.toFixed(2);
export const f4 = (x) => x.toFixed(4);
export const times = (x, d = 1) => `${x.toFixed(d)}×`;

// ---- the base model: Qwen3-8B's own config.json; weight bytes = "total_size" in its safetensors index (BF16, two bytes a number) ----
export const BF16 = 2;
export const MODEL = { name: 'Qwen3-8B', layers: 36, hidden: 4096, heads: 32, kvHeads: 8, headDim: 128, inter: 12288, vocab: 151936, weightBytes: 16381470720 };
// Every weight of the model: embeddings and output layer (not tied), then per layer the seven projections and four norm vectors, then the last norm.
export const paramCount = (m = MODEL) => {
  const q = m.heads * m.headDim, kv = m.kvHeads * m.headDim;
  return 2 * m.vocab * m.hidden + m.layers * (m.hidden * q + 2 * m.hidden * kv + q * m.hidden + 3 * m.hidden * m.inter + 2 * m.hidden + 2 * m.headDim) + m.hidden;
};
// The linear layers LoRA can wrap, as [name, inputs, outputs].
export const modules = (m = MODEL) => {
  const q = m.heads * m.headDim, kv = m.kvHeads * m.headDim;
  return [['q_proj', m.hidden, q], ['k_proj', m.hidden, kv], ['v_proj', m.hidden, kv], ['o_proj', q, m.hidden],
    ['gate_proj', m.hidden, m.inter], ['up_proj', m.hidden, m.inter], ['down_proj', m.inter, m.hidden]];
};
export const QV = ['q_proj', 'v_proj'];
// B is out x r and A is r x in, so one wrapped layer adds r x (in + out) numbers.
export const adapterParams = (r, only = null, m = MODEL) => m.layers * modules(m).filter(([n]) => !only || only.includes(n)).reduce((a, [, i, o]) => a + r * (i + o), 0);

// ---- our choices for the running example (not recommendations) ----
export const RUN = { rank: 16, alpha: 32, ranks: [8, 16, 32, 64], extraPerTrained: 3 };   // extra numbers per trained number: gradient + Adam's two (lesson 1.6)
export const scale = (alpha, r) => alpha / r;
export const rsScale = (alpha, r) => alpha / Math.sqrt(r);

// ---- the toy: one small layer, a target change of rank two, adapters of rank 1, 2 and 4 (Park-Miller random numbers, the same in the Python cell) ----
export const RNG = { mul: 48271, mod: 2147483647 };
export const TOY = { d: 8, n: 16, trueRank: 2, span: 5, spanSmall: 3, seed: 7, alpha: 4, ranks: [1, 2, 4], steps: 600, lr: 0.002, initScale: 0.1, mergeTol: 1e-9 };
const mm = (P, Q) => P.map((row) => Q[0].map((_, j) => row.reduce((s, v, k) => s + v * Q[k][j], 0)));
const tr = (P) => P[0].map((_, j) => P.map((row) => row[j]));
const norm = (P) => Math.sqrt(P.flat().reduce((a, v) => a + v * v, 0));
export function toyRun(r) {
  let x = TOY.seed;
  const next = () => { x = (x * RNG.mul) % RNG.mod; return x; };
  const mat = (R, C, sp, off) => Array.from({ length: R }, () => Array.from({ length: C }, () => (next() % sp) - off));
  const { d, n } = TOY, half = Math.floor(TOY.span / 2), halfSmall = Math.floor(TOY.spanSmall / 2);
  const X = mat(n, d, TOY.span, half), U = mat(d, TOY.trueRank, TOY.spanSmall, halfSmall), V = mat(TOY.trueRank, d, TOY.spanSmall, halfSmall);
  const W0 = mat(d, d, TOY.span, half);
  let A = mat(r, d, TOY.span, half).map((row) => row.map((v) => v * TOY.initScale));
  let B = Array.from({ length: d }, () => Array(r).fill(0));
  const D = mm(U, V);                                            // the change the toy wants: rank two by construction
  const C = mm(tr(X), X).map((row) => row.map((v) => v / n));    // the loss is the mean over the n inputs of |change x - D x| squared
  const s = scale(TOY.alpha, r);
  const loss = (E) => { const EC = mm(E, C); return E.reduce((t, row, i) => t + row.reduce((u, v, j) => u + v * EC[i][j], 0), 0); };
  const out = { r, s, params: r * 2 * d, full: d * d };
  for (let t = 0; ; t++) {
    const E = mm(B, A).map((row, i) => row.map((v, j) => v * s - D[i][j]));
    if (t === 0) out.l0 = loss(E);
    const G = mm(E, C).map((row) => row.map((v) => 2 * v));
    const gB = mm(G, tr(A)).map((row) => row.map((v) => v * s)), gA = mm(tr(B), G).map((row) => row.map((v) => v * s));
    if (t === 0) { out.gA0 = norm(gA); out.gB0 = norm(gB); }
    if (t === TOY.steps) { out.lT = loss(E); break; }
    B = B.map((row, i) => row.map((v, j) => v - TOY.lr * gB[i][j]));
    A = A.map((row, i) => row.map((v, j) => v - TOY.lr * gA[i][j]));
  }
  // merge check: W0 x + s B (A x) against (W0 + s B A) x, for the first input
  const x0 = X[0], col = x0.map((v) => [v]);
  const base = mm(W0, col), side = mm(B, mm(A, col)).map((r1) => [r1[0] * s]);
  const Wm = W0.map((row, i) => row.map((v, j) => v + mm(B, A)[i][j] * s)), merged = mm(Wm, col);
  out.mergeDiff = Math.max(...base.map((b, i) => Math.abs(b[0] + side[i][0] - merged[i][0])));
  out.left = out.lT / out.l0;
  return out;
}

// ---- the story ----
export function story() {
  const N = paramCount(), r = RUN.rank, q = modules()[0], qFull = q[1] * q[2], qAdapter = r * (q[1] + q[2]);
  const qv = adapterParams(r, QV), all = adapterParams(r);
  const mods = modules().map(([name, i, o]) => ({ name, i, o, full: i * o, adapter: r * (i + o), share: (r * (i + o)) / (i * o), breakEven: (i * o) / (i + o) }));
  const toys = TOY.ranks.map(toyRun);
  return {
    N, weightBytes: MODEL.weightBytes, weightGB: MODEL.weightBytes / 1e9, fullExtra: RUN.extraPerTrained * N,
    qIn: q[1], qOut: q[2], qFull, qAdapter, qShare: qAdapter / qFull, qBreakEven: qFull / (q[1] + q[2]),
    qv, all, qvShare: qv / N, allShare: all / N, qvMB: qv * BF16 / 1e6, allMB: all * BF16 / 1e6,
    loraExtra: RUN.extraPerTrained * all, extraRatio: N / all, mods,
    scales: RUN.ranks.map((x) => ({ r: x, s: scale(RUN.alpha, x), params: adapterParams(x) })),
    rs: rsScale(RUN.alpha, r), plain: scale(RUN.alpha, r),
    allVsQv: all / qv,
    toys, toyFull: TOY.d * TOY.d, toyAlpha: TOY.alpha, toySteps: TOY.steps,
  };
}

// ---- formatting helpers for the page ----
export const CMD = {
  config: 'LoraConfig(r=16, lora_alpha=32, target_modules="all-linear")',
  getPeft: 'get_peft_model(model, config)',
  merge: 'model.merge_and_unload()',
  scaleFormula: 'lora_alpha / r',
  rsFormula: 'lora_alpha / math.sqrt(r)',
  initZero: 'init_lora_weights=True',
  forward: 'h = W0 x + (alpha / r) · B (A x)',
  merged: 'W = W0 + (alpha / r) · B A',
  qvList: 'target_modules=["q_proj", "v_proj"]',
};
export const EXPR = { rankTwo: 'rank 2', breakEven: 'in × out ÷ (in + out)' };
export const FORMULA = { numbers: 'r × (in + out)' };

// ---- quotes: [text, file under sources/] ----
const D = 't8-lora/', PAPER = D + 'arxiv-2106.09685.txt', LESS = D + 'arxiv-2405.09673.txt', CFG = D + 'peft-v0.22.0-src-peft-tuners-lora-config.py';
const LAYER = D + 'peft-v0.22.0-src-peft-tuners-lora-layer.py', UTIL = D + 'peft-v0.22.0-src-peft-tuners-tuners_utils.py', REF = D + 'peft-v0.22.0-docs-source-package_reference-lora.md';
export const Q = {
  hypothesis: ['We hypothesize that the change in weights during model adaptation also has a low “intrinsic rank”, leading to our proposed Low-Rank Adaptation (LoRA) approach.', PAPER],
  optStates: ['since we do not need to calculate the gradients or maintain the optimizer states for most parameters.', PAPER],
  vram: ['On GPT-3 175B, we reduce the VRAM consumption during training from 1.2TB to 350GB.', PAPER],
  attnOnly: ['We limit our study to only adapting the attention weights for downstream tasks and freeze the MLP modules', PAPER],
  smallR: ['LoRA already performs competitively with a very small r', PAPER],
  noLatency: ['Critically, this guarantees that we do not introduce any additional latency during inference compared to a fine-tuned model by construction.', PAPER],
  rankDoc: ['Lora attention dimension (the "rank").', CFG],
  fwd: ['result = result + lora_B(lora_A(dropout(x))) * scaling', LAYER],
  scaleDefault: ['Otherwise, it will use the original default value of `lora_alpha/r`.', CFG],
  rsDoc: ['sets the adapter scaling factor to `lora_alpha/math.sqrt(r)`', CFG],
  noop: ['with the LoRA B weight being set to 0. This means that without further training, the LoRA adapter will be a no-op.', CFG],
  kaiming: ['# initialize A the same way as the default for nn.Linear and B to zero', LAYER],
  allLinear: ["If this is specified as 'all-linear', then all linear/Conv1D modules are chosen (if the model is a PreTrainedModel, the output layer excluded).", CFG],
  noopDoc: ['The default initialization is for LoRA to be a no-op, to gradually learn new behavior without interfering much with the existing model.', REF],
  mergeDoc: ['This method merges the adapter layers into the base model.', UTIL],
  notInPlace: ['It is important to assign the returned model to a variable and use it, this is not an in-place operation!', UTIL],
  sameArch: ['The returned model has the same architecture as the original base model.', UTIL],
  mergedFwd: ['elif self.merged:', LAYER],
  learnsLess: ['Our results show that, in the standard low-rank settings, LoRA substantially underperforms full finetuning.', LESS],
  forgetsLess: ['Nevertheless, LoRA better maintains the base model’s performance on tasks outside the target domain.', LESS],
  sensitive: ['LoRA is very sensitive to hyperparameters, including learning rates, choice of target modules, ranks, and scaling factors', LESS],
  highRanks: ['In instruction finetuning, on the other hand, high ranks can match full finetuning performance.', LESS],
};
export const say = (k) => Q[k][0];

const GH = (org, repo, ver, path) => `https://github.com/${org}/${repo}/blob/${ver}/${path}`;
export const SOURCES = {
  lora: { label: 'Hu et al., LoRA: Low-Rank Adaptation of Large Language Models (arXiv, version 2)', url: 'https://arxiv.org/abs/2106.09685' },
  less: { label: 'Biderman et al., LoRA Learns Less and Forgets Less (arXiv, version 2)', url: 'https://arxiv.org/abs/2405.09673' },
  peftConfig: { label: `PEFT ${PEFT_VERSION}: LoraConfig (config.py)`, url: GH('huggingface', 'peft', PEFT_VERSION, 'src/peft/tuners/lora/config.py') },
  peftLayer: { label: `PEFT ${PEFT_VERSION}: the LoRA layer (layer.py): scaling, start values, merge, forward`, url: GH('huggingface', 'peft', PEFT_VERSION, 'src/peft/tuners/lora/layer.py') },
  peftUtils: { label: `PEFT ${PEFT_VERSION}: merge_and_unload (tuners_utils.py)`, url: GH('huggingface', 'peft', PEFT_VERSION, 'src/peft/tuners/tuners_utils.py') },
  peftDocs: { label: `PEFT ${PEFT_VERSION} docs: LoRA reference`, url: GH('huggingface', 'peft', PEFT_VERSION, 'docs/source/package_reference/lora.md') },
  qwen: { label: 'Qwen3-8B config.json: the layer sizes used here', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
};

export const WORK = {
  lead: 'Use this when you fine-tune a model with LoRA through Hugging Face PEFT and want to know what you are training.',
  rows: [
    { want: 'Know how many numbers you train.', do: 'Count the adapter numbers for your layers and rank with the rule rank times (inputs plus outputs) per wrapped layer, then compare with what PEFT reports for your model.', check: 'Print the trainable-parameter count after wrapping the model. It should match your count for the layers you chose.' },
    { want: 'Choose which layers get an adapter.', do: 'Start with every linear layer of each block by name or with `all-linear`, and only narrow it down if you can show it does not cost quality.', check: 'Print the names of the wrapped modules and read the list.' },
    { want: 'Keep rank and scale from fighting each other.', do: 'Pick the scale (alpha divided by rank) on purpose, and change the learning rate and rank one at a time.', check: 'Log alpha, rank and the scale with every run so two runs can be compared.' },
    { want: 'Serve the result.', do: 'Either keep the adapter beside the base model, or merge it into the base weights and save the merged model.', check: 'Compare the outputs of the merged and the unmerged model on a few prompts. Small rounding differences are normal.' },
    { want: 'Judge if LoRA is enough.', do: 'Compare it with a full fine-tune on your own task and your own held-out data, and check old skills too.', check: 'Both the new skill and a few old skills are measured, with the same prompts for both runs.' },
  ],
};

export const DEEPER = [
  { title: 'The LoRA paper', url: SOURCES.lora.url, why: 'The original idea, the start values, the scale, and the tests on large models with only attention layers adapted.' },
  { title: 'LoRA Learns Less and Forgets Less', url: SOURCES.less.url, why: 'A careful comparison with full fine-tuning on code and maths, including what LoRA keeps of old skills.' },
  { title: 'PEFT: the LoRA layer code', url: SOURCES.peftLayer.url, why: 'The few lines that scale, start, merge and run the adapter.' },
  { title: 'PEFT: LoraConfig', url: SOURCES.peftConfig.url, why: 'Every option with its default: rank, alpha, target modules, start values.' },
];

export function quiz() {
  const s = story();
  return [
    { q: `A frozen square layer, like q_proj in Qwen3-8B, gets a rank-${RUN.rank} adapter. How many numbers does the adapter add, and how many does the full change have?`,
      a: `The adapter adds ${FORMULA.numbers} = ${fmtInt(s.qAdapter)} numbers. The full change has ${fmtInt(s.qFull)}. The adapter is ${pct(s.qShare, 2)} of that. Our arithmetic on the Qwen3-8B config.` },
    { q: 'Why is B set to zero at the start, and what does that mean for the first step?',
      a: `So the adapter changes nothing before training. PEFT's config says: "${say('noop')}" Our toy at step zero: the gradient of A is ${f4(s.toys[1].gA0)} and the gradient of B is ${f4(s.toys[1].gB0)}, so B moves first.` },
    { q: 'What does the scale alpha ÷ r do, and what happens to it when you raise the rank and keep alpha?',
      a: `It multiplies the adapter's output. PEFT's config says: "${say('scaleDefault')}" With alpha ${fmtInt(RUN.alpha)}, rank ${fmtInt(RUN.ranks[0])} gives a scale of ${f2(s.scales[0].s)} and rank ${fmtInt(RUN.ranks[3])} gives ${f2(s.scales[3].s)}. Our arithmetic.` },
    { q: 'In the toy, the wanted change has rank two. What happens with an adapter of rank one, two and four?',
      a: `Rank one cannot reach it: ${pct(s.toys[0].left, 1)} of the loss is left after ${fmtInt(s.toySteps)} steps. Rank two and four get close: ${pct(s.toys[1].left, 2)} and ${pct(s.toys[2].left, 2)} left. Toy data, one layer, our arithmetic.` },
    { q: 'Does LoRA remove the need to hold the base model in memory?',
      a: `No. The ${s.weightGB.toFixed(2)} GB of BF16 base weights are still loaded. LoRA removes the gradient and Adam numbers for the frozen weights: ${fmtInt(s.loraExtra)} extra numbers instead of ${fmtInt(s.fullExtra)} for all-linear at rank ${fmtInt(RUN.rank)} (our arithmetic).` },
  ];
}
