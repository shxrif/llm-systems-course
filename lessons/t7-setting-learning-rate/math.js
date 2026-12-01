// Lesson 7.7, "Setting the learning rate at scale": the single source of truth for every fact and number.
// Facts: the saved files under sources/ (sources/t7-setting-learning-rate/README.txt says how each was saved).
// tests/check-t7-setting-learning-rate.mjs finds every quote below, word for word, in its saved file.
export const CHECKED = '1 Dec 2026';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');

// ---- the running example: a small proxy and a big target, shapes from their config files -------------------------------
// Qwen3-0.6B and Qwen3-8B are only borrowed for their shapes. Nothing here says they were trained in muP.
export const PROXY = { name: 'Qwen3-0.6B', width: 1024, ffn: 3072 };
export const TARGET = { name: 'Qwen3-8B', width: 4096, ffn: 12288 };
export const BASE_LR = 0.001;     // made up: "the best hidden-matrix learning rate our sweep on the proxy found"
export const BATCH_UP = 4;        // made up: "we multiply the batch size by this"

// ---- muP tuning cost, from Yang et al., GPT-3 6.7B experiment ---------------------------------------------------------------
export const COST = { proxyParams: 40e6, targetParams: 6.7e9, shortTokens: 4e9, shortTrials: 350, longTokens: 16e9, longTrials: 117, targetTokens: 300e9, paperRatio: 0.07 };

// ---- DeepSeek LLM: the fitted laws and the two models they were checked on ---------------------------------------------------
export const DSLAW = { lrA: 0.3118, lrExp: -0.1250, bA: 0.2920, bExp: 0.3271 };
export const DSMODELS = [
  { name: 'DeepSeek LLM 7B', layers: 30, width: 4096, ctx: 4096, seqBatch: 2304, lr: 0.00042, tokens: 2e12, smolBatchM: 9.4 },
  { name: 'DeepSeek LLM 67B', layers: 95, width: 8192, ctx: 4096, seqBatch: 4608, lr: 0.00032, tokens: 2e12, smolBatchM: 18.9 },
];
export const dsFlopsPerToken = (m) => 72 * m.layers * m.width * m.width + 12 * m.layers * m.width * m.ctx;   // M in the paper
export const ZETTA = 1e21;

export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const pc = (x, d = 1) => `${x.toFixed(d)}%`;
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const f1 = (x) => x.toFixed(1);
export const f6 = (x) => x.toFixed(6);
export const lr = (x) => String(x);       // plain decimals, so the page and the Python cell print the same text

let memo = null;
export function story() {
  if (memo) return memo;
  const ratio = TARGET.width / PROXY.width, ffnRatio = TARGET.ffn / PROXY.ffn;
  // muP, Adam: hidden-matrix LR goes as 1 / width; input, output and bias LRs stay constant
  const widths = [PROXY.width, PROXY.width * 2, TARGET.width].map((w) => ({ width: w, factor: PROXY.width / w, hidden: BASE_LR * (PROXY.width / w), other: BASE_LR }));
  const hiddenLR = BASE_LR / ratio;
  // the friend-note case: base width 256 to 4096
  const note = { from: 256, to: 4096, base: 0.0003, factor: 256 / 4096, lr: 0.0003 * (256 / 4096) };
  const c = COST, ratioCost = (c.proxyParams * (c.shortTokens * c.shortTrials + c.longTokens * c.longTrials)) / (c.targetParams * c.targetTokens);
  const tuneTokens = c.shortTokens * c.shortTrials + c.longTokens * c.longTrials;
  const batch = { k: BATCH_UP, linear: BASE_LR * BATCH_UP, sqrt: BASE_LR * Math.sqrt(BATCH_UP), root: Math.sqrt(BATCH_UP) };
  const ds = DSMODELS.map((m) => {
    const M = dsFlopsPerToken(m), C = M * m.tokens, lrPred = DSLAW.lrA * Math.pow(C, DSLAW.lrExp), bPred = DSLAW.bA * Math.pow(C, DSLAW.bExp);
    const bPub = m.seqBatch * m.ctx;
    return { name: m.name, M, C, zetta: C / ZETTA, lrPred, lrPub: m.lr, lrErr: lrPred / m.lr - 1, lrErrPct: Math.abs(lrPred / m.lr - 1) * 100, bPred, bPubTok: bPub, bPredM: bPred / 1e6, bPubM: bPub / 1e6, bErr: bPred / bPub - 1, smolBatchM: m.smolBatchM };
  });
  memo = {
    ratio, ffnRatio, widths, hiddenLR, base: BASE_LR, note, cost: { whole: 1, ratio: ratioCost, pct: ratioCost * 100, tuneTokens, tuneRuns: c.shortTrials + c.longTrials, paper: c.paperRatio },
    batch, ds, proxy: PROXY.name, target: TARGET.name, proxyW: PROXY.width, targetW: TARGET.width, ffnProxy: PROXY.ffn, ffnTarget: TARGET.ffn,
    names: { gpt: 'GPT-3', gptSize: '6.7B', proxySize: '40M', ds7: 'DeepSeek LLM 7B', ds67: 'DeepSeek LLM 67B' },
    refs: { rulesTable: 'Table 8', mainTable: 'Table 3', oneTable: 'Table 1', figure: 'Figure 1', dsTable: 'Table 2', section: 'Section 6.1' },
    lawShrink: Math.pow(10, DSLAW.lrExp),
    tenfold: { k: 10, lrFactor: Math.pow(10, DSLAW.lrExp), bFactor: Math.pow(10, DSLAW.bExp) },
  };
  return memo;
}

// ---- formatting-stable strings (the same text appears in the Python cell) ----------------------------------------------------
export const EXPR = {
  hidden: 'hidden-matrix learning rate = base rate × proxy width ÷ target width',
  cost: 'tuning cost ÷ pretraining cost = proxy size × (tokens per search × trials, summed) ÷ (target size × training tokens)',
  tokens: 'batch in tokens = sequences × context length',
  flops: 'C = M × D (M: non-embedding FLOPs per token, D: training tokens)',
};
export const FORMULA = {
  lr: 'best learning rate = 0.3118 × C^-0.1250',
  batch: 'best batch size = 0.2920 × C^0.3271',
  lin: 'new learning rate = old learning rate × k',
  sqrt: 'new learning rate = old learning rate × √k',
};
export const CMD = { run: '~/.local/bin/python3.13 -I lessons/t7-setting-learning-rate/t7-setting-learning-rate.py' };

// ---- quotes: [text, file under sources/] ----
const P = 't7-setting-learning-rate/papers/', YANG = P + '2203.03466.txt', DS = P + '2401.02954.txt';
const SMOL = 't1-warmup-schedules/smol-training-playbook.txt', GOYAL = 't1-batches-noise-accumulatio/arxiv-1706.02677-goyal-large-minibatch.txt';
export const Q = {
  yangWidths: ['different widths do not share the same optimal hyperparameter', YANG],
  yangSP: ['while the standard parametrization (SP) ensures activations are of unit order at initialization, it actually causes them to blow up in wide models during training', YANG],
  yangMup: ['it ensures that each layer is updated on the same order during training regardless of width', YANG],
  yangTransfer: ['tune the HP indirectly on a smaller model, and zero-shot transfer them to the full-sized model, i.e., without directly tuning the latter at all', YANG],
  yangRow: ['Adam LR 1 1 \\nicefrac{{1}}{{\\mathrm{fan\\_in}}} ( 1 ) Table 9', YANG],
  yangVector: ['here all “vector-like” parameters (i.e. those that have only one dimension tending to infinity), including input and output weights and biases, have the same width scaling for initialization variance and SGD/Adam LR', YANG],
  yangStar: ['* means empirically validated only on Transformers, while all others additionally have theoretical justification.', YANG],
  yangMin: ['HPs generally transfer across scale dimensions if some minimum width (e.g. 256), depth (e.g., 4), batch size (e.g., 32), sequence length (e.g., 128), and training steps (e.g., 5000) are met', YANG],
  yangInit: ['the best initialization standard deviation does not seem to transfer well across depth', YANG],
  yangAttn: ['1/d attention instead of 1/\\sqrt{d}', YANG],
  yangCost: ['with tuning cost being only 7% of total pretraining cost', YANG],
  yangProxy: ['s=40 Million is number of parameters of the proxy model', YANG],
  yangTarget: ['S=6.7 Billion is number of parameters of the target model', YANG],
  yangShort: ['t_{1}=4 Billion is the number of training tokens for the short horizon HP search, and N_{1}=350 is the corresponding number of random HP search trials', YANG],
  yangLong: ['t_{2}=16 Billion is the number of training tokens for the longer horizon HP search, and N_{1}=117 is the corresponding number of random HP search trials', YANG],
  yangT: ['T=300 Billion is the number of training', YANG],
  yangApprox: ['\\approx 0.07', YANG],
  dsFixed: ['the optimal values of most parameters during training do not change when varying compute budgets', DS],
  dsModel: ['we modeled the power law relationship between the compute budget C and the optimal batch size and learning rate', DS],
  dsLr: ['=0.3118\\cdot C^{\\,-0.1250}', DS],
  dsB: ['=0.2920\\cdot C^{\\,0.3271}', DS],
  dsM: ['M \\displaystyle=72\\,n_{\\mathrm{layer}}\\,d_{\\mathrm{model}}^{2}+12\\,n_{\\mathrm{layer}}\\,d_{\\mathrm{model}}\\,l_{\\mathrm{seq}}', DS],
  dsC: ['the more precise C=MD', DS],
  dsTable: ['7B 30 4096 32 32 4096 2304 4.2e-4 2.0T 67B 95 8192 64 8 4096 4608 3.2e-4 2.0T', DS],
  dsAlloc: ['in models with the same compute budget but different model/data allocations, the optimal parameter space varies slightly', DS],
  dsLimit: ['we have not yet considered the impact of factors beyond the compute budget C on the optimal hyperparameters', DS],
  smolSqrt: ['A useful rule of thumb for optimizers like AdamW or Muon is square root LR scaling as batch size grows, but exactly how this works depends on the optimizer.', SMOL],
  smolSweeps: ['running sweeps for every model size gets expensive quickly', SMOL],
  smolDuration: ['optimal learning rate depends on training duration', SMOL],
  smolDs: ['4.2×10⁻⁴ Multi-step 2k 9.4M DeepSeek LLM 67B Dense 67B 2T GQA 4k RoPE BF16 0.006 AdamW 3.2×10⁻⁴ Multi-step 2k 18.9M', SMOL],
  goyalRule: ['Linear Scaling Rule: When the minibatch size is multiplied by k , multiply the learning rate by k .', GOYAL],
  goyalSetup: ['trains ResNet-50 with a minibatch size of 8192 on 256 GPUs in one hour', GOYAL],
  qwenW8: ['"hidden_size": 4096', 'Qwen_Qwen3-8B-config.json'],
  qwenF8: ['"intermediate_size": 12288', 'Qwen_Qwen3-8B-config.json'],
  qwenW06: ['"hidden_size": 1024', 'Qwen_Qwen3-0.6B-config.json'],
  qwenF06: ['"intermediate_size": 3072', 'Qwen_Qwen3-0.6B-config.json'],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  yang: { label: 'Yang et al., Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer (arXiv 2203.03466, v2)', url: 'https://arxiv.org/abs/2203.03466' },
  deepseek: { label: 'DeepSeek-AI, DeepSeek LLM: Scaling Open-Source Language Models with Longtermism (arXiv 2401.02954, v1)', url: 'https://arxiv.org/abs/2401.02954' },
  smol: { label: 'Hugging Face, The Smol Training Playbook', url: 'https://huggingfacetb-smol-training-playbook.hf.space/' },
  goyal: { label: 'Goyal et al., Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour (arXiv 1706.02677, v2)', url: 'https://arxiv.org/abs/1706.02677' },
  qwen8: { label: 'Qwen3-8B config.json', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
  qwen06: { label: 'Qwen3-0.6B config.json', url: 'https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json' },
};

export const WORK = {
  lead: 'Use this when you tune a learning rate on a small model and must pick one for a bigger one, or when you change the batch size.',
  rows: [
    { want: 'Pick a learning rate for a bigger model.', do: 'If you can build it in the maximal update setup, sweep the learning rate on a narrow, cheap model and copy it across. If you cannot, treat any copied value as a guess and sweep again at the target width.', check: 'Run a short sweep on the target itself with three or four values around the copied one and see whether the copied value is still best.' },
    { want: 'Change the batch size.', do: 'Rescale the learning rate by a rule (linear, or square root for Adam-style optimizers), then confirm with a short branch run that the loss curves line up.', check: 'Compare the two loss curves after the change; adopt the new batch only if they match.' },
    { want: 'Budget the tuning.', do: 'Cost the search before you start: proxy size times tokens per search times trials, against the target size times its tokens.', check: 'Reproduce the cost line with the Python cell using your own sizes.' },
    { want: 'Use a fitted law for the learning rate.', do: 'Compute your compute budget, read the fitted learning rate and batch size, and treat them as a starting point for a short sweep, not the answer.', check: 'Check the law on a model you already trained, as the Python cell does for two published ones.' },
  ],
};

export const DEEPER = [
  { title: 'Yang et al., Tensor Programs V', url: SOURCES.yang.url, why: 'The paper that defines the maximal update setup, gives the per-layer rules for Adam and SGD, and shows the transfer on translation, BERT and large GPT style models.' },
  { title: 'DeepSeek LLM: scaling open-source language models', url: SOURCES.deepseek.url, why: 'Fits the best learning rate and batch size against compute and checks the fit on two large models; also says what the fit leaves out.' },
  { title: 'The Smol Training Playbook', url: SOURCES.smol.url, why: 'A practical account of learning rate sweeps, batch size and when the rules of thumb break.' },
  { title: 'Goyal et al., Accurate, Large Minibatch SGD', url: SOURCES.goyal.url, why: 'The linear scaling rule for the learning rate, with its warmup, on image models trained with SGD.' },
];

export function quiz() {
  const s = story(), d7 = s.ds[0], d67 = s.ds[1];
  return [
    { q: `Why can you not copy a learning rate from a ${s.proxyW}-wide model to a ${s.targetW}-wide one and expect it to stay best?`,
      a: `In the standard setup the best learning rate moves with width. Yang et al.: "${say('yangWidths')}". Their maximal update setup is built so that it stays put (our reading of the paper).` },
    { q: `In the maximal update setup with Adam, a hidden matrix has base rate ${lr(s.base)} at width ${s.proxyW}. What rate at width ${s.targetW}, and what happens to the input and output rates?`,
      a: `Hidden matrices: ${lr(s.base)} ÷ ${s.ratio} = ${lr(s.hiddenLR)}. The input weights, output weights and biases keep ${lr(s.base)} (the paper's rules table, Adam row). Rule: ${EXPR.hidden} (our arithmetic).` },
    { q: `A study note says a rate of ${lr(s.note.base)} at width ${s.note.from} becomes ${lr(s.note.lr)} at width ${s.note.to}, so the standard setup "diverges" without it. What is wrong with that?`,
      a: `The factor ${s.note.from} ÷ ${s.note.to} is the maximal-update rule for hidden matrices with Adam, not a fix for the standard setup. And the paper shows the best rate drifting with width in the standard setup; it does not show divergence at a given size. We could not confirm the "diverges" claim.` },
    { q: `The batch size goes up ${s.batch.k} times. What do the linear and square-root rules give from a base of ${lr(s.base)}?`,
      a: `Linear: ${lr(s.batch.linear)}. Square root: ${lr(s.batch.sqrt)} (our arithmetic). The linear rule is from SGD on images (Goyal et al.); the square-root rule is a rule of thumb for Adam-style optimizers, and its exact behaviour depends on the optimizer (Smol playbook).` },
    { q: `The fitted law gives ${f6(d7.lrPred)} for ${d7.name} against the published ${f6(d7.lrPub)}, and ${f6(d67.lrPred)} against ${f6(d67.lrPub)} for ${d67.name}. Does that make it safe to apply to your model?`,
      a: `It shows the law lands close on the two models it was checked on (${pc(d7.lrErrPct, 1)} and ${pc(d67.lrErrPct, 1)} off, our arithmetic). The authors also write: "${say('dsLimit')}". Use it as a starting point for a short sweep.` },
  ];
}
