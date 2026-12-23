// Lesson 3.9, "6ND: counting training FLOPs": the single source of truth for every fact and number.
// Facts: the saved files under sources/t3-6nd-counting-training/ (README.txt says how each was saved), earlier saved files named there, and the Qwen3-8B config.
// tests/check-t3-6nd-counting-training.mjs finds every quote below, word for word, in its saved file.
export const CHECKED = '1 Dec 2026, additions 23 Dec 2026';
const D = 't3-6nd-counting-training/';
const KP = D + 'arxiv-2001.08361.txt', CP = D + 'arxiv-2203.15556.txt', MP = D + 'arxiv-2104.04473.txt';
const PP = 't1-stability-by-design/arxiv-2204.02311-palm.txt';
const MIX = 't2-keeping-experts-busy/arxiv-2401.04088.txt', PAGE = 't3-roofline/nvidia-h100-page.txt', HOP = 't3-roofline/nvidia-hopper-in-depth.txt';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  kaplanFactor: ['the factor of 6 accounts for the forward and backward passes', KP],
  kaplanNonEmbed: ['excluding all vocabulary and positional embeddings', KP],
  kaplanTwo: ['where the factor of two comes from the multiply-accumulate operation used in matrix multiplication', KP],
  palmSix: ['requires 6N matmul FLOPs per token seen ( 2N for forward and 4N for backward)', PP],
  palmTwoMatmuls: ['the backward pass includes two matmuls for each one in the forward pass', PP],
  palmAttn: ['The matmuls in dense self-attention add 6LH(2QT) FLOPs per token (a much smaller value for large models, but included here for completeness)', PP],
  palmRemat: ['only accounts for the required operations to compute the forward+backward passes, and not rematerialization', PP],
  palmTradeoff: ['This creates a tradeoff where using additional hardware FLOPs can save memory', PP],
  palmUtil: ['46.2% in model FLOPs utilization (observed throughput relative to theoretical max throughput) and 57.8% in hardware FLOPs utilization', PP],
  chinBack: ['we assume that the backward pass has twice the FLOPs of the forward pass', CP],
  chinSmall: ['We find the differences in FLOP calculation to be very small and they do not impact our analysis.', CP],
  chinTable: ['73M 10 640 2560 10 64 1.03 305M 20 1024 4096 16 64 1.10 552M 24 1280 5120 10 128 1.08 1.1B 26 1792 7168 14 128 1.04 1.6B 28 2048 8192 16 128 1.03 6.8B 40 3584 14336 28 128 0.99', CP],
  chinFinal: ['Final Logits', CP],
  megaBack: ['The backward pass requires double the number of FLOPs since we need to calculate the gradients with respect to both input and weight tensors.', MP],
  megaRecompute: ['we are using activation recomputation, which requires an additional forward pass before the backward pass', MP],
  megaLogit: ['The other main contributor to the FLOP count is the logit layer in the language model head', MP],
  megaLower: ['This is a lower bound for the true FLOP count but should be close to the actual value.', MP],
  bf16Row: ['BFLOAT16 Tensor Core* 1,979 teraFLOPS 1,671 teraFLOPS', PAGE],
  star: ['* With sparsity', PAGE],
  sparsityDouble: ['Sparsity feature exploits fine-grained structured sparsity in deep learning networks, doubling the performance of standard Tensor Core operations', HOP],
  mixActive: ['each token has access to 47B parameters, but only uses 13B active parameters during inference', MIX],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  kaplan: { label: 'Kaplan et al., Scaling Laws for Neural Language Models (arXiv 2001.08361)', url: 'https://arxiv.org/abs/2001.08361' },
  chinchilla: { label: 'Hoffmann et al., Training Compute-Optimal Large Language Models (arXiv 2203.15556; the FLOP comparison is in its appendix)', url: 'https://arxiv.org/abs/2203.15556' },
  palm: { label: 'Chowdhery et al., PaLM: Scaling Language Modeling with Pathways (arXiv 2204.02311; Appendix B on model FLOPs utilization)', url: 'https://arxiv.org/abs/2204.02311' },
  megatron: { label: 'Narayanan et al., Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM (arXiv 2104.04473; the FLOP appendix)', url: 'https://arxiv.org/abs/2104.04473' },
  h100: { label: 'NVIDIA H100 Tensor Core GPU page (H100 SXM column, "with sparsity" footnote)', url: 'https://www.nvidia.com/en-us/data-center/h100/' },
  hopper: { label: 'NVIDIA, NVIDIA Hopper Architecture In-Depth: sparsity doubles the Tensor Core rate', url: 'https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/' },
  mixtral: { label: 'Jiang et al., Mixtral of Experts (arXiv 2401.04088)', url: 'https://arxiv.org/abs/2401.04088' },
  mixtralConfig: { label: 'Mixtral-8x7B-v0.1 config.json (Hugging Face)', url: 'https://huggingface.co/mistralai/Mixtral-8x7B-v0.1/blob/main/config.json' },
  qwenConfig: { label: 'Qwen3-8B config.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
  qwenIndex: { label: 'Qwen3-8B model.safetensors.index.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/model.safetensors.index.json' },
};

export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const bn = (x) => `${(x / 1e9).toFixed(2)}B`;
export const gf = (x) => `${(x / 1e9).toFixed(1)} GFLOPs`;

// ---- Qwen3-8B, from its config.json (the test checks every field) ---------------------------------------------------------
export const QW = { V: 151936, h: 4096, L: 36, heads: 32, kv: 8, hd: 128, ff: 12288, maxPos: 40960, bytes: 16381470720, bytesPer: 2 };
// Parameter counts. A "matmul weight" is a matrix every token is multiplied by; the input embedding table is looked up, not multiplied.
export function count() {
  const q = QW.h * QW.heads * QW.hd, kv = QW.h * QW.kv * QW.hd, o = QW.heads * QW.hd * QW.h;
  const attnW = q + 2 * kv + o, mlpW = 3 * QW.h * QW.ff, layerMat = attnW + mlpW;
  const norms = 2 * QW.h + 2 * QW.hd;                 // two RMSNorms per layer, plus the q-norm and k-norm of one head
  const embed = QW.V * QW.h, head = QW.V * QW.h;
  const total = QW.L * (layerMat + norms) + QW.h + embed + head;   // + the final norm
  const body = QW.L * layerMat, mm = body + head;
  return { attnW, mlpW, layerMat, norms, embed, head, total, body, mm, fromBytes: QW.bytes / QW.bytesPer };
}

// ---- the formulas ---------------------------------------------------------------------------------------------------------
export const CTX = [2048, 8192, QW.maxPos];            // contexts to compare; the last is the config's longest
export const RUN = { T: 4096, tokens: 1e9 };            // our pick for the cost example: a small run
export const H100 = { bf16s: 1979, factor: 2 };         // BF16 Tensor Core "with sparsity"; dense is half
export const CHIN = [{ n: 73, u: 'M', ratio: 1.03 }, { n: 305, u: 'M', ratio: 1.10 }, { n: 552, u: 'M', ratio: 1.08 }, { n: 1.1, u: 'B', ratio: 1.04 }, { n: 1.6, u: 'B', ratio: 1.03 }, { n: 6.8, u: 'B', ratio: 0.99 }];
export const PALM = { mfu: 46.2, hfu: 57.8 };

const attnPerTok = (T) => 12 * QW.L * QW.heads * QW.hd * T;      // PaLM: 12·L·H·Q·T per token, forward and backward
export const modelPerTok = (c, T) => 6 * c.mm + attnPerTok(T);
// Megatron: each layer runs its forward pass four times in all (forward, recompute, two for the backward); the logit layer is not recomputed.
export const hardwarePerTok = (c, T) => 8 * c.body + 6 * c.head + (16 / 12) * attnPerTok(T);

// ---- the toy: a two-layer net, counted FLOP by FLOP ------------------------------------------------------------------------
export const TOY = { tokens: 4, dIn: 6, dH: 8, dOut: 5, seed: 11 };
export const RNG = { mul: 48271, mod: 2147483647 };   // Park–Miller, the same in the Python cell
let toyMemo;
export function toy() {
  if (toyMemo) return toyMemo;
  const { tokens: B, dIn, dH, dOut } = TOY;
  let x = TOY.seed;
  const next = (m, off) => { x = (x * RNG.mul) % RNG.mod; return (x % m) - off; };
  const mat = (r, c, m, off) => Array.from({ length: r }, () => Array.from({ length: c }, () => next(m, off)));
  const X = mat(B, dIn, 5, 2), W1 = mat(dIn, dH, 7, 3), W2 = mat(dH, dOut, 7, 3);
  let flops = 0;
  const mm = (A, Bm) => {   // one multiply and one add per pair: two FLOPs
    flops += 2 * A.length * Bm.length * Bm[0].length;
    return A.map((row) => Bm[0].map((_, j) => row.reduce((s, v, k) => s + v * Bm[k][j], 0)));
  };
  const T = (A) => A[0].map((_, j) => A.map((r) => r[j]));
  const z1 = mm(X, W1), h = z1.map((r) => r.map((v) => Math.max(0, v))), out = mm(h, W2);
  const forward = flops;
  const dout = out.map((r) => r.map(() => 1));            // the loss is the sum of all outputs
  const gW2 = mm(T(h), dout), gh = mm(dout, T(W2));
  const gz1 = gh.map((r, i) => r.map((v, j) => (z1[i][j] > 0 ? v : 0)));
  const gW1 = mm(T(X), gz1);
  const backward = flops - forward;
  const gX = mm(gz1, T(W1));                              // only if the input itself needs a gradient
  const backwardWithInput = flops - forward;
  const sum = (A) => A.flat().reduce((s, v) => s + v, 0);
  const n = dIn * dH + dH * dOut;
  return (toyMemo = { n, forward, backward, total: forward + backward, backwardWithInput, totalWithInput: forward + backwardWithInput, six: 6 * n * B, checksum: sum(gW1) + sum(gW2), gXchecksum: sum(gX), firstLayer: 2 * B * dIn * dH, twoNB: 2 * n * B });
}

// ---- a mixture of experts: Mixtral 8x7B from its config.json (the test checks every field) ------------------------------------
export const MIXTRAL = { V: 32000, h: 4096, L: 32, heads: 32, kv: 8, hd: 128, ff: 14336, experts: 8, picked: 2, tokens: 2e12 };   // tokens: our assumption
export function mixtral() {
  const m = MIXTRAL, attn = 2 * m.h * m.heads * m.hd + 2 * m.h * m.kv * m.hd, expert = 3 * m.h * m.ff, router = m.h * m.experts;
  const all = (n) => m.L * (attn + n * expert + router + 2 * m.h) + 2 * m.V * m.h + m.h;   // attention, n experts, router, norms; two vocabulary tables
  const stored = all(m.experts), active = all(m.picked), routers = m.L * router;
  const kExa = (n) => (6 * n * m.tokens) / 1e21;                                            // thousands of exaFLOPs
  return { stored, active, routers, storedB: stored / 1e9, activeB: active / 1e9, routersM: routers / 1e6, trillions: m.tokens / 1e12, routerShare: routers / active, tableShare: (m.V * m.h) / active, right: kExa(active), wrong: kExa(stored), over: stored / active };
}

export function story() {
  const c = count(), peak = (H100.bf16s / H100.factor) * 1e12;
  const rows = CTX.map((T) => {
    const exact = modelPerTok(c, T), attn = attnPerTok(T);
    return { T, exact, attn, gExact: exact / 1e9, gAttn: attn / 1e9, share: attn / exact, dev: Math.abs((6 * c.total) / exact - 1), low: 1 - (6 * c.total) / exact, sixAll: 6 * c.total, ratioAll: (6 * c.total) / exact, ratioBody: (6 * c.body) / exact, ratioMm: (6 * c.mm) / exact };
  });
  const f = modelPerTok(c, RUN.T), hw = hardwarePerTok(c, RUN.T);
  const cross = (6 * c.mm) / (12 * QW.L * QW.heads * QW.hd);
  return {
    c, rows, cross, toy: toy(), mix: mixtral(),
    longer: { from: f / 1e9, to: rows[1].gExact, attn: rows[1].gAttn, more: rows[1].exact / f - 1 },
    b: { total: c.total / 1e9, mm: c.mm / 1e9, body: c.body / 1e9, embed: c.embed / 1e9, head: c.head / 1e9 },
    six: { all: 6 * c.total, mm: 6 * c.mm, body: 6 * c.body },
    over: c.total / c.mm, under: c.body / c.mm, overPct: c.total / c.mm - 1, underPct: 1 - c.body / c.mm,
    embedShare: c.embed / c.total, headShare: c.head / c.total,
    match: c.total === c.fromBytes,
    fwdPerTok: 2 * c.mm, bwdPerTok: 4 * c.mm,
    g: { mmW: (6 * c.mm) / 1e9, perTok: f / 1e9, hw: hw / 1e9, attn: attnPerTok(RUN.T) / 1e9 },
    run: { T: RUN.T, attnFlops: attnPerTok(RUN.T), tokens: RUN.tokens, ruleExa: (6 * c.total * RUN.tokens) / 1e18, f, gflopsPerTok: f / 1e9, attnShare: attnPerTok(RUN.T) / f, peakT: peak / 1e12, tps: peak / f, flops: f * RUN.tokens, exa: (f * RUN.tokens) / 1e18, secs: (f * RUN.tokens) / peak, hours: (f * RUN.tokens) / peak / 3600 },
    hw: { model: f, hardware: hw, ratio: hw / f, extra: hw / f - 1, layers: 4 / 3 },
    chin: { min: Math.min(...CHIN.map((x) => x.ratio)), max: Math.max(...CHIN.map((x) => x.ratio)), maxOver: Math.max(...CHIN.map((x) => x.ratio)) - 1, minUnder: 1 - Math.min(...CHIN.map((x) => x.ratio)) },
    palm: { ratio: PALM.hfu / PALM.mfu },
  };
}

// ---- strings the lesson text may show ------------------------------------------------------------------------------------
export const FORMULA = {
  nd: '6ND', rule: 'training FLOPs ≈ 6 × N × D', fwd: '2N', bwd: '4N', six: '6N', mm: 'N',
  perTok: '6N + 12 × L × H × Q × T', attn: '12 × L × H × Q × T', recompute: '8N', seq: 'T',
  perWeight: 'two FLOPs per weight per token (one multiply, one add)',
};
export const EXPR = {
  layer: `${fmtInt(QW.h * QW.heads * QW.hd)} + 2 × ${fmtInt(QW.h * QW.kv * QW.hd)} + ${fmtInt(QW.heads * QW.hd * QW.h)} + 3 × ${fmtInt(QW.h * QW.ff)}`,
  embed: `${fmtInt(QW.V)} × ${fmtInt(QW.h)}`,
  cross: `${FORMULA.six} ÷ (12 × L × H × Q)`,
  peak: `${fmtInt(H100.bf16s)} ÷ ${H100.factor}`,
};
export const CMD = { rule: FORMULA.rule };

export const WORK = {
  lead: 'Use this when you size, price or check a training run, or read someone else\'s compute number.',
  rows: [
    { want: 'Get a first price for a run.', do: 'Multiply six by the parameters that are multiplied each token and by the tokens, then divide by the GPUs\' peak rate.', check: 'Say which N you used (all parameters, or without the embedding table) and keep the result as a floor: real runs are slower.' },
    { want: 'Check a number in a paper or a model card.', do: 'Recompute it from the model\'s config file: layers, width, heads, vocabulary, sequence length.', check: 'If the paper\'s count differs by a few percent, look at N and at the attention term before you suspect an error.' },
    { want: 'Train with long sequences.', do: 'Add the attention term, which grows with sequence length, instead of using the plain rule.', check: 'Compare the two counts at your real sequence length; the gap is the part the rule leaves out.' },
    { want: 'Use activation recompute.', do: 'Keep two counts: model FLOPs (what the maths needs) and hardware FLOPs (what the chip ran).', check: 'Quote efficiency against model FLOPs so runs with and without recompute compare fairly' },
    { want: 'Fine-tune with frozen weights or a mixture of experts.', do: 'Count only the weights that take part: active experts per token, and no weight-gradient matmul for frozen layers.', check: 'Run a short job with a profiler and compare its FLOP count with yours' },
    { want: 'Catch a wrong estimate before anyone plans with it.', do: 'Look for the warning signs: a parameter count that does not match the checkpoint\'s own index; attention costing more than the weights when the context is short; hours that do not double when the tokens double; an efficiency above every published run on that card.', check: 'Do the same sum for one published run and see that it lands near the reported time.' },
  ],
};

export const DEEPER = [
  { title: 'PaLM, appendix on model FLOPs utilization', url: SOURCES.palm.url, why: 'The cleanest written case for counting model FLOPs, with the attention term and the reason to leave recompute out.' },
  { title: 'Megatron-LM scaling paper, FLOP appendix', url: SOURCES.megatron.url, why: 'A layer-by-layer count that includes recompute and the logit layer, step by step.' },
  { title: 'Chinchilla, FLOP comparison appendix', url: SOURCES.chinchilla.url, why: 'A full count for six model sizes next to the rule, showing how close it stays.' },
  { title: 'Kaplan et al., scaling laws for language models', url: SOURCES.kaplan.url, why: 'Where the rule is written down, and why their model size leaves the embeddings out.' },
];

export function quiz() {
  const s = story(), t = s.toy;
  return [
    { q: 'Why is a forward pass 2N FLOPs per token and not N?',
      a: `Each weight meets the token once with a multiply and once with an add: ${FORMULA.perWeight}. Kaplan et al. say it this way: "${say('kaplanTwo')}".` },
    { q: 'Where does the 4N for the backward pass come from?',
      a: `The backward pass runs two matmuls for each forward one: one for the gradient of the input, one for the gradient of the weights, each as big as the forward one. In our tiny net the counted forward pass is ${fmtInt(t.forward)} FLOPs and the backward pass ${fmtInt(t.backwardWithInput)} with the input gradient, exactly twice.` },
    { q: `For Qwen3-8B, which is closer to the FLOPs a token needs: ${FORMULA.six} with all ${bn(s.c.total)} parameters, or with ${bn(s.c.body)} (layers only)?`,
      a: `Neither is exact. The input table is looked up, not multiplied, and the output matrix is multiplied. Our arithmetic: the matmul weights are ${bn(s.c.mm)}; all parameters overshoot by ${pct(s.overPct)}, layers only undershoot by ${pct(s.underPct)}.` },
    { q: 'At what context does attention cost as much as all the weight matmuls in Qwen3-8B?',
      a: `Using PaLM's count, ${FORMULA.attn} per token equals ${FORMULA.six} at about ${fmtInt(s.cross)} tokens. Below that the plain rule is close; above it, it undercounts. Our arithmetic.` },
    { q: 'Does activation recompute change the 6ND count?',
      a: `No, and it should not: ${FORMULA.nd} counts model FLOPs, the work the maths needs. Recompute adds hardware FLOPs, an extra forward pass. In our count for Qwen3-8B at ${fmtInt(s.run.T)} tokens the chip would run ${times(s.hw.ratio)} the model FLOPs with full recompute. Efficiency numbers such as MFU divide by the model FLOPs.` },
  ];
}
