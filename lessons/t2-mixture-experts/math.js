// Lesson 2.15, "Mixture of Experts": the single source of truth for every fact and number.
// Facts: saved files under sources/t2-mixture-experts/ (README.txt there says how each was saved).
// tests/check-t2-mixture-experts.mjs finds every quote below, word for word, in its saved file.
import { fmtInt, GPUS, MODELS, KV_DTYPES, SOURCES as SC } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
export const BF16 = KV_DTYPES.bf16.bytes;                 // 2 bytes per BF16 number
export const GPU = GPUS['h100-sxm'];
const BW = parseFloat(GPU.bandwidthTBs) * 1e12;           // H100 SXM memory bandwidth, bytes per second

// ---- the two models' shapes: every number is in the saved config.json files (the test reads them) ------------------------
// Mixtral 8x7B has no head_dim in its config; Hugging Face's default is hidden_size / num_attention_heads.
export const MIXTRAL = { name: 'Mixtral 8x7B', H: 4096, FF: 14336, L: 32, nQ: 32, nKV: 8, hd: 128, E: 8, K: 2, V: 32000, qkNorm: false };
export const QWEN = { name: 'Qwen3-30B-A3B', H: 2048, FF: 768, L: 48, nQ: 32, nKV: 4, hd: 128, E: 128, K: 8, V: 151936, qkNorm: true };

// Parameters by part. One expert is a SwiGLU block with three matrices (gate, up, down), no biases; the router is one
// matrix of hidden x experts (code: modeling_mixtral.py and modeling_qwen3_moe.py). Both models have separate input and
// output embeddings (tie_word_embeddings false) and two RMSNorm weights per layer plus one at the end.
export function parts(c) {
  const attn = c.H * c.nQ * c.hd + 2 * c.H * c.nKV * c.hd + c.nQ * c.hd * c.H + (c.qkNorm ? 2 * c.hd : 0);
  const expert = 3 * c.H * c.FF, router = c.H * c.E, norms = 2 * c.H, embed = 2 * c.V * c.H, last = c.H;
  const fixedLayer = attn + router + norms;                // everything in a layer that is not an expert
  const fixed = c.L * fixedLayer + embed + last;           // all weights that every token uses
  const total = fixed + c.L * c.E * expert, active = fixed + c.L * c.K * expert;
  return { attn, expert, router, norms, embed, fixed, fixedLayer, total, active, ratio: total / active,
    expertShare: expert / (expert + attn), expertsAll: c.L * c.E * expert, activeFrac: active / total,
    bytes: total * BF16, activeBytes: active * BF16, fitsH100: total * BF16 <= GPU.bytes, h100Share: (total * BF16) / GPU.bytes };
}

// ---- decode reads: how many experts a batch touches (our arithmetic; it assumes each token picks K of E experts
// uniformly and independently, which real routers do not) ----------------------------------------------------------------
export const touched = (c, B) => c.E * (1 - Math.pow(1 - c.K / c.E, B));
export function weightFloor(c, B) {
  const p = parts(c), t = touched(c, B);
  const bytes = (p.fixed + c.L * t * p.expert) * BF16;
  return { B, touched: t, bytes, s: bytes / BW, share: t / c.E };
}
export const BATCHES = [1, 4, 16, 64];
export const DENSE = MODELS['qwen3-8b'];                   // the course's dense model: weight bytes from its safetensors index
export const denseFloor = () => ({ bytes: DENSE.weightBytes, s: DENSE.weightBytes / BW });

// ---- the toy router: seeded, our own, untrained (the same code is in the Python cell) -----------------------------------
export const RNG = { mul: 48271, mod: 2147483647 };       // Park-Miller, the same in the Python cell
export const TOY = { d: 8, E: 8, K: 2, T: 2000, seed: 7, wScale: 4, tScale: 4, shared: 1.5, batches: [1, 4, 16] };
const sum = (a) => a.reduce((t, v) => t + v, 0);
// one token: top-K experts and their weights = softmax over the K kept logits (Mixtral's paper formula)
export function route(logits, K) {
  const idx = [...logits.keys()].sort((a, b) => logits[b] - logits[a]).slice(0, K);
  const m = Math.max(...idx.map((i) => logits[i])), ex = idx.map((i) => Math.exp(logits[i] - m)), z = sum(ex);
  return { idx, w: ex.map((e) => e / z) };
}
// the Hugging Face code's order: softmax over all experts, keep the top K, divide by their sum
export function routeHF(logits, K) {
  const m = Math.max(...logits), ex = logits.map((e) => Math.exp(e - m)), z = sum(ex), p = ex.map((e) => e / z);
  const idx = [...p.keys()].sort((a, b) => p[b] - p[a]).slice(0, K), s = sum(idx.map((i) => p[i]));
  return { idx, w: idx.map((i) => p[i] / s) };
}
const memo = {};
export function toyRun(shift) {
  if (memo[shift] !== undefined) return memo[shift];
  const { d, E, K, T } = TOY;
  let x = TOY.seed;
  const draw = () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod - 0.5; };
  const W = Array.from({ length: d }, () => Array.from({ length: E }, () => draw() * TOY.wScale));
  const toks = Array.from({ length: T }, () => Array.from({ length: d }, () => draw() * TOY.tScale + shift));
  const load = Array(E).fill(0), imp = Array(E).fill(0), picks = [];
  let wSumMin = Infinity, wSumMax = -Infinity;
  for (const t of toks) {
    const lg = Array.from({ length: E }, (_, e) => { let a = 0; for (let i = 0; i < d; i++) a += t[i] * W[i][e]; return a; });
    const r = route(lg, K);
    r.idx.forEach((e, j) => { load[e]++; imp[e] += r.w[j]; });
    const ws = sum(r.w); wSumMin = Math.min(wSumMin, ws); wSumMax = Math.max(wSumMax, ws);
    picks.push(r.idx);
  }
  const mean = sum(imp) / E, cv2 = sum(imp.map((v) => (v - mean) ** 2)) / E / (mean * mean);
  const distinct = TOY.batches.map((B) => {
    let tot = 0, n = 0;
    for (let i = 0; i + B <= T; i += B) { tot += new Set(picks.slice(i, i + B).flat()).size; n++; }
    return { B, mean: tot / n, formula: touched({ E, K }, B) };
  });
  return (memo[shift] = { load, imp, cv2, busiest: Math.max(...load) / (T * K), quietest: Math.min(...load) / (T * K), even: 1 / E, distinct, wSumMin, wSumMax, picked: sum(load) });
}

export function story() {
  const mx = parts(MIXTRAL), qw = parts(QWEN);
  const floors = BATCHES.map((B) => weightFloor(QWEN, B)), dense = denseFloor();
  return {
    mx, qw, floors, dense, spread: toyRun(0), shared: toyRun(TOY.shared),
    mxLayer: { attnShare: mx.attn / (mx.attn + MIXTRAL.E * mx.expert), expertsShare: 1 - mx.attn / (mx.attn + MIXTRAL.E * mx.expert), oneExpertShare: mx.expert / (mx.expert + mx.attn) },
    flopsPerTok: { mx: 2 * mx.active, qw: 2 * qw.active, mxIfDense: 2 * mx.total },
    mxExtra: mx.total - mx.active,
    dropQwen: dense.s / floors[0].s,
    gpuGiB: GPU.bytes / 2 ** 30,
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------
export const fmtB = (n, d = 1) => `${(n / 1e9).toFixed(d)}B`;
export const fmtGB = (b, d = 1) => `${(b / 1e9).toFixed(d)} GB`;
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const FORMULA = {
  gate: 'softmax of the top-K router scores',
  touched: 'E × (1 − (1 − K ÷ E)^B)',
  count: 'total = shared weights + experts × 3 × hidden × expert width; active = shared weights + K × 3 × hidden × expert width',
  flops: '2 × active weights',
};
export const EXPR = {
  mxTotal: `${fmtInt(parts(MIXTRAL).fixed)} shared + ${MIXTRAL.L} layers × ${MIXTRAL.E} experts × ${fmtInt(parts(MIXTRAL).expert)}`,
  mxActive: `${fmtInt(parts(MIXTRAL).fixed)} shared + ${MIXTRAL.L} layers × ${MIXTRAL.K} experts × ${fmtInt(parts(MIXTRAL).expert)}`,
  expert: `3 × ${fmtInt(MIXTRAL.H)} × ${fmtInt(MIXTRAL.FF)} = ${fmtInt(parts(MIXTRAL).expert)}`,
  qwExpert: `3 × ${fmtInt(QWEN.H)} × ${fmtInt(QWEN.FF)} = ${fmtInt(parts(QWEN).expert)}`,
  qwTouched: `${QWEN.E} × (1 − (1 − ${QWEN.K} ÷ ${QWEN.E})^B)`,
};
export const CMD = { gateKey: '`num_experts_per_tok`', expertsKey: '`num_local_experts`', qwKeys: '`num_experts`, `num_experts_per_tok`, `moe_intermediate_size`' };

// ---- quotes: [text, file under sources/] ----
const D = 't2-mixture-experts/', MX = D + 'arxiv-2401.04088.txt', SH = D + 'arxiv-1701.06538.txt', QR = D + 'arxiv-2505.09388.txt';
const HFM = D + 'transformers-v4.51.0-modeling_mixtral.py', HFQ = D + 'transformers-v4.51.0-modeling_qwen3_moe.py';
export const Q = {
  headline: ['As a result, each token has access to 47B parameters, but only uses 13B active parameters during inference.', MX],
  layers: ['each layer is composed of 8 feedforward blocks (i.e. experts).', MX],
  router: ['For every token, at each layer, a router network selects two experts to process the current state and combine their outputs.', MX],
  replaces: ['the MoE layer is applied independently per token and replaces the feed-forward (FFN) sub-block of the transformer block', MX],
  swiglu: ['For Mixtral we use the same SwiGLU architecture as the expert function', MX],
  gate: ['a simple and performant one is implemented by taking the softmax over the Top-K logits of a linear layer', MX],
  kFixed: ['If one increases n while keeping K fixed, one can increase the model’s parameter count while keeping its computational cost effectively constant.', MX],
  activeDef: ['the number of parameters used for processing an individual token (called the active parameter count), which grows with K up to n', MX],
  memory: ['The memory costs for serving Mixtral are proportional to its sparse parameter count, 47B, which is still smaller than Llama 2 70B.', MX],
  batched: ['They are more suitable for batched workloads where one can reach a good degree of arithmetic intensity.', MX],
  five: ['With 5x lower active parameters, Mixtral is able to outperform Llama 2 70B across most categories.', MX],
  noTopic: ['Surprisingly, we do not observe obvious patterns in the assignment of experts based on the topic.', MX],
  syntax: ['This suggests that the router does exhibit some structured syntactic behavior.', MX],
  repeat: ['consecutive tokens are often assigned the same experts', MX],
  oversub: ['cases with high locality are more likely to cause over-subscription of certain experts when doing Expert Parallelism', MX],
  epLoad: ['Note that EP introduces challenges in load balancing', MX],
  collapse: ['This imbalance is self-reinforcing, as the favored experts are trained more rapidly and thus are selected even more by the gating network.', SH],
  importance: ['We define the importance of an expert relative to a batch of training examples to be the batchwise sum of the gate values for that expert.', SH],
  cvLoss: ['This loss is equal to the square of the coefficient of variation of the set of importance values, multiplied by a hand-tuned scaling factor', SH],
  qwExperts: ['The Qwen3 MoE models have 128 total experts with 8 activated experts per token. Unlike Qwen2.5-MoE, the Qwen3-MoE design excludes shared experts.', QR],
  qwBalance: ['we adopt the global-batch load balancing loss', QR],
  hfAux: ['Computes auxiliary load balancing loss as in Switch Transformer - implemented in Pytorch.', HFM],
  hfTopk: ['routing_weights, selected_experts = torch.topk(routing_weights, self.top_k, dim=-1)', HFM],
  hfNorm: ['routing_weights /= routing_weights.sum(dim=-1, keepdim=True)', HFM],
  hfQwNorm: ['if self.norm_topk_prob:  # only diff with mixtral sparse moe block!', HFQ],
  hfLoop: ['for expert_idx in range(self.num_experts):', HFM],
  cfgMxE: ['"num_local_experts": 8', D + 'mistralai_Mixtral-8x7B-v0.1-config.json'],
  cfgMxK: ['"num_experts_per_tok": 2', D + 'mistralai_Mixtral-8x7B-v0.1-config.json'],
  cfgMxAux: ['"router_aux_loss_coef": 0.02', D + 'mistralai_Mixtral-8x7B-v0.1-config.json'],
  cfgQwE: ['"num_experts": 128', D + 'Qwen_Qwen3-30B-A3B-config.json'],
  cfgQwK: ['"num_experts_per_tok": 8', D + 'Qwen_Qwen3-30B-A3B-config.json'],
  cfgQwNorm: ['"norm_topk_prob": true', D + 'Qwen_Qwen3-30B-A3B-config.json'],
  cfgQwFF: ['"moe_intermediate_size": 768', D + 'Qwen_Qwen3-30B-A3B-config.json'],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  mixtral: { label: 'Jiang et al., Mixtral of Experts (arXiv 2401.04088)', url: 'https://arxiv.org/abs/2401.04088' },
  shazeer: { label: 'Shazeer et al., Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer (arXiv 1701.06538)', url: 'https://arxiv.org/abs/1701.06538' },
  qwen3: { label: 'Qwen Team, Qwen3 Technical Report (arXiv 2505.09388)', url: 'https://arxiv.org/abs/2505.09388' },
  mixtralConfig: { label: 'Mixtral-8x7B-v0.1 config.json on Hugging Face (revision fc7ac946)', url: 'https://huggingface.co/mistralai/Mixtral-8x7B-v0.1/blob/main/config.json' },
  qwenConfig: { label: 'Qwen3-30B-A3B config.json on Hugging Face (revision ad44e777)', url: 'https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json' },
  hfMixtral: { label: 'transformers v4.51.0: modeling_mixtral.py (the router, the expert loop, the auxiliary loss)', url: 'https://github.com/huggingface/transformers/blob/v4.51.0/src/transformers/models/mixtral/modeling_mixtral.py' },
  hfQwenMoe: { label: 'transformers v4.51.0: modeling_qwen3_moe.py', url: 'https://github.com/huggingface/transformers/blob/v4.51.0/src/transformers/models/qwen3_moe/modeling_qwen3_moe.py' },
  h100Smi: SC.h100Smi, h100: SC.h100,
};

export const WORK = {
  lead: 'Use this when you read a model card or pick a model to serve and it says "MoE", "A3B" or "8x7B".',
  rows: [
    { want: 'Know what a model costs to hold and to run.', do: 'Read the config.json: the number of experts, the number of experts per token and the expert width. Count with the formula in this lesson.', check: 'Your total should match the safetensors total in the Hugging Face model info, to the last parameter.' },
    { want: 'Check that it fits your GPU.', do: 'Multiply the TOTAL parameters by the bytes per weight, then add room for the KV cache and the engine.', check: 'Compare with the memory nvidia-smi reports for your card, not the number in its name.' },
    { want: 'Guess the speed at small batches.', do: 'Weights read per step is about the shared weights plus the experts the batch touches; use the touched-experts formula as a first guess.', check: 'Real routing is not uniform, so measure with real prompts on your engine before you promise a number.' },
    { want: 'Spot a routing problem in a trained model.', do: 'Count how many tokens each expert gets over a few thousand real tokens in one layer.', check: 'One expert far above the even share means idle experts and a slow step on the busy one.' },
    { want: 'Compare two models fairly.', do: 'Compare active parameters for the speed of one token and total parameters for the memory, and say which one you mean.', check: 'A "47B" model is not a "13B" model in either direction: it is 13B in compute and 47B in memory.' },
  ],
};

export const DEEPER = [
  { title: 'Mixtral of Experts (arXiv 2401.04088)', url: SOURCES.mixtral.url, why: 'The model behind the headline: the layer in one page, the size comparison and a routing analysis by topic.' },
  { title: 'The Sparsely-Gated Mixture-of-Experts Layer (arXiv 1701.06538)', url: SOURCES.shazeer.url, why: 'Where top-K gating and the balancing loss started, with the reasoning for each.' },
  { title: 'Qwen3 Technical Report (arXiv 2505.09388)', url: SOURCES.qwen3.url, why: 'A recent open MoE with many small experts and no shared expert.' },
  { title: 'transformers v4.51.0, modeling_mixtral.py', url: SOURCES.hfMixtral.url, why: 'The router and the expert loop in about fifty lines you can read.' },
];

export function quiz() {
  const s = story(), mx = s.mx;
  return [
    { q: 'Mixtral stores 47B parameters and uses 13B per token. Which number sets the memory you need, and which sets the compute per token?',
      a: `Total sets memory: every expert must be held, ${fmtGB(mx.bytes)} in BF16 by our arithmetic. Active sets compute: ${fmtB(mx.active)} weights per token here, so about ${fmtB(s.flopsPerTok.mx)} operations (${FORMULA.flops}). The paper's own words: "${say('memory')}"` },
    { q: 'What does the router output for one token, and why do the weights add up to one?',
      a: `${FORMULA.gate}: the scores of the ${MIXTRAL.K} chosen experts go through a softmax, so the ${MIXTRAL.K} weights are positive and sum to one (our toy checked all ${fmtInt(TOY.T)} tokens: every sum came out as ${s.spread.wSumMin.toFixed(6)}). The layer's output is the weighted sum of the chosen experts' outputs.` },
    { q: `A batch of ${BATCHES[3]} chats decodes at once on Qwen3-30B-A3B. Does it read only the ${QWEN.K} experts a single token uses?`,
      a: `No. Each token picks its own ${QWEN.K}, so the batch touches more. With uniform independent routing (our assumption) the formula ${EXPR.qwTouched} gives ${s.floors[3].touched.toFixed(1)} of ${QWEN.E} experts per layer, so the weight floor is ${fmtMs(s.floors[3].s)} (${fmtGB(s.floors[3].bytes)} at ${GPU.bandwidthTBs} TB/s), not ${fmtMs(s.floors[0].s)}. Real routing is less even, so the true number differs.` },
    { q: 'Why does a MoE need a balancing loss?',
      a: `Without one the router can favour a few experts: Shazeer et al. saw "${say('collapse')}" Our reading: idle experts waste stored weights, and a favoured one can become the slowest step. In our toy, a router whose inputs share a direction gave its busiest expert ${pct(s.shared.busiest,1)} of the picks (even would be ${pct(s.spread.even,1)}), against ${pct(s.spread.busiest,1)} for varied inputs.` },
    { q: 'Does each expert specialise in a topic such as maths or biology?',
      a: `Not in Mixtral, as far as its authors could see: "${say('noTopic')}" They did see patterns in syntax, and ${say('repeat')}, which matters for how experts are spread over GPUs.` },
  ];
}
