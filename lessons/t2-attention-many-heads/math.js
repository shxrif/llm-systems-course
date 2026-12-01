// Lesson 2.4, "Attention, many heads": the single source of truth for every fact and number.
// Facts: the saved files under sources/t2-attention-many-heads/ (its README.txt says how each was made) and sources/Qwen_Qwen3-8B-config.json.
// tests/check-t2-attention-many-heads.mjs finds every quote below, word for word, in its saved file and recomputes the toy.
import { fmtInt, SOURCES as SC, bytesPerToken, KV_DTYPES } from '../chunking/math.js';
import { M, CTX } from '../specdec/math.js';

export { fmtInt };
export const CHECKED = '27 Nov 2026';

// ---- the running example: Qwen3-8B (the model of lessons 2.1 to 2.3 and of Track 5) ---------------------------------------
// All five numbers are in config.json; the test reads them from the saved file.
export const CFG = { layers: 36, hidden: 4096, heads: 32, kvHeads: 8, headDim: 128 };
export const BF16_BYTES = 2;
export const TOTAL_BYTES = M.weightBytes;                 // safetensors index total_size (BF16 weights)
export const RNG = { mul: 48271, mod: 2147483647 };       // Park-Miller, the same in the Python cell
const lcg = (seed) => { let x = seed; return () => { x = (x * RNG.mul) % RNG.mod; return x; }; };

// ---- the toy: 4 tokens, model width 8, 2 heads of 4, small whole-number weights drawn with Park-Miller -------------------
export const DEMO = { tokens: 4, dModel: 8, heads: 2, seed: 3 };
const dot = (a, b) => a.reduce((t, v, i) => t + v * b[i], 0);
const mm = (A, B) => A.map((r) => B[0].map((_, j) => dot(r, B.map((row) => row[j]))));
const tr = (A) => A[0].map((_, j) => A.map((r) => r[j]));
export function softmax(row) {                              // row may hold -Infinity (masked)
  const mx = Math.max(...row), e = row.map((v) => Math.exp(v - mx)), t = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / t);
}
export function demo() {
  const { tokens: T, dModel: D, heads: H } = DEMO, dh = D / H, next = lcg(DEMO.seed), draw = () => (next() % 3) - 1;
  const mat = (r, c) => Array.from({ length: r }, () => Array.from({ length: c }, draw));
  const X = mat(T, D), per = [];
  for (let h = 0; h < H; h++) {
    const WQ = mat(D, dh), WK = mat(D, dh), WV = mat(D, dh);
    const Q = mm(X, WQ), K = mm(X, WK), V = mm(X, WV), S = mm(Q, tr(K));
    const scaled = S.map((r) => r.map((v) => v / Math.sqrt(dh)));
    const A = scaled.map((r, i) => softmax(r.map((v, j) => (j <= i ? v : -Infinity))));
    per.push({ S, scaled, A, O: mm(A, V) });
  }
  const WO = mat(D, D);
  const C = X.map((_, i) => per.flatMap((p) => p.O[i]));
  return { T, D, H, dh, per, Y: mm(C, WO) };
}
const f = (x, d) => (x + 0).toFixed(d);
export const PARAM_HEADS = [1, 2, 4, 8];
export const paramRows = () => PARAM_HEADS.map((h) => ({ h, dh: DEMO.dModel / h, total: 4 * h * DEMO.dModel * (DEMO.dModel / h) }));

// ---- why divide by the square root of d_k: random +1/-1 numbers, 8 keys, the average of the largest weight ----------------
export const SCALE = { dks: [4, 64, 512], keys: 8, trials: 400, seed: 5 };
export function scaleTest() {
  const next = lcg(SCALE.seed), sign = () => (next() % 2) * 2 - 1, vec = (n) => Array.from({ length: n }, sign);
  return SCALE.dks.map((dk) => {
    let sum = 0, sq = 0, n = 0, mu = 0, ms = 0;
    for (let t = 0; t < SCALE.trials; t++) {
      const q = vec(dk), s = Array.from({ length: SCALE.keys }, () => dot(q, vec(dk)));
      for (const v of s) { sum += v; sq += v * v; n++; }
      mu += Math.max(...softmax(s)); ms += Math.max(...softmax(s.map((v) => v / Math.sqrt(dk))));
    }
    const m = sum / n;
    return { dk, variance: sq / n - m * m, maxUnscaled: mu / SCALE.trials, maxScaled: ms / SCALE.trials };
  });
}

// The lines the Python cell prints too (the test compares them).
export function demoLines() {
  const d = demo(), out = [];
  out.push(`x: ${d.T} tokens x ${d.D} numbers. Each of ${d.H} heads: W_Q, W_K, W_V are ${d.D}x${d.dh}; Q, K, V are ${d.T}x${d.dh}; scores are ${d.T}x${d.T}`);
  d.per.forEach((p, h) => {
    const i = d.T - 1;
    out.push(`head ${h + 1}, token ${d.T}: scores ${p.S[i].join(' ')} | divided by sqrt(${d.dh}): ${p.scaled[i].map((v) => f(v, 1)).join(' ')} | weights ${p.A[i].map((v) => f(v, 3)).join(' ')} | sum ${f(p.A[i].reduce((a, b) => a + b, 0), 3)}`);
  });
  out.push(`head 1, token 2: weights ${d.per[0].A[1].map((v) => f(v, 3)).join(' ')}`);
  out.push(`token ${d.T} output: ${d.Y[d.T - 1].map((v) => f(v, 2)).join(' ')}`);
  for (const r of paramRows()) out.push(`${r.h} heads of ${r.dh}: W_Q, W_K, W_V, W_O hold ${r.total} numbers`);
  for (const r of scaleTest()) out.push(`d_k ${r.dk}: variance of q.k ${f(r.variance, 1)} (scaled ${f(r.variance / r.dk, 2)}); mean largest of ${SCALE.keys} weights ${f(r.maxUnscaled, 3)} unscaled, ${f(r.maxScaled, 3)} scaled`);
  return out;
}

// ---- Qwen3-8B's attention, from config.json and the saved modelling code ------------------------------------------------------
export function qwen() {
  const c = CFG, qOut = c.heads * c.headDim, kvOut = c.kvHeads * c.headDim;
  const q = c.hidden * qOut, k = c.hidden * kvOut, v = k, o = qOut * c.hidden, layer = q + k + v + o;
  const params = TOTAL_BYTES / BF16_BYTES;
  return { qOut, kvOut, q, k, v, o, layer, all: layer * c.layers, params, share: (layer * c.layers) / params, groups: c.heads / c.kvHeads,
    perTok: bytesPerToken(M, KV_DTYPES.bf16.bytes), scoresPerLayer: c.heads * CTX * CTX };
}
export const qwenLines = () => {
  const s = qwen();
  return [`Qwen3-8B per layer: q_proj ${fmtInt(s.q)} + k_proj ${fmtInt(s.k)} + v_proj ${fmtInt(s.v)} + o_proj ${fmtInt(s.o)} = ${fmtInt(s.layer)}; ${CFG.layers} layers = ${fmtInt(s.all)}`,
    `cache per token: ${fmtInt(s.perTok)} bytes; scores per layer for ${fmtInt(CTX)} tokens: ${fmtInt(s.scoresPerLayer)}`];
};

// ---- the original paper's head table: base model, English to German, dev set (Table 3 rows base and A) ------------------------
export const PAPER = { // h heads, d_k, BLEU
  rows: [{ h: 1, dk: 512, bleu: 24.9 }, { h: 4, dk: 128, bleu: 25.5 }, { h: 8, dk: 64, bleu: 25.8 }, { h: 16, dk: 32, bleu: 25.8 }, { h: 32, dk: 16, bleu: 25.4 }],
  dModel: 512, base: 8,
};

export function story() {
  const d = demo(), sc = scaleTest(), w = qwen(), best = Math.max(...PAPER.rows.map((r) => r.bleu));
  return {
    d, dh: d.dh, last: d.T - 1, h1: d.per[0], h2: d.per[1], sc, w, params: paramRows(), cfg: CFG, ctx: CTX, paper: PAPER, best,
    gapOne: best - PAPER.rows[0].bleu, gap32: best - PAPER.rows[4].bleu,
    wqAll: 4 * DEMO.dModel * DEMO.dModel, maxDiffHeads: Math.max(...d.per[0].A[d.T - 1].map((v, j) => Math.abs(v - d.per[1].A[d.T - 1][j]))),
    masked: d.per[0].A[1].filter((v) => v === 0).length, cacheChat: w.perTok * CTX,
  };
}

// ---- formatting ------------------------------------------------------------------------------------------------------------------
export const f1 = (x) => (x + 0).toFixed(1), f2 = (x) => (x + 0).toFixed(2), f3 = (x) => (x + 0).toFixed(3);
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const fmtMB = (b, d = 2) => `${(b / 1e6).toFixed(d)} MB`;
export const FORMULA = { attn: 'softmax(Q · Kᵀ ÷ √d_head) · V', head: 'd_head = d_model ÷ heads', cache: 'tokens × cache bytes per token' };
export const EXPR = (() => {
  const s = story(), c = CFG;
  return {
    qDim: `${c.heads} × ${c.headDim} = ${fmtInt(s.w.qOut)}`, kvDim: `${c.kvHeads} × ${c.headDim} = ${fmtInt(s.w.kvOut)}`,
    layer: `${fmtInt(s.w.q)} + ${fmtInt(s.w.k)} + ${fmtInt(s.w.v)} + ${fmtInt(s.w.o)} = ${fmtInt(s.w.layer)}`,
    all: `${fmtInt(s.w.layer)} × ${c.layers} = ${fmtInt(s.w.all)}`,
    scores: `${c.heads} × ${fmtInt(CTX)} × ${fmtInt(CTX)} = ${fmtInt(s.w.scoresPerLayer)}`,
    cache: `2 × ${c.layers} × ${c.kvHeads} × ${c.headDim} × ${BF16_BYTES} = ${fmtInt(s.w.perTok)} bytes`,
    toyHead: `${DEMO.dModel} ÷ ${DEMO.heads} = ${s.dh}`,
  };
})();
export const CMD = { shape: 'model.model.layers[n].self_attn.q_proj.weight.shape', sdpa: 'torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)' };

// ---- quotes: [text, file under sources/] ----
const T = 't2-attention-many-heads/';
const V = T + 'vaswani2017-attention-1706.03762.txt', H = T + 'hf-llm-course-ch1-4-architecture.txt', QM = T + 'transformers-v4.51.0-modeling_qwen3.py', CF = 'Qwen_Qwen3-8B-config.json';
export const Q = {
  hfAttn: ['this layer will tell the model to pay specific attention to certain words in the sentence you passed it (and more or less ignore the others) when dealing with the representation of each word.', H],
  vDot: ['We compute the dot products of the query with all keys', V],
  vSoft: ['apply a softmax function to obtain the weights on the values.', V],
  vSelf: ['In a self-attention layer all of the keys, values and queries come from the same place', V],
  vVar: ['assume that the components of q and k are independent random variables with mean 0 and variance 1', V],
  vBig: ['the dot products grow large in magnitude, pushing the softmax function into regions where it has extremely small gradients', V],
  vMask: ['We need to prevent leftward information flow in the decoder to preserve the auto-regressive property.', V],
  vHeads: ['Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions.', V],
  vSingle: ['With a single attention head, averaging inhibits this.', V],
  vConcat: ['These are concatenated and once again projected, resulting in the final values', V],
  vCost: ['Due to the reduced dimension of each head, the total computational cost is similar to that of single-head attention with full dimensionality.', V],
  vEight: ['In this work we employ h=8 parallel attention layers, or heads.', V],
  vKeep: ['keeping the amount of computation constant', V],
  vDrop: ['While single-head attention is 0.9 BLEU worse than the best setting, quality also drops off with too many heads.', V],
  vRows: ['(A) 1 512 512 5.29 24.9 4 128 128 5.00 25.5 16 32 32 4.91 25.8 32 16 16 5.01 25.4', V],
  vBase: ['base 6 512 2048 8 64 64 0.1 0.1 100K 4.92 25.8 65', V],
  qScale: ['self.scaling = self.head_dim**-0.5', QM],
  qQProj: ['config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias', QM],
  qKProj: ['config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias', QM],
  qScores: ['attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling', QM],
  qSoftmax: ['attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)', QM],
  qOut: ['attn_output = torch.matmul(attn_weights, value_states)', QM],
  qCausal: ['self.is_causal = True', QM],
  cHidden: ['"hidden_size": 4096,', CF], cHeads: ['"num_attention_heads": 32,', CF], cKv: ['"num_key_value_heads": 8,', CF], cHead: ['"head_dim": 128,', CF], cLayers: ['"num_hidden_layers": 36,', CF],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  vaswani: { label: 'Vaswani et al., Attention Is All You Need (arXiv 1706.03762, v7): scaled dot-product attention, multi-head attention, Table 3', url: 'https://arxiv.org/abs/1706.03762' },
  hfCourse: { label: 'Hugging Face LLM course, chapter 1.4: How do Transformers work?', url: 'https://huggingface.co/learn/llm-course/en/chapter1/4' },
  qwenCode: { label: 'Hugging Face transformers v4.51.0, models/qwen3/modeling_qwen3.py: Qwen3Attention and eager_attention_forward', url: 'https://github.com/huggingface/transformers/blob/v4.51.0/src/transformers/models/qwen3/modeling_qwen3.py' },
  qwen3Config: SC.qwen3Config,
};

export const WORK = {
  lead: 'Use this when you read a new model or write your own attention layer and want to know what its shapes mean.',
  rows: [
    { want: 'Read the attention shape of a model you want to run.', do: 'Open its config.json and read `hidden_size`, `num_attention_heads`, `head_dim` and `num_key_value_heads`. Multiply heads by head size and compare it with the width.', check: `Load the model and print \`${CMD.shape}\`: it should be (query heads × head size) by width.` },
    { want: 'Check an attention layer you wrote.', do: 'Run your layer and PyTorch\'s built-in attention on the same random numbers, with the causal mask on in both.', check: `Call \`${CMD.sdpa}\` and compare outputs with \`torch.allclose\`; a small difference in BF16 is expected, a large one is a bug.` },
    { want: 'Track down NaN or a flat attention pattern.', do: 'Print the largest score before the softmax, check that the scores are divided by the square root of the head size, and run the softmax in full precision when the model is BF16.', check: 'Compare the largest score and the largest weight on one batch against a known-good copy.' },
    { want: 'Pick the number of heads for a small model you train.', do: 'Keep heads × head size equal to the width, and try two or three head counts in short runs with the same data and seed.', check: 'The parameter count printed for each run must be identical; then compare the loss curves.' },
  ],
};

export const DEEPER = [
  { title: 'Attention Is All You Need', url: SOURCES.vaswani.url, why: 'The section on attention defines scaled dot-product and multi-head attention, and its table of variations changes the number of heads.' },
  { title: 'Hugging Face LLM course: how Transformers work', url: SOURCES.hfCourse.url, why: 'A plain-words first look at attention layers, the decoder mask and the encoder and decoder halves.' },
  { title: 'transformers: Qwen3-8B attention code', url: SOURCES.qwenCode.url, why: 'The real layer for Qwen3-8B: the four projections, the scaling, the causal flag and the softmax.' },
  { title: 'Qwen3-8B config.json', url: SOURCES.qwen3Config.url, why: 'The five numbers (width, heads, key and value heads, head size, layers) that fix every shape in this lesson.' },
];

export function quiz() {
  const s = story(), w = s.w, c = CFG;
  return [
    { q: 'What do the query, the key and the value of a token each do?',
      a: `The query is what this token looks for. Each earlier token's key is matched against it by a dot product; the softmax turns the scores into weights that sum to one; the weights then mix the tokens' values into the output. (Our reading of the roles; the paper defines the maths.)` },
    { q: `Why are the scores divided by the square root of d_k?`,
      a: `For random numbers with mean zero and variance one, a dot product of length d_k has variance d_k, so scores grow with the head size and the softmax collapses onto one key. In our test at d_k = ${s.sc[2].dk} the variance was ${f1(s.sc[2].variance)} and the largest of ${SCALE.keys} weights averaged ${f3(s.sc[2].maxUnscaled)}; after dividing it was ${f3(s.sc[2].maxScaled)}.` },
    { q: 'Why does splitting a layer into several heads cost nothing extra in parameters?',
      a: `Each head's projections are narrower: d_head = ${EXPR.toyHead} in the toy. ${PARAM_HEADS.length} head counts all give ${s.wqAll} numbers in W_Q, W_K, W_V and W_O together, because heads × d_head stays equal to d_model (our arithmetic).` },
    { q: 'In the paper, is more heads always better?',
      a: `No. At the same computation, one head scored ${f1(s.paper.rows[0].bleu)} BLEU, ${s.paper.base} heads ${f1(s.paper.rows[2].bleu)}, ${s.paper.rows[4].h} heads ${f1(s.paper.rows[4].bleu)} (English to German dev set, base model). Too few and too many both lose.` },
    { q: `How big are Qwen3-8B's attention weights?`,
      a: `${EXPR.layer} numbers per layer, so ${EXPR.all} for the model: ${pct(w.share)} of its ${fmtInt(w.params)} parameters (our arithmetic from config.json and the weight-file size).` },
  ];
}
