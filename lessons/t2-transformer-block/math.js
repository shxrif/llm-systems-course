// Lesson 2.5, "One transformer block": the single source of truth for every fact and number.
// Facts: saved files under sources/t2-transformer-block/ (README.txt there says how each was saved) and sources/Qwen_Qwen3-8B-*.
// tests/check-t2-transformer-block.mjs finds every quote below, word for word, in its saved file.
import { fmtInt, MODELS, GPUS, KV_DTYPES, bytesPerToken, stepFloor, SOURCES as SC } from '../chunking/math.js';
import { CTX, M, G } from '../specdec/math.js';

export { fmtInt, CTX, M, G };
export const CHECKED = '1 Dec 2026';
export const BF16 = KV_DTYPES.bf16.bytes;              // 2 bytes per BF16 number
const BW = parseFloat(G.bandwidthTBs) * 1e12;          // H100 SXM memory bandwidth, bytes per second

// ---- Qwen3-8B's shape: every number is in sources/Qwen_Qwen3-8B-config.json (the test reads it) ---------------------------
export const CFG = { H: 4096, FF: 12288, nQ: 32, nKV: 8, hd: 128, L: 36, V: 151936 };

// The weights of one block, from the layer code (modeling_qwen3.py, Qwen3Attention / Qwen3MLP / Qwen3DecoderLayer): no biases
// (config attention_bias false; the MLP's three Linear calls have bias=False), two RMSNorm weights of width H, and two of width hd.
export function blockParts({ H, FF, nQ, nKV, hd }) {
  const p = { q: H * nQ * hd, k: H * nKV * hd, v: H * nKV * hd, o: nQ * hd * H, qn: hd, kn: hd, gate: H * FF, up: H * FF, down: FF * H, ln1: H, ln2: H };
  const attn = p.q + p.k + p.v + p.o, qk = p.qn + p.kn, mlp = p.gate + p.up + p.down, norms = p.ln1 + p.ln2;
  return { ...p, attn, qk, mlp, norms, total: attn + qk + mlp + norms };
}

// ---- the original Transformer's own numbers (Vaswani et al., section 3.3: d_model = 512 and d_ff = 2048) -------------------
export const VASWANI = { dModel: 512, dFF: 2048, ffMatrices: 2 };

// ---- the toy block: seeded, our own, tiny, not a trained model (the same code is in the Python cell) -----------------------
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell
export const TOY = { H: 8, FF: 16, nQ: 4, nKV: 2, hd: 2, T: 4, seed: 7, scale: 0.8, eps: 1e-6 };
const sum = (a) => a.reduce((t, v) => t + v, 0);
let toyMemo = null;
export function toy() {
  if (toyMemo) return toyMemo;
  const c = TOY;
  let x = c.seed;
  const draw = () => { x = (x * RNG.mul) % RNG.mod; return (x / RNG.mod - 0.5) * c.scale; };
  const mat = (r, n) => Array.from({ length: r }, () => Array.from({ length: n }, draw));
  const ones = (n) => Array(n).fill(1);
  const X = mat(c.T, c.H);
  const W = { q: mat(c.H, c.nQ * c.hd), k: mat(c.H, c.nKV * c.hd), v: mat(c.H, c.nKV * c.hd), o: mat(c.nQ * c.hd, c.H), gate: mat(c.H, c.FF), up: mat(c.H, c.FF), down: mat(c.FF, c.H) };
  const ln1 = ones(c.H), ln2 = ones(c.H), qn = ones(c.hd), kn = ones(c.hd);
  const newRow = Array.from({ length: c.H }, draw);
  const counted = Object.values(W).reduce((t, m) => t + m.length * m[0].length, 0) + ln1.length + ln2.length + qn.length + kn.length;
  const mv = (v, m) => m[0].map((_, j) => { let t = 0; for (let i = 0; i < v.length; i++) t += v[i] * m[i][j]; return t; });
  const rms = (v, w) => { let t = 0; for (const e of v) t += e * e; const r = 1 / Math.sqrt(t / v.length + c.eps); return v.map((e, i) => e * r * w[i]); };
  const group = c.nQ / c.nKV;
  function run(inp) {
    const h = inp.map((r) => rms(r, ln1));
    const q = h.map((r) => mv(r, W.q)), k = h.map((r) => mv(r, W.k)), v = h.map((r) => mv(r, W.v));
    const heads = (r, n) => Array.from({ length: n }, (_, i) => r.slice(i * c.hd, (i + 1) * c.hd));
    const qh = q.map((r) => heads(r, c.nQ).map((e) => rms(e, qn))), kh = k.map((r) => heads(r, c.nKV).map((e) => rms(e, kn))), vh = v.map((r) => heads(r, c.nKV));
    const att = inp.map((_, t) => {
      const cat = [];
      for (let i = 0; i < c.nQ; i++) {
        const j = Math.floor(i / group), s = [];
        for (let u = 0; u <= t; u++) { let d = 0; for (let e = 0; e < c.hd; e++) d += qh[t][i][e] * kh[u][j][e]; s.push(d / Math.sqrt(c.hd)); }
        const mx = Math.max(...s), ex = s.map((e) => Math.exp(e - mx)), z = sum(ex);
        for (let e = 0; e < c.hd; e++) { let o = 0; for (let u = 0; u <= t; u++) o += (ex[u] / z) * vh[u][j][e]; cat.push(o); }
      }
      return mv(cat, W.o);
    });
    const x2 = inp.map((r, t) => r.map((e, j) => e + att[t][j]));
    const h2 = x2.map((r) => rms(r, ln2));
    const mlp = h2.map((r) => { const g = mv(r, W.gate), u = mv(r, W.up); return mv(g.map((e, i) => (e / (1 + Math.exp(-e))) * u[i]), W.down); });
    const out = x2.map((r, t) => r.map((e, j) => e + mlp[t][j]));
    return { out, att, mlp, h };
  }
  const a = run(X), X2 = X.map((r, t) => (t === c.T - 1 ? newRow : r)), b = run(X2);
  const maxAbs = (p, q, rows) => Math.max(...rows.flatMap((t) => p[t].map((e, j) => Math.abs(e - q[t][j]))));
  const early = Array.from({ length: c.T - 1 }, (_, t) => t), all = Array.from({ length: c.T }, (_, t) => t);
  const rebuilt = X.map((r, t) => r.map((e, j) => e + a.att[t][j] + a.mlp[t][j]));
  const f4 = (e) => e.toFixed(4);
  return (toyMemo = {
    counted, formula: blockParts({ H: c.H, FF: c.FF, nQ: c.nQ, nKV: c.nKV, hd: c.hd }).total,
    rowsIn: X.length, colsIn: X[0].length, rowsOut: a.out.length, colsOut: a.out[0].length,
    early: maxAbs(a.out, b.out, early), last: maxAbs(a.out, b.out, [c.T - 1]),
    resid: maxAbs(a.out, rebuilt, all),
    ms: a.h[0].reduce((t, e) => t + e * e, 0) / c.H,
    row0: a.out[0].map(f4).join(' '),
  });
}

// ---- the story: Qwen3-8B, one block, then the model, then one decode step on one H100 ----------------------------------
export function story() {
  const b = blockParts(CFG), { L, V, H } = CFG;
  const embed = V * H, head = V * H, finalNorm = H, blocks = L * b.total, total = blocks + embed + head + finalNorm;
  const per = bytesPerToken(M, BF16);
  const plain = stepFloor({ tokens: 1, kvReadBytes: CTX * per, kvWriteBytes: per }, M, G).s;
  const t = (bytes) => bytes / BW;
  const read = {
    mlp: t(BF16 * L * b.mlp), attn: t(BF16 * L * (b.attn + b.qk)), norms: t(BF16 * (L * b.norms + finalNorm)), edge: t(BF16 * (embed + head)),
    kv: t((CTX + 1) * per),
  };
  return {
    normAll: b.norms + b.qk, normAllShare: (b.norms + b.qk) / b.total,
    b, embed, head, finalNorm, blocks, total, bytes: total * BF16, plain, read, per,
    mlpShare: b.mlp / b.total, attnShare: (b.attn + b.qk) / b.total, normShare: b.norms / b.total, mlpPerAttn: b.mlp / b.attn,
    blocksShare: blocks / total, edgeShare: (embed + head) / total, blockBytes: BF16 * b.total, blockRead: t(BF16 * b.total),
    ffRatio: CFG.FF / H, group: CFG.nQ / CFG.nKV, qWidth: CFG.nQ * CFG.hd, kvWidth: CFG.nKV * CFG.hd,
    classic: { ffn: VASWANI.ffMatrices * H * 4 * H, ratio: VASWANI.dFF / VASWANI.dModel },
    swiglu: 3 * H * CFG.FF, swigluMore: (3 * H * CFG.FF) / (VASWANI.ffMatrices * H * 4 * H) - 1,
    readSum: read.mlp + read.attn + read.norms + read.edge + read.kv,
    share: { mlp: read.mlp / plain, attn: read.attn / plain, edge: read.edge / plain, kv: read.kv / plain },
    toy: toy(), toyBlock: blockParts(TOY).total,
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const fmtM = (x) => `${(x / 1e6).toFixed(1)} M`;
export const fmtB = (x) => `${(x / 1e9).toFixed(2)} B`;
export const fmtMB = (b) => `${(b / 1e6).toFixed(1)} MB`;
export const fmtGB = (b) => `${(b / 1e9).toFixed(2)} GB`;
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const fmtUs = (s) => `${(s * 1e6).toFixed(2)} µs`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const f4 = (x) => x.toFixed(4);

export const FORMULA = {
  attn: 'H × (heads × d_head) for Q, the same for O, and H × (KV heads × d_head) for each of K and V',
  mlp: '3 × H × FF',
  block: 'attention matrices + MLP matrices + norm weights',
  rms: 'x ÷ sqrt(mean of x squared + a tiny number), times a learned weight',
  swiglu: 'down( silu(gate(x)) × up(x) )',
  block2: 'x → norm → attention → add → norm → MLP → add',
};
export const EXPR = {
  q: `${fmtInt(CFG.H)} × (${CFG.nQ} × ${CFG.hd}) = ${fmtInt(blockParts(CFG).q)}`,
  k: `${fmtInt(CFG.H)} × (${CFG.nKV} × ${CFG.hd}) = ${fmtInt(blockParts(CFG).k)}`,
  mlp1: `${fmtInt(CFG.H)} × ${fmtInt(CFG.FF)} = ${fmtInt(blockParts(CFG).gate)}`,
  all: `${CFG.L} × ${fmtInt(blockParts(CFG).total)} + 2 × ${fmtInt(CFG.V)} × ${fmtInt(CFG.H)} + ${fmtInt(CFG.H)}`,
};
export const CMD = {
  toyShape: `${TOY.H} wide, ${TOY.nQ} query heads, ${TOY.nKV} key/value heads of ${TOY.hd}, MLP width ${TOY.FF}, ${TOY.T} tokens`,
  keys: '`hidden_size`, `intermediate_size`, `num_attention_heads`, `num_key_value_heads`, `head_dim`, `num_hidden_layers`, `vocab_size`',
};

// ---- quotes: [text, file under sources/] ----
const D = 't2-transformer-block/';
const VAS = D + 'vaswani2017-attention-1706.03762.txt', GLU = D + 'arxiv-2002.05202.txt', RMS = D + 'arxiv-1910.07467.txt', XIO = D + 'arxiv-2002.04745.txt';
const QR = D + 'arxiv-2505.09388.txt', HFC = D + 'transformers-v4.51.0-modeling_qwen3.py', COURSE = D + 'hf-llm-course-ch1-4-architecture.txt';
export const Q = {
  decoderOnly: ['Decoder-only models : Good for generative tasks such as text generation.', COURSE],
  ffn: ['In addition to attention sub-layers, each of the layers in our encoder and decoder contains a fully connected feed-forward network, which is applied to each position separately and identically. This consists of two linear transformations with a ReLU activation in between.', VAS],
  dims: ['d_{\\text{model}}=512 , and the inner-layer has dimensionality d_{ff}=2048', VAS],
  preLN: ['The Pre-LN Transformer puts the layer normalization inside the residual connection and equips with an additional final-layer normalization before prediction', XIO],
  preLNgrad: ['if the layer normalization is put inside the residual blocks (recently proposed as Pre-LN Transformer), the gradients are well-behaved at initialization.', XIO],
  rms: ['RMSNorm regularizes the summed inputs to a neuron in one layer according to root mean square (RMS), giving the model re-scaling invariance property and implicit learning rate adaptation ability.', RMS],
  rmsCheap: ['RMSNorm is computationally simpler and thus more efficient than LayerNorm.', RMS],
  glu3: ['All of these layers have three weight matrices, as opposed to two for the original FFN.', GLU],
  qwenArch: ['and RMSNorm ( Jiang et al., 2023 ) with pre-normalization.', QR],
  qwenQK: ['introduce QK-Norm ( Dehghani et al., 2023 ) to the attention mechanism to ensure stable training for Qwen3.', QR],
  codeRes: ['residual = hidden_states', HFC],
  codeNorm1: ['hidden_states = self.input_layernorm(hidden_states)', HFC],
  codeAdd: ['hidden_states = residual + hidden_states', HFC],
  codeNorm2: ['hidden_states = self.post_attention_layernorm(hidden_states)', HFC],
  codeMlp: ['down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))', HFC],
  codeO: ['config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias', HFC],
  codeQK: ['unlike olmo, only on the head dim!', HFC],
  codeOnes: ['self.weight = nn.Parameter(torch.ones(hidden_size))', HFC],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  hfCode: { label: 'Hugging Face Transformers v4.51.0, src/transformers/models/qwen3/modeling_qwen3.py (the layer code: norm, attention, MLP, residuals)', url: 'https://github.com/huggingface/transformers/blob/v4.51.0/src/transformers/models/qwen3/modeling_qwen3.py' },
  qwen3Config: SC.qwen3Config,
  qwen3Report: { label: 'Qwen Team, Qwen3 Technical Report (arXiv 2505.09388): architecture, section 2.1', url: 'https://arxiv.org/abs/2505.09388' },
  vaswani: { label: 'Vaswani et al., Attention Is All You Need (arXiv 1706.03762): the original block, section 3', url: 'https://arxiv.org/abs/1706.03762' },
  glu: { label: 'Shazeer, GLU Variants Improve Transformer (arXiv 2002.05202): the gated feed-forward layer', url: 'https://arxiv.org/abs/2002.05202' },
  rmsnorm: { label: 'Zhang and Sennrich, Root Mean Square Layer Normalization (arXiv 1910.07467)', url: 'https://arxiv.org/abs/1910.07467' },
  preln: { label: 'Xiong et al., On Layer Normalization in the Transformer Architecture (arXiv 2002.04745)', url: 'https://arxiv.org/abs/2002.04745' },
  hfCourse: { label: 'Hugging Face LLM course, chapter 1.4: how Transformers work (encoder, decoder, decoder-only)', url: 'https://huggingface.co/learn/llm-course/en/chapter1/4' },
  h100: SC.h100,
};

export const WORK = {
  lead: 'Use this when you size a model, read an unfamiliar model file, or plan the memory and the speed of a step.',
  rows: [
    { want: 'Count a model\'s parameters before you download it.', do: `Read ${CMD.keys} from \`config.json\`, then add the formulas from this lesson: matrices per block, times the number of blocks, plus the two vocabulary tables and the last norm.`, check: 'Compare with `total_size` in the checkpoint\'s safetensors index divided by the bytes of one stored number.' },
    { want: 'Find where a step\'s bytes go.', do: 'Split one block\'s weights into attention, MLP and norms, and multiply by the number of blocks. At small batches each step reads all of them once.', check: 'The parts plus the K and V read should add up to the step\'s floor in your own model of the machine.' },
    { want: 'Check that a new model fits this template.', do: 'Open its decoder-layer code and write down the order: norm, attention, add, norm, MLP, add. Count the linear layers and look for biases.', check: 'If the order, the number of MLP matrices or the bias flags differ, redo the count with that model\'s own layer.' },
    { want: 'Plan a smaller model of the same shape.', do: 'Change the width, the number of blocks and the heads in the formulas, and keep the MLP width at the same multiple of the model width.', check: 'Run the Python cell with the new numbers: the counted weights must equal the formula.' },
  ],
};

export const DEEPER = [
  { title: 'Hugging Face Transformers, Qwen3 layer code', url: SOURCES.hfCode.url, why: 'The exact layer: where each norm, matrix and addition sits. Read the decoder layer first, then the attention and MLP classes.' },
  { title: 'Qwen3 Technical Report', url: SOURCES.qwen3Report.url, why: 'What the Qwen team says about its choices (RMSNorm with pre-norm, the gated MLP, grouped heads, query-key norm), in the architecture section.' },
  { title: 'GLU Variants Improve Transformer', url: SOURCES.glu.url, why: 'Where the three-matrix MLP comes from, and the small tests that compared the gates.' },
  { title: 'On Layer Normalization in the Transformer Architecture', url: SOURCES.preln.url, why: 'Why moving the norm inside the residual branch changes how gradients behave at the start of training.' },
];

export function quiz() {
  const s = story(), b = s.b;
  return [
    { q: 'What does a block add to its input, and what shape does it keep?',
      a: `It adds the attention output, then the MLP output, to the running sum: ${FORMULA.block2}. The shape stays ${TOY.T} rows by ${TOY.H} columns in the toy and tokens by ${fmtInt(CFG.H)} in Qwen3-8B, so blocks can be stacked ${CFG.L} times.` },
    { q: 'Where do most of a block\'s weights sit in Qwen3-8B?',
      a: `In the MLP: ${EXPR.mlp1} for each of its three matrices, ${fmtInt(b.mlp)} in all, ${pct(s.mlpShare, 1)} of the block. The attention matrices hold ${pct(s.attnShare, 1)}, the norms ${pct(s.normShare, 3)}.` },
    { q: 'Why are K and V smaller than Q in Qwen3-8B?',
      a: `Q has ${CFG.nQ} heads of ${CFG.hd}, K and V only ${CFG.nKV} (grouped-query attention, lesson 2.13). So Q is ${EXPR.q}, K is ${EXPR.k}: ${s.group} query heads share each key/value head.` },
    { q: 'Add up the model: how many parameters, and how do you know it is right?',
      a: `${EXPR.all} = ${fmtInt(s.total)}. In BF16 that is ${fmtInt(s.bytes)} bytes, the same as the saved index's total size. Our arithmetic, checked against the file.` },
    { q: `Why is the MLP the biggest part of the decode step's floor?`,
      a: `Because it holds the most weights, and a decode step reads every weight once (our floor model). The MLP weights are ${pct(s.share.mlp, 0)} of the floor of ${fmtMs(s.plain)}, attention weights ${pct(s.share.attn, 0)}, the two vocabulary tables ${pct(s.share.edge, 0)}, K and V ${pct(s.share.kv, 0)}. Our arithmetic, not a measured step.` },
  ];
}
