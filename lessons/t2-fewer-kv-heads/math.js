// Lesson 2.13, "Fewer KV heads: MQA, GQA, MLA": the single source of truth for every fact and number.
// Facts: the saved files under sources/t2-fewer-kv-heads/ (its README.txt says how each was made) and sources/Qwen_Qwen3-8B-config.json.
// tests/check-t2-fewer-kv-heads.mjs finds every quote below, word for word, in its saved file and recomputes the toys.
import { fmtInt, SOURCES as SC, bytesPerToken, stepFloor, KV_DTYPES } from '../chunking/math.js';
import { M, G, CTX } from '../specdec/math.js';

export { fmtInt, CTX };
export const CHECKED = '1 Dec 2026';

// ---- the running example: Qwen3-8B (lesson 2.4's model, and Track 5's) on one H100; every shape number is in config.json ----
export const CFG = { layers: 36, hidden: 4096, heads: 32, kvHeads: 8, headDim: 128 };
export const BF16_BYTES = KV_DTYPES.bf16.bytes;
export const BATCH = 32;                                  // chats decoding together (our choice, as in lesson 5.29)
export const RNG = { mul: 48271, mod: 2147483647 };       // Park-Miller, the same in the Python cell
const lcg = (seed) => { let x = seed; return () => { x = (x * RNG.mul) % RNG.mod; return x; }; };

// ---- the cache of Qwen3-8B if it kept a different number of K and V heads (our arithmetic; weights held fixed) -------------------
// MLA row: DeepSeek-V2's recipe (latent of 4 head-widths plus half a head-width for the rotary part) put on Qwen3-8B's shapes.
export const MLA_RECIPE = { latentHeads: 4, ropeHalves: 1 };   // d_c = 4 d_h, d_h^R = d_h / 2 (the paper's Table 1 caption)
export const VARIANTS = [
  { key: 'mha', name: 'MHA', kv: CFG.heads },
  { key: 'gqa8', name: 'GQA (real)', kv: CFG.kvHeads },
  { key: 'gqa4', name: 'GQA, fewer', kv: CFG.kvHeads / 2 },
  { key: 'mqa', name: 'MQA', kv: 1 },
  { key: 'mla', name: 'MLA-style', kv: null },
];
export const elementsPerToken = (v) => (v.kv === null ? (MLA_RECIPE.latentHeads * CFG.headDim + CFG.headDim / 2) * CFG.layers : 2 * CFG.layers * v.kv * CFG.headDim);
export function variantRows() {
  const free = G.bytes - M.weightBytes;
  return VARIANTS.map((v) => {
    const perTok = elementsPerToken(v) * BF16_BYTES;
    const fl = stepFloor({ tokens: BATCH, kvReadBytes: BATCH * CTX * perTok, kvWriteBytes: BATCH * perTok }, M, G);
    return { ...v, elements: elementsPerToken(v), perTok, perChat: perTok * CTX, readBytes: BATCH * CTX * perTok, floorS: fl.s, bound: fl.bound, fit: Math.floor(free / perTok), free };
  });
}

// ---- toy 1: turn many K and V heads into fewer by averaging (the GQA paper's conversion), on random whole-number weights --------
export const TOY = { tokens: 5, dModel: 16, heads: 8, dh: 4, seed: 7, groups: [8, 4, 2, 1] };
const dot = (a, b) => a.reduce((t, v, i) => t + v * b[i], 0);
const softmax = (row) => { const mx = Math.max(...row), e = row.map((v) => Math.exp(v - mx)), t = e.reduce((a, b) => a + b, 0); return e.map((v) => v / t); };
const vecmat = (x, W) => W[0].map((_, j) => dot(x, W.map((r) => r[j])));
export function toyWeights() {
  const next = lcg(TOY.seed), draw = () => (next() % 3) - 1, mat = (r, c) => Array.from({ length: r }, () => Array.from({ length: c }, draw));
  const X = mat(TOY.tokens, TOY.dModel), per = Array.from({ length: TOY.heads }, () => ({ WQ: mat(TOY.dModel, TOY.dh), WK: mat(TOY.dModel, TOY.dh), WV: mat(TOY.dModel, TOY.dh) }));
  return { X, per };
}
const meanMats = (Ms) => Ms[0].map((r, i) => r.map((_, j) => Ms.reduce((t, Mx) => t + Mx[i][j], 0) / Ms.length));
// output of the last token for every head, when the K and V weights of each group of heads are averaged
export function toyOutput(groups) {
  const { X, per } = toyWeights(), size = TOY.heads / groups, last = TOY.tokens - 1, out = [];
  for (let h = 0; h < TOY.heads; h++) {
    const g = Math.floor(h / size), mates = per.slice(g * size, (g + 1) * size);
    const WK = meanMats(mates.map((p) => p.WK)), WV = meanMats(mates.map((p) => p.WV));
    const q = vecmat(X[last], per[h].WQ), K = X.map((x) => vecmat(x, WK)), V = X.map((x) => vecmat(x, WV));
    const a = softmax(K.map((k) => dot(q, k) / Math.sqrt(TOY.dh)));
    out.push(...V[0].map((_, c) => a.reduce((t, w, j) => t + w * V[j][c], 0)));
  }
  return out;
}
export function toyRows() {
  const base = toyOutput(TOY.heads), norm = (v) => Math.sqrt(dot(v, v));
  return TOY.groups.map((g) => {
    const o = toyOutput(g);
    return { groups: g, perToken: 2 * g * TOY.dh, change: norm(o.map((v, i) => v - base[i])) / norm(base) };
  });
}

// ---- toy 2: keep one small latent instead of K and V; the key matrix folds into the query, so keys are never rebuilt ----------
export const LATENT = { tokens: 5, dModel: 16, heads: 8, dh: 4, dc: 4, seed: 11 };
export function latentToy() {
  const L = LATENT, next = lcg(L.seed), draw = () => (next() % 3) - 1, mat = (r, c) => Array.from({ length: r }, () => Array.from({ length: c }, draw));
  const X = mat(L.tokens, L.dModel), WD = mat(L.dModel, L.dc), heads = Array.from({ length: L.heads }, () => ({ WQ: mat(L.dModel, L.dh), UK: mat(L.dc, L.dh), UV: mat(L.dc, L.dh) }));
  const C = X.map((x) => vecmat(x, WD)), last = L.tokens - 1;
  let maxDiff = 0, sumAbs = 0;
  for (const p of heads) {
    const q = vecmat(X[last], p.WQ);
    const K = C.map((c) => vecmat(c, p.UK)), V = C.map((c) => vecmat(c, p.UV));
    const full = softmax(K.map((k) => dot(q, k) / Math.sqrt(L.dh)));
    const qAbs = p.UK.map((row) => dot(row, q));                       // W_UK folded into the query: a vector of length dc
    const sc = C.map((c) => dot(qAbs, c));
    const small = softmax(sc.map((v) => v / Math.sqrt(L.dh)));
    const outFull = V[0].map((_, c) => full.reduce((t, w, j) => t + w * V[j][c], 0));
    const mix = C[0].map((_, c) => small.reduce((t, w, j) => t + w * C[j][c], 0));   // mix the latents, then apply W_UV once
    const outSmall = vecmat(mix, p.UV);
    sumAbs += outFull.reduce((t, v) => t + Math.abs(v), 0);
    maxDiff = Math.max(maxDiff, ...outFull.map((v, i) => Math.abs(v - outSmall[i])), ...sc.map((v, j) => Math.abs(v - dot(q, K[j]))));
  }
  return { fullPerToken: 2 * L.heads * L.dh, latentPerToken: L.dc, maxDiff, sumAbs, ratio: (2 * L.heads * L.dh) / L.dc };
}

const f = (x, d) => (x + 0).toFixed(d);
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const fmtGB = (b, d = 2) => `${(b / 1e9).toFixed(d)} GB`;
export const fmtKB = (b, d = 1) => `${(b / 1e3).toFixed(d)} kB`;
export const fmtTok = (t) => (t >= 1e6 ? `${(t / 1e6).toFixed(2)} M` : `${fmtInt(Math.round(t / 1000))} k`);

// The lines the Python cell prints too (the test compares them).
export function demoLines() {
  const rows = variantRows(), out = [];
  out.push(`cache bytes per token (BF16), Qwen3-8B shape: ${rows.map((r) => `${r.key} ${fmtInt(r.perTok)}`).join('; ')}`);
  out.push(`floor of one step, ${BATCH} chats of ${fmtInt(CTX)} tokens, weights held fixed: ${rows.map((r) => `${r.key} ${fmtMs(r.floorS)}`).join('; ')}`);
  out.push(`tokens of cache that fit in what the weights leave: ${rows.map((r) => `${r.key} ${fmtInt(r.fit)}`).join('; ')}`);
  for (const r of toyRows()) out.push(`toy, ${r.groups} K/V heads for ${TOY.heads} query heads: ${r.perToken} numbers per token, output changes by ${f(r.change, 3)} of its size`);
  const l = latentToy();
  out.push(`latent toy: ${l.fullPerToken} numbers per token as K and V, ${l.latentPerToken} as the latent (${f(l.ratio, 0)}x smaller); folded-key scores and outputs agree: ${l.maxDiff < 1e-9}`);
  return out;
}

// ---- DeepSeek-V2 numbers: from its config.json and the paper's Table 1 formulas (our arithmetic) -----------------------------------
export const DSV2 = { layers: 60, heads: 128, headDim: 128, latent: 512, rope: 64 };   // num_hidden_layers, num_attention_heads, qk_nope/v_head_dim, kv_lora_rank, qk_rope_head_dim
export function dsv2() {
  const d = DSV2, mla = (d.latent + d.rope) * d.layers, mha = 2 * d.heads * d.headDim * d.layers;
  return { mla, mha, share: mla / mha, groups: mla / (2 * d.headDim * d.layers), latentIsHeads: d.latent / d.headDim, ropeIsHalf: d.rope / d.headDim };
}
// Table 9 of the paper (the authors' own runs): small and large MoE models with MHA or MLA, KV cache elements per token and four scores
export const T9 = {
  small: { mha: 110.6, mla: 15.6, pctQuoted: 14, scores: { BBH: [37.9, 39.0], MMLU: [48.7, 50.0], 'C-Eval': [51.6, 50.9], CMMLU: [52.3, 53.4] } },
  large: { mha: 860.2, mla: 34.6, pctQuoted: 4, scores: { BBH: [46.6, 50.7], MMLU: [57.5, 59.0], 'C-Eval': [57.9, 59.2], CMMLU: [60.7, 62.5] } },
};
// Table 8 of the paper: 7B dense models with MQA, GQA (8 groups) and MHA, trained the same way
export const T8 = { names: ['MQA', 'GQA', 'MHA'], scores: { BBH: [33.2, 35.6, 37.0], MMLU: [37.9, 41.2, 45.2], 'C-Eval': [30.0, 37.7, 42.9], CMMLU: [34.6, 38.4, 43.5] } };
// Shazeer's tables (WMT14 English-German, 6-layer encoder-decoder, 8 heads): dev BLEU, and TPUv2 microseconds per output token for the decoder
export const SHAZEER = { bleu: { mha: 26.7, mqa: 26.5 }, dff: { mha: 4096, mqa: 5440 }, decUs: { mha: 46, mqa: 3.8 }, beamUs: { mha: 203, mqa: 32 }, seqLen: 128 };
export const PAPER_V2 = { kvCut: 93.3, throughput: 5.76 };   // abstract, against DeepSeek 67B

export function story() {
  const rows = variantRows(), by = Object.fromEntries(rows.map((r) => [r.key, r])), tr = toyRows(), l = latentToy(), d = dsv2();
  return {
    rows, by, toy: tr, latent: l, d, cfg: CFG, ctx: CTX, batch: BATCH, groupSize: CFG.heads / CFG.kvHeads,
    mhaOverGqa: by.mha.perTok / by.gqa8.perTok, gqaOverMqa: by.gqa8.perTok / by.mqa.perTok, mhaOverMqa: by.mha.perTok / by.mqa.perTok, gqaOverMla: by.gqa8.perTok / by.mla.perTok,
    floorMhaOverGqa: by.mha.floorS / by.gqa8.floorS, floorGqaOverMqa: by.gqa8.floorS / by.mqa.floorS,
    shazeerSpeed: SHAZEER.decUs.mha / SHAZEER.decUs.mqa, shazeerBleuGap: SHAZEER.bleu.mha - SHAZEER.bleu.mqa,
    t8gap: T8.scores.MMLU[2] - T8.scores.MMLU[0], t8gapGqa: T8.scores.MMLU[2] - T8.scores.MMLU[1],
    t9: T9, t9smallShare: T9.small.mla / T9.small.mha, t9largeShare: T9.large.mla / T9.large.mha,
    t9wins: Object.values(T9.small.scores).concat(Object.values(T9.large.scores)).filter(([a, b]) => b > a).length, t9n: 8,
    kvWeights: M.weightBytes, free: by.mha.free,
  };
}

// ---- formulas and commands (strings the test lets through) -------------------------------------------------------------------------
export const FORMULA = { cache: '2 × layers × KV heads × head_dim × bytes', group: 'query heads ÷ KV heads', mla: '(d_c + d_rope) × layers × bytes' };
export const EXPR = (() => {
  const s = story(), c = CFG, b = s.by;
  return {
    mha: `2 × ${c.layers} × ${c.heads} × ${c.headDim} × ${BF16_BYTES} = ${fmtInt(b.mha.perTok)} bytes`,
    gqa: `2 × ${c.layers} × ${c.kvHeads} × ${c.headDim} × ${BF16_BYTES} = ${fmtInt(b.gqa8.perTok)} bytes`,
    mqa: `2 × ${c.layers} × 1 × ${c.headDim} × ${BF16_BYTES} = ${fmtInt(b.mqa.perTok)} bytes`,
    mla: `(${MLA_RECIPE.latentHeads} × ${c.headDim} + ${c.headDim} ÷ 2) × ${c.layers} × ${BF16_BYTES} = ${fmtInt(b.mla.perTok)} bytes`,
    group: `${c.heads} ÷ ${c.kvHeads} = ${s.groupSize}`,
    chat: `${fmtInt(CTX)} × ${fmtInt(b.gqa8.perTok)} = ${fmtInt(b.gqa8.perChat)} bytes`,
    dsMla: `(${DSV2.latent} + ${DSV2.rope}) × ${DSV2.layers} = ${fmtInt(s.d.mla)}`,
    dsMha: `2 × ${DSV2.heads} × ${DSV2.headDim} × ${DSV2.layers} = ${fmtInt(s.d.mha)}`,
  };
})();
export const CMD = { cfgKv: 'num_key_value_heads', cfgLatent: 'kv_lora_rank', repeat: 'repeat_kv(key, module.num_key_value_groups)', cfgGroups: 'num_attention_heads' };

// ---- quotes: [text, file under sources/] ----
const T = 't2-fewer-kv-heads/';
const MQ = T + 'mqa-shazeer2019-1911.02150.txt', GQ = T + 'gqa-ainslie2023-2305.13245.txt', DS = T + 'deepseek-v2-2405.04434.txt', QM = T + 'transformers-v4.51.0-modeling_qwen3.py';
export const Q = {
  mqaSlow: ['is often slow, due to the memory-bandwidth cost of repeatedly loading the large "keys" and "values" tensors.', MQ],
  mqaDef: ['We propose a variant called multi-query attention, where the keys and values are shared across all of the different attention "heads", greatly reducing the size of these tensors and hence the memory bandwidth requirements of incremental decoding.', MQ],
  mqaSame: ['Multi-query attention is identical except that the different heads share a single set of keys and values.', MQ],
  mqaMinor: ['incur only minor quality degradation from the baseline', MQ],
  mqaWiden: ['We widen the feed-forward hidden layers from 4096 to 5440 to make the total parameter-count equal to that of the baseline.', MQ],
  mqaSetup: ['we evaluate on the WMT 2014 English-German translation task. As a baseline, we use an encoder-decoder Transformer model with 6 layers', MQ],
  mqaT1: ['multi-head 8 128 4096 1.424 26.7 27.7 / 28.4 multi-query 8 128 5440 1.439 26.5 27.5 / 28.5', MQ],
  mqaT2cap: ['Table 2: Amortized training and inference costs for WMT14 EN-DE Translation Task with sequence length 128. Values listed are in TPUv2-microseconds per output token.', MQ],
  mqaT2: ['multi-head 13.2 1.7 + 46 2.0 + 203 multi-query 13.0 1.5 + 3.8 1.6 + 32', MQ],
  gqaAbs: ['We show that uptrained GQA achieves quality close to multi-head attention with comparable speed to MQA .', GQ],
  gqaDeg: ['multi-query attention ( MQA ) can lead to quality degradation and training instability', GQ],
  gqaDef: ['Grouped-query attention divides query heads into G groups , each of which shares a single key head and value head.', GQ],
  gqaEnds: ['GQA - 1 , with a single group and therefore single key and value head, is equivalent to MQA , while GQA - h , with groups equal to number of heads, is equivalent to MHA .', GQ],
  gqaMid: ['An intermediate number of groups leads to an interpolated model that is higher quality than MQA but faster than MHA', GQ],
  gqaFactor: ['reducing the size of the key-value cache and therefore amount of data that needs to be loaded by a factor of H', GQ],
  gqaMean: ['The projection matrices for key and value heads are mean pooled into single projection matrices, which we find works better than selecting a single key and value head or randomly initializing new key and value heads from scratch.', GQ],
  gqaAfter: ['GQA already achieves reasonable performance after conversion while MQA requires uptraining to be useful.', GQ],
  gqaUp: ['Both MQA and GQA gain from 5% uptraining with diminishing returns from 10%.', GQ],
  gqaGroups: ['Going from 1 ( MQA ) to 8 groups adds modest inference overhead, with increasing cost to adding more groups.', GQ],
  gqaBig: ['larger models generally scale the number of heads, such that multi-query attention represents a more aggressive cut in both memory bandwidth and capacity.', GQ],
  dsAbs: ['MLA guarantees efficient inference through significantly compressing the Key-Value (KV) cache into a latent vector', DS],
  dsNumbers: ['Compared with DeepSeek 67B, DeepSeek-V2 achieves significantly stronger performance, and meanwhile saves 42.5% of training costs, reduces the KV cache by 93.3%, and boosts the maximum generation throughput to 5.76 times.', DS],
  dsCore: ['The core of MLA is the low-rank joint compression for keys and values to reduce KV cache', DS],
  dsNoKeys: ['we even do not need to compute keys and values out for attention.', DS],
  dsRope: ['RoPE is incompatible with low-rank KV compression.', DS],
  dsRecompute: ['we must recompute the keys for all the prefix tokens during inference, which will significantly hinder the inference efficiency.', DS],
  dsDecoupled: ['we propose the decoupled RoPE strategy that uses additional multi-head queries', DS],
  dsTotal: ['DeepSeek-V2 requires a total KV cache containing', DS],
  dsGroups: ['MLA requires only a small amount of KV cache, equal to GQA with only 2.25 groups, but can achieve stronger performance than MHA.', DS],
  dsT8same: ['All of these three models are trained on 1.33T tokens, and share the same architecture except for the attention mechanisms.', DS],
  dsT8: ['BBH (EM) 3-shot 33.2 35.6 37.0 MMLU (Acc.) 5-shot 37.9 41.2 45.2 C-Eval (Acc.) 5-shot 30.0 37.7 42.9 CMMLU (Acc.) 5-shot 34.6 38.4 43.5', DS],
  dsT8says: ['MHA demonstrates significant advantages over GQA and MQA on these benchmarks.', DS],
  dsT9kv: ['KV Cache per Token (# Element) - 110.6K 15.6K 860.2K 34.6K', DS],
  dsT9: ['BBH (EM) 3-shot 37.9 39.0 46.6 50.7 MMLU (Acc.) 5-shot 48.7 50.0 57.5 59.0 C-Eval (Acc.) 5-shot 51.6 50.9 57.9 59.2 CMMLU (Acc.) 5-shot 52.3 53.4 60.7 62.5', DS],
  dsT9says: ['MLA requires a significantly smaller amount of KV cache (14% for small MoE models and 4% for large MoE models) than MHA.', DS],
  dsT9same: ['two small MoE models and two large MoE models respectively share the same architecture except for the attention mechanisms.', DS],
  qwenGroups: ['self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads', QM],
  qwenRepeat: ['key_states = repeat_kv(key, module.num_key_value_groups)', QM],
  qwenExpand: ['hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)', QM],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  mqa: { label: 'Shazeer, Fast Transformer Decoding: One Write-Head is All You Need (arXiv 1911.02150), Tables 1 and 2', url: 'https://arxiv.org/abs/1911.02150' },
  gqa: { label: 'Ainslie et al., GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (arXiv 2305.13245, v3)', url: 'https://arxiv.org/abs/2305.13245' },
  dsv2: { label: 'DeepSeek-AI, DeepSeek-V2 (arXiv 2405.04434, v5): section 2.1 (MLA), Table 1, appendix D (Tables 8 and 9)', url: 'https://arxiv.org/abs/2405.04434' },
  dsv2Config: { label: 'DeepSeek-V2 config.json on Hugging Face (kv_lora_rank, qk_rope_head_dim, heads, layers)', url: 'https://huggingface.co/deepseek-ai/DeepSeek-V2/blob/main/config.json' },
  qwenCode: { label: 'Hugging Face Transformers v4.51.0, modeling_qwen3.py: repeat_kv and num_key_value_groups', url: 'https://github.com/huggingface/transformers/blob/v4.51.0/src/transformers/models/qwen3/modeling_qwen3.py' },
  qwen3Config: SC.qwen3Config, h100Smi: SC.h100Smi,
};

export const WORK = {
  lead: 'Use this when you read a model card, size a cache or choose an architecture for a model you will serve.',
  rows: [
    { want: 'Find out how many K and V heads a model keeps.', do: 'Open its config.json and read `num_key_value_heads` next to `num_attention_heads`. Equal means multi-head, one means multi-query, anything between is grouped.', check: 'Divide the two numbers: that is how many query heads share each K and V head.' },
    { want: 'Find out whether a model compresses its cache with MLA.', do: 'Look for `kv_lora_rank` and `qk_rope_head_dim` in the config. A model without them stores full K and V for its KV heads.', check: 'Its cache per token is the latent size plus the rotary size, times the layers, times the bytes of the cache type.' },
    { want: 'Size the cache for a chat.', do: 'Use two, times layers, times KV heads, times head size, times bytes, times tokens. Do not use the attention head count for this.', check: 'Run the lesson code on your own config values and compare with the cache size your engine reports at start-up.' },
    { want: 'Judge a claim such as "the cache is much smaller".', do: 'Ask what it is compared with: same heads in a plain multi-head model, or another model. Ask who ran the quality test and at what scale.', check: 'The same row of a table should name both models and the benchmark.' },
  ],
};

export const DEEPER = [
  { title: 'Fast Transformer Decoding: One Write-Head is All You Need', url: SOURCES.mqa.url, why: 'The original multi-query paper: why decoding is limited by reading keys and values, and the first quality and speed tables.' },
  { title: 'GQA: Training Generalized Multi-Query Transformer Models', url: SOURCES.gqa.url, why: 'How groups interpolate between multi-head and multi-query, and how to convert an existing checkpoint with a little extra training.' },
  { title: 'The DeepSeek technical report that introduces MLA', url: SOURCES.dsv2.url, why: 'The attention section explains the latent cache, the decoupled rotary part and the cache comparison table; the appendix has the ablations.' },
  { title: 'The Hugging Face Transformers code for Qwen3-8B', url: SOURCES.qwenCode.url, why: 'The few lines that let a smaller set of K and V heads serve many query heads.' },
];

export function quiz() {
  const s = story(), b = s.by, c = CFG;
  return [
    { q: 'Qwen3-8B has many query heads but fewer K and V heads. Which number sets the size of its cache?',
      a: `The K and V head count, not the query head count: ${EXPR.gqa}. With a K and V head for every query head it would be ${fmtInt(b.mha.perTok)} bytes, ${times(s.mhaOverGqa, 0)} more (our arithmetic).` },
    { q: 'What is the difference between MQA and GQA?',
      a: `MQA gives all query heads one shared K and V head. GQA splits the query heads into groups and gives each group its own pair. One group is MQA; as many groups as query heads is plain multi-head attention. Qwen3-8B has ${EXPR.group} query heads per group.` },
    { q: 'Why does a smaller cache make a decode step faster?',
      a: `Every step reads the whole cache of every running chat from memory. In our floor model, ${s.batch} chats of ${fmtInt(CTX)} tokens read ${fmtGB(s.batch * CTX * b.gqa8.perTok)} of cache at the real setting against ${fmtGB(s.batch * CTX * b.mha.perTok)} at the multi-head setting, so the floor of one step goes from ${fmtMs(b.mha.floorS)} to ${fmtMs(b.gqa8.floorS)} (weights held fixed).` },
    { q: 'What does MLA cache, and why can it not simply apply the rotary position code to its keys?',
      a: `It caches one small latent vector per token and layer, plus a short rotary part, and rebuilds keys and values from the latent. The rotary code depends on position and would sit between the query matrix and the key rebuild matrix, so the rebuild could not be folded into the query. The paper's fix is a separate rotary key that is cached too.` },
    { q: 'Are the quality numbers in this lesson independent tests?',
      a: `No. They come from the papers' own runs at their own sizes: Shazeer's translation models, the GQA authors' T5 models, and DeepSeek's dense and mixture-of-experts models. In DeepSeek's Table 8 multi-head beats grouped and multi-query on every row; in its Table 9 the latent design is ahead in ${s.t9wins} of ${s.t9n} score pairs. No run here used a GPU.` },
  ];
}
