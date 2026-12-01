// Lesson 2.23, "Capstone: shape a small LLM": the single source of truth for every fact and number.
// Facts: saved files under sources/t2-capstone-shape-small/ (README.txt there says how each was made), sources/Qwen_Qwen3-0.6B-* and sources/Qwen_Qwen3-8B-*.
// tests/check-t2-capstone-shape-small.mjs finds every quote below, word for word, in its saved file and recomputes the design in Python.
// The design (budget, head size, KV heads, MLP width, limits) is OUR choice; the formulas and the two real models' numbers are from the sources.
import { fmtInt, KV_DTYPES, GPUS, SOURCES as SC } from '../chunking/math.js';
import { blockParts, CFG as CFG8, SOURCES as S25 } from '../t2-transformer-block/math.js';
import { DRAFT, M } from '../specdec/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
export const BF16 = KV_DTYPES.bf16.bytes;                    // 2 bytes per BF16 number
export const G = GPUS['h100-sxm'];

// ---- the two real models we measure the formulas against (every number is in each model's config.json) ------------------------
export const REF = { H: 1024, FF: 3072, nQ: 16, nKV: 8, hd: 128, L: 28, V: 151936, tied: true };    // Qwen3-0.6B
export const REF8 = { ...CFG8, tied: false };                                                         // Qwen3-8B
export const HUB_COUNT = DRAFT.apiParams;                                                             // Hub API count for Qwen3-0.6B (sources/Qwen_Qwen3-0.6B-api-blobs.json)

// ---- the formulas (lesson 2.5's block count, lesson 2.13's cache count) ---------------------------------------------------
export const kvPerToken = (c, bytes = BF16) => 2 * c.L * c.nKV * c.hd * bytes;       // K and V, every block
export function count(c) {
  const b = blockParts(c), blocks = c.L * b.total, table = c.V * c.H, tables = (c.tied ? 1 : 2) * table, total = blocks + tables + c.H;
  return { b, blocks, table, tables, total, tableShare: tables / total, kv: kvPerToken(c) };
}
// The weights as a checkpoint lists them: name, size. The sum is the parameter count (the Python cell does the same).
export function tensors(c) {
  const out = [['model.embed_tokens.weight', c.V * c.H]];
  for (let i = 0; i < c.L; i++) {
    const p = `model.layers.${i}.`;
    out.push([p + 'input_layernorm.weight', c.H], [p + 'post_attention_layernorm.weight', c.H],
      [p + 'self_attn.q_proj.weight', c.nQ * c.hd * c.H], [p + 'self_attn.k_proj.weight', c.nKV * c.hd * c.H], [p + 'self_attn.v_proj.weight', c.nKV * c.hd * c.H],
      [p + 'self_attn.o_proj.weight', c.H * c.nQ * c.hd], [p + 'self_attn.q_norm.weight', c.hd], [p + 'self_attn.k_norm.weight', c.hd],
      [p + 'mlp.gate_proj.weight', c.FF * c.H], [p + 'mlp.up_proj.weight', c.FF * c.H], [p + 'mlp.down_proj.weight', c.H * c.FF]);
  }
  out.push(['model.norm.weight', c.H]);
  if (!c.tied) out.push(['lm_head.weight', c.V * c.H]);
  return out;
}
export const listed = (c) => { const t = tensors(c); return { n: t.length, sum: t.reduce((a, [, k]) => a + k, 0) }; };

// ---- our design rules (OUR choices, not facts about any lab's models) ----------------------------------------------------------
export const RULES = { budget: 110e6, tol: 0.05, hd: 64, nKV: 4, ffMult: 3, tied: true, maxTable: 0.25, minL: 12, chat: 4096 };
export const WIDTHS = [512, 768, 1024];
export const VOCABS = [32768, 65536, REF.V];
export const shapeOf = (H, V, L, o = {}) => ({ H, FF: RULES.ffMult * H, nQ: H / RULES.hd, nKV: o.nKV ?? RULES.nKV, hd: RULES.hd, L, V, tied: RULES.tied });
// For one width and vocabulary, the number of blocks that lands closest to the budget (the smaller on a tie).
export function nearest(H, V) {
  let best = null;
  for (let L = 1; L <= 64; L++) { const t = count(shapeOf(H, V, L)).total, d = Math.abs(t - RULES.budget); if (!best || d < best.d) best = { L, d }; }
  return best.L;
}
export function grid() {
  const rows = [];
  for (const H of WIDTHS) for (const V of VOCABS) {
    const L = nearest(H, V), c = shapeOf(H, V, L), n = count(c);
    const inBudget = Math.abs(n.total - RULES.budget) <= RULES.tol * RULES.budget, smallTable = n.tableShare <= RULES.maxTable, deepEnough = L >= RULES.minL;
    rows.push({ H, V, L, nQ: c.nQ, total: n.total, tableShare: n.tableShare, kv: n.kv, inBudget, smallTable, deepEnough, ok: inBudget && smallTable && deepEnough });
  }
  return rows;
}
export function pick(rows = grid()) { return rows.filter((r) => r.ok).reduce((a, r) => (!a || r.kv < a.kv ? r : a), null); }

// ---- the story ------------------------------------------------------------------------------------------------------------------
export const KV_VARIANTS = [12, 4, 2, 1];                      // KV heads for the pick: one per query head (MHA), ours, fewer, one
export function story() {
  const ref = count(REF), ref8 = count(REF8), rows = grid(), p = pick(rows), c = shapeOf(p.H, p.V, p.L), n = count(c);
  const l06 = listed(REF), l8 = listed(REF8), lp = listed(c);
  const chatBytes = n.kv * RULES.chat, refChatBytes = ref.kv * RULES.chat;
  const weightBytes = n.total * BF16, refWeightBytes = HUB_COUNT * BF16;
  const fit = Math.floor((G.bytes - weightBytes) / chatBytes), refFit = Math.floor((G.bytes - refWeightBytes) / refChatBytes);
  const variants = KV_VARIANTS.map((k) => { const v = shapeOf(p.H, p.V, p.L, { nKV: k }), a = count(v); return { nKV: k, total: a.total, kv: a.kv, kvVsMha: a.kv / count(shapeOf(p.H, p.V, p.L, { nKV: p.nQ })).kv, group: p.nQ / k }; });
  const T = 5, elems = (() => { let e = 0; for (let t = 0; t < T; t++) for (let l = 0; l < c.L; l++) e += 2 * c.nKV * c.hd; return e; })();
  return {
    group06: REF.nQ / REF.nKV, qWidth06: REF.nQ * REF.hd,
    ref, ref8, rows, p, c, n, l06, l8, lp, hubExtra: HUB_COUNT - ref.total, refStored: ref.total + ref.table,
    kv8: ref8.kv, kv8Check: M.layers * 2 * M.kvHeads * M.headDim * BF16,
    refTableShare: ref.tableShare, ref8TableShare: ref8.tableShare,
    chatBytes, refChatBytes, weightBytes, refWeightBytes, fit, refFit, kvVsRef: ref.kv / n.kv, paramsVsRef: ref.total / n.total,
    variants, group: c.nQ / c.nKV, blockBytes: n.b.total * BF16, blocksShare: n.blocks / n.total,
    cache: { T, elems, bytes: elems * BF16, perToken: (elems * BF16) / T },
    okCount: rows.filter((r) => r.ok).length, offBudget: rows.filter((r) => !r.inBudget).length,
    budgetGap: (n.total - RULES.budget) / RULES.budget,
    shallowKvSaving: 1 - rows.find((r) => r.H === 1024 && r.V === VOCABS[0]).kv / p.kv,
  };
}

// ---- formatting -----------------------------------------------------------------------------------------------------------------
export const fmtM = (x) => `${(x / 1e6).toFixed(1)} M`;
export const fmtB = (x) => `${(x / 1e9).toFixed(2)} B`;
export const fmtKB = (x) => `${(x / 1e3).toFixed(1)} KB`;
export const fmtMB = (x) => `${(x / 1e6).toFixed(1)} MB`;
export const fmtGB = (x) => `${(x / 1e9).toFixed(2)} GB`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const bytes = (x) => `${fmtInt(x)} bytes`;

export const FORMULA = {
  params: 'blocks × (attention + MLP + norms) + embedding table(s) + one last norm',
  kv: '2 (K and V) × blocks × KV heads × head size × bytes per number',
  shape: 'width = query heads × head size; MLP width = a fixed multiple of the width',
  tied: 'one table instead of two when the output layer reuses the embedding',
};
export const EXPR = {
  kvRef: `2 × ${REF.L} × ${REF.nKV} × ${REF.hd} × ${BF16} = ${fmtInt(kvPerToken(REF))}`,
  kv8: `2 × ${REF8.L} × ${REF8.nKV} × ${REF8.hd} × ${BF16} = ${fmtInt(kvPerToken(REF8))}`,
  table: `${fmtInt(REF.V)} × ${fmtInt(REF.H)} = ${fmtInt(REF.V * REF.H)}`,
  refAll: `${REF.L} × ${fmtInt(blockParts(REF).total)} + ${fmtInt(REF.V * REF.H)} + ${fmtInt(REF.H)} = ${fmtInt(count(REF).total)}`,
};
export const CMD = {
  keys: '`hidden_size`, `intermediate_size`, `num_attention_heads`, `num_key_value_heads`, `head_dim`, `num_hidden_layers`, `vocab_size`, `tie_word_embeddings`',
};

// ---- quotes: [text, file under sources/] ----
const D = 't2-capstone-shape-small/';
const QR = D + 'arxiv-2505.09388.txt', GQ = D + 'gqa-ainslie2023-2305.13245.txt', PW = D + 'arxiv-1608.05859.txt', HFC = D + 'transformers-v4.51.0-modeling_qwen3.py';
export const Q = {
  qwenSmall: ['Tie Embedding Context Length Qwen3-0.6B 28 16 / 8 Yes 32K', QR],
  qwenBig: ['Qwen3-8B 36 32 / 8 No 128K', QR],
  tieSize: ['weight tying can reduce the size of neural translation models to less than half of their original size without harming their performance.', PW],
  gqaDef: ['Grouped-query attention divides query heads into G groups , each of which shares a single key head and value head.', GQ],
  gqaFactor: ['reducing the size of the key-value cache and therefore amount of data that needs to be loaded by a factor of H', GQ],
  gqaMid: ['An intermediate number of groups leads to an interpolated model that is higher quality than MQA but faster than MHA', GQ],
  codeKV: ['config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias', HFC],
  codeGroups: ['self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads', HFC],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  qwen3Config06: { label: 'Qwen3-0.6B config.json (the layer, head, width and vocabulary numbers)', url: 'https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json' },
  qwen3Hub06: { label: 'Hugging Face Hub: Qwen/Qwen3-0.6B (the page behind the parameter count)', url: 'https://huggingface.co/Qwen/Qwen3-0.6B' },
  qwen3Config: SC.qwen3Config,
  qwen3Report: S25.qwen3Report,
  hfCode: S25.hfCode,
  gqa: { label: 'Ainslie et al., GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (arXiv 2305.13245)', url: 'https://arxiv.org/abs/2305.13245' },
  tying: { label: 'Press and Wolf, Using the Output Embedding to Improve Language Models (arXiv 1608.05859)', url: 'https://arxiv.org/abs/1608.05859' },
  h100Smi: SC.h100Smi,
};

export const WORK = {
  lead: 'Use this when you plan a model before training it, or when you compare a published small model with one you could build.',
  rows: [
    { want: 'Set a size budget and see what fits.', do: 'Pick the width, the head size and the vocabulary, then find the number of blocks that lands closest to the budget. Print the share of the budget the embedding table takes.', check: 'If the table takes a large share of the budget, a smaller vocabulary or a wider, deeper body is the first thing to try.' },
    { want: 'Compare the memory a chat needs.', do: 'Compute the cache bytes per token from blocks, KV heads and head size, then multiply by the longest context you plan to serve.', check: 'Divide the free GPU memory (after the weights) by that number to see how many chats fit, and leave room for the engine\'s own working memory.' },
    { want: 'Check your count against a real file.', do: 'List every weight tensor the way a checkpoint names them and add their sizes. Compare with the count in the model\'s own page or index.', check: 'A mismatch of one table usually means a tied or untied output layer was counted the other way.' },
    { want: 'Decide how many KV heads to keep.', do: 'Compute parameters and cache bytes for every number of KV heads that divides the number of query heads.', check: 'The cache shrinks in proportion to the heads; whether quality holds is a training question this lesson does not answer.' },
  ],
};

export const DEEPER = [
  { title: 'Qwen3 Technical Report', url: SOURCES.qwen3Report.url, why: 'One table of layers, heads and tied embeddings for every size in the family, to compare with your own design.' },
  { title: 'GQA paper', url: SOURCES.gqa.url, why: 'What sharing key and value heads does to the cache, and the tests of how much quality it costs.' },
  { title: 'Using the Output Embedding to Improve Language Models', url: SOURCES.tying.url, why: 'The paper that tied the two vocabulary tables, with its tests on small models.' },
  { title: 'Hugging Face Transformers, Qwen3 layer code', url: SOURCES.hfCode.url, why: 'The attention class shows how the head counts become matrix sizes and cache shapes.' },
];

export function quiz() {
  const s = story(), p = s.p, n = s.n;
  return [
    { q: 'What five numbers fix the shape of a model like Qwen3?',
      a: `Width, number of blocks, query heads (with the head size), KV heads and vocabulary size. For Qwen3-0.6B: ${fmtInt(REF.H)}, ${REF.L}, ${REF.nQ} of ${REF.hd}, ${REF.nKV} and ${fmtInt(REF.V)}. The MLP width is a multiple of the width, here ${times(REF.FF / REF.H, 0)}.` },
    { q: 'How do you count the parameters of Qwen3-0.6B, and what does the Hub add?',
      a: `${EXPR.refAll}. The Hub lists ${fmtInt(HUB_COUNT)}, which is ${fmtInt(s.hubExtra)} more: exactly one embedding table (${EXPR.table}). Our reading: the file stores the output layer again although the config ties it.` },
    { q: 'Why does the vocabulary matter so much for a small model?',
      a: `The table is ${fmtInt(REF.V)} rows of ${fmtInt(REF.H)}: ${pct(s.refTableShare, 0)} of Qwen3-0.6B, but only ${pct(s.ref8TableShare, 0)} of Qwen3-8B (two tables). In our grid the biggest vocabulary takes ${pct(s.rows[2].tableShare, 0)} of the budget at the smallest width.` },
    { q: `How many bytes of cache does one token cost in our design, and in Qwen3-0.6B?`,
      a: `${FORMULA.kv}. Ours: 2 × ${p.L} × ${RULES.nKV} × ${RULES.hd} × ${BF16} = ${fmtInt(n.kv)} bytes. Qwen3-0.6B: ${EXPR.kvRef} bytes, ${times(s.kvVsRef, 1)} more. Our arithmetic.` },
    { q: 'Why did the grid pick this shape, and what does that tell you about the picking?',
      a: `${s.okCount} of the ${s.rows.length} shapes passed our three limits (near the budget, small table, enough blocks) and this one had the smaller cache. The limits are ours: change them and a different shape wins. The grid ranks shapes by size and cache only; it says nothing about quality, which only training can show.` },
  ];
}
