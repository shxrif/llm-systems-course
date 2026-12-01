// Lesson 2.7, "Packing and document masking": the single source of truth for every fact and number.
// Facts: saved files under sources/t2-packing-document-masking/ (README.txt there says how each was saved).
// tests/check-t2-packing-document-masking.mjs finds every quote below, word for word, in its saved file.
import { fmtInt, SOURCES as SC } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
export const TRL = 'v1.19.0', TF = 'v5.24.1';

// ---- our model: Qwen3-8B's config says how long one row may be at most (max_position_embeddings) ------------------------------
export const QW = { maxPos: 40960 };

// ---- the toy corpus: seeded, ours, not a real dataset (document lengths are uniform, real ones are not) ----------------------
export const RNG = { mul: 48271, mod: 2147483647 };    // Park-Miller, the same in the Python cell
export const TOY = { seed: 7, docs: 400, maxLen: 3000, row: 2048, batch: 8 };
export function lengths(n = TOY.docs, seed = TOY.seed, maxLen = TOY.maxLen) {
  let x = seed; const out = [];
  for (let i = 0; i < n; i++) { x = (x * RNG.mul) % RNG.mod; out.push(1 + (x % maxLen)); }
  return out;
}
// The five documents of Figure 1 in Ding et al., and their row length.
export const FIG = { lens: [14, 7, 5, 2, 3], row: 8 };

// ---- the four ways to fill rows. A row is a list of segments [docId, length] ------------------------------------------------------
const cap = (x, L) => Math.min(x, L);
export function wrapped(lens, L) {          // concatenate everything, cut into rows of L
  const rows = []; let cur = [], room = L;
  lens.forEach((len, d) => {
    let left = len;
    while (left > 0) {
      const take = Math.min(left, room);
      cur.push([d, take]); left -= take; room -= take;
      if (room === 0) { rows.push(cur); cur = []; room = L; }
    }
  });
  if (cur.length) rows.push(cur);
  return rows;
}
export function bestFit(chunks, L) {         // best-fit decreasing: longest first, into the row with the least room that still fits
  const order = chunks.map((c, i) => [c, i]).sort((a, b) => b[0][1] - a[0][1] || a[1] - b[1]);
  const rows = [], room = [];
  for (const [c] of order) {
    let best = -1;
    for (let r = 0; r < rows.length; r++) if (room[r] >= c[1] && (best < 0 || room[r] < room[best])) best = r;
    if (best < 0) { rows.push([]); room.push(L); best = rows.length - 1; }
    rows[best].push(c); room[best] -= c[1];
  }
  return rows;
}
export const bfd = (lens, L) => bestFit(lens.map((len, d) => [d, cap(len, L)]), L);          // too-long documents lose their overflow
export function bfdSplit(lens, L) {                                                          // too-long documents are cut into chunks first
  const chunks = [];
  lens.forEach((len, d) => { for (let left = len; left > 0; left -= L) chunks.push([d, Math.min(left, L)]); });
  return bestFit(chunks, L);
}
// Padding to the longest in a batch of `batch` documents (long ones cut to L). One document per row.
export function padded(lens, L, batch) {
  const rows = [];
  for (let i = 0; i < lens.length; i += batch) {
    const group = lens.slice(i, i + batch).map((x, k) => [i + k, cap(x, L)]);
    const width = Math.max(...group.map((g) => g[1]));
    group.forEach((g) => rows.push({ segs: [g], width }));
  }
  return rows;
}

// What a layout costs and what it leaves wrong.
export function measure(rows, lens, L, widthOf = () => L) {
  let slots = 0, real = 0, mixed = 0, foreign = 0, masked = 0, full = 0;
  const pieces = new Map();
  rows.forEach((row, r) => {
    const segs = row.segs || row, w = row.segs ? row.width : widthOf(r);
    slots += w;
    const n = segs.reduce((a, s) => a + s[1], 0);
    real += n; if (segs.length > 1) mixed++;
    foreign += n - segs[0][1];
    masked += segs.reduce((a, s) => a + (s[1] * (s[1] + 1)) / 2, 0);
    full += (n * (n + 1)) / 2;
    segs.forEach(([d, len]) => pieces.set(d, (pieces.get(d) || 0) + 1));
  });
  const kept = real, total = lens.reduce((a, x) => a + x, 0), got = new Map();
  rows.forEach((row) => (row.segs || row).forEach(([d, len]) => got.set(d, (got.get(d) || 0) + len)));
  let cut = 0; lens.forEach((len, d) => { if (pieces.get(d) > 1 || got.get(d) < len) cut++; });
  return { rows: rows.length, slots, padTokens: slots - kept, real: kept, lost: total - kept, pad: 1 - kept / slots, mixed, cut, foreign: foreign / kept, masked, full, saved: 1 - masked / full };
}

// The tiny row used to show the mask: two documents of 5 and 3 tokens in a row of 8 (Figure 1's best-fit row [5, 3]).
export const DEMO = { segs: [5, 3] };
export function demoRow() {
  const pos = [], label = [], seq = [];
  DEMO.segs.forEach((n, d) => { for (let i = 0; i < n; i++) { pos.push(i); label.push(i === 0 ? SEP : i); seq.push(d); } });
  let cu = [0]; pos.forEach((p, i) => { if (p === Math.min(...pos) && i > 0) cu.push(i); }); cu.push(pos.length);   // like prepare_fa_kwargs_from_position_ids
  const glyph = (masked) => seq.map((si, i) => seq.map((sj, j) => (j <= i && (!masked || sj === si) ? '■' : '·')).join(' '));
  return { n: pos.length, pos, seq, cu, sep: SEP, ignored: pos.filter((p) => p === 0).length, firstLabels: seq.map((s, i) => pos[i] === 0 ? SEP : null).filter((x) => x !== null), masked: glyph(true), open: glyph(false) };
}
export const SEP = -100;                     // the collator's default separator_id

let memo = null;
export function story() {
  if (memo) return memo;
  const lens = lengths(), L = TOY.row, total = lens.reduce((a, x) => a + x, 0);
  const pad = measure(padded(lens, L, TOY.batch), lens, L);
  const wrap = measure(wrapped(lens, L), lens, L, (r) => L);
  const bf = measure(bfd(lens, L), lens, L);
  const sp = measure(bfdSplit(lens, L), lens, L);
  const figWrap = measure(wrapped(FIG.lens, FIG.row), FIG.lens, FIG.row), figSplit = measure(bfdSplit(FIG.lens, FIG.row), FIG.lens, FIG.row);
  const figRows = bfdSplit(FIG.lens, FIG.row).map((row) => row.map((s) => s[1]));
  return (memo = {
    docs: TOY.docs, total, mean: total / TOY.docs, tooLong: lens.filter((x) => x > L).length, maxLen: Math.max(...lens), minLen: Math.min(...lens),
    pad, wrap, bf, sp, figWrap, figSplit, figRows, demo: demoRow(),
    rowsSaved: 1 - sp.rows / pad.rows,
    fitsQwen: L <= QW.maxPos,
    table10: TABLE10, ctxGainMask: TABLE10[1].ctx - TABLE10[0].ctx, ctxGainPack: TABLE10[2].ctx - TABLE10[0].ctx,
    pplGain: TABLE10[0].ppl - TABLE10[1].ppl,
  });
}

// Ding et al., Table 10: a 2k-length model, perplexity (PPL) and the context-following score (CTX), three ways to build rows.
export const TABLE10 = [
  { name: 'concatenate, no mask', ppl: 9.64, ctx: 40.60, sum: 12.16 },
  { name: 'concatenate, mask', ppl: 9.53, ctx: 42.41, sum: 11.79 },
  { name: 'best-fit pack, mask', ppl: 9.53, ctx: 46.30, sum: 13.14 },
];

// ---- formatting ---------------------------------------------------------------------------------------------------------------
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const f2 = (x) => x.toFixed(2);
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const CMD = {
  pack: 'SFTConfig(packing=True, packing_strategy="bfd", max_length=...)',
  padFree: 'SFTConfig(padding_free=True)',
  flat: 'DataCollatorWithFlattening',
  kwargs: 'return_flash_attn_kwargs=True',
  sep: `separator_id = ${SEP}`,
  cu: 'cu_seq_lens_q',
};
export const FORMULA = { pairs: 'tokens × (tokens + 1) ÷ 2', pad: '1 − real tokens ÷ slots' };
export const EXPR = {
  fig: FIG.lens.join(', '),
  row: `${fmtInt(TOY.row)} tokens`,
  demo: DEMO.segs.join(' + '),
};

// ---- quotes: [text, file under sources/] ----
const D = 't2-packing-document-masking/';
const KR = D + 'arxiv-2107.02027.txt', DG = D + 'arxiv-2404.10830.txt', LL = D + 'arxiv-2407.21783.txt';
const TS = D + 'trl-sft_trainer.md', TM = D + 'trl-reducing_memory_usage.md', TC = D + 'tf-data_collator.py', TA = D + 'tf-modeling_flash_attention_utils.py';
export const Q = {
  krellPad: ['up to 50% of all tokens can be padding.', KR],
  krellClean: ['separator tokens are not required, and cross-contamination can be avoided with little overhead.', KR],
  trlPack: ['multiple examples are packed in the same input sequence to increase training efficiency', TS],
  trlBfd: ['which groups sequences efficiently while minimizing padding', TM],
  trlWrapped: ['This minimizes padding but may mix unrelated examples.', TM],
  trlPadFree: ['a batch is first sampled and then flattened into a single sequence, avoiding padding', TM],
  trlIntact: ['padding-free batching ensures that all sequences remain complete and intact', TM],
  trlSplit: ['long sequences are split into chunks ≤ `max_length` before packing', TM],
  dingConcat: ['it inevitably breaks many documents into incomplete pieces', DG],
  dingLens: ['There are five documents of lengths 14, 7, 5, 2, 3, respectively.', DG],
  dingMax: ['We set max sequence length to 8 tokens in this example.', DG],
  dingCat3: ['Bottom-right: The concatenation approach. 3 out of the 5 documents are truncated.', DG],
  dingBfd1: ['In total, only one document was truncated and this is necessary to meet the max sequence length requirement.', DG],
  dingStd: ['we follow the standard practice to allow attention to cross document boundaries when using concatenation', DG],
  dingNoPos: ['we do not adjust position ids from model input', DG],
  dingFa: ['We find the implementation of document-wise block attention in FlashAttention2 does not yield perceivable overhead compared with the standard full-sequence attention.', DG],
  dingTable: ['Concat ✗ 9.64 46.71% 49.26% 40.60% 12.16 64.38% Concat ✓ 9.53 47.92% 50.35% 42.41% 11.79 64.77% Pack ✓ 9.53 48.92% 52.31% 46.30% 13.14 64.84%', DG],
  dingNote: ['Best-fit Packing is critical for achieving optimal performance in downstream tasks.', DG],
  dingSetup: ['we pre-train a 2k NL model with concatenation and cross-document attention mask enabled', DG],
  llamaMask: ['We use an attention mask that prevents self-attention between different documents within the same sequence.', LL],
  llamaLimited: ['We find that this change had limited impact during in standard pre-training, but find it to be important in continued pre-training on very long sequences.', LL],
  collFlat: ['concatenates the entire mini batch into single long sequence of shape [1, total_tokens]', TC],
  collWarn: ['Make sure your attention computation is able to handle it!', TC],
  collLabel: ['batch["labels"] += [separator_id] + labels[1:]', TC],
  collPos: ['batch["position_ids"] += [self.position_ids_start + i for i in range(len(input_ids))]', TC],
  faRestart: ['Packed sequences all restart from the same first position id, but it is not always 0', TA],
  faCu: ['indices_q = (position_ids == position_ids.min()).nonzero().view(-1)', TA],
  faWhy: ['We will use `flash_varlen_fn` to prevent cross-example attention and also allow padding free approach under two cases:', TA],
};
export const say = (k) => Q[k][0];

const GT = `https://github.com/huggingface/trl/blob/${TRL}/docs/source/`, GF = `https://github.com/huggingface/transformers/blob/${TF}/src/transformers/`;
export const SOURCES = {
  trlMemory: { label: `TRL ${TRL} docs: reducing memory usage (truncation, packing, padding-free)`, url: GT + 'reducing_memory_usage.md' },
  trlSft: { label: `TRL ${TRL} docs: SFT trainer (packing)`, url: GT + 'sft_trainer.md' },
  collator: { label: `Transformers ${TF}: data_collator.py (DataCollatorWithFlattening)`, url: GF + 'data/data_collator.py' },
  flashUtils: { label: `Transformers ${TF}: modeling_flash_attention_utils.py (packed sequences from position_ids)`, url: GF + 'modeling_flash_attention_utils.py' },
  ding: { label: 'Ding et al., Fewer Truncations Improve Language Modeling (arXiv 2404.10830)', url: 'https://arxiv.org/abs/2404.10830' },
  krell: { label: 'Krell et al., Efficient Sequence Packing without Cross-contamination (arXiv 2107.02027)', url: 'https://arxiv.org/abs/2107.02027' },
  llama3: { label: 'Llama Team, The Llama 3 Herd of Models (arXiv 2407.21783)', url: 'https://arxiv.org/abs/2407.21783' },
  qwen3Config: SC.qwen3Config,
};

export const WORK = {
  lead: 'Use this when you fine-tune or pre-train a model and many of your examples are much shorter than the row length.',
  rows: [
    { want: 'Stop paying for padding.', do: 'Measure the padding share of your own data first: the share of slots that hold no real token. If it is large, turn on packing, or padding-free batching if you want every example kept whole.', check: 'Print real tokens divided by slots for a few batches before and after.' },
    { want: 'Pack without throwing text away.', do: 'Pick a packing strategy that cuts long documents into chunks before packing (`bfd_split` in TRL) when long examples matter. The default best-fit strategy drops the overflow of a document that is longer than the row.', check: 'Count tokens in the dataset and tokens in the packed rows; they should match unless you chose to drop some.' },
    { want: 'Keep documents from seeing each other.', do: 'Pass `position_ids` that restart for every document, or the cumulative-length arguments of the attention kernel, and use an attention implementation that reads them (a FlashAttention variant).', check: 'Test it: change one document in a row and check that the loss on the other documents in that row does not move.' },
    { want: 'Keep the loss honest at the joins.', do: 'Set the first label of every document to the ignore value so a document\'s last token is not trained to predict the next document\'s first token.', check: 'Count the ignored labels in a row: one per document.' },
  ],
};

export const DEEPER = [
  { title: 'Fewer Truncations Improve Language Modeling (arXiv 2404.10830)', url: SOURCES.ding.url, why: 'The best-fit packing method, a drawn example, and an ablation of the document mask on a small trained model.' },
  { title: 'Efficient Sequence Packing without Cross-contamination (arXiv 2107.02027)', url: SOURCES.krell.url, why: 'The packing problem as bin packing, the measured padding in common datasets, and why separator tokens alone are not enough.' },
  { title: `TRL ${TRL}: reducing memory usage`, url: SOURCES.trlMemory.url, why: 'The three packing strategies and padding-free batching, side by side.' },
  { title: `Transformers ${TF}: DataCollatorWithFlattening`, url: SOURCES.collator.url, why: 'The few lines that flatten a batch and build position ids and labels.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'Why does a plain padded batch waste work, and how do you measure it?',
      a: `Every document is padded up to the longest in its batch, and the pad tokens still go through the model. Measure ${FORMULA.pad}. In our seeded toy it is ${pct(s.pad.pad, 0)} with batches of ${TOY.batch}.` },
    { q: 'Concatenate-then-split has no padding. What is wrong with it?',
      a: `It cuts documents at row ends: in the five documents of Figure 1 (${EXPR.fig}, rows of ${FIG.row}), ${s.figWrap.cut} are cut; best-fit packing cuts ${s.figSplit.cut}. And a row holds pieces of different documents that can see each other.` },
    { q: 'What does the document mask do to attention inside a packed row?',
      a: `A token may look back only at tokens of its own document, so the allowed pairs are a set of small triangles instead of one big one. In our toy rows that is ${pct(s.sp.saved, 0)} fewer pairs (our arithmetic: ${FORMULA.pairs} per triangle).` },
    { q: 'What three things must be right when you pack, besides the mask?',
      a: `Positions restart at zero for every document, the first label of each document is ignored (${CMD.sep} in the Hugging Face collator), and the attention code must read the document boundaries (cumulative lengths) so it can skip the pairs.` },
    { q: 'Does the mask change the result much?',
      a: `It depends. In one 2k-length ablation, perplexity moved from ${f2(TABLE10[0].ppl)} to ${f2(TABLE10[1].ppl)} with the mask, and the context-following score from ${f2(TABLE10[0].ctx)} to ${f2(TABLE10[1].ctx)}; packing by best fit as well reached ${f2(TABLE10[2].ctx)}. Llama 3's authors report limited impact in standard pre-training and importance in continued pre-training on very long sequences.` },
  ];
}
