// Lesson 2.3, "Vocabulary size": the single source of truth for every fact and number.
// Facts: saved files under sources/ (sources/t2-vocabulary-size/README.txt says how each was saved).
// tests/check-t2-vocabulary-size.mjs finds every quote below, word for word, in its saved file.
import { story as story528 } from '../drafting2/math.js';
import { MODELS, GPUS, KV_DTYPES, bytesPerToken, fmtInt, logitsBytes, SOURCES as SC } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
export const VERSION = 'v0.34.0';
export const M = MODELS['qwen3-8b'], G = GPUS['h100-sxm'];
const BW = parseFloat(G.bandwidthTBs) * 1e12;     // H100 SXM memory bandwidth, bytes per second
export const BF16 = KV_DTYPES.bf16.bytes;          // 2 bytes per BF16 number
export const FP32 = 4;                              // logits are cast to FP32 for sampling (lesson 5.12)

// ---- model shapes: vocab_size, hidden_size and tie_word_embeddings from each saved config.json ------------------------------
// params: parameter count. For 8B-class models: model.safetensors.index.json total_size / 2 (BF16). Qwen3-0.6B: the Hugging Face API's BF16 count.
export const SHAPES = [
  { key: 'mistral', name: 'Mistral-7B', V: 32000, d: 4096, tied: false, params: 14483464192 / BF16, cfg: 'mistralai_Mistral-7B-v0.1-config.json', idx: 'mistralai_Mistral-7B-v0.1-safetensors-index.json' },
  { key: 'llama3', name: 'Llama-3.1-8B', V: 128256, d: 4096, tied: false, params: 16060522496 / BF16, cfg: 'NousResearch_Meta-Llama-3.1-8B-config.json', idx: 'NousResearch_Meta-Llama-3.1-8B-safetensors-index.json' },
  { key: 'qwen8', name: 'Qwen3-8B', V: 151936, d: 4096, tied: false, params: M.weightBytes / BF16, cfg: 'Qwen_Qwen3-8B-config.json', idx: 'Qwen_Qwen3-8B-safetensors-index.json' },
  { key: 'qwen06', name: 'Qwen3-0.6B', V: 151936, d: 1024, tied: true, params: 751632384, cfg: 'Qwen_Qwen3-0.6B-config.json', idx: 'Qwen_Qwen3-0.6B-api-blobs.json' },
];
export const shape = (k) => SHAPES.find((x) => x.key === k);

// ---- two tokenizers: the Llama 3 paper's own numbers (English sample), and the vocabularies from the configs -----------------
export const TOKS = [
  { name: 'Llama 2', V: 32000, cpt: 3.17 },
  { name: 'Llama 3', V: 128256, cpt: 3.94 },
];
export const TEXT_CHARS = 1000;                      // the text we count tokens for
export const PER_ENTRIES = 1000;                     // 'per this many added entries'

// ---- the toy BPE: how fast does a bigger vocabulary stop paying? (seeded, our own, not a measurement of a real tokenizer) ------
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell
export const WORDS = ['the', 'token', 'tokens', 'tokenizer', 'vocabulary', 'embedding', 'embeddings', 'table', 'model', 'models', 'weights', 'tied', 'tying', 'small', 'large', 'language'];
export const TOY = { seed: 7, words: 4000, checkpoints: [0, 1, 2, 4, 8, 16, 32, 64] };
let toyMemo = null;
export function toy() {
  if (toyMemo) return toyMemo;
  let x = TOY.seed;
  const draw = () => { x = (x * RNG.mul) % RNG.mod; return x % WORDS.length; };
  const counts = new Map();
  for (let n = 0; n < TOY.words; n++) { const w = WORDS[Math.min(draw(), draw())]; counts.set(w, (counts.get(w) || 0) + 1); }
  let table = [...counts.entries()].sort((a, b) => (a[0] < b[0] ? -1 : 1)).map(([w, c]) => ({ sym: [...w, '_'], c }));
  const alphabet = new Set(table.flatMap((r) => r.sym)).size;
  const tokens = () => table.reduce((t, r) => t + r.c * r.sym.length, 0);
  const rows = [{ merges: 0, vocab: alphabet, tokens: tokens() }];
  const last = Math.max(...TOY.checkpoints);
  for (let m = 1; m <= last; m++) {
    const pairs = new Map();
    for (const r of table) for (let i = 0; i + 1 < r.sym.length; i++) { const k = r.sym[i] + ' ' + r.sym[i + 1]; pairs.set(k, (pairs.get(k) || 0) + r.c); }
    let best = null;
    for (const [k, c] of pairs) if (best === null || c > best[1] || (c === best[1] && k < best[0])) best = [k, c];
    if (!best) break;
    const [a, b] = best[0].split(' ');
    table = table.map((r) => { const out = []; for (let i = 0; i < r.sym.length; i++) { if (i + 1 < r.sym.length && r.sym[i] === a && r.sym[i + 1] === b) { out.push(a + b); i++; } else out.push(r.sym[i]); } return { sym: out, c: r.c }; });
    if (TOY.checkpoints.includes(m)) rows.push({ merges: m, vocab: alphabet + m, tokens: tokens() });
  }
  return (toyMemo = { alphabet, rows, chars: table.reduce((t, r) => t + r.c * (r.sym.join('').length), 0) });
}

// ---- the arithmetic ----------------------------------------------------------------------------------------------------------
// A decode step reads every weight except the input table (that one is a lookup of a single row per token); the output layer
// (lm_head, V x d) is read in full. So bytes read = 2 x (body + V x d), where body = all parameters outside the tables.
export const tables = (s) => (s.tied ? 1 : 2) * s.V * s.d;                  // parameters held by the embedding table(s)
export const body = (s) => s.params - tables(s);
export const readBytes = (s, V = s.V) => BF16 * (body(s) + V * s.d);
export const stepSec = (s, V = s.V) => readBytes(s, V) / BW;
const swapOf = (s, a, b) => {
  const stepA = stepSec(s, a.V), stepB = stepSec(s, b.V);
  const tokA = TEXT_CHARS / a.cpt, tokB = TEXT_CHARS / b.cpt;
  const kv = bytesPerToken(M, BF16);
  return { stepA, stepB, tokA, tokB, timeA: tokA * stepA, timeB: tokB * stepB, stepRatio: stepB / stepA, gain: b.cpt / a.cpt, kvA: tokA * kv, kvB: tokB * kv, fewer: 1 - tokB / tokA, faster: 1 - (tokB * stepB) / (tokA * stepA) };
};
export function story() {
  const rows = SHAPES.map((s) => ({
    key: s.key, name: s.name, V: s.V, d: s.d, tied: s.tied, params: s.params, one: s.V * s.d, tables: tables(s), share: tables(s) / s.params,
    headBytes: BF16 * s.V * s.d, headS: (BF16 * s.V * s.d) / BW, step: stepSec(s), headShare: (s.V * s.d) / (body(s) + s.V * s.d),
    saveIfTied: s.tied ? 0 : BF16 * s.V * s.d, shareIfUntied: s.tied ? 2 * s.V * s.d / (s.params + s.V * s.d) : null,
  }));
  const q8 = shape('qwen8'), q06 = shape('qwen06');
  const kv = bytesPerToken(M, BF16);
  const [t2, t3] = TOKS;
  const big = swapOf(q8, t2, t3), small = swapOf(q06, t2, t3);
  const tj = toy();
  const first = tj.rows[1], r8 = tj.rows.find((r) => r.merges === 8), r32 = tj.rows.find((r) => r.merges === 32), r64 = tj.rows[tj.rows.length - 1];
  const q06row = rows.find((r) => r.key === 'qwen06');
  return {
    rows, big, small, kv, tj, m8: r8, m32: r32, m64: r64, row8: rows.find((r) => r.key === 'qwen8'), q06row, mis: rows.find((r) => r.key === 'mistral'), l3: rows.find((r) => r.key === 'llama3'),
    vocabX: t3.V / t2.V, cptX: t3.cpt / t2.cpt, extraRows: t3.V - t2.V,
    perEntryBytes: BF16 * q8.d, perEntryNs: (BF16 * q8.d) / BW * 1e9, perEntryShare: (BF16 * q8.d) / readBytes(q8),
    logitsRow: logitsBytes(1, q8.V), logitsRowSmall: logitsBytes(1, t2.V),
    toyEarly: (tj.rows[0].tokens - first.tokens) / 1, toyMid: (r8.tokens - r32.tokens) / (r32.merges - r8.merges), toyLate: (r32.tokens - r64.tokens) / (r64.merges - r32.merges),
    toyCut8: 1 - r8.tokens / tj.rows[0].tokens, toyCut64: 1 - r64.tokens / tj.rows[0].tokens,
    toyShare: first.tokens / tj.rows[0].tokens,
    tieSave06: q06row.headBytes, tieSave06Share: q06row.headBytes / (BF16 * q06.params),
    plain: story528().plain, plain8: readBytes(q8) / BW,
    bigNeed: big.stepRatio - 1, smallNeed: small.stepRatio - 1, got: t3.cpt / t2.cpt - 1,
    gainPerK: (big.fewer / (t3.V - t2.V)) * PER_ENTRIES, costPerK: ((big.stepRatio - 1) / (t3.V - t2.V)) * PER_ENTRIES,
    bytesTied: BF16 * q06.params, bytesUntied: BF16 * (q06.params + q06.V * q06.d), readTied: readBytes(q06), readUntied: readBytes({ ...q06, tied: false, params: q06.params + q06.V * q06.d }),
    read8: readBytes(q8), bodyMs8: (BF16 * body(q8)) / BW, rowBytes: BF16 * q8.d,
  };
}

// ---- formatting ------------------------------------------------------------------------------------------------------------------
export const fmtM = (n) => `${(n / 1e6).toFixed(1)} M`;
export const fmtB = (n) => `${(n / 1e9).toFixed(2)} B`;
export const fmtMB = (b) => `${(b / 1e6).toFixed(1)} MB`;
export const fmtGB = (b) => `${(b / 1e9).toFixed(2)} GB`;
export const fmtMs = (s, d = 3) => `${(s * 1000).toFixed(d)} ms`;
export const fmtNs = (ns) => `${ns.toFixed(2)} ns`;
export const fmtSec = (s) => `${s.toFixed(2)} s`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const f2 = (x) => x.toFixed(2);

export const FORMULA = {
  table: 'rows × width = vocabulary × hidden size',
  head: 'bytes read per step = 2 × (body + vocabulary × hidden size)',
  rule: 'a bigger table pays when characters per token grow by more than the step time grows',
  tied: 'one matrix is the input table and the output layer',
};
export const EXPR = {
  table: `${fmtInt(151936)} × ${fmtInt(4096)}`,
};
export const CMD = { tie: 'tie_word_embeddings', vocab: 'vocab_size', hidden: 'hidden_size' };

// ---- quotes: [text, file under sources/] ----
const D = 't2-vocabulary-size/';
const SB = D + 'arxiv-2503.13423-abs.txt', BL = D + 'arxiv-2412.09871-abs.txt';
const L3 = D + 'arxiv-2407.21783.txt', PW = D + 'arxiv-1608.05859.txt', VQ = D + 'vllm-v0.34.0-qwen3.py';
export const Q = {
  l3vocab: ['We use a vocabulary with 128K tokens.', L3],
  l3compress: ['Compared to the Llama 2 tokenizer, our new tokenizer improves compression rates on a sample of English data from 3.17 to 3.94 characters per token.', L3],
  l3read: ['This enables the model to “read” more text for the same amount of training compute.', L3],
  pwRecommend: ['When training language models, we recommend tying the input embedding and this output embedding.', PW],
  pwHalf: ['weight tying can reduce the size of neural translation models to less than half of their original size without harming their performance.', PW],
  pwBpe: ['BPE segments rare words into their more commonly appearing subwords.', PW],
  vllmTie: ['if config.tie_word_embeddings: self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)', VQ],
  vllmNames: ['"embed_tokens": "input_embeddings", "lm_head": "output_embeddings"', VQ],
  tied06: ['"tie_word_embeddings": true', 'Qwen_Qwen3-0.6B-config.json'],
  untied8: ['"tie_word_embeddings": false', 'Qwen_Qwen3-8B-config.json'],
  vocab8: ['"vocab_size": 151936', 'Qwen_Qwen3-8B-config.json'],
  hidden8: ['"hidden_size": 4096', 'Qwen_Qwen3-8B-config.json'],
  hidden06: ['"hidden_size": 1024', 'Qwen_Qwen3-0.6B-config.json'],
  params06: ['"parameters":{"BF16":751632384}', 'Qwen_Qwen3-0.6B-api-blobs.json'],
  vocabMistral: ['"vocab_size": 32000', 'mistralai_Mistral-7B-v0.1-config.json'],
  vocabLlama2: ['"vocab_size": 32000', 'NousResearch_Llama-2-70b-hf-config.json'],
  vocabLlama3: ['"vocab_size": 128256', 'NousResearch_Meta-Llama-3.1-8B-config.json'],
  sbFewer: ['SuperBPE encodes a fixed piece of text with up to 33% fewer tokens than BPE on average', SB],
  sbSetup: ['when fixing the vocabulary size to 200k', SB],
  sbInfer: ['requiring 27% less compute at inference time', SB],
  bltClaim: ['Our results demonstrate the feasibility of scaling models trained on raw bytes without a fixed vocabulary.', BL],
  bltEntropy: ['Patches are segmented based on the entropy of the next byte', BL],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  llama3: { label: 'Llama Team, The Llama 3 Herd of Models (arXiv 2407.21783): the 128K vocabulary and the 3.17 to 3.94 compression', url: 'https://arxiv.org/abs/2407.21783' },
  superbpe: { label: 'SuperBPE: Space Travel for Language Models (arXiv 2503.13423), abstract', url: 'https://arxiv.org/abs/2503.13423' },
  blt: { label: 'Byte Latent Transformer: Patches Scale Better Than Tokens (arXiv 2412.09871), abstract', url: 'https://arxiv.org/abs/2412.09871' },
  tying: { label: 'Press and Wolf, Using the Output Embedding to Improve Language Models (arXiv 1608.05859)', url: 'https://arxiv.org/abs/1608.05859' },
  vllmQwen3: { label: `vLLM ${VERSION}: vllm/model_executor/models/qwen3.py (how the output layer is tied)`, url: `https://github.com/vllm-project/vllm/blob/${VERSION}/vllm/model_executor/models/qwen3.py` },
  qwen3Config: SC.qwen3Config,
  qwen06: { label: 'Qwen3-0.6B config.json and model page on Hugging Face (hidden size, tied embeddings, BF16 parameter count)', url: 'https://huggingface.co/Qwen/Qwen3-0.6B' },
  mistral: { label: 'Mistral-7B-v0.1 config.json on Hugging Face (vocabulary 32,000)', url: 'https://huggingface.co/mistralai/Mistral-7B-v0.1' },
  llama31: { label: 'Llama-3.1-8B config.json on Hugging Face (vocabulary 128,256; mirror by NousResearch)', url: 'https://huggingface.co/NousResearch/Meta-Llama-3.1-8B' },
  llama2: { label: 'Llama-2-70b-hf config.json on Hugging Face (vocabulary 32,000; mirror by NousResearch)', url: 'https://huggingface.co/NousResearch/Llama-2-70b-hf' },
  h100: SC.h100, h100Smi: SC.h100Smi,
};

export const WORK = {
  lead: 'Use this when you compare models or tokenizers, plan memory for a small model, or pick a vocabulary for a model you train.',
  rows: [
    { want: 'Know how much of a model is its table.', do: 'Read `vocab_size`, `hidden_size` and `tie_word_embeddings` from `config.json`, multiply vocabulary by hidden size, and double it when the config says not tied.', check: 'Compare with the parameter count on the model page: the table share should match your product.' },
    { want: 'Compare two tokenizers fairly.', do: 'Count tokens for the same real text in your own language and format, not on an English sample.', check: 'Report characters per token for each tokenizer on that text, with the text named.' },
    { want: 'Decide if a bigger vocabulary pays at serving time.', do: 'Compute the extra bytes the output layer adds per step, as a share of all bytes read per step, and compare with the drop in tokens per text.', check: 'The tokenizer wins when the drop in tokens per text is larger than the share added to each step.' },
    { want: 'Save memory on a small model.', do: 'Use a tied checkpoint if the model offers one; do not expect faster steps from it.', check: 'Load the model and compare weight memory with and without the second table.' },
    { want: 'Trust a speed claim about vocabulary size.', do: 'Ask for the model, hardware, batch and text of the measurement; floors by our model are not measurements.', check: 'Run your own engine on your own prompts, with the same stop rule, before you decide.' },
  ],
};

export const DEEPER = [
  { title: 'The Llama 3 Herd of Models (arXiv 2407.21783)', url: SOURCES.llama3.url, why: 'The tokenizer section: how a larger vocabulary was built and what it did to characters per token.' },
  { title: 'Using the Output Embedding to Improve Language Models (arXiv 1608.05859)', url: SOURCES.tying.url, why: 'The paper that recommends tying the input and output tables, with its reasoning and results.' },
  { title: `vLLM ${VERSION}: qwen3.py`, url: SOURCES.vllmQwen3.url, why: 'The few lines where a serving engine shares one matrix between the input table and the output layer.' },
  { title: 'Qwen3-0.6B on Hugging Face', url: SOURCES.qwen06.url, why: 'A small model whose config ties the two tables; read its config.json beside this lesson.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'What are the two jobs of the embedding table in a model like Qwen3-8B?',
      a: `The input table looks up one row per token. The output layer (lm_head) multiplies the hidden state by every row to give one score per token. Each holds ${EXPR.table} = ${fmtInt(s.row8.one)} numbers (${fmtM(s.row8.one)}).` },
    { q: `Qwen3-8B has ${fmtInt(s.row8.V)} tokens and width ${fmtInt(s.row8.d)}. What share of its parameters is in its two tables?`,
      a: `Two tables of ${fmtM(s.row8.one)} each, ${fmtB(s.row8.tables)} of ${fmtB(s.row8.params)}: ${pct(s.row8.share)}.` },
    { q: 'Moving from a 32,000-token vocabulary to 128,256 tokens cuts tokens per text by a fifth. Why does the model not become a fifth faster per text?',
      a: `Each step also reads a bigger output layer. On Qwen3-8B shapes (our arithmetic, weights read per step at the H100's bandwidth) a step takes ${times(s.big.stepRatio, 3)} as long, so the text takes ${pct(s.big.faster)} less time, not ${pct(s.big.fewer)} less.` },
    { q: 'Does tying the two tables make each decode step faster?',
      a: `No, in our reading: the output layer is still read in full every step; tying only removes the second copy from memory. For Qwen3-0.6B that second copy would be ${fmtMB(s.tieSave06)}, ${pct(s.tieSave06Share)} of its weights.` },
    { q: 'In the toy BPE, do later merges save as many tokens as early ones?',
      a: `No. The first merge removes ${fmtInt(s.toyEarly)} tokens; the merges from ${s.m8.merges} to ${s.m32.merges} remove about ${f2(s.toyMid)} each; the merges from ${s.m32.merges} to ${s.m64.merges} about ${f2(s.toyLate)} each. The table cost per entry stays the same (${fmtNs(s.perEntryNs)} per step on Qwen3-8B shapes).` },
  ];
}
