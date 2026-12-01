// Lesson 2.6, "Next-token training": the single source of truth for every fact and number.
// Facts: saved files under sources/t2-next-token-training/ (README.txt there says how each was saved).
// tests/check-t2-next-token-training.mjs finds every quote below, word for word, in its saved file.
import { fmtInt, SOURCES as SC } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '27 Nov 2026';
export const TF = 'v4.57.0';                    // Hugging Face Transformers version of the saved code
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell

// ---- Qwen3-8B (config.json) and our one assumption: the sequence length of one training sequence ----------------------------
export const QW = { V: 151936, d: 4096 };       // vocab_size, hidden_size from the saved Qwen3-8B config
export const SEQ = 4096;                        // tokens in one training sequence: our assumption, not a Qwen setting
export const FP32 = 4, BF16 = 2;                // bytes per number; the loss upcasts logits to FP32 (see quote 'upcast')

// ---- the toy: one attention layer, random weights, seven tokens. It shows the mask, not learning. ---------------------------
export const WORDS = ['the', 'cat', 'sat', 'on', 'mat', '.'];
export const IDS = [0, 1, 2, 3, 0, 4, 5];       // the cat sat on the mat .
export const TOY = { d: 4, seed: 7, edit: 3, editTo: 4, lastTo: 0, ignore: 3 };   // edit: position whose token we change; ignore: leading targets left out of the loss
export function weights() {
  let x = TOY.seed;
  const next = () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod - 0.5; };
  const mat = (r, c) => Array.from({ length: r }, () => Array.from({ length: c }, next));
  const V = WORDS.length, d = TOY.d;
  return { E: mat(V, d), Wq: mat(d, d), Wk: mat(d, d), Wv: mat(d, d), U: mat(d, V) };
}
const W = weights();
const vecMat = (v, M) => M[0].map((_, j) => { let s = 0; for (let k = 0; k < v.length; k++) s += v[k] * M[k][j]; return s; });
const dot = (a, b) => { let s = 0; for (let k = 0; k < a.length; k++) s += a[k] * b[k]; return s; };
// forward: returns {logits, att}; causal=true lets position i look only at positions up to i (the others are skipped, i.e. weight zero)
export function forward(ids, causal) {
  const h0 = ids.map((t) => W.E[t]), q = h0.map((h) => vecMat(h, W.Wq)), k = h0.map((h) => vecMat(h, W.Wk)), v = h0.map((h) => vecMat(h, W.Wv));
  const att = [], logits = [];
  for (let i = 0; i < ids.length; i++) {
    const last = causal ? i : ids.length - 1;
    const sc = [];
    for (let j = 0; j <= last; j++) sc.push(dot(q[i], k[j]) / Math.sqrt(TOY.d));
    const m = Math.max(...sc), ex = sc.map((s) => Math.exp(s - m));
    let z = 0; for (const e of ex) z += e;
    const w = ex.map((e) => e / z);
    while (w.length < ids.length) w.push(0);
    att.push(w);
    const out = [0, 0, 0, 0];
    for (let j = 0; j <= last; j++) for (let c = 0; c < TOY.d; c++) out[c] += w[j] * v[j][c];
    logits.push(vecMat(h0[i].map((a, c) => a + out[c]), W.U));
  }
  return { logits, att };
}
// cross-entropy of one position: -log of the softmax probability of the target
export function ce(row, target) {
  const m = Math.max(...row);
  let z = 0; for (const r of row) z += Math.exp(r - m);
  return Math.log(z) + m - row[target];
}
const maxAbs = (A, B, upto) => { let m = 0; for (let i = 0; i < upto; i++) for (let j = 0; j < A[i].length; j++) m = Math.max(m, Math.abs(A[i][j] - B[i][j])); return m; };
const changedRows = (A, B) => A.reduce((n, row, i) => n + (row.some((x, j) => x !== B[i][j]) ? 1 : 0), 0);

// ---- counting -------------------------------------------------------------------------------------------------------------
export const allowedPairs = (T) => (T * (T + 1)) / 2;        // the lower triangle, diagonal included
export const naivePositions = (T) => (T * (T - 1)) / 2;      // run every prefix 1..T-1 on its own: tokens through the network
export const logitsBytes = (T, V, bytes) => T * V * bytes;

export function story() {
  const T = IDS.length, f = forward(IDS, true), o = forward(IDS, false);
  const edited = IDS.map((t, i) => (i === TOY.edit ? TOY.editTo : t)), fe = forward(edited, true), oe = forward(edited, false);
  const lasted = IDS.map((t, i) => (i === T - 1 ? TOY.lastTo : t)), fl = forward(lasted, true), ol = forward(lasted, false);
  // prefix check: the full pass's row i equals the last row of a pass over the first i+1 tokens alone
  let prefixDiff = 0;
  for (let i = 0; i < T; i++) { const p = forward(IDS.slice(0, i + 1), true).logits[i]; prefixDiff = Math.max(prefixDiff, ...p.map((x, j) => Math.abs(x - f.logits[i][j]))); }
  const losses = IDS.slice(1).map((t, i) => ce(f.logits[i], t));         // position i predicts the token after it
  const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
  const kept = losses.slice(TOY.ignore);
  const att = f.att, rowSums = att.map((r) => r.reduce((x, y) => x + y, 0));
  const lower = att.every((r, i) => r.every((w, j) => (j > i ? w === 0 : w > 0)));
  return {
    T, targets: T - 1, mask: { allowed: allowedPairs(T), all: T * T, share: allowedPairs(T) / (T * T) }, lower, rowSums,
    attRow: att[2].slice(0, 3), openRow: o.att[2],
    leak: { causalLast: maxAbs(f.logits, fl.logits, T - 1), openLast: maxAbs(o.logits, ol.logits, T - 1),
      causalRows: changedRows(f.logits, fe.logits), openRows: changedRows(o.logits, oe.logits), untouched: TOY.edit },
    prefixDiff, losses, meanLoss: mean(losses), uniform: Math.log(WORDS.length), kept: kept.length, keptLoss: mean(kept), ignored: TOY.ignore,
    toyNaive: naivePositions(T), toyRatio: naivePositions(T) / T,
    big: { T: SEQ, targets: SEQ - 1, allowed: allowedPairs(SEQ), all: SEQ * SEQ, share: allowedPairs(SEQ) / (SEQ * SEQ), naive: naivePositions(SEQ), ratio: naivePositions(SEQ) / SEQ,
      logits32: logitsBytes(SEQ, QW.V, FP32), logits16: logitsBytes(SEQ, QW.V, BF16), oneRow: logitsBytes(1, QW.V, FP32) },
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const f4 = (x) => x.toFixed(4);
export const f3 = (x) => x.toFixed(3);
export const f6 = (x) => x.toFixed(6);
export const fmtGB = (b) => `${(b / 1e9).toFixed(2)} GB`;
export const fmtMB = (b) => `${(b / 1e6).toFixed(2)} MB`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const CMD = { ignore: 'ignore_index=-100', ignoreVal: '-100', keep: 'logits_to_keep', labels: 'labels', mean: 'cross_entropy' };
export const FORMULA = { loss: 'loss = the average of -log(probability of the real next token), over all positions with a label', pairs: 'allowed pairs = T × (T + 1) ÷ 2', naive: 'T × (T − 1) ÷ 2 token-passes against T', logits: 'logits bytes = tokens × vocabulary × 4 bytes' };
export const EXPR = {
  toyPairs: `${IDS.length} × ${IDS.length + 1} ÷ 2`,
  bigLogits: `${fmtInt(SEQ)} × ${fmtInt(QW.V)} × ${FP32} bytes`,
};

// ---- quotes: [text, file under sources/] ----
const D = 't2-next-token-training/';
const HFC = D + 'hf-llm-course-ch1-4-architecture.txt', TL = D + 'transformers-v4.57.0-loss_utils.py', TM = D + 'transformers-v4.57.0-masking_utils.py', TQ = D + 'transformers-v4.57.0-modeling_qwen3.py', VA = D + 'vaswani2017-attention-1706.03762.txt';
export const Q = {
  selfSup: ['Self-supervised learning is a type of training in which the objective is automatically computed from the inputs of the model.', HFC],
  causalLM: ['This is called causal language modeling because the output depends on the past and present inputs, but not the future ones.', HFC],
  speed: ['To speed things up during training (when the model has access to target sentences), the decoder is fed the whole target, but it is not allowed to use future words', HFC],
  cheat: ['if it had access to the word at position 2 when trying to predict the word at position 2, the problem would not be very hard!', HFC],
  padding: ['the special padding word used to make all the inputs the same length when batching together sentences', HFC],
  vaswani: ['ensures that the predictions for position i can depend only on the known outputs at positions less than i', VA],
  illegal: ['all values in the input of the softmax which correspond to illegal connections', VA],
  shift: ['# Shift so that tokens < n predict n', TL],
  padLabel: ['labels = nn.functional.pad(labels, (0, 1), value=ignore_index)', TL],
  ignoreDef: ['ignore_index: int = -100,', TL],
  upcast: ['# Upcast to float if we need to compute the loss to avoid potential precision issues', TL],
  reduce: ['reduction = "sum" if num_items_in_batch is not None else "mean"', TL],
  maskFn: ['This creates a basic lower-diagonal causal mask.', TM],
  maskRule: ['return kv_idx <= q_idx', TM],
  zeroInf: ['we need 0s where the tokens should be taken into account, and -inf otherwise (mask is already of boolean type)', TM],
  minDtype: ['-inf (minimum value for the given `dtype`)', TM],
  addMask: ['attn_weights = attn_weights + causal_mask', TQ],
  isCausal: ['self.is_causal = True', TQ],
  labelsDoc: ['Tokens with indices set to `-100` are ignored (masked), the loss is only computed for the tokens with labels', TQ],
  keepLogits: ['# Only compute necessary logits, and do not upcast them to float if we are not computing the loss', TQ],
};
export const say = (k) => Q[k][0];

const GT = `https://github.com/huggingface/transformers/blob/${TF}/src/transformers/`;
export const SOURCES = {
  hfCourse: { label: 'Hugging Face LLM course, chapter 1: How do Transformers work?', url: 'https://huggingface.co/learn/llm-course/en/chapter1/4' },
  vaswani: { label: 'Vaswani et al., Attention Is All You Need (arXiv 1706.03762)', url: 'https://arxiv.org/abs/1706.03762' },
  tfLoss: { label: `Transformers ${TF}: loss/loss_utils.py (the causal language-model loss)`, url: GT + 'loss/loss_utils.py' },
  tfMask: { label: `Transformers ${TF}: masking_utils.py (the causal mask)`, url: GT + 'masking_utils.py' },
  tfQwen: { label: `Transformers ${TF}: models/qwen3/modeling_qwen3.py`, url: GT + 'models/qwen3/modeling_qwen3.py' },
  qwen3Config: SC.qwen3Config,
};

export const WORK = {
  lead: 'Use this when you set up or debug the training of a decoder-only language model, such as a Qwen3-style model.',
  rows: [
    { want: 'Check that your model cannot see the future.', do: 'Run the same text twice, with one token near the end changed, and compare the outputs at every earlier position.', check: 'Earlier positions must be identical. Any difference means a leak, and the loss will look better than it should.' },
    { want: 'Set up the labels correctly.', do: 'With a Transformers causal model, pass the same ids as input and as `labels`; the library shifts them by one inside the loss.', check: 'If you shift the labels yourself as well, you train to predict two tokens ahead. Read the first few input and target pairs by eye.' },
    { want: 'Leave some tokens out of the loss.', do: 'Set their labels to the ignore value (`-100`), for example padding or a prompt you do not want to learn.', check: 'Count the positions that still have a label; the average is over those only.' },
    { want: 'Plan the memory of the output layer.', do: 'Multiply tokens in the step by vocabulary size by four bytes for the FP32 logits.', check: 'Compare with the free memory on the GPU; split the batch if it does not fit.' },
  ],
};

export const DEEPER = [
  { title: 'Hugging Face LLM course, the Transformers chapter', url: SOURCES.hfCourse.url, why: 'The plain-words account of causal language modeling and why a decoder may not look at future words.' },
  { title: 'Attention Is All You Need', url: SOURCES.vaswani.url, why: 'The paper that introduced the masked attention in the decoder and the offset-by-one outputs.' },
  { title: `Transformers ${TF}: the loss function`, url: SOURCES.tfLoss.url, why: 'About thirty lines that shift the labels, upcast the logits and average the cross-entropy.' },
  { title: `Transformers ${TF}: the causal mask`, url: SOURCES.tfMask.url, why: 'How the library builds the lower-triangle mask, and the other masks built from it.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'A sentence has T tokens. How many next-token examples does one forward pass train on?',
      a: `${s.targets} of them for ${s.T} tokens in our toy, and ${fmtInt(s.big.targets)} for ${fmtInt(s.big.T)}: every position except the last has a next token to predict. The last position has no label, so it is padded with the ignore value.` },
    { q: 'You change the last token of a text. Which outputs may change in a model with a causal mask?',
      a: `Only the output at that last position. In our toy the largest change at the earlier positions was ${f4(s.leak.causalLast)} with the mask, and ${f4(s.leak.openLast)} without it.` },
    { q: 'Why not train each prefix on its own, with no mask?',
      a: `It costs far more. For ${fmtInt(s.big.T)} tokens, running every prefix separately sends ${fmtInt(s.big.naive)} token-positions through the network, against ${fmtInt(s.big.T)} in one masked pass: ${times(s.big.ratio)} more (our arithmetic).` },
    { q: 'What does the mask do to the attention scores?',
      a: `It is added to the scores before the softmax, and each score for a later position becomes so low that its weight is zero. In our toy, the row of weights for the third token has zeros after position three and the weights up to it add to one.` },
    { q: `Why can the output layer be the memory problem of training Qwen3-8B?`,
      a: `The loss needs a score for every vocabulary token at every position, in FP32: ${EXPR.bigLogits} = ${fmtGB(s.big.logits32)} for one sequence of ${fmtInt(s.big.T)} tokens (our arithmetic, one sequence, not a measured peak).` },
  ];
}
