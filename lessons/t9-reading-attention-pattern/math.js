// Lesson 9.7, "Reading attention patterns": the single source of truth for every fact and number.
// Facts: the saved files under sources/t9-reading-attention-pattern/ (README.txt says how each was made) and sources/t2-attention-many-heads/.
// tests/check-t9-reading-attention-pattern.mjs finds every quote below, word for word, in its saved file.
// Nothing here ran on a model or a GPU: the patterns are small ones we build by rule, to show what each shape looks like and measures like.
import { fmtInt, SOURCES as SC } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';

// ---- Qwen3-8B, from its config.json (only for the count of heads) ----------------------------------------------------------
export const QW = { layers: 36, heads: 32, kvHeads: 8, headDim: 128 };
export const LONG = 1000;                                   // a prompt length for the "how many weights" arithmetic: our choice

// ---- the toy: Park-Miller random numbers, the same in the Python cell -------------------------------------------------------
export const RNG = { mul: 48271, mod: 2147483647 };
export const TOY = { vocab: 'ABCDEFGHIJKL', seed: 7, period: 4, peak: 4, decay: 0.8, rule: 0.5 };   // peak = the score a head gives its target; decay = score lost per step back
export const AVG = { periods: [3, 4, 5], length: 10 };      // three prompts, each BOS then `length` tokens
export const NORM = { ratios: [1, 0.1, 0.01] };             // assumed length of the first token's value, as a share of every other token's

function makeRng(seed) { let x = seed; return () => (x = (x * RNG.mul) % RNG.mod); }
function draw(next, n) {                                    // n distinct letters, without replacement
  const pool = TOY.vocab.split(''), out = [];
  for (let k = 0; k < n; k++) out.push(pool.splice(next() % pool.length, 1)[0]);
  return out;
}
// BOS, then `n` tokens that repeat the `p` drawn letters in turn
const prompt = (letters, n) => ['BOS', ...Array.from({ length: n }, (_, k) => letters[k % letters.length])];

// ---- attention built by rule: scores, then a causal softmax -----------------------------------------------------------------
export const HEADS = ['previous', 'first', 'decay', 'induction', 'flat'];
export const HEAD_LABEL = { previous: 'previous-token', first: 'first-token column', decay: 'fading with distance', induction: 'induction', flat: 'flat' };
// the key an induction head looks at in row i: the token after the latest earlier copy of token i (not BOS), or -1 if none
export function inductionTarget(tok, i) {
  for (let j = i - 1; j >= 1; j--) if (tok[j] === tok[i]) return j + 1;
  return -1;
}
function scores(kind, tok, i) {
  const sc = new Array(i + 1).fill(0);
  if (kind === 'previous' && i >= 1) sc[i - 1] = TOY.peak;
  if (kind === 'first') sc[0] = TOY.peak;
  if (kind === 'decay') for (let j = 0; j <= i; j++) sc[j] = -TOY.decay * (i - j);
  if (kind === 'induction') { const t = inductionTarget(tok, i); if (t >= 0) sc[t] = TOY.peak; }
  return sc;
}
function softmax(a) { const m = Math.max(...a), e = a.map((x) => Math.exp(x - m)), t = e.reduce((u, v) => u + v, 0); return e.map((x) => x / t); }
export function pattern(kind, tok) {                        // N x N, upper triangle zero
  const n = tok.length;
  return tok.map((_, i) => { const p = softmax(scores(kind, tok, i)); return [...p, ...new Array(n - 1 - i).fill(0)]; });
}
const mean = (a) => a.reduce((u, v) => u + v, 0) / a.length;
const bits = (row) => -row.reduce((u, p) => u + (p > 0 ? p * Math.log2(p) : 0), 0);
// the measures, over rows 1.. (row 0 can only look at itself); induction only over rows that have an earlier copy
export function measures(A, tok) {
  const rows = A.map((_, i) => i).slice(1), ind = rows.filter((i) => inductionTarget(tok, i) >= 0);
  return {
    entropy: mean(rows.map((i) => bits(A[i]))), max: mean(rows.map((i) => Math.max(...A[i]))),
    self: mean(rows.map((i) => A[i][i])), previous: mean(rows.map((i) => A[i][i - 1])), first: mean(rows.map((i) => A[i][0])),
    induction: mean(ind.map((i) => A[i][inductionTarget(tok, i)])), indRows: ind.length,
  };
}
export const label = (m) => (m.previous >= TOY.rule ? 'previous-token' : m.first >= TOY.rule ? 'first-token column' : m.induction >= TOY.rule ? 'induction' : 'no label');

let toyMemo = null;
export function toy() {
  if (toyMemo) return toyMemo;
  const next = makeRng(TOY.seed), letters = draw(next, TOY.period), tok = prompt(letters, 2 * TOY.period);
  const A = {}, m = {};
  for (const h of HEADS) { A[h] = pattern(h, tok); m[h] = measures(A[h], tok); }
  // the averaging pitfall: the same induction rule on three prompts whose repeats have different lengths
  const avg = AVG.periods.map((p) => {
    const t = prompt(draw(next, p), AVG.length), P = pattern('induction', t), last = P[AVG.length];
    const col = last.indexOf(Math.max(...last));
    return { period: p, tokens: t, P, last, max: Math.max(...last), col };
  });
  const sum = avg[0].last.map((_, j) => mean(avg.map((a) => a.last[j])));
  const avgLast = sum, avgMax = Math.max(...avgLast);
  const flatMax = Math.max(...pattern('flat', avg[0].tokens)[AVG.length]);
  return (toyMemo = { letters, tokens: tok, N: tok.length, A, m, avg, avgLast, avgMax, flatMax, avgEntropy: bits(avgLast), oneEntropy: avg.map((a) => bits(a.last)) });
}

// ---- weight is not contribution: one row of the first-token head, with an assumed length for the first token's value ------------
export function contribution() {
  const t = toy(), last = t.A.first[t.N - 1], w0 = last[0];
  return NORM.ratios.map((r) => ({ ratio: r, weight: w0, share: (w0 * r) / (w0 * r + (1 - w0)) }));
}

export function story() {
  const t = toy(), patterns = QW.layers * QW.heads;
  const lastWeights = (LONG * (LONG + 1)) / 2;
  return {
    toy: t, N: t.N, period: TOY.period, patterns, perGroup: QW.heads / QW.kvHeads,
    weightsPer: lastWeights, weightsAll: lastWeights * patterns,
    rowSum: t.A.previous.map((r) => r.reduce((u, v) => u + v, 0)), upper: t.A.previous.every((r, i) => r.slice(i + 1).every((v) => v === 0)),
    m: t.m, labels: Object.fromEntries(HEADS.map((h) => [h, label(t.m[h])])),
    flatFirstRow: t.A.flat[1][0], flatLastRow: t.A.flat[t.N - 1][0],
    avgGap: t.avg[0].max / t.avgMax, contrib: contribution(), w0: t.A.first[t.N - 1][0],
    sinkRows: [2, 4, 6, 8].map((i) => ({ i, w: t.A.first[i][0] })),
    copyRows: t.tokens.map((_, i) => inductionTarget(t.tokens, i)).filter((x) => x >= 0).length,
  };
}

// ---- formatting ------------------------------------------------------------------------------------------------------------
export const f2 = (x) => x.toFixed(2);
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const ramp = (w) => (w < 0.05 ? '·' : w < 0.2 ? '░' : w < 0.5 ? '▒' : w < 0.8 ? '▓' : '█');
// head names from the IOI paper: layer.head in GPT-2 small
export const NAMES = { prev: ['4.11', '2.2'], nameMover: ['9.6', '9.9', '10.0'], negative: ['10.7', '11.10'], sInhib: ['7.3', '7.9', '8.6', '8.10'] };
export const nm = (a) => (a.length < 2 ? a[0] : `${a.slice(0, -1).join(', ')} and ${a[a.length - 1]}`);
export const CMD = {
  outAtt: 'output_attentions=True',
  eager: 'attn_implementation="eager"',
  attn: 'outputs.attentions',
  formula: 'softmax(scores with the future set to minus infinity)',
};
export const FORMULA = { row: 'each row sums to one', rowCap: 'Each row sums to one', entropy: 'entropy = minus the sum of p × log2 p' };
export const EXPR = {
  count: `${QW.layers} layers × ${QW.heads} heads = ${fmtInt(QW.layers * QW.heads)}`,
  weights: `${fmtInt(LONG)} × ${fmtInt(LONG + 1)} ÷ 2 = ${fmtInt((LONG * (LONG + 1)) / 2)}`,
  group: `${QW.heads} query heads ÷ ${QW.kvHeads} key-value heads`,
  sink: `e^peak ÷ (e^peak + other keys)`,
};

// ---- quotes: [text, file under sources/] ----
const D = 't9-reading-attention-pattern/', T2 = 't2-attention-many-heads/';
const VAS = T2 + 'vaswani2017-attention-1706.03762.txt', HFQ = T2 + 'transformers-v4.51.0-modeling_qwen3.py';
const CLARK = D + 'arxiv-1906.04341.txt', XIAO = D + 'arxiv-2309.17453.txt', JW = D + 'arxiv-1902.10186.txt', KOB = D + 'arxiv-2004.10102.txt';
const OLS = D + 'olsson-induction-heads.txt', IOI = D + 'arxiv-2211.00593.txt';
export const Q = {
  vMask: ['We need to prevent leftward information flow in the decoder to preserve the auto-regressive property.', VAS],
  vSoft: ['apply a softmax function to obtain the weights on the values.', VAS],
  hfSoft: ['attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)', HFQ],
  hfMask: ['attn_weights = attn_weights + causal_mask', HFQ],
  hfSdpa: ['does not support `output_attentions=True`. Falling back to', HFQ],
  hfReturn: ['Whether or not to return the attentions tensors of all attention layers.', HFQ],
  clarkOffset: ['there are heads that specialize to attending heavily on the next or previous token, especially in earlier layers of the network.', CLARK],
  clarkSep: ["For example, over half of BERT's attention in layers 6-10 focuses on [SEP].", CLARK],
  clarkNoop: ["A surprisingly large amount of BERT's attention focuses on the deliminator token [SEP], which we argue is used by the model as a sort of no-op.", CLARK],
  xiaoAll: ['We find that, beyond the bottom two layers, the model consistently focuses on the initial tokens across all layers and heads.', XIAO],
  xiaoDump: ['the model tends to dump unnecessary attention values to specific tokens.', XIAO],
  xiaoPos: ['This suggests that the absolute position of the starting tokens, rather than their semantic value, holds greater significance.', XIAO],
  kobTwo: ['attention weights alone are only one of the two factors that determine the output of attention', KOB],
  kobSpecial: ['contrary to previous studies, BERT pays poor attention to special tokens', KOB],
  jwDiff: ['one can identify very different attention distributions that nonetheless yield equivalent predictions.', JW],
  jwShould: ['standard attention modules do not provide meaningful explanations and should not be treated as though they do.', JW],
  olsFirst: ['The first attention head copies information from the previous token into each token.', OLS],
  olsInd: ['searches for a previous place in the sequence where the present token A occurred and attends to the next token', OLS],
  olsRep: ['induction heads are any heads that empirically increase the likelihood of [B] given [A][B]...[A] when shown a repeated sequence of completely random tokens.', OLS],
  ioiMover: ['Name Mover Heads output the remaining name. They are active at END, attend to previous names in the sentence, and copy the names they attend to.', IOI],
  ioiPrev: ['These heads pay primary attention to the previous token.', IOI],
  ioiMovers: ['Specifically, patching 9.6, 9.9, and 10.0 causes a large drop (they thus contribute positively to the logit difference), while 10.7 and 11.10 cause a large increase', IOI],
  ioiQueries: ["Heads 7.3, 7.9, 8.6, 8.10 directly influence the Name Mover Heads' queries", IOI],
  ioiPrevIds: ['We identify two main heads causing a decrease in logit difference (and thus contributing positively to the logit difference): 4.11 and 2.2.', IOI],
  ioiNeg: ['A fourth major family of heads writes in the opposite direction of the Name Mover Heads, thus decreasing the confidence of the predictions.', IOI],
  ioiSInh: ['S-Inhibition Heads remove duplicate tokens from Name Mover Heads\' attention.', IOI],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  vaswani: { label: 'Vaswani et al., Attention Is All You Need (arXiv 1706.03762)', url: 'https://arxiv.org/abs/1706.03762' },
  clark: { label: 'Clark et al., What Does BERT Look At? An Analysis of BERT\'s Attention (arXiv 1906.04341)', url: 'https://arxiv.org/abs/1906.04341' },
  xiao: { label: 'Xiao et al., Efficient Streaming Language Models with Attention Sinks (arXiv 2309.17453, v4)', url: 'https://arxiv.org/abs/2309.17453' },
  jain: { label: 'Jain and Wallace, Attention is not Explanation (arXiv 1902.10186, v3)', url: 'https://arxiv.org/abs/1902.10186' },
  kobayashi: { label: 'Kobayashi et al., Attention is Not Only a Weight: Analyzing Transformers with Vector Norms (arXiv 2004.10102, v2)', url: 'https://arxiv.org/abs/2004.10102' },
  olsson: { label: 'Olsson et al., In-context Learning and Induction Heads (Transformer Circuits, 2022)', url: 'https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html' },
  ioi: { label: 'Wang et al., Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small (arXiv 2211.00593, v1)', url: 'https://arxiv.org/abs/2211.00593' },
  hfQwen3: { label: 'Hugging Face Transformers v4.51.0: modeling_qwen3.py', url: 'https://github.com/huggingface/transformers/blob/v4.51.0/src/transformers/models/qwen3/modeling_qwen3.py' },
  qwen3Config: SC.qwen3Config,
};

export const WORK = {
  lead: 'Use this when you open an attention heatmap from a model and want to say what the head does.',
  rows: [
    { want: 'Get the weights from a Hugging Face model.', do: 'Load the model with `attn_implementation="eager"` and call it with `output_attentions=True`; read `outputs.attentions`, one tensor per layer.', check: 'Confirm every row sums to one and the upper triangle is zero before you trust a plot.' },
    { want: 'Say what shape a head has.', do: 'Compute a few numbers per head (entropy, weight on the previous token, weight on the first token, weight on the earlier-copy target) on prompts built to show the shape.', check: 'Compare with the same numbers on a flat head, so you know what no pattern looks like.' },
    { want: 'Avoid averaging away a pattern.', do: 'Look at single prompts first; when you average, group prompts by the property you care about (for example, the same repeat length).', check: 'If the average of peaked rows is flat, the head moves with the input.' },
    { want: 'Judge whether the head matters.', do: 'Do not stop at the picture. Weigh the weights by the length of the value vectors, then run a knock-out or patching test.', check: 'The test should change the output in the way your claim says.' },
  ],
};

export const DEEPER = [
  { title: 'Interpretability in the Wild (IOI circuit)', url: SOURCES.ioi.url, why: 'How named head classes, such as previous-token and name-mover heads, were found by knocking heads out and patching, not by looking.' },
  { title: 'In-context Learning and Induction Heads', url: SOURCES.olsson.url, why: 'The behavioural test for induction heads: a repeated run of random tokens.' },
  { title: 'Attention is Not Only a Weight', url: SOURCES.kobayashi.url, why: 'Why a weight needs the length of its value vector beside it, and what that does to the first-token column.' },
  { title: 'Efficient Streaming Language Models with Attention Sinks', url: SOURCES.xiao.url, why: 'Why most heads put weight on the first tokens, and what breaks when those tokens leave the cache.' },
];

export function quiz() {
  const s = story(), t = s.toy;
  return [
    { q: 'You print one head\'s attention for one prompt. What must be true of every row, and of the upper triangle?',
      a: `${FORMULA.row} (softmax), and the upper triangle is zero because a token cannot look at later ones (the causal mask). Our previous-token head: every row sums to ${f2(s.rowSum[3])}, and the upper triangle is all zero.` },
    { q: `In our toy the induction head has an entropy of ${f2(s.m.induction.entropy)} bits and the flat head ${f2(s.m.flat.entropy)}. Why is the induction head's entropy not far lower?`,
      a: `Only the rows that have an earlier copy are peaked (${s.copyRows} of ${t.N - 1}). The first copy has nothing to match, so those rows are flat. Scoring only the rows with a copy gives ${f2(s.m.induction.induction)}.` },
    { q: 'Why does the first-token column show up in so many heads?',
      a: `Softmax weights cannot all be zero, so a head with nothing to do must put its weight somewhere. Xiao et al. report that the model dumps it on the first tokens, whatever their meaning. Our first-token head puts ${pct(s.w0)} of its last row there.` },
    { q: `Three prompts give three induction rows, each peaking at ${f2(t.avg[0].max)}. What does their average show?`,
      a: `The peaks fall in different columns, so the average peaks at only ${f2(t.avgMax)} and looks flatter (${f2(t.avgEntropy)} bits against ${f2(t.oneEntropy[0])}). The head did not change; the average hid it.` },
    { q: 'A head puts most of its weight on the first token. Does it write a lot from that token?',
      a: `Not necessarily. With the first token's value at ${NORM.ratios[1]} of the others' length (an assumption), ${pct(s.contrib[1].weight)} of the weight carries about ${pct(s.contrib[1].share)} of the weighted length. Weight is only one of the two factors (Kobayashi et al.).` },
  ];
}
