// Lesson 2.8, "Train a tiny GPT": the single source of truth for every fact and number.
// Facts: saved files under sources/t2-train-tiny-gpt/ (its README.txt says how each was saved).
// tests/check-t2-train-tiny-gpt.mjs finds every quote below, word for word, in its saved file.
// The demo is ours: a table-lookup language model (not a transformer) trained with the same loop a GPT uses, in plain JS and plain Python.
import { fmtInt, SOURCES as SC } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '27 Nov 2026';
const D = 't2-train-tiny-gpt/';
const HF = D + 'hf-llm-course-ch7-6-causal-lm.txt', NG = D + 'nanogpt-train.py', QC = 'Qwen_Qwen3-8B-config.json';

// ---- the toy: letters a to e from a made-up chain in which the next letter depends on the last TWO letters --------------------
export const V = 5, N = 3000, NTR = 2400;              // letters, characters in all, characters used for training (the rest only checks)
export const SEED_DATA = 2027, SEED_BATCH = 7;          // Park-Miller seeds: x = x * 48271 % 2147483647
export const WMAX = 9, POW = 5;                         // each weight is (1 + draw % 9) ** 5: peaked, so the chain is learnable
export const B = 64, LR = 1, STEPS = 1000;              // batch size (positions per step), learning rate, number of steps
export const LOG = [0, 1, 10, 50, 100, 200, 500, 1000];
export const CONTEXTS = [1, 2, 3];                      // how many letters the model may look back at
export const QWEN_V = 151936;                           // vocab_size in the Qwen3-8B config
export const LETTERS = 'abcde';
const pm = (x) => (x * 48271) % 2147483647;

export function corpus() {
  let x = SEED_DATA; const rnd = () => (x = pm(x));
  const T = [];
  for (let a = 0; a < V * V; a++) { const w = []; for (let j = 0; j < V; j++) w.push((1 + (rnd() % WMAX)) ** POW); T.push(w); }
  const seq = [0, 1];
  while (seq.length < N) {
    const w = T[seq[seq.length - 2] * V + seq[seq.length - 1]];
    let k = rnd() % w.reduce((a, b) => a + b, 0), j = 0;
    while (k >= w[j]) { k -= w[j]; j++; }
    seq.push(j);
  }
  return { seq, train: seq.slice(0, NTR), val: seq.slice(NTR) };
}
// A sample is [row, target]: row is the last c letters read as a number in base V, target is the letter that follows.
export function samples(d, c) {
  const out = [];
  for (let i = 0; i + c < d.length; i++) { let r = 0; for (let k = 0; k < c; k++) r = r * V + d[i + k]; out.push([r, d[i + c]]); }
  return out;
}
const rowLoss = (W, r, y) => {
  const z = W.slice(r * V, r * V + V), m = Math.max(...z);
  return Math.log(z.reduce((a, b) => a + Math.exp(b - m), 0)) + m - z[y];
};
export const meanLoss = (W, ss) => ss.reduce((a, [r, y]) => a + rowLoss(W, r, y), 0) / ss.length;
// Gradient of the mean loss over a batch with respect to every table number: (softmax - one-hot) / batch size, added up per row.
export function batchGrad(W, batch) {
  const g = new Array(W.length).fill(0);
  for (const [r, y] of batch) {
    const z = W.slice(r * V, r * V + V), m = Math.max(...z), e = z.map((a) => Math.exp(a - m)), s = e.reduce((a, b) => a + b, 0);
    for (let j = 0; j < V; j++) g[r * V + j] += (e[j] / s - (j === y ? 1 : 0)) / batch.length;
  }
  return g;
}
// The best any table model can do on the training letters: each row answers with the counted share of what really followed it.
export function floorLoss(ss) {
  const cnt = new Map();
  for (const [r, y] of ss) { if (!cnt.has(r)) cnt.set(r, new Array(V).fill(0)); cnt.get(r)[y]++; }
  let t = 0;
  for (const [r, y] of ss) { const c = cnt.get(r); t -= Math.log(c[y] / c.reduce((a, b) => a + b, 0)); }
  return t / ss.length;
}
export function train(c, data = corpus()) {
  const S = samples(data.train, c), Sv = samples(data.val, c), W = new Array(V ** (c + 1)).fill(0);
  let x = SEED_BATCH; const rnd = () => (x = pm(x));
  const log = [];
  for (let step = 0; step <= STEPS; step++) {
    if (LOG.includes(step)) log.push({ step, train: meanLoss(W, S), val: meanLoss(W, Sv) });
    if (step === STEPS) break;
    const batch = []; for (let b = 0; b < B; b++) batch.push(S[rnd() % S.length]);
    const g = batchGrad(W, batch);
    for (let i = 0; i < W.length; i++) W[i] -= LR * g[i];
  }
  const last = log[log.length - 1];
  return { c, W, log, params: W.length, rows: V ** c, floor: floorLoss(S), perRow: S.length / V ** c, train: last.train, val: last.val, ppl: Math.exp(last.val) };
}

export function story() {
  const data = corpus(), runs = CONTEXTS.map((c) => train(c, data));
  const best = runs.reduce((a, b) => (b.val < a.val ? b : a));
  const lowFloor = runs.reduce((a, b) => (b.floor < a.floor ? b : a));
  const uni = Math.log(V);
  return {
    data, text: data.seq.slice(0, 40).map((i) => LETTERS[i]).join(''), valN: N - NTR,
    runs, best, lowFloor, uni, uniPpl: Math.exp(uni), qwenStart: Math.log(QWEN_V),
    one: { p: 1 / V, gTarget: 1 / V - 1, gOther: 1 / V, after: -LR * (1 / V - 1) },   // one sample, B = 1, scores all zero
    drop1: runs[0].log[0].train - runs[0].log[1].train,
    gap: runs.map((r) => ({ c: r.c, gap: r.val - r.train })),
  };
}

// ---- formatting ------------------------------------------------------------------------------------------------------------
export const f3 = (x) => x.toFixed(3);
export const FORMULA = { loss: 'loss = average of (-ln p of the true next letter)', ppl: 'perplexity = e^loss', grad: 'gradient of one row = softmax - one-hot', step: 'score = score - learning rate x gradient' };
export const EXPR = {
  uniform: `ln(${V}) = ${f3(Math.log(V))}`,
  qwenStart: `ln(${fmtInt(QWEN_V)}) = ${f3(Math.log(QWEN_V))}`,
  tableSize: (c) => `${V}^${c} contexts x ${V} letters = ${fmtInt(V ** (c + 1))} numbers`,
};

// ---- quotes: [text, file under sources/] ----
export const Q = {
  hfShift: ['the input sequence shifted by one to the right forms the labels, since the next token is the label for the current token.', HF],
  hfCollator: ['the data collator just copies the inputs to create the labels.', HF],
  hfHigh: ['Those are very high values for loss and perplexity', HF],
  hfDown: ['We can see in the logs that the loss went down steadily', HF],
  hfValid: ['we want to evaluate the model regularly on the validation set during training', HF],
  hfPerp: ['perplexity = torch.exp(loss)', HF],
  hfSchedule: ['We’ll use a cosine learning rate schedule with some warmup', HF],
  ngBatch: ['ix = torch.randint(len(data) - block_size, (batch_size,))', NG],
  ngY: ['y = torch.stack([torch.from_numpy((data[i+1:i+1+block_size]).astype(np.int64)) for i in ix])', NG],
  ngEst: ['# helps estimate an arbitrarily accurate loss over either split using many batches', NG],
  ngEval: ['model.eval()', NG],
  ngClip: ['torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)', NG],
  ngZero: ['optimizer.zero_grad(set_to_none=True)', NG],
  ngBack: ['scaler.scale(loss).backward()', NG],
  qwenVocab: ['"vocab_size": 151936', QC],
};
export const say = (k) => Q[k][0];

const SHA = '3adf61e154c3fe3fca428ad6bc3818b27a3b8291';
export const SOURCES = {
  hfCh7: { label: 'Hugging Face LLM course, chapter 7: Training a causal language model from scratch (saved 27 Nov 2026)', url: 'https://huggingface.co/learn/llm-course/en/chapter7/6' },
  nanogpt: { label: `karpathy/nanoGPT, train.py (commit ${SHA.slice(0, 8)})`, url: `https://github.com/karpathy/nanoGPT/blob/${SHA}/train.py` },
  qwen3Config: SC.qwen3Config,
};

export const WORK = {
  lead: 'Use this when you set up a first training run, or when a loss curve looks wrong and you need to know which part of the loop to check.',
  rows: [
    { want: 'Be sure the loop is wired right before spending compute.', do: 'Train on a tiny slice of your data until the loss is near zero. If it cannot fall there, the data, the labels or the update are wrong.', check: 'Print the loss of the very first step and compare it with the log of the vocabulary size.' },
    { want: 'Know whether the model is learning or memorising.', do: 'Hold some text out of training and measure it the same way, on a schedule. Watch both curves.', check: 'Plot training and held-out loss together; a growing gap means memorising.' },
    { want: 'Tell a bad model from a hard dataset.', do: 'Compare the loss with a simple baseline (always guess evenly, or use a count table) before judging the model.', check: 'Compute the baseline loss on the same held-out text and report the model against it.' },
    { want: 'Compare two runs fairly.', do: 'Fix the data order and the seed, change one thing, and compare held-out loss at equal steps and at equal tokens seen.', check: 'Run the same setting twice with the same seed and confirm the curves match.' },
  ],
};

export const DEEPER = [
  { title: 'Hugging Face course, causal language model from scratch', url: SOURCES.hfCh7.url, why: 'The same loop at real size: tokenise, cut into fixed windows, train a GPT-2 style model, and write the loop by hand.' },
  { title: 'nanoGPT train.py', url: SOURCES.nanogpt.url, why: 'One short file that holds batching, the loss, clipping, the optimizer step and the held-out evaluation, so you can read a whole training run top to bottom.' },
  { title: 'Qwen3-8B config.json', url: SOURCES.qwen3Config.url, why: 'The model file that names the vocabulary size, which sets the loss a fresh model starts from.' },
];

export function quiz() {
  const s = story(), r1 = s.runs[0], r2 = s.runs[1], r3 = s.runs[2];
  return [
    { q: `A fresh model gives all ${V} letters the same score. What loss should its very first step print, and why?`,
      a: `${EXPR.uniform}. With equal scores every letter gets probability 1/${V}, and the loss is minus the log of that probability. Our run prints ${f3(r1.log[0].train)}.` },
    { q: 'What is the label for each position in next-token training?',
      a: `The next letter in the same text. The course says "${say('hfShift')}" So no one has to write labels: the text is its own answer sheet.` },
    { q: `The context-${r1.c} table cannot get below ${f3(r1.floor)} on the training letters. Why does more training not help?`,
      a: `Because each row of the table can only answer with the share of what followed that one letter. Our arithmetic: the counted shares give ${f3(r1.floor)}, and our run reaches ${f3(r1.train)}. To go lower the model must look at more letters, as the context-${r2.c} table does (${f3(r2.floor)}).` },
    { q: `Context ${r3.c} has a lower training floor than context ${r2.c}, yet worse held-out loss. What is that?`,
      a: `Memorising. Context ${r3.c} has ${fmtInt(r3.params)} numbers against ${fmtInt(r2.params)} for context ${r2.c}, so each row sees fewer examples (${r3.perRow.toFixed(1)} against ${r2.perRow.toFixed(1)} per row). Held-out loss is ${f3(r3.val)} against ${f3(r2.val)}.` },
    { q: 'What does perplexity add to the loss?',
      a: `It is ${FORMULA.ppl}: the number of equally likely choices the model acts as if it has. A fresh model on ${V} letters has perplexity ${f3(s.uniPpl)}; our best held-out run reaches ${f3(s.best.ppl)}.` },
  ];
}
