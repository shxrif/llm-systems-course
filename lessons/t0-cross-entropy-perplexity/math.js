// Lesson 0.6, "Cross-entropy, perplexity and KL": the single source of truth for every fact and number.
// Facts: the saved files under sources/t0-cross-entropy-perplexity/ (README.txt says how each was saved) and the Qwen3-8B config.
// tests/check-t0-cross-entropy-perplexity.mjs finds every quote below, word for word, in its saved file.
import { fmtInt, SOURCES as SC } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
const D = 't0-cross-entropy-perplexity/';
const HF = D + 'hf-transformers-v4.57.0-perplexity.md', PT = D + 'pytorch-v2.9.0-torch-nn-modules-loss.py', HI = D + 'hinton-1503.02531.txt';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  ppl: ['Perplexity is defined as the exponentiated average negative log-likelihood of a sequence.', HF],
  pplCE: ['This is also equivalent to the exponentiation of the cross-entropy between the data and model predictions.', HF],
  pplUniform: ["Intuitively, it can be thought of as an evaluation of the model's ability to predict uniformly among the set of specified tokens in a corpus.", HF],
  pplTok: ["the tokenization procedure has a direct impact on a model's perplexity which should always be taken into consideration when comparing different models.", HF],
  ceTorch: ['This criterion computes the cross entropy loss between input logits and target.', PT],
  klTorch: ['The Kullback-Leibler divergence loss.', PT],
  klOrder: ['This differs from the standard mathematical notation', PT],
  distill1: ['The first objective function is the cross entropy with the soft targets', HI],
  distill2: ['The second objective function is the cross entropy with the correct labels.', HI],
};
export const say = (k) => Q[k][0];

const GH = 'https://github.com/';
export const SOURCES = {
  hfPpl: { label: 'Hugging Face Transformers v4.57.0 docs: Perplexity of fixed-length models', url: GH + 'huggingface/transformers/blob/v4.57.0/docs/source/en/perplexity.md' },
  torchLoss: { label: 'PyTorch v2.9.0, torch/nn/modules/loss.py (CrossEntropyLoss and KLDivLoss docstrings)', url: GH + 'pytorch/pytorch/blob/v2.9.0/torch/nn/modules/loss.py' },
  hinton: { label: 'Hinton, Vinyals and Dean, Distilling the Knowledge in a Neural Network (arXiv 1503.02531)', url: 'https://arxiv.org/abs/1503.02531' },
  qwen3Config: SC.qwen3Config,
};

// ---- the toy: one guess, four possible next words (ours, for teaching; not from any model) -------------------------------------
export const QW = { V: 151936 };                       // vocab_size in Qwen3-8B's config.json
export const WORDS = ['cat', 'dog', 'fish', 'bird'];
export const PROMPT = 'My favourite pet is a';
export const P = [0.5, 0.25, 0.125, 0.125];            // what really happens (the "truth" for this prompt)
export const MODELS = [
  { key: 'even', name: 'even guess', short: 'even', q: [0.25, 0.25, 0.25, 0.25] },
  { key: 'sensible', name: 'sensible guess', short: 'sensible', q: [0.4, 0.3, 0.2, 0.1] },
  { key: 'sure', name: 'sure and wrong', short: 'sure, wrong', q: [0.01, 0.01, 0.01, 0.97] },
];
export const SURPRISE_P = [0.5, 0.25, 0.125, 0.01];    // probabilities for the "surprise" table
export const LOGITS = [2, 1, 0, -1];                   // scores for the four words, as a model would output them
export const TRUE_WORD = 0;                            // the word that actually came: cat
export const TOKENS = { totalBits: 12, counts: [4, 12] };   // the same sentence cut into few or many tokens
export const SAMPLE = { n: 100000, seed: 7 };
export const RNG = { mul: 48271, mod: 2147483647 };    // Park-Miller, the same in the Python cell

const sum = (a) => a.reduce((s, x) => s + x, 0);
export const log2 = Math.log2;
export const surprise = (p) => -Math.log2(p);
export const entropy = (p) => sum(p.map((x) => x * surprise(x)));
export const crossEntropy = (p, q) => sum(p.map((x, i) => x * surprise(q[i])));
export const kl = (p, q) => sum(p.map((x, i) => (x > 0 ? x * Math.log2(x / q[i]) : 0)));
export const softmax = (z) => { const e = z.map((x) => Math.exp(x)); const t = sum(e); return e.map((x) => x / t); };
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);

export const FORMULA = {
  surprise: 'surprise = −log2(p)',
  ce: 'cross-entropy = Σ p(word) × surprise under q',
  entropy: 'entropy = cross-entropy of p with itself',
  kl: 'KL(p ‖ q) = cross-entropy(p, q) − entropy(p)',
  ppl: 'perplexity = 2 ^ (average surprise in bits)',
  nats: 'perplexity = e ^ (average surprise in nats)',
  logsm: 'loss = log-sum-exp(logits) − logit of the true word',
};
export const EXPR = {
  even: 'ln(151,936)',
  tok: '12 bits ÷ 4 tokens',
};
export const CMD = { loss: 'torch.nn.CrossEntropyLoss', kl: 'torch.nn.KLDivLoss(reduction="batchmean")', seed: 'x = x × 48271 mod 2147483647' };

// Park-Miller draws from P; the average surprise under each guess. The same loop is in the Python cell.
function sampled() {
  let x = SAMPLE.seed; const cum = []; let c = 0; P.forEach((p) => { c += p; cum.push(c); });
  const tot = MODELS.map(() => 0);
  for (let i = 0; i < SAMPLE.n; i++) {
    x = x * RNG.mul % RNG.mod;
    const u = x / RNG.mod; let w = cum.findIndex((v) => u < v); if (w < 0) w = P.length - 1;
    MODELS.forEach((m, j) => { tot[j] += surprise(m.q[w]); });
  }
  return tot.map((t) => t / SAMPLE.n);
}

export function story() {
  const H = entropy(P);
  const models = MODELS.map((m) => {
    const ce = crossEntropy(P, m.q);
    return { ...m, ce, kl: kl(P, m.q), klRev: kl(m.q, P), ppl: 2 ** ce, ceNats: ce * Math.LN2, loss: surprise(m.q[TRUE_WORD]) };
  });
  const surp = SURPRISE_P.map((p) => ({ p, bits: surprise(p) }));
  const q = softmax(LOGITS);
  const lse = Math.log(sum(LOGITS.map((x) => Math.exp(x))));
  const logit = { q, lseLoss: lse - LOGITS[TRUE_WORD], lossNats: -Math.log(q[TRUE_WORD]), lossBits: surprise(q[TRUE_WORD]), lse };
  const lnV = Math.log(QW.V), bitsV = Math.log2(QW.V);
  const tok = TOKENS.counts.map((n) => ({ n, perToken: TOKENS.totalBits / n, ppl: 2 ** (TOKENS.totalBits / n) }));
  const samp = sampled();
  const sens = models[1].q, terms = P.map((p, i) => ({ p, bits: surprise(sens[i]), prod: p * surprise(sens[i]) }));
  return { H, hPpl: 2 ** H, terms, natBits: 1 / Math.LN2, models, surp, logit, lnV, bitsV, tok, samp, words: WORDS.length, nats: Math.LN2, vocab: QW.V };
}

export const WORK = {
  lead: 'Use this when you read a training loss curve, compare language models by perplexity, or tune a model against a reference model.',
  rows: [
    { want: 'Read a loss number from a training run.', do: 'Find out whether it uses the natural log (nats, as PyTorch does) or log base two (bits), and whether it is a mean per token.', check: 'Compute the loss of an even guess over your vocabulary (the log of the vocabulary size) and compare: a model that has learned anything must score below it.' },
    { want: 'Compare two models by perplexity.', do: 'Use the same text, the same tokenizer and the same context window for both, then compare exp of the mean loss.', check: 'Cut the same text into more tokens and see that perplexity per token falls even though the text is unchanged.' },
    { want: 'Measure how far a changed model has moved from the original.', do: 'Compute the KL divergence of the new next-token distributions from the old ones on the same prompts. Mind the direction: swapping the two gives a different number.', check: 'The KL of a model against itself must be zero. If it is not, the two runs differ (dropout, a different dtype or a different prompt format).' },
    { want: 'Use PyTorch loss functions correctly.', do: 'Give CrossEntropyLoss raw logits and class indices (it applies log-softmax itself). Give KLDivLoss log-probabilities as its first argument and use reduction batchmean.', check: 'Rebuild the loss by hand on a four-word example and match the library to many decimals.' },
  ],
};

export const DEEPER = [
  { title: 'Perplexity of fixed-length models (Hugging Face)', url: SOURCES.hfPpl.url, why: 'The definition of perplexity, why it depends on the tokenizer, and how to compute it with a sliding window when the context is short.' },
  { title: 'torch/nn/modules/loss.py (PyTorch)', url: SOURCES.torchLoss.url, why: 'The exact formulas behind cross-entropy and KL loss, including argument order and which reduction is the true KL.' },
  { title: 'Distilling the Knowledge in a Neural Network (arXiv 1503.02531)', url: SOURCES.hinton.url, why: 'A paper that trains a small model on the full probability list of a big one, using cross-entropy with soft targets.' },
];

export function quiz() {
  const s = story(), m = s.models;
  return [
    { q: 'What is cross-entropy, in one sentence?',
      a: `The average surprise you feel when the real next word arrives, if you scored each word by the model's probability for it. In our toy the even guess scores ${f2(m[0].ce)} bits and the sensible guess ${f2(m[1].ce)} bits.` },
    { q: 'What is the lowest cross-entropy any guess can get in our toy, and why?',
      a: `${f2(s.H)} bits, the entropy of the real distribution. A guess equal to the truth scores exactly that, and every other guess scores more. Our toy's sure-and-wrong guess scores ${f2(m[2].ce)}.` },
    { q: 'How is KL divergence related to cross-entropy, and when is it zero?',
      a: `${FORMULA.kl}. The sensible guess has ${f3(m[1].ce)} − ${f3(s.H)} = ${f3(m[1].kl)} bits of extra surprise. It is zero only when the guess equals the truth.` },
    { q: `Our sensible guess has a cross-entropy of ${f2(m[1].ce)} bits. What perplexity is that, and what does it mean?`,
      a: `Perplexity is two to the power of the bits: ${f2(m[1].ppl)}. Read it as "as unsure as picking evenly among about ${f2(m[1].ppl)} words". The even guess over four words gives ${f2(m[0].ppl)}.` },
    { q: 'Qwen3-8B guesses evenly over its whole vocabulary. What is its loss and perplexity?',
      a: `Loss ${EXPR.even} = ${f2(s.lnV)} nats (${f2(s.bitsV)} bits) and perplexity ${fmtInt(QW.V)}, the vocabulary size (our arithmetic from its config.json). A trained model must do far better than this.` },
  ];
}
