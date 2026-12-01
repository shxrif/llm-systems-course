// Lesson 2.20, "Mid-training": the single source of truth for every fact and number.
// Facts: the saved files under sources/t2-mid-training/ (its README.txt says how each was made) and sources/Qwen_Qwen3-8B-config.json.
// tests/check-t2-mid-training.mjs finds every quote below, word for word, in its saved file and recomputes the toy and the Qwen3-8B arithmetic.
import { fmtInt, SOURCES as SC } from '../chunking/math.js';
import { SOURCES as S211 } from '../t2-stretching-context/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';

// ---- Qwen3-8B (the running example of Track 2): the test reads these from config.json ----------------------------------------
export const CFG = { layers: 36, hidden: 4096, heads: 32, kvHeads: 8, headDim: 128, inter: 12288, vocab: 151936, theta: 1000000, maxPos: 40960 };
export const CARD = { nonEmbB: '6.95B' };                     // the model card's non-embedding parameter count, to compare with ours
export const LEN = { short: 4096, long: 32768, target: 131072 };   // Qwen report: 4,096 then 32,768; the model card's YaRN target

// ---- stage sizes as the sources print them (trillions of tokens) -------------------------------------------------------------
export const QWEN = { s1T: 30, s2T: 5, totalT: 36, ctx: [4096, 4096, 32768], abfFrom: 10000, abfTo: 1000000 };
export const SMOL = [
  { name: 'base', T: 8, ctx: 4096 }, { name: 'quality', T: 2, ctx: 4096 }, { name: 'decay', T: 1.1, ctx: 4096 },
];
export const LLAMA = { totalT: 15.6, annealM: 40, longB: 800, stages: 6, gsm: 24.0, math: 6.4 };
export const RB = { smol: [2, 5], tooBig: 10 };               // SmolLM3 RoPE base, in millions, as the playbook prints it
// SmolLM3 as the Hugging Face blog prints it (not the playbook): stage bounds in trillions of tokens, mix in percent of tokens.
export const SMB = {
  stages: [
    { name: 'stage 1, stable', fromT: 0, toT: 8, web: 85, code: 12, math: 3 },
    { name: 'stage 2, stable', fromT: 8, toT: 10, web: 75, code: 15, math: 10 },
    { name: 'stage 3, decay', fromT: 10, toT: 11.1, web: 63, code: 24, math: 13 },
  ],
  said: 11.2,                                                    // the blog's own total in its opening line; its stage bounds end at 11.1
  long: [{ fromK: 4, toK: 32, theta: 1.5, B: 50 }, { fromK: 32, toK: 64, theta: 5, B: 50 }],
  yarnK: 128, reasonB: 35, mergeSoup: 0.9, mergeMid: 0.1,
};
export function smbCalc() {                                   // our arithmetic on the blog's numbers
  const longB = SMB.long.reduce((a, x) => a + x.B, 0), endT = SMB.stages[SMB.stages.length - 1].toT;
  return { longB, endT, longShare: longB / (endT * 1000) };
}
export const MINI = { decayPct: 10, shortPct: 2.5 };

// ---- cost of one token, forward pass, multiply-adds only (our arithmetic) ----------------------------------------------------
// A token's matrix part: 2 FLOPs per weight it passes through (one multiply, one add). Its attention part: it scores and mixes every
// earlier position in every layer: 2 FLOPs for q.k and 2 for the weighted sum of v, per position, over heads x head size numbers.
export function params() {
  const A = CFG.heads * CFG.headDim, kv = CFG.kvHeads * CFG.headDim;
  const perLayer = CFG.hidden * A + 2 * CFG.hidden * kv + A * CFG.hidden + 3 * CFG.hidden * CFG.inter + 2 * CFG.headDim + 2 * CFG.hidden;
  const nonEmb = CFG.layers * perLayer + CFG.hidden, head = CFG.vocab * CFG.hidden;
  return { A, perLayer, nonEmb, head, matrix: nonEmb + head };
}
export const attnPerToken = (L) => 4 * CFG.layers * CFG.heads * CFG.headDim * ((L + 1) / 2);   // mean number of earlier positions in a full row is (L+1)/2
export function tokenCost(L) {
  const p = params(), dense = 2 * p.matrix, attn = attnPerToken(L), base = 2 * p.matrix + attnPerToken(LEN.short);
  return { L, dense, attn, total: dense + attn, share: attn / (dense + attn), ratio: (dense + attn) / base };
}

// ---- the toy: one number w that follows its data (a running average); a source "A" (plentiful, noisy, a little off) and "B" (clean) --
// Each step: w += lr * (x - w) with x drawn from the step's source. Truth is 1. Learning rate flat, then linear down to 0 (warmup-stable-decay shape).
export const RNG = { mul: 48271, mod: 2147483647 };       // Park-Miller, the same in the Python cell
export const TOY = { steps: 5000, decay: 1000, lr: 0.05, truth: 1, a: { mean: 0.9, sigma: 2 }, b: { mean: 1, sigma: 0.5 }, bEvery: 5, bSteps: 1000, trials: 200, seed: 7 };
export const RUNS = [
  { key: 'const', name: 'flat rate, A only', decay: false, src: () => 'a' },
  { key: 'wsd', name: 'decay, A only', decay: true, src: () => 'a' },
  { key: 'first', name: 'decay, B first', decay: true, src: (t) => (t < TOY.bSteps ? 'b' : 'a') },
  { key: 'spread', name: 'decay, B spread', decay: true, src: (t) => (t % TOY.bEvery === 0 ? 'b' : 'a') },
  { key: 'last', name: 'decay, B last', decay: true, src: (t) => (t >= TOY.steps - TOY.bSteps ? 'b' : 'a') },
];
const lrAt = (t, decay) => { const from = TOY.steps - TOY.decay; return decay && t >= from ? (TOY.lr * (TOY.steps - t)) / TOY.decay : TOY.lr; };
let toyMemo = null;
export function toy() {
  if (toyMemo) return toyMemo;
  let x = TOY.seed;
  const sq = Math.sqrt(12), u = new Array(TOY.steps);
  const acc = Object.fromEntries(RUNS.map((r) => [r.key, { sq: 0, sum: 0 }]));
  for (let k = 0; k < TOY.trials; k++) {
    for (let t = 0; t < TOY.steps; t++) { x = (x * RNG.mul) % RNG.mod; u[t] = x / RNG.mod; }
    for (const r of RUNS) {
      let w = 0;
      for (let t = 0; t < TOY.steps; t++) {
        const s = TOY[r.src(t)], v = s.mean + s.sigma * (u[t] - 0.5) * sq;
        w += lrAt(t, r.decay) * (v - w);
      }
      acc[r.key].sq += (w - TOY.truth) * (w - TOY.truth); acc[r.key].sum += w;
    }
  }
  const out = {};
  for (const r of RUNS) out[r.key] = { rms: Math.sqrt(acc[r.key].sq / TOY.trials), mean: acc[r.key].sum / TOY.trials };
  return (toyMemo = out);
}
export const bShare = () => TOY.bSteps / TOY.steps;

// ---- every number the lesson's story uses ------------------------------------------------------------------------------------
export function story() {
  const p = params(), c = { short: tokenCost(LEN.short), long: tokenCost(LEN.long), target: tokenCost(LEN.target) };
  const smolT = SMOL.reduce((a, x) => a + x.T, 0);
  return {
    p, c, toy: toy(), bShare: bShare(), smolT,
    qwen: { s2Share: QWEN.s2T / (QWEN.s1T + QWEN.s2T), lengthX: LEN.long / LEN.short },
    smol: SMOL.map((x) => ({ ...x, share: x.T / smolT })),
    llama: { oneIn: (LLAMA.totalT * 1e6) / LLAMA.annealM, share: LLAMA.annealM / (LLAMA.totalT * 1e6) },
  };
}

// The lines the Python cell prints, built here so the test can compare.
const pct1 = (v) => `${(v * 100).toFixed(1)}%`;
export function costLines() {
  const p = params();
  return [
    `non-embedding parameters: ${fmtInt(p.nonEmb)}; output layer: ${fmtInt(p.head)}`,
    ...[LEN.short, LEN.long, LEN.target].map((L) => { const c = tokenCost(L); return `context ${fmtInt(L)}: matrix part ${(c.dense / 1e9).toFixed(1)} GFLOP, attention part ${(c.attn / 1e9).toFixed(1)} GFLOP, attention share ${pct1(c.share)}, ${c.ratio.toFixed(2)}x the ${fmtInt(LEN.short)} cost`; }),
  ];
}
export function toyLines() {
  const t = toy();
  return RUNS.map((r) => `${r.name}: typical error ${t[r.key].rms.toFixed(3)}, average final value ${t[r.key].mean.toFixed(3)}`);
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const gflop = (x) => `${(x / 1e9).toFixed(1)} GFLOP`;
export const CMD = { rule: 'w = w + rate × (x − w)' };
export const FORMULA = { token: '2 × weights + 4 × layers × (heads × head size) × (positions seen)' };
export const EXPR = {
  attn: `4 × ${CFG.layers} layers × ${CFG.heads * CFG.headDim} × positions seen`,
  target: `${fmtInt(LEN.long)} × 4 = ${fmtInt(LEN.target)}`,
};

// ---- quotes: [text, file under sources/] ----
const D = 't2-mid-training/';
const PB = D + 'smol-training-playbook.txt', QR = D + 'arxiv-2505.09388.txt', GAO = D + 'arxiv-2410.02660.txt', LL = D + 'arxiv-2407.21783-llama3.txt', MC = D + 'arxiv-2404.06395-minicpm.txt', BL = D + 'hf-blog-smollm3.txt';
export const Q = {
  midName: ['means taking a base model and training it further on large amounts of domain-specific tokens before doing SFT.', PB],
  stages: ['Modern LLM pretraining typically involves multiple stages with different data mixtures, often followed by a final phase to extend context length.', PB],
  reactiveDef: ['Other interventions are reactive, driven by monitoring performance during training.', PB],
  reactive: ['in SmolLM2, when we found math and code performance lagging behind our targets, we curated entirely new datasets (FineMath and Stack-Edu) and introduced them mid-training.', PB],
  whenNot: ['less useful when the base model already has the skill', PB],
  smStage1: ['Stage 1—Base training (8T tokens, 4k context)', PB],
  smStage2: ['Stage 2—High-quality injection (2T tokens, 4k context)', PB],
  smStage3: ['Stage 3—LR decay with reasoning and Q&A data (1.1T tokens, 4k context)', PB],
  smWhy: ['Training on long contexts from the start is computationally expensive because attention mechanisms scale quadratically with sequence length.', PB],
  smFew: ['extending context with a few dozen to a hundred billion tokens toward the end of training, or during continual pretraining, is enough to reach good long context performance', PB],
  smSeq: ['we gradually extended the context in stages, giving the model time to adapt at each length before pushing further.', PB],
  smFresh: ['starting a fresh learning rate schedule for each stage over 50B tokens worked better than extending context during the last 100B tokens of the main decay phase.', PB],
  smTheta: ['we increased the RoPE base frequency (theta) to 2M, and when extending the context length from 32k to 64k we increased it to 5M.', PB],
  smTen: ['We found that using larger values, like 10M, slightly improved the RULER score but hurt some short context tasks, such as GSM8k, so we kept it at 5M', PB],
  smHelmet: ['we found the HELMET benchmark to be very noisy on base models', PB],
  smYarn: ['We found that using the 64k checkpoint gave better performance at 128k than using the 32k checkpoint', PB],
  qS1: ['trained on over 30 trillion tokens using a sequence length of 4,096 tokens.', QR],
  qS2: ['The models are further pre-trained with about 5T higher-quality tokens at a sequence length of 4,096 tokens. We also accelerate the learning rate decay during this stage.', QR],
  qS3: ['All models are pre-trained on hundreds of billions of tokens with a sequence length of 32,768 tokens.', QR],
  qMix: ['The long context corpus includes 75% of text between 16,384 to 32,768 tokens in length, and 25% of text between 4,096 to 16,384 in length.', QR],
  qAbf: ['we increase the base frequency of RoPE from 10,000 to 1,000,000 using the ABF technique', QR],
  qYarn: ['to achieve a four-fold increase in sequence length capacity during inference.', QR],
  qTotal: ['a large-scale dataset consisting of approximately 36 trillion tokens', QR],
  llAnneal: ['annealing (see Section 3.4.3) on small amounts of high-quality code and mathematical data can boost the performance of pre-trained models on key benchmarks.', LL],
  llGain: ['We find that annealing improved the performance of a pre-trained Llama 3 8B model on the GSM8k and MATH validation sets by 24.0% and 6.4%, respectively.', LL],
  ll405: ['However, the improvements on the 405B model are negligible', LL],
  llFinal: ['During pre-training on the final 40M tokens, we linearly annealed the learning rate to 0, maintaining a context length of 128K tokens.', LL],
  llMix: ['During this annealing phase, we also adjusted the data mix to upsample data sources of very high quality', LL],
  llAvg: ['we compute the average of model checkpoints (Polyak (1991) averaging) during annealing to produce the final pre-trained model.', LL],
  llNoBench: ['We do not include any training sets from commonly used benchmarks in our annealing data.', LL],
  llTotal: ['with 405B parameters on 15.6T tokens using a context window of 8K tokens.', LL],
  llLong: ['We do not train on long sequences earlier because the compute in self-attention layers grows quadratically in the sequence length.', LL],
  llSix: ['In Llama 3 405B pre-training, we increased context length gradually in six stages, starting from the original 8K context window and ending in the final 128K context window.', LL],
  llTokens: ['This long-context pre-training stage was performed using approximately 800B training tokens.', LL],
  llAdapt: ['whether (1) model performance on short-context evaluations has recovered completely', LL],
  mcDecay: ['having a decay of 10% of the total tokens is sufficient to achieve the best results, while a decay of 2.5% of total tokens falls short.', MC],
  mcPlan: ['During the annealing phase, we use diverse and high-quality knowledge and ability-oriented SFT data, mixed into the pre-training data.', MC],
  mcRepeat: ['If we do not predetermine a training step, we will repeat a small dataset throughout an ongoing pre-training process, which could lead to negative effects.', MC],
  gaoMix: ['code repositories and books are excellent sources of long data, but it is crucial to combine them with high-quality short-context data', GAO],
  gaoShort: ['Long-context abilities should not come at the expense of short-context performance', GAO],
  gaoLen: ['training with a sequence length beyond the evaluation length boosts long-context performance', GAO],
  bsStage1: ['Stage 1: Stable phase (0T → 8T tokens)', BL],
  bsStage2: ['Stage 2: Stable phase (8T → 10T tokens)', BL],
  bsStage3: ['Stage 3: Decay Phase (10T → 11.1T tokens)', BL],
  bsTotal: ['we train SmolLM3 on 11.2T tokens using a three-stage training strategy', BL],
  bsAfter: ['After the main pretraining we improved the model in a mid-training stage for long context and reasoning.', BL],
  bsLong: ['We sequentially extended the context window in two stages for 50B tokens each: first transitioning from 4k to 32k context with RoPE theta increased to 1.5M, then from 32k to 64k context with RoPE theta increased to 5M.', BL],
  bsNoPE: ['selectively removing rotary position embeddings from every 4th layer.', BL],
  bsNoData: ["upsampling specific long context data such as code repositories, books, and long web pages (beyond the naturally long samples in our mixture) didn't further boost performance on RULER and HELMET benchmarks.", BL],
  bsYarn: ['the model can handle up to 128k context (2x extension beyond the 64k training length).', BL],
  bsReason: ['Our mid-training dataset contained 35B tokens', BL],
  bsDrop: ['We traced this degradation back to the reasoning mid-training stage, where the focus on reasoning capabilities impacted long context performance.', BL],
  bsMerge: ['A linear merge with weights of 0.9 and 0.1 for the APO model soup and mid-training checkpoint, respectively, achieved the best performance.', BL],
  card: ['- Number of Paramaters (Non-Embedding): 6.95B', 't2-stretching-context/qwen3-8b-README.md'],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  smol: { label: 'Hugging Face, The Smol Training Playbook (live page, no version shown; chapter "Mid-Training")', url: 'https://huggingfacetb-smol-training-playbook.hf.space/' },
  qwen3: { label: 'Qwen Team, Qwen3 Technical Report (arXiv 2505.09388), section 3.2 Pre-training Stage', url: 'https://arxiv.org/abs/2505.09388' },
  llama3: { label: 'Llama Team, The Llama 3 Herd of Models (arXiv 2407.21783), sections 3.1.3 and 3.4', url: 'https://arxiv.org/abs/2407.21783' },
  minicpm: { label: 'Hu et al., MiniCPM (arXiv 2404.06395): the warmup-stable-decay schedule and its decay stage', url: 'https://arxiv.org/abs/2404.06395' },
  prolong: { label: 'Gao et al., How to Train Long-Context Language Models (Effectively) (arXiv 2410.02660)', url: 'https://arxiv.org/abs/2410.02660' },
  qwen3Config: SC.qwen3Config,
  smolBlog: { label: 'Hugging Face, SmolLM3: smol, multilingual, long-context reasoner (blog post, public page)', url: 'https://huggingface.co/blog/smollm3' },
  qwenCard: S211.qwenCard,
};

export const WORK = {
  lead: 'Use this when you plan a training run, or read a model report, and want to know what the last stages do.',
  rows: [
    { want: 'Read a model report for its stage plan.', do: 'Write down, for each stage, the token count, the sequence length, the data mix and where the learning rate stands.', check: 'If a report gives only the totals, say so; do not fill the gaps by guessing.' },
    { want: 'Plan a final stage on your best data.', do: 'Keep the best data out of the early stages, hold it back for the decay, and keep a few held-out checks on the old mix.', check: 'Run the final stage twice, once with and once without the new mix, on one fixed set of checks.' },
    { want: 'Add long context.', do: 'Train at the short length for most of the run, then raise the length in steps, with short documents mixed in, and raise the RoPE base with each step.', check: 'After each step, short-context scores must be back where they were before you continue.' },
    { want: 'Learn from a full recipe.', do: 'Lay the stages in a table: tokens, length, mix, RoPE base. Then mark which change came first and which later change might undo it.', check: 'Every cell is printed in the source; leave blank what it does not give.' },
    { want: 'Check the long stage worked.', do: 'Test at lengths up to the trained one with a task that cannot be answered from the first lines alone, and use the same tests before and after.', check: 'Repeat with a second seed: base models can give noisy long-context scores.' },
  ],
};

export const DEEPER = [
  { title: 'The Smol Training Playbook', url: SOURCES.smol.url, why: 'Its mid-training chapter lays out the three stages and the long-context steps of one small model, with the failures.' },
  { title: 'The Hugging Face small-model blog post', url: SOURCES.smolBlog.url, why: 'The whole recipe of one small open model: three stages with their mixes, two long-context steps, and the merge that repaired a later loss.' },
  { title: 'The Qwen technical report', url: SOURCES.qwen3.url, why: 'The pre-training section: three stages, their lengths, and the RoPE and YaRN settings for long text.' },
  { title: 'The Llama herd-of-models paper', url: SOURCES.llama3.url, why: 'How annealing was used both to lift scores and to judge small datasets, and the long-context schedule.' },
  { title: 'How to Train Long-Context Language Models (Effectively)', url: SOURCES.prolong.url, why: 'Ablations on the long-data mix, the training length and the check that short-context scores survive.' },
];

export function quiz() {
  const s = story(), t = s.toy;
  return [
    { q: 'Why do labs hold the best data back for the end of training instead of using it from the start?',
      a: `In our toy, the model follows its recent data. With the same ${fmtInt(TOY.bSteps)} clean samples, putting them first left a typical error of ${f3(t.first.rms)}, no better than decay with plain data (${f3(t.wsd.rms)}), and putting them last gave ${f3(t.last.rms)}. Our toy, one number, not a language model; a real model does not forget this neatly, and the Llama report says annealing lifted its small model, not its largest.` },
    { q: 'What does "anneal" mean here?',
      a: `Lower the learning rate, in a straight line to zero in Llama's final ${LLAMA.annealM}M tokens, while the data mix is changed to upsample very good data. In our toy, decay alone cut the typical error from ${f3(t.const.rms)} to ${f3(t.wsd.rms)}.` },
    { q: 'Why is long context a late, short stage?',
      a: `Attention work per token grows with the length. Our arithmetic for Qwen3-8B: a token costs ${times(s.c.long.ratio)} as much at ${fmtInt(LEN.long)} as at ${fmtInt(LEN.short)} (attention is ${pct(s.c.long.share, 0)} of it, against ${pct(s.c.short.share, 0)}). The reports use a few dozen to hundreds of billions of tokens for it.` },
    { q: 'What do the long-context steps check before moving on?',
      a: `That short-context scores have recovered completely and that long tests pass at the new length. In the Llama report that took ${LLAMA.stages} steps, from the original window to the final one. SmolLM3 raised the RoPE base in two steps and kept the second value, because a larger one hurt short tasks.` },
    { q: `Qwen3 went from ${fmtInt(LEN.short)} to ${fmtInt(LEN.long)} in training. How does it read ${fmtInt(LEN.target)}?`,
      a: `At inference, with YaRN (lesson 2.11): the report names a four-fold increase in length capacity, and ${EXPR.target}. The model was not trained at that length.` },
  ];
}
