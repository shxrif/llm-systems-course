// Lesson 8.22, "Test-time compute": the single source of truth for every fact and number.
// Facts: the saved files under sources/t8-test-time-compute/ (README.txt says how each was saved).
// tests/check-t8-test-time-compute.mjs finds every quote below, word for word, in its saved file.
// The demo is a toy: 100 problems in five difficulty groups, one sampled reply each time, a checker or a verifier, seeded random numbers.
// Its numbers come from a generator, not from a language model or a GPU. The cost rows are our arithmetic on lesson 5.12's floor model.
import { SOURCES as SC, bytesPerToken, KV_DTYPES } from '../chunking/math.js';
import { M, G, CHAT, CTX } from '../specdec/math.js';
import { forward, fmtMs, fmtInt } from '../structured/math.js';

export { fmtMs, fmtInt };
export const CHECKED = '1 Dec 2026';
export const fmtGB = (b) => `${(b / 1e9).toFixed(1)} GB`;
export const fmtS = (s, d = 2) => `${s.toFixed(d)} s`;
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const f2 = (x) => x.toFixed(2);
export const RNG = { mul: 48271, mod: 2147483647 };       // Park-Miller, the same in the Python cell

// ---- the toy ------------------------------------------------------------------------------------------------------------------
// One sample from the model is right with chance p (its group's number). A wrong sample is one of four wrong answers with fixed weights.
// A checker (like unit tests) says right or wrong exactly. A verifier is a learned scorer: it accepts a right sample with chance TPR and a wrong one with chance FPR.
export const TOY = {
  names: ['easy', 'fairly easy', 'middle', 'hard', 'very hard'], p: [0.8, 0.5, 0.25, 0.1, 0.02], perBin: 20, reps: 50,
  wrong: [0.4, 0.3, 0.2, 0.1], tpr: 0.9, fpr: 0.1, ns: [1, 4, 16, 64], seed: 7,
};
export const METHODS = ['oracle', 'vote', 'verifier'];
export const METHOD_NAME = { oracle: 'any sample right (checker)', vote: 'majority vote', verifier: 'best of N by verifier' };
let toyMemo = null;
export function toy() {
  if (toyMemo) return toyMemo;
  let x = TOY.seed;
  const next = () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod; };
  const nMax = TOY.ns[TOY.ns.length - 1], B = TOY.p.length, total = TOY.perBin * TOY.reps;
  const right = TOY.p.map(() => TOY.ns.map(() => ({ oracle: 0, vote: 0, verifier: 0 })));
  for (let rep = 0; rep < TOY.reps; rep++) for (let b = 0; b < B; b++) for (let q = 0; q < TOY.perBin; q++) {
    const p = TOY.p[b], ans = [], acc = [];
    for (let k = 0; k < nMax; k++) {
      const u1 = next(), u2 = next();
      let a = 0;
      if (u1 >= p) {                                         // wrong: pick one of the four wrong answers by weight
        const r = (u1 - p) / (1 - p); let cum = 0; a = TOY.wrong.length;
        for (let j = 0; j < TOY.wrong.length; j++) { cum += TOY.wrong[j]; if (r < cum) { a = j + 1; break; } }
      }
      ans.push(a); acc.push(u2 < (a === 0 ? TOY.tpr : TOY.fpr));
    }
    TOY.ns.forEach((n, ni) => {
      const cell = right[b][ni], cnt = new Array(TOY.wrong.length + 1).fill(0), first = new Array(TOY.wrong.length + 1).fill(-1);
      let any = false, pick = -1;
      for (let k = 0; k < n; k++) {
        if (ans[k] === 0) any = true;
        cnt[ans[k]]++; if (first[ans[k]] < 0) first[ans[k]] = k;
        if (pick < 0 && acc[k]) pick = k;
      }
      let best = -1;
      for (let a = 0; a < cnt.length; a++) if (cnt[a] > 0 && (best < 0 || cnt[a] > cnt[best] || (cnt[a] === cnt[best] && first[a] < first[best]))) best = a;
      if (any) cell.oracle++;
      if (best === 0) cell.vote++;
      if ((pick < 0 ? ans[0] : ans[pick]) === 0) cell.verifier++;
    });
  }
  const rate = (b, ni, m) => right[b][ni][m] / total;
  const byBin = TOY.p.map((p, b) => ({ name: TOY.names[b], p, byN: TOY.ns.map((n, ni) => ({ n, cover: 1 - Math.pow(1 - p, n), oracle: rate(b, ni, 'oracle'), vote: rate(b, ni, 'vote'), verifier: rate(b, ni, 'verifier') })) }));
  const overall = TOY.ns.map((n, ni) => ({
    n, cover: byBin.reduce((s, r) => s + r.byN[ni].cover, 0) / B,
    oracle: byBin.reduce((s, r) => s + r.byN[ni].oracle, 0) / B, vote: byBin.reduce((s, r) => s + r.byN[ni].vote, 0) / B, verifier: byBin.reduce((s, r) => s + r.byN[ni].verifier, 0) / B,
  }));
  return (toyMemo = { byBin, overall, total, problems: TOY.perBin * B });
}

// ---- the second toy: pass@k for a base model and an RL-trained copy of it ------------------------------------------------------
// pass@k = the share of questions where at least one of k samples is right (the same as coverage above, with an exact checker).
// Our toy RL model is built to show the shape Yue et al. report, not to prove it: it makes the likely questions more likely
// (the odds of a right sample are multiplied) and it never samples a right answer on a question the base model almost never solves
// (a chance below the floor becomes zero). Same five groups as the first toy, its own seeded numbers.
export const RLTOY = { odds: 3, floor: 0.03, seed: 11 };
export const passAt = (k) => `pass@${k}`;
export const rlChance = (p) => (p < RLTOY.floor ? 0 : (p / (1 - p)) * RLTOY.odds / (1 + (p / (1 - p)) * RLTOY.odds));
let rlMemo = null;
export function rlStory() {
  if (rlMemo) return rlMemo;
  let x = RLTOY.seed;
  const next = () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod; };
  const ks = TOY.ns, kMax = ks[ks.length - 1], B = TOY.p.length, total = TOY.perBin * TOY.reps;
  const hit = TOY.p.map(() => ks.map(() => ({ base: 0, rl: 0 })));
  for (let rep = 0; rep < TOY.reps; rep++) for (let b = 0; b < B; b++) for (let q = 0; q < TOY.perBin; q++) {
    const pb = TOY.p[b], pr = rlChance(pb), first = { base: -1, rl: -1 };
    for (let k = 0; k < kMax; k++) {
      if (first.base < 0 && next() < pb) first.base = k;
      if (first.rl < 0 && next() < pr) first.rl = k;
    }
    ks.forEach((n, ki) => { if (first.base >= 0 && first.base < n) hit[b][ki].base++; if (first.rl >= 0 && first.rl < n) hit[b][ki].rl++; });
  }
  const byBin = TOY.p.map((p, b) => ({ name: TOY.names[b], p, rlP: rlChance(p), byK: ks.map((k, ki) => ({ k, base: hit[b][ki].base / total, rl: hit[b][ki].rl / total })) }));
  const rows = ks.map((k, ki) => ({ k, base: byBin.reduce((a, r) => a + r.byK[ki].base, 0) / B, rl: byBin.reduce((a, r) => a + r.byK[ki].rl, 0) / B }));
  const crossAt = rows.findIndex((r) => r.base > r.rl);
  const lost = byBin.filter((r) => r.rlP === 0);
  return (rlMemo = { rows, byBin, crossAt, cross: crossAt < 0 ? null : rows[crossAt], first: rows[0], last: rows[rows.length - 1], lost });
}

// ---- the cost of N samples, on our running example (Qwen3-8B, one H100 SXM, lesson 5.12's floor) -----------------------------------
export const REPLY_TOKENS = CHAT.answer;                   // tokens in one reply (lesson 5.25's chat)
export const LONGER = [1, 4, 16];                         // a reply this many times longer (more thinking tokens)
export const BIG = 14;                                     // the paper's "14 times larger" comparison model
export const R_VALUES = [0.16, 0.79, 22];                 // the paper's three inference-to-pretraining token ratios
export const FLOPS_PER_PARAM = 2;                          // forward pass, per token (lesson 5.12)
export const matchMultiplier = (m, R) => m + (3 * (m - 1)) / R;   // the paper's FLOPs-matching factor, with D_pretrain / D_inference = 1 / R
export function story() {
  const t = toy(), params = M.weightBytes / KV_DTYPES.bf16.bytes, perTok = bytesPerToken(M, KV_DTYPES.bf16.bytes);
  const rows = TOY.ns.map((n) => {
    const step = forward(n, 1);
    return { n, step, replyS: step * REPLY_TOKENS, flops: n * REPLY_TOKENS * FLOPS_PER_PARAM * params, kvBytes: n * (CHAT.prompt + CHAT.answer) * perTok };
  });
  const one = rows[0], last = rows[rows.length - 1];
  const bigBytes = BIG * M.weightBytes;
  return {
    t, params, perTok, rows, one, last, stepGrowth: last.step / one.step, flopsGrowth: last.flops / one.flops,
    longer: LONGER.map((k) => ({ k, replyS: k * one.replyS, flops: k * one.flops })),
    big: { M: BIG, params: BIG * params, bytes: bigBytes, gpus: Math.ceil(bigBytes / G.bytes), fits: bigBytes <= G.bytes, flopsOne: BIG * one.flops, samplesEqual: BIG },
    match: R_VALUES.map((R) => ({ R, m: matchMultiplier(BIG, R) })),
    plain: one.step, ctx: CTX, weightBytes: M.weightBytes, gpuBytes: G.bytes, memLast: M.weightBytes + last.kvBytes, fitsLast: M.weightBytes + last.kvBytes <= G.bytes,
    hardRate: { right: t.byBin[3].p * TOY.tpr, wrong: (1 - t.byBin[3].p) * TOY.fpr },
    topWrong: (1 - t.byBin[4].p) * TOY.wrong[0],
    // a thinking budget on one chat: the floor time of its sequential steps, and the cache it fills (fixed-context floor, as above)
    budget: LONGER.map((k) => ({ k, tokens: k * REPLY_TOKENS, replyS: k * one.replyS, kvBytes: (CHAT.prompt + k * REPLY_TOKENS) * perTok })),
  };
}

// ---- quotes: [text, file under sources/] ----
const D = 't8-test-time-compute/';
const SN = D + 'arxiv-2408.03314.txt', CO = D + 'arxiv-2110.14168.txt', WA = D + 'arxiv-2203.11171.txt', LM = D + 'arxiv-2407.21787.txt', SAL = D + 'search-and-learn-04f78ed-README.md', YU = D + 'arxiv-2504.13837.txt', Q3 = D + 'arxiv-2505.09388.txt', OV = D + 'arxiv-2412.21187.txt';
export const Q = {
  snellMain: ['test-time compute can be used to outperform a 14 × larger model', SN],
  snellCond: ['on problems where a smaller base model attains somewhat non-trivial success rates', SN],
  snellSetup: ['we carry out experiments on the challenging MATH [ 13 ] benchmark using PaLM-2 [ 3 ] models specifically fine-tuned', SN],
  snell4x: ['we can improve the efficiency of test-time compute scaling by more than 4 × compared to a best-of-N baseline', SN],
  snellHard: ['with the most challenging questions, we observe very little benefits from scaling up test-time compute', SN],
  snellLoad: ['on the harder questions or in settings with a higher inference load', SN],
  snellBeam: ['beam-search is more effective on harder questions and at lower compute budgets, whereas best-of-N is more effective on easier questions and at higher budgets', SN],
  snellSeq: ['easier questions benefit from purely sequential test-time compute, whereas harder questions often perform best with some ideal ratio of sequential to parallel compute', SN],
  chkRate: ['To determine pretraining FLOPs, use use the common approximation X=6ND_{\\text{pretrain}}', SN],
  chkInf: ['and for inference FLOPs, we use Y=2ND_{\\text{inference}}', SN],
  chkMult: ['we can multiply the smaller model\'s inference compute by a factor of M+3\\left(\\frac{D_{\\text{pretrain}}}{D_{\\text{inference}}}\\right)(M-1)', SN],
  chkR: ['We conduct comparisons for 3 different values of R: 0.16 ( R&lt;&lt;1 ), 0.79 ( R\\sim 1 ), and 22', SN],
  chkRdef: ['We refer to the inverse of this ratio as R (e.g. \\frac{D_{\\text{inference}}}{D_{\\text{pretrain}}} )', SN],
  cobbeVerifier: ['At test time, we generate many candidate solutions and select the one ranked highest by the verifier.', CO],
  cobbe30: ['6B verification slightly outperforms a finetuned 175B model, thereby offering a boost approximately equivalent to a 30x model size increase', CO],
  selfCons: ['samples a diverse set of reasoning paths instead of only taking the greedy one, and then selects the most consistent answer by marginalizing out the sampled reasoning paths', WA],
  selfIdea: ['a complex reasoning problem typically admits multiple different ways of thinking leading to its unique correct answer', WA],
  coverage: ['coverage – the fraction of problems that are solved by any generated sample', LM],
  passk: ['In coding settings, our definition of coverage is equivalent to the commonly-used pass@k metric', LM],
  oracle: ['For GSM8K and MATH, coverage corresponds to using an oracle verifier that checks if any sample “passes” by outputting the correct final answer.', LM],
  swe: ['the fraction of issues solved with DeepSeek-Coder-V2-Instruct increases from 15.9% with one sample to 56% with 250 samples, outperforming the single-sample state-of-the-art of 43%', LM],
  plateau: ['common methods for picking from a sample collection (majority voting and reward models) plateau beyond several hundred samples and fail to fully scale with the sample budget', LM],
  yueGap: ['RLVR-trained models outperform their base models at smaller values', YU],
  yueLarge: ['base models achieve higher pass@ k score when k is large', YU],
  yuePassk: ['The pass@ k value for this question is 1 if at least one of the k samples passes verification; otherwise, it is 0.', YU],
  yueNew: ['current training rarely elicit fundamentally new reasoning patterns', YU],
  yueBound: ['the reasoning capabilities of RLVR-trained models remain bounded by those of their base models', YU],
  yueSetup: ['we experiment with multiple LLM families, primarily Qwen2.5 (7B/14B/32B base variants)', YU],
  yueReward: ['train zero-RL models using GRPO on GSM8K and the MATH training set, with correctness reward only', YU],
  yueMinerva: ['on the Minerva benchmark with a 32B-sized model, the base model outperforms the RL-trained model by approximately 9% at k=128', YU],
  yueDistill: ['distillation can introduce new reasoning patterns from the teacher', YU],
  yueLimit: ['our analysis is constrained by the fact that many of the most capable models and training pipelines remain proprietary', YU],
  q3Halt: ["when the length of the model's thinking reaches a user-defined threshold, we manually halt the thinking process and insert the stop-thinking instruction", Q3],
  q3Stop: ['Considering the limited time by the user, I have to give the solution based on the thinking directly now.', Q3],
  q3Emerge: ['this ability is not explicitly trained but emerges naturally as a result of applying Thinking Mode Fusion', Q3],
  q3Setup: ['we adjust the allocated thinking budget on four benchmarks across Mathematics, Coding, and STEM domains', Q3],
  q3Fig: ['Performance of Qwen3-235B-A22B with respect to the thinking budget', Q3],
  q3Scale: ['Qwen3 demonstrates scalable and smooth performance improvements correlated to the allocated thinking budget', Q3],
  q3Cap: ["if we further extend the output length beyond 32K, the model's performance is expected to improve further", Q3],
  ovModels: ['We mainly investigate two widely recognized o1-like models featuring a visible thinking process: Qwen-QwQ-32B-Preview ( Qwen, 2024 ) and DeepSeek-R1', OV],
  ovConv: ['we include two representative conventional LLMs: Llama-3.3-70B-Instruct and Qwen2.5-Math-72B-Instruct', OV],
  ovExtra: ['they tend to expend excessive compute (in terms of tokens or thinking rounds) on questions that are exceptionally simple or for which the answer is already evident', OV],
  ovQuestion: ['what is the answer of 2 plus 3?', OV],
  ovTokens: ['On average, o1-like models consumed 1,953% more tokens than conventional models to reach the same answer.', OV],
  ovAcc: ['contribute minimally to improving accuracy', OV],
  ovSimple: ['occur more frequently with simple problems', OV],
  ovTrend: ['o1-like models tend to generate more solutions for easier test sets', OV],
  salMethods: ['Three algorithms are currently supported: Best-of-N, beam search, and Diverse Verifier Tree Search (DVTS).', SAL],
  salSearch: ['guide LLMs to search for solutions to "verifiable problems" (math, code) by using a stepwise or process reward model to score each step.', SAL],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  snell: { label: 'Snell et al., Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters (arXiv 2408.03314)', url: 'https://arxiv.org/abs/2408.03314' },
  cobbe: { label: 'Cobbe et al., Training Verifiers to Solve Math Word Problems (arXiv 2110.14168)', url: 'https://arxiv.org/abs/2110.14168' },
  wang: { label: 'Wang et al., Self-Consistency Improves Chain of Thought Reasoning in Language Models (arXiv 2203.11171)', url: 'https://arxiv.org/abs/2203.11171' },
  brown: { label: 'Brown et al., Large Language Monkeys: Scaling Inference Compute with Repeated Sampling (arXiv 2407.21787)', url: 'https://arxiv.org/abs/2407.21787' },
  yue: { label: 'Yue et al., Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model? (arXiv 2504.13837)', url: 'https://arxiv.org/abs/2504.13837' },
  sal: { label: 'Hugging Face, Search and Learn (README at commit 04f78ed): recipes for test-time compute with open models', url: 'https://github.com/huggingface/search-and-learn/blob/04f78ed7902bb5844a9fd7d265a3f58254434a11/README.md' },
  qwen3Report: { label: 'Qwen Team, Qwen3 Technical Report (arXiv 2505.09388)', url: 'https://arxiv.org/abs/2505.09388' },
  chen: { label: 'Chen et al., Do NOT Think That Much for 2+3=? On the Overthinking of o1-Like LLMs (arXiv 2412.21187)', url: 'https://arxiv.org/abs/2412.21187' },
  qwen3Config: SC.qwen3Config, h100: SC.h100, h100Smi: SC.h100Smi, playbook: SC.playbook,
};

export const CMD = { tag: 'ANSWER: <number>' };
export const FORMULA = {
  cover: '1 − (1 − p)^N',
  match: 'M + 3 × (M − 1) × (pretraining tokens ÷ inference tokens)',
  flops: 'FLOPs ≈ 2 × parameters × tokens',
};
export const EXPR = {
  cost: `${TOY.ns[TOY.ns.length - 1]} samples × ${REPLY_TOKENS} tokens × 2 × ${fmtInt(M.weightBytes / KV_DTYPES.bf16.bytes)} weights`,
  big: `${BIG} × ${fmtGB(M.weightBytes)}`,
};

export const WORK = {
  lead: 'Use this when you can spend more compute per question at answer time and want to know which way of spending it pays.',
  rows: [
    { want: 'Find out if sampling can help at all.', do: 'Sample many replies per question from your model on a few hundred real questions, and mark each with your checker.', check: 'The share of questions with at least one right reply (coverage) is the ceiling for any way of picking. If it is close to the single-sample rate, more samples cannot help.' },
    { want: 'Pick the picker.', do: 'If you have an exact checker (tests, a maths answer), use it. If not, compare majority vote and a trained verifier on held-out questions.', check: 'A picker that wins on easy questions can lose on hard ones: report accuracy per difficulty group, not one average.' },
    { want: 'Compare against a bigger model fairly.', do: 'Match total compute, counting every sample, every reasoning token and the verifier, and name the engine and batch size you measured on.', check: 'Parallel samples add little wall-clock time but add compute and cache memory: report time and compute separately.' },
    { want: 'Spend per question, not per service.', do: 'Estimate difficulty first (for example from the pass rate of a few samples) and give hard-but-possible questions more samples than easy ones.', check: 'On questions the model almost never solves, extra samples were not worth it in the paper we cite: check your own hardest group.' },
    { want: 'Set a thinking budget.', do: 'Run the same questions at several caps on thinking length, with the same prompt and checker, and note where accuracy stops rising for each difficulty group. Add the decode time and cache for one chat at each cap.', check: 'The cap bounds the worst case for one chat, but it does not decide which question deserves more. Look at the easy group: if its answers do not change with a bigger cap, that thinking is waste.' },
    { want: 'Check what RL training added.', do: 'Sample the base model and the RL-trained model many times on the same questions, with the same prompt and the same checker, and plot pass@k for both.', check: 'If the base model catches up or leads at large k, the RL model is sharper but not broader. Say which models and which questions you tested: the paper we cite tested a few open models on maths, code and vision, not yours.' },
  ],
};

export const DEEPER = [
  { title: 'Snell et al., compute-optimal test-time scaling', url: SOURCES.snell.url, why: 'The main study: search against a verifier, revising answers, the difficulty groups, and the exchange rate with pretraining compute.' },
  { title: 'Brown et al., repeated sampling', url: SOURCES.brown.url, why: 'Coverage as samples grow, with coding and maths examples, and where voting and reward models stop helping.' },
  { title: 'Cobbe et al., verifiers for maths', url: SOURCES.cobbe.url, why: 'The paper that trained a verifier to rank many sampled solutions, and compared it with a larger model.' },
  { title: 'Yue et al., does RL add reasoning ability', url: SOURCES.yue.url, why: 'Compares base and RL-trained models at small and large numbers of samples, and the effect of distillation and of different RL methods.' },
  { title: 'Qwen Team, Qwen3 technical report', url: SOURCES.qwen3Report.url, why: 'How the thinking budget is built into one model: the stop-thinking instruction, and the curve of accuracy against budget for the largest model.' },
  { title: 'Chen et al., overthinking in long-reasoning models', url: SOURCES.chen.url, why: 'Measures how many tokens long-reasoning models spend on easy maths questions, and what the extra solutions add.' },
  { title: 'Hugging Face Search and Learn', url: SOURCES.sal.url, why: 'Open code and recipes for best-of-N, beam search and tree search with a process reward model.' },
];

export function quiz() {
  const s = story(), rl = rlStory(), t = s.t, hard = t.byBin[4], last = TOY.ns.length - 1, mid = t.byBin[2];
  return [
    { q: 'What is coverage, and why is it a ceiling?',
      a: `Coverage is the share of questions where at least one sample is right ("${say('coverage')}"). No way of picking can beat it, because a picker only chooses among the samples it has. In our toy it is ${pct(hard.byN[last].oracle)} for the very hard group at ${TOY.ns[last]} samples.` },
    { q: `In the very hard group, why does majority vote stay near ${pct(hard.byN[last].vote)} even with ${TOY.ns[last]} samples?`,
      a: `A right answer has chance ${pct(hard.p)} per sample, but the most common wrong answer has ${pct((1 - hard.p) * TOY.wrong[0])}. Votes pile up on the wrong answer. Voting needs the right answer to be the most common one.` },
    { q: 'A verifier accepts right samples and wrong ones at different rates. What does that do to best-of-N?',
      a: `At ${TOY.ns[last]} samples our verifier gets ${pct(mid.byN[last].verifier)} in the middle group, but ${pct(hard.byN[last].verifier)} in the very hard group, where it lets through far more wrong samples than right ones. The checker would reach ${pct(hard.byN[last].oracle)} there. The picker, not the sampling, is the limit.` },
    { q: `Is ${TOY.ns[last]} samples from Qwen3-8B as slow as ${TOY.ns[last]} times one sample?`,
      a: `No. On our floor model one step for ${TOY.ns[last]} chats in a batch takes ${fmtMs(s.last.step)} against ${fmtMs(s.one.step)} for one, ${times(s.stepGrowth)} the time, because the weights are read once for all. The compute is ${times(s.flopsGrowth, 0)}, and the cache memory grows with every sample. Our arithmetic, not a measurement.` },
    { q: `What does the paper's FLOPs match say about a model ${BIG} times bigger?`,
      a: `${FORMULA.match}. With the paper's three ratios of inference to pretraining tokens (${R_VALUES.join(', ')}) our arithmetic gives ${s.match.map((m) => times(m.m)).join(', ')}: the more you serve a model, the fewer extra samples the smaller model can afford before matching the bigger one.` },
    { q: `A base model and its RL-trained version are sampled many times with an exact checker. Which one is ahead at ${passAt(TOY.ns[0])}, and which at ${passAt(TOY.ns[last])}?`,
      a: `In Yue et al. the RL-trained model leads at small k and the base model catches up and passes it at large k ("${say('yueLarge')}"). Our toy shows the same shape by construction: ${pct(rl.first.rl)} against ${pct(rl.first.base)} at ${passAt(TOY.ns[0])}, ${pct(rl.last.rl)} against ${pct(rl.last.base)} at ${passAt(TOY.ns[last])}. Our reading: RL sharpened the sampling and did not widen what the model can reach.` },
  ];
}
