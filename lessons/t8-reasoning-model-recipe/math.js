// Lesson 8.20b, "The full reasoning-model recipe": the single source of truth for every fact and number.
// Facts: the saved file under sources/t8-reasoning-model-recipe/ (README.txt says how it was saved): the DeepSeek-R1 paper, arXiv v1.
// tests/check-t8-reasoning-model-recipe.mjs finds every quote below, word for word, in that file.
// Two small demos are ours (a language-consistency reward on four made-up reasoning traces; rejection sampling over 100 made-up prompts with seeded random numbers).
// Their numbers come from a generator, not from a language model or a GPU.

export const CHECKED = '1 Dec 2026';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const r1 = (x) => Math.round(x * 10) / 10;            // one decimal place, for differences of published scores
export const RNG = { mul: 48271, mod: 2147483647 };          // Park-Miller, the same in the Python cell

// ---- published numbers (the test finds each in the saved paper) -----------------------------------------------------------------------
export const ZERO = { before: 15.6, after: 71.0, cons: 86.7, votes: 64, o1: 74.4, mini: 63.6 };            // R1-Zero, AIME 2024 (pass@1; cons@64 = majority vote over 64 samples)
export const DATA = { reasoning: 600000, general: 200000, total: 800000, epochs: 2 };                      // the supervised round after the first RL stage
export const EVAL = { temp: 0.6, topP: 0.95, maxTokens: 32768 };
// Table 4: AIME 2024 / GPQA Diamond / MATH-500 for DeepSeek-V3, OpenAI-o1-1217 and DeepSeek-R1 (pass@1)
export const T4 = [
  { name: 'AIME 2024', v3: 39.2, o1: 79.2, r1: 79.8 },
  { name: 'GPQA Diamond', v3: 59.1, o1: 75.7, r1: 71.5 },
  { name: 'MATH-500', v3: 90.2, o1: 96.4, r1: 97.3 },
];
// Table 5: distilled models, AIME 2024 pass@1 and MATH-500 pass@1 (the saved row text is checked by the test)
export const DIST = [
  { fam: 'Qwen', size: 1.5, aime: 28.9, math: 83.9 },
  { fam: 'Qwen', size: 7, aime: 55.5, math: 92.8 },
  { fam: 'Qwen', size: 14, aime: 69.7, math: 93.9 },
  { fam: 'Qwen', size: 32, aime: 72.6, math: 94.3 },
  { fam: 'Llama', size: 8, aime: 50.4, math: 89.1 },
  { fam: 'Llama', size: 70, aime: 70.0, math: 94.5 },
];
export const GPT4O = { aime: 9.3, math: 74.6 };
// Table 6: the same 32B size reached two ways (AIME 2024 pass@1, MATH-500 pass@1)
export const T6 = { qwq: { aime: 50.0, math: 90.6 }, rl: { aime: 47.0, math: 91.6 }, distill: { aime: 72.6, math: 94.3 }, steps: 10000, size: 32 };
export const BASES = ['Qwen2.5-Math-1.5B', 'Qwen2.5-Math-7B', 'Qwen2.5-14B', 'Qwen2.5-32B', 'Llama-3.1-8B', 'Llama-3.3-70B-Instruct'];

// ---- demo A: the language-consistency reward (ours) -------------------------------------------------------------------------------------
// A reasoning trace is a string of words, E = a word in the target language, Z = a word in another language.
// The paper says the language reward is the share of target-language words and that it is summed with the accuracy reward. It does not give the accuracy scale; we use 1 for right, 0 for wrong.
export const TRACES = [
  { name: 'right, clean', cot: 'EEEEEEEEEE', right: 1 },
  { name: 'right, mixed', cot: 'EEEEEZEEEZ', right: 1 },
  { name: 'right, very mixed', cot: 'EZZEZEZZEZ', right: 1 },
  { name: 'wrong, clean', cot: 'EEEEEEEEEE', right: 0 },
];
export const langShare = (cot) => [...cot].filter((c) => c === 'E').length / cot.length;
export const totalReward = (t) => t.right + langShare(t.cot);

// ---- demo B: rejection sampling (ours) ----------------------------------------------------------------------------------------------------
// 100 made-up prompts, ten at each pass rate q (the chance that one sample of the RL checkpoint is correct). Sample N per prompt, keep the correct ones.
// The paper does not say how many samples it draws per prompt, so N is a dial here.
export const RS = { q: [0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.95, 1], perQ: 10, ns: [1, 4, 16], seed: 7, easyFrom: 0.9 };
const makeRng = (seed) => { let x = seed; return () => { x = (x * RNG.mul) % RNG.mod; return x; }; };
export const coverOne = (q, n) => 1 - Math.pow(1 - q, n);        // chance that at least one of n samples is correct
function simulate(n) {
  const nxt = makeRng(RS.seed);
  let covered = 0, kept = 0;
  for (const q of RS.q) for (let p = 0; p < RS.perQ; p++) {
    let k = 0;
    for (let i = 0; i < n; i++) if ((nxt() % 1000000) / 1000000 < q) k++;
    if (k > 0) covered++;
    kept += k;
  }
  return { covered, kept };
}

export function story() {
  const prompts = RS.q.length * RS.perQ;
  const rs = RS.ns.map((n) => {
    let cov = 0, kept = 0;
    for (const q of RS.q) { cov += RS.perQ * coverOne(q, n); kept += RS.perQ * n * q; }
    const sim = simulate(n);
    return { n, draws: prompts * n, cov, kept, simCovered: sim.covered, simKept: sim.kept, keptShare: kept / (prompts * n) };
  });
  const never = RS.q.filter((q) => q === 0).length * RS.perQ;
  const easyMass = RS.q.filter((q) => q >= RS.easyFrom).reduce((a, q) => a + q, 0), allMass = RS.q.reduce((a, q) => a + q, 0);
  const easyPrompts = RS.q.filter((q) => q >= RS.easyFrom).length * RS.perQ;
  const traces = TRACES.map((t) => ({ ...t, lang: langShare(t.cot), total: totalReward(t) }));
  const worstRight = Math.min(...traces.filter((t) => t.right).map((t) => t.total));
  const bestWrong = Math.max(...traces.filter((t) => !t.right).map((t) => t.total));
  const dist = DIST.map((d) => ({ ...d, label: `${d.fam} ${d.size}B` }));
  return {
    zero: { ...ZERO, gain: r1(ZERO.after - ZERO.before), voteGain: r1(ZERO.cons - ZERO.after), belowO1: r1(ZERO.o1 - ZERO.after) },
    data: { ...DATA, sum: DATA.reasoning + DATA.general, reasoningShare: DATA.reasoning / DATA.total },
    eval: EVAL,
    t4: T4.map((t) => ({ ...t, gain: r1(t.r1 - t.v3) })),
    dist, gpt4o: GPT4O, nDist: DIST.length, nBases: BASES.length,
    t6: { ...T6, gap: r1(T6.distill.aime - T6.rl.aime), gapQwq: r1(T6.qwq.aime - T6.rl.aime) },
    traces, worstRight, bestWrong,
    rs, prompts, never, easyPrompts, easyShare: easyMass / allMass, rsQ: RS.q, perQ: RS.perQ, easyFrom: RS.easyFrom,
    stages: 4,
  };
}

// The lines the Python cell prints (the test compares them).
export function demoLines() {
  const s = story(), L = [];
  L.push(`R1-Zero, AIME 2024 pass@1: ${f1(s.zero.before)} -> ${f1(s.zero.after)} (gain ${f1(s.zero.gain)}); majority vote over ${s.zero.votes}: ${f1(s.zero.cons)} (gain ${f1(s.zero.voteGain)})`);
  L.push(`supervised round: ${EXPR.data}; reasoning share ${f2(s.data.reasoningShare)}; epochs ${s.data.epochs}`);
  s.t4.forEach((t) => L.push(`R1 against V3, ${t.name}: ${f1(t.v3)} -> ${f1(t.r1)} (gain ${f1(t.gain)})`));
  s.dist.forEach((d) => L.push(`distilled ${d.label}: AIME ${f1(d.aime)}, MATH-500 ${f1(d.math)}`));
  L.push(`32B size, AIME: RL only ${f1(s.t6.rl.aime)}, distilled ${f1(s.t6.distill.aime)}, gap ${f1(s.t6.gap)}`);
  L.push('language reward (accuracy is 1 for right, 0 for wrong; language = share of target-language words):');
  s.traces.forEach((t) => L.push(`  ${t.name}: language ${f2(t.lang)}, total ${f2(t.total)}`));
  L.push(`  lowest right ${f2(s.worstRight)}, highest wrong ${f2(s.bestWrong)}`);
  L.push(`rejection sampling, ${s.prompts} prompts, pass rates ${RS.q.map(f2).join(' ')} (${s.perQ} prompts each):`);
  s.rs.forEach((r) => L.push(`  ${r.n} per prompt: prompts with a correct sample ${r.cov.toFixed(1)} (simulated ${r.simCovered}), kept samples ${r.kept.toFixed(1)} of ${r.draws} (simulated ${r.simKept})`));
  L.push(`  prompts that can never give data: ${s.never}; share of kept samples from the ${s.easyPrompts} easiest prompts: ${f2(s.easyShare)}`);
  return L;
}

// ---- formatting ---------------------------------------------------------------------------------------------------------------------
export const FORMULA = {
  lang: 'language reward = target-language words ÷ all words in the reasoning',
  total: 'reward = accuracy reward + language reward',
  cover: 'chance a prompt gives at least one correct sample = 1 − (1 − q)^N',
  kept: 'expected kept samples = N × the sum of q over all prompts',
};
export const CMD = {
  think: '<think> reasoning process here </think> <answer> answer here </answer>',
};
export const EXPR = {
  gain: `${f1(ZERO.after)} − ${f1(ZERO.before)} = ${f1(r1(ZERO.after - ZERO.before))}`,
  data: `${fmtInt(DATA.reasoning)} + ${fmtInt(DATA.general)} = ${fmtInt(DATA.reasoning + DATA.general)}`,
  gap: `${f1(T6.distill.aime)} − ${f1(T6.rl.aime)} = ${f1(r1(T6.distill.aime - T6.rl.aime))}`,
};

// ---- quotes: [text, file under sources/] ----
const D = 't8-reasoning-model-recipe/', R = D + 'deepseek-r1-2501.12948v1.txt';
export const Q = {
  fourStages: ['The pipeline consists of four stages', R],
  twoTwo: ['The pipeline incorporates two RL stages aimed at discovering improved reasoning patterns and aligning with human preferences, as well as two SFT stages', R],
  zeroGoal: ['Our goal is to explore the potential of LLMs to develop reasoning capabilities without any supervised data', R],
  zeroBase: ['we use DeepSeek-V3-Base as the base model and employ GRPO', R],
  ruleBased: ['we adopt a rule-based reward system that mainly consists of two types of rewards', R],
  noNeural: ['we find that the neural reward model may suffer from reward hacking in the large-scale reinforcement learning process', R],
  template: ['We intentionally limit our constraints to this structural format, avoiding any content-specific biases', R],
  longer: ['DeepSeek-R1-Zero naturally learns to solve reasoning tasks with more thinking time.', R],
  aha: ['learns to allocate more thinking time to a problem by reevaluating its initial approach', R],
  drawback: ['DeepSeek-R1-Zero struggles with challenges like poor readability, and language mixing.', R],
  coldFew: ['we collect thousands of cold-start data to fine-tune the DeepSeek-V3-Base as the starting point for RL', R],
  coldWhy: ['to prevent the early unstable cold start phase of RL training from the base model', R],
  readable: ['we design a readable pattern that includes a summary at the end of each response and filters out responses that are not reader-friendly', R],
  langReward: ['we introduce a language consistency reward during RL training, which is calculated as the proportion of target language words in the CoT', R],
  langCost: ['ablation experiments show that such alignment results in a slight degradation', R],
  langSum: ['by directly summing them to form the final reward', R],
  reject: ['For each prompt, we sample multiple responses and retain only the correct ones.', R],
  judge: ['some of which use a generative reward model by feeding the ground-truth and model predictions into DeepSeek-V3 for judgment', R],
  retrain: ['and then retrain the DeepSeek-V3-Base model', R],
  afterSft: ['After fine-tuning with the new data, the checkpoint undergoes an additional RL process, taking into account prompts from all scenarios.', R],
  general: ['For general data, we resort to reward models to capture human preferences in complex and nuanced scenarios.', R],
  helpful: ['For helpfulness, we focus exclusively on the final summary', R],
  harmless: ['For harmlessness, we evaluate the entire response of the model, including both the reasoning process and the summary', R],
  noRl: ['For distilled models, we apply only SFT and do not include an RL stage', R],
  rlLater: ['we found that applying RL to these distilled models yields significant further gains', R],
  vsRl: ['distilling more powerful models into smaller ones yields excellent results, whereas smaller models relying on the large-scale RL mentioned in this paper require enormous computational power and may not even achieve the performance of distillation', R],
  beyond: ['advancing beyond the boundaries of intelligence may still require more powerful base models and larger-scale reinforcement learning', R],
  prmDefine: ['it is challenging to explicitly define a fine-grain step in general reasoning', R],
  prmHack: ['once a model-based PRM is introduced, it inevitably leads to reward hacking', R],
  mcts: ['token generation presents an exponentially larger search space', R],
  notBroken: ['this does not imply that these approaches are incapable of developing effective reasoning models', R],
  greedy: ['using greedy decoding to evaluate long-output reasoning models results in higher repetition rates and significant variability across different checkpoints', R],
  fewShot: ['Few-shot prompting consistently degrades its performance', R],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  r1: { label: 'DeepSeek-AI, DeepSeek-R1 (arXiv 2501.12948, version v1: the four stages in section 2.3, R1-Zero in 2.2, distillation in 2.4 and 4.1, failed attempts in 4.2)', url: 'https://arxiv.org/abs/2501.12948' },
  dsmath: { label: 'Shao et al., DeepSeekMath (where GRPO was introduced)', url: 'https://arxiv.org/abs/2402.03300' },
  hf: { label: 'Hugging Face LLM course, chapter 12: Understanding the DeepSeek R1 paper', url: 'https://huggingface.co/learn/llm-course/chapter12/3' },
};

export const WORK = {
  lead: 'Use this when you plan a post-training run that should end in a model that thinks before it answers, or when you read a new model report and want to place each stage.',
  rows: [
    { want: 'Start from what your base model already does.', do: 'Sample a few hundred answers from the base model on your hardest tasks and read ten of them.', check: 'If the answers are unreadable or mix languages, plan a small supervised start before reinforcement learning. The paper did this for exactly that reason.' },
    { want: 'List the tasks that have a checkable answer.', do: 'Write the rule for each one (compare a number, run tests) and run it by hand on a few right, wrong and oddly written answers.', check: 'Our reading: the reward can only teach what the rule can see. Tasks without a rule need a judge model, and that brings back the hacking risk that the lesson on rewards that get hacked covers.' },
    { want: 'Treat rejection sampling as a filter you can count.', do: 'For each prompt, log how many samples were correct and how many prompts gave none.', check: 'Prompts that never give a correct sample add no data. A kept set that is mostly easy prompts will teach less than its size suggests.' },
    { want: 'Decide whether to train or to distill.', do: 'If a stronger model already exists, compare a supervised run on its filtered outputs with a reinforcement learning run at your size, on the same held-out tests.', check: 'The paper found distillation far ahead at one size, with one run of each. Check it on your own tasks before you rely on it.' },
    { want: 'Keep one fixed evaluation recipe.', do: 'Fix the sampling temperature, the top-p value and the length cap, and score several samples per question.', check: 'The paper says greedy decoding gave more repetition and more spread between checkpoints. Scores from different recipes are not comparable.' },
  ],
};

export const DEEPER = [
  { title: 'DeepSeek reasoning paper', url: SOURCES.r1.url, why: 'The whole recipe in one place: the pure reinforcement learning model, the four stages, the data sizes, distillation and the attempts that failed.' },
  { title: 'DeepSeekMath paper', url: SOURCES.dsmath.url, why: 'Where GRPO comes from, the algorithm every reinforcement learning stage of the recipe uses.' },
  { title: 'LLM course: the reasoning paper', url: SOURCES.hf.url, why: 'A plain walk through the same paper, with the stages and the rewards explained step by step.' },
];

export function quiz() {
  const s = story(), a = s.rs[1], c = s.rs[2];
  return [
    { q: 'What are the four stages of the DeepSeek-R1 pipeline, in order?',
      a: `A supervised start on a small set of long chains of thought (cold start); reinforcement learning on tasks with checkable answers; rejection sampling from that checkpoint plus other data, then supervised training again from the base model; a last reinforcement learning stage on prompts of all kinds. The paper: "${say('twoTwo')}"` },
    { q: 'What did R1-Zero skip, and what did it gain and lack?',
      a: `It skipped every supervised stage: reinforcement learning started on the base model. AIME 2024 pass@1 rose from ${f1(s.zero.before)} to ${f1(s.zero.after)} (our arithmetic: ${EXPR.gain}). The paper also lists its drawback: "${say('drawback')}"` },
    { q: 'How many samples did the supervised round after the first reinforcement learning stage use, and where did they come from?',
      a: `About ${fmtInt(s.data.reasoning)} reasoning samples from rejection sampling and about ${fmtInt(s.data.general)} other samples, ${EXPR.data} (our arithmetic), for ${s.data.epochs} epochs, starting again from the base model.` },
    { q: `In our rejection-sampling toy with ${s.prompts} prompts, how many prompts can never give data, and what share of kept samples comes from the ${s.easyPrompts} easiest ones?`,
      a: `${s.never} prompts have a pass rate of zero, so no number of samples helps. The ${s.easyPrompts} easiest prompts give ${pct(s.easyShare)} of the kept samples. At ${a.n} samples per prompt about ${a.cov.toFixed(1)} prompts give something; at ${c.n}, about ${c.cov.toFixed(1)}. Our toy, not a language model.` },
    { q: 'At the same 32B size, which route scored higher on AIME 2024, reinforcement learning or distillation, and by how much?',
      a: `Distillation: ${f1(s.t6.distill.aime)} against ${f1(s.t6.rl.aime)} (our arithmetic: ${EXPR.gap}). The paper's own run of reinforcement learning on the 32B base took more than ${fmtInt(s.t6.steps)} steps. It is one run of each, so read it as one data point.` },
  ];
}
