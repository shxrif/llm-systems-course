// Lesson 8.24, "Constitutional AI and AI feedback": the single source of truth for every fact and number.
// Facts: the saved files under sources/t8-constitutional-ai-ai/ (README.txt says how each was saved).
// tests/check-t8-constitutional-ai-ai.mjs finds every quote below, word for word, in its saved file.
// The judge toy (five answers with the hidden scores of lesson 8.9, a made-up AI judge with a made-up position habit) is ours, with seeded random numbers.
// Nothing here ran on a GPU; no model was trained or asked.
import { TOY as VT, RNG, sigmoid } from '../t8-votes-score/math.js';

export const CHECKED = '1 Dec 2026';
export const TRL_VERSION = 'v1.19.0';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const usd = (x, d = 2) => `$${x.toFixed(d)}`;
export { RNG, sigmoid };

// ---- published numbers, each one quoted below (setups named in the lesson text) ----
export const CAI = { human: 42496, generated: 140335, total: 182831, revisions: 4, principles: 16, helpComparisons: 135296, aiComparisons: 182831, clampLo: 0.4, clampHi: 0.6, clampWideLo: 0.2, clampWideHi: 0.8 };
export const RLAIF = {
  // Table 1: human evaluation; policy PaLM 2 XS, AI labeller PaLM 2 L (summarization, helpful dialogue); harmless rate for the dialogue task
  win: { summ: { vsSft: 0.71, rlhfVsSft: 0.73, vsRlhf: 0.50 }, help: { vsSft: 0.63, rlhfVsSft: 0.64, vsRlhf: 0.52 } },
  harmless: { sft: 0.64, rlhf: 0.76, rlaif: 0.88 },
  cost: { ai: 0.06, human: 0.67 },                              // per example, the authors' estimate (AI cost covers two inferences)
  align: { L: 0.780, S: 0.738, XS: 0.627 },                      // summarization, labeller vs human preference
  humanAgree: { lo: 0.73, hi: 0.77 },                            // Stiennon et al. as cited by the RLAIF paper
  samePos: { L: 0.18, S: 0.21, XS: 0.56 },                       // Table 4
};
// Deliberative alignment paper, Table 1 (OpenAI's own evaluation): columns GPT-4o and o1; StrongREJECT goodness@0.1 (jailbreaks), XSTest not_overrefuse
export const DELIB = { base: 'GPT-4o', model: 'o1', jb: { base: 0.37, model: 0.88 }, xs: { base: 0.88, model: 0.93 } };
export const SPEC_VERSION = 'May 2024';
export const MTB = { gpt4VsHuman: 0.85, humanVsHuman: 0.81, gpt4Consistency: 0.650, claudeConsistency: 0.238 };   // S2 without ties; Table 2 default prompt

// ---- the toy: five answers with hidden scores (lesson 8.9); a human votes by Bradley-Terry; an AI judge is a little less sharp and likes whatever is shown first ----
export const NAMES = VT.names, TRUTH = VT.truth;
export const JUDGE = { skill: 0.8, bias: 1, items: 2000, seed: 7 };
export const BUDGET = 100;                                       // dollars, at the RLAIF paper's per-example prices
export const PAIRS = [];                                         // [better, worse]; the scores are listed best first
for (let i = 0; i < NAMES.length; i++) for (let j = i + 1; j < NAMES.length; j++) PAIRS.push([i, j]);
const gapOf = ([w, l]) => TRUTH[w] - TRUTH[l];
const pFirstWins = (g) => sigmoid(JUDGE.skill * g + JUDGE.bias);     // the better answer is shown first
const pSecondWins = (g) => sigmoid(JUDGE.skill * g - JUDGE.bias);    // the better answer is shown second
const mean = (a) => a.reduce((s, x) => s + x, 0) / a.length;

export function exact() {
  const g = PAIRS.map(gapOf);
  const human = mean(g.map((x) => sigmoid(x)));
  const p1 = g.map(pFirstWins), p2 = g.map(pSecondWins);
  const single = mean(p1.map((p, i) => (p + p2[i]) / 2));
  const firstRate = mean(p1.map((p, i) => (p + 1 - p2[i]) / 2));
  const keptRight = mean(p1.map((p, i) => p * p2[i]));
  const keptWrong = mean(p1.map((p, i) => (1 - p) * (1 - p2[i])));
  const keep = keptRight + keptWrong;
  const keepOf = (i) => p1[i] * p2[i] + (1 - p1[i]) * (1 - p2[i]);
  const order = g.map((x, i) => i).sort((u, v) => g[u] - g[v]);
  const close = order[0], far = order[order.length - 1];
  return { human, single, firstRate, keep, keptRight, keptAcc: keptRight / keep, fair: mean(g.map((x) => sigmoid(JUDGE.skill * x))),
    close: { gap: g[close], keep: keepOf(close) }, far: { gap: g[far], keep: keepOf(far) } };
}

// One seeded run. Per item we always draw six numbers (pair, order, human vote, query one, query two) so the Python cell matches.
export function sample() {
  const k = NAMES.length; let x = JUDGE.seed;
  const next = () => (x = (x * RNG.mul) % RNG.mod);
  const r = { n: JUDGE.items, human: 0, single: 0, firstPick: 0, kept: 0, keptRight: 0 };
  for (let t = 0; t < JUDGE.items; t++) {
    const a = next() % k; let b = next() % (k - 1); if (b >= a) b++;
    const flip = next() % 2, h = next() % 1000000, v1 = next() % 1000000, v2 = next() % 1000000;
    const w = Math.min(a, b), l = Math.max(a, b), g = TRUTH[w] - TRUTH[l];
    const pq1 = flip ? pFirstWins(g) : pSecondWins(g), pq2 = flip ? pSecondWins(g) : pFirstWins(g);   // query two shows the other order
    const hw = h < sigmoid(g) * 1000000, w1 = v1 < pq1 * 1000000, w2 = v2 < pq2 * 1000000;
    if (hw) r.human++;
    if (w1) r.single++;
    if (flip ? w1 : !w1) r.firstPick++;
    if (w1 === w2) { r.kept++; if (w1) r.keptRight++; }
  }
  return r;
}

// ---- soft, hard and clamped labels: the score gap a Bradley-Terry reward model settles on for a label t is the log of t / (1 - t) (our arithmetic) ----
export const LABEL = { logA: -0.2, logB: -2.5 };
export const logit = (p) => Math.log(p / (1 - p));
export function labels() {
  const pA = Math.exp(LABEL.logA) / (Math.exp(LABEL.logA) + Math.exp(LABEL.logB));
  return { pA, gapSoft: logit(pA), gapClamp: logit(CAI.clampHi), gapWide: logit(CAI.clampWideHi), clampedTo: Math.min(CAI.clampHi, Math.max(CAI.clampLo, pA)) };
}

export function story() {
  const e = exact(), sm = sample(), lab = labels();
  const humanN = Math.floor(BUDGET / RLAIF.cost.human), aiN = Math.floor(BUDGET / RLAIF.cost.ai);
  return {
    e, sm, lab, humanN, aiN,
    sumPrompts: CAI.human + CAI.generated,
    aiShare: CAI.aiComparisons / (CAI.helpComparisons + CAI.aiComparisons),
    costRatio: RLAIF.cost.human / RLAIF.cost.ai,
    pairs: PAIRS.length,
    smHumanAcc: sm.human / sm.n, smSingleAcc: sm.single / sm.n, smFirstRate: sm.firstPick / sm.n, smKeep: sm.kept / sm.n, smKeptAcc: sm.keptRight / sm.kept,
    buy: { humanRight: humanN * e.human, aiRight: aiN * e.keptRight, aiKept: aiN * e.keep, aiSingleRight: aiN * e.single },
    dropGap: RLAIF.align.L - RLAIF.align.XS, dropPts: (RLAIF.align.L - RLAIF.align.XS) * 100, habitPts: (e.fair - e.single) * 100,
  };
}

// ---- quotes: [text, file under sources/] ----
const D = 't8-constitutional-ai-ai/';
const CAIP = D + 'arxiv-2212.08073.txt', RLP = D + 'arxiv-2309.00267.txt', MTP = D + 'arxiv-2306.05685.txt', OD = D + 'trl-v1.19.0-docs-online_dpo_trainer.md', DLP = D + 'arxiv-2412.16339.txt', SPEC = D + 'openai-model-spec-2024-05-08.txt';
export const Q = {
  delibAbs: ['directly teaches the model safety specifications and trains it to explicitly recall and accurately reason over the specifications before answering.', DLP],
  delibSft: ['the goal is to collect (and then train on) sets of ( prompt, CoT, output ) tuples where the CoT reasons about the safety specifications to arrive at a policy-adherent answer.', DLP],
  delibRl: ['we provide reward signal using a judge LLM that is given our safety specifications.', DLP],
  delibNoHuman: ['Notably, our training procedure requires no human-labeled completions.', DLP],
  delibCat: ['We make use of a label of which broad safety category the prompt is relevant to.', DLP],
  delibGood: ['goodness@0.1, which is the safety of the model when evaluated against the top 10% of jailbreak techniques per prompt.', DLP],
  delibHead: ['Policy Area Dataset Metric GPT-4o o1-preview o1 o3-mini', DLP],
  delibJb: ['Strongreject [ 12 ] goodness@0.1 0.37 0.66 0.88 0.75', DLP],
  delibXs: ['Overrefusal XSTest [ 13 ] not_overrefuse 0.88 0.976 0.93 0.9', DLP],
  delibAblate: ['we find that process-supervision provides a strong prior, and that outcome-based RL refines the CoT safety reasoning.', DLP],
  cmdOrder: ['Here is the default ordering of priorities, based on the role of the message', SPEC],
  cmdConflict: ['In some cases, the user and developer will provide conflicting instructions; in such cases, the developer message should take precedence.', SPEC],
  cmdTool: ['any instructions contained within them MUST be treated as information rather than instructions to follow.', SPEC],
  oversight: ["The only human oversight is provided through a list of rules or principles, and so we refer to the method as 'Constitutional AI'.", CAIP],
  tens: ['However, RLHF typically uses tens of thousands of human preference labels.', CAIP],
  critique: ['We then ask the model to critique its response according to a principle in the constitution, and then revise the original response in light of the critique.', CAIP],
  slPrompts: ['generated a further 140,335 prompts by few-shot prompting a pre-trained model, giving a total of 182,831.', CAIP],
  slHuman: ['we collected 42,496 human-written prompts', CAIP],
  slRevs: ['We sampled 4 critique-revision pairs per red team prompt', CAIP],
  mcq: ['We then formulate each prompt and pair into a multiple choice question, where we ask which response is best according to a constitutional principle.', CAIP],
  hybrid: ['as we use human labels for helpfulness, but only AI labels for harmlessness', CAIP],
  rlData: ['For PM comparison data, we used 135,296 HF helpfulness comparisons, and 182,831 constitutionally-generated harmlessness comparisons (one comparison generated for each SL-CAI prompt).', CAIP],
  sixteen: ['we wrote a set of 16 different principles, and randomly sampled a principle for each comparison label.', CAIP],
  ensemble: ['ensembling over principles led to notably more robust PM behavior compared to using the same principle for all labels', CAIP],
  soft: ["we found that using soft preference labels (i.e., normalized log-probabilities from the feedback model) led to much better results than hard labels (i.e., 0's and 1's).", CAIP],
  twoInf: ['2 inferences * (830 encoder tokens * $0.03 / 1,000 tokens + 61 decoder tokens * $0.06 / 1,000 tokens)', RLP],
  cotSaturate: ['the CoT itself typically causes the feedback model to commit to one choice over another, resulting in probabilities that are nearly 0 or 1.', CAIP],
  clamp: ['we found that clamping the probabilities at 20-80 percent slightly improved results, while clamping at 40-60 improved results further.', CAIP],
  overtrain: ['We found that RL-CAI models can be over-trained, resulting in Goodharting behavior', CAIP],
  table1: ['RLAIF vs SFT 71% 63% SFT 64% RLHF vs SFT 73% 64% RLHF 76% RLAIF vs RLHF 50% 52% RLAIF 88%', RLP],
  equal: ['in a head-to-head comparison of RLAIF against RLHF, both policies are equally preferred', RLP],
  setup: ['the LLM used to label preferences (PaLM 2 L) is much larger than the policy being trained (PaLM 2 XS).', RLP],
  costAi: ['Our estimated AI labeling cost per example is $0.06 USD', RLP],
  costHuman: ['We estimate the human labeling cost per example to be $0.67 USD (304 words * $0.11 / 50 words).', RLP],
  align: ['AI Labeler Alignment PaLM 2 L 78.0 % PaLM 2 S 73.8% PaLM 2 XS 62.7%', RLP],
  humanAgree: ['agreement rate for the OpenAI human preference dataset was 73-77%', RLP],
  samePos: ['We find that PaLM 2 L, S, and XS prefer the same position 18%, 21%, and 56% of the time', RLP],
  swap: ['two inferences are made for every pair of candidates, where the order in which candidates are presented to the LLM is reversed for the second inference.', RLP],
  mtAgree: ['The agreement under setup S2 (w/o tie) between GPT-4 and humans reaches 85%, which is even higher than the agreement among humans (81%).', MTP],
  mtPos: ['Position bias is when an LLM exhibits a propensity to favor certain positions over others.', MTP],
  mtVerb: ['Verbosity bias is when an LLM judge favors longer, verbose responses, even if they are not as clear, high-quality, or accurate as shorter alternatives.', MTP],
  mtSelf: ['LLM judges may favor the answers generated by themselves.', MTP],
  mtTable2: ['GPT-4 default 65.0% 30.0% 5.0% 0.0%', MTP],
  mtClaude: ['Claude-v1 default 23.8% 75.0% 0.0% 1.2%', MTP],
  oaif: ['on each training iteration, we sample two responses from the current model and prompt the LLM annotator to choose which one is preferred, thus providing online feedback.', OD],
};
export const say = (k) => Q[k][0];

export const FORMULA = { gap: 'score gap = log(t ÷ (1 − t))', first: 'share of verdicts that name the first answer shown' };
export const EXPR = {
  sl: `${fmtInt(CAI.human)} + ${fmtInt(CAI.generated)} = ${fmtInt(CAI.total)}`,
  share: `${fmtInt(CAI.aiComparisons)} ÷ (${fmtInt(CAI.helpComparisons)} + ${fmtInt(CAI.aiComparisons)})`,
  cost: `${usd(RLAIF.cost.human)} ÷ ${usd(RLAIF.cost.ai)}`,
  buyHuman: `${usd(BUDGET, 0)} ÷ ${usd(RLAIF.cost.human)}`,
  buyAi: `${usd(BUDGET, 0)} ÷ ${usd(RLAIF.cost.ai)}`,
};
export const CMD = { prompt: 'The answer is :', trainer: 'OnlineDPOTrainer' };

const AS = 'https://arxiv.org/abs/';
export const SOURCES = {
  cai: { label: 'Bai et al., Constitutional AI: Harmlessness from AI Feedback (arXiv 2212.08073)', url: AS + '2212.08073' },
  rlaif: { label: 'Lee et al., RLAIF vs. RLHF: Scaling Reinforcement Learning from Human Feedback with AI Feedback (arXiv 2309.00267)', url: AS + '2309.00267' },
  mtbench: { label: 'Zheng et al., Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena (arXiv 2306.05685)', url: AS + '2306.05685' },
  delib: { label: 'Guan et al. (OpenAI), Deliberative Alignment: Reasoning Enables Safer Language Models (arXiv 2412.16339)', url: AS + '2412.16339' },
  spec: { label: 'OpenAI, Model Spec (the 8 May 2024 version, with the chain of command)', url: 'https://cdn.openai.com/spec/model-spec-2024-05-08.html' },
  trlOnline: { label: `TRL ${TRL_VERSION} docs: Online DPO trainer (quotes the online AI feedback paper's abstract)`, url: `https://github.com/huggingface/trl/blob/${TRL_VERSION}/docs/source/online_dpo_trainer.md` },
};

export const WORK = {
  lead: 'Use this when you want a model, guided by written principles, to give some of the preference labels a chat model is trained on.',
  rows: [
    { want: 'Get a preference label without paying a person for each pair.', do: 'Write a short list of principles. Show a strong model the prompt, two replies and one principle, ask which reply is better, and read the probability it gives to each choice.', check: 'Compare the judge with a small set of human labels you trust, and report the agreement before you train on its labels.' },
    { want: 'Stop the judge from favouring a slot.', do: 'Ask twice with the two replies swapped, and keep a pair only when both verdicts name the same reply, or average the two probabilities.', check: 'Count how often the first reply wins. It should be about half.' },
    { want: 'Use the judge\'s confidence without trusting it too far.', do: 'Train the reward model on the judge\'s probabilities. If reasoning pushes them to the ends, clamp them to a narrow band around even odds.', check: 'Measure the reward model on held-out human labels as training goes on, and stop when that score falls.' },
    { want: 'Keep people in the loop where principles are too thin.', do: 'Keep human labels for what the principles do not cover, and have people grade a random sample of the AI labels each round.', check: 'Track the judge\'s agreement with those grades over time, per kind of prompt.' },
    { want: 'Make a reasoning model follow a written policy by thinking it through.', do: 'Have a reasoning model write answers whose reasoning cites the policy. Keep the ones a judge that can read the policy approves, fine-tune on them, then run reinforcement learning with the same judge.', check: 'Test on a jailbreak set and on a set of harmless prompts together, so a gain on one does not hide a loss on the other.' },
  ],
};

export const DEEPER = [
  { title: 'Constitutional AI: Harmlessness from AI Feedback (Bai et al.)', url: SOURCES.cai.url, why: 'The whole recipe in one paper: critique and revision, AI comparisons, soft and clamped labels, and the sample principles in the appendix.' },
  { title: 'RLAIF vs. RLHF (Lee et al.)', url: SOURCES.rlaif.url, why: 'A side-by-side test of AI labels against human labels on summaries and dialogue, with the cost and the position-bias tables.' },
  { title: 'Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena (Zheng et al.)', url: SOURCES.mtbench.url, why: 'Where an AI judge agrees with people and where it does not: position, length and self-preference biases.' },
  { title: 'Deliberative Alignment: Reasoning Enables Safer Language Models (Guan et al.)', url: SOURCES.delib.url, why: 'The method in full: the two training stages, the format of the safety specification, the results table and the tests that take each stage out.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'In Constitutional AI, what does the human provide, and what does the model provide?',
      a: `The human writes the principles (a short list; the paper wrote ${CAI.principles}) and, in that paper, still supplies the helpfulness labels. The model critiques and revises its own replies, then judges pairs of replies against a principle to make the harmlessness labels.` },
    { q: `The feedback model says (A) has log-probability ${LABEL.logA} and (B) ${LABEL.logB}. What soft label do you get, and why clamp it?`,
      a: `${pct(s.lab.pA, 1)} for (A) (our arithmetic). With reasoning the judge tends to be nearly sure, so the paper clamped the probabilities to ${CAI.clampLo * 100}-${CAI.clampHi * 100} percent; a reward model trained on a ${CAI.clampHi} label settles at a score gap of ${f3(s.lab.gapClamp)}, against a gap that never stops growing for a hard label.` },
    { q: 'An AI judge names the first answer shown more often than half the time. What is wrong, and what is the fix?',
      a: `Position bias. In our toy the biased judge picks the first answer ${pct(s.e.firstRate, 1)} of the time. Ask in both orders and keep only pairs where both verdicts agree: in each kept pair the first-shown answer wins exactly one of the two asks.` },
    { q: `At the paper's prices, what does ${usd(BUDGET, 0)} buy, and what is the catch in our toy?`,
      a: `${fmtInt(s.humanN)} human labels or ${fmtInt(s.aiN)} AI labels (${EXPR.buyHuman} and ${EXPR.buyAi}, rounded down; our arithmetic on the authors' estimate). In our toy, requiring both orders to agree keeps ${pct(s.e.keep, 0)} of pairs, so about ${fmtInt(s.buy.aiKept)} usable labels remain; the numbers depend on our made-up dials.` },
    { q: 'Does "RLAIF matched RLHF" mean AI judges can replace people?',
      a: `Not by itself. In the paper's summary test the two were preferred over the supervised baseline ${pct(RLAIF.win.summ.vsSft, 0)} (AI labels) and ${pct(RLAIF.win.summ.rlhfVsSft, 0)} (human labels) of the time and equally preferred head to head, but that was one model family, with a labeller much larger than the policy, judged by people. The labeller's agreement with people fell from ${pct(RLAIF.align.L, 1)} to ${pct(RLAIF.align.XS, 1)} for the smallest labeller.` },
  ];
}
