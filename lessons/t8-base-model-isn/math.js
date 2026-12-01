// Lesson 8.1, "Why a base model isn't an assistant": the single source of truth for every fact and number.
// Facts: the saved files under sources/t8-base-model-isn/ (README.txt says how each was saved).
// tests/check-t8-base-model-isn.mjs finds every quote below, word for word, in its saved file.
import { fmtInt } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
const D = 't8-base-model-isn/';
const IG = D + '2203.02155.txt', LL = D + '2307.09288.txt';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  objective: ['predicting the next token on a webpage from the internet', IG],
  misaligned: ['we say that the language modeling objective is misaligned', IG],
  unintended: ['these models often express unintended behaviors such as making up facts, generating biased or toxic text, or simply not following user instructions', IG],
  notAligned: ['In other words, these models are not aligned with their users.', IG],
  preferred: ['outputs from the 1.3B parameter InstructGPT model are preferred to outputs from the 175B GPT-3, despite having over 100x fewer parameters.', IG],
  sameArch: ['These models have the same architecture, and differ only by the fact that InstructGPT is fine-tuned on our human data.', IG],
  step1: ['We then fine-tune a pretrained GPT-3 model on this data using supervised learning.', IG],
  step2: ['We then train a reward model to predict the human-preferred output.', IG],
  step3: ['We use the output of the RM as a scalar reward.', IG],
  kl: ['we add a per-token KL penalty from the SFT model at each token to mitigate over-optimization of the reward model', IG],
  sizes: ['The SFT dataset contains about 13k training prompts (from the API and labeler-written), the RM dataset has 33k training prompts (from the API and labeler-written), and the PPO dataset has 31k training prompts (only from the API).', IG],
  ppoNoLabels: ['our PPO dataset, without any human labels', IG],
  truthful: ['InstructGPT generates truthful and informative answers about twice as often as GPT-3', IG],
  mistakes: ['InstructGPT can still fail to follow instructions, make up facts, give long hedging answers to simple questions, or fail to detect instructions with false premises.', IG],
  helpful: ['To be helpful, the model should follow instructions, but also infer intention from a few-shot prompt', IG],
  llamaSft: ['We stopped annotating SFT after collecting a total of 27,540 annotations.', LL],
  llamaQuality: ['we focused first on collecting several thousand examples of high-quality SFT data', LL],
  llamaChat: ['Llama 2-Chat is the result of several months of research and iterative applications of alignment techniques, including both instruction tuning and RLHF', LL],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  instructgpt: { label: 'Ouyang et al., Training language models to follow instructions with human feedback (arXiv 2203.02155)', url: 'https://arxiv.org/abs/2203.02155' },
  llama2: { label: 'Touvron et al., Llama 2: Open Foundation and Fine-Tuned Chat Models (arXiv 2307.09288)', url: 'https://arxiv.org/abs/2307.09288' },
};

// ---- what the papers print ------------------------------------------------------------------------------------------------
// InstructGPT, appendix A.3, Table 6: number of prompts per dataset (train split).
export const T6 = { sft: { labeler: 11295, customer: 1430 }, rm: { labeler: 6623, customer: 26584 }, ppo: { customer: 31144 } };
export const SIZE = { small: 1.3e9, large: 175e9 };                 // 1.3B InstructGPT and 175B GPT-3 (the paper's intro)
export const WIN = { full: 85, fullPm: 3, few: 71, fewPm: 4 };       // 175B InstructGPT preferred to 175B GPT-3, and to few-shot 175B GPT-3, percent (intro)
export const LLAMA = { sft: 27540 };                                // Llama 2 SFT annotations (section 3.1)

// ---- the toy: a four-state chain over line types. Q question, A answer, X other text, E end of document. Counts are invented (ours). ----
export const KINDS = ['Q', 'A', 'X', 'E'];
export const NAME = { Q: 'another question', A: 'an answer', X: 'other text', E: 'the end' };
export const PRE = { Q: [5500, 2500, 1500, 500], A: [3000, 2000, 3000, 2000], X: [2000, 1000, 6000, 1000] };   // counts of the next line type, by the current one
export const TOY = { runs: 20000, maxLines: 6, seed: 5, doses: [0, 1000, 5000] };
export const RNG = { mul: 48271, mod: 2147483647 };                 // Park-Miller, the same in the Python cell

// one demonstration is a question, an answer, then the end: it adds one count to Q -> A and one to A -> E
export function rows(n) { return { Q: [PRE.Q[0], PRE.Q[1] + n, PRE.Q[2], PRE.Q[3]], A: [PRE.A[0], PRE.A[1], PRE.A[2], PRE.A[3] + n], X: PRE.X }; }
const sum = (r) => r.reduce((a, b) => a + b, 0);
export function simulate(n) {
  const R = rows(n);
  let x = TOY.seed, answered = 0, clean = 0, runOn = 0, lineSum = 0;
  const draw = (row) => { x = x * RNG.mul % RNG.mod; let i = x % sum(row); for (let k = 0; k < row.length; k++) { if (i < row[k]) return KINDS[k]; i -= row[k]; } };
  for (let r = 0; r < TOY.runs; r++) {
    let state = 'Q', lines = 0, first = null, ended = false;
    while (lines < TOY.maxLines) {
      const k = draw(R[state]);
      if (k === 'E') { ended = true; break; }
      lines++; if (first === null) first = k; state = k;
    }
    if (first === 'A') answered++;
    if (first === 'A' && lines === 1 && ended) clean++;
    if (!ended) runOn++;
    lineSum += lines;
  }
  const q = R.Q, a = R.A;
  return {
    n, exactFirst: q[1] / sum(q), exactClean: (q[1] / sum(q)) * (a[3] / sum(a)),
    answered: answered / TOY.runs, clean: clean / TOY.runs, runOn: runOn / TOY.runs, meanLines: lineSum / TOY.runs,
  };
}

export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const pct = (x) => (x * 100).toFixed(1);
export const big = (n) => n >= 1e12 ? `${(n / 1e12).toFixed(1)} T` : n >= 1e9 ? `${(n / 1e9).toFixed(1)} B` : `${(n / 1e6).toFixed(1)} M`;

export const FORMULA = {
  loss: 'loss = − log P(next token | tokens so far)',
  toyOne: 'one demonstration = question, answer, end',
  ratio: 'size ratio = 175 B ÷ 1.3 B',
};
export const EXPR = {
  sft: `${T6.sft.labeler} + ${T6.sft.customer}`,
  rm: `${T6.rm.labeler} + ${T6.rm.customer}`,
};
export const CMD = { seed: 'x = x × 48271 mod 2147483647', pick: 'pick = x mod (sum of the row)' };

export function story() {
  const sft = T6.sft.labeler + T6.sft.customer, rm = T6.rm.labeler + T6.rm.customer, ppo = T6.ppo.customer;
  const ratio = SIZE.large / SIZE.small;
  const doses = TOY.doses.map(simulate);
  const preQ = PRE.Q.map((c) => c / sum(PRE.Q));
  return {
    sft, rm, ppo, ratio, doses, preQ, base: doses[0], tuned: doses[1], tunedMore: doses[2],
    llamaSft: LLAMA.sft, llamaVsSft: LLAMA.sft / sft, runs: TOY.runs, maxLines: TOY.maxLines,
    small: SIZE.small, large: SIZE.large, win: WIN.full, winPm: WIN.fullPm, few: WIN.few, fewPm: WIN.fewPm,
  };
}

export const WORK = {
  lead: 'Use this when a model gives a strange reply to a plain question, or when you must choose between a base checkpoint and an instruct one.',
  rows: [
    { want: 'Tell a base checkpoint from an instruct one.', do: 'Read the model card, and look at the file list for a chat template. Then send a plain question with no template.', check: 'A base model tends to continue the text or add more questions. An instruct model answers and stops.' },
    { want: 'Decide which one to load.', do: 'Pick the base model to fine-tune it yourself or to score raw text. Pick the instruct model to serve answers.', check: 'Whatever you pick, use the same chat template for training and serving (the next lesson).' },
    { want: 'Read a post-training recipe.', do: 'Write down which stages it has: demonstrations, a reward model, reinforcement learning. Note the data size of each.', check: 'Each stage should name its data and what it changes. If one does not, ask what that stage adds.' },
    { want: 'Judge a claim that a small tuned model beats a big one.', do: 'Find who judged, on which prompts, and what the comparison model was.', check: 'A preference win on one prompt set is not a win on every task.' },
  ],
};

export const DEEPER = [
  { title: 'Training language models to follow instructions with human feedback (arXiv 2203.02155)', url: SOURCES.instructgpt.url, why: 'The paper itself: the methods section for the three steps, the appendix for dataset sizes, the results section for what improved and what did not.' },
  { title: 'Llama 2: Open Foundation and Fine-Tuned Chat Models (arXiv 2307.09288)', url: SOURCES.llama2.url, why: 'An open recipe from base to chat model, with the size and quality of its demonstration data and its reward models.' },
];

export function quiz() {
  const s = story();
  const b = s.base, t = s.tuned;
  return [
    { q: 'A base model gets the line "What is the capital of France?" and nothing else. Why might it write another question?',
      a: `Its training goal was to predict the next token of text taken from the web, not to answer. In documents a question is often followed by more questions. The paper: "${say('objective')}."` },
    { q: `In our toy, a question is followed by an answer ${pct(b.exactFirst)} percent of the time before SFT. After ${fmtInt(t.n)} demonstrations, how often?`,
      a: `${pct(t.exactFirst)} percent (our arithmetic: the counts in the table, plus one count per demonstration). The toy's numbers are invented, so only the direction is a lesson.` },
    { q: 'Which stage of the paper shows the model what a good answer looks like, and which stage gives it a score to climb?',
      a: `Step one, supervised fine-tuning, shows demonstrations. Step two trains a reward model, which gives a score. Step three uses that score with reinforcement learning. The paper: "${say('step2')}"` },
    { q: `InstructGPT with ${big(s.small)} parameters was preferred to GPT-3 with ${big(s.large)}. Is a small tuned model better than a big one at everything?`,
      a: `No. The ratio is ${f1(s.ratio)} times in size (our arithmetic), but the result is labeler preference on the authors' prompts. The paper also says: "${say('mistakes')}"` },
    { q: `Llama 2-Chat used ${fmtInt(s.llamaSft)} SFT annotations; InstructGPT's SFT set had ${fmtInt(s.sft)} prompts. What does that say about the amount of SFT data?`,
      a: `Both are in the tens of thousands at most: ${f1(s.llamaVsSft)} times apart (our arithmetic), in our reading small next to the web text read in pretraining. Llama 2's authors write: "${say('llamaQuality')}". The next lessons look at how to build such data.` },
  ];
}
