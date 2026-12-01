// Lesson 8.9, "From votes to a score": the single source of truth for every fact and number.
// Facts: the saved files under sources/t8-votes-score/ (README.txt says how each was saved) and sources/Qwen_Qwen3-8B-config.json.
// tests/check-t8-votes-score.mjs finds every quote below, word for word, in its saved file.
// The vote toy is our own small code on made-up scores with seeded random numbers; the head arithmetic is ours. Nothing ran on a GPU and no TRL code was run.
import { MODEL, paramCount, BF16 } from '../t8-lora/math.js';

export const CHECKED = '1 Dec 2026';
export const TRL_VERSION = 'v1.19.0', TF_VERSION = 'v5.24.1';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export { MODEL, BF16 };

// ---- the score of a response, and what a vote says about it ----
export const sigmoid = (x) => 1 / (1 + Math.exp(-x));
export const pWins = (gap) => sigmoid(gap);                           // P(A beats B) = sigmoid(score A minus score B)
export const lossOf = (gap) => Math.log(1 + Math.exp(-gap));          // minus log sigmoid(gap)
export const gradOf = (gap) => 1 / (1 + Math.exp(gap));               // size of the push on each score: 1 minus sigmoid(gap)
export const GAPS = [-2, -1, 0, 1, 2, 4];                             // winner's score minus loser's score, in score units

// ---- the toy: five answers to one prompt with hidden "true" scores; votes drawn from Bradley-Terry; scores fitted back ----
export const RNG = { mul: 48271, mod: 2147483647 };                   // Park-Miller, the same in the Python cell
export const TOY = { names: ['A', 'B', 'C', 'D', 'E'], truth: [2, 1, 0, -0.5, -2.5], seed: 7, counts: [20, 200, 2000], steps: 300, lr: 1, shift: 5, margin: 1 };
export function makeVotes(n) {
  let x = TOY.seed;
  const next = () => (x = (x * RNG.mul) % RNG.mod), k = TOY.names.length, out = [];
  for (let i = 0; i < n; i++) {
    const a = next() % k; let b = next() % (k - 1); if (b >= a) b++;
    const r = next() % 1000000, p = pWins(TOY.truth[a] - TOY.truth[b]);
    out.push(r < p * 1000000 ? [a, b] : [b, a]);                      // [winner, loser]
  }
  return out;
}
export function fit(votes) {
  const k = TOY.names.length, n = votes.length; let s = Array(k).fill(0);
  for (let t = 0; t < TOY.steps; t++) {
    const g = Array(k).fill(0);
    for (const [w, l] of votes) { const c = gradOf(s[w] - s[l]); g[w] -= c / n; g[l] += c / n; }
    s = s.map((v, i) => v - TOY.lr * g[i]);
  }
  const mean = s.reduce((a, b) => a + b, 0) / k;
  return s.map((v) => v - mean);
}
export function toyRun(n, votes) {
  const s = fit(votes), k = TOY.names.length, t = TOY.truth;
  const loss = votes.reduce((a, [w, l]) => a + lossOf(s[w] - s[l]), 0) / n;
  let right = 0, pairs = 0;
  for (let i = 0; i < k; i++) for (let j = i + 1; j < k; j++) { pairs++; if ((s[i] - s[j]) * (t[i] - t[j]) > 0) right++; }
  const agree = votes.filter(([w, l]) => s[w] > s[l]).length / n;
  const err = Math.max(...s.map((v, i) => Math.abs(v - t[i])));
  return { n, s, loss, right, pairs, agree, err };
}
// The best a perfect scorer can do on these votes: it picks the likelier winner of every pair, and votes are noisy.
export function ceiling() {
  const k = TOY.names.length; let sum = 0, pairs = 0;
  for (let i = 0; i < k; i++) for (let j = i + 1; j < k; j++) { const p = pWins(TOY.truth[i] - TOY.truth[j]); sum += Math.max(p, 1 - p); pairs++; }
  return sum / pairs;
}

// ---- from a score to a model: the Qwen3-8B head (our arithmetic on its config) ----
export const REWARD = { K: [4, 9] };                                  // InstructGPT: labelers rank between K=4 and K=9 responses
export const choose2 = (k) => (k * (k - 1)) / 2;

export function story() {
  const N = paramCount(), lmHead = MODEL.hidden * MODEL.vocab, scoreHead = MODEL.hidden;
  const rows = GAPS.map((g) => ({ gap: g, p: pWins(g), loss: lossOf(g), push: gradOf(g) }));
  const votes = makeVotes(TOY.counts[TOY.counts.length - 1]);
  const runs = TOY.counts.map((n) => toyRun(n, votes.slice(0, n)));
  const a = TOY.truth[0], b = TOY.truth[1];
  const wins = TOY.names.map((_, i) => votes.filter(([w]) => w === i).length);
  const Ks = REWARD.K.map((K) => ({ K, pairs: choose2(K), passesAsPairs: 2 * choose2(K), passesOnce: K }));
  return {
    N, lmHead, scoreHead, lmShare: lmHead / N, headSwap: lmHead - scoreHead, bytesOut: lmHead * BF16, bytesIn: scoreHead * BF16,
    rows, zeroLoss: Math.log(2), runs, ceiling: ceiling(), wins, voteN: votes.length,
    shift: { p: pWins(a - b), pShifted: pWins(a + TOY.shift - (b + TOY.shift)), a, b },
    margin: { gap: GAPS[3], plain: lossOf(GAPS[3]), withMargin: lossOf(GAPS[3] - TOY.margin), m: TOY.margin, gapLoss: lossOf(GAPS[3] - TOY.margin) / lossOf(GAPS[3]) },
    Ks, saveFactor: Ks[1].passesAsPairs / Ks[1].passesOnce, wrongPush: gradOf(GAPS[0]), rightPush: gradOf(GAPS[5]),
    bigWrong: lossOf(GAPS[0]) / lossOf(GAPS[5]),
    p4: pWins(GAPS[5]),
  };
}

// ---- commands and formulas shown on the page ----
export const CMD = {
  prob: 'P(A beats B) = sigmoid(score A − score B)',
  loss: 'loss = −log sigmoid(score winner − score loser)',
  trl: 'RewardTrainer(model="Qwen/Qwen3-0.6B", train_dataset=...)',
  fields: '{"chosen": ..., "rejected": ...}',
  center: 'center_rewards_coefficient',
  sigmoid: 'sigmoid(x) = 1 ÷ (1 + e^(−x))',
};
export const EXPR = {
  push: 'push = 1 − sigmoid(score winner − score loser)',
  head: `hidden size × vocabulary = ${fmtInt(MODEL.hidden)} × ${fmtInt(MODEL.vocab)}`,
  pairs: 'K × (K − 1) ÷ 2',
  centered: 'subtract the mean score from every score',
};
export const FORMULA = { pairs: 'K × (K − 1) ÷ 2' };

// ---- quotes: [text, file under sources/] ----
const D = 't8-votes-score/';
const IG = D + 'instructgpt-2203.02155.txt', L2 = D + 'llama2-2307.09288.txt', ST = D + 'arxiv-2009.01325.txt';
const TRLD = D + 'trl-v1.19.0-docs-reward_trainer.md', TRLR = D + 'trl-v1.19.0-trl-trainer-reward_trainer.py';
const TFL = D + 'transformers-v5.24.1-src-modeling_layers.py', TFQ = D + 'transformers-v5.24.1-src-models-qwen3-modeling_qwen3.py';
export const Q = {
  stSteps: ['We first collect a dataset of human preferences between pairs of summaries, then train a reward model (RM) via supervised learning to predict the human-preferred summary.', ST],
  stOdds: ['we train a reward model to predict the log odds that this summary is the better one, as judged by our labelers.', ST],
  binary: ['We chose a binary comparison protocol over other schemes, mainly because it enables us to maximize the diversity of collected prompts.', L2],
  degree: ['we also ask annotators to label the degree to which they prefer their chosen response over the alternative', L2],
  scalar: ['we trained a model to take in a prompt and response, and output a scalar reward.', IG],
  unembed: ['Starting from the SFT model with the final unembedding layer removed', IG],
  head: ['the classification head for next-token prediction is replaced with a regression head for outputting a scalar reward', L2],
  ce: ['They use a cross-entropy loss, with the comparisons as labels—the difference in rewards represents the log odds that one response will be preferred to the other by a human labeler.', IG],
  kRange: ['we present labelers with anywhere between K=4 and K=9 responses to rank', IG],
  overfit: ['if we simply shuffle the comparisons into one dataset, a single pass over the dataset caused the reward model to overfit', IG],
  onePass: ['it only requires a single forward pass of the RM for each completion', IG],
  shiftInv: ['since the RM loss is invariant to shifts in reward, we normalize the reward model using a bias so that the labeler demonstrations achieve a mean score of 0 before doing RL', IG],
  unstable: ['we found that 175B RM training could be unstable', IG],
  rankLoss: ['We used a binary ranking loss consistent with Ouyang et al.', L2],
  margin: ['it can be useful to leverage this information to explicitly teach the reward model to assign more discrepant scores to the generations that have more differences', L2],
  bigMargin: ['we use a large margin for pairs with distinct responses, and a smaller one for those with similar responses', L2],
  twoRms: ['we train two separate reward models, one optimized for helpfulness', L2],
  nll: ['The loss is then defined as the negative log-likelihood of the observed preferences', TRLD],
  underdet: ['The Bradley-Terry model is underdetermined, meaning that adding a constant to all rewards does not change the preference probabilities.', TRLD],
  trlFields: ['datasets type (both implicit and explicit prompt).', TRLD],
  trlStart: ['model="Qwen/Qwen3-0.6B",', TRLD],
  trlLoss: ['loss = -nn.functional.logsigmoid(rewards_chosen - rewards_rejected).mean()', TRLR],
  trlMargin: ['loss = -nn.functional.logsigmoid(rewards_chosen - rewards_rejected - inputs["margin"]).mean()', TRLR],
  trlCenter: ['loss += self.args.center_rewards_coefficient * torch.mean((rewards_chosen + rewards_rejected) ** 2)', TRLR],
  trlOne: ['model_init_kwargs["num_labels"] = 1  # the only output of the model is the reward score', TRLR],
  trlAcc: ['mean_accuracy = (rewards_chosen > rewards_rejected).float().mean()', TRLR],
  score: ['self.score = nn.Linear(config.get_text_config().hidden_size, self.num_labels, bias=False)', TFL],
  pooled: ['pooled_logits = logits[torch.arange(batch_size, device=logits.device), last_non_pad_token]', TFL],
  qwenSeq: ['class Qwen3ForSequenceClassification(GenericForSequenceClassification, Qwen3PreTrainedModel):', TFQ],
};
export const say = (k) => Q[k][0];

const GT = `https://github.com/huggingface/trl/blob/${TRL_VERSION}/`, GF = `https://github.com/huggingface/transformers/blob/${TF_VERSION}/`;
export const SOURCES = {
  stiennon: { label: 'Stiennon et al., Learning to summarize from human feedback (arXiv 2009.01325)', url: 'https://arxiv.org/abs/2009.01325' },
  instructgpt: { label: 'Ouyang et al., Training language models to follow instructions with human feedback (arXiv 2203.02155)', url: 'https://arxiv.org/abs/2203.02155' },
  llama2: { label: 'Touvron et al., Llama 2: Open Foundation and Fine-Tuned Chat Models (arXiv 2307.09288)', url: 'https://arxiv.org/abs/2307.09288' },
  trlDoc: { label: `TRL ${TRL_VERSION} docs: reward modeling`, url: GT + 'docs/source/reward_trainer.md' },
  trlCode: { label: `TRL ${TRL_VERSION}: the reward trainer`, url: GT + 'trl/trainer/reward_trainer.py' },
  tfLayers: { label: `Transformers ${TF_VERSION}: sequence classification head`, url: GF + 'src/transformers/modeling_layers.py' },
  qwenCode: { label: `Transformers ${TF_VERSION}: Qwen3 model code`, url: GF + 'src/transformers/models/qwen3/modeling_qwen3.py' },
  qwen3Config: { label: 'Qwen3-8B config.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
};

export const WORK = {
  lead: 'Use this when you have votes of the kind "answer A is better than answer B" and need a model that scores new answers.',
  rows: [
    { want: 'Get the data into pairs.', do: 'Store each vote as a prompt, the chosen answer and the rejected answer. Drop ties, or keep the strength of the preference as a margin.', check: 'Every row has two different answers to the same prompt, and the chosen one is the one people picked.' },
    { want: 'Start the reward model from a good base.', do: 'Take a language model, remove the next-token head, and add a head that outputs one number. Libraries such as TRL do this for you when the model has a single output.', check: 'Print the output shape: one number per answer.' },
    { want: 'Train and watch pair accuracy.', do: 'Minimise the minus log sigmoid of the winner minus the loser. Log the share of pairs where the chosen answer scores higher, on data the model has not seen.', check: 'Training accuracy alone proves little. Look at a held-out set, and expect a ceiling below perfect because votes are noisy.' },
    { want: 'Keep the scale of the scores under control.', do: 'Remember that only differences matter. Centre the scores, for example with the centring term in TRL, before you use them in later steps.', check: 'The mean score on a reference set sits near zero.' },
    { want: 'Do not train too long on the same votes.', do: 'Watch for overfitting, which InstructGPT reported when it reused the same comparisons, and evaluate on held-out pairs each time.', check: 'Held-out accuracy stops improving or falls: stop (our reading).' },
  ],
};

export const DEEPER = [
  { title: 'Learning to summarize from human feedback', url: SOURCES.stiennon.url, why: 'The first large study that trains a reward model on pairs of summaries and then optimises against it.' },
  { title: 'Training language models to follow instructions with human feedback', url: SOURCES.instructgpt.url, why: 'The reward model section: ranking several answers at once, all pairs as one batch element, and the loss.' },
  { title: 'The Llama paper: fine-tuned chat models', url: SOURCES.llama2.url, why: 'The reward model section: two reward models, the ranking loss and the margin term.' },
  { title: 'TRL reward modeling docs', url: SOURCES.trlDoc.url, why: 'The data format, the loss in one formula and the option that keeps scores near zero.' },
];

export function quiz() {
  const s = story(), r = s.runs;
  return [
    { q: 'Why train a reward model on "A beats B" votes instead of asking people for a number?',
      a: `Our reading: a vote is a simpler question to answer. The Llama authors chose it for a practical reason: "${say('binary')}" The model then learns a number from the votes: ${CMD.prob}.` },
    { q: `The score of A is ${f2(s.shift.a)} and the score of B is ${f2(s.shift.b)}. How likely is a vote for A, and what changes if every score goes up by ${TOY.shift}?`,
      a: `${CMD.prob} gives ${f3(s.shift.p)}. Add ${TOY.shift} to both and it is ${f3(s.shift.pShifted)}, the same. Only differences count, which is why the scores are usually centred. Our arithmetic.` },
    { q: `A model gives the loser a higher score by ${Math.abs(GAPS[0])} units. How does the loss compare with a right answer by ${GAPS[5]} units?`,
      a: `${CMD.loss}. The wrong case costs ${f3(s.rows[0].loss)} and the right case ${f3(s.rows[5].loss)}, about ${times(s.bigWrong, 0)} more. The push on each score is ${f2(s.wrongPush)} against ${f3(s.rightPush)}. Our arithmetic.` },
    { q: `In our toy, ${fmtInt(r[2].n)} votes fit the scores and ${fmtInt(r[0].n)} do not. Why is the fitted model's agreement with the votes still below one hundred percent?`,
      a: `The votes are noisy by design: a perfect scorer, one with the true scores, agrees with ${pct(s.ceiling)} of votes on random pairs. The fit with ${fmtInt(r[2].n)} votes agrees with ${pct(r[2].agree)} of its own votes. Our toy numbers.` },
    { q: 'Which part of Qwen3-8B does the reward model drop, and which part does it add?',
      a: `It drops the next-token head (${EXPR.head} = ${fmtInt(s.lmHead)} numbers, ${pct(s.lmShare)} of the model by our count) and adds one linear layer with ${fmtInt(s.scoreHead)} numbers that turns the last token's hidden state into one score. Our arithmetic on Qwen3-8B's config.` },
  ];
}
