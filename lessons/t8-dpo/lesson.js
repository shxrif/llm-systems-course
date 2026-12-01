// Lesson 8.17: DPO. Every fact comes from ./math.js; no number is typed here
// (tests/check-t8-dpo.mjs fails if one is).
import {
  story, quiz, say, TOY, EXPR, CMD, SOURCES, CHECKED, WORK, DEEPER, TRL_VERSION, PAPER_BETA, TRL_BETA,
  fmtInt, fmtGB, f2, f3, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const N = TOY.names, BEST = 0, ESSAY = 2, RUDE = 3;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (what, number, gives) => ({ what: metric(what, 'what it is'), number: metric(number, 'the number'), gives: metric(gives, 'what you get') });

const steps = [
  {
    short: 'The long road', chapter: 'problem', title: 'Why build a reward model just to compare two answers?',
    body: [
      `<p>The usual way to teach a model what people prefer has three phases. The DPO paper lists them: "${say('phases')}" People vote on pairs of answers, a <b>reward model</b> (a network that gives an answer a score) learns from the votes, and then reinforcement learning (RL: try answers, get scores, shift toward the better ones; lessons 8.11 and 8.13) pushes the model toward high scores.</p>`,
      `<p>Each phase has a cost: a second network to train, a loop that makes the model write answers while it trains, and care that it does not drift too far (the KL leash, lesson 8.14). The paper's abstract, as the docs of TRL (Hugging Face's open-source library for training models) repeat it, says of RLHF (reinforcement learning from human feedback, the recipe above): "${say('unstable')}".</p>`,
      `<p><b>Direct Preference Optimization (DPO)</b> asks a sharper question: a vote only says "this answer beat that one". Is a separate score needed at all? We follow one prompt with five possible replies, made-up numbers and seeded votes (our toy, not a measurement), and ask why the reward model can disappear.</p>`,
    ],
    callout: { kind: 'insight', text: 'A vote compares two answers. DPO writes the comparison in terms of the model itself, so no score model is needed.' },
    changes: [['+', 'one prompt, five replies, seeded votes']], metrics: chips('a training method', 'no reward model', 'a simpler recipe'),
    scene: () => textCard('The long road to a preferring model', [
      'people vote on pairs of answers',
      'a reward model learns the votes',
      'RL pushes the model toward the score',
      'a KL leash keeps it near the start',
    ], 'three phases, three parts'),
  },
  {
    short: 'The goal', chapter: 'concept', title: 'The recipe so far: reward minus a leash',
    body: [
      `<p>A few terms first. The <b>policy</b> is the model we train. The <b>reference</b> is a frozen copy of the model we start from, usually the one after supervised fine-tuning (SFT: training on written examples of good replies). The <b>reward</b> is a score for a reply. The <b>KL</b> is a measure of how far the policy's chances have moved from the reference's; the <b>leash</b> subtracts it, scaled by a number called <b>beta</b> (lesson 8.14).</p>`,
      `<p>The goal, in words: make the expected reward as high as you can, minus beta times the KL. A big beta means a short leash.</p>`,
      `<p>Our toy has one prompt and five replies. The reference gives each a chance; hidden "true" rewards, which the voters follow, are the toy's secret. Beta is ${TOY.beta} here, only because the toy's rewards are small (TRL's default is ${TRL_BETA}).</p>`,
    ],
    callout: { kind: 'tip', text: 'Goal: high reward, minus beta times the distance from the reference.' },
    changes: [['+', 'policy, reference, reward, KL, beta']], metrics: chips('the objective', `beta ${TOY.beta} in the toy`, 'reward with a leash'),
    scene: () => tableCard('One prompt, five replies (made up)', [['reply', 14, 'start'], ['reference', 250, 'end'], ['true reward', 406, 'end']],
      N.map((n, i) => [n, f2(TOY.ref[i]), f2(TOY.truth[i])]), 'a made-up toy', BEST),
  },
  {
    short: 'Best policy', chapter: 'concept', title: 'The best policy has a formula',
    body: [
      `<p>For that goal the best policy can be written down. In words: ${raw(EXPR.rule)}. Multiply each reply's reference chance by exp(reward ÷ beta) (the exponential, always positive), then divide by <b>Z</b>, the one number that makes all the chances add to one. The paper derives it in an appendix; our test checks it against many random policies.</p>`,
      `<p>In the toy, Z is ${f3(s.opt.z)} and the best policy gives "${N[BEST]}" a chance of ${f3(s.opt.p[BEST])}, up from ${f3(TOY.ref[BEST])}. Better replies gain chance, worse ones lose it, and beta says how fast.</p>`,
      `<p>Why not just use the formula? Because Z adds up over every possible reply. For five replies that is five terms; for a language model it is every possible text. The paper says this "${say('hard')}".</p>`,
    ],
    callout: { kind: 'insight', text: 'The best policy is the reference, tilted toward high reward, then rescaled by Z.' },
    changes: [['+', 'the best policy in closed form']], metrics: chips('a formula', `Z is ${f3(s.opt.z)} in the toy`, 'the target policy'),
    scene: () => tableCard('Reference and best policy (our arithmetic)', [['reply', 14, 'start'], ['reference', 250, 'end'], ['best policy', 406, 'end']],
      N.map((n, i) => [n, f3(TOY.ref[i]), f3(s.opt.p[i])]), 'tilted toward reward', BEST),
  },
  {
    short: 'Flip it', chapter: 'concept', title: 'Turn it around: the policy hides a reward',
    body: [
      `<p>Take the formula and solve for the reward: ${raw(EXPR.flip)}. The term log(policy ÷ reference) is the <b>log ratio</b>: how much the policy raised or lowered a reply's chance compared with the reference. So a reward can be read straight off two models.</p>`,
      `<p>The last term, beta times log Z, is the same for every reply to the same prompt. In our toy it is ${f3(s.shift)}. The table shows it: for every reply the true reward minus beta times the log ratio is the same number. The paper's title says it: "${say('title')}".</p>`,
      `<p>TRL calls this the <b>implicit reward</b> and logs it during training. In its code: ${code('reward')}</p>`,
    ],
    callout: { kind: 'insight', text: 'Reward = beta times the log ratio, plus one shift that is the same for every reply to the prompt.' },
    changes: [['+', 'implicit reward from two models']], metrics: chips('a rewrite', `shift ${f3(s.shift)}`, 'no reward model'),
    scene: () => tableCard('Reward = beta × log ratio + shift', [['reply', 14, 'start'], ['true reward', 214, 'end'], ['beta × log ratio', 330, 'end'], ['gap', 406, 'end']],
      N.map((n, i) => [n, f3(TOY.truth[i]), f3(s.implicit[i]), f3(TOY.truth[i] - s.implicit[i])]), 'the same gap in every row', BEST),
  },
  {
    short: 'Z cancels', chapter: 'concept', title: 'A vote sees only a gap, so Z cancels',
    body: [
      `<p>A vote compares two replies to the same prompt. The standard model for votes is Bradley-Terry (lesson 8.9): the chance that reply A beats reply B is σ(reward of A − reward of B), where σ is the sigmoid, a curve that turns any gap into a chance between zero and one. Only the <i>gap</i> matters.</p>`,
      `<p>Put the flipped reward into that gap and the shift cancels. The paper: "${say('cancels')}". What is left depends only on the two replies' log ratios.</p>`,
      `<p>Check on the toy: "${N[BEST]}" against "${N[RUDE]}". The true reward gap is ${f2(s.gapTruth)}; the gap of beta times the log ratio is ${f2(s.gapImplicit)}. Each single reward moved by ${f3(s.shift)}, the gap did not. The voter picks "${N[BEST]}" with chance ${f3(s.pWin)}.</p>`,
    ],
    callout: { kind: 'insight', text: 'The hard-to-compute Z drops out of every comparison, so the votes can train the policy directly.' },
    changes: [['+', 'votes written with policy chances only']], metrics: chips('a cancellation', `gap ${f2(s.gapTruth)} both ways`, 'no Z to compute'),
    scene: () => tableCard(`${N[BEST]} against ${N[RUDE]}`, [['item', 14, 'start'], ['value', 406, 'end']], [
      ['true reward gap', f2(s.gapTruth)],
      ['beta × log ratio gap', f2(s.gapImplicit)],
      ['shift in each reward', f3(s.shift)],
      ['chance the vote goes to the first', f3(s.pWin)],
    ], 'the gap survives', 1),
  },
  {
    short: 'The loss', chapter: 'concept', title: 'The DPO loss: widen the gap on real pairs',
    body: [
      `<p>Now train on votes. For a pair, the loss (the number training pushes down) is the usual vote loss with the implicit reward in it: ${raw(EXPR.loss)}. TRL's docs describe the aim: "${say('margin')}"</p>`,
      `<p>In TRL's code the pieces are short. The log ratio of each answer: ${code('logRatio')} The reward: ${code('reward')} The loss: ${code('loss')} The <b>margin</b> is the chosen answer's implicit reward minus the rejected one's. Each log ratio sums over the whole reply, so one pair needs the policy and the reference to score two full answers.</p>`,
      `<p>At the first step the policy is the reference, both log ratios are zero, the margin is zero, and the loss is the natural log of two: ${f3(s.start.loss)} in the toy. Training pushes the margin up and the loss down; the toy's loss ends at ${f3(s.dpo.loss)} (votes are noisy, so it cannot reach zero).</p>`,
    ],
    callout: { kind: 'tip', text: 'The DPO loss is logistic regression on the margin between two log ratios.' },
    changes: [['+', 'a plain classification loss on pairs']], metrics: chips('the loss', `${f3(s.start.loss)} at the start`, `${f3(s.dpo.loss)} after training`),
    scene: () => textCard('What one training pair needs', [
      'policy chance of the chosen answer',
      'policy chance of the rejected answer',
      'the same two from the frozen reference',
      'then: log ratio, margin, sigmoid loss',
    ], 'four numbers per pair'),
  },
  {
    short: 'The push', chapter: 'concept', title: 'Who gets the biggest push',
    body: [
      `<p>The size of the push on a pair is ${raw(EXPR.weight)}. When the implicit reward already ranks the pair correctly (a big positive margin) the push is small; when it ranks it wrongly (a negative margin) the push is large. At margin zero, the first step, it is ${f2(s.start.weight)} with beta ${TOY.beta}.</p>`,
      `<p>The paper says the update "${say('raises')}" (and lowers the dispreferred ones), and that this weighting matters: "${say('weighting')}".</p>`,
    ],
    callout: { kind: 'insight', text: 'Pairs the model has wrong get the big push; pairs it already has right fade out.' },
    changes: [['+', 'wrongly ranked pairs weigh more']], metrics: chips('a weight', `${f2(s.start.weight)} at the start`, 'focus on mistakes'),
    scene: () => barsCard('Push by margin (our arithmetic)', s.weights.map((w) => ({ label: `margin ${w.m}`, v: w.w, text: f2(w.w), color: w.m < 0 ? COL.changed : (w.m === 0 ? COL.mixed : COL.hit) })), 'wrong pairs weigh most'),
  },
  {
    short: 'Two routes', chapter: 'concept', title: 'Two routes, one policy',
    body: [
      `<p>Test the claim on the toy. The toy's ${fmtInt(s.n)} votes come from seeded random numbers (two different replies drawn from the reference, the vote drawn by the Bradley-Terry chance). Route A is the long way: fit one score per reply to the votes (lesson 8.9), then write the best policy for those scores with the formula. Route B is DPO: change the policy's own chances to lower the DPO loss. Route B never makes a score.</p>`,
      `<p>Result: the two policies agree to nine decimal places${s.same ? '' : ' (they did not in this run)'}. In this toy the policy can set each reply's chance freely, so both routes find the same minimum (our arithmetic, a check on the maths, not a training run).</p>`,
      `<p>The paper's own summary of the method: "${say('bypass')}" A real network cannot set chances freely and training stops early, so on a real model the two routes will be close, not equal.</p>`,
    ],
    callout: { kind: 'insight', text: 'Fit a score and then solve for the policy, or fit the policy directly: same answer in the toy.' },
    changes: [['+', 'route B: no score model']], metrics: chips('two routes', s.same ? 'same to nine places' : 'differ', 'one policy'),
    scene: () => tableCard('Chances after training (our toy)', [['reply', 14, 'start'], ['reference', 200, 'end'], ['DPO', 300, 'end'], ['score first', 406, 'end']],
      N.map((n, i) => [n, f3(TOY.ref[i]), f3(s.dpo.p[i]), f3(s.twoP[i])]), s.same ? 'both routes agree' : 'routes differ', BEST),
  },
  {
    short: 'What moves', chapter: 'concept', title: 'What actually moves, and what can fall',
    body: [
      `<p>Compare the policy with the reference. "${N[BEST]}" goes from ${f3(TOY.ref[BEST])} to ${f3(s.dpo.p[BEST])}. But "${N[ESSAY]}" went down, from ${f3(TOY.ref[ESSAY])} to ${f3(s.dpo.p[ESSAY])}, even though it beat "${N[RUDE]}" in ${fmtInt(s.essay.won)} votes and lost to it in only ${fmtInt(s.essay.lost)}. It lost to the two best replies, and the chances must add to one.</p>`,
      `<p>TRL's docs describe what this looks like in practice: "${say('suppress')}" So watch both log chances, not only the margin.</p>`,
      `<p>TRL logs the share of pairs where the implicit reward ranks the chosen answer higher: "${say('accuracies')}" In the toy, ${pct(s.dpo.acc)} of the votes end up ranked correctly. The policy is also ${f3(s.dpo.kl)} (KL) away from the reference.</p>`,
    ],
    callout: { kind: 'warn', text: 'Winning votes does not guarantee a higher chance: chosen answers can fall too.' },
    changes: [['~', 'some chosen answers lose chance']], metrics: chips('two things move', `${pct(s.dpo.acc)} ranked right`, `KL ${f3(s.dpo.kl)}`),
    scene: () => tableCard('Reference to DPO (our toy)', [['reply', 14, 'start'], ['reference', 250, 'end'], ['after DPO', 406, 'end']],
      N.map((n, i) => [n, f3(TOY.ref[i]), f3(s.dpo.p[i])]), `${N[ESSAY]} fell`, ESSAY),
  },
  {
    short: 'Beta', chapter: 'concept', title: 'Beta sets the leash',
    body: [
      `<p>Beta is now the only leash. TRL's configuration says: "${say('betaDoc')}" The config entry reads ${code('betaDefault')} The paper's own runs used a beta of ${PAPER_BETA.general}, and ${PAPER_BETA.summaries} for the summary task (the paper's implementation appendix).</p>`,
      `<p>In the toy the best policy for the true reward, at five betas (our arithmetic): the KL from the reference falls and the best reply's chance falls as beta grows. A small beta lets the policy jump almost all the way to the best reply (a chance of ${f3(s.sweep[0].top)} at beta ${s.sweep[0].beta}); a large one barely moves it.</p>`,
      `<p>Rule of thumb from the toy: start at the library default, then change beta only with a plan to read sample answers. Our reading: too small a beta trusts noisy votes too far (the reward hacking of lesson 8.15), too large learns almost nothing.</p>`,
    ],
    callout: { kind: 'tip', text: 'Higher beta, shorter leash, smaller change from the reference.' },
    changes: [['~', 'beta replaces the KL penalty term']], metrics: chips('a dial', `default ${TRL_BETA} in TRL`, 'a leash length'),
    scene: () => barsCard('KL from the reference (our toy)', s.sweep.map((b) => ({ label: `beta ${b.beta}`, v: b.kl, text: f2(b.kl), color: COL.own })), 'higher beta, less drift'),
  },
  {
    short: 'Cost', chapter: 'concept', title: 'What it costs in memory',
    body: [
      `<p>DPO needs two networks, the policy and the frozen reference, but no reward model and no answer-writing loop. For Qwen3-8B in BF16 the weights are ${fmtGB(s.mem.w1)} (the model sheet used in the inference lessons). Two copies: ${fmtGB(s.mem.dpo)} (our arithmetic; gradients, optimizer state and activations are not counted).</p>`,
      `<p>A PPO-style recipe (lesson 8.13) keeps a reward model and a value model (a network that predicts the future reward of a half-written answer) beside them (our reading of the usual recipe, lesson 8.16). If all four were the size of the policy, the weights alone would be ${fmtGB(s.mem.ppo)}. The sizes of the other two are our assumption, not a measurement.</p>`,
      `<p>Two ways to drop the reference copy, both in TRL's code: with an adapter (lesson 8.7), the code comment says "${say('peftRef')}" initial model; or with ${raw(CMD.precompute)}: "${say('precompute')}" memory during training.</p>`,
    ],
    callout: { kind: 'tip', text: 'An adapter or precomputed reference numbers leave one full model in memory.' },
    changes: [['+', 'two networks, not four']], metrics: chips('weights only', fmtGB(s.mem.dpo), 'against four copies'),
    scene: () => barsCard('Weights only, Qwen3-8B BF16 (our arithmetic)', [
      { label: 'one copy', v: s.mem.w1, text: fmtGB(s.mem.w1), color: COL.hit },
      { label: 'DPO pair', v: s.mem.dpo, text: fmtGB(s.mem.dpo), color: COL.own },
      { label: 'four copies', v: s.mem.ppo, text: fmtGB(s.mem.ppo), color: COL.changed },
    ], 'two copies, not four', 330),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What DPO gives, and what it leaves out',
    body: [
      `<p>What it gives: a plain training run on pairs. TRL's data format is just three fields (${raw(CMD.dataset)}); the docs show ${raw(say('format'))}. The docs list what it removes: "${say('noSampling')}".</p>`,
      `<p>What it leaves out. The paper's recipe is to sample two answers per prompt "${say('offline')}" and then train on that fixed set, so the model never sees its own new mistakes while training. The paper also notes: "${say('reuse')}" It starts from the SFT model as the reference; without one it fits the reference to the chosen answers, and the paper says "${say('noSft')}" (our reading: it means this fit makes up for a missing SFT model). The paper itself leaves open: "${say('overopt')}".</p>`,
      `<p>Next: the family of loss functions that fix specific weaknesses of this one (lesson 8.18). The config entry reads ${code('lossDefault')} That default, the sigmoid loss, is the one in this lesson.</p>`,
    ],
    callout: { kind: 'tip', text: 'Pairs in, one frozen reference, a beta to choose. Judge the result on fresh prompts.' },
    changes: [['+', 'DPO without a reward model or a sampling loop']], metrics: chips('all', 'two models', 'offline pairs'),
    scene: () => textCard('DPO in one view', [
      'data: prompt, chosen, rejected',
      'models: policy and frozen reference',
      'loss: logistic on the margin',
      'dial: beta, the leash',
    ], 'pairs in, policy out'),
  },
];

export const lesson = {
  id: 't8-dpo', number: '8.17', track: 'Track 8: Post-training', section: 'Lessons',
  title: 'DPO',
  summary: `Why the reward model can disappear when you compare two answers: the best policy hides a reward, the unknown term cancels in a vote, and what is left is one loss on pairs, shown on a five-reply toy and in TRL ${TRL_VERSION}.`,
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: "8.18 DPO's cousins", nextHref: '#/8.18/1',
  metrics: [{ key: 'what', label: 'What' }, { key: 'number', label: 'Number' }, { key: 'gives', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why Z cancels in a comparison', step: 5 },
    { text: 'The DPO loss and its push', step: 6 },
    { text: 'What beta does', step: 10 },
    { text: 'What it costs and leaves out', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t8-dpo.py', import.meta.url), 'Five replies, seeded votes, and the two routes to the same policy, then the leash by beta, the push by margin and the weights-only memory. Change beta or the number of pairs and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t8-dpo/math.js'),
  },
};
