// Lesson 8.12: advantages and GAE. Every fact comes from ./math.js; no number is typed here
// (tests/check-t8-advantages-gae.mjs fails if one is).
import {
  story, quiz, say, REPLY, CHAIN, BUF, FORMULA, EXPR, TRL, PAPER, WEIGHT_AT, TRL_VERSION, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, f1, f2, f3,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (idea, cost, result) => ({ idea: metric(idea, 'the idea'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const ORD = ['first', 'second', 'third', 'fourth', 'fifth', 'last'];
const range = (a) => `${a[0]} to ${a[1]}`;
const lamRows = s.ch.rows;
const chRow = (lam) => lamRows.find((r) => r.lam === lam);
const last = lamRows[lamRows.length - 1], first = lamRows[0];

const steps = [
  {
    short: 'One score', chapter: 'problem', title: 'One score for a whole reply',
    body: [
      `<p>A reward model (lesson 8.9) reads a finished reply and gives one score. In our toy, a reply has ${ORD.length} tokens and scores ${f1(s.score)}. Nothing is scored before the last token.</p>`,
      `<p>Policy gradients (lesson 8.11) raise the chance of each token in proportion to the return, the total reward that followed it. Here every token's return is ${f1(s.score)}. A token that helped and a token that hurt get the same push, and the model cannot tell which words earned the score.</p>`,
      `<p>This lesson builds the fix in steps: an <b>advantage</b> (how much better than expected), then a smooth way to estimate it called GAE. All numbers in our toys are made up or seeded by us; none comes from a language model.</p>`,
    ],
    callout: { kind: 'insight', text: 'With one score at the end, every token looks equally good unless we compare it with what we expected.' },
    changes: [['+', 'the credit problem']], metrics: chips('—', '—', `every token ${f1(s.score)}`),
    scene: () => barsCard('Return credited to each token', ORD.map((o) => ({ label: o, v: s.score, text: f1(s.score), color: COL.changed })), 'the same push for all'),
  },
  {
    short: 'Advantage', chapter: 'concept', title: 'Subtract what you expected',
    body: [
      `<p>The <b>value</b> of a state is a guess of the final score, given the prompt and the tokens so far. A second network, the value network, makes that guess. The <b>advantage</b> of a token is how much better the outcome was than that guess: ${FORMULA.adv}.</p>`,
      `<p>In our toy the value guesses are made-up numbers from ${f1(s.raw.min)} up to ${f1(s.raw.max)}. With a plain return (every token gets ${f1(s.score)}), the advantages are ${s.mc.map(f2).join(', ')}: big where the guess was low, nearly zero where it was nearly right. The paper describes this plain-return estimate as one "${say('retMinusV')}".</p>`,
      `<p>Lesson 8.11 showed why a baseline that does not depend on the action leaves the average gradient unchanged. Our reading: it only removes the part every token shares, so what is left is what each token added.</p>`,
    ],
    callout: { kind: 'tip', text: `Rule: ${FORMULA.adv}. Early tokens in a good reply get the most credit when the value guess starts low.` },
    changes: [['+', 'value network as baseline']], metrics: chips('baseline', 'a second network', `${f2(s.mc[0])} down to ${f2(s.mc[5])}`),
    scene: () => tableCard('Return minus value (our toy)', [['token', 14, 'start'], ['value', 270, 'end'], ['advantage', 406, 'end']], ORD.map((o, t) => [o, f1(REPLY.V[t]), f2(s.mc[t])]), 'credit by surprise', 0),
  },
  {
    short: 'The value net', chapter: 'concept', title: 'Where the value guess comes from',
    body: [
      `<p>The value network is trained at the same time as the policy, to predict the return from each prefix. In TRL ${TRL_VERSION} the loop that builds the advantages also builds the target: ${code('trlReturns')}. In our toy that gives ${s.returns.map(f2).join(', ')}. Its loss is added with weight ${code('trlVf')}.</p>`,
      `<p>This costs a second model that must be trained and kept in memory (our reading of the loop; we did not measure the memory). It also means the guess is poor early in training (our reading: it starts untrained). That matters in the next steps: how much we lean on the guess decides how much error it adds.</p>`,
    ],
    callout: { kind: 'warn', text: 'The value network starts out wrong. Any method that leans on it inherits its mistakes.' },
    changes: [['+', 'value target = advantages + values']], metrics: chips('value network', 'a second model', 'a target per token'),
    scene: () => textCard('The value network in the loop', [
      'policy writes the reply',
      'reward model scores the end',
      'value network guesses each prefix',
      'returns = advantages + values train it',
    ], 'a second network'),
  },
  {
    short: 'TD error', chapter: 'concept', title: 'One step: the TD error',
    body: [
      `<p>A cheap way to find the advantage of one token: look only at the next state. The <b>TD error</b> (temporal difference) is ${FORMULA.td}. It asks: did the value guess go up by more than it should, after the reward we saw? The discount γ shrinks later rewards; we set it to ${f1(REPLY.gamma)}, so nothing shrinks (lesson 8.11 covers the discount).</p>`,
      `<p>In our toy the guess rises from ${f1(REPLY.V[2])} to ${f1(REPLY.V[3])} across the third token, so its TD error is ${f2(s.g0.delta[2])}. By token the TD errors are ${s.g0.delta.map(f2).join(', ')}. The last token has no next state: the reply is over, so its next value is zero and the reward ${f1(s.score)} arrives: ${f1(s.score)} − ${f1(REPLY.V[5])} = ${f2(s.g0.delta[5])}.</p>`,
    ],
    callout: { kind: 'insight', text: 'A token whose arrival makes the value guess jump up has a positive TD error.' },
    changes: [['+', 'one-step advantage']], metrics: chips('next state only', 'trusts the guess', `${f2(s.g0.delta[5])} to ${f2(s.g0.delta[0])}`),
    scene: () => tableCard('TD error per token', [['token', 14, 'start'], ['value now', 190, 'end'], ['value next', 300, 'end'], ['TD error', 406, 'end']],
      ORD.map((o, t) => [o, f1(REPLY.V[t]), f1(t < 5 ? REPLY.V[t + 1] : 0), f2(s.g0.delta[t])]), 'the guess moved', 2),
  },
  {
    short: 'Bias or noise', chapter: 'concept', title: 'One step trusts the guess; the full sum trusts the dice',
    body: [
      `<p>Two words first. <b>Bias</b>: an error that stays on average however many samples you take. <b>Variance</b>: how much the estimate jumps around from one sample to the next. Now the two ends. Use only the one-step TD error and you lean on the value network. The paper describes such actor-critic methods as "${say('actor')}". Add up all the real rewards after the token and you do not lean on it, but "${say('unfav')}"</p>`,
      `<p>The paper's warning about bias: "${say('pernicious')}"</p>`,
      `<p>Of the full sum the paper says: "${say('mcEnd')}" Of the one-step error: "${say('tdEnd')}" For values of λ strictly between the ends, the estimator "${say('mid')}" λ.</p>`,
    ],
    callout: { kind: 'warn', text: 'Bias does not average away; variance does, with more samples. That is why people tolerate some noise.' },
    changes: [['~', 'bias against variance']], metrics: chips('two ends', 'bias or noise', 'a dial between'),
    scene: () => textCard('The two ends', [
      'one step: smooth, but leans on the guess',
      'whole sum: fair, but noisy',
      'GAE: a dial from one to the other',
    ], 'bias against noise'),
  },
  {
    short: 'GAE', chapter: 'concept', title: 'GAE: a weighted sum of TD errors',
    body: [
      `<p>Generalized advantage estimation adds the TD errors of the tokens ahead, each with less weight: ${FORMULA.weight}. The dial λ (lambda) sets how fast the weights fall.</p>`,
      `<p>At λ = ${first.lam} only the first TD error counts. At λ = ${last.lam} all count equally and the sum is the return after the token minus the value of that token's state; we checked it in our toy: the two calculations differ by at most ${f2(s.maxDiff)}. The paper says of this end: "${say('mcEnd')}"</p>`,
      `<p>With ${EXPR.gl}, the weights for a TD error ${WEIGHT_AT.map((l) => `${l}`).join(', ')} tokens ahead are ${s.weights.map((w) => f3(w.w)).join(', ')} (our arithmetic). Adding the weights gives ${FORMULA.horizon} = ${f1(s.horizon)}: our reading is that GAE looks about that many tokens ahead. So each token's advantage mostly reflects the next few dozen tokens, not a long reply's far end.</p>`,
    ],
    callout: { kind: 'insight', text: 'λ sets how far ahead the estimate looks: zero is one step, one is the whole reply.' },
    changes: [['+', 'weights fall by γλ each token']], metrics: chips('sum of TD errors', 'one dial, λ', `looks about ${f1(s.horizon)} ahead`),
    scene: () => tableCard('Weight on a TD error l tokens ahead', [['l tokens ahead', 14, 'start'], ['weight', 406, 'end']], s.weights.map((w) => [String(w.l), f3(w.w)]), `${EXPR.gl}`, 3),
  },
  {
    short: 'The dial', chapter: 'concept', title: 'Turning the dial in a small chain',
    body: [
      `<p>A toy with a known answer. A chain of ${CHAIN.T} steps. After action one, each step pays ${CHAIN.m1} on average with random noise of up to ${CHAIN.noise} either way. The value network is wrong in one fixed way: it ignores the action and expects ${CHAIN.c} per step, which is the average over both actions. So the true advantage of action one is (${CHAIN.m1} − ${CHAIN.c}) × ${CHAIN.T} = ${f2(s.ch.truth)} (our arithmetic).</p>`,
      `<p>We draw ${fmtInt(CHAIN.episodes)} seeded episodes and compute the estimate for each λ. Mean, spread (standard deviation) and root-mean-square error against the truth:</p>`,
      `<p>${lamRows.map((r) => `λ ${r.lam}: ${f2(r.mean)}, ${f2(r.std)}, ${f2(r.rmse)}`).join('; ')}. At λ ${first.lam} the estimate is steady but nearly blind to the action (bias ${f2(first.bias)}); at λ ${last.lam} it is right on average (bias ${f2(last.bias)}) but the spread is ${f2(last.std)}. The smallest total error in this list is at λ ${s.ch.best.lam}.</p>`,
      `<p>That is our toy: it would move if the value network were less wrong or the noise smaller, and nothing here says one λ suits every task. The paper's experiments also found intermediate values best: on cart-pole, γ in ${range(PAPER.cart.gamma)} and λ in ${range(PAPER.cart.lam)}; on a simulated biped, γ in ${range(PAPER.biped.gamma)} and λ in ${range(PAPER.biped.lam)}.</p>`,
    ],
    callout: { kind: 'insight', text: 'Low λ: steady and wrong. High λ: right on average and noisy. The best total error is in between.' },
    changes: [['~', 'trade bias for variance']], metrics: chips(`λ ${first.lam} to ${last.lam}`, `spread up to ${f2(last.std)}`, `best error at λ ${s.ch.best.lam}`),
    scene: () => tableCard('The chain: estimate of the true advantage', [['λ', 14, 'start'], ['mean', 150, 'end'], ['spread', 280, 'end'], ['error', 406, 'end']],
      lamRows.map((r) => [String(r.lam), f2(r.mean), f2(r.std), f2(r.rmse)]), `truth ${f2(s.ch.truth)}`, lamRows.indexOf(s.ch.best)),
  },
  {
    short: 'One pass', chapter: 'concept', title: 'Computing it in one backward pass',
    body: [
      `<p>The weighted sum has a shortcut: ${FORMULA.gae}. Start at the last token and walk back, carrying the running value. TRL ${TRL_VERSION}'s ${code('trlDelta')} and then ${code('trlRecur')}. At the end of the reply: ${code('trlLast')}, which is the zero we used.</p>`,
      `<p>For our toy at ${EXPR.gl}: advantages ${s.g95.adv.map(f2).join(', ')} (against ${s.mc.map(f2).join(', ')} at λ = ${last.lam} and ${s.g0.delta.map(f2).join(', ')} at λ = ${first.lam}). In all three the first token gets the most credit and the last the least. Run the Python cell below to see them.</p>`,
    ],
    callout: { kind: 'tip', text: `Go backward: ${FORMULA.gae}. One pass over the reply, no nested sums.` },
    changes: [['+', 'one pass, last token to first']], metrics: chips('a recursion', 'one pass', `${f2(s.g95.adv[5])} to ${f2(s.g95.adv[0])}`),
    scene: () => tableCard('Advantages by token (our toy)', [['token', 14, 'start'], ['TD error', 170, 'end'], [`λ ${REPLY.lam}`, 290, 'end'], [`λ ${last.lam}`, 406, 'end']],
      ORD.map((o, t) => [o, f2(s.g0.delta[t]), f2(s.g95.adv[t]), f2(s.g1.adv[t])]), `${EXPR.gl}`, 0),
  },
  {
    short: 'RLHF', chapter: 'concept', title: 'The settings used in RLHF',
    body: [
      `<p>In Hugging Face's TRL ${TRL_VERSION}, the PPO settings are ${code('trlGamma')} and ${code('trlLam')}; the clip range is ${code('trlClip')} (lesson 8.13). The blog on OpenAI-style RLHF code says of the discount: "${say('hfGamma')}".</p>`,
      `<p>The reward is not only the end score. That blog says: "${say('hfKl')}" to the rewards, so the policy stays near the starting model (lesson 8.14). In our toy the reward before the last token is zero; real runs add a small term at every token.</p>`,
      `<p>The default λ sits inside the cart-pole range the paper found (λ in ${range(PAPER.cart.lam)}) and the default γ sits above its range (γ in ${range(PAPER.cart.gamma)}); we found no source tying the RLHF values to those experiments, so treat them as a library's choice, not a result.</p>`,
    ],
    callout: { kind: 'tip', text: 'Library defaults are a start. Read the loop for your pinned release.' },
    changes: [['+', `γ ${TRL.gamma}, λ ${TRL.lam}`]], metrics: chips('discount and λ', 'one value network', `γ ${f1(TRL.gamma)}, λ ${f2(TRL.lam)}`),
    scene: () => textCard(`TRL ${TRL_VERSION} PPO defaults`, [
      `discount γ: ${f1(TRL.gamma)}`,
      `λ: ${f2(TRL.lam)}`,
      `reward: score at the end + a KL term per token`,
      'advantages whitened per batch',
    ], 'read your library'),
  },
  {
    short: 'Bugs', chapter: 'concept', title: 'Three places this goes wrong',
    body: [
      `<p><b>Replies run together.</b> Two replies of three tokens sit in one buffer (our made-up values). Computed on its own, the first reply's last token has advantage ${f2(s.bf.lastRight)}. If the loop does not stop at its end, it looks ahead into the second reply and gets ${f2(s.bf.lastWrong)}, a leak of ${f2(s.leak)} (our arithmetic). The loop must reset at every reply end.</p>`,
      `<p><b>Padding.</b> Short replies in a batch are padded. TRL zeroes values and rewards after the reply end: ${code('trlMask')}. Our reading: because each row is one reply, no reset is needed there; the mask does that job.</p>`,
      `<p><b>No whitening.</b> Before the PPO loss, advantages are whitened. The blog describes OpenAI's version as "${say('hfWhiten')}". TRL's line is ${code('trlWhiten')}, and its mask keeps padding out. Our toy's advantages have mean ${f2(s.wh.mean)} and spread ${f2(s.wh.std)}; whitened they run from ${f2(s.wh.out[0])} to ${f2(s.wh.out[5])}: ${FORMULA.whiten}. Whitening also turns the later tokens negative: they were below the batch's average, even though their raw advantages were positive.</p>`,
    ],
    callout: { kind: 'warn', text: 'Check three things: stop at each reply end, mask padding, whiten before the loss.' },
    changes: [['~', 'reset, mask, whiten']], metrics: chips('three checks', 'a few lines each', `leak ${f2(s.leak)} if skipped`),
    scene: () => barsCard('Last token of the first reply', [
      { label: 'with a stop', v: s.bf.lastRight, text: f2(s.bf.lastRight), color: COL.hit },
      { label: 'no stop', v: s.bf.lastWrong, text: f2(s.bf.lastWrong), color: COL.changed },
    ], 'a missing stop leaks credit'),
  },
  {
    short: 'Recap', chapter: 'result', title: 'What GAE buys and what it costs',
    body: [
      `<p>What we built: an advantage is return minus a guess; the TD error is the one-step version; GAE blends them with λ and is one backward pass. A middle λ trades some bias for much less noise; the best value depends on how wrong the value network is.</p>`,
      `<p>What it costs: a second network to train, a loop to get right at reply ends and padding, and settings to watch. Next: how PPO uses these advantages without one big step breaking training (lesson 8.13).</p>`,
    ],
    callout: { kind: 'tip', text: 'Advantage: return minus a guess. GAE: that guess, blended by λ.' },
    changes: [['+', 'advantages ready for PPO']], metrics: chips('GAE', 'a value network', 'less noisy credit'),
    scene: () => textCard('Advantages and GAE', [
      'advantage: better than expected',
      'TD error: one step, leans on the guess',
      'GAE: weights fall by γλ per token',
      'one backward pass, whiten before use',
    ], 'return minus a guess'),
  },
];

export const lesson = {
  id: 't8-advantages-gae', number: '8.12', track: 'Track 8: Post-training', section: 'Lessons',
  title: 'Advantages and GAE',
  summary: 'How a single end-of-reply score becomes a credit for each token: the advantage, the one-step TD error, and GAE with its dial between bias and noise, with small toys you can run.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '8.13 PPO', nextHref: '#/8.13/1',
  metrics: [{ key: 'idea', label: 'Idea' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What an advantage is and why we subtract a guess', step: 2 },
    { text: 'The TD error and its bias against noise', step: 5 },
    { text: 'GAE and the λ dial', step: 7 },
    { text: 'The backward pass and the usual bugs', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t8-advantages-gae.py', import.meta.url), 'The six-token reply, the seeded chain and the two-reply buffer. Change a value, the lambda or the seed and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t8-advantages-gae/math.js'),
  },
};
