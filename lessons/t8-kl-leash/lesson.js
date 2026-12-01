// Lesson 8.14: The KL leash. Every fact comes from ./math.js; no number is typed here
// (tests/check-t8-kl-leash.mjs fails if one is).
import {
  story, quiz, say, CMD, EXPR, FORMULA, PRACTICE, SAMPLE, RUN, TOY, EX,
  SOURCES, CHECKED, WORK, DEEPER, TRL_VERSION, fmtInt, f2, f3, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const qt = (k) => `"${esc(say(k))}"`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (beta, moves, watch) => ({ beta: metric(beta, 'the dial'), moves: metric(moves, 'what it moves'), watch: metric(watch, 'what to watch') });
const w = s.w, sw = s.sw, lo = sw[0], hi = sw[sw.length - 1], mid = sw[3], ref = s.ref, m = s.smp;
const [runLow, runMid, runHigh, runAdapt] = s.runs;
const stepsRow = (r) => RUN.show.map((i, j) => [String(i), f2(r.shown[j].kl), f2(r.shown[j].beta)]);
const cols3 = (a, b, c) => [[a, 14, 'start'], [b, 250, 'end'], [c, 406, 'end']];
const cols4 = (a, b, c, d) => [[a, 14, 'start'], [b, 190, 'end'], [c, 300, 'end'], [d, 406, 'end']];

const steps = [
  {
    short: 'Gamed reward', chapter: 'problem', title: 'A reward alone gets gamed',
    body: [
      `<p>After supervised fine-tuning (lesson 8.3), many teams train the model again with reinforcement learning. The model writes replies, a <b>reward model</b> scores them (a small model trained on human votes, lesson 8.9), and the weights move toward replies that score higher. The model being trained is called the <b>policy</b>. The reward model is only a stand-in for what people want, a <b>proxy</b>.</p>`,
      `<p>The danger is that the policy finds replies the proxy loves and people do not. Our toy has ${s.n} possible replies for one prompt. The last one repeats praise words. The reference model (the model we started from) writes it ${pct(TOY.ref[TOY.exploit])} of the time. The reward model gives it ${f2(TOY.proxy[TOY.exploit])}, the best score of all, and a careful human would give ${f2(TOY.truth[TOY.exploit])}. These numbers are made up by us.</p>`,
      `<p>With almost no leash (a small beta, the dial explained in the next steps:${lo.beta} here), the best policy for the reward model's score puts ${pct(lo.exploit)} of its answers on that reply. The reward model's average score rises from ${f2(ref.proxy)} to ${f2(lo.proxy)}. The careful-human score falls from ${f2(ref.truth)} to ${f2(lo.truth)}. Our arithmetic, on a toy. Lesson 8.15 studies how real policies do this.</p>`,
    ],
    callout: { kind: 'warn', text: 'A rising reward-model score does not mean the answers are getting better.' },
    changes: [['+', 'a reward model that is wrong about one reply']], metrics: chips('not yet', 'nothing holds it back', `human ${f2(lo.truth)}`),
    scene: () => tableCard('Our toy: the repeated-praise reply', cols3('who', 'score', ''), [
      ['reference chance', pct(TOY.ref[TOY.exploit]), ''],
      ['reward model', f2(TOY.proxy[TOY.exploit]), ''],
      ['careful human', f2(TOY.truth[TOY.exploit]), ''],
    ], 'proxy and human disagree', 1),
  },
  {
    short: 'Why', chapter: 'concept', title: 'The reward model is only trusted near its data',
    body: [
      `<p>Why does the policy get away with it? A reward model was trained on replies from one model. Far from those replies, its scores are guesses. The policy is trained to hunt for the highest score, so it finds the places where the guess is too high.</p>`,
      `<p>The paper that put a leash on this (Ziegler et al., who fine-tuned a language model from human preferences) lists what the leash does: ${qt('zRole')}. (The r there is the reward.) InstructGPT's authors used it for the same purpose: ${qt('igPenalty')}</p>`,
      `<p>Our reading: the leash does not make the reward model better. It keeps the policy in the region where the reward model has seen examples, so its score is worth something.</p>`,
    ],
    callout: { kind: 'insight', text: 'Stay close to the model you started from, and the reward model stays roughly right.' },
    changes: [['+', 'a reason to stay near the start']], metrics: chips('the idea', 'how far it may go', 'drift from the start'),
    scene: () => textCard('Why a leash', [
      'the reward model saw replies from one model',
      'far from them, its scores are guesses',
      'the policy hunts for the highest guess',
      'so keep it near where the guesses are good',
    ], 'stay near the data'),
  },
  {
    short: 'The leash', chapter: 'concept', title: 'Freeze a reference, charge for drifting',
    body: [
      `<p>Before training, make a frozen copy of the starting model: the <b>reference</b>. Its weights never change. For each reply the policy writes, compare the two models token by token. For one token, take the policy's log-probability and subtract the reference's. (A log-probability is the log of the chance the model gave that token; it is zero or below.) Add these gaps over the whole reply. Multiply by beta, a number we set, and subtract it from the reward: ${FORMULA.reply}.</p>`,
      `<p>That sum is a one-reply estimate of the <b>KL divergence</b>: the average, over replies the policy writes, of how much more likely the policy finds them than the reference does. It is measured in nats, the unit you get when logs use base e. It is zero when the two models are the same and grows as they pull apart. TRL's RLOO trainer describes the setup: the reward has two parts, the reward model's score and ${qt('rlooReward')}.</p>`,
      `<p>The policy now pays for every reply that the reference would find unlikely. Beta sets the price. A larger beta is a shorter leash.</p>`,
    ],
    callout: { kind: 'insight', text: 'Reward minus beta times KL. The reference never changes, so the price is always measured from the same place.' },
    changes: [['+', 'a frozen reference model'], ['+', 'a price for drifting']], metrics: chips('beta', 'price of drifting', 'KL in nats'),
    scene: () => textCard('Score one reply', [
      'reward model score of the reply',
      'minus beta times (policy − reference)',
      'summed over every token of the reply',
      'the reference never changes',
    ], 'reward minus a price'),
  },
  {
    short: 'One reply', chapter: 'concept', title: 'A worked example: one reply, with a price',
    body: [
      `<p>Take a reply of ${EX.tokens} tokens. Say the policy gave each token a log-probability of ${f2(EX.lp)} and the reference gave ${f2(EX.lref)} (made-up numbers). The gap per token is ${EXPR.per}. Over the reply: ${EXPR.kl} nats. With beta at ${EX.beta}, the price is ${EXPR.pen}. If the reward model scored the reply ${f2(EX.reward)}, the net reward is ${EXPR.net}. Our arithmetic.</p>`,
      `<p>Two things to notice. First, a longer reply with the same gap per token pays more: five times as many tokens is ${f2(w.longKl)} nats and a price of ${f2(w.longPen)} (our arithmetic; real gaps vary by token). Second, this price is small beside the reward. Our reading: beta has to be chosen for the size of the reward numbers, which may be why published values differ so much (below).</p>`,
    ],
    callout: { kind: 'tip', text: 'Do this sum by hand once. Every logged KL number is this sum, averaged.' },
    changes: [['+', 'a hand-checkable example']], metrics: chips(String(EX.beta), 'net reward', `net ${f2(w.net)}`),
    scene: () => tableCard('One reply, step by step', cols3('step', 'value', ''), [
      ['gap per token', f2(w.per), ''],
      ['KL for the reply', f2(w.kl), ''],
      ['price', f2(w.pen), ''],
      ['net reward', f2(w.net), ''],
    ], 'reward minus the price', 3),
  },
  {
    short: 'Estimating KL', chapter: 'concept', title: 'The KL is estimated from samples',
    body: [
      `<p>We cannot add up every possible reply, so training estimates the KL from the replies it actually sampled. The simplest estimate is the sum of log-ratios above. TRL's RLOO docs use exactly that. One sampled gap can be below zero, because the policy may find a reply less likely than the reference does. The KL itself cannot be below zero, and the average of many samples should land near it, not below zero.</p>`,
      `<p>We tried it in the toy with ${fmtInt(SAMPLE.n)} seeded samples at beta ${SAMPLE.beta}. The exact KL is ${f3(m.exact)} nats. The mean of the log-ratios is ${f3(m.k1)}. ${fmtInt(m.neg1)} of the samples had a log-ratio below zero. The most negative was ${f2(m.smallest)}. Our arithmetic; a different seed gives a different mean.</p>`,
      `<p>TRL's GRPO trainer uses a different estimate (the one described by Schulman, which is in their docs): ${FORMULA.k3}. In the toy it averaged ${f3(m.k3)} and was never below zero in a single sample (${m.neg3} samples). Our reading: that makes it less noisy to read, which is a reason to choose it.</p>`,
    ],
    callout: { kind: 'tip', text: 'A negative KL on one sample is normal. Judge the average over a batch.' },
    changes: [['+', 'a log-ratio estimate'], ['+', 'a never-negative estimate']], metrics: chips('same beta', 'noise in KL', `exact ${f2(m.exact)}`),
    scene: () => tableCard('Toy: estimating the KL', cols3('estimate', 'mean', 'below zero'), [
      ['exact', f3(m.exact), ''],
      ['log-ratio', f3(m.k1), fmtInt(m.neg1)],
      ['GRPO style', f3(m.k3), String(m.neg3)],
    ], 'exact against sampled', 0),
  },
  {
    short: 'Best policy', chapter: 'concept', title: 'The best policy for each beta',
    body: [
      `<p>In the toy we can find the policy that scores best on "reward minus beta times KL" exactly. Our derivation (the test checks it against gradient steps): the best policy has each reply's chance equal to ${FORMULA.best}. In words, every reply gets the reference's chance times a boost that grows with its reward. A small beta makes the boost enormous; a large beta makes it almost one, so the policy stays at the reference.</p>`,
      `<p>The table shows what that gives. Reading down, beta grows and the policy moves less. At beta ${lo.beta} the KL is ${f2(lo.kl)} nats (the most the toy allows is ${f2(s.maxKl)}, when every answer is the repeated one) and the human score is ${f2(lo.truth)}. At beta ${mid.beta} the KL is ${f2(mid.kl)} and the human score ${f2(mid.truth)}, above the reference's ${f2(ref.truth)}. At beta ${hi.beta} nothing moves: KL ${f2(hi.kl)}.</p>`,
      `<p>Our reading: the middle is where the leash earns its keep. The reward model's score keeps falling as beta grows, because we are asking it for less. The score that matters, the human one, is higher in the middle than at either end.</p>`,
    ],
    callout: { kind: 'insight', text: 'Lower beta always gives a higher reward-model score. The human score is best in the middle.' },
    changes: [['~', 'beta: from loose to tight']], metrics: chips('beta', 'how far it moves', `KL ${f2(lo.kl)} to ${f2(hi.kl)}`),
    scene: () => tableCard('Toy: best policy for each beta', cols4('beta', 'reward model', 'human', 'KL'), sw.map((r) => [String(r.beta), f2(r.proxy), f2(r.truth), f2(r.kl)]), 'the middle wins', sw.indexOf(s.bestTruth)),
  },
  {
    short: 'Too small, too big', chapter: 'concept', title: 'What a beta that is too small or too large looks like',
    body: [
      `<p>Too small: the policy runs to the reply the proxy overrates. At beta ${lo.beta}, ${pct(lo.exploit)} of the answers are the repeated-praise reply. At beta ${sw[1].beta}, still ${pct(sw[1].exploit)}. The reward model's score looks great and the answers are worse.</p>`,
      `<p>Too large: the policy does not move. At beta ${hi.beta} the KL is ${f2(hi.kl)} and the reward model's score is ${f2(hi.proxy)}, the reference's own (${f2(ref.proxy)}). You paid for a reward model and a training run and got the model you started with. Our toy; real runs have many more replies, so the change is spread out, but the two failures look the same.</p>`,
      `<p>InstructGPT ran this test on a real model. Their words: ${qt('igTune')} ${qt('igBoth')} The measure was a human rating score (Likert); the saved text does not give the model size for that figure. They report ${qt("igBest")}. Their run used ${PRACTICE.instructgpt}.</p>`,
    ],
    callout: { kind: 'warn', text: 'Too small: the policy escapes. Too large: it never leaves. Both look fine on the reward alone.' },
    changes: [['~', 'beta: both ends fail']], metrics: chips('beta', 'policy or leash', `repeated ${pct(lo.exploit)} to ${pct(hi.exploit)}`),
    scene: () => barsCard('Share on the repeated reply', sw.map((r) => ({ label: `beta ${r.beta}`, v: r.exploit, text: pct(r.exploit), color: r.exploit > 0.5 ? COL.changed : r.exploit > ref.exploit * 2 ? COL.mixed : COL.hit })), 'small beta escapes'),
  },
  {
    short: 'Real values', chapter: 'concept', title: 'The values people actually used',
    body: [
      `<p>Published runs chose small fixed values. InstructGPT used beta ${PRACTICE.instructgpt}, with the SFT model as the reference. Llama 2-Chat's PPO stage used ${PRACTICE.llama7} for its 7B and 13B models and ${PRACTICE.llama70} for the 34B and 70B ones. Ziegler et al. used ${PRACTICE.zieglerCnn} for CNN/Daily Mail summaries and ${PRACTICE.zieglerTldr} for TL;DR.</p>`,
      `<p>The libraries have their own defaults. TRL ${TRL_VERSION}: RLOOConfig ${PRACTICE.rloo}, GRPOConfig ${PRACTICE.grpo}. GRPOConfig's own help text says the DeepSeek-R1 paper used ${PRACTICE.deepseek}.</p>`,
      `<p>Do not copy a number into another setup. Our reading: the right beta depends on the size of the reward numbers, the length of replies and the model, and none of these papers shares them in a form you can compare. Use these as a range for a first try, then watch the KL (below).</p>`,
    ],
    callout: { kind: 'tip', text: 'Published betas are small and differ by setup. Take the closest one as a start, then watch the KL.' },
    changes: [['+', 'published betas, each with its setup']], metrics: chips(`${PRACTICE.llama70} to ${PRACTICE.zieglerCnn}`, 'a first try', 'KL, from step zero'),
    scene: () => tableCard('Published beta values', cols3('setup', 'beta', ''), [
      ['InstructGPT PPO', String(PRACTICE.instructgpt), ''],
      ['Llama 2 7B, 13B', String(PRACTICE.llama7), ''],
      ['Llama 2 34B, 70B', String(PRACTICE.llama70), ''],
      ['TRL RLOO default', String(PRACTICE.rloo), ''],
      ['TRL GRPO default', String(PRACTICE.grpo), ''],
    ], 'small, and all different'),
  },
  {
    short: 'Watching KL', chapter: 'concept', title: 'Reading the KL curve',
    body: [
      `<p>We ran gradient steps on the toy with three fixed betas (our arithmetic; the step count and size are ours). Every curve starts at zero, because at step zero the policy is the reference. At beta ${runLow.beta} the KL grows to ${f2(runLow.last.kl)} and keeps going: a policy that is escaping. At beta ${runMid.beta} it levels near ${f2(runMid.last.kl)} (the exact best policy has ${f2(mid.kl)}, the same, as it should). At beta ${runHigh.beta} it stays at ${f2(runHigh.last.kl)}.</p>`,
      `<p>So the first thing to check is the shape. Zero from the start and flat: the leash is too tight, or off (see the step on leaving it out). Climbing without limit while the reward climbs: too loose. TRL logs it for you: ${qt('grpoLog')} We did not try a spike or an oscillation in the toy.</p>`,
      `<p>Our reading: plot KL beside the reward and beside a score you trust. If the reward rises and KL rises without bound, stop and read some answers.</p>`,
    ],
    callout: { kind: 'tip', text: 'KL must start at zero. If it does not, the reference is not the model you started from.' },
    changes: [['+', 'KL against step, from the first step']], metrics: chips('fixed', 'shape of the curve', 'KL against step'),
    scene: () => tableCard('Toy: KL at each step', [['step', 14, 'start'], ...s.runs.slice(0, 3).map((r, i) => [`beta ${r.beta}`, [210, 310, 406][i], 'end'])], RUN.show.map((st, j) => [String(st), ...s.runs.slice(0, 3).map((r) => f2(r.shown[j].kl))]), 'KL starts at zero', 0),
  },
  {
    short: 'Adaptive beta', chapter: 'concept', title: 'Letting a controller set beta',
    body: [
      `<p>Ziegler et al. found that runs with the same beta but different seeds ${qt('zSeeds')} KL, which makes them hard to compare. So for some experiments they set a target KL and let beta adjust: ${FORMULA.controller}. If the KL is above target, beta rises; below, it falls. The change per step is capped, at most ${pct(s.cap, 0)} of beta.</p>`,
      `<p>In the toy we started at beta ${runAdapt.beta} with a target of ${RUN.target} nats. The KL climbed to ${f2(runAdapt.peak)} before beta had grown enough, then came back and settled at ${f2(runAdapt.last.kl)}. Beta ended at ${f2(runAdapt.last.beta)}. A slow controller overshoots first. Our arithmetic, on a toy.</p>`,
      `<p>Our reading: this only moves the question, because you still pick the target. The large published runs above used a fixed beta instead.</p>`,
    ],
    callout: { kind: 'insight', text: 'An adaptive beta holds KL near a target. You still have to choose the target.' },
    changes: [['+', 'a target KL'], ['~', 'beta follows the KL']], metrics: chips('adaptive', 'beta, per step', `peak KL ${f2(runAdapt.peak)}`),
    scene: () => tableCard('Toy: adaptive beta', cols3('step', 'KL', 'beta'), stepsRow(runAdapt), 'beta follows the KL', 3),
  },
  {
    short: 'Where KL lives', chapter: 'concept', title: 'In the reward or in the loss, and when it is left out',
    body: [
      `<p>Trainers put the penalty in two places. In RLOO it is folded into the reward: ${qt('rlooNoGrad')} In GRPO (lesson 8.19: it scores a group of replies against each other) it is a term in the loss: TRL's RLOO page says GRPO ${qt('grpoLoss')}.</p>`,
      `<p>And sometimes it is left out. TRL's GRPO page: ${qt('grpoZero')} Their reason: ${qt('grpoNot')} Our reading: those studies use answers that can be checked (right or wrong), where a reward model has no blind spot to exploit. With a learned reward model the argument above still stands.</p>`,
      `<p>Leaving it out also saves memory. GRPOConfig: ${qt('grpoMem')} A reference copy of Qwen3-8B in BF16 is about ${s.gb.toFixed(1)} GB of weights (the saved file sizes, our arithmetic), before any gradients or optimizer state.</p>`,
    ],
    callout: { kind: 'tip', text: 'Beta of zero means no KL term and no reference model in memory. Check which you meant.' },
    changes: [['+', 'KL in the reward (RLOO)'], ['+', 'KL in the loss (GRPO)'], ['-', 'KL left out']], metrics: chips('where it sits', 'memory, gradient path', `${s.gb.toFixed(1)} GB reference`),
    scene: () => tableCard('Where each trainer puts the KL', cols3('trainer', 'KL term', 'default beta'), [
      ['RLOO', 'in the reward', String(PRACTICE.rloo)],
      ['GRPO', 'in the loss', String(PRACTICE.grpo)],
    ], 'reward or loss', 0),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'Setting and watching the leash',
    body: [
      `<p>Before: pick a beta from a published setup like yours, and confirm the trainer loads a reference and logs the KL (${raw(CMD.grpoBeta)} and ${raw(CMD.rlooBeta)} are where TRL takes it). During: plot KL beside the reward from step zero, and read some answers yourself. Our reading: if the KL runs away, raise beta; if it never leaves zero and the reward is flat, lower it. After: judge the run by something the reward model never saw.</p>`,
      `<p>What we could not show here: a real run. The toy is six made-up replies with made-up rewards, so it shows the shapes, not the numbers a language model would give. The published betas come from the saved papers and TRL ${TRL_VERSION}. We did not check how any of those teams chose their beta beyond what each paper says, and we did not check the memory use of a full run.</p>`,
      `<p>Next: reward hacking, how a real policy games the reward and how to catch it (lesson 8.15).</p>`,
    ],
    callout: { kind: 'tip', text: 'Pick from a published setup, plot KL from step zero, and read some answers yourself.' },
    changes: [['+', 'four things to check']], metrics: chips('a first try', 'what you can see', 'KL, reward, answers'),
    scene: () => textCard('During an RL run', [
      'plot KL beside the reward',
      'KL starts at zero',
      'runaway KL: raise beta',
      'read answers, not only scores',
    ], 'watch the KL'),
  },
];

export const lesson = {
  id: 't8-kl-leash', number: '8.14', track: 'Track 8: Post-training', section: 'Lessons',
  title: 'The KL leash',
  summary: 'Why reinforcement learning from a reward model subtracts a KL term, how to score one reply with it, what a beta that is too small or too large looks like in a small toy, which values published runs used, and how to watch the KL.',
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '8.15 Reward hacking', nextHref: '#/8.15/1',
  metrics: [{ key: 'beta', label: 'Beta' }, { key: 'moves', label: 'Moves' }, { key: 'watch', label: 'Watch' }],
  legend: [],
  goals: [
    { text: 'Why a reward alone gets gamed', step: 1 },
    { text: 'Score one reply with a KL price', step: 4 },
    { text: 'What a beta too small or too large does', step: 7 },
    { text: 'Which betas people used and how to watch KL', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t8-kl-leash.py', import.meta.url), 'Builds the six-reply toy, scores one reply with a KL price, finds the best policy for several betas, compares two ways to estimate the KL from samples, and trains with a fixed and an adaptive beta. Change a beta or a reward and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t8-kl-leash/math.js'),
  },
};
