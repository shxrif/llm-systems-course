// Lesson 8.13: PPO. Every fact comes from ./math.js; no number is typed here
// (tests/check-t8-ppo.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, TOY, TOKEN, EPSS, TRACE,
  SOURCES, CHECKED, WORK, DEEPER, f2, f3, pct, times,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const qt = (k) => `"${esc(say(k))}"`;
const chips = (term, number, watch) => ({ term: metric(term, 'the idea'), number: metric(number, 'the number'), watch: metric(watch, 'what to watch') });
const n = s.none, c = s.clip;
const names = ['worst', 'low', 'high', 'best'];
const rowP = (p) => p.map(f2).join(', ');
const L = s.loopNone, LC = s.loopClip;
const eps = s.loopEps;
const o = s.oneNone, oc = s.oneClipStats;

const steps = [
  {
    short: 'Reuse', chapter: 'problem', title: 'One batch is expensive, so we want to reuse it',
    body: [
      `<p>Lesson 8.11 showed how a policy learns from rewards. The <b>policy</b> is the model's way of choosing the next token. A <b>rollout</b> is the step where the policy writes replies and a reward model scores them. Writing replies takes compute, and a new batch needs new replies. Our reading: so you want to learn as much as you can from each batch before you throw it away.</p>`,
      `<p>The temptation is to take many gradient steps on the same batch. Ordinary policy gradient does not. The PPO paper's abstract: ${qt('oneUpdate')} And reuse without a limit is risky. On taking many steps on one trajectory, the paper says ${qt('destructive')}.</p>`,
      `<p>Why (our reading): the batch was written by the old policy. After each step the policy changes, and the old samples describe it less and less. The <b>advantage</b> of a reply, how much better it scored than the batch average (lesson 8.12), was measured for the old policy. A big step trusts that stale measurement too far. PPO adds one small change that limits this: the <b>clip</b>.</p>`,
    ],
    callout: { kind: 'insight', text: 'Reusing a batch is the goal. The risk is trusting old samples about a policy that has moved.' },
    changes: [['+', 'many gradient steps per batch'], ['-', 'one update per batch']], metrics: chips('stale samples', 'one batch, many steps', 'how far the policy moved'),
    scene: () => textCard('Why reuse a batch?', [
      'a new batch needs new replies',
      'one batch can feed many steps',
      'but the batch came from the old policy',
      'the farther we move, the staler it is',
    ], 'stale samples'),
  },
  {
    short: 'Toy', chapter: 'concept', title: 'Our toy: four replies and noisy rewards',
    body: [
      `<p>We cannot train Qwen3-8B here, so the toy keeps only the shape of the problem. There is one prompt and ${s.K} possible replies. The policy picks one by <b>softmax</b>, which turns scores into probabilities that add up to one. Reply by reply, the true mean rewards are ${TOY.mu.map(f2).join(', ')}. The reward we see is that plus noise of up to ${f2(TOY.sigma)}, so one sample says little.</p>`,
      `<p>A <b>batch</b> is ${s.N} replies drawn from the current policy. The advantage of each is its reward minus the batch average. A uniform policy scores ${f2(s.J0)}; always choosing the best reply would score ${f2(s.JBEST)}. In our first batch the replies were drawn this many times, worst to best: ${s.counts.join(', ')}. The worst was never drawn; the batch has no news about it.</p>`,
      `<p>Everything here comes from a seeded generator. Nothing is measured on a language model or a GPU. It shows behaviour, and the numbers do not carry over to real runs.</p>`,
    ],
    callout: { kind: 'tip', text: 'Noise is on purpose: each batch is a small, noisy look at the true rewards.' },
    changes: [['+', 'a policy over four replies'], ['+', 'noisy rewards, advantage from the batch']], metrics: chips('batch of replies', `${s.N} samples`, `start score ${f2(s.J0)}`),
    scene: () => tableCard('Our toy, first batch', [['reply', 14, 'start'], ['true reward', 250, 'end'], ['times drawn', 406, 'end']],
      names.map((nm, k) => [nm, f2(TOY.mu[k]), String(s.counts[k])]), 'noisy rewards'),
  },
  {
    short: 'Ratio', chapter: 'concept', title: 'The ratio: how far has the policy moved?',
    body: [
      `<p>To reuse a batch we need a number for how much each reply's probability has changed. That is the <b>ratio</b>: ${FORMULA.ratio}. It is exactly one when the new policy equals the old one. The plain objective multiplies each ratio by its advantage and averages. At ratio one its gradient is the ordinary policy gradient (lesson 8.11), so the first step is the same as plain policy gradient. In our toy a single step with or without the clip gives the same policy.</p>`,
      `<p>An example token, made up: the old policy gave it probability ${TOKEN.pOld} and the new one gives ${TOKEN.pNew}. So ${EXPR.ratio}: the token is now half again as likely. Its advantage is ${TOKEN.A}, so its plain term is ${EXPR.unclipped}.</p>`,
      `<p>Our reading for a chat model: each generated token is one choice, so every token has its own ratio. The paper says why the plain objective cannot be left alone: without a constraint it ${qt('excessive')} the ratio away from one.</p>`,
    ],
    callout: { kind: 'insight', text: 'The ratio is the measuring stick. One means no change; far from one means the batch is going stale.' },
    changes: [['+', 'a ratio for every sampled reply']], metrics: chips('ratio', times(s.tok.ratio), 'distance from one'),
    scene: () => textCard('One token, made-up numbers', [
      EXPR.ratio,
      EXPR.unclipped,
      'one means unchanged',
    ], 'new ÷ old'),
  },
  {
    short: 'No limit', chapter: 'concept', title: 'Many steps with no limit',
    body: [
      `<p>Now reuse the first batch for ${s.steps} gradient steps at rate ${s.lr}, plain objective, no clip. The probabilities of the four replies (worst to best) go from ${rowP(s.p0)} to ${rowP(n.p)}. The largest ratio among the drawn replies grows at every step: ${TRACE.filter((t) => t).map((t) => `${f2(n.rows[t].maxRatio)} after step ${t}`).join(', ')}.</p>`,
      `<p><b>KL</b> measures how far one probability distribution has moved from another; zero means identical (lesson 8.14 uses it again). From the old policy to the new one it is ${f2(n.kl)}. The score went from ${f2(s.J0)} to ${f2(n.J)}, so on this batch the move even paid. But look at where the probability went: most of it sits on a reply that is not the best. Our reading: in this batch that reply was drawn more often than the best one and had a similar average advantage, so the batch pushed it up more.</p>`,
      `<p>That is the bet a big step makes: ${s.N} noisy samples are enough to decide where the policy should go. The next steps show what that bet costs over several rounds.</p>`,
    ],
    callout: { kind: 'warn', text: 'With no limit the ratio keeps growing. The batch is trusted more at the very moment it is stalest.' },
    changes: [['~', `${s.steps} steps on one batch`], ['+', 'KL from the old policy']], metrics: chips('no clip', `largest ratio ${times(n.maxRatio)}`, `KL ${f2(n.kl)}`),
    scene: () => barsCard('Largest ratio, no clip', TRACE.map((t) => n.rows[t]).map((r) => ({ label: `step ${r.step}`, v: r.maxRatio, text: f2(r.maxRatio), color: r.maxRatio > s.hi ? COL.changed : COL.mixed })), 'the ratio keeps growing'),
  },
  {
    short: 'The clip', chapter: 'concept', title: 'The clip, and why the smaller of two',
    body: [
      `<p>PPO (proximal policy optimization) changes the objective. It computes two versions of each term: the plain one, and one where the ratio is first held inside a band, ${FORMULA.clipped}. We use ε = ${s.eps}, so the band runs from ${f2(s.lo)} to ${f2(s.hi)}. Then it takes the smaller: ${FORMULA.term}. The paper says the clipped term ${qt('removes')} the ratio outside the band.</p>`,
      `<p>Why the smaller? The paper: ${qt('onlyIgnore')} So the objective is ${qt('lower')}. Our example token: ${EXPR.ratio}. Plain: ${EXPR.unclipped}. Clipped: ${EXPR.clipped}. The smaller is ${f2(s.tok.term)}. That term does not change when the ratio moves, so its gradient is ${s.tok.grad}: the batch stops pushing this token up.</p>`,
      `<p>Note what the clip does not do. It does not stop a step; it removes the reward for going further. Next we check it in all six cases.</p>`,
    ],
    callout: { kind: 'insight', text: 'The clip never forbids a move. It only stops paying for moves beyond the band.' },
    changes: [['+', 'a band around one'], ['+', 'the smaller of two terms']], metrics: chips('clip and min', `band ${f2(s.lo)} to ${f2(s.hi)}`, 'terms with zero gradient'),
    scene: () => textCard('The clipped objective, in words', [
      `band: ${f2(s.lo)} to ${f2(s.hi)}`,
      'ratio inside: nothing changes',
      'ratio outside: take the smaller term',
      'smaller term can have zero gradient',
    ], 'no reward beyond the band'),
  },
  {
    short: 'Six cases', chapter: 'concept', title: 'Six cases, two with zero gradient',
    body: [
      `<p>The advantage is up or down, and the ratio is below, inside or above the band. That gives six cases. The Hugging Face course says it the same way: ${qt('hfSix')} ${qt('hfMin')} Our table runs each case at ε = ${s.eps}: ratio ${f2(s.cases[0].r)}, ${f2(s.cases[1].r)} and ${f2(s.cases[2].r)}, advantage up and down.</p>`,
      `<p>The gradient is zero in ${s.deadCases} of the ${s.cases.length}: advantage up with the ratio above the band, and advantage down with the ratio below it. The course: ${qt('hfZero')} Our reading: in both cases the policy has already moved as far as the advantage asked, so the batch stops asking for more.</p>`,
      `<p>The other cases keep their gradient, including the odd ones. A good reply whose ratio fell below the band still gets pushed back up, and a bad reply whose ratio rose above the band still gets pushed back down. The clip never blocks a repair.</p>`,
    ],
    callout: { kind: 'tip', text: 'Zero gradient only when moving further would look better. A repair is never blocked.' },
    changes: [['+', 'six cases'], ['~', 'two of them have zero gradient']], metrics: chips('six cases', `${s.deadCases} are zero`, 'advantage and ratio'),
    scene: () => tableCard('Six cases at the clip size', [['advantage', 14, 'start'], ['ratio', 160, 'end'], ['term', 260, 'end'], ['gradient', 406, 'end']],
      s.cases.map((k) => [k.A > 0 ? 'up' : 'down', `${f2(k.r)} ${k.band}`, f2(k.term), k.grad === 0 ? 'zero' : k.grad > 0 ? 'up' : 'down']), 'two zero cases'),
  },
  {
    short: 'With clip', chapter: 'concept', title: 'The same batch, now with the clip',
    body: [
      `<p>Same batch, same rate, ${s.steps} steps, ε = ${s.eps}. The probabilities end at ${rowP(c.p)}, against ${rowP(n.p)} without the clip. KL from the old policy: ${f2(c.kl)}, against ${f2(n.kl)}. Largest ratio: ${f2(c.maxRatio)}, against ${f2(n.maxRatio)}. Over all the steps, ${pct(c.deadShare)} of the terms had zero gradient.</p>`,
      `<p>The ratio still ends a little above the band (${f2(s.hi)}). A step can overshoot the edge, and each reply's update also moves the others, because they share the same scores. The clip works through the gradient, not through a hard stop. We come back to this in step nine.</p>`,
      `<p>On this one batch the clipped run gained less: score ${f2(c.J)} against ${f2(n.J)}. That is the price. It stayed near the policy that made the batch, so it trusted the batch less.</p>`,
    ],
    callout: { kind: 'insight', text: 'On one batch the clip gives up some gain. What it buys shows over many rounds.' },
    changes: [['~', 'ratio held near the band'], ['-', 'the runaway ratio']], metrics: chips('clip on', `largest ratio ${times(c.maxRatio)}`, `KL ${f2(c.kl)}`),
    scene: () => tableCard('One batch after the steps', [['reply', 14, 'start'], ['start', 190, 'end'], ['no clip', 300, 'end'], ['clip', 406, 'end']],
      names.map((nm, k) => [nm, f2(s.p0[k]), f2(n.p[k]), f2(c.p[k])]), 'same batch, two outcomes'),
  },
  {
    short: 'Many rounds', chapter: 'concept', title: 'Many rounds in a row',
    body: [
      `<p>A real run repeats: sample a fresh batch from the current policy, take the steps, repeat. We ran ${s.iters} rounds, ${s.runs} times from the start, at rate ${s.lr}. A run is <b>locked</b> if it ends with more than nine tenths of its probability on one reply that is not the best. Without the clip, ${L.locked} of ${s.runs} runs locked on a wrong reply. With ε = ${s.eps}, ${LC.locked} did.</p>`,
      `<p>Our reading of why. In a noisy batch one reply gets lucky, a big step moves nearly all the probability onto it, and then later batches contain almost only that reply. They carry no news about the others, so the policy cannot find its way back. Mean <b>entropy</b>, how spread out the choice is, shows it: ${f2(L.meanH)} without the clip, ${f2(LC.meanH)} with it. Mean score: ${f2(L.meanJ)} against ${f2(LC.meanJ)}.</p>`,
      `<p>The clip size matters: ${EPSS.map((e, i) => `ε = ${e} gives score ${f2(eps[i].meanJ)} and ${eps[i].locked} locked`).join('; ')}. In our toy the biggest of the three did best and the smallest scored lowest. The paper's own sweep, on seven robot-control tasks, scored best at ${s.paper.bestEps}. With no clip its average was negative because, for one task, ${qt('noClipScore')}. Different tasks, so we only note the pattern.</p>`,
    ],
    callout: { kind: 'warn', text: 'The damage of a big step shows over rounds: the policy stops exploring and cannot recover.' },
    changes: [['+', 'runs locked on a wrong reply'], ['~', 'the clip keeps the policy exploring']], metrics: chips('many rounds', `${L.locked} locked, no clip`, `${LC.locked} locked, clip`),
    scene: () => barsCard('Runs locked on a wrong reply', [{ label: 'no clip', v: L.locked, text: String(L.locked), color: COL.changed }, ...EPSS.map((e, i) => ({ label: `clip ${e}`, v: eps[i].locked, text: String(eps[i].locked), color: COL.hit }))], 'the clip keeps exploring'),
  },
  {
    short: 'Not a wall', chapter: 'concept', title: 'A nudge, not a wall',
    body: [
      `<p>Three honest limits, all from the toy. First, one round at a time the unclipped step often gains more: over ${s.runs} fresh batches the mean score gain was ${f3(o.meanGain)} without the clip and ${f3(oc.meanGain)} with it, while mean KL was ${f2(o.meanKl)} against ${f2(oc.meanKl)}. The clip trades some gain per round for staying near the data.</p>`,
      `<p>Second, the band is not enforced. After a clipped round the largest ratio ended above ${f2(s.hi)} in ${oc.outside} of ${s.runs} batches. The Hugging Face course says the older TRPO method ${qt('hfTrpo')} PPO instead clips the ratio inside the objective. Our reading: a clip is simple, but it only removes an incentive.</p>`,
      `<p>Third, the clip matters most when steps are big. At the smallest rate in our sweep the plain run did about as well as the clipped one; as the rate grew, more plain runs locked. Rate by rate, no clip against clip ${s.eps}: ${s.loopLr.map((r) => `${r.lr}: ${f2(r.none.meanJ)} (${r.none.locked} locked) against ${f2(r.clip.meanJ)} (${r.clip.locked} locked)`).join('; ')}.</p>`,
    ],
    callout: { kind: 'insight', text: 'The clip is a safety net for big steps, not a leash for the whole run. The leash is lesson 8.14.' },
    changes: [['~', 'clip limits one batch, not the whole run']], metrics: chips('clip limits', `${oc.outside} batches outside`, 'rate and epochs'),
    scene: () => tableCard('Mean score by learning rate', [['rate', 14, 'start'], ['no clip', 230, 'end'], ['clip', 330, 'end'], ['locked', 406, 'end']],
      s.loopLr.map((r) => [String(r.lr), f2(r.none.meanJ), f2(r.clip.meanJ), `${r.none.locked} / ${r.clip.locked}`]), 'clip helps at big rates', 1),
  },
  {
    short: 'Language model', chapter: 'concept', title: 'PPO for a language model',
    body: [
      `<p>The paper's full objective adds two terms to the clipped one. One is an entropy bonus: the paper says ${qt('entropy')} so the policy keeps exploring. The other is a squared error for the value function, which predicts the future reward and feeds the advantage. As a loss to minimize: ${FORMULA.loss}. The two coefficients are settings; we do not quote values because the paper's differ by task.</p>`,
      `<p>Our reading for a chat model: a PPO run touches four networks. The policy being trained. A frozen copy of where it started, the reference, used for the KL leash (lesson 8.14). The reward model that scores replies. And a value network. Each token is one choice, so each token gets a ratio, an advantage and a clip.</p>`,
      `<p>A real setup, Llama 2-Chat: each PPO iteration used a batch of ${s.llama.batch}, ${qt('llamaClip')}, a mini-batch of ${s.llama.mini}, and they ${qt('llamaStep')}. Our arithmetic: ${EXPR.llama}, so each batch is reused a few times. The PPO paper's robot-control setup reuses far more: ${EXPR.paper}. Llama 2 trained for between ${s.llama.itersLow} and ${s.llama.itersHigh} iterations.</p>`,
    ],
    callout: { kind: 'tip', text: 'More gradient steps per batch means more staleness, so more work for the clip.' },
    changes: [['+', 'value loss and entropy term'], ['+', 'four networks: policy, reference, reward, value']], metrics: chips('full PPO loss', `${s.llama.stepsPerBatch} steps per batch`, 'reference and value'),
    scene: () => tableCard('Gradient steps per batch', [['setup', 14, 'start'], ['batch', 210, 'end'], ['mini', 306, 'end'], ['steps', 406, 'end']], [
      ['Llama 2', String(s.llama.batch), String(s.llama.mini), String(s.llama.stepsPerBatch)],
      ['PPO paper, robots', String(s.paper.horizon), String(s.paper.mini), String(s.paper.stepsPerBatch)],
    ], 'steps per batch'),
  },
  {
    short: 'Watch', chapter: 'result', title: 'What to watch in a PPO run',
    body: [
      `<p>Our reading, from the toy and the sources: log five things each iteration. The share of tokens whose gradient was zero because of the clip (we measured ${pct(c.deadShare)} in the clipped toy run). The largest ratio. The KL from the policy that made the batch. The entropy of the policy. And a held-out score you trust, beside the reward model's score, because a rising reward alone can hide a policy that has locked onto the wrong thing (lesson 8.15).</p>`,
      `<p>We found no primary source that gives a healthy range for the clip share or the KL, so we give none. Compare with your own earlier runs, and change one dial at a time: clip size, steps per batch, rate.</p>`,
      `<p>What we could not show here: a real run. The toy is a four-reply policy with made-up rewards. The paper's text was made from its PDF, so we quote words and tables only, never its formulas. Next: the KL leash, which limits the whole run, not one batch (lesson 8.14).</p>`,
    ],
    callout: { kind: 'tip', text: 'Log clip share, largest ratio, KL, entropy and a held-out score. Change one dial at a time.' },
    changes: [['+', 'five things to log']], metrics: chips('five logs', `clip share ${pct(c.deadShare)} (toy)`, 'entropy, held-out score'),
    scene: () => textCard('During a PPO run, log', [
      'share of tokens with zero gradient',
      'the largest ratio',
      'KL from the policy that made the batch',
      'entropy of the policy',
      'a held-out score you trust',
    ], 'five things to log'),
  },
];

export const lesson = {
  id: 't8-ppo', number: '8.13', track: 'Track 8: Post-training', section: 'Lessons',
  title: 'PPO',
  summary: 'Why reusing one batch for many gradient steps breaks a policy, and how the clipped objective stops paying for moves beyond a band: a small seeded toy, the six cases of the clip, and the PPO settings used for Llama 2.',
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '8.14 The KL leash', nextHref: '#/8.14/1',
  metrics: [{ key: 'term', label: 'Term' }, { key: 'number', label: 'Number' }, { key: 'watch', label: 'Watch' }],
  legend: [],
  goals: [
    { text: 'Why one big step on old samples is risky', step: 4 },
    { text: 'What the ratio and the clip do', step: 5 },
    { text: 'The six cases and when the gradient is zero', step: 6 },
    { text: 'PPO for a language model and what to watch', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t8-ppo.py', import.meta.url), 'Builds the four-reply toy, reuses one batch with and without the clip, runs many rounds in a row, and prints the six cases and the settings arithmetic. Change the learning rate, the clip size or the noise and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t8-ppo/math.js'),
  },
};
