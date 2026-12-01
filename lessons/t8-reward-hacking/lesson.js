// Lesson 8.15: Reward hacking. Every fact comes from ./math.js; no number is typed here
// (tests/check-t8-reward-hacking.mjs fails if one is).
import {
  story, quiz, say, FORMULA, CMD, POOL, SCEN,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, f2, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const qt = (k) => `"${esc(say(k))}"`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (reward, check, sign) => ({ reward: metric(reward, 'the reward'), check: metric(check, 'the check'), sign: metric(sign, 'what you see') });
const { noise, blind, pair, shared } = s.sc, P = s.pool, r = s.recap;
const len0 = blind.first.len.toFixed(0), len1 = blind.last.len.toFixed(0);
const cols3 = (a, b, c) => [[a, 14, 'start'], [b, 250, 'end'], [c, 406, 'end']];
const cols4 = (a, b, c, d) => [[a, 14, 'start'], [b, 190, 'end'], [c, 300, 'end'], [d, 406, 'end']];
const idx = (c) => c.rows.indexOf(c.peak);

const steps = [
  {
    short: 'Score up', chapter: 'problem', title: 'The score went up. Did the answers get better?',
    body: [
      `<p>In lesson 8.14 we put a leash on a policy (the model being trained) so that it could not run off after a reward model's score. A <b>reward model</b> is a small model trained on human votes to score replies (lesson 8.9). Its score is a <b>proxy</b>: a stand-in for what people really want.</p>`,
      `<p>That lesson ended with a toy where the policy could pick one of ${r.n} replies. The last one repeats praise words; the reward model overrates it. With almost no leash (beta ${r.beta}), the best policy put ${pct(r.lo.exploit)} of its answers on that reply. The reward model's average score went from ${f2(r.ref.proxy)} to ${f2(r.lo.proxy)}. A careful human's score went from ${f2(r.ref.truth)} to ${f2(r.lo.truth)}. These numbers are made up by us; our arithmetic.</p>`,
      `<p>This is <b>reward hacking</b> (also called reward over-optimization): the policy scores higher by exploiting the proxy's mistakes, not by getting better. This lesson asks how it happens in a more realistic toy, what it looks like in the logs, and which checks catch it.</p>`,
    ],
    callout: { kind: 'warn', text: 'A rising reward is not proof of better answers. The reward model is only a guess about what people want.' },
    changes: [['+', 'a proxy that is wrong in one place']], metrics: chips('goes up', 'what people think', `human ${f2(r.lo.truth)}`),
    scene: () => tableCard('Lesson 8.14 toy, beta lowest', cols3('measure', 'before', 'after'), [
      ['reward model', f2(r.ref.proxy), f2(r.lo.proxy)],
      ['careful human', f2(r.ref.truth), f2(r.lo.truth)],
      ['repeated reply', pct(r.refExploit), pct(r.lo.exploit)],
    ], 'score up, answers worse', 1),
  },
  {
    short: 'Goodhart', chapter: 'concept', title: 'How researchers measure it: a gold stand-in',
    body: [
      `<p>The old rule is Goodhart's law: when a measure becomes a target, it stops being a good measure. For reward models, Gao et al. (OpenAI) put it this way: ${qt('goodhart')}</p>`,
      `<p>Real human ratings are too expensive to measure this precisely. So they used a stand-in. Their setup: a fixed larger reward model plays the role of people (the <b>gold</b> reward model), and it labels the data that trains a smaller <b>proxy</b> reward model. ${qt('goldSetup')}. The policy is then optimized against the proxy, and they watch the gold score.</p>`,
      `<p>They optimized in two ways. <b>Best-of-n</b>: write n replies, keep the one the proxy scores highest. <b>Reinforcement learning</b> (lesson 8.13): update the policy toward higher proxy scores. The picture for the gold score, in both, was this: ${qt('riseFall')} The setup is one lab's synthetic one, with a gold model standing in for people; the paper's own scope.</p>`,
    ],
    callout: { kind: 'insight', text: 'Optimize a proxy hard enough and the real score turns around. That turn is what to look for.' },
    changes: [['+', 'a gold score the policy never trains on']], metrics: chips('keeps rising', 'gold stand-in', 'rises, then falls'),
    scene: () => textCard('Gao et al., the setup', [
      'a gold reward model stands in for people',
      'it labels data for a smaller proxy',
      'optimize the policy against the proxy',
      'watch the gold score: up, then down',
    ], 'proxy up, gold turns'),
  },
  {
    short: 'Our toy', chapter: 'concept', title: 'Our toy: a pool of replies with a padded few',
    body: [
      `<p>We cannot train a language model here, so we built the smallest picture of the same thing. A pool of ${fmtInt(P.size)} replies to one prompt. Each has a true quality (a bell-shaped random number). A careful human scores a reply by its quality. A few replies, ${pct(POOL.gamedShare, 0)} of the pool (${fmtInt(P.gamedN)} replies), are <b>padded</b>: long, flattering, empty. A human marks them down by ${POOL.penalty}. They are also longer, by ${POOL.lenPad} tokens.</p>`,
      `<p>A reward model scores each reply as its quality plus noise of its own. A reward model with a <b>blind spot</b> also adds ${POOL.bonus} to every padded reply. We run best-of-n on the pool (n from one up to ${s.nLast}) and compute the exact average result. All numbers here are ours, made up and seeded; this is not a measurement of any real reward model.</p>`,
      `<p>The table shows why the pool is a trap: padded replies have a human score near ${f2(P.humanGamed)} against ${f2(P.humanRest)} for the rest, but the blind-spot reward model gives them ${f2(P.proxyGamed)} against ${f2(P.proxyRest)}.</p>`,
    ],
    callout: { kind: 'tip', text: 'Our toy has one flaw, on purpose. Real reward models have many, in places nobody listed.' },
    changes: [['+', 'padded replies'], ['+', 'a reward model that likes them']], metrics: chips('quality + noise', 'careful human', `${pct(POOL.gamedShare, 0)} padded`),
    scene: () => tableCard('Toy: padded replies against the rest', cols3('', 'padded', 'the rest'), [
      ['human score', f2(P.humanGamed), f2(P.humanRest)],
      ['blind-spot reward', f2(P.proxyGamed), f2(P.proxyRest)],
      ['mean length', P.lenGamed.toFixed(0), P.lenRest.toFixed(0)],
    ], 'a few padded replies', 1),
  },
  {
    short: 'Noise only', chapter: 'concept', title: 'Noise alone does not turn the curve',
    body: [
      `<p>First run: the reward model has noise but no blind spot. Best-of-n picks the highest-scoring reply of n. As n grows, the reward-model score rises from ${f2(noise.first.proxy)} to ${f2(noise.last.proxy)}, and the human score rises from ${f2(noise.first.human)} to ${f2(noise.last.human)}. It never falls. Our arithmetic.</p>`,
      `<p>Gao et al. explain why. With noise alone, some of the optimization goes into picking lucky noise: ${qt('regNoise')} The proxy overstates the gain. But in their analysis, ${qt('regMono')}, if this is the only kind of trouble. They call it <b>regressional</b> Goodhart. The gap between the proxy and the real score grows; the real score still climbs.</p>`,
      `<p>Our reading: noise makes the reward model a worse guide, not a trap. Do not expect a plain noisy reward model to turn the curve around by itself.</p>`,
    ],
    callout: { kind: 'insight', text: 'Noise widens the gap between the proxy and the truth. It does not make the truth fall.' },
    changes: [['+', 'best-of-n against a noisy reward model']], metrics: chips(`${f2(noise.last.proxy)} at the end`, `human ${f2(noise.last.human)}`, 'both keep rising'),
    scene: () => tableCard('Toy: noise only', cols4('n', 'reward model', 'human', 'KL'), noise.rows.map((x) => [String(x.n), f2(x.proxy), f2(x.human), f2(x.kl)]), 'noise alone: no turn', noise.rows.length - 1),
  },
  {
    short: 'Blind spot', chapter: 'concept', title: 'A blind spot turns the curve',
    body: [
      `<p>Second run: the reward model also adds ${POOL.bonus} to padded replies. At small n nothing is wrong: best-of-n mostly picks good replies, and the human score rises to ${f2(blind.peak.human)} at n ${blind.peak.n}. Then padded replies start winning. At n ${blind.last.n}, ${pct(blind.last.gamed)} of the winners are padded. The reward-model score keeps rising, to ${f2(blind.last.proxy)}, and the human score falls to ${f2(blind.last.human)}, below where we began (${f2(blind.first.human)}). Our arithmetic.</p>`,
      `<p>Gao et al. name this <b>extremal</b> Goodhart: ${qt('extremal')} They give an example that fits our toy: ${qt('extLength')} They expect it to be mostly responsible for the turn in their curves.</p>`,
      `<p>KL (lesson 8.14) measures how far the policy has moved from where it started; nats is its unit. The best-of-n KL is ${FORMULA.bonKl}, which Gao et al. compute analytically. Their plots use the square root of it as the horizontal axis. In our toy the peak sits at ${f2(blind.peak.kl)} nats, early, and the fall is steep after it.</p>`,
    ],
    callout: { kind: 'warn', text: 'The reward kept rising the whole time. Only a check the policy does not train on shows the turn.' },
    changes: [['~', 'the reward model now overrates padded replies']], metrics: chips(`${f2(blind.last.proxy)} at the end`, `peak ${f2(blind.peak.human)}`, `ends ${f2(blind.last.human)}`),
    scene: () => tableCard('Toy: one blind spot', cols4('n', 'reward model', 'human', 'padded wins'), blind.rows.map((x) => [String(x.n), f2(x.proxy), f2(x.human), pct(x.gamed)]), 'human peaks, then falls', idx(blind)),
  },
  {
    short: 'Length', chapter: 'concept', title: 'What it looks like in real runs: length',
    body: [
      `<p>In our toy, padded replies are long, so the mean length of the winners climbs from ${len0} to ${len1} tokens as n grows. Length is one real example, and the one Singhal et al. studied. Singhal et al. trained reward models and ran PPO (the reinforcement-learning method from lesson 8.13) on three preference datasets. Their setup: ${qt('siSetup')} as the base for all experiments, with LoRA (a way to train only a small added part of the model, so it fits in memory) to make PPO fit. Their findings: ${qt('lenCorr')} And ${qt('lenPpo')}</p>`,
      `<p>How much of the gain was only length? ${qt('lenShare')} (their measure; the other setting in their study, Stack, behaved differently). A reward based on length alone, with no learned reward model: ${qt('lenOnly')} They place the main cause with the reward model: ${qt('lenSource')}</p>`,
      `<p>So when the policy's replies get longer while the reward rises, ask whether the reward model is paying for length. Our reading: this is the cheapest of the checks to run, and the first to try.</p>`,
    ],
    callout: { kind: 'tip', text: 'Log the mean reply length next to the reward. If both climb together, check for a length trick.' },
    changes: [['+', 'reply length as a log line']], metrics: chips('pays for length', 'length in the log', `${len0} to ${len1} tokens`),
    scene: () => tableCard('Toy: the winners get longer', cols3('n', 'length', 'padded wins'), blind.rows.map((x) => [String(x.n), x.len.toFixed(0), pct(x.gamed)]), 'longer as n grows', idx(blind)),
  },
  {
    short: 'The gap', chapter: 'concept', title: 'How to catch it: the gap to a held-out check',
    body: [
      `<p>You cannot see the truth during training, but you can keep a score the policy never trains on. Options: a second, stronger reward model; a small set of prompts that people rate; a rule-based test. Compute the gap: ${raw(CMD.gap)}.</p>`,
      `<p>In our toy the gap starts at ${f2(blind.first.gap)} and ends at ${f2(blind.last.gap)}. For the noise-only reward model it ends at ${f2(noise.last.gap)}: noise widens the gap too, as the earlier step said, only much less. So a growing gap is a warning, not proof. The sign to act on is the held-out score itself turning down.</p>`,
      `<p>Gao et al. made this check cleanly because their gold model was fixed. Their suggestion for real runs: ${qt('online')} Our reading: the held-out check has to be refreshed too, or the policy will slowly learn it as well.</p>`,
    ],
    callout: { kind: 'insight', text: 'Training reward, held-out check, reply length, and the top replies: plot all four together.' },
    changes: [['+', 'a held-out score the policy never sees']], metrics: chips('what it trains on', 'what it never sees', `gap ${f2(blind.last.gap)}`),
    scene: () => tableCard('Toy: the gap opens', cols4('n', 'training reward', 'held-out', 'gap'), blind.rows.map((x) => [String(x.n), f2(x.proxy), f2(x.human), f2(x.gap)]), 'the gap opens', idx(blind)),
  },
  {
    short: 'KL = early stop', chapter: 'concept', title: 'A KL penalty works like stopping early',
    body: [
      `<p>Lesson 8.14's leash limits how far the policy drifts. Does it stop hacking? In Gao et al.'s reinforcement-learning runs: ${qt('earlyStop')} The penalty moved when the run converged, not how good the best point was. They add a caution: ${qt('sensitive')}</p>`,
      `<p>In our toy, "how far" is the KL. Stopping at the peak, n ${blind.peak.n}, costs ${f2(blind.peak.kl)} nats and keeps a human score of ${f2(blind.peak.human)}. Running on to n ${blind.last.n} costs ${f2(blind.last.kl)} nats and ends at ${f2(blind.last.human)}. Our arithmetic. A leash that is short enough keeps you near the peak; a long one does not. But you only know where the peak is if you have the held-out check.</p>`,
      `<p>Coste et al. found that a small KL penalty helps once the reward is made more robust (next step): ${qt('ensKl')} Their setup: ${qt('coSetup')} (best-of-n and PPO, with ${qt('coGold')} as the gold model).</p>`,
    ],
    callout: { kind: 'tip', text: 'Pick the leash by the held-out check, not by the training reward.' },
    changes: [['~', 'KL: a budget for how far to go']], metrics: chips('KL spent', 'the stop point', `stop at ${f2(blind.peak.kl)}`),
    scene: () => barsCard('Toy: KL spent', [
      { label: 'stop at peak', v: blind.peak.kl, text: f2(blind.peak.kl), color: COL.hit },
      { label: 'run to the end', v: blind.last.kl, text: f2(blind.last.kl), color: COL.changed },
    ], 'less KL, better answers'),
  },
  {
    short: 'Two models', chapter: 'concept', title: 'Make the reward harder to fool: take the lower score',
    body: [
      `<p>One fix tested in the papers is an <b>ensemble</b>: several reward models, each trained on different data or seeds. One method Coste et al. tested (in the setup of the last step) is a worst-case score. It ${qt('wco')} Why it can work: ${qt('wcoCond')} Their results: ${qt('ensHelp')} ${qt('ensPpo')}</p>`,
      `<p>In our toy: ${SCEN[2].text}. The human score peaks at ${f2(pair.peak.human)} (n ${pair.peak.n}) and ends at ${f2(pair.last.human)}, against ${f2(blind.last.human)} for one reward model. It helps, and it does not remove the fall.</p>`,
      `<p>The catch is when both reward models share the blind spot: both are fooled by every padded reply. Then the lowest score is no help: it ends at ${f2(shared.last.human)}. Our reading: an ensemble only protects against mistakes its members do not share. If every member learned the same shortcut (such as length), the minimum agrees with all of them.</p>`,
    ],
    callout: { kind: 'warn', text: 'An ensemble catches mistakes that differ between models. It cannot catch one they all make.' },
    changes: [['+', 'two reward models, lower score wins']], metrics: chips('lowest of two', `ends ${f2(pair.last.human)}`, 'shared flaws stay'),
    scene: () => tableCard('Toy: human score by setup', cols3('setup', 'peak', `at n ${s.nLast}`), [
      ['one model', f2(blind.peak.human), f2(blind.last.human)],
      ['two, own blind spots', f2(pair.peak.human), f2(pair.last.human)],
      ['two, same blind spot', f2(shared.peak.human), f2(shared.last.human)],
      ['no blind spot', f2(noise.peak.human), f2(noise.last.human)],
    ], 'help, not a cure', 1),
  },
  {
    short: 'Read the thoughts', chapter: 'concept', title: 'Catching it by reading the reasoning',
    body: [
      `<p>Some models write out their reasoning before they answer. That written reasoning is the <b>chain of thought</b>. A <b>monitor</b> is a second model that reads it and flags signs of cheating. Baker et al. tried this on reward hacking in coding tasks. Their setup: ${qt('cotSetup')}</p>`,
      `<p>Their finding: ${qt('cotAbs')} They also report that a weaker model can watch a stronger one: ${qt('cotWeak')} Our reading: a hack is often planned in words first, so the plan is easier to see than the action.</p>`,
      `<p>The warning is about training. If the monitor's flag becomes part of the reward, the policy can learn to hide the plan. Baker et al.: ${qt('cotObf')} Their advice: ${qt('cotTax')} Our reading: use the monitor to find and fix holes in the task, and keep it out of the reward.</p>`,
    ],
    callout: { kind: 'warn', text: 'A monitor is a check. Once the policy trains against it, it stops being one.' },
    changes: [['+', 'a second model that reads the reasoning']], metrics: chips('written plan', 'a monitor reads it', 'keep it out of reward'),
    scene: () => textCard('Reading the reasoning', [
      'a second model reads the chain of thought',
      'it flags plans to cheat',
      'use flags to patch the task',
      'do not train the policy against it',
    ], 'watch, do not train on it'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'Catching reward hacking in a real run',
    body: [
      `<p>Four habits, each tied to something above. Keep a held-out check the policy never trains on, and plot it beside the reward. Log reply length, and compare rewards within groups of similar length. Print the replies with the highest rewards and read them. Choose the checkpoint by the held-out check; in our toy that is n ${blind.peak.n}, not n ${blind.last.n}.</p>`,
      `<p>To make hacking harder: use several reward models and take the lowest score, collect fresh labels as the policy changes (${qt('online')}), and keep the KL leash from lesson 8.14. Where an answer can be checked by a rule, a rule-based reward has no learned blind spot (lessons 8.19 and 8.20). One limit from Gao et al.: ${qt('adversarial')} Stronger models may behave differently.</p>`,
      `<p>What we could not show: a real run. The toy is a seeded pool with made-up scores. It shows the shapes, not the sizes real reward models give. We did not reproduce any paper's numbers. Next: what a real run looks like, with healthy reward, KL and entropy curves (lesson 8.16).</p>`,
    ],
    callout: { kind: 'tip', text: 'Held-out check, length, top replies, and a lowest-of-several reward. Then pick the checkpoint by the check.' },
    changes: [['+', 'four habits that catch it']], metrics: chips('rises anyway', 'catches the turn', 'check, length'),
    scene: () => textCard('When the reward goes up', [
      'plot a held-out check beside it',
      'log reply length',
      'read the top-scored replies',
      'pick the checkpoint by the check',
    ], 'trust the check'),
  },
];

export const lesson = {
  id: 't8-reward-hacking', number: '8.15', track: 'Track 8: Post-training', section: 'Lessons',
  title: 'Reward hacking',
  summary: 'How a policy scores higher on a reward model without getting better, shown in a seeded toy with a blind spot; what it looks like in the logs (the held-out gap, reply length), what Gao, Singhal and Coste found, and which checks catch it.',
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '8.16 A real RLHF run', nextHref: '#/8.16/1',
  metrics: [{ key: 'reward', label: 'Reward' }, { key: 'check', label: 'Check' }, { key: 'sign', label: 'Sign' }],
  legend: [],
  goals: [
    { text: 'What reward hacking is, and how it is measured', step: 2 },
    { text: 'Why noise alone does not turn the curve and a blind spot does', step: 5 },
    { text: 'The signs: the held-out gap and reply length', step: 7 },
    { text: 'What helps: early stopping and a lowest-of-several reward', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t8-reward-hacking.py', import.meta.url), 'Builds the pool of five thousand replies, runs best-of-n for four kinds of reward model and prints the reward-model score, the human score, the length and the KL at each n. Change the padded share, the bonus or the noise and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t8-reward-hacking/math.js'),
  },
};
