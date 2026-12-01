// Lesson 2.16: keeping experts busy. Every fact comes from ./math.js; no number is typed here
// (tests/check-t2-keeping-experts-busy.mjs fails if one is).
import {
  story, quiz, say, FORMULA, CMD, MIXTRAL, QWEN, TOY, CFS, REAL,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, pct, f2, f3,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), r = s.r, none = r.none, bal = r.bal, cap = r.capOnly;
const metric = (v, sub) => ({ v, tone: '', sub });
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const picks = (run, color) => run.counts.map((v, i) => ({ label: `expert ${i + 1}`, v: Math.max(v, 0.0001), text: pct(v / TOY.T, 1), color }));

const steps = [
  {
    short: 'Collapse', chapter: 'problem', title: 'One expert does the work',
    body: [
      `<p>Lesson 2.15 gave each layer of a mixture of experts (MoE) several <b>experts</b> (copies of the feed-forward block) and a <b>router</b> that picks a few per token. Nothing in that design says the picks must be fair. This lesson asks what happens when they are not.</p>`,
      `<p>We built a small router (our toy, seeded, not a trained language model) with ${TOY.E} experts and one pick per token, and let it learn for ${TOY.steps} steps of ${TOY.T} tokens. With nothing to keep it fair, one expert (number ${none.busiestExpert + 1}) ended with ${pct(none.busiest, 1)} of the picks. A fair share is ${pct(s.even, 1)}. ${none.starved} of the ${TOY.E} experts were nearly idle (our arithmetic).</p>`,
      `<p>Shazeer et al., who introduced the sparse MoE layer, saw the same thing in real training: "${say('tendsTo')}" This is called <b>router collapse</b>.</p>`,
    ],
    callout: { kind: 'warn', text: 'An MoE is only as good as its spread. If one expert takes most tokens, you pay for all of them and use one.' },
    changes: [['-', 'fair shares are not guaranteed']], metrics: chips('the router', `${none.starved} experts idle`, `${pct(none.busiest, 0)} on one`),
    scene: () => barsCard('Picks per expert, no balancing', picks(none, COL.changed), 'one expert wins', 290),
  },
  {
    short: 'Two counts', chapter: 'concept', title: 'Two ways to count busy',
    body: [
      `<p>To keep experts busy we first need to measure it. Two counts are in use. The first is <b>f</b>: the fraction of tokens an expert actually received. The second is <b>P</b>: the average probability the router gave that expert over the batch. Shazeer et al. used a close cousin of P and called it importance: "${say('importance')}"</p>`,
      `<p>The two differ. A token that picks an expert counts fully in f; in P it counts only as much as the router's softmax weight. The table shows both for our collapsed toy. Expert ${none.busiestExpert + 1} has most of both.</p>`,
    ],
    callout: { kind: 'insight', text: 'f is what happened (a count). P is what the router leaned towards (a smooth number). The fix needs both.' },
    changes: [['+', 'f: share of tokens, P: mean probability']], metrics: chips('one batch', 'count picks', 'f and P per expert'),
    scene: () => tableCard('Our toy, no balancing', [['expert', 14, 'start'], ['f (picks)', 250, 'end'], ['P (probability)', 406, 'end']], none.f.map((v, i) => [`expert ${i + 1}`, pct(v, 1), pct(none.P[i], 1)]), 'f and P', none.busiestExpert),
  },
  {
    short: 'The loop', chapter: 'concept', title: 'Why the router collapses',
    body: [
      `<p>Collapse is a feedback loop. Shazeer et al.: "${say('collapse')}" An expert that gets more tokens trains on more data, gets better, so the router likes it more, so it gets more tokens.</p>`,
      `<p>Our toy writes that loop in a few lines. Each step, every token goes to its best expert. The router is nudged to pick that expert again, and the nudge is larger for a better-trained expert: ${FORMULA.quality}. This is our own simplification, a way to watch the loop, not a model of any real training run.</p>`,
      `<p>The bars show the busiest expert's share of the picks as steps go by. It starts at about twice a fair share, then climbs and stays high (our arithmetic, one seeded run).</p>`,
    ],
    callout: { kind: 'insight', text: 'Nobody told the router to favour one expert. A small early lead feeds itself.' },
    changes: [['~', 'more tokens, better expert, more tokens']], metrics: chips('the router and experts', 'a feedback loop', 'a stuck favourite'),
    scene: () => barsCard('Busiest expert, share of picks', s.show.filter((x, i) => i % 2 === 0 || i === s.show.length - 1).map((x) => ({ label: `step ${x.step}`, v: x.none, text: pct(x.none, 1), color: COL.changed })), 'the lead feeds itself', 290),
  },
  {
    short: 'The cost', chapter: 'concept', title: 'What collapse costs',
    body: [
      `<p>Three things go wrong. First, memory: every expert is stored (lesson 2.15) whether it works or not. Second, quality: Shazeer et al. compared importance and load loss weights (in their comparison table, a language-model setup we do not repeat here) and report that all the settings with a loss gave similar quality, "${say('noLossWorse')}" Third, speed on several GPUs. When experts live on different GPUs (expert parallelism), one busy expert makes its GPU the slowest, and the others wait. Shazeer: "${say('deviceMemory')}"</p>`,
      `<p>Mixtral's authors, studying which expert follows which token, note a related risk. Locality here means the same expert is picked for runs of neighbouring tokens. "${say('oversub')}". DeepSeek-V3's report states the link plainly: "${say('v3Collapse')}".</p>`,
      `<p>Our reading: balance is not decoration. It decides whether the extra stored experts are worth holding.</p>`,
    ],
    callout: { kind: 'warn', text: 'The slowest expert sets the step time on a multi-GPU MoE, not the average one.' },
    changes: [['-', 'idle weights, lower quality, one slow GPU']], metrics: chips('training and serving', 'idle experts, slow GPU', 'a worse model'),
    scene: () => textCard('What an uneven router costs', ['memory: idle experts still sit on the GPU', 'quality: fewer experts really learn', 'speed: the busiest GPU sets the step'], 'balance matters'),
  },
  {
    short: 'Importance', chapter: 'concept', title: 'First fix: equalise importance',
    body: [
      `<p>The first fix is a second loss added to the training loss, so that being uneven costs something. Shazeer's: "${say('cvLoss')}" Plainly: ${FORMULA.cv2}. The spread is zero when every expert has the same importance.</p>`,
      `<p>Importance alone is not enough. Shazeer: "${say('stillUneven')}" One expert may get a few tokens with big weights, another many with small ones. So they added a second, load-based loss. Later work simplified this to one loss, in the next step.</p>`,
      `<p>The toy gives a feel for the size: the same spread measure, squared, applied to the mean probability P (not to Shazeer's importance sums), was ${f3(none.cv2)} for the collapsed run and ${f3(bal.cv2)} for the balanced one (our arithmetic; the balanced run is the one trained with the loss from the next step).</p>`,
    ],
    callout: { kind: 'tip', text: 'A loss that is zero when experts are equal turns "be fair" into something the optimiser can push on.' },
    changes: [['+', 'a penalty on uneven importance']], metrics: chips('the training loss', 'one extra term', 'equal importance'),
    scene: () => barsCard('Importance spread, toy', [{ label: 'no balancing', v: none.cv2, text: f3(none.cv2), color: COL.changed }, { label: 'balance loss', v: bal.cv2, text: f3(bal.cv2), color: COL.hit }], 'spread of importance'),
  },
  {
    short: 'The loss', chapter: 'concept', title: 'The one-line balance loss',
    body: [
      `<p>The Switch Transformer paper joined the two ideas into one: "${say('swAux')}" For E experts, f the share of tokens an expert received and P its mean probability, the loss is ${FORMULA.loss}, where α is a small weight you choose. "${say('swUniform')}"</p>`,
      `<p>f is a count, so it has no gradient. The paper: "${say('swNotDiff')}" So training pushes down P for experts with a large f. That is the whole trick: f says who is over-used, P is the handle to pull.</p>`,
      `<p>Our arithmetic: with fair shares, E times the sum of f times P equals ${f3(s.losses.uni1)} for one pick per token. If one expert takes everything it equals ${f3(s.losses.one)}, which is E. The Hugging Face code counts every one of the ${MIXTRAL.K} picks per token (${raw(say('hfSum'))}, then ${raw(say('hfScale'))}), so its fair value is ${f3(s.losses.uni2)}, the number of picks. Our collapsed toy scored ${f3(none.loss)}, the balanced one ${f3(bal.loss)}.</p>`,
    ],
    callout: { kind: 'insight', text: 'Fair is the lowest point of the loss. Any tilt towards one expert raises it.' },
    changes: [['+', 'loss = E × sum of f × P']], metrics: chips('every MoE layer', 'one multiply and sum', 'a fair pull'),
    scene: () => tableCard('The balance loss, E times sum f x P', [['case', 14, 'start'], ['value', 406, 'end']], [['fair, one pick', f3(s.losses.uni1)], ['fair, all picks added', f3(s.losses.uni2)], ['all on one expert', f3(s.losses.one)], ['our toy, none', f3(none.loss)], ['our toy, loss on', f3(bal.loss)]], 'how fair is fair', 3),
  },
  {
    short: 'The weight', chapter: 'concept', title: 'Turning it on, and how hard',
    body: [
      `<p>In the Hugging Face code the loss is "${say('hfLoss')}" Its docstring adds: "${say('hfPenal')}" The loss enters the training loss as ${raw(say('hfAdd'))}, and only when the model returns its router outputs (${raw(CMD.outputLogits)}). The weight is in the config: ${raw(say('cfgMxCoef'))} for Mixtral and ${raw(say('cfgQwCoef'))} for Qwen3-30B-A3B. Those are the saved model files' settings, not a statement about what was used in training.</p>`,
      `<p>Too much is also a problem. DeepSeek-V3's report: "${say('v3TooLarge')}" Our toy weight, α = ${TOY.alpha}, is not comparable to those, because our toy's other loss terms are ours too. In the toy the balanced run held its busiest expert at ${pct(bal.busiest, 1)} of the picks, against ${pct(none.busiest, 1)} without the loss, and no expert was starved.</p>`,
    ],
    callout: { kind: 'warn', text: 'A fine-tuning script may leave the router loss off. Check that it is on before you rely on it.' },
    changes: [['~', 'the weight trades fairness against quality']], metrics: chips('the config', 'one coefficient', 'fair experts'),
    scene: () => barsCard('Busiest expert, share of picks', s.show.filter((x, i) => i % 2 === 0 || i === s.show.length - 1).flatMap((x) => [{ label: `no loss ${x.step}`, v: x.none, text: pct(x.none, 1), color: COL.changed }, { label: `loss on ${x.step}`, v: x.bal, text: pct(x.bal, 1), color: COL.hit }]).slice(0, 6), 'the loss holds it', 290),
  },
  {
    short: 'Capacity', chapter: 'concept', title: 'Capacity: a hard limit per expert',
    body: [
      `<p>The loss is a soft push. Hardware often needs a hard limit. If every expert is given fixed-size buffers, the code must say how many tokens fit. Switch: ${raw(FORMULA.cap)}. "${say('swCapacity')}"</p>`,
      `<p>Tokens past the limit are <b>dropped</b>: "${say('swDropped')}" The extra room has a price: "${say('swCost')}"</p>`,
      `<p>Our toy shows both sides for a ${TOY.T}-token batch. At a factor of ${CFS[1]} the collapsed router would drop ${pct(s.caps[1].none, 1)} of tokens and the balanced one ${pct(s.caps[1].bal, 1)}, while the code computes ${s.caps[1].total} slots for ${TOY.T} tokens. For real shapes (our arithmetic; with K picks each token sends K copies, so the even share is tokens times K over E): a batch of ${fmtInt(REAL.tokens)} tokens gives ${fmtInt(s.real.qw.share)} per expert on Qwen3-30B-A3B and ${fmtInt(s.real.mx.share)} on Mixtral, so a capacity of ${fmtInt(s.real.qw.cap)} and ${fmtInt(s.real.mx.cap)} at that factor.</p>`,
    ],
    callout: { kind: 'insight', text: 'A bigger factor drops fewer tokens and wastes more compute. A balanced router lets you pick a small one.' },
    changes: [['+', 'a cap on tokens per expert'], ['-', 'tokens over the cap skip the layer']], metrics: chips('each expert, each batch', 'padded slots', 'dropped tokens'),
    scene: () => tableCard('Dropped tokens, our toy', [['factor', 14, 'start'], ['no loss', 200, 'end'], ['loss on', 310, 'end'], ['padding', 406, 'end']], s.caps.map((c) => [String(c.cf), pct(c.none, 1), pct(c.bal, 1), String(c.padding)]), 'capacity trade', 1),
  },
  {
    short: 'Not a cure', chapter: 'concept', title: 'Capacity does not fix the router',
    body: [
      `<p>Could a limit replace the loss? We trained the toy with a capacity factor of ${TOY.cfTrain} and no balance loss. Tokens over the limit were dropped and did not train the expert. In the last step ${pct(cap.dropped, 0)} of the tokens were dropped, ${cap.starved} of ${TOY.E} experts were still starved, and the loss stayed at ${f2(cap.loss)} (our arithmetic, one run). The limit stopped the single winner, but the picks went to a few experts, not to all.</p>`,
      `<p>Real systems differ. The Mixtral code takes the other road: "${say('hfFull')}" and explains the alternatives: "${say('hfDropOrPad')}" DeepSeek-V3 went the same way: "${say('v3NoDrop')}" Its report gives the reason: its load balancing keeps a good balance during training.</p>`,
      `<p>Our reading: capacity is a safety net for fixed-shape hardware and a way to cap the worst case; the balancing is what keeps experts doing useful work. How DeepSeek-V3 balances mostly without this loss is the next lesson (lesson 2.17).</p>`,
    ],
    callout: { kind: 'warn', text: 'Dropping tokens saves time by skipping work for some tokens. It does not teach the idle experts anything.' },
    changes: [['-', 'capacity alone leaves experts idle']], metrics: chips('limit only, no loss', `${pct(cap.dropped, 0)} dropped`, `${cap.starved} idle experts`),
    scene: () => barsCard('Picks per expert, capacity only', picks(cap, COL.mixed), 'a limit is not a cure', 290),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What to remember',
    body: [
      `<p>A router left alone can fall into a loop where a favoured expert gets more training and so more tokens. Two tools fight it. The <b>balance loss</b> is a soft push on every step: ${FORMULA.loss}. The <b>capacity</b> is a hard cap that drops the overflow. In our toy the loss took the busiest expert from ${pct(none.busiest, 1)} to ${pct(bal.busiest, 1)} of the picks; the cap alone left ${cap.starved} experts starved.</p>`,
      `<p>When you meet an MoE, ask: is the balance loss on, and with what weight? Does the code drop tokens, and at what factor? What does the busiest expert get on real traffic? Nothing here was run on a GPU, and the toy is ours, not a real training run.</p>`,
      `<p>Next: modern MoE (lesson 2.17), with shared and finer experts and a way to balance without this loss.</p>`,
    ],
    callout: { kind: 'tip', text: 'Loss for fairness, capacity for a safe worst case. Measure the busiest expert on real traffic.' },
    changes: [['+', 'check the loss weight, the cap and the busiest expert']], metrics: chips('all', 'a loss and a cap', 'busy experts'),
    scene: () => textCard('Keeping experts busy', ['collapse: a favourite feeds itself', 'balance loss: E x sum of f x P', 'capacity: a cap per expert, extras dropped', 'measure the busiest expert'], 'fair and safe'),
  },
];

export const lesson = {
  id: 't2-keeping-experts-busy', number: '2.16', track: 'Track 2: Transformers and LLMs', section: 'Lessons',
  title: 'Keeping experts busy',
  summary: `Why a mixture-of-experts router collapses onto a few experts, and how the balance loss and a capacity limit stop it, shown on a small seeded router and checked against the Switch, Mixtral and DeepSeek-V3 sources.`,
  minutes: 12, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '2.17 Modern MoE', nextHref: '#/2.17/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why a router collapses', step: 3 },
    { text: 'How the balance loss works', step: 6 },
    { text: 'What capacity and dropped tokens are', step: 8 },
    { text: 'Why a limit alone is not a fix', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t2-keeping-experts-busy.py', import.meta.url), 'Train the small router with no balancing, with the balance loss and with a capacity limit only, then see the drop rate at three capacity factors. Change the seed, the shift or the weight and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t2-keeping-experts-busy/math.js'),
  },
};
