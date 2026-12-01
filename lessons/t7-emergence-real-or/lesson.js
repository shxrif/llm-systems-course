// Lesson 7.15: emergence, real or a ruler effect? Every fact comes from ./math.js; no number is typed here
// (tests/check-t7-emergence-real-or.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, TASK, ILLUS, BIG, SOURCES, CHECKED, WORK, DEEPER, fmtInt, pct, times, f2, f3, tokens,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const sz = s.sizes, decades = sz.filter((x) => Number.isInteger(x.log));
const [z0, z1] = s.tests;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (ruler, steps, shows) => ({ ruler: metric(ruler, 'the score'), steps: metric(steps, 'tokens to get right'), shows: metric(shows, 'what you see') });
const five = s.lens.find((l) => l.len === s.L), one = s.lens[0];
const rows2 = (list, f) => list.map((x) => [x.label, ...f(x)]);

const steps = [
  {
    short: 'A jump', chapter: 'problem', title: 'A score that jumps',
    body: [
      `<p>Wei et al. gave the idea a name and a definition: "${say('weiDef')}" They describe the curve as "${say('weiShape')}", after which the score rises well above random. Plot such a task's score against model size and you see a flat line, then a rise: an <b>emergent ability</b> (a skill that seems to switch on at some size).</p>`,
      `<p>Schaeffer et al. ask a sharper question: is the model changing suddenly, or is the <b>metric</b> (the ruler we score with) making the jump? This lesson builds a made-up family of models where we know the answer, because we draw the smooth part ourselves. Nothing here is a GPU run or a real model (our arithmetic).</p>`,
      `<p>Our task: an answer of ${tokens(s.L)}, scored by <b>exact match</b> (an answer counts only if it is exactly right, every token). The table is the made-up family's exact-match score at nine sizes. It stays at ${pct(s.sizes[3].em, 0)} or less for the four smallest and passes one half between ${s.beforeLabel} and ${s.passLabel}.</p>`,
    ],
    callout: { kind: 'insight', text: 'A flat line then a rise looks like a switch. Ask what drew the line before asking what the model did.' },
    changes: [['+', 'an exact-match curve that jumps']], metrics: chips('exact match', tokens(s.L), 'flat, then a rise'),
    scene: () => tableCard('Exact match by size (made-up family)', [['size', 14, 'start'], ['exact match', 406, 'end']], rows2(sz, (x) => [f2(x.em)]), 'looks like a switch', s.firstPass),
  },
  {
    short: 'Smooth', chapter: 'concept', title: 'The model gets better smoothly',
    body: [
      `<p>A language model writes one <b>token</b> (a word or word piece) at a time, and gives each possible next token a probability. The measure of how well it does is the <b>cross-entropy loss</b>, the average surprise at the right token (lesson 0.6). Schaeffer et al. start from this: "${say('smoothLoss')}", then the chance of the right token climbs toward one.</p>`,
      `<p>We use that shape for our family, with constants that are ours: ${raw(FORMULA.p)}. At ${s.smallest.label} parameters the chance of one right token is ${f2(s.smallest.p)}; at ${s.largest.label} it is ${f2(s.largest.p)}. There is no jump anywhere: the chance rises at every half-step and flattens as it nears one (our arithmetic).</p>`,
      `<p>Our reading: this smooth part is the shared starting point. The question is what happens when we ask for more than one token.</p>`,
    ],
    callout: { kind: 'tip', text: 'We draw the smooth curve ourselves. That is why this toy can tell us whether a jump comes from the model or from the score.' },
    changes: [['+', 'a smooth per-token chance']], metrics: chips('per token', tokens(1), 'a steady rise'),
    scene: () => barsCard('Chance of one right token', decades.map((x) => ({ label: x.label, v: x.p, text: f2(x.p), color: COL.changed })), 'smooth gains'),
  },
  {
    short: 'All tokens', chapter: 'concept', title: 'An answer needs every token',
    body: [
      `<p>Schaeffer et al. describe exact match as a score "${say('allTokens')}". If each token is right with chance p, and the tokens are independent (our simplification), the whole answer is right with chance p multiplied by itself once per token: ${raw(EXPR.all)}. For ${tokens(s.L)}, that is p to the fifth power.</p>`,
      `<p>Schaeffer et al. find the same pattern in real outputs: "${say('geometric')}". Geometric means each extra token multiplies the score by about p, so it falls fast.</p>`,
      `<p>Here are both columns for our family. At ${s.beforeLabel} one token is right ${pct(s.pBefore, 0)} of the time, yet the five-token answer only ${pct(s.emBefore, 0)} of the time. At ${s.passLabel} the first column is ${pct(s.pAfter, 0)} and the second ${pct(s.emAfter, 0)} (our arithmetic).</p>`,
    ],
    callout: { kind: 'insight', text: 'One token can be easy while five in a row are hard. The ruler multiplies.' },
    changes: [['+', 'whole answer = one token, multiplied']], metrics: chips('exact match', tokens(s.L), 'chance multiplied'),
    scene: () => tableCard('One token against the whole answer', [['size', 14, 'start'], ['one token', 250, 'end'], [tokens(s.L), 406, 'end']], rows2(decades, (x) => [f2(x.p), f2(x.em)]), 'p multiplied by itself', 2),
  },
  {
    short: 'Slide p', chapter: 'concept', title: 'A small gain makes a big jump',
    body: [
      `<p>Slide the one-token chance from ${f2(ILLUS.low)} to ${f2(ILLUS.high)}. That is ${pct(s.illus.gainTok, 0)} more (a moderate gain). The five-token score goes from ${f3(s.illus.lowEm)} to ${f3(s.illus.highEm)}, which is ${times(s.illus.gainEm, 1)} higher (our arithmetic).</p>`,
      `<p>So the same small step in the model gives a small change in the one-token score and a large one in the five-token score. The model did not do anything different. The ruler magnifies a gain that sits in the middle of the range, where several tokens are each only partly reliable.</p>`,
      `<p>Our reading: this is the main mechanism, and it needs nothing but multiplication.</p>`,
    ],
    callout: { kind: 'tip', text: 'Try it by hand: raise a chance to the fifth power with a calculator for two nearby values.' },
    changes: [['~', 'a small gain, magnified']], metrics: chips('exact match', tokens(s.L), `${times(s.illus.gainEm, 1)} higher`),
    scene: () => barsCard('Same step, two rulers', [
      { label: 'one, before', v: ILLUS.low, text: f2(ILLUS.low), color: COL.changed },
      { label: 'one, after', v: ILLUS.high, text: f2(ILLUS.high), color: COL.changed },
      { label: 'five, before', v: s.illus.lowEm, text: f3(s.illus.lowEm), color: COL.hit },
      { label: 'five, after', v: s.illus.highEm, text: f3(s.illus.highEm), color: COL.hit },
    ], `${times(s.illus.gainEm, 1)} against ${pct(s.illus.gainTok, 0)}`),
  },
  {
    short: 'Pass line', chapter: 'concept', title: 'The pass line moves with the answer length',
    body: [
      `<p>Calling a skill "present" needs a pass line. Take one half. The size where the whole answer passes it comes from this formula: ${raw(EXPR.pass)} (our arithmetic, for our family).</p>`,
      `<p>For ${tokens(one.len)} the pass size is ${one.label}. For ${tokens(five.len)} it is ${five.label}, and for ${tokens(s.lens.at(-1).len)} it is ${s.lens.at(-1).label}. The same family, the same pass line, the same smooth curve: the "emergence" size moves as the answer gets longer, because a longer answer is a stricter ruler.</p>`,
      `<p>Schaeffer et al. predict that a longer target string lowers accuracy "approximately geometrically", which is what pushes the pass size up (our reading). Their test on real outputs comes in a later step.</p>`,
    ],
    callout: { kind: 'insight', text: 'If the size where a skill appears moves when you change the answer length, the size belongs to the ruler.' },
    changes: [['~', 'pass size depends on length']], metrics: chips('pass line', `${tokens(one.len)} to ${tokens(s.lens.at(-1).len)}`, five.label),
    scene: () => tableCard('Size that passes one half', [['answer', 14, 'start'], ['size', 406, 'end']], s.lens.map((l) => [tokens(l.len), l.label]), `${five.label} for ${tokens(five.len)}`, s.lens.findIndex((l) => l.len === s.L)),
  },
  {
    short: 'New ruler', chapter: 'concept', title: 'Change the ruler and the jump goes',
    body: [
      `<p>Now score the same outputs a different way. <b>Token edit distance</b> counts how many tokens you would have to change to fix the answer. Schaeffer et al. use it as an "${say('editDist')}", and for a continuous score they also name the Brier score (a squared-error score that gives credit for a nearly right probability). In their model: ${raw(FORMULA.edit)}.</p>`,
      `<p>Their result: "${say('linear')}". In our family the expected number of wrong tokens falls from ${f2(s.smallest.wrong)} at ${s.smallest.label} to ${f2(s.largest.wrong)} at ${s.largest.label}. At every half-step the count shrinks by a factor between ${f2(s.jump.shrinkMin)} and ${f2(s.jump.shrinkMax)}: no step, no flat part.</p>`,
      `<p>Exact match, on the same family, grows by ${times(s.jump.growMax, 0)} at its biggest step (starting from a tiny score) and by only ${times(s.jump.growLast, 2)} at its last (our arithmetic). Same models, same outputs.</p>`,
    ],
    callout: { kind: 'tip', text: 'Keep the outputs. Re-score them with a smooth metric before you trust a jump.' },
    changes: [['-', 'the jump, under a smooth score']], metrics: chips('edit distance', tokens(s.L), 'steady fall'),
    scene: () => barsCard('Expected wrong tokens', decades.map((x) => ({ label: x.label, v: x.wrong, text: f2(x.wrong), color: COL.hit })), 'no step'),
  },
  {
    short: 'Few questions', chapter: 'concept', title: 'Too few questions hide small scores',
    body: [
      `<p>There is a second cause. Schaeffer et al. name it: "${say('secondary')}". The test set sets the <b>resolution</b>, the smallest score it can tell from zero. They list "${say('resolution')}".</p>`,
      `<p>In our family, at ${s.zeroAt[2].label} the true exact match is ${f3(s.zeroAt[2].em)}. With ${fmtInt(z0.n)} questions, ${EXPR.zero} gives a ${pct(z0.zeroChance[2], 0)} chance of seeing zero; with ${fmtInt(z1.n)} questions it is ${pct(z1.zeroChance[2], 2)} (our arithmetic).</p>`,
      `<p>We also ran both tests with seeded random draws (Park-Miller, the same in the Python cell). The ${fmtInt(z0.n)}-question test saw its first right answer at ${sz[z0.firstSeen].label}; the ${fmtInt(z1.n)}-question test at ${sz[z1.firstSeen].label}. Below those sizes the small test reads exactly zero while the true score is above it.</p>`,
    ],
    callout: { kind: 'warn', text: 'A score of zero from a small test means "too small to see", not "cannot do it".' },
    changes: [['~', 'zero can hide a small score']], metrics: chips('exact match', `${fmtInt(z0.n)} questions`, 'reads zero'),
    scene: () => tableCard('Right answers per test (seeded)', [['size', 14, 'start'], [`${fmtInt(z0.n)} questions`, 250, 'end'], [`${fmtInt(z1.n)} questions`, 406, 'end']],
      sz.slice(0, TASK.zeroSizes + 1).map((x, i) => [x.label, String(z0.counts[i]), String(z1.counts[i])]), 'small tests read zero', 2),
  },
  {
    short: 'Real data', chapter: 'case', title: 'What the real data showed',
    body: [
      `<p>Our toy only shows what the maths can do. Schaeffer et al. tested it on real outputs. Setup: the InstructGPT/GPT-3 model family, on "${say('tasks')}". Their finding with more test data: "${say('aboveChance')}", and accuracy falls with answer length as predicted.</p>`,
      `<p>They also counted metrics across a public benchmark of tasks, BIG-Bench: "${say('bigbench')}". Hand-annotated task cases gave "${say('hand')}". More than ${BIG.sharePct} percent of the emergent cases they examined (on hand-annotated BIG-Bench tasks) came from two metrics, ${say('twoNames')} and ${say('twoNames2')}.</p>`,
      `<p>These are the authors' counts, not ours, and they come from published model outputs, not a run we made. Our reading: the pattern fits the maths above: all-or-nothing rulers are where the jumps live.</p>`,
    ],
    callout: { kind: 'insight', text: 'In their count most metrics showed no emergence at all. The jumps sat with two all-or-nothing scores.' },
    changes: [['+', 'real outputs, same pattern']], metrics: chips('two rulers', 'long answers', `at most ${BIG.atMost} of ${BIG.metrics}`),
    scene: () => barsCard('Metrics showing emergence', [
      { label: 'all metrics', v: BIG.metrics, text: String(BIG.metrics), color: COL.changed },
      { label: 'possible', v: BIG.atMost, text: String(BIG.atMost), color: COL.hit },
      { label: 'hand-checked', v: BIG.hand, text: String(BIG.hand), color: COL.hit },
    ], `at most ${BIG.atMost} of ${BIG.metrics}`),
  },
  {
    short: 'Limits', chapter: 'tradeoff', title: 'What this does not prove',
    body: [
      `<p>Be careful about the size of the claim. The authors themselves write: "${say('notClaim')}". Their point is that earlier claimed cases might be a mirage, in their words "${say('mirage')}".</p>`,
      `<p>Three limits (our reading). First, our toy assumes a smooth per-token chance and independent tokens; real tokens depend on each other. Second, a smooth score still needs a model: to forecast an exact-match score you must forecast the one-token chance first and then apply the length, which is the work of lessons 7.2 and 7.3. Third, a jump that stays under a smooth score would be real, and we have not shown that none exists.</p>`,
      `<p>What the check does give you: a way to ask whether a jump needs a new explanation at all.</p>`,
    ],
    callout: { kind: 'warn', text: 'Smooth under a better ruler is evidence about the tasks checked, not a law for all abilities.' },
    changes: [['~', 'scope: the cases checked']], metrics: chips('smooth ruler', 'any length', 'not a proof'),
    scene: () => textCard('What it does and does not show', [
      'shows: exact match can make a step',
      'shows: small tests can read zero',
      'does not show: no real jumps exist',
      'does not replace forecasting p',
    ], 'cases checked, not all'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'Four questions for any emergence claim',
    body: [
      `<p>When you see "the ability appears at size X", ask four things. <b>Which metric?</b> Exact match and multiple choice grade give steps; edit distance and Brier score do not. <b>How many steps must be right?</b> Compute the whole-answer chance from the one-token chance. <b>How many test questions?</b> Compute the chance of seeing zero. <b>How many model sizes?</b> Few sizes, and none in the jump region, make any curve look like a step (our reading).</p>`,
      `<p>If the jump survives a smooth metric, more questions and a denser set of sizes, you have something worth explaining. If not, it was the ruler (our reading).</p>`,
      `<p>Next: put the whole track together, from a budget to a run plan (lesson 7.16).</p>`,
    ],
    callout: { kind: 'tip', text: 'Metric, steps, questions, sizes. Four checks before a claim about a sudden skill.' },
    changes: [['+', 'a four-question check']], metrics: chips('re-score first', 'count the steps', 'then explain'),
    scene: () => textCard('Before you call it emergence', [
      'which metric drew the curve?',
      'how many tokens must all be right?',
      'how many test questions?',
      'how many model sizes?',
    ], 'ask what the ruler is'),
  },
];

export const lesson = {
  id: 't7-emergence-real-or', number: '7.15', track: 'Track 7: Scaling laws and research method', section: 'Lessons',
  title: 'Emergence: real or a ruler effect?',
  summary: 'How an all-or-nothing score turns a smooth gain per token into a sudden jump, why small test sets hide small scores, what Schaeffer et al. found on real outputs, and what their check does not prove.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '7.16 Capstone: plan and price a run', nextHref: '#/7.16/1',
  metrics: [{ key: 'ruler', label: 'Score' }, { key: 'steps', label: 'Tokens' }, { key: 'shows', label: 'Shows' }],
  legend: [],
  goals: [
    { text: 'Why every-token-right multiplies a smooth gain', step: 3 },
    { text: 'Why the "emergence" size moves with answer length', step: 5 },
    { text: 'Why a small test set reads zero', step: 7 },
    { text: 'What the real data showed, and what it does not prove', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t7-emergence-real-or.py', import.meta.url), 'The made-up family: the chance of one token, exact match and tokens wrong at nine sizes, the pass size for four answer lengths, and a seeded test with twenty and with a thousand questions. Change the constants or the answer length and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t7-emergence-real-or/math.js'),
  },
};
