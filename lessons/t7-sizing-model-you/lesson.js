// Lesson 7.13: sizing a model you will serve. Every fact comes from ./math.js; no number is typed here
// (tests/check-t7-sizing-model-you.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, ASSUMED, PAPER, SIX, INF, RATIO, TARGET,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, f2, f4, times, pct, bn, tn,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), A = ASSUMED, mid = A.pick;
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (bill, price, gives) => ({ bill: metric(bill, 'the bill'), price: metric(price, 'the price'), gives: metric(gives, 'what you get') });
const beyondFlops = s.flops.filter((r) => r.beyond), beyondDollars = s.dollars.filter((r) => r.beyond);

const steps = [
  {
    short: 'Two bills', chapter: 'problem', title: 'Training is paid once, serving every day',
    body: [
      `<p>Lesson 7.9 priced the one-time bill for a training run. A model people use also has a second bill: every token it writes costs arithmetic too, and that bill grows with use. When does the second bill pass the first? And if it does, how much longer than the Chinchilla rule of thumb (lesson 7.5) should you train a smaller model?</p>`,
      `<p>We keep the running example of Track 7: Chinchilla, ${bn(TARGET.n, 0)} parameters on ${tn(TARGET.d, 1)} tokens. <b>Loss</b> is the model's average error on the next token; lower is better. We ask which model reaches the same loss at the least total cost once serving is counted.</p>`,
      `<p>Everything here is arithmetic on a paper's rules. No GPU was run. We call the paper's published numbers "the paper's" and our own sums "our arithmetic".</p>`,
    ],
    callout: { kind: 'insight', text: 'Training is one bill. Serving is a second bill that grows with every user.' },
    changes: [['+', 'a second bill: serving']], metrics: chips('train, then serve', 'per token', 'size and data plan'),
    scene: () => textCard('One model, two bills', [
      `train: ${SIX} FLOPs per parameter per token`,
      `serve: ${INF} FLOPs per parameter per token`,
      'serving repeats for every user',
    ], 'two bills'),
  },
  {
    short: 'Price per token', chapter: 'concept', title: 'A served token costs a third of a trained one',
    body: [
      `<p>The paper uses the standard rule: "${say('flops')}". A <b>FLOP</b> is one step of arithmetic; <b>N</b> is the number of parameters (the learned numbers in the model). Training runs the model forward and then backward, so a trained token costs ${SIX} per parameter. Serving only runs forward, so a served token costs ${INF}.</p>`,
      `<p>So one served token costs ${f2(s.oneThird)} of a trained token, our arithmetic: ${EXPR.even}. That discount does not make serving cheap, though: a model people use serves far more tokens than it trained on.</p>`,
    ],
    callout: { kind: 'tip', text: `Rule of thumb: ${FORMULA.train}; ${FORMULA.serve}.` },
    changes: [['+', 'two prices per token']], metrics: chips('one token', `${SIX} train, ${INF} serve`, 'cheaper each'),
    scene: () => tableCard('FLOPs per token', [['use', 14, 'start'], ['per parameter', 406, 'end']], [
      ['train one token', String(SIX)], ['serve one token', String(INF)], ['serve ÷ train', f2(s.oneThird)],
    ], 'two prices', 1),
  },
  {
    short: 'Break-even', chapter: 'concept', title: 'Serving passes training at three times the training tokens',
    body: [
      `<p>Set the two bills equal: ${INF} × N × served = ${SIX} × N × trained. N cancels, so ${FORMULA.even} (${EXPR.even}). This does not depend on model size. Our arithmetic.</p>`,
      `<p>For the Chinchilla run (70B parameters on ${tn(TARGET.d, 1)} tokens, lesson 7.5): ${EXPR.evenChin} served tokens. For Llama 2 7B, "${say('l2')}" (the paper), serving passes training after ${tn(s.real[1].even, 1)}. For Llama 3 8B, "${say('l3')}": after ${tn(s.real[2].even, 1)}.</p>`,
      `<p>One caveat: this counts FLOPs, not money, and it treats a trained and a served FLOP as equally cheap. The next step tests that.</p>`,
    ],
    callout: { kind: 'insight', text: 'In FLOPs, serving passes training once you have served three times the tokens you trained on.' },
    changes: [['+', 'break-even at three times the data']], metrics: chips('equal at', tn(s.even, 1), 'for the Chinchilla run'),
    scene: () => tableCard('Serving passes training at', [['model', 14, 'start'], ['trained', 262, 'end'], ['served', 406, 'end']], s.real.map((r) => [r.name, tn(r.d, 1), tn(r.even, 1)]), tn(s.even, 1), 0),
  },
  {
    short: 'Not dollars', chapter: 'concept', title: 'FLOPs are not dollars: utilization differs',
    body: [
      `<p><b>Utilization</b> (MFU) is the share of a GPU's peak arithmetic that you really use (lesson 7.9). The paper: "${say('mfuInf')}" in serving, "${say('mfuTr')}" (the paper cites other studies for both). Its reason: "${say('smallBatch')}". For comparison, Llama 3's paper says of its own training (Llama 3 405B, H100 GPUs): ${say('l3Mfu')}.</p>`,
      `<p>If a served FLOP costs more than a trained FLOP, serving passes training sooner. The paper's own check, in its setup (an inference demand of two trillion tokens, A100 GPUs, serving after eight-bit quantization (storing the model's numbers in fewer bits), Lambda Labs prices), on a Chinchilla-70B model: "${say('extra')}", and "${say('fifty')}".</p>`,
      `<p>Our assumption, not a measurement: training at ${f2(A.trainMfu)} (lesson 7.9's middle value) and serving at ${A.serveMfu.map(f2).join(', ')}, with the same price per GPU-hour for both. The break-even for the Chinchilla run then falls from ${tn(s.evenMfu[0].tokens)} to ${tn(s.evenMfu[1].tokens)} and ${tn(s.evenMfu[2].tokens)} served tokens. The paper also notes serving can be cheaper if you quantize: "${say('quant')}" (lesson 7.14).</p>`,
    ],
    callout: { kind: 'warn', text: 'Never borrow a serving utilization from another setup: measure yours, with your batch, engine and hardware.' },
    changes: [['~', 'break-even falls with low utilization']], metrics: chips(`serving at ${f2(A.serveMfu[mid])}`, tn(s.evenMfu[mid].tokens), 'break-even in dollars'),
    scene: () => barsCard('Break-even, served tokens (our assumption)', s.evenMfu.map((e, i) => ({ label: `use ${f2(e.mfu)}`, v: e.tokens, text: tn(e.tokens), color: i === 0 ? COL.own : COL.changed })), tn(s.evenMfu[mid].tokens)),
  },
  {
    short: 'Same loss', chapter: 'concept', title: 'Fix the loss, then look for the cheapest model',
    body: [
      `<p>Chinchilla (lesson 7.5) fixed the compute and asked for the lowest loss. The paper turns that around: "${say('converse')}" the model size and token count that cost least. Its goal: "${say('goal')}" the quality. In our words: ${FORMULA.goal}.</p>`,
      `<p>Many pairs of size and data reach one loss: a bigger model needs fewer tokens, a smaller one needs more. We use the paper's choice of loss formula: "${say('coef')}" (${FORMULA.loss}, as printed; lesson 7.5). Target: the loss of Chinchilla 70B on its tokens, ${f4(s.l)}, our arithmetic on that formula.</p>`,
      `<p>With nothing served, our solver (a plain search over model sizes) finds ${bn(s.base.n)} on ${tn(s.base.d)} tokens: ${s.base.ratio.toFixed(0)} tokens per parameter, not the rule of thumb's ${RATIO}. That is how this fitted formula behaves (our reading: lesson 7.5's three methods did not agree exactly). We use it as the "train-only" baseline, as the paper does for its Chinchilla-style models.</p>`,
    ],
    callout: { kind: 'insight', text: 'Fix the loss you need, then pick the size and token count with the least training plus serving arithmetic.' },
    changes: [['+', 'a cost with serving inside']], metrics: chips(`loss ${s.l.toFixed(2)}`, 'fixed', `${bn(s.base.n, 1)} with no serving`),
    scene: () => tableCard('Same loss, no serving', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['target loss', f4(s.l)], ['cheapest size', bn(s.base.n)], ['its tokens', tn(s.base.d)], ['tokens per parameter', s.base.ratio.toFixed(0)],
    ], f4(s.l)),
  },
  {
    short: 'Smaller, longer', chapter: 'concept', title: 'More serving means a smaller model on more data',
    body: [
      `<p>Now add served tokens. Our solver, same loss, FLOPs only (our arithmetic):</p>`,
      `<p>${s.flops.map((r) => `At ${tn(r.demand, 0)} served: ${bn(r.n)} on ${tn(r.d)} tokens, ${times(r.dMult)} the baseline's data, ${pct(r.saving)} fewer FLOPs than the baseline.`).join(' ')}</p>`,
      `<p>The paper prints a similar case: "${say('theirs')}" (a ${bn(PAPER.n0, 0)} model, ${tn(PAPER.dinf, 0)} served). Our solver gives ${bn(s.ours.n)} on ${times(s.ours.dMult)} the data and ${pct(s.ours.saving, 0)} fewer FLOPs: the same shape, not the same numbers. We could not reproduce theirs from the printed constants and their code is not saved here, so treat ours as our own arithmetic.</p>`,
      `<p>The paper also assumes: "${say('sameDemand')}". And it needs you to know the demand: "${say('demand')}".</p>`,
    ],
    callout: { kind: 'insight', text: 'The more tokens you will serve, the smaller the cheapest model gets, and the longer you train it.' },
    changes: [['~', 'smaller model, more data']], metrics: chips(`${tn(A.demands[1], 0)} served`, `${bn(s.flops[1].n, 1)} model`, `${pct(s.flops[1].saving, 0)} fewer FLOPs`),
    scene: () => barsCard('Cheapest model size (our arithmetic)', [
      { label: 'no serving', v: s.base.n, text: bn(s.base.n, 1), color: COL.own },
      ...s.flops.map((r) => ({ label: `${tn(r.demand, 0)} served`, v: r.n, text: bn(r.n, 1), color: COL.changed })),
    ], bn(s.flops[2].n, 1)),
  },
  {
    short: 'Tokens per parameter', chapter: 'concept', title: 'How far past the rule of twenty?',
    body: [
      `<p>The rule of thumb is ${RATIO} tokens per parameter (lesson 7.5). The Chinchilla run sits on it. Our arithmetic for two real models, using the paper's token counts: Llama 2 7B has ${fmtInt(Math.round(s.real[1].ratio))} tokens per parameter (${times(s.real[1].over, 1)} the rule); Llama 3 8B has ${fmtInt(Math.round(s.real[2].ratio))} (${times(s.real[2].over, 1)}).</p>`,
      `<p>Tokens per parameter for our solver's models (same loss, FLOPs only): ${s.flops.map((r) => `${fmtInt(Math.round(r.ratio))} at ${tn(r.demand, 0)} served`).join(', ')}. So real models are in the same range as the answers for large serving demand. Our sources do not say how Llama's makers chose their sizes, so this is a comparison, not an explanation.</p>`,
    ],
    callout: { kind: 'tip', text: `Tokens per parameter = tokens trained ÷ parameters. The rule of thumb is ${RATIO}; serving-heavy plans go far beyond.` },
    changes: [['~', 'far above twenty tokens per parameter']], metrics: chips('tokens ÷ parameters', `${RATIO} is the rule`, `up to ${fmtInt(Math.round(s.real[2].ratio))}`),
    scene: () => tableCard('Tokens per parameter', [['model', 14, 'start'], ['per parameter', 300, 'end'], ['× the rule', 406, 'end']], s.real.map((r) => [r.name, fmtInt(Math.round(r.ratio)), times(r.over, 1)]), fmtInt(Math.round(s.real[2].ratio)), 2),
  },
  {
    short: 'In dollars', chapter: 'concept', title: 'Dollars push it further',
    body: [
      `<p>In dollars a served token counts for more. Because we assume the same price per GPU-hour for both, a served FLOP costs ${f2(s.w)} times a trained one, so a served token counts like ${f2(s.w)} trained ones in dollars: weight = ${EXPR.wExample} (${FORMULA.dollars}). The paper's cost objective is the same idea with separate utilizations for input and output tokens; we use one number. Our reading of the paper's equation, our arithmetic.</p>`,
      `<p>${s.dollars.map((r) => `At ${tn(r.demand, 0)} served: ${bn(r.n)} on ${tn(r.d)} tokens (${fmtInt(Math.round(r.ratio))} per parameter), ${pct(r.saving)} cheaper than the baseline.`).join(' ')}</p>`,
      `<p>The paper's version of this point (its setup is in the section on utilization above): "${say('extra')}". Our reading: it matters more where serving runs at low utilization; bigger batches or a quantized model would move the answer back.</p>`,
    ],
    callout: { kind: 'warn', text: 'The weight is our assumption. Measure your own serving utilization before you trust a dollar plan.' },
    changes: [['~', `served tokens count ${f2(s.w)} times`]], metrics: chips(`weight ${f2(s.w)}`, `${bn(s.dollars[1].n, 1)} model`, `${pct(s.dollars[1].saving, 0)} cheaper`),
    scene: () => tableCard('Cheapest model, in dollars', [['served', 14, 'start'], ['size', 232, 'end'], ['cheaper', 406, 'end']], s.dollars.map((r) => [tn(r.demand, 0), bn(r.n, 1), pct(r.saving, 0)]), bn(s.dollars[2].n, 1), 1),
  },
  {
    short: 'Wrong guess', chapter: 'concept', title: 'What if the demand guess is wrong?',
    body: [
      `<p>You pick the size before you know the demand. Our arithmetic: size the model for three demands (none, ${tn(A.sized[1], 0)}, ${tn(A.sized[2], 0)}), then see how many more FLOPs it costs than the best size when the real demand is ${tn(A.actual[0], 0)} or ${tn(A.actual[1], 0)}.</p>`,
      `<p>A model sized for no serving costs ${pct(s.hurt, 0)} more if ${tn(A.actual[1], 0)} are served. A model sized for ${tn(A.sized[2], 0)} costs ${pct(s.overSized, 0)} more if only ${tn(A.actual[0], 0)} are served. The middle guess is wrong by ${pct(s.regret[1].rows[0].extra, 0)} and ${pct(s.regret[1].rows[1].extra, 0)}. The risk runs both ways: sizing for a huge demand that never arrives is as costly as ignoring serving.</p>`,
    ],
    callout: { kind: 'tip', text: 'Size for a demand you can defend, and keep a range: both ends of a wrong guess cost real compute.' },
    changes: [['~', 'a wrong guess costs both ways']], metrics: chips('wrong demand', `${pct(s.overSized, 0)} extra at worst`, 'two-sided risk'),
    scene: () => tableCard('Extra FLOPs when the guess is wrong', [['sized for', 14, 'start'], [`${tn(A.actual[0], 0)} served`, 262, 'end'], [`${tn(A.actual[1], 0)} served`, 406, 'end']], s.regret.map((g) => [g.sized === 0 ? 'none' : tn(g.sized, 0), pct(g.rows[0].extra, 0), pct(g.rows[1].extra, 0)]), pct(s.hurt, 0), 0),
  },
  {
    short: 'How far', chapter: 'concept', title: 'How far can you overtrain?',
    body: [
      `<p>The fit says go as far as the demand justifies. Does a model really keep improving? The paper tested it: "${say('models')}". Result: "${say('plateau')}". But larger models went less far: "${say('tested')}".</p>`,
      `<p>And the paper warns about the fit itself: "${say('overest')}". In our tables, ${beyondFlops.length} of the FLOPs rows and ${beyondDollars.length} of the dollar rows need more than ${fmtInt(PAPER.tested)} tokens per parameter: past what the paper tested at sizes like ours. Our reading: use those rows to see the direction, and run a small pilot at the ratio you plan before you commit.</p>`,
    ],
    callout: { kind: 'warn', text: 'Above the tested range the formula is an extrapolation, and the paper says it likely overstates the gain from more data.' },
    changes: [['~', 'past the tested range, pilot first']], metrics: chips('tested', `${fmtInt(PAPER.tested)} to ${fmtInt(PAPER.ratioMax)}`, 'tokens per parameter'),
    scene: () => barsCard('Tokens per parameter (our rows)', [
      { label: 'tested, big', v: PAPER.tested, text: fmtInt(PAPER.tested), color: COL.own },
      ...s.dollars.map((r) => ({ label: `$ ${tn(r.demand, 0)}`, v: r.ratio, text: fmtInt(Math.round(r.ratio)), color: r.beyond ? COL.changed : COL.hit })),
    ], fmtInt(Math.round(s.dollars[2].ratio))),
  },
  {
    short: 'Recipe', chapter: 'result', title: 'The sizing recipe',
    body: [
      `<p>One: estimate the tokens you will serve. Two: compare with ${FORMULA.even}: above that line serving is the bigger bill in FLOPs. Three: measure your serving utilization and divide your training utilization by it to get the weight. Four: fix the loss you need and search model sizes for the least total cost. Five: check the ratio against what has been tested and pilot before a big run.</p>`,
      `<p>Our reading of the whole lesson: serving-heavy plans want a smaller model on more data, the answer is sensitive to the demand and the utilization you assume, and both are guesses until you measure. Next: how quantization changes the damage and the cost (lesson 7.14).</p>`,
    ],
    callout: { kind: 'tip', text: 'Estimate demand, compute the break-even, measure utilization, search sizes, pilot the ratio.' },
    changes: [['+', 'a five-step sizing recipe']], metrics: chips('your demand', 'your utilization', 'a size and a data plan'),
    scene: () => textCard('Sizing a model you will serve', [
      'estimate the served tokens',
      'compare with the break-even',
      'weight them by utilization',
      'search sizes at a fixed loss',
      'pilot the token ratio',
    ], 'sizing recipe'),
  },
];

export const lesson = {
  id: 't7-sizing-model-you', number: '7.13', track: 'Track 7: Scaling laws and research method', section: 'Lessons',
  title: 'Sizing a model you will serve',
  summary: 'When serving costs pass training, why that favours a smaller model trained on more tokens, and how far the paper that studied it says to go.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '7.14 Quantization and scale', nextHref: '#/7.14/1',
  metrics: [{ key: 'bill', label: 'Bill' }, { key: 'price', label: 'Price' }, { key: 'gives', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'When serving passes training', step: 3 },
    { text: 'Why FLOPs and dollars differ', step: 4 },
    { text: 'How serving shrinks the best model', step: 6 },
    { text: 'How far past the rule is tested', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t7-sizing-model-you.py', import.meta.url), 'The break-even for three models, the cheapest model size at a fixed loss for three serving demands, the dollar version, and the cost of a wrong demand guess. Change the demands or the utilization and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t7-sizing-model-you/math.js'),
  },
};
