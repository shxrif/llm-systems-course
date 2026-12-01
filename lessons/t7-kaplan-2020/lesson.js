// Lesson 7.4: Kaplan 2020. Every fact comes from ./math.js; no number is typed here
// (tests/check-t7-kaplan-2020.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, K, FIT, RANGE, DEMO, GPT3, CHIN, GRID, EIGHT,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, f1, f2, f3, big, perParam,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it applies'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const fr = s.frontier;
const times = (x) => `${x.toFixed(2)}×`;

const steps = [
  {
    short: 'Big and thin', chapter: 'problem', title: 'Two models, one budget, two shapes',
    body: [
      `<p>Hoffmann et al. list large models side by side: GPT-3 with ${big(GPT3.N)} parameters trained on ${big(GPT3.D)} tokens, Chinchilla with ${big(CHIN.N)} parameters on ${big(CHIN.D)} tokens. A <b>token</b> is one piece of text the model reads; a <b>parameter</b> is one number the model learns. Divide one by the other and GPT-3 saw ${f1(s.gptTpp)} tokens per parameter, Chinchilla ${f1(s.chinTpp)} (our division of their table).</p>`,
      `<p>Why did GPT-3 come out "big and thin": many parameters, few tokens each? The same paper writes: "${say('following')}" and ties that habit to Kaplan et al. (2020). This lesson reads that first paper: what it measured, what rule it drew, and how far the rule can be trusted. Lesson 7.5 reads the paper that replaced it.</p>`,
      `<p>Our running example for this track is that pair of models, with the budget formula ${raw(FORMULA.fl)}: the compute C in floating-point operations (FLOPs) is six times parameters N times tokens D (our shorthand; Kaplan et al. use the same count for non-embedding parameters).</p>`,
    ],
    callout: { kind: 'insight', text: 'Same kind of model, two very different mixes of size and data.' },
    changes: [['+', `GPT-3: ${f1(s.gptTpp)} tokens per parameter`], ['+', `Chinchilla: ${f1(s.chinTpp)}`]],
    metrics: chips('their Table 1', 'one division', `${f1(s.gptTpp)} against ${f1(s.chinTpp)}`),
    scene: () => barsCard('Tokens per parameter (our division)', [
      { label: 'GPT-3', v: s.gptTpp, text: f1(s.gptTpp), color: COL.changed },
      { label: 'Chinchilla', v: s.chinTpp, text: f1(s.chinTpp), color: COL.hit },
    ], 'big and thin'),
  },
  {
    short: 'The paper', chapter: 'concept', title: 'What Kaplan et al. measured',
    body: [
      `<p>Kaplan et al. trained many small language models and recorded the test loss: how many nats (a unit of surprise) the model loses per token on text it has not seen. They varied model size ("${say('range')}"), dataset size ("${say('dataRange')}") and compute.</p>`,
      `<p>They count size without the embedding table, the lookup that turns a token into numbers: "${say('sizeDef')}". Our reading: this makes small models look smaller than their total parameter count, and the gap shrinks as models grow.</p>`,
      `<p>The result is a set of power laws (lesson 0.8): loss falls as a power of size, of data and of compute, each when the other two do not hold it back. The fitted exponents are ${f3(FIT.alphaN)} for size, ${f3(FIT.alphaD)} for data and ${f3(FIT.alphaC)} for compute. From them the authors draw a rule for splitting a compute budget.</p>`,
    ],
    callout: { kind: 'tip', text: 'Size here means non-embedding parameters, not the total.' },
    changes: [['+', 'loss as a power of size, data, compute']],
    metrics: chips('small language models', `${fmtInt(RANGE.lo)} to ${big(RANGE.hi)}`, 'three power laws'),
    scene: () => textCard('What the paper varied', [
      'model size, non-embedding parameters',
      'dataset size, in tokens',
      'compute for each run',
      'it records the test loss, in nats',
    ], 'three dials'),
  },
  {
    short: 'The question', chapter: 'concept', title: 'The question: split a fixed budget',
    body: [
      `<p>The abstract says what they wanted: "${say('allocation')}" Given a budget, how big should the model be, and how many tokens should it see?</p>`,
      `<p>Compute is counted in PF-days: ${raw(FORMULA.pf)}, a petaFLOP per second kept up for a day (the paper's unit). The paper works with <b>C-min</b>, an estimate of the compute you need if the batch size is small, since the batch size sets how many tokens each step uses. They also state: "${say('critical')}"</p>`,
      `<p>For one pass over fresh data the budget is ${raw(FORMULA.fl)}, so a larger N leaves fewer tokens D. Any rule for the split is a statement about how fast N and D should grow when C grows.</p>`,
    ],
    callout: { kind: 'insight', text: 'Size and data share one budget: more of one means less of the other.' },
    changes: [['~', 'a budget split, not a size record']],
    metrics: chips('fixed compute', 'N × D is fixed', 'one growth rule'),
    scene: () => textCard('One budget, two knobs', [
      'compute C is fixed',
      'C is about six times N times D',
      'bigger N means fewer tokens',
      'the rule: how each grows with C',
    ], 'split the budget'),
  },
  {
    short: 'Table 5', chapter: 'concept', title: 'The answer in one table',
    body: [
      `<p>Table 5 of the paper gives the compute-efficient values: ${raw(EXPR.law)}, with C-min in PF-days. The exponents are ${K.pN} for parameters and ${K.pD} for tokens; the batch size grows with exponent ${K.pB} and the number of steps with ${K.pS}. The data line is for one epoch, meaning every token is seen once.</p>`,
      `<p>The two exponents add to ${f2(s.sum)}. That is not luck: since ${raw(FORMULA.fl)}, the product of size and data must use the whole budget, so their growth rates must add to one (our reading).</p>`,
      `<p>The abstract states the shape of the answer: "${say('modest')}" And the text: "${say('spent')}."</p>`,
    ],
    callout: { kind: 'warn', text: `The exponent ${K.pN} is a growth rate, not a share of the budget.` },
    changes: [['+', `size grows with exponent ${K.pN}`], ['+', `data grows with exponent ${K.pD}`]],
    metrics: chips('Table 5', 'two exponents', `${K.pN} and ${K.pD}`),
    scene: () => tableCard('Compute-efficient values (Table 5)', [['quantity', 14, 'start'], ['exponent', 406, 'end']], [
      ['model size N', String(K.pN)],
      ['batch size', String(K.pB)],
      ['steps', String(K.pS)],
      ['data D, one epoch', String(K.pD)],
    ], 'where the budget goes', 0),
  },
  {
    short: 'Ten times', chapter: 'concept', title: 'What ten times the budget buys',
    body: [
      `<p>Put the exponents to work. Ten times the compute gives ${EXPR.tenN} = ${times(s.tenN)} the model size and ${EXPR.tenD} = ${times(s.tenD)} the data (our arithmetic). Most of the extra goes into size.</p>`,
      `<p>Hoffmann et al. read Kaplan et al. the same way: "${say('reading')}." Their numbers are a little different from ours, ${f1(s.readN)} and ${f1(s.readD)} against ${f1(s.tenN)} and ${f1(s.tenD)}; we did not trace the small gap.</p>`,
      `<p>Their own finding, in one line: "${say('equal')}" Size and data should grow together. Lesson 7.5 shows how they got there.</p>`,
    ],
    callout: { kind: 'insight', text: 'Kaplan: spend extra budget on size first. Hoffmann: split it evenly.' },
    changes: [['+', `size ${times(s.tenN)}`], ['+', `data ${times(s.tenD)}`]],
    metrics: chips('ten times the budget', 'our arithmetic', `${times(s.tenN)} size, ${times(s.tenD)} data`),
    scene: () => barsCard('Growth for ten times the compute', [
      { label: 'model size', v: s.tenN, text: times(s.tenN), color: COL.changed },
      { label: 'data', v: s.tenD, text: times(s.tenD), color: COL.hit },
    ], 'size takes most'),
  },
  {
    short: 'Falling ratio', chapter: 'concept', title: 'Tokens per parameter keep falling',
    body: [
      `<p>Because size grows faster than data, the ratio of tokens to parameters is not a constant in this rule: it falls with budget. Evaluating Table 5 at ${GRID.map(fmtInt).join(', ')} PF-days gives ${fr.map((r) => perParam(r.tpp)).join(', ')} tokens per parameter (our arithmetic).</p>`,
      `<p>At the small end the rule is not far from the later rule of about ${f1(s.chinTpp)} tokens per parameter. The gap opens as the budget grows. Chinchilla's rule keeps the ratio about fixed.</p>`,
      `<p>Our reading: the words "big and thin" describe the direction of this trend, extended to large budgets, more than any single point in the paper's own data.</p>`,
    ],
    callout: { kind: 'insight', text: 'The advice was a trend, not a ratio: the bigger the budget, the fewer tokens per parameter.' },
    changes: [['~', 'tokens per parameter fall with budget']],
    metrics: chips('Table 5 evaluated', `${fmtInt(GRID[0])} to ${fmtInt(GRID[GRID.length - 1])} PF-days`, `${perParam(fr[0].tpp)} down to ${perParam(fr[fr.length - 1].tpp)}`),
    scene: () => tableCard('Table 5 at five budgets (our arithmetic)', [['PF-days', 14, 'start'], ['size', 190, 'end'], ['tokens', 300, 'end'], ['per param', 406, 'end']],
      fr.map((r) => [fmtInt(r.c), big(r.n), big(r.d), perParam(r.tpp)]), 'the ratio falls', fr.length - 1),
  },
  {
    short: 'Why little data', chapter: 'concept', title: 'Why the rule asked for so little data',
    body: [
      `<p>The paper's finding behind it: "${say('sample')}", meaning a bigger model reaches the same loss with fewer data points. The abstract goes on: "${say('modest')}"</p>`,
      `<p>The second ingredient is a limit on too little data. If the dataset is small for the model, the model overfits (it memorises instead of generalising). The paper's rule to avoid the penalty is ${raw(FORMULA.over)}, and it says: "${say('eightx')}"</p>`,
      `<p>Our arithmetic from that rule: ${EXPR.eight} = ${f2(s.eight)} times more data for ${EIGHT} times more parameters. At ${big(s.over[1].n)} parameters it asks for ${big(s.over[1].d)} tokens, close to the ${big(RANGE.webText2)} tokens of WebText2, their dataset. At ${big(GPT3.N)} parameters it asks for ${big(s.over[3].d)} tokens, which is ${f1(s.over[3].tpp)} tokens per parameter, still far fewer than ${f1(s.chinTpp)}.</p>`,
    ],
    callout: { kind: 'tip', text: 'The overfitting rule sets a minimum amount of data; it is not the best amount.' },
    changes: [['+', 'bigger models need less data per parameter']],
    metrics: chips('the overfitting rule', 'a data floor', `${f1(s.over[3].tpp)} tokens per param`),
    scene: () => tableCard('Data needed to avoid a penalty', [['size', 14, 'start'], ['tokens', 250, 'end'], ['per param', 406, 'end']],
      s.over.map((o) => [big(o.n), big(o.d), perParam(o.tpp)]), 'a data floor', 3),
  },
  {
    short: 'GPT-3 budget', chapter: 'concept', title: 'GPT-3 on Kaplan\'s table',
    body: [
      `<p>Our arithmetic: GPT-3's budget is ${EXPR.gpt3} = ${fmtInt(Math.round(s.gptC))} PF-days. At the critical batch size the paper says the compute is twice C-min, so C-min is about ${fmtInt(Math.round(s.gptCmin))} PF-days.</p>`,
      `<p>Put that into Table 5: a model of ${big(s.gptK.n)} parameters and ${big(s.gptK.d)} tokens, ${f1(s.gptK.tpp)} tokens per parameter. GPT-3 itself used ${big(GPT3.N)} and ${big(GPT3.D)}. So the table would ask for an even bigger and thinner model than GPT-3 was. We do not claim anyone used the table to size GPT-3; Hoffmann et al. only write that the trend and GPT-3's setup went together.</p>`,
      `<p>Two limits on this sum. Our reading of the batch-size step may be off by a small factor. And ${big(GPT3.N)} is ${f1(s.beyond)} times the largest model in the paper (${big(RANGE.hi)}), so the table is stretched far past its data.</p>`,
    ],
    callout: { kind: 'warn', text: 'This is our extrapolation of the paper\'s table, not a measurement.' },
    changes: [['~', 'GPT-3 sits on the same side as the rule']],
    metrics: chips('GPT-3 budget', `${fmtInt(Math.round(s.gptC))} PF-days`, `table: ${f1(s.gptK.tpp)} per param`),
    scene: () => barsCard('Tokens per parameter', [
      { label: 'Kaplan table', v: s.gptK.tpp, text: f1(s.gptK.tpp), color: COL.changed },
      { label: 'GPT-3', v: s.gptTpp, text: f1(s.gptTpp), color: COL.mixed },
      { label: 'Chinchilla', v: s.chinTpp, text: f1(s.chinTpp), color: COL.hit },
    ], 'same side'),
  },
  {
    short: 'How far', chapter: 'concept', title: 'How far to trust a line',
    body: [
      `<p>The authors were careful. They write: "${say('noTheory')}" and "${say('level')}"</p>`,
      `<p>Hoffmann et al. add two points about the fit. First: "${say('smaller')}" Second, they note "${say('curve')}". A line fitted to small runs can miss a bend that shows up at large size. We do not know how much each point mattered; lesson 7.6 reads the papers that tested this.</p>`,
      `<p>A seeded demo of the small-range risk (our simulation, not a measurement): take the true exponent ${K.pN} and ${s.budgets} budgets in steps of ten, move each size by up to ${f1(s.noisePct)} percent at random, and fit a line in log space. All ${s.budgets} points give ${f3(s.fitAll)}. The ${DEMO.few} smallest alone give ${f3(s.fitFew)}.</p>`,
    ],
    callout: { kind: 'tip', text: 'A short range of sizes plus noise can move an exponent a lot.' },
    changes: [['~', 'the exponent depends on the range fitted']],
    metrics: chips('a seeded demo', `${s.budgets} noisy points`, `${f3(s.fitFew)} against ${f3(s.fitAll)}`),
    scene: () => barsCard('Fitted exponent (our simulation)', [
      { label: 'true', v: K.pN, text: f3(K.pN), color: COL.hit },
      { label: 'all points', v: s.fitAll, text: f3(s.fitAll), color: COL.hit },
      { label: 'smallest few', v: s.fitFew, text: f3(s.fitFew), color: COL.changed },
    ], 'range matters'),
  },
  {
    short: 'Take away', chapter: 'result', title: 'What to keep from Kaplan 2020',
    body: [
      `<p>What the paper did: it fitted loss as a power law in size, data and compute over small models, and from that drew a rule for a fixed budget: size grows with exponent ${K.pN}, data with ${K.pD}.</p>`,
      `<p>What that rule did when extended: it favoured size over data, so tokens per parameter fall as the budget grows. GPT-3, a large model of the same period, saw ${f1(s.gptTpp)} tokens per parameter. A later paper found size and data should grow together, with about ${f1(s.chinTpp)} tokens per parameter.</p>`,
      `<p>What to do with a scaling paper: find the allocation table, check the run sizes, look for a caveats section and for papers that tested the same question. Next: lesson 7.5, Chinchilla.</p>`,
    ],
    callout: { kind: 'tip', text: 'Treat any scaling law as a fit over the range it was run on.' },
    changes: [['+', 'read the table, then the run range']],
    metrics: chips('all', 'a paper and an hour', 'a rule and its range'),
    scene: () => textCard('Kaplan 2020 in four lines', [
      'loss is a power law in size, data, compute',
      'size grows faster than data',
      'so tokens per parameter fall',
      'the fit came from small runs',
    ], 'a rule and its range'),
  },
];

export const lesson = {
  id: 't7-kaplan-2020', number: '7.4', track: 'Track 7: Scaling laws and research method', section: 'Lessons',
  title: 'Kaplan 2020',
  summary: 'What the first scaling-law paper measured, the rule it drew for splitting a compute budget, why that rule favoured big models trained on little data, and how far it can be trusted.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '7.5 Chinchilla', nextHref: '#/7.5/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What the paper measured and asked', step: 2 },
    { text: 'Table 5 and what ten times the budget buys', step: 5 },
    { text: 'Why tokens per parameter fall, and GPT-3 on the table', step: 8 },
    { text: 'How far to trust a fitted line', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t7-kaplan-2020.py', import.meta.url), 'Table 5 at five budgets, the overfitting rule, GPT-3\'s budget on the table, and a noisy fit of the exponent. Change the budget or the noise and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t7-kaplan-2020/math.js'),
  },
};
