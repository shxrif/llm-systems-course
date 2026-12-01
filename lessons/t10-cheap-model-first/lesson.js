// Lesson 10.11: cheap model first. Every fact comes from ./math.js; no number is typed here
// (tests/check-t10-cheap-model-first.mjs fails if one is).
import {
  story, quiz, say, TOY, EXPR, FORMULA, PRICE_10M_INPUT, API_PER_M, ROUTELLM_T6, ROUTELLM_BERT, FRUGAL, BIG, SMALL, VERSION, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, fmtMs, fmtS, times, pct, usd,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), c = s.c;
const metric = (v, sub) => ({ v, tone: '', sub });
const chips = (runs, cost, risk) => ({ runs: metric(runs, 'what runs'), cost: metric(cost, 'what it costs'), risk: metric(risk, 'what can break') });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const at = (rows, t) => rows.find((r) => r.threshold === t);
const t3 = at(s.sweep, 3), t5 = at(s.sweep, 5), t7 = at(s.sweep, TOY.threshold), t9 = at(s.sweep, 9);
const d0 = s.drift[0], d2 = s.drift[2], d4 = s.drift[4];
const COLS2 = [['item', 14, 'start'], ['value', 406, 'end']];

const steps = [
  {
    short: 'The bill', chapter: 'problem', title: 'Every query pays for the biggest model',
    body: [
      `<p>A chat service answers every query with ${BIG} on one H100 (vLLM ${VERSION}), the setup of lessons 5.12 and 5.25. Some queries are easy: a greeting, a date format, a plain fact. Yet each one pays the big model's price per token.</p>`,
      `<p>The idea of a <b>cascade</b>, in the words of the Google Research authors Gupta et al.: "${say('guptaIdea')}" A <b>router</b> is the other way to use the same idea; we define both in the next step.</p>`,
      `<p>How far apart are the prices? On our floors (the fewest milliseconds a step can take on one H100, lesson 5.12) one decode step of ${BIG} takes ${fmtMs(c.big)} and one step of ${SMALL}, the small model from lesson 5.25, takes ${fmtMs(c.small)}: ${times(c.ratio)} apart (our arithmetic, one chat alone, decode only). Among paid APIs the FrugalGPT authors found the same kind of gap: "${say('frugalPrice')}" That is ${times(s.priceRatio, 0)} at the prices the authors recorded.</p>`,
      `<p>The question for this lesson: how much does asking the small model first save, and what breaks when it is wrong and sure of itself?</p>`,
    ],
    callout: { kind: 'insight', text: 'If most queries are easy, paying the big model for all of them is the waste.' },
    changes: [['+', 'a small model in front of the big one']], metrics: chips('the big model', `${fmtMs(c.big)} per token`, 'nothing yet'),
    scene: () => barsCard('One decode step, floor (our arithmetic)', [
      { label: BIG, v: c.big, text: fmtMs(c.big), color: COL.own },
      { label: SMALL, v: c.small, text: fmtMs(c.small), color: COL.hit },
    ], 'the small model is cheap'),
  },
  {
    short: 'Two shapes', chapter: 'concept', title: 'A router decides before. A cascade decides after.',
    body: [
      `<p>Both shapes put a small model and a big model behind one endpoint. They differ in what the decision can see.</p>`,
      `<p>A <b>router</b> reads the query and picks one model. Only that model runs. RouteLLM trains routers on human preference data to choose between a strong and a weak model (GPT-4 and Mixtral 8x7B in their tests).</p>`,
      `<p>A <b>cascade</b> always runs the small model first and gives its answer a <b>score</b>, a number for how sure it is. If the score is high enough the answer goes out. If not, the query is <b>escalated</b>: the big model answers and its answer is used. FrugalGPT chains several models this way, with a learned scorer and a threshold at each link.</p>`,
      `<p>The router sees only the query. The cascade also sees the small model's answer and its score, but every escalated query pays for both models.</p>`,
    ],
    callout: { kind: 'insight', text: 'Router: choose, then run one model. Cascade: run the small model, then decide whether to trust it.' },
    changes: [['+', 'a decision step in front of the big model']], metrics: chips('router: one model', 'cascade: small first', 'a wrong decision'),
    scene: () => tableCard('Two ways to put a decision in front', [['shape', 14, 'start'], ['it sees', 406, 'end']], [
      ['router', 'the query'],
      ['cascade', 'query, answer, score'],
    ], 'when the decision is made', 1),
  },
  {
    short: 'The cost rule', chapter: 'concept', title: 'The small model runs on every query',
    body: [
      `<p>In a cascade the small model's reply is always paid for, even when the query then goes to the big model. So per token, in units of GPU time:</p>`,
      `<p>${raw(FORMULA.cost)}</p>`,
      `<p>The cascade costs less than the big model alone while ${raw(FORMULA.breakEven)}. On our floors that is ${pct(c.breakEven)}: the small model is only ${pct(c.extraShare)} of the big one, so you can escalate nearly every query before the cascade loses on cost. (If the scorer escalates everything, you pay for both models every time. FrugalGPT reports a case like it: "${say('frugalUnsure')}")</p>`,
      `<p>So on the cost side the cascade almost cannot lose. The risk is on the quality side, where the next steps go. Two limits on the numbers: our floors count GPU time for one chat alone, not a price list, and a real batched server shifts both models' costs. RouteLLM's own price estimate for its pair is ${usd(API_PER_M.gpt4)} and ${usd(API_PER_M.mixtral)} per million tokens, ${times(s.apiRatio, 0)} apart, another setup and not comparable to ours.</p>`,
    ],
    callout: { kind: 'tip', text: `Rule of thumb: ${FORMULA.breakEven}.` },
    changes: [['+', 'small model on every query'], ['~', 'big model only on escalated ones']], metrics: chips('small, then maybe big', `break-even ${pct(c.breakEven)}`, 'none on the cost side'),
    scene: () => tableCard('Cost per decode token (our arithmetic)', COLS2, [
      ['small step', fmtMs(c.small)],
      ['big step', fmtMs(c.big)],
      ['big ÷ small', times(c.ratio)],
      ['break-even share', pct(c.breakEven)],
    ], 'escalate up to the break-even', 3),
  },
  {
    short: 'Toy workload', chapter: 'concept', title: 'A toy workload to run the arithmetic',
    body: [
      `<p>We have no GPU run for any cascade, so we use a small seeded simulation: ${fmtInt(TOY.n)} queries, ${pct(TOY.hard, 0)} of them hard. <b>Every probability below is our assumption</b>, chosen to show the arithmetic, not measured on any model.</p>`,
      `<p>The small model is right on ${pct(TOY.smallOk.easy, 0)} of easy queries and ${pct(TOY.smallOk.hard, 0)} of hard ones. The big model is right on ${pct(TOY.bigOk.easy, 0)} and ${pct(TOY.bigOk.hard, 0)}. Over the mix, the small model alone is right ${pct(s.smallAcc)} of the time and the big model alone ${pct(s.bigAcc)}. The ${fmtInt(TOY.n)} draws use Park–Miller random numbers, the same in the Python cell.</p>`,
      `<p>Cost per query is the floor from the last step, so a run's cost is a share of what the big model alone would cost.</p>`,
    ],
    callout: { kind: 'warn', text: 'Our simulation, our assumptions: it shows how the pieces trade off, not what your models will do.' },
    changes: [['+', 'a seeded workload with easy and hard queries']], metrics: chips('both models', `${fmtMs(c.small)} + ${fmtMs(c.big)}`, 'assumed accuracies'),
    scene: () => tableCard('Share right, by query (our assumption)', [['right on', 14, 'start'], ['small', 300, 'end'], ['big', 406, 'end']], [
      ['easy', pct(TOY.smallOk.easy, 0), pct(TOY.bigOk.easy, 0)],
      ['hard', pct(TOY.smallOk.hard, 0), pct(TOY.bigOk.hard, 0)],
      ['all queries', pct(s.smallAcc), pct(s.bigAcc)],
    ], 'invented to show the arithmetic', 2),
  },
  {
    short: 'The threshold', chapter: 'concept', title: 'A threshold buys accuracy with money',
    body: [
      `<p>The score here is a whole number from zero up, and the rule is ${raw(FORMULA.confidence)}. A higher threshold escalates more queries: the bill rises and accuracy rises with it.</p>`,
      `<p>In our toy the score is honest by construction: right answers tend to score high, wrong ones low. At threshold ${TOY.threshold} the cascade escalates ${pct(t7.escRate)} of queries, costs ${pct(t7.relCost)} of the big model alone and is right ${pct(t7.accuracy)} of the time, against ${pct(s.bigAcc)} for the big model alone. Raise it to ${TOY.thresholds[3]} and it reaches ${pct(t9.accuracy)}, but the cost is ${pct(t9.relCost)}: nearly all of the saving is gone.</p>`,
      `<p>Even with an honest score, the cascade here does not beat the big model: the answers it keeps without checking are sometimes wrong. FrugalGPT reports real cases where a cheaper model was right and GPT-4 wrong ("${say('frugalMistake')}"), and an accuracy gain of ${FRUGAL.accuracyUp}% over GPT-4 at the same cost. Our toy draws the two models' mistakes independently, so it cannot show that effect.</p>`,
    ],
    callout: { kind: 'insight', text: 'The threshold is a price: each step up buys accuracy and spends the saving.' },
    changes: [['+', 'accept when the score is high enough'], ['~', 'higher threshold: more escalated, more accurate']], metrics: chips('small, then maybe big', `${pct(t7.relCost, 0)} of all-big`, `${pct(t7.keptWrongShare, 0)} of kept are wrong`),
    scene: () => tableCard('Sweep the threshold (our toy)', [['threshold', 14, 'start'], ['escalated', 200, 'end'], ['cost', 300, 'end'], ['accuracy', 406, 'end']],
      s.sweep.map((r) => [String(r.threshold), pct(r.escRate, 0), pct(r.relCost, 0), pct(r.accuracy)]), 'the saving and the accuracy trade', 2),
  },
  {
    short: 'The score', chapter: 'concept', title: 'Where the score comes from',
    body: [
      `<p>For classifiers the textbook score is the model's own highest probability, and you defer when it is low. This is called Chow's rule. Gupta et al. write that for classification the principles are well studied, "${say('guptaClass')}".</p>`,
      `<p>For text it is less simple. A reply is many tokens, and the probability of the whole reply is a product of one probability per token, so longer replies score lower whatever their quality (our reading). Gupta et al. on this rule: "${say('guptaLength')}" The obvious repair also fails: "${say('guptaOver')}"</p>`,
      `<p>The other route is a separate scorer trained on labeled queries. FrugalGPT does this, and states the catch: "${say('frugalLabels')}" Our reading: whatever the score is, it is a bet that past traffic looks like future traffic.</p>`,
    ],
    callout: { kind: 'warn', text: 'A score built from answer length or training data you no longer match can send the wrong queries up.' },
    changes: [['+', 'a score for every small answer']], metrics: chips('scorer', 'labeled data', 'length bias'),
    scene: () => textCard('Ways to score a small answer', [
      'its own token probabilities',
      'length bias: long replies look unsure',
      'a trained scorer needs labels',
      'labels must match your traffic',
    ], 'every score is a bet'),
  },
  {
    short: 'Confidently wrong', chapter: 'concept', title: 'When the small model is wrong and sure',
    body: [
      `<p>A score is useful only if it is <b>calibrated</b>: Guo et al. define confidence calibration as "${say('guoDef')}". Their finding on image and document classifiers: "${say('guoPoor')}" For language models, Kadavath et al. find that "${say('kadWell')}" They also train models to predict P(IK), the chance that they know the answer: "${say('kadNew')}"</p>`,
      `<p>So whether a small model's confidence can be trusted is something to test, not assume: it depends on the model, on the task format and on whether the task matches the one the score was checked on (our reading). In our toy we keep the threshold at ${TOY.threshold} and turn one knob: the share of wrong small answers that get a score as high as a right one's. At ${pct(d0.confident, 0)} the cascade escalates ${pct(d0.escRate)} and is right ${pct(d0.accuracy)}. At ${pct(d2.confident, 0)} it escalates ${pct(d2.escRate)} and is right ${pct(d2.accuracy)}. At ${pct(d4.confident, 0)} it escalates ${pct(d4.escRate)} and is right ${pct(d4.accuracy)}, and ${pct(d4.keptWrongShare, 0)} of the answers it kept without a second look are wrong.</p>`,
      `<p>The bill and accuracy move in the same direction: escalation falls, so cost falls, and the dashboard looks better while answers get worse. Only labels, a judge or a big-model spot check (lesson 10.3) show it.</p>`,
    ],
    callout: { kind: 'warn', text: 'A confidently wrong score makes the cascade cheaper and worse at the same time.' },
    changes: [['-', 'escalation falls as wrong answers look sure'], ['-', 'accuracy falls with it']], metrics: chips('small only, more often', `${pct(d4.relCost, 0)} of all-big`, `${pct(d4.accuracy, 0)} right`),
    scene: () => tableCard('Same threshold, scores that mislead (our toy)', [['wrong but sure', 14, 'start'], ['escalated', 240, 'end'], ['accuracy', 406, 'end']],
      s.drift.map((r) => [pct(r.confident, 0), pct(r.escRate), pct(r.accuracy)]), 'cost falls, accuracy falls', 4),
  },
  {
    short: 'The router', chapter: 'concept', title: 'The router: no second reply, no view of the answer',
    body: [
      `<p>A router skips the wasted small reply: a query it sends to the big model never runs the small one. In our toy, with a router that flags hard queries ${pct(TOY.routerFlag.hard, 0)} of the time and easy ones ${pct(TOY.routerFlag.easy, 0)} (assumed), ${pct(s.router.rate)} of queries go to the big model, the cost is ${pct(s.router.relCost)} of all-big and accuracy is ${pct(s.router.accuracy)}. The cascade at threshold ${TOY.thresholds[0]} costs ${pct(t3.relCost)} at ${pct(t3.accuracy)}, and at threshold ${TOY.thresholds[1]} costs ${pct(t5.relCost)} at ${pct(t5.accuracy)}. The router lands between them on both measures, so in this toy neither shape wins. What decides it is how well the decision separates hard from easy, which we assumed.</p>`,
      `<p>Now real routers. RouteLLM (GPT-4 as the strong model, Mixtral 8x7B as the weak one) measures the saving of its best routers this way: "${say('routeHow')}" Its saving over always using GPT-4, when the router sends just enough queries to GPT-4 to recover half the quality gap between the weak and the strong model: ${ROUTELLM_T6.map((r) => `${r.name} ${times(r.cpt50, 2)} at ${pct(r.quality, 0)} of GPT-4's quality`).join('; ')}. The router itself is cheap: "${say('routeOverhead')}".</p>`,
      `<p>Routers can fail too. A BERT router trained on the Arena data needed ${ROUTELLM_BERT.cpt50}% of calls to go to GPT-4 to keep half the quality gap, where a random router needed ${ROUTELLM_BERT.randomCpt50}%: its APGR score, the paper's summary measure, is ${ROUTELLM_BERT.worse}% below the random router's. On MMLU: "${say('routeMmlu')}".</p>`,
    ],
    callout: { kind: 'insight', text: 'A router is only as good as the match between its training queries and yours.' },
    changes: [['+', 'one model per query'], ['-', 'no second reply'], ['-', 'no view of the answer']], metrics: chips('one model per query', `${pct(s.router.relCost, 0)} of all-big`, 'other traffic'),
    scene: () => barsCard('Saving over GPT-4, best router (paper)', ROUTELLM_T6.map((r) => ({ label: r.name, v: r.cpt50, text: times(r.cpt50, 2), color: COL.hit })), 'savings shrink on other tasks'),
  },
  {
    short: 'Latency', chapter: 'concept', title: 'The escalated query waits twice',
    body: [
      `<p>The small model's reply finishes before the big model starts, so an escalated query's time is the sum: ${EXPR.reply}. On our floors a ${c.reply}-token reply takes ${fmtS(c.escalatedReply)} that way, against ${fmtS(c.bigReply)} for the big model alone: ${fmtS(c.extra)} more (our arithmetic, decode only, nothing else running).</p>`,
      `<p>So a cascade makes the accepted queries fast and the escalated ones slower than having no cascade at all. Our reading: if your latency target is on the slowest queries, the escalated ones will set it, so time them separately.</p>`,
      `<p>Compare speculative decoding (lesson 5.25), which also lets a small model go first. It can promise the big model's output because the big model checks every guess: "${say('specExact')}". A cascade has no such check; it accepts the small answer on a score alone.</p>`,
    ],
    callout: { kind: 'tip', text: 'Report cascade latency for accepted and escalated queries separately.' },
    changes: [['+', 'small reply before the big one'], ['-', 'escalated queries get slower']], metrics: chips('small, then big', `${fmtS(c.escalatedReply)} when escalated`, 'latency tail'),
    scene: () => tableCard('One escalated reply (our arithmetic)', COLS2, [
      ['big alone', fmtS(c.bigReply)],
      ['small, then big', fmtS(c.escalatedReply)],
      ['extra wait', fmtS(c.extra)],
    ], 'the price of asking first', 1),
  },
  {
    short: 'What to measure', chapter: 'result', title: 'Measure the saving and the damage',
    body: [
      `<p>A cascade report with only the bill is half a report. Keep a labeled sample of real queries and for each threshold record the escalated share, the cost, the accuracy and the share of kept answers that are wrong. Then spot-check a few kept answers every day against the big model or a judge (lesson 10.3), and read a falling escalation rate as a question, not as good news.</p>`,
      `<p>What the literature backs: cascades and routers cut cost in the authors' own tests (FrugalGPT: "${say('frugalAbs')}"; RouteLLM: "${say('routeAbs')}"). What it does not back: the saving of your pair on your traffic. That needs your labels.</p>`,
      `<p>A threshold tuned last month is a guess about this month. Watching for drift, and changing a live model safely, is the next lesson (10.12).</p>`,
    ],
    callout: { kind: 'tip', text: 'Track escalated share, cost, accuracy on a labeled sample, and a spot check of kept answers.' },
    changes: [['+', 'a labeled sample'], ['+', 'a daily spot check of kept answers']], metrics: chips('small, then maybe big', 'bill and sample', 'a score that drifts'),
    scene: () => textCard('Report these together', [
      'share escalated',
      'cost against all-big',
      'accuracy on a labeled sample',
      'spot check of kept answers',
    ], 'the saving and the damage'),
  },
];

export const lesson = {
  id: 't10-cheap-model-first', number: '10.11', track: 'Track 10: ML engineering in production', section: 'Lessons',
  title: 'Cheap model first',
  summary: `How much a router or a cascade saves when the small model goes first, what the saving depends on, and what breaks when the small model is wrong and sure of itself. Running example: ${SMALL} in front of ${BIG} on one H100.`,
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '10.12 Monitoring and rollout', nextHref: '#/10.12/1',
  metrics: [{ key: 'runs', label: 'Runs' }, { key: 'cost', label: 'Costs' }, { key: 'risk', label: 'Risk' }],
  legend: [],
  goals: [
    { text: 'What a router and a cascade are', step: 2 },
    { text: 'The break-even share of escalated queries', step: 3 },
    { text: 'What a threshold trades', step: 5 },
    { text: 'How a confidently wrong score hides in the bill', step: 7 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t10-cheap-model-first.py', import.meta.url), 'The break-even share, the threshold sweep, the confidently-wrong sweep and the router, all in our toy. Change a probability, the threshold or the number of queries and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t10-cheap-model-first/math.js'),
  },
};
