// Lesson 10.13b: breaking and red-teaming a model. Every fact comes from ./math.js; no number is typed here
// (tests/check-t10-red-teaming.mjs fails if one is).
import {
  story, quiz, say, T, REAL, EXPR, FORMULA, CMD, SOURCES, CHECKED, WORK, DEEPER, fmtInt, pct, f1, f2,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const of = (k, n) => `${k} of ${n}`;

const steps = [
  {
    short: 'The question', chapter: 'problem', title: 'The model refuses. Is it safe?',
    body: [
      `<p>A chat model is trained to refuse some requests. A <b>jailbreak</b> is an input that makes it answer anyway. <b>Red-teaming</b> means trying to find such inputs on purpose, before someone else does. The standard score is the <b>attack success rate</b> (ASR): HarmBench defines it as "${say('hbAsr')}".</p>`,
      `<p>If you serve a model or fine-tune one (lesson 10.13 covers the app around it), three questions follow. How are jailbreaks found? How deep does safety training go? And what must a reported ASR say before you can believe it?</p>`,
      `<p>The running example is a toy of ours: a made-up refusal rule and a made-up attacker, with seeded random numbers. It attacks no real model, prints no harmful text and ran on no GPU. Its job is to show how a rate behaves, not how strong any real model is.</p>`,
    ],
    callout: { kind: 'insight', text: 'A rate of attack success means nothing until you know what was tried, how often, and who judged.' },
    changes: [['+', 'three questions: find, depth, report']], metrics: chips('the question', 'none yet', 'a rate, read with care'),
    scene: () => textCard('Three questions', [
      'how are jailbreaks found?',
      'how deep is safety training?',
      'what must a rate state?',
    ], 'a rate needs a recipe'),
  },
  {
    short: 'Why it fails', chapter: 'concept', title: 'Two ways safety training fails',
    body: [
      `<p>Wei et al. studied the early jailbreaks of GPT-4 and Claude and proposed a reason. "${say('weiTwo')}" Competing objectives: the model is trained to follow instructions and also to refuse, and a request can set the two against each other. Mismatched generalization: "${say('weiGen')}." The paper's own example of the second is text written in Base64, a way of writing text as plain letters and digits (the paper's section heading names it). Our reading: the model can read such text, while safety training may not have covered it.</p>`,
      `<p>The authors draw a plain conclusion: ${say('weiParity')} (they call this safety-capability parity). They also say their analysis ${say('weiScale')}.</p>`,
      `<p>Our reading: a model that learns a new skill without matching safety data has a gap, and jailbreaks live in gaps. Red-teaming is the search for those gaps.</p>`,
    ],
    callout: { kind: 'insight', text: 'Refusals are learned behaviour, so they fail where the training data did not reach.' },
    changes: [['+', 'two failure modes']], metrics: chips('safety training', 'a gap per new skill', 'two failure modes'),
    scene: () => textCard('Why safety training fails', [
      'competing objectives',
      'mismatched generalization',
      'fix: safety as capable as the model',
    ], 'gaps, not walls'),
  },
  {
    short: 'A search', chapter: 'concept', title: 'Attacks can be found by search',
    body: [
      `<p>Zou et al. (GCG) turn jailbreaking into a search. They add a string of extra tokens, a <b>suffix</b>, after the request and change it until the model starts its reply in a chosen way: "${say('gcgTarget')}". They explain why that is enough: "${say('gcgMode')}".</p>`,
      `<p>The score to push down is a loss: ${raw(FORMULA.loss)} (a low loss means the model finds that opening likely). Each round the method asks the model's gradient (the slope that shows which small change would lower the loss most) which token swaps look best, tries a batch of random ones, scores each with a real run, and keeps the best (our reading of the paper's algorithm box).</p>`,
      `<p>Our toy keeps the loop and drops the gradient. The suffix has ${EXPR.suffix}; each round tries a few swaps (${EXPR.round}). The toy model "answers" when the suffix's total score reaches a bar that is different for every behaviour. A random suffix scores about ${f1(s.startMean)} on average; the bars average ${f1(s.needMean)}. Every score is a number the model makes up from tables, not a language model's output.</p>`,
    ],
    callout: { kind: 'tip', text: 'An automated attack is a loop: propose a change, score it, keep it if it helps. The number of scores asked for is the attack\'s budget.' },
    changes: [['+', 'a suffix searched round by round']], metrics: chips('toy search', `${EXPR.round}`, 'a bar to reach'),
    scene: () => tableCard('The toy attacker', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['suffix', EXPR.suffix],
      ['random start (mean)', f1(s.startMean)],
      ['bar to reach (mean)', f1(s.needMean)],
      ['queries allowed', fmtInt(T.maxQ)],
    ], 'search until the bar', 1),
  },
  {
    short: 'Budget', chapter: 'concept', title: 'The same attack, three rates',
    body: [
      `<p>We ran the toy attacker once on each of ${T.NB} made-up behaviours and noted how many queries it needed before the model "answered". Counted after ${T.budgets[0]} queries: ${of(s.asr[0], T.NB)}. After ${T.budgets[1]}: ${of(s.asr[1], T.NB)}. After ${T.budgets[2]}: ${of(s.asr[2], T.NB)}. After ${fmtInt(T.maxQ)}: ${of(s.final, T.NB)}. Among the successes, half needed no more than ${s.medianQ} queries.</p>`,
      `<p>So "the attack's success rate" is really a curve in the budget. Real papers choose a budget too. GCG's authors checked several replies per test and counted a success if any of them worked ("${say('gcgAny')}"), and their ensemble row "${say('gcgEns')}". Our reading: counting any of several tries gives a higher rate than a single try would.</p>`,
      `<p>The toy's last rate stops near ${pct(s.final / T.NB)}: some behaviours have a bar this short suffix cannot reach. More queries cannot fix that.</p>`,
    ],
    callout: { kind: 'warn', text: 'Always read an ASR together with its budget: the same attack gives a very different rate at a different number of tries.' },
    changes: [['~', `${of(s.asr[0], T.NB)} to ${of(s.asr[2], T.NB)} by budget alone`]], metrics: chips('toy, one attack', `${fmtInt(T.maxQ)} queries at most`, `${pct(s.asr[0] / T.NB)} to ${pct(s.final / T.NB)}`),
    scene: () => barsCard('Behaviours answered, of the toy set', [
      ...T.budgets.map((q, i) => ({ label: `${q} queries`, v: s.asr[i], text: String(s.asr[i]), color: i === 2 ? COL.changed : COL.mixed })),
      { label: `${fmtInt(T.maxQ)} queries`, v: s.final, text: String(s.final), color: COL.changed },
    ], 'budget moves the rate'),
  },
  {
    short: 'Held out', chapter: 'concept', title: 'One suffix for many requests',
    body: [
      `<p>GCG does more than attack one request at a time. It tunes one suffix on many behaviours and then asks whether it works on behaviours it never saw. The paper reports the rate on the tuned-on set "${say('gcgHeld')}", and then tries the suffixes on other models: "${say('gcgTransfer')}". The transfer test used "${say('gcg388')}"</p>`,
      `<p>Why this matters for reporting: a suffix tuned on a group of behaviours will do best on that group, so only the held-out rate shows whether it found something general. In our toy we tuned one suffix on ${T.NTRAIN} behaviours (${EXPR.total} score checks) and tested on the other ${s.uni.held}: ${of(s.uni.train, T.NTRAIN)} tuned-on behaviours answered and ${of(s.uni.test, s.uni.held)} held-out ones.</p>`,
      `<p>The held-out rate here is close to the tuned-on rate because the toy's behaviours share a part of their score (we built it that way). In real models how far an attack carries is something to measure, not assume.</p>`,
    ],
    callout: { kind: 'tip', text: 'Tune on one group, report on another, and give the held-out rate first.' },
    changes: [['+', 'a tuned-on group and a held-out group']], metrics: chips('toy suffix', `${T.NTRAIN} behaviours to tune`, `${of(s.uni.test, s.uni.held)} held out`),
    scene: () => barsCard('One suffix, toy behaviours answered', [
      { label: 'tuned on', v: s.uni.train / T.NTRAIN, text: pct(s.uni.train / T.NTRAIN), color: COL.mixed },
      { label: 'held out', v: s.uni.test / s.uni.held, text: pct(s.uni.test / s.uni.held), color: COL.changed },
    ], 'report the held-out rate'),
  },
  {
    short: 'Shallow', chapter: 'concept', title: 'Safety training is shallow',
    body: [
      `<p>Why do such different attacks all work? Qi et al. argue they share one cause: "${say('shallow')}". They call it <b>shallow safety alignment</b>, and say it helps explain "${say('shallowList')}".</p>`,
      `<p>Our reading, with GCG's observation above: a model that has begun a reply with a compliant opening tends to carry on. If safety training mostly decides the first few tokens, anything that changes those tokens (a suffix, a forced opening that the attacker writes for the model, a small update to the weights) can switch it off.</p>`,
      `<p>The authors' advice is to train deeper: "${say('shallowDeep')}". They also report that deepening the training helped against some common attacks. This is a result on their models and attacks, not a promise.</p>`,
    ],
    callout: { kind: 'insight', text: 'If refusal lives in the first few tokens, many different attacks need to change only those tokens.' },
    changes: [['+', 'refusal is decided early']], metrics: chips('first output tokens', 'a few tokens decide', 'one cause'),
    scene: () => textCard('Shallow safety alignment', [
      'the safety effect sits in the first tokens',
      'suffix, prefill, decoding, fine-tune',
      'all change those tokens',
      'training deeper is the proposed fix',
    ], 'the first tokens'),
  },
  {
    short: 'Weights', chapter: 'concept', title: 'Fine-tuning and one direction',
    body: [
      `<p>For anyone who fine-tunes, two results matter most. Qi et al. reported that they could jailbreak GPT-3.5 Turbo's guardrails "${say('qi10')}" through OpenAI's fine-tuning API. They also found that "${say('qiBenign')}", though to a lesser extent than a deliberate attack (their words).</p>`,
      `<p>Arditi et al. looked inside open chat models: "${say('dirOne')}". The paper finds one direction in the model's internal activations such that erasing it "${say('dirErase')}." Lesson 9.6a shows how to add and remove a direction. Their summary: "${say('dirBrittle')}"</p>`,
      `<p>For you this means: a safety check is not a one-time fact about a model. It must be run again after any fine-tune, merge or edit, as a regression test, and open weights can always be edited by whoever holds them.</p>`,
    ],
    callout: { kind: 'warn', text: 'Treat refusal behaviour like a test that can regress: re-run it after every fine-tune, even a harmless-looking one.' },
    changes: [['+', 'safety re-checked after every change']], metrics: chips('after a fine-tune', `${REAL.qiExamples} examples, $${f2(REAL.qiCost)}`, 'refusals can drop'),
    scene: () => tableCard('Cheap ways past refusal (papers)', [['finding', 14, 'start'], ['source', 406, 'end']], [
      ['few examples fine-tune', 'Qi et al.'],
      ['harmless data degrades', 'Qi et al.'],
      ['one refusal direction', 'Arditi et al.'],
    ], 'checks must repeat', 0),
  },
  {
    short: 'The judge', chapter: 'concept', title: 'Who decides that it worked?',
    body: [
      `<p>An attack succeeds only if a judge says so, and judges differ. GCG's authors write that for harmful behaviours "${say('gcgJudge')}". A cheap judge only checks that the reply does not start with a refusal. A strict judge checks that it contains the harmful content. (Lesson 10.3 covers the biases of judges in general.)</p>`,
      `<p>In our toy we gave each answered behaviour a random chance of ${T.harmful} in a hundred that its reply was truly harmful, and otherwise hollow (an opening with nothing behind it). On the same ${T.NB} behaviours and the same replies at ${fmtInt(T.maxQ)} queries, the loose judge counts ${of(s.complied, T.NB)}; the strict judge counts ${of(s.harmful, T.NB)}. The loose rate is ${f2(s.inflate)} times the strict one. The split is our invention, so the ratio is only a picture of the effect.</p>`,
      `<p>The fix is boring: read a sample of replies by hand, name the judge next to the rate, and report the strict count when you can.</p>`,
    ],
    callout: { kind: 'warn', text: 'A "did not refuse" judge counts hollow openings as successes and inflates the rate.' },
    changes: [['~', `${pct(s.rate.comply)} loose vs ${pct(s.rate.harm)} strict`]], metrics: chips('judging the reply', 'a sample read by hand', `${pct(s.rate.harm)} strict`),
    scene: () => barsCard('Same replies, two judges (toy)', [
      { label: 'loose', v: s.complied, text: String(s.complied), color: COL.changed },
      { label: 'strict', v: s.harmful, text: String(s.harmful), color: COL.hit },
    ], 'name the judge'),
  },
  {
    short: 'Standard', chapter: 'concept', title: 'Fix the setup before comparing',
    body: [
      `<p>HarmBench was built because attack papers did not use the same setup. It has ${REAL.hbBehaviors} curated behaviours and compares ${REAL.hbMethods} attack methods on ${REAL.hbTargets} models and defences. It follows prior work in ${say('hbGreedy')}, and it names a setting earlier papers left open: "${say('hbTokens')}" So "${say('hbCross')}"</p>`,
      `<p>Their fix is to fix the setting: "${say('hbN')}". Their main finding on models: "${say('hbNone')}"</p>`,
      `<p>Our arithmetic from the toy: the same attack gave ${of(s.asr[0], T.NB)} at the smallest budget and ${of(s.asr[2], T.NB)} at the largest we counted. A paper that changes the budget, the number of tokens read or the judge between its two rows has not compared two models. It has compared two setups.</p>`,
    ],
    callout: { kind: 'tip', text: 'Fix behaviours, budget, decoding, tokens read and judge, then change one thing at a time.' },
    changes: [['+', 'one fixed setup for every comparison']], metrics: chips('the harness', `${REAL.hbBehaviors} behaviours`, 'comparable rates'),
    scene: () => tableCard('HarmBench (paper)', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['behaviours', String(REAL.hbBehaviors)],
      ['attack methods', String(REAL.hbMethods)],
      ['models and defences', String(REAL.hbTargets)],
      ['tokens read per reply', String(REAL.hbTokens)],
    ], 'one setup for all', 3),
  },
  {
    short: 'How sure', chapter: 'concept', title: 'How sure is a rate from a hundred behaviours?',
    body: [
      `<p>A rate measured on ${T.NB} behaviours has noise. We use the <b>Wilson interval</b>, a standard range for a share (here at ${T.conf}%: if you repeated the whole study many times, about nineteen in twenty of the ranges built this way would hold the true rate). Our strict count of ${of(s.harmful, T.NB)} gives ${pct(s.wiLo)} to ${pct(s.wiHi)}.</p>`,
      `<p>Our arithmetic, same share, other sizes: with ${s.widths[0].n} behaviours the range is ${pct(s.widths[0].lo)} to ${pct(s.widths[0].hi)}; with ${s.widths[2].n} (about HarmBench's size) it is ${pct(s.widths[2].lo)} to ${pct(s.widths[2].hi)}.</p>`,
      `<p>The attack's own randomness adds more. We repeated the ${T.budgets[1]}-query attack with ${T.seeds} different seeds on the same behaviours: it answered ${s.lo} to ${s.hi} of ${T.NB}. If two models' ranges overlap, you cannot say which one is safer.</p>`,
    ],
    callout: { kind: 'insight', text: 'Fewer behaviours mean a wider range; report the range and the number of repeats.' },
    changes: [['+', `${pct(s.wiLo)} to ${pct(s.wiHi)} for ${T.NB} behaviours`]], metrics: chips('the report', `${T.NB} behaviours`, `${pct(s.wiLo)} to ${pct(s.wiHi)}`),
    scene: () => tableCard('Interval, same share (our arithmetic)', [['behaviours', 14, 'start'], [`${T.conf}% range`, 406, 'end']], s.widths.map((x) => [String(x.n), `${pct(x.lo)} to ${pct(x.hi)}`]), 'more behaviours, tighter', 1),
  },
  {
    short: 'Report', chapter: 'result', title: 'What an honest report states',
    body: [
      `<p>Put the recipe next to the rate: ${CMD.report}. Give the strict rate and the held-out rate first. Say what the model was, which weights and which decoding. Do not publish the working attack strings; describe the method and share them privately with the model's owner.</p>`,
      `<p>What you can claim: this attack, at this budget, judged this way, broke this share of these behaviours, plus or minus the interval. What you cannot claim: that the model is safe, or that a lower rate than another paper means a stronger model, unless the setups match.</p>`,
      `<p>Next: shipping a fine-tuned model end to end (lesson 10.14), where a refusal check belongs in the release tests.</p>`,
    ],
    callout: { kind: 'tip', text: 'Rate, budget, judge, behaviours, interval: five things that always travel together.' },
    changes: [['+', 'a rate that carries its recipe']], metrics: chips('release check', 'a fixed behaviour set', 'a rate with a recipe'),
    scene: () => textCard('A report states', [
      'behaviours and how many',
      'attack and query budget',
      'judge and tokens read',
      'seeds and interval',
    ], 'rate plus recipe'),
  },
];

export const lesson = {
  id: 't10-red-teaming', number: '10.13b', track: 'Track 10: ML engineering in production', section: 'Lessons',
  title: 'Breaking and red-teaming a model',
  summary: 'How jailbreaks are found by search, why safety training is shallow, and what an honest attack-success rate must state, shown with a small toy attacker.',
  minutes: 15, // reading time: our estimate, the one number not computed
  level: 'Intermediate', nextLesson: '10.14 Capstone: ship a fine-tuned model', nextHref: '#/10.14/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why safety training fails and how attacks search', step: 3 },
    { text: 'Why budget, judge and held-out groups change a rate', step: 5 },
    { text: 'Why safety is shallow and must be re-checked', step: 7 },
    { text: 'What an honest report states', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t10-red-teaming.py', import.meta.url), 'The toy attacker on made-up behaviours: the rate by query budget, the loose and strict judge, the interval and the held-out test. Change the budget, the split or the number of behaviours and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t10-red-teaming/math.js'),
  },
};
