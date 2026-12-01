// Lesson 2.21: is the benchmark score real? Every fact comes from ./math.js; no number is typed here
// (tests/check-t2-benchmark-score-real.mjs fails if one is).
import {
  story, quiz, say, DEMO, GPT3, LLAMA3, REPHRASED, SOURCES, CHECKED, WORK, DEEPER, fmtInt, pct, f1,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const nlabel = (n) => `n = ${n}`;

const steps = [
  {
    short: 'The score', chapter: 'problem', title: 'A high score may mean a seen test',
    body: [
      `<p>A <b>benchmark</b> is a fixed list of test questions with known answers. People compare models by their scores on it. A score means something only if the model did not meet the questions, or their answers, while it trained.</p>`,
      `<p>That is hard to promise. The GPT-3 authors wrote: "${say('gptWeb')}" A test question that is also in the training text is <b>leaked</b> (the papers say <i>contaminated</i>).</p>`,
      `<p>The question of this lesson: how do you find leaked questions? We first build a small world where we know the truth and try detectors in it. Then we read what the GPT-3 and Llama 3 papers report, and what they say they cannot see.</p>`,
    ],
    callout: { kind: 'insight', text: 'A score means little if the model has already seen the test.' },
    changes: [['+', 'a question to ask of every score']], metrics: chips('training text', 'a search of all text', 'a score you can trust'),
    scene: () => barsCard('Llama 3 8B: estimated gain (paper)', [
      { label: 'BIG-Bench', v: LLAMA3.rows[0].gain[0], text: f1(LLAMA3.rows[0].gain[0]), color: COL.changed },
      { label: 'HellaSwag', v: LLAMA3.rows[1].gain[0], text: f1(LLAMA3.rows[1].gain[0]), color: COL.changed },
      { label: 'PiQA', v: LLAMA3.rows[2].gain[0], text: f1(LLAMA3.rows[2].gain[0]), color: COL.mixed },
      { label: 'Natural Q.', v: LLAMA3.rows[3].gain[0], text: f1(LLAMA3.rows[3].gain[0]), color: COL.hit },
    ], 'some tests were seen'),
  },
  {
    short: 'Ways to leak', chapter: 'concept', title: 'Four ways a test question gets into training',
    body: [
      `<p>A test question can reach the training text in different shapes. An <b>exact copy</b>: the same words in the same order. A <b>light edit</b>: a few words changed, or spacing or punctuation. A <b>heavy edit</b>: many words changed. A <b>rewrite or translation</b>: the same meaning in new words or another language.</p>`,
      `<p>The rephrased-samples paper says this about the last kind: "${say('rephBypass')}". So the shape matters: a detector that looks for copied words sees the first two kinds best.</p>`,
      `<p>Our toy has the first three kinds. The fourth needs meaning, not words, so we leave it to the paper (see "A rewritten question slips through").</p>`,
    ],
    callout: { kind: 'insight', text: 'The more a copy is changed, the harder it is to find by its words.' },
    changes: [['+', 'four shapes of leak']], metrics: chips('training text', 'copy, edit, rewrite', 'harder to find'),
    scene: () => textCard('Four kinds of leaked question', [
      'exact copy',
      'a few words changed',
      'many words changed',
      'rewritten or translated',
    ], 'copy to rewrite'),
  },
  {
    short: 'Our toy', chapter: 'concept', title: 'A small world where we know the truth',
    body: [
      `<p>Real leaks are unknown, so we cannot grade a detector on them. In a toy we can. Words are made-up ids, drawn at random with a seeded generator (Park-Miller, the same in the Python cell). There is no real model and no real benchmark here.</p>`,
      `<p>The training text has ${fmtInt(DEMO.docs)} documents of ${DEMO.docLen} words (${fmtInt(s.words)} words). The test has ${DEMO.questions} questions of ${DEMO.qLen} words. We plant ${s.leaked} of the questions into documents: ${s.sizes.exact} exact copies, ${s.sizes.light} with one word in every ${DEMO.lightEvery} changed, ${s.sizes.heavy} with one word in every ${DEMO.heavyEvery} changed. The other ${s.clean} are never planted.</p>`,
      `<p>Of those ${s.clean}, ${s.sizes.stem} start with the same ${DEMO.stemLen}-word opening, like many real questions that begin "which of the following". That opening is also written into ${DEMO.stemDocs} documents; after some overwrites ${s.stemDocs} documents hold it. The ${s.sizes.plain} others share nothing but chance.</p>`,
      `<p>Last, a toy "model": it answers every planted question right (it has memorised them) and guesses ${DEMO.pCorrect}% of the others right. It is a device for the maths, not a claim about real models.</p>`,
    ],
    callout: { kind: 'tip', text: 'A toy with a known answer shows what a detector can and cannot do.' },
    changes: [['+', `${s.leaked} planted, ${s.clean} clean`]], metrics: chips('our toy', `${fmtInt(s.words)} words of text`, 'a known truth'),
    scene: () => tableCard('Our toy world', [['item', 14, 'start'], ['count', 406, 'end']], [
      ['documents', fmtInt(DEMO.docs)],
      ['test questions', String(DEMO.questions)],
      ['planted in text', String(s.leaked)],
      ['with a stock opening', String(s.sizes.stem)],
    ], 'we know the truth', 2),
  },
  {
    short: 'The n-gram check', chapter: 'concept', title: 'Look for the same run of words',
    body: [
      `<p>An <b>n-gram</b> is a run of n words in a row. GPT-3's authors: "${say('gptGram')}" The check has three parts. Cut every training document into all its n-grams and keep them in an index (a lookup table). Cut each test question into its n-grams. Flag the question if any one of them is in the index.</p>`,
      `<p>GPT-3 called an example "dirty" using this rule: "${say('gptDirty')}". Llama 3's report says "${say('l3Gram')}", counting tokens (pieces of text, lesson 2.2) instead of words: a question counts as contaminated if a chosen ratio "${say('l3Rule')}"</p>`,
      `<p>In our toy at n = ${s.light.n}, the index holds ${fmtInt(s.light.positions)} n-gram positions, ${fmtInt(s.light.distinct)} of them different (our arithmetic). At web scale the index is far larger than a table in memory; we do not cover how it is built.</p>`,
    ],
    callout: { kind: 'tip', text: 'A question is flagged when any run of n of its words is also in the training text.' },
    changes: [['+', 'an index of every n-gram']], metrics: chips('index, then lookup', `${fmtInt(s.light.positions)} n-grams`, 'a flag per question'),
    scene: () => textCard('The n-gram check', [
      'cut training text into n-grams',
      'cut each question into n-grams',
      'is any of them in the index?',
      'if yes, flag the question',
    ], 'same words, flagged'),
  },
  {
    short: 'Choosing n', chapter: 'concept', title: 'Small n catches more and cries wolf',
    body: [
      `<p>We ran the check at four values of n. The table counts, for each group of ${s.sizes.exact} planted questions, how many were flagged, and how many of the ${s.clean} clean questions were flagged by mistake (a <b>false alarm</b>).</p>`,
      `<p>Exact copies are found at every n. Edits are found only while n is no longer than the longest run of words the edit left whole: ${s.maxRun.light} words for one change in every ${DEMO.lightEvery}, ${s.maxRun.heavy} for one in every ${DEMO.heavyEvery} (our arithmetic). That is why n = ${s.light.n} finds the light edits and n = ${s.mid.n} does not. Only n = ${s.low.n} finds the heavy edits, and it flags ${s.low.falseRaw} of ${s.clean} clean questions, because pairs of words repeat by chance.</p>`,
      `<p>Real reports pick n with care. The GPT-3 analysis: "${say('gptMin')}" Its filtering used ${GPT3.n}-word runs.</p>`,
    ],
    callout: { kind: 'warn', text: 'The right n sits between "too short, chance matches" and "too long, edits escape".' },
    changes: [['~', 'a trade between misses and false alarms']], metrics: chips('choice of n', `${nlabel(s.low.n)} flags ${s.low.falseRaw} clean`, `${nlabel(s.mid.n)} misses edits`),
    scene: () => tableCard('Flagged by n (our toy)', [['n', 14, 'start'], ['exact', 150, 'end'], ['light', 230, 'end'], ['heavy', 310, 'end'], ['clean', 406, 'end']],
      s.rows.map((r) => [nlabel(r.n), String(r.exact), String(r.light), String(r.heavy), String(r.falseRaw)]), 'misses against false alarms', 1),
  },
  {
    short: 'Stock phrases', chapter: 'concept', title: 'Common openings and the document cap',
    body: [
      `<p>Many real questions share a stock opening, and many real documents quote it. In our toy, ${s.sizes.stem} clean questions begin with the same ${DEMO.stemLen}-word opening, and at n = ${s.light.n} the check flags all ${s.light.stem} of them (${s.light.falseRaw} false alarms in all). The rephrased-samples paper met the same trouble: "${say('rephFalse')}"</p>`,
      `<p>GPT-3's fix was a cap on how common a run may be: "${say('gptCap')}". We tried the rule with the cap at ${DEMO.cap} documents: at n = ${s.light.n} the false alarms fell from ${s.light.falseRaw} to ${s.light.falseCap}, and the planted copies stayed flagged. The ${s.light.falseCap} that remain need a look by eye. At n = ${s.low.n} the cap barely helps (${s.low.falseRaw} to ${s.low.falseCap}), because chance matches sit in only a few documents, so the cap does not drop them.</p>`,
    ],
    callout: { kind: 'warn', text: 'A flag is a lead, not a verdict: read flagged questions before you drop or trust them.' },
    changes: [['-', `${s.light.falseRaw} → ${s.light.falseCap} false alarms with the cap`]], metrics: chips('cap on documents', `${nlabel(s.light.n)}, cap ${DEMO.cap}`, `${s.light.falseRaw} → ${s.light.falseCap} false alarms`),
    scene: () => barsCard(`False alarms at ${nlabel(s.light.n)} (toy)`, [
      { label: 'no cap', v: s.light.falseRaw, text: String(s.light.falseRaw), color: COL.changed },
      { label: 'with cap', v: s.light.falseCap, text: String(s.light.falseCap), color: COL.hit },
    ], 'ignore stock phrases'),
  },
  {
    short: 'Rewrites', chapter: 'concept', title: 'A rewritten question slips through',
    body: [
      `<p>In our toy, the heavy edits are missed at n = ${s.light.n} and above: ${s.light.heavy} of ${s.sizes.heavy} found. Real rewrites are changed far more than a toy edit.</p>`,
      `<p>The rephrased-samples paper tested this on MMLU, a knowledge benchmark. Its finding on a rephrased test set: "${say('rephMmlu')}" Its result for the n-gram check: "${say('rephUndetected')}" Embedding checks (comparing the meaning of texts as numbers) did better but not cleanly: "${say('rephOthers')}"</p>`,
      `<p>Its answer is an LLM-based detector, whose code is public (see "Go deeper"). We have not read its method in detail, so we do not describe it. Our reading of its detector table: a copy test and a meaning test make different mistakes, so reports are strongest when they use both.</p>`,
    ],
    callout: { kind: 'warn', text: 'An n-gram check finds copies. Training on rewrites can raise a score and still pass it.' },
    changes: [['~', 'no flag does not mean no leak']], metrics: chips('rewrites', `${s.light.heavy} of ${s.sizes.heavy} found`, `${REPHRASED.mmlu} on MMLU`),
    scene: () => textCard('What an n-gram check sees', [
      'exact copy: found',
      'few words changed: found if n is small',
      'many words changed: missed',
      'rewrite or translation: missed',
    ], 'copies, not meaning'),
  },
  {
    short: 'Clean part', chapter: 'concept', title: 'Score the clean part and compare',
    body: [
      `<p>Even a detector with misses is useful if you score the model twice: on all questions, and on the questions with no flag. The GPT-3 authors: "${say('gptClean')}" The Llama 3 report, following earlier work, calls the difference the estimated performance gain.</p>`,
      `<p>In our toy the model scores ${pct(s.whole, 1)} on all ${DEMO.questions} questions and ${pct(s.cleanTrue, 1)} on the ${s.clean} never planted: a true gain of ${f1(s.trueGain)} points. Each detector sees only part of it: ${s.gains.map((g) => `${nlabel(g.n)} gives ${f1(g.gain)}`).join(', ')} (our arithmetic; the cap rule is on).</p>`,
      `<p>The long runs removed only the exact copies, so the "clean" part they leave still holds the edited ones, and the estimate stays a fraction of the truth. Our reading: an estimate from a weak detector understates the leak. The short run does best here, but at the price of ${s.low.falseCap} clean questions dropped.</p>`,
    ],
    callout: { kind: 'insight', text: 'A small gap means little leaked that the detector can see, not that nothing leaked.' },
    changes: [['+', 'score all, score the rest, compare']], metrics: chips('the score, twice', `true gain ${f1(s.trueGain)}`, `estimated ${f1(gainAtMid())} at ${nlabel(s.mid.n)}`),
    scene: () => barsCard('Gain in points (our toy)', [
      { label: 'true', v: s.trueGain, text: f1(s.trueGain), color: COL.changed },
      ...s.gains.slice(0, 3).map((g) => ({ label: nlabel(g.n), v: g.gain, text: f1(g.gain), color: COL.mixed })),
    ], 'estimates fall short'),
  },
  {
    short: 'In the papers', chapter: 'concept', title: 'What GPT-3 and Llama 3 reported',
    body: [
      `<p>GPT-3's team searched for overlaps and tried to remove them, but: "${say('gptBug')}" and "${say('gptRetrain')}" So they scored the model on clean versions of each benchmark and compared. They also wrote that "${say('gptNew')}"</p>`,
      `<p>Llama 3's report (their pre-training text, an ${LLAMA3.n}-gram check, a threshold chosen per test set for the largest estimated gain) lists, per test set, the share flagged and the estimated gain for the 8B model. The rows we saved: HellaSwag ${s.hs.contam}% flagged, gain ${f1(s.hs.gain[0])}; BIG-Bench Hard ${s.bbh.contam}%, ${f1(s.bbh.gain[0])}; Natural Questions ${s.nq.contam}%, ${f1(s.nq.gain[0])}. The authors: "${say('l3NqText')}" So a large flagged share does not always mean a large gain.</p>`,
      `<p>They also say the method has limits: "${say('l3Open')}" For MMLU and others: "${say('l3Mmlu')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'Read both columns: how much was flagged, and how much the score moved.' },
    changes: [['+', 'two numbers per test set']], metrics: chips('Llama 3 report', `${LLAMA3.n}-gram check`, `HellaSwag gain ${f1(s.hs.gain[0])}`),
    scene: () => tableCard('Llama 3 8B (paper)', [['test set', 14, 'start'], ['flagged', 300, 'end'], ['est. gain', 406, 'end']],
      LLAMA3.rows.map((r) => [r.name, `${r.contam}%`, f1(r.gain[0])]), 'flagged is not gained', 3),
  },
  {
    short: 'Your move', chapter: 'concept', title: 'What a builder or a reader can do',
    body: [
      `<p><b>If you build a training set:</b> index it against every test set you will use, before you train. Keep a document count per run and cap it. Log what you drop. Remember GPT-3's lesson: a clean-up with a bug cannot be undone after training.</p>`,
      `<p><b>If you read a score:</b> look for the method (which n, words or tokens, which cap), the share flagged, and the score on the clean part. A report that gives only the first is missing the most useful number.</p>`,
      `<p><b>If you cannot see the training text,</b> which is most of the time, you cannot run any of this. Then the strongest check is a test the model could not have seen. The rephrased-samples authors: "${say('rephFresh')}" That is the next lesson's subject (lesson 2.22).</p>`,
    ],
    callout: { kind: 'tip', text: 'Check before you train, report both scores, and keep some questions unpublished.' },
    changes: [['+', 'check, report, keep a fresh test']], metrics: chips('before training', 'one index, one cap', 'both scores reported'),
    scene: () => textCard('What to do', [
      'build: index against every test set',
      'read: method, share flagged, clean score',
      'no data access: use fresh questions',
      'always: read flagged ones by eye',
    ], 'check, report, refresh'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What to remember',
    body: [
      `<p>A leaked question can lift a score without any skill behind it. The standard check is an n-gram overlap between the test and the training text. It finds copies, grows false alarms as n shrinks, and misses rewrites.</p>`,
      `<p>Our toy showed all three, with the cap rule easing the stock-opening alarms. Scoring the clean part gave a gain of ${f1(gainAtMid())} points at ${nlabel(s.mid.n)} against a true ${f1(s.trueGain)}: a detector's estimate can understate a leak. These are toy numbers; no real model or benchmark was run.</p>`,
      `<p>Next: choosing evals you can trust (lesson 2.22).</p>`,
    ],
    callout: { kind: 'tip', text: 'Ask for the method, the share flagged and the clean score. Add fresh questions you wrote yourself.' },
    changes: [['+', 'copies found, rewrites missed']], metrics: chips('all', 'index, cap, compare', 'a lead, not a verdict'),
    scene: () => textCard('Is the score real?', [
      'index: n-grams of the training text',
      'flag: runs shared with test questions',
      'cap: ignore stock phrases',
      'compare: all questions against the rest',
    ], 'a lead, not a verdict'),
  },
];

function gainAtMid() { return s.gains.find((g) => g.n === s.mid.n).gain; }

export const lesson = {
  id: 't2-benchmark-score-real', number: '2.21', track: 'Track 2: Transformers and LLMs', section: 'Lessons',
  title: 'Is the benchmark score real?',
  summary: `How to find test questions that leaked into training text: n-gram checks, their false alarms and misses, and what the GPT-3 and Llama 3 reports did, with a small toy where the truth is known.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '2.22 Choosing evals you can trust', nextHref: '#/2.22/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What a leaked question is', step: 2 },
    { text: 'How the n-gram check works', step: 4 },
    { text: 'Why n and the cap matter', step: 6 },
    { text: 'Scoring the clean part', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t2-benchmark-score-real.py', import.meta.url), 'The toy world: documents, planted questions, the n-gram check at four values of n with and without the cap, and the score on the questions with no flag. Change n, the cap or the edit rate and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t2-benchmark-score-real/math.js'),
  },
};
