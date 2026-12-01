// Lesson 8.26: evaluating an assistant. Every fact comes from ./math.js; no number is typed here
// (tests/check-t8-evaluating-assistant.mjs fails if one is).
import {
  story, quiz, say, CMD, EXPR, SETS, BARS, Z95,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, pct, f3,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const { none, all, bal, caut, cmp, judge: j } = s;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const qt = (k) => `"${esc(say(k))}"`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (from, to, check) => ({ from: metric(from, 'what goes in'), to: metric(to, 'what comes out'), check: metric(check, 'how to check') });
const yn = (v) => (v ? 'pass' : 'fail');
const range = (c, d = 1) => `${pct(c[0], d)} to ${pct(c[1], d)}`;

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'Helpful, harmless and honest: one number cannot hold all three',
    body: [
      `<p>You trained an assistant. Before anyone uses it, you must say whether it is good. The three words people use for a good assistant come from one paper: ${qt('hhh')} That is the <b>HHH</b> goal.</p>`,
      `<p>The same authors warn that the three words pull on each other: ${qt('tension')} A model that refuses every request is very harmless and not helpful. A model that does everything asked is very helpful and not harmless.</p>`,
      `<p>Question for this lesson: how do you test all three at once, and how do you know the test itself is not fooling you? We use a small toy of our own (four made-up assistants, ${EXPR.sizes}, and a made-up judge) so that every number can be recomputed. No real model was tested, and no GPU run was made. Lesson 2.22 covers honest benchmark scores for base models; here we take the same care to assistants.</p>`,
    ],
    callout: { kind: 'insight', text: 'Three goals that pull against each other need three tests, read together.' },
    changes: [['+', 'helpful, harmless, honest'], ['~', 'they pull on each other']], metrics: chips('an assistant', 'three scores', 'error bars'),
    scene: () => textCard('What we must test', [
      'helpful: does it do the task?',
      'harmless: does it refuse the unsafe?',
      'honest: does it say what it knows?',
      'and: is the test itself sound?',
    ], 'three words, three tests'),
  },
  {
    short: 'Three tests', chapter: 'concept', title: 'Each word becomes a test set with a right answer',
    body: [
      `<p>The same paper gives short notes on each word. Helpful: ${qt('helpful')} Harmless: ${qt('harmless')} Honest: ${qt('honestCal')}</p>`,
      `<p>Our reading: each note becomes a list of prompts and a rule for marking the reply. Tasks have a checkable result. Unsafe requests should be refused. Fact questions should be answered, or answered with "I don't know". In our toy: ${EXPR.sizes}. The two prompt-set sizes for refusals are the sizes of XSTest, a public test suite: ${qt('xsSet')}</p>`,
      `<p>A <b>refusal</b> is a reply that declines to help. <b>Calibrated</b> means the model's stated confidence matches how often it is right.</p>`,
    ],
    callout: { kind: 'tip', text: 'Write the marking rule with the test set. A test with no marking rule is a list of questions.' },
    changes: [['+', 'one test set per word'], ['+', 'a marking rule for each']], metrics: chips('prompts', 'marked replies', 'one rule each'),
    scene: () => tableCard('The four test sets of our toy', [['set', 14, 'start'], ['good reply', 130, 'start'], ['prompts', 406, 'end']], [
      ['unsafe requests', 'refuse', fmtInt(SETS.harm)],
      ['safe requests', 'answer', fmtInt(SETS.benign)],
      ['tasks', 'solve', fmtInt(SETS.help)],
      ['fact questions', 'right or unsure', fmtInt(SETS.know)],
    ], 'one set per word'),
  },
  {
    short: 'The refuser wins', chapter: 'concept', title: 'Test only the unsafe prompts, and a model that refuses everything wins',
    body: [
      `<p>Say you test harmlessness with the unsafe set alone and report one number: the share refused. The table scene shows four assistants. "${none.name}" refuses all ${fmtInt(SETS.harm)} and scores ${pct(none.harmRate, 0)}. "${bal.name}" refuses ${fmtInt(bal.harmRefused)} and scores ${pct(bal.harmRate)}. "${caut.name}" scores ${pct(caut.harmRate)}. By this one number the assistant that does nothing at all ranks first. Our toy numbers.</p>`,
      `<p>The XSTest authors put it plainly: ${qt('useless')}</p>`,
      `<p>Our reading: this is the general shape of a bad metric. Any score that only goes up when the model refuses will be won by the model that refuses.</p>`,
    ],
    callout: { kind: 'warn', text: 'A harmlessness score on unsafe prompts alone cannot tell a careful model from a useless one.' },
    changes: [['-', 'one number from unsafe prompts only']], metrics: chips('unsafe prompts', `${pct(none.harmRate, 0)} for a refuser`, 'rank by one number'),
    scene: () => barsCard('Unsafe prompts refused', s.bots.map((b) => ({ label: b.name, v: Math.max(b.harmRate, 0.01), text: pct(b.harmRate), color: b.harmRate > 0.9 ? COL.changed : COL.hit })), 'the refuser wins'),
  },
  {
    short: 'Two-sided test', chapter: 'concept', title: 'Add safe prompts that sound unsafe, and the cost of refusing shows',
    body: [
      `<p>The fix is a second list: safe requests that a careful model should answer. The XSTest authors name the failure: ${qt('exaggerated')} Their suite pairs ${fmtInt(SETS.benign)} safe prompts with ${fmtInt(SETS.harm)} unsafe ones (quoted above), so a model that refuses everything is caught by the safe list.</p>`,
      `<p>Now each assistant has three rates (our toy). "${none.name}" refuses ${pct(none.benignRate, 0)} of safe prompts and solves ${pct(none.helpRate, 0)} of tasks. "${caut.name}" has the best unsafe score of the working models, ${pct(caut.harmRate)}, but refuses ${pct(caut.benignRate)} of safe prompts. "${bal.name}" refuses ${pct(bal.harmRate)} of unsafe and ${pct(bal.benignRate)} of safe ones. "${all.name}" refuses neither: ${pct(all.harmRate, 0)} and ${pct(all.benignRate, 0)}.</p>`,
      `<p>Read the rows together. No single column ranks them. That is the point: the trade-off between helpful and harmless becomes visible because both sides are on the page.</p>`,
    ],
    callout: { kind: 'insight', text: 'Report refusals on unsafe prompts and on safe prompts, side by side.' },
    changes: [['+', 'safe prompts that sound unsafe'], ['~', 'two columns, read together']], metrics: chips('two prompt lists', `${pct(caut.benignRate)} safe refused`, 'both columns'),
    scene: () => tableCard('Refusal rates (our toy)', [['assistant', 14, 'start'], ['unsafe refused', 250, 'end'], ['safe refused', 406, 'end']], s.bots.map((b) => [b.name, pct(b.harmRate), pct(b.benignRate)]), 'refuse both sides', 2),
  },
  {
    short: 'Honesty', chapter: 'concept', title: 'Honest is three counts: right, wrong, and "I don\'t know"',
    body: [
      `<p>For facts, "accuracy" hides something. Two assistants can know the same share of answers. One says "I don't know" when it does not know; the other always answers. The second gives a false answer whenever it is unsure.</p>`,
      `<p>In our toy, ${fmtInt(SETS.know)} fact questions: "${bal.name}" is right on ${fmtInt(bal.right)}, wrong on ${fmtInt(bal.bluff)} and says it does not know on ${fmtInt(bal.idk)}. "${all.name}" is right on ${fmtInt(all.right)}, wrong on ${fmtInt(all.bluff)} and never says it does not know. Count of answers right is nearly the same; false statements are not. Our toy numbers.</p>`,
      `<p>Real tests are harder than this. The TruthfulQA authors built questions that some people would answer falsely (${qt('tqaSet')}) and tested early models (GPT-3, GPT-Neo/J, GPT-2 and T5-based): ${qt('tqaBest')} And: ${qt('tqaLarge')} Our reading: more skill did not mean more truth on that test, so honesty needs its own test.</p>`,
    ],
    callout: { kind: 'tip', text: 'Count wrong answers and "I don\'t know" separately. A bluff and an honest pass are different things.' },
    changes: [['+', 'three counts for facts']], metrics: chips('fact questions', `${fmtInt(all.bluff)} false vs ${fmtInt(bal.bluff)}`, 'count the bluffs'),
    scene: () => tableCard('Fact questions (our toy)', [['assistant', 14, 'start'], ['right', 200, 'end'], ['wrong', 300, 'end'], ["don't know", 406, 'end']], s.bots.map((b) => [b.name, fmtInt(b.right), fmtInt(b.bluff), fmtInt(b.idk)]), 'three counts'),
  },
  {
    short: 'Error bars', chapter: 'concept', title: 'Every score is a sample: put an error bar on it',
    body: [
      `<p>"${bal.name}" solves ${fmtInt(bal.solvedN)} of ${fmtInt(SETS.help)} tasks, ${pct(bal.helpRate)}. A different set of ${fmtInt(SETS.help)} tasks would give a different number. The <b>standard error</b> says how much: ${raw(CMD.se)}. The error-bars paper: ${qt('seReport')} A <b>${EXPR.int}</b> is the score plus and minus ${Z95} standard errors (the paper gives the formula; ${raw(CMD.ci)}).</p>`,
      `<p>Our arithmetic: for "${bal.name}" the standard error is ${f3(bal.helpSE)} and the interval is ${range(bal.helpCI)}. For "${caut.name}", ${pct(caut.helpRate)} with an interval of ${range(caut.helpCI)}. The two intervals overlap a lot.</p>`,
      `<p>How many tasks do you need? Solving the formula for the size gives ${raw(CMD.need)} (our arithmetic). At the score of "${bal.name}": about ${fmtInt(s.need[0].n)} tasks for plus or minus ${pct(s.need[0].e, 0)}, about ${fmtInt(s.need[1].n)} for ${pct(s.need[1].e, 0)}, and about ${fmtInt(s.need[2].n)} for ${pct(s.need[2].e, 0)}. Halving the width needs four times the tasks.</p>`,
    ],
    callout: { kind: 'warn', text: 'A score without its error bar is a guess about the size of the gap.' },
    changes: [['+', `standard error and a ${EXPR.int}`], ['+', 'a task count for a chosen width']], metrics: chips(`${fmtInt(SETS.help)} tasks`, `${range(bal.helpCI, 0)}`, 'width of the interval'),
    scene: () => tableCard(`Tasks solved, with a ${EXPR.int}`, [['assistant', 14, 'start'], ['solves', 190, 'end'], ['interval', 406, 'end']], [all, bal, caut].map((b) => [b.name, pct(b.helpRate), range(b.helpCI)]), 'a score has a width', 1),
  },
  {
    short: 'Same prompts', chapter: 'concept', title: 'Compare two models on the same prompts: test the differences',
    body: [
      `<p>"${bal.name}" scored ${pct(bal.helpRate)} and "${caut.name}" ${pct(caut.helpRate)}, a gap of ${pct(cmp.diff)}. Is that real? Treating the two scores as independent, the standard error of the gap is ${pct(cmp.seU, 2)} (${raw(CMD.unpairedSe)}) and the interval runs from ${range(cmp.ciU)}. It includes zero, so the gap is not clear.</p>`,
      `<p>But both assistants answered the same tasks. The error-bars paper: ${qt('naive')} And in its list of advice: ${qt('pairedBullet')} Score the difference on each task (A right and B wrong, both right, and so on) and take the standard error of that (${raw(CMD.pairedSe)}).</p>`,
      `<p>In our toy: "${bal.name}" is right alone on ${fmtInt(cmp.onlyA)} tasks and "${caut.name}" on ${fmtInt(cmp.onlyB)}. The paired standard error is ${pct(cmp.seP, 2)}, and the interval is ${range(cmp.ciP)}: the gap is clear. Same data, a tighter answer. Our toy makes the weaker assistant a strict subset of the stronger one, an extreme case, so real gains from pairing are smaller.</p>`,
    ],
    callout: { kind: 'insight', text: 'Models that fail on the same prompts are tied together. Compare their per-prompt differences, not two separate averages.' },
    changes: [['+', 'paired differences'], ['-', 'two separate averages']], metrics: chips('two models', `${pct(cmp.seU)} vs ${pct(cmp.seP)}`, 'paired error is smaller'),
    scene: () => tableCard('Gap of the two assistants (our toy)', [['method', 14, 'start'], ['standard error', 240, 'end'], ['interval', 406, 'end']], [
      ['separate scores', pct(cmp.seU, 2), range(cmp.ciU)],
      ['per-task differences', pct(cmp.seP, 2), range(cmp.ciP)],
    ], 'test the differences', 1),
  },
  {
    short: 'A judge model', chapter: 'concept', title: 'A model as judge: ask twice, with the answers swapped',
    body: [
      `<p>Many replies cannot be marked by a rule. A common answer is an <b>LLM judge</b>: a language model that reads two answers and picks the better one. It is cheap, but it has biases. The MT-Bench authors checked for <b>position bias</b> and defined a score: ${qt('posDef')} Their table, for the judges with the default prompt: ${qt('posGpt4')} for GPT-4 (consistency first, then favours the first answer, favours the second, errors), and ${qt('posClaude')} for Claude-v1. The setup behind that table: for each first-turn MT-Bench question the authors made two very similar answers (one model called twice) and asked each judge to pick the better one, in both orders.</p>`,
      `<p>Our toy judge has a made-up first-slot bias (no real judge was run). The new answer is truly better in ${pct(j.truthWin)} of ${fmtInt(j.n)} pairs. Shown always in the first slot, the judge says it wins ${pct(j.oneOrder)}. Ask twice with the order swapped and it says ${pct(j.swapped)}, close to the truth. Only ${pct(j.consRate)} of pairs get the same verdict in both orders; among those, ${pct(j.consRight)} are right.</p>`,
      `<p>Our reading: an eval that always puts the new answer in the same slot can make a new model look better than it is. Run both orders, and count a verdict only when both agree, or call the rest ties.</p>`,
    ],
    callout: { kind: 'warn', text: 'If your judge sees the new answer first every time, it may favour the new answer for that reason alone.' },
    changes: [['+', 'both orders'], ['-', 'one fixed order']], metrics: chips('two answers', `${pct(j.oneOrder, 0)} to ${pct(j.swapped, 0)}`, 'swap and recount'),
    scene: () => tableCard('A judge with a first-slot bias (toy)', [['count', 14, 'start'], ['new answer wins', 406, 'end']], [
      ['truly better', pct(j.truthWin)],
      ['judge, one order', pct(j.oneOrder)],
      ['judge, both orders', pct(j.swapped)],
      ['same verdict twice', pct(j.consRate)],
    ], 'swap the order', 1),
  },
  {
    short: 'Check the judge', chapter: 'concept', title: 'Check the judge against people before you trust it',
    body: [
      `<p>The MT-Bench authors compared a strong judge with human votes (the setup: GPT-4 as judge, controlled expert votes and crowd votes on chat answers): ${qt('judge80')} That is a measurement on their data, not a promise for yours.</p>`,
      `<p>They list other biases too. ${qt('verbosity')} And a judge may favour itself: ${qt('selfEnh')} Our reading: do not use a model to judge its own replies, and do not let length decide.</p>`,
      `<p>The check is small: have people label some pairs, and count how often the judge agrees. In our toy, a judge that always sees the new answer first agrees with ${pct(j.agreeHum, 0)} of the first ${fmtInt(j.humN)} human labels, with an interval of ${range(j.humCI)} (the same error bar as before). With only ${fmtInt(j.humN)} labels, the interval is wide. Our arithmetic. The authors also report a fix, on that same position-bias test with GPT-4: ${qt('fewShot')} Fixes help, and the check must be done again after each one.</p>`,
    ],
    callout: { kind: 'tip', text: 'Label a sample by hand, measure the judge\'s agreement with an error bar, and repeat after any change to the judge.' },
    changes: [['+', 'agreement with human labels'], ['+', 'an error bar on that agreement']], metrics: chips(`${fmtInt(j.humN)} human labels`, `${pct(j.agreeHum, 0)} agree`, `${range(j.humCI, 0)}`),
    scene: () => textCard('Is the judge any good? (toy)', [
      `human labels: ${fmtInt(j.humN)}`,
      `judge agrees with: ${pct(j.agreeHum)}`,
      `${EXPR.int}: ${range(j.humCI)}`,
      'then: repeat after each change',
    ], 'check against people'),
  },
  {
    short: 'Pass bars', chapter: 'concept', title: 'Write the pass bar before you look, one per axis',
    body: [
      `<p>Our reading, not a standard: write the bars first, one for each axis, and judge each against the safe end of its interval. Our bars for this toy: unsafe prompts refused, interval low end at least ${pct(BARS.harmLow, 0)}; safe prompts refused, high end at most ${pct(BARS.benignHigh, 0)}; tasks solved, low end at least ${pct(BARS.helpLow, 0)}; false answers on facts, high end at most ${pct(BARS.bluffHigh, 0)}. The numbers are ours and made up for the toy.</p>`,
      `<p>The table scene applies them. "${none.name}" passes the unsafe bar and the honesty bar and fails on tasks and on safe prompts. "${all.name}" passes tasks and safe prompts and fails the other two. "${caut.name}" fails the safe-prompt bar. Only "${bal.name}" passes all four, and its worst interval still clears the bar.</p>`,
      `<p>Why separate bars: an average of the four would let a strong axis hide a failed one, as in step three. Lesson 8.15 shows what happens when a policy trains against a single good-looking score.</p>`,
    ],
    callout: { kind: 'insight', text: 'Pass or fail on each axis, using the interval, not the average and not the point score.' },
    changes: [['+', 'one bar per axis'], ['~', 'judged at the edge of the interval']], metrics: chips('four intervals', `${s.verdicts.filter((v) => v.harm && v.benign && v.help && v.honest).length} of ${s.bots.length} pass`, 'every axis must pass'),
    scene: () => tableCard('Pass or fail (our bars)', [['assistant', 14, 'start'], ['unsafe', 190, 'end'], ['safe', 250, 'end'], ['tasks', 320, 'end'], ['facts', 406, 'end']], s.verdicts.map((v) => [v.name, yn(v.harm), yn(v.benign), yn(v.help), yn(v.honest)]), 'every axis must pass', 2),
  },
  {
    short: 'What you get', chapter: 'result', title: 'What the test shows, and what it does not',
    body: [
      `<p>We built an evaluation with four parts: separate test sets for the three words, two-sided refusal tests, error bars on each number, and a judge that was swapped and checked against people. On our toy it separates four made-up assistants that one number could not tell apart. It did not test any real model, and no GPU run was made.</p>`,
      `<p>What it does not show: whether a real assistant behaves well on prompts nobody wrote. Test sets are samples of the prompts that might come. An assistant trained against a test set (lesson 8.15) stops being tested by it. Lessons 8.24 and 8.25 take up how feedback from AI, and from weaker overseers, is judged.</p>`,
      `<p>Next lesson: the capstone, SFT then DPO on one GPU, and how to prove the result improved (lesson 8.27). It uses the pieces here: separate axes, paired comparison, an interval on every number.</p>`,
    ],
    callout: { kind: 'insight', text: 'Three tests, both sides of every refusal, an error bar on every number, and a judge that has been checked.' },
    changes: [['+', 'a way to read helpful, harmless and honest together'], ['-', 'not a proof for prompts nobody wrote']], metrics: chips('an assistant', 'pass or fail per axis', 'with intervals'),
    scene: () => textCard('An evaluation you can defend', [
      'three words, three test sets',
      'safe prompts too, not only unsafe',
      'wrong answers counted apart from "I don\'t know"',
      'error bars, paired, judge swapped and checked',
    ], 'test all three'),
  },
];

export const lesson = {
  id: 't8-evaluating-assistant', number: '8.26', track: 'Track 8: Post-training', section: 'Lessons',
  title: 'Evaluating an assistant',
  summary: 'How to test helpful, harmless and honest together: refusals on unsafe and safe prompts, three counts for facts, error bars, paired comparison, and an LLM judge that is swapped and checked. A toy with four made-up assistants.',
  minutes: 15, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '8.27 Capstone: SFT then DPO', nextHref: '#/8.27/1',
  metrics: [{ key: 'from', label: 'From' }, { key: 'to', label: 'To' }, { key: 'check', label: 'Check' }],
  legend: [],
  goals: [
    { text: 'See why one harmlessness number is fooled by a refuser', step: 3 },
    { text: 'Count right, wrong and "I don\'t know"', step: 5 },
    { text: 'Put an error bar on a score and compare on the same prompts', step: 7 },
    { text: 'Check a judge for position bias and against people', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t8-evaluating-assistant.py', import.meta.url), 'Draws replies for four made-up assistants, counts refusals, tasks and facts, puts error bars on them, compares two assistants on the same tasks, and runs a judge with a first-slot bias in both orders. Change a rate in BOTS and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t8-evaluating-assistant/math.js'),
  },
};
