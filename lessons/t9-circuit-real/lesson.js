// Lesson 9.18: is the circuit real? Every fact comes from ./math.js; no number is typed here
// (tests/check-t9-circuit-real.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, TOY, PAPER, NAMES, nameList,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, pct, p1, p2,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), t = s.t, P = PAPER, c = t.complete;
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const mm = t.minimal;

const steps = [
  {
    short: 'One test', chapter: 'problem', title: 'The circuit keeps most of the output. Is it real?',
    body: [
      `<p>You find a handful of attention heads that seem to explain a behaviour. A <b>circuit claim</b> says: these parts, and only these, produce it. The first thing most people try is to switch off everything else and see what is left. In our toy (a small made-up model, described two steps on) the six parts we claim give ${p2(t.fc)} against ${p2(t.fm)} for the full model, which is ${pct(t.faithDisc.share)} of it.</p>`,
      `<p>The real case looks the same. Wang and colleagues explained how GPT-2 small finishes sentences like "${say('example')}" with a circuit of ${P.heads} heads, and that circuit reaches ${P.perf}% of the full model's score (our arithmetic from their numbers, below).</p>`,
      `<p>A high share feels like proof. It is one test of three. The paper's own summary: "${say('three')}" Our reading, shown by the toy later: each criterion can fail while the others pass.</p>`,
    ],
    callout: { kind: 'insight', text: 'Keeping most of the output answers one question. It does not say the circuit has every part, or that every part is needed.' },
    changes: [['+', 'a claim to test']], metrics: chips('on a claimed circuit', 'three tests', `${pct(t.faithDisc.share)} so far`),
    scene: () => barsCard('Toy: full model against circuit alone', [
      { label: 'full model', v: t.fm, text: p2(t.fm), color: COL.hit },
      { label: 'circuit alone', v: t.fc, text: p2(t.fc), color: COL.mixed },
    ], 'one test passed'),
  },
  {
    short: 'The score', chapter: 'concept', title: 'One number to compare: the logit difference',
    body: [
      `<p>The paper's task is <b>indirect object identification</b> (lesson 9.17 traces it): the model finishes a sentence with a name. In the paper's words, "${say('task')}". The correct name is the IO, the repeated one is S.</p>`,
      `<p>The score is the <b>logit difference</b> (a logit is a model's raw score for a token before it becomes a probability). The paper: "${say('logitDiff')}" We write <i>F</i> for its average over many prompts, and <i>F(M)</i> for the full model. The paper: "${say('meanLd')}"</p>`,
      `<p>A <b>knockout</b> replaces a part's output with a neutral value so the part contributes nothing (lesson 9.13 covers the choices). <i>M without K</i> is the full model with the set K knocked out; <i>C</i> is the circuit, which means every part outside it is knocked out. The paper describes GPT-2 small: "${say('gpt2')}" That is ${EXPR.heads} heads (our arithmetic). The paper's circuit has ${P.heads} of them, in ${P.classes} classes (a class is a group of heads that do the same job, such as the name movers, which copy the correct name to the output).</p>`,
    ],
    callout: { kind: 'tip', text: 'Everything below is a statement about F: one average number, computed with some parts knocked out.' },
    changes: [['+', `F(M) = ${p2(P.fm)} in the paper`]], metrics: chips('on a prompt set', 'a run per knockout', `F(M) = ${p2(P.fm)}`),
    scene: () => tableCard('The IOI setup in the paper', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['model', 'GPT-2 small'],
      ['heads in the model', fmtInt(P.layers * P.headsPerLayer)],
      ['heads in the circuit', fmtInt(P.heads)],
      ['F(M), mean logit difference', p2(P.fm)],
    ], 'one number, F', 3),
  },
  {
    short: 'Our toy', chapter: 'concept', title: 'A small world with eight parts',
    body: [
      `<p>We ran no language model. To see the three tests work we built a toy with ${fmtInt(NAMES.length)} made-up parts that write to one number, the logit difference, over ${fmtInt(TOY.prompts)} seeded prompts. Three <b>movers</b> each write ${p1(TOY.mover)} (times a prompt strength). Two <b>backups</b> write nothing until movers are knocked out; then they fill in, up to ${p1(TOY.capIn)} each. A <b>decoy</b> writes ${p2(TOY.decoy)}.</p>`,
      `<p>Two parts sit outside the claimed circuit: a <b>hidden backup</b> that fills in after the backups, up to ${p1(TOY.capHidden)}, and a <b>rest</b> that writes ${p1(TOY.rest)}. Our circuit claim is the first six parts. The fill-in rule is ours, inspired by the paper's backup name movers: extra heads that take over when the main name movers are knocked out (see the completeness test). Knocking a part out sets its output to zero, which in this toy equals the average over the reference prompts.</p>`,
      `<p>This is a toy, not a model. Its job is to make each test fail or pass for a reason you can read in the numbers.</p>`,
    ],
    callout: { kind: 'tip', text: 'The toy is a few lines. The Python cell at the end prints every number on this page; change a cap and run it again.' },
    changes: [['+', 'eight parts, six in the claim']], metrics: chips('our toy, seeded', `${fmtInt(TOY.prompts)} prompts`, `F(M) = ${p2(t.fm)}`),
    scene: () => tableCard('Our toy: eight parts', [['part', 14, 'start'], ['in the claim', 230, 'middle'], ['writes', 406, 'end']], [
      ['mover (three)', 'yes', p1(TOY.mover) + ' each'],
      ['backup (two)', 'yes', 'fills in, up to ' + p1(TOY.capIn)],
      ['decoy', 'yes', p2(TOY.decoy)],
      ['hidden backup', 'no', 'fills in, up to ' + p1(TOY.capHidden)],
      ['rest', 'no', p1(TOY.rest)],
    ], 'six in, two out', 1),
  },
  {
    short: 'Knockout value', chapter: 'concept', title: 'What you put in the empty slot changes the answer',
    body: [
      `<p>Knocking a part out means choosing what replaces its output. The simplest choice is zero. The paper says why that is shaky: "${say('zero')}" It saw noisy results with zero.</p>`,
      `<p>Its choice is the average output over a reference set of prompts (<b>mean ablation</b>). The paper: "${say('meanAbl')}" and, in the same sentence, "${say('meanKeep')}." In their setup, a head that always outputs "some name" keeps doing that, and only the choice of which name is erased.</p>`,
      `<p>Our reading: every number in the next steps depends on this choice, so a claim is incomplete without it. Our toy hides the problem: each part carries only name signal, so its reference average is zero. A real head rarely does.</p>`,
    ],
    callout: { kind: 'warn', text: 'Report the replacement value with every knockout result. A different value can give a different score for the same circuit.' },
    changes: [['~', 'zero against reference mean']], metrics: chips('every knockout', 'a reference set', 'a stated value'),
    scene: () => textCard('Two ways to empty a part', [
      'zero: an arbitrary value, may add noise',
      'reference mean: removes what varies',
      'reference mean: keeps what is constant',
      'state which one you used',
    ], 'say which value'),
  },
  {
    short: 'Faithfulness', chapter: 'concept', title: 'Test one: is the circuit as good as the model?',
    body: [
      `<p><b>Faithfulness</b> compares the circuit with the whole model. The paper: it "${say('faithAsk')}", measured as ${raw(FORMULA.faith)}. For the IOI circuit the gap is ${p2(P.gap)} out of ${p2(P.fm)}, about ${P.gapShare}% of it, so the circuit gets ${P.perf}% (our arithmetic: ${p1(s.gapPct)}% rounded).</p>`,
      `<p>Our toy: the gap is ${p2(t.faithDisc.gap)} out of ${p2(t.fm)}, ${p1(s.toyGapPct)}%, so the circuit reaches ${pct(t.faithDisc.share)}. The missing part is the rest, which writes outside our claim.</p>`,
      `<p>The test is weak on its own. The whole model passes it with a gap of ${p2(t.whole.gap)}, by definition. The paper adds: "${say('notEnough')}" It also built a baseline, in its words "${say('naiveDef')}" (so no backups). On the paper's setup (GPT-2 small, its IOI prompts): "${say('naive')}" Our reading: the faithfulness score is the gap, so this naive circuit passes the first test about as well as the full one, yet is incomplete.</p>`,
    ],
    callout: { kind: 'insight', text: 'Faithfulness is easy to pass. Passing it is the minimum, not the verdict.' },
    changes: [['+', `gap ${p2(P.gap)} of ${p2(P.fm)} in the paper`]], metrics: chips('circuit against model', 'knock out all outside', `${pct(t.faithDisc.share)} in our toy`),
    scene: () => tableCard('Faithfulness: paper and toy', [['', 14, 'start'], ['gap', 250, 'end'], ['circuit share', 406, 'end']], [
      ['IOI circuit (paper)', p2(P.gap), `${P.perf}%`],
      ['our toy', p2(t.faithDisc.gap), pct(t.faithDisc.share)],
      ['whole model as circuit', p2(t.whole.gap), pct(1, 0)],
    ], 'easy to pass', 2),
  },
  {
    short: 'Completeness', chapter: 'concept', title: 'Test two: does it still match when parts fail?',
    body: [
      `<p><b>Completeness</b> asks whether the circuit holds every part the model really uses. The paper's test: "${say('similar')}" For a set K of parts inside the circuit, ${raw(FORMULA.incomplete)}. A small score for every K means complete.</p>`,
      `<p>Backups make this hard. The paper knocked out all its name movers at once. Its words: "${say('backup')}" Then: "${say('backupWhy')}" It named "${say('backupEight')}"</p>`,
      `<p>Our toy shows the trap in numbers. With K = nothing, the incompleteness is ${p2(t.ks[0].v)}. Knock out mover A, or all three movers: still ${p2(t.ks[2].v)}, because the backups inside the circuit fill in. Knock out ${nameList(t.ks[3].mask)}: the circuit falls to ${p2(t.ks[3].fc)} while the full model stays at ${p2(t.ks[3].fm)}, because the hidden backup outside the claim fills in. Incompleteness: ${p2(t.ks[3].v)}.</p>`,
    ],
    callout: { kind: 'warn', text: 'A circuit can look complete under small knockouts and fail under a larger one.' },
    changes: [['+', 'knockout sets K inside the circuit']], metrics: chips('after knocking out K', 'a run per set K', `${p2(t.ks[3].v)} at worst so far`),
    scene: () => tableCard('Toy: circuit against full model after K', [['K', 14, 'start'], ['circuit', 250, 'end'], ['full model', 330, 'end'], ['gap', 406, 'end']], [
      ['nothing', p2(t.ks[0].fc), p2(t.ks[0].fm), p2(t.ks[0].v)],
      ['mover A', p2(t.ks[1].fc), p2(t.ks[1].fm), p2(t.ks[1].v)],
      ['all movers', p2(t.ks[2].fc), p2(t.ks[2].fm), p2(t.ks[2].v)],
      ['two movers, two backups', p2(t.ks[3].fc), p2(t.ks[3].fm), p2(t.ks[3].v)],
    ], 'backups hide the gap', 3),
  },
  {
    short: 'Which K', chapter: 'concept', title: 'You cannot try every set K',
    body: [
      `<p>The number of sets to try is ${raw(FORMULA.subsets)}. The paper's circuit has ${P.heads} heads: ${EXPR.subsets} sets. Their text: "${say('intractable')}" and "${say('methods')}" They used random sets, whole classes of heads, and a greedy search that adds one part at a time to push the gap up.</p>`,
      `<p>The result: "${say('firstTwo')}" But "${say('greedy')}" That is ${p1(s.greedyOfFm)}% of F(M) by our arithmetic, about ${p1(s.greedyVsGap)} times the faithfulness gap of ${p2(P.gap)}.</p>`,
      `<p>Our toy is small enough to try all of them: ${EXPR.toySubsets} sets, worst gap ${p2(c.exh.v)}, at K = ${nameList(c.exh.mask)}. Our greedy search found the same set in ${fmtInt(c.greedy.evals)} knockout runs instead of ${fmtInt(c.sets)}. Our ${fmtInt(TOY.randomSets)} random sets also reached ${p2(c.random.v)}, because ${fmtInt(c.nearMax)} of ${fmtInt(c.sets)} sets here are at least half as bad as the worst. With ${P.heads} heads you cannot count that share, so report how you searched.</p>`,
    ],
    callout: { kind: 'warn', text: 'A completeness score is only as good as the search for K. Say which searches you ran.' },
    changes: [['+', 'greedy search for the worst K']], metrics: chips('over many sets K', `${fmtInt(c.greedy.evals)} runs in our toy`, `worst gap ${p2(c.exh.v)}`),
    scene: () => barsCard('IOI circuit: two gaps (paper)', [
      { label: 'faithfulness', v: P.gap, text: p2(P.gap), color: COL.hit },
      { label: 'greedy K', v: P.greedyMax, text: p2(P.greedyMax), color: COL.changed },
    ], 'greedy found a far bigger gap'),
  },
  {
    short: 'Minimality', chapter: 'concept', title: 'Test three: is every part needed?',
    body: [
      `<p><b>Minimality</b> removes parts that do nothing. The paper: "${say('unnecessary')}" For a part v, look for a set K without v so that ${raw(FORMULA.minimal)} is large.</p>`,
      `<p>Removing one part at a time is not enough, for the same backup reason. In our toy, taking out mover A alone changes the circuit by ${p2(mm[0].single)}. After knocking out movers B and C and backup A first, taking out mover A changes it by ${p2(mm[0].best)}. The same holds for the other movers and for each backup (${p2(mm[3].best)} after the movers are out). Each is needed.</p>`,
      `<p>The decoy never changes the output by more than ${p2(s.decoy.best)}, or ${pct(s.decoy.share)} of F(M). The paper found that all its heads matter: "${say('nontrivial')}" and it says the results "${say('small')}." We use the paper's ${pct(TOY.cut, 0)} as our cut, which is our choice, not a rule from the paper. The decoy falls under it, so we drop it and keep ${fmtInt(s.prunedLeft)} parts.</p>`,
    ],
    callout: { kind: 'tip', text: 'A part with a tiny effect under every K you tried is a candidate to remove. One-at-a-time scores can lie in both directions.' },
    changes: [['-', 'the decoy, below the cut']], metrics: chips('per part, best K', 'a search per part', `${fmtInt(s.prunedLeft)} parts kept`),
    scene: () => tableCard('Toy: effect of removing each part', [['part', 14, 'start'], ['alone', 250, 'end'], ['best case', 406, 'end']], [
      ['mover A', p2(mm[0].single), p2(mm[0].best)],
      ['backup A', p2(mm[3].single), p2(mm[3].best)],
      ['decoy', p2(mm[5].single), p2(mm[5].best)],
    ], 'alone can read zero', 0),
  },
  {
    short: 'New prompts', chapter: 'concept', title: 'The claim is about the prompts you tested',
    body: [
      `<p>All of the above used one prompt set. Our toy has a second template where another route carries more: movers write ${p1(TOY.shiftMover)} each and the rest writes ${p1(TOY.shiftRest)} (our choice, to make the point). The circuit alone now gives ${p2(t.faithShift.fc)} against ${p2(t.faithShift.fm)}, ${pct(t.faithShift.share)} of the full model, down from ${pct(t.faithDisc.share)}: a loss of ${p1(s.shiftLoss)} points.</p>`,
      `<p>The paper tests a new kind of passage too. Its adversarial prompts repeat the IO name: "${say('advExample')}". In the paper's table (GPT-2 small, full model, no circuit), the standard prompts give a logit difference of ${p2(P.adv.stdLd)}; the text elsewhere says ${p2(P.fm)}. The adversarial row reads "${say('advRow')}": logit difference ${p2(P.adv.ld)}, probability of IO ${p2(P.adv.ioProb)}, and S scores above IO in ${p1(P.adv.sOver)}% of prompts.</p>`,
      `<p>Take care what that shows. It is the full model failing on a new template, not a circuit-only score. The paper adds "${say('advLimit')}" Our reading: new prompts are the test that can break a circuit, and it needs a circuit-only score on them.</p>`,
    ],
    callout: { kind: 'warn', text: 'Run the three tests on prompts you did not use to find the circuit, and on at least one different template.' },
    changes: [['~', `share ${pct(t.faithDisc.share)} down to ${pct(t.faithShift.share)}`]], metrics: chips('on a new template', 'a second prompt set', `${pct(t.faithShift.share)} of the model`),
    scene: () => barsCard('Toy: circuit share of the full model', [
      { label: 'first template', v: t.faithDisc.share, text: pct(t.faithDisc.share), color: COL.hit },
      { label: 'shifted', v: t.faithShift.share, text: pct(t.faithShift.share), color: COL.changed },
    ], 'a shift cuts the share'),
  },
  {
    short: 'Limits', chapter: 'concept', title: 'What passing does not show',
    body: [
      `<p>Even a circuit that passes all three is a claim about one metric on one prompt set. The paper itself says its circuit "${say('fails')}" and that, against a naive circuit, "${say('naiveGreedy')}"</p>`,
      `<p>Our reading, from the toy: the whole model (all eight parts) scores a gap of ${p2(t.whole.gap)} and incompleteness ${p2(t.whole.inc)} for every K, so it passes the first two tests perfectly. Only minimality catches it: the decoy fails. That is why all three are needed.</p>`,
      `<p>Our reading, beyond the toy: a pass says the knockouts you ran did not break the story. It does not say the model uses these parts in exactly this way, or that no other circuit does the same job. For cause and effect on single steps, see activation patching (lesson 9.14).</p>`,
    ],
    callout: { kind: 'insight', text: 'Write "passed these tests on these prompts". Do not write "this is the mechanism".' },
    changes: [['~', 'pass means not broken yet']], metrics: chips('after all three tests', 'more prompts, more K', 'a scoped claim'),
    scene: () => textCard('What each test can say', [
      'faithfulness: the circuit does the job',
      'completeness: no hidden helper found',
      'minimality: no needless part found',
      'none: that it is the mechanism',
    ], 'scoped, not proven'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'How to write the result',
    body: [
      `<p>One: name the metric, the prompt set, the replacement value and the parts. Two: report faithfulness (gap and share), the worst incompleteness you found and how you searched for it, and for each part the best minimality score and the K that gave it. Three: repeat on prompts you did not use and on one different template, and list every test that failed.</p>`,
      `<p>What it buys: a claim a reader can rebuild and try to break. What it does not: proof that the circuit is the mechanism.</p>`,
      `<p>Next: what breaks when you try this on much bigger models (lesson 9.19).</p>`,
    ],
    callout: { kind: 'tip', text: 'Gap, worst K, per-part scores, new prompts, failures: five lines in every write-up.' },
    changes: [['+', 'a validation protocol']], metrics: chips('every circuit claim', 'several runs', 'scoped, testable claim'),
    scene: () => textCard('Before you call it a circuit', [
      'state metric, prompts, replacement value',
      'faithfulness: gap and share',
      'completeness: worst K, and the search',
      'minimality, new prompts, failures',
    ], 'five lines in the write-up'),
  },
];

export const lesson = {
  id: 't9-circuit-real', number: '9.18', track: 'Track 9: Interpretability', section: 'Lessons',
  title: 'Is the circuit real?',
  summary: 'How faithfulness, completeness and minimality test a circuit claim, with the IOI paper\'s numbers and a small seeded toy where backups hide the gaps.',
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '9.19 What breaks at scale', nextHref: '#/9.19/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What a circuit claim measures', step: 2 },
    { text: 'Faithfulness, completeness, minimality', step: 5 },
    { text: 'Why one-at-a-time removal and one search mislead', step: 7 },
    { text: 'What passing the tests still does not show', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t9-circuit-real.py', import.meta.url), 'The toy: eight parts, three tests, a greedy search over knockout sets. Change a fill-in cap or the shifted template and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t9-circuit-real/math.js'),
  },
};
