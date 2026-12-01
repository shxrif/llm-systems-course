// Lesson 9.17: the IOI circuit. Every fact comes from ./math.js; no number is typed here
// (tests/check-t9-ioi-circuit.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, GPT2, QW, PAPER, TOY, HEADS, SOURCES, CHECKED, WORK, DEEPER, fmtInt, f2, pct, times, heads,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const eff = (arr, id) => arr.find((d) => d.id === id);
const mov = eff(s.direct, 'movA'), neg = eff(s.direct, 'negA'), bak = eff(s.direct, 'bakA'), oth = eff(s.direct, 'othA');
const inh = eff(s.inh, 'inhA'), dup = eff(s.dup, 'dupA');
const COLS2 = [['item', 14, 'start'], ['value', 406, 'end']];

const steps = [
  {
    short: 'The task', chapter: 'problem', title: 'One sentence, one right answer',
    body: [
      `<p>The paper's example sentence is: "${say('task')}" The two names are the <b>indirect object</b> (IO, Mary: the one who receives) and the <b>subject</b> (S, John: the one who gives, named twice). The model must pick IO and not S.</p>`,
      `<p>The authors measured GPT-2 small, a language model with ${GPT2.layers} layers, on this task. Their numbers: "${say('perf')}" They are the authors' measurements, not ours. The question for the rest of this lesson is how the authors found which parts of the model produce that result.</p>`,
      `<p>An <b>attention head</b> is one of the parallel attention units in a layer (lesson 9.9). GPT-2 small has ${EXPR.gpt2}. A <b>circuit</b> is a small set of heads, and the links between them, that carries out one behaviour. We follow the paper's way of finding one, and rebuild each step on a toy of our own that runs in the code cell on this page. The toy has ${s.counts.toy} heads, is not GPT-2, and is not a measurement of any model.</p>`,
    ],
    callout: { kind: 'insight', text: 'A circuit explanation names the heads that carry one behaviour and says what each one does.' },
    changes: [['+', 'one behaviour to explain']], metrics: chips('GPT-2 small', 'paper measured it', `${PAPER.ioWins}% pick IO`),
    scene: () => tableCard('The task in GPT-2 small (paper)', [['measure', 14, 'start'], ['value', 406, 'end']], [
      ['mean logit gap', String(PAPER.ldiff)],
      ['IO beats S', `${PAPER.ioWins}%`],
      ['IO probability', `${PAPER.ioProb}%`],
      ['heads in the model', String(s.heads.gpt2)],
    ], 'one behaviour', 0),
  },
  {
    short: 'The gap', chapter: 'concept', title: 'Measure the gap between two answers',
    body: [
      `<p>A <b>logit</b> is the model's raw score for a token before it is turned into a probability. The paper's main measure: "${say('logitDiff')}" We write it ${raw(FORMULA.logitDiff)}.</p>`,
      `<p>Why the gap and not the probability? Our reading: a probability flattens near one, so moving a head changes it very little once the model is nearly sure, while the gap keeps moving. It also splits into parts: every head adds its output to the residual stream (lesson 9.8), and the scores are a read-out of that sum, so each head's share of the gap can be read off (our reading; the final layer norm rescales the sum, so the split is approximate in a real model).</p>`,
      `<p>Our toy builds the split in. It has ${s.counts.toy} heads in six groups, and the gap is the sum of what each head writes. Over ${fmtInt(TOY.runs)} seeded sentences the whole toy's mean gap, called F(M) below, is ${f2(s.base)}. Only noise differs between the toy's sentences, so it tests the bookkeeping, not GPT-2.</p>`,
    ],
    callout: { kind: 'tip', text: 'Pick a measure that splits into parts, so each head can be given a share.' },
    changes: [['+', 'logit gap as the measure']], metrics: chips('output logits', 'one subtraction', `toy gap ${f2(s.base)}`),
    scene: () => tableCard('Our toy: heads by job', [['job', 14, 'start'], ['heads', 406, 'end']], [
      ['duplicate finders', String(s.kinds.dup)],
      ['inhibitors', String(s.kinds.inh)],
      ['name movers', String(s.kinds.mov)],
      ['negative movers', String(s.kinds.neg)],
      ['backups', String(s.kinds.bak)],
      ['idle', String(s.kinds.oth)],
    ], 'a toy, not GPT-2'),
  },
  {
    short: 'The plan', chapter: 'concept', title: 'The plan the heads carry out',
    body: [
      `<p>The paper starts from a plan a person could follow, and then looks for heads that do each part: "${say('algorithm')}"</p>`,
      `<p>Three kinds of head do the work. "${say('dupRole')}" "${say('inhRole')}" "${say('movRole')}" The last two meet at the name movers' <b>query</b>: a head's attention is a softmax over scores, which splits its look across earlier tokens (lesson 9.7), and the inhibitors lower the score of the name that repeated.</p>`,
      `<p>Our toy does the same in one line of arithmetic. The duplicate finders raise a signal when the last name repeats an earlier one; the inhibitors turn it into a score penalty Q on both S positions; the movers look at three name positions with scores zero, minus Q, minus Q. With no penalty each position gets a third of the look, S has two positions, and the movers push S: the gap goes negative. With a large penalty almost all the look lands on IO.</p>`,
    ],
    callout: { kind: 'insight', text: 'Our reading: the model has no list of names to cross out; heads move a "this name repeated" signal to where the answer is written.' },
    changes: [['+', 'three jobs: find, inhibit, copy']], metrics: chips('heads, late layers', 'three kinds of head', 'IO over S'),
    scene: () => textCard('The plan, as heads', [
      'duplicate finders: this name came before',
      'inhibitors: tell the movers to skip it',
      'name movers: copy the name that is left',
      'the copy lands in the logits',
    ], 'remove, then copy'),
  },
  {
    short: 'Patching', chapter: 'concept', title: 'Measure one head by patching it',
    body: [
      `<p>To give a head a share, you swap its output for what it would have written on a different input. The paper uses a twin of each sentence with three unrelated names in place of the two, same grammar, so the cue for the answer is gone. The method: "${say('pathPatch')}" On the twin, the head writes nothing useful for IO against S.</p>`,
      `<p><b>Path patching</b> swaps the head's output on one path only, for example only its direct route to the logits, and lets everything else recompute (lessons 9.14 and 9.15). The drop in the gap is then that path's share. The paper's order of work: "${say('backwards')}"</p>`,
      `<p>The price: one patched run per head, per prompt (our reading of the plain method). GPT-2 small has ${EXPR.gpt2}. Qwen3-8B, our running model, has ${EXPR.qwen}: ${times(s.heads.grow)} as many. Lesson 9.19 returns to how that grows.</p>`,
    ],
    callout: { kind: 'tip', text: 'Patch one path from one head and read the drop in the gap; that drop is the path\'s share.' },
    changes: [['+', 'one patched run per head']], metrics: chips('one head, one path', 'one run per head', 'a share of the gap'),
    scene: () => tableCard('Heads to sweep (our arithmetic)', [['model', 14, 'start'], ['heads', 406, 'end']], [
      ['GPT-2 small', fmtInt(s.heads.gpt2)],
      ['Qwen3-8B', fmtInt(s.heads.qwen)],
      ['ratio', times(s.heads.grow)],
    ], 'one run per head', 1),
  },
  {
    short: 'Movers', chapter: 'concept', title: 'Step one: which heads write to the logits?',
    body: [
      `<p>The first sweep patches each head's direct path to the logits. Paper, GPT-2 small: "${say('sweep')}" In this sweep only a few heads in the last layers stand out. The first group are the <b>name mover heads</b>: they attend to the IO name (average attention ${PAPER.moverAttn} over the authors' sentences) and copy it. The authors' copy score, the share of names that appear in the top five logits when a head's value path is applied to the name, is above ${PAPER.copyAbove}% for the three, against under ${PAPER.copyAvg}% for an average head.</p>`,
      `<p>The second group write against the answer. Their guess: "${say('hedge')}" It is a guess, not a result.</p>`,
      `<p>The same sweep on our toy: each mover's patch drops the gap by ${f2(mov.eff)}, the negative mover's patch changes it by ${f2(neg.eff)} (the gap rises: that head pulled against the answer), the backups by ${f2(bak.eff)} and an idle head by ${f2(oth.eff)}. The toy's inhibitors and duplicate finders write nothing to the logits, so this sweep cannot see them. That is why the next steps patch other paths.</p>`,
    ],
    callout: { kind: 'insight', text: 'A big drop marks a head that writes to the answer; a rise marks one that writes against it.' },
    changes: [['+', 'movers found'], ['+', 'a head that pulls the other way']], metrics: chips('direct path to logits', 'one sweep', heads(PAPER.mover)),
    scene: () => tableCard('Toy sweep: direct path to logits', [['head', 14, 'start'], ['drop in gap', 406, 'end']], [
      ['movA', f2(mov.eff)],
      ['negA', f2(neg.eff)],
      ['bakA', f2(bak.eff)],
      ['othA', f2(oth.eff)],
    ], 'movers show up', 0),
  },
  {
    short: 'Inhibitors', chapter: 'concept', title: 'Step two: who steers the movers?',
    body: [
      `<p>A head's attention depends on its query, its keys and its values. The movers' values just copy names, so the paper looked at what writes into their <b>queries</b> at the last position. It patched each earlier head's path into the movers' queries: "${say('inhFound')}"</p>`,
      `<p>The paper says these heads write into the movers' queries and inhibit the movers' attention to the two mentions of S. The authors named them for it: "${say('inhName')}". They attend mostly to S2, the second mention of the subject (average attention ${PAPER.inhAttn} over the four heads, the authors' measurement), and carry both which token repeated and where it first stood.</p>`,
      `<p>In the toy the same patch is one line. Patching inhA's path into the mover queries takes ${f2(inh.eff)} off the gap, more than any single mover, because it halves the penalty Q on all three movers at once (our arithmetic, our toy). Each step back finds heads that matter through other heads, not only the heads that write the answer.</p>`,
    ],
    callout: { kind: 'insight', text: 'Trace backwards: heads you found become the targets for the next sweep.' },
    changes: [['+', 'inhibitors found by their effect on queries']], metrics: chips('movers\' queries', 'one sweep per path', heads(PAPER.inhibit)),
    scene: () => barsCard('Toy: drop in the gap when patched', [
      { label: 'inhA, queries', v: inh.eff, text: f2(inh.eff), color: COL.mixed },
      { label: 'movA, direct', v: mov.eff, text: f2(mov.eff), color: COL.own },
      { label: 'bakA, direct', v: bak.eff, text: f2(bak.eff), color: COL.hit },
    ], 'one step back'),
  },
  {
    short: 'Duplicates', chapter: 'concept', title: 'Step three: who tells them a name repeated?',
    body: [
      `<p>Same move once more: patch each head's path into the inhibitors' values at the second mention of the subject. The paper found four heads, in two groups. Two attend from S2 back to S1, the first mention, and are the <b>duplicate token heads</b>. Two attend to the token just after S1, the pattern of <b>induction heads</b> (lesson 9.16), which work with <b>previous-token heads</b>: the paper describes these as copying information about S to the token after S1.</p>`,
      `<p>The surprise: "${say('induction')}" Naming a head by its first-known job did not tell the authors what it did here. The authors add that they did not investigate how this mechanism is implemented.</p>`,
      `<p>Our toy has duplicate finders only, with no induction or previous-token heads. Patching dupA's path takes ${f2(dup.eff)} off the gap, the same as patching an inhibitor, because it halves the signal the inhibitors pass on (our arithmetic).</p>`,
    ],
    callout: { kind: 'warn', text: 'A head\'s known job elsewhere is a lead, not a label: check what it does in this circuit.' },
    changes: [['+', 'duplicate finders found'], ['~', 'induction heads used differently than known']], metrics: chips('inhibitors\' values', 'one sweep per path', `toy drop ${f2(dup.eff)}`),
    scene: () => textCard('Traced backwards (paper)', [
      'logits: name movers write the answer',
      'queries: S-inhibition heads steer them',
      'values: duplicate and induction heads',
      'keys of induction: previous-token heads',
    ], 'back to the first heads'),
  },
  {
    short: 'Backups', chapter: 'concept', title: 'Did the sweeps miss anything?',
    body: [
      `<p>Each kind of head came in several copies, which hinted at spare capacity. So the authors knocked out every name mover at once. "${say('backup')}" They re-ran the sweep after the knockout and took the ${PAPER.backups} heads with the largest direct effect: the <b>backup name movers</b>. The authors' guess for why a model would have them: "${say('dropout')}" It is a hypothesis.</p>`,
      `<p>A <b>knockout</b> sets a head's output to a reference value. The paper uses an average over sentences where the cue is gone, not zero: "${say('meanAbl')}" and zero gave noisier results: "${say('zeroAbl')}" (lesson 9.13 on the choice). In our toy a knocked-out head writes nothing to the gap, which is the average by construction.</p>`,
      `<p>We wrote a backup rule into the toy to copy the paper's finding: the backups write a little normally and much more when movers are missing. Strength is our choice. Knock out one mover and the gap goes from ${f2(s.base)} to ${f2(s.one.F)}; knock out all ${s.counts.movers} and it only falls to ${f2(s.noMov.F)}, ${pct(s.noMov.pct)}. Knock out the movers and the backups together and it falls to ${f2(s.noBoth.F)}: now the toy would pick S. The toy shows how a test misleads, not why GPT-2 does this.</p>`,
    ],
    callout: { kind: 'warn', text: 'A behaviour that survives a knockout may mean the part did not matter, or that something else took over.' },
    changes: [['+', 'backup heads found'], ['~', 'knockout alone can hide a head']], metrics: chips('knocked-out movers', 'one more sweep', `${PAPER.backups} backups (paper)`),
    scene: () => barsCard('Toy gap after knockouts', [
      { label: 'whole toy', v: s.base, text: f2(s.base), color: COL.own },
      { label: 'one mover out', v: s.one.F, text: f2(s.one.F), color: COL.hit },
      { label: 'movers out', v: s.noMov.F, text: f2(s.noMov.F), color: COL.mixed },
      { label: 'plus backups', v: Math.max(s.noBoth.F, 0), text: f2(s.noBoth.F), color: COL.changed },
    ], 'something took over'),
  },
  {
    short: 'Faithful, complete', chapter: 'concept', title: 'Two checks: faithful and complete',
    body: [
      `<p>A circuit is a claim, so the paper tests it with three checks: "${say('criteria')}" Write F for the mean gap, M for the whole model and C for the circuit run alone (everything outside it knocked out).</p>`,
      `<p><b>Faithful</b> means ${raw(FORMULA.faith)} is small. For the paper's circuit that gap is ${PAPER.faithGap}, ${PAPER.faithPct}% of ${PAPER.ldiff}, so the circuit keeps ${PAPER.faithKeep}% of the model's gap. In the toy, the full circuit's gap is ${f2(s.faith.C.gap)} (${pct(s.faith.C.pct)}). The naive circuit of duplicate finders, inhibitors and movers is ${f2(s.faith.N.gap)} (${pct(s.faith.N.pct)}): close to faithful, with the negative mover and the backups missing.</p>`,
      `<p><b>Complete</b> means the circuit and the model still agree after you knock out the same set K from both: ${raw(FORMULA.compl)} is small. Take K to be the movers. The whole toy keeps a gap of ${f2(s.compl.withoutK.M)} (the backups); the naive circuit with the movers removed writes nothing, so the two differ by ${f2(s.compl.N)}. The full circuit's gap is ${f2(s.compl.C)}. The naive one was faithful and not complete. The paper found the same kind of failure with its third way of choosing K, a greedy search that added one node at a time: "${say('incomplete')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'Faithful asks "does it match?"; complete asks "does it still match when you break the same parts in both?"' },
    changes: [['+', 'faithfulness: match the model'], ['+', 'completeness: match under knockouts']], metrics: chips('circuit vs model', 'knock out the same K', `naive gap ${f2(s.compl.N)}`),
    scene: () => tableCard('Toy: naive vs full circuit', [['check', 14, 'start'], ['naive', 290, 'end'], ['full', 406, 'end']], [
      ['faithful gap', f2(s.faith.N.gap), f2(s.faith.C.gap)],
      ['complete gap', f2(s.compl.N), f2(s.compl.C)],
    ], 'a faithful circuit can be incomplete', 1),
  },
  {
    short: 'Minimal', chapter: 'concept', title: 'The third check: minimal',
    body: [
      `<p>A circuit can match and be complete and still carry passengers. <b>Minimal</b> asks that every member v earn its place: for each v, some set K of the other members exists where removing v changes the gap by a lot, ${raw(FORMULA.minim)}. A head that never matters, however you break the rest, is a passenger.</p>`,
      `<p>In the toy we search K as any union of whole head groups, with or without v's group-mates. Every real head scores well: the weakest, the negative mover ${s.minim.low.id}, still moves the gap by ${f2(s.minim.low.score)}, ${pct(s.minim.low.pct)} of F(M). Now add one of the four idle heads to the circuit: its best score is ${f2(s.minim.free)}, ${pct(s.minim.freePct, 1)}. That is how a passenger shows up.</p>`,
      `<p>The paper's version: "${say('minimal')}" Its minimality figure plots a score for every head in the circuit. They add that the checks show "${say('minSmall')}".</p>`,
    ],
    callout: { kind: 'tip', text: 'Search for the set K that makes a head matter before you decide it does not.' },
    changes: [['+', 'minimality: no passengers']], metrics: chips('each circuit member', 'search over K', `idle head ${pct(s.minim.freePct, 1)}`),
    scene: () => barsCard('Toy: best minimality score', [
      { label: 'bakA', v: s.minim.per.find((p) => p.id === 'bakA').pct, text: pct(s.minim.per.find((p) => p.id === 'bakA').pct), color: COL.hit },
      { label: 'movA', v: s.minim.per.find((p) => p.id === 'movA').pct, text: pct(s.minim.per.find((p) => p.id === 'movA').pct), color: COL.own },
      { label: s.minim.low.id, v: s.minim.low.pct, text: pct(s.minim.low.pct), color: COL.mixed },
      { label: 'othA, extra', v: s.minim.freePct, text: pct(s.minim.freePct, 1), color: COL.changed },
    ], 'a passenger scores near zero'),
  },
  {
    short: 'What it shows', chapter: 'result', title: 'What this circuit is, and is not',
    body: [
      `<p>What the paper built: one model (GPT-2 small), one task family (${PAPER.templates} templates with random names), and a circuit of ${PAPER.nHeads} attention heads in ${PAPER.classes} classes. In the authors' words: "${say('size')}" By head count that is ${pct(s.heads.circuitShare)} of ${EXPR.gpt2} (our arithmetic); by the paper's count of (head, position) pairs it is ${PAPER.pairsPct}%.</p>`,
      `<p>What it leaves open. Only attention heads were studied: "${say('mlp')}" And the authors' own verdict on the checks: "${say('fails')}" So the circuit is a well-tested map with known gaps, not a full account.</p>`,
      `<p>Next: lesson 9.18 asks how far to trust a circuit claim and how it can fail. Lesson 9.19 asks what changes on a model like Qwen3-8B, with ${fmtInt(s.heads.qwen)} heads to search.</p>`,
    ],
    callout: { kind: 'tip', text: 'Read a circuit claim as: this model, this task, these tests, and the tests it failed.' },
    changes: [['+', 'a traced circuit with named gaps']], metrics: chips('GPT-2 small, one task', 'many causal tests', `${PAPER.nHeads} heads, with gaps`),
    scene: () => textCard('What the paper claims', [
      'one model: GPT-2 small',
      'one task family, random names',
      'attention heads only; MLPs left out',
      'passes two checks, fails the hardest tests',
    ], 'a map, with gaps'),
  },
];

export const lesson = {
  id: 't9-ioi-circuit', number: '9.17', track: 'Track 9: Interpretability', section: 'Lessons',
  title: 'The IOI circuit',
  summary: 'How researchers traced one behaviour in GPT-2 small, picking the right name in a sentence, from the logits back to the heads that cause it, and how they checked the result, rebuilt on a small toy you can run.',
  minutes: 18, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '9.18 Is the circuit real?', nextHref: '#/9.18/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Measure one head by patching its path', step: 4 },
    { text: 'Trace a behaviour backwards from the logits', step: 6 },
    { text: 'Why a knockout can hide backup heads', step: 8 },
    { text: 'Faithful, complete and minimal', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t9-ioi-circuit.py', import.meta.url), 'The toy circuit: the sweeps from the logits backwards, the knockouts, and the three checks. Change a head weight, the backup strength or the seed and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t9-ioi-circuit/math.js'),
  },
};
