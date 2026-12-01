// Lesson 7.8: ablation design. Every fact comes from ./math.js; no number is typed here
// (tests/check-t7-ablation-design.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, BASE, EVAL, TOY, CURVES, CHANGES, COST, SOURCES, CHECKED, WORK, DEEPER,
  RESET, fmtInt, fmtTokens, fmtB, pct, pc, pts, times, f2, f3,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const [a0, a1, b0, b1] = s.toy;
const [hella, copa] = s.cmp;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (noise, fixed, verdict) => ({ noise: metric(noise, 'how noisy'), fixed: metric(fixed, 'what stays fixed'), verdict: metric(verdict, 'what you can say') });
const tok = (n) => fmtTokens(n);

const steps = [
  {
    short: 'Why small', chapter: 'problem', title: 'Test small, decide big',
    body: [
      `<p>An <b>ablation</b> is a small test: you change one thing in a training run, keep everything else the same, and see what that one thing does. Before a big training run you run many of them, to pick the architecture, the data mix and the settings.</p>`,
      `<p>The hope is that what you learn on a small run carries over to the big one. This lesson follows the Hugging Face SmolLM3 team's account of how they set theirs up, and asks three questions: what transfers, how noisy is a run, and what must stay fixed. We check the arithmetic ourselves. Nothing here is a GPU run (our arithmetic).</p>`,
      `<p>The playbook puts the risk of a weak test in a parenthesis: ${raw(say('chase'))}</p>`,
    ],
    callout: { kind: 'insight', text: 'An ablation is only worth its cost if the small result is both real and likely to carry over.' },
    changes: [['+', 'three questions to ask of any small test']], metrics: chips('—', '—', 'a small test'),
    scene: () => textCard('Three questions', [
      'what transfers to the big run?',
      'how noisy is one run?',
      'what must stay fixed?',
      'then: is the gap real?',
    ], 'test small, decide big'),
  },
  {
    short: 'Baseline', chapter: 'concept', title: 'The playbook\'s baseline run',
    body: [
      `<p>The playbook describes its main ablation setup this way: "${say('setup')}" We can check that with our own arithmetic: ${raw(EXPR.hours)} gives ${f2(s.hours)} hours, or ${f2(s.days)} days, on ${BASE.gpus} GPUs. That is ${s.gpuHours.toFixed(1)} GPU-hours for one run.</p>`,
      `<p>Its config lists the shape: ${raw(say('cfgShape'))}, with a vocabulary set by ${raw(say('cfgVocab'))} (the default in the playbook's own parameter-counting code). Counting the weights ourselves, tied embeddings counted once, gives ${fmtInt(s.g4.total)} parameters, and the playbook's table lists ${raw(say('gqaRow'))}. Our count and theirs agree (our arithmetic).</p>`,
      `<p>Two small mismatches, which we note and do not resolve. The config shown, ${raw(say('cfgSteps'))}, times the batch of ${fmtInt(s.gbs)} tokens (${raw(EXPR.gbs)}) is ${fmtB(s.stepsYaml)} tokens, not ${fmtB(BASE.tokens, 0)}; reaching ${fmtB(BASE.tokens, 0)} would take ${fmtInt(s.stepsNeeded)} steps. And the playbook says "${say('chin')}", which is ${s.chinchillaPerParam.toFixed(1)} tokens per parameter on our count, a little over the usual round figure (lesson 7.5). We could not see how they got ${fmtB(BASE.chinchillaTokens, 0)}.</p>`,
    ],
    callout: { kind: 'tip', text: 'A run is a day and a half on one node. Our reading: a run this long is why the playbook trains fewer tokens or a smaller proxy for ablations, not the full thing.' },
    changes: [['+', 'one baseline, written down']], metrics: chips('—', 'the whole config', `${f2(s.days)} days a run`),
    scene: () => tableCard('The baseline (our arithmetic)', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['parameters', fmtB(s.g4.total)],
      ['tokens', fmtB(BASE.tokens, 0)],
      ['GPUs (H100)', String(BASE.gpus)],
      ['days per run', f2(s.days)],
    ], `${f2(s.days)} days a run`),
  },
  {
    short: 'Transfer', chapter: 'concept', title: 'What transfers from a small run',
    body: [
      `<p>The playbook gives two ways to make a small test: train the real size on fewer tokens, or train a smaller proxy model. For SmolLM3 it is the first: "${say('smolTokens')}", which is ${times(s.ratio, 0)} fewer tokens.</p>`,
      `<p>Does the answer carry over? Their experience: "${say('transfer')}"</p>`,
      `<p>The two halves are not equal. Our reading: a bad result is cheap to trust, because a change that already hurts a small model is unlikely to be rescued by size. A good result is a claim about the future, and a small run can only partly support it. Our reading: use small runs to throw things out, and long ones to confirm what stays.</p>`,
    ],
    callout: { kind: 'insight', text: 'Small runs are better at ruling things out than at proving something helps.' },
    changes: [['+', 'rule out at small scale, confirm with tokens']], metrics: chips('—', 'fewer tokens', 'rule out, then confirm'),
    scene: () => textCard('What small runs can tell you', [
      'hurts when small: rule it out',
      'helps when small: check longer',
      'more tokens: stronger evidence',
      'closer to the final model: better',
    ], 'rule out, then confirm'),
  },
  {
    short: 'Rankings flip', chapter: 'concept', title: 'A ranking can flip as tokens grow',
    body: [
      `<p>Here is why "check longer" matters. Take two training recipes, A and B, with made-up loss curves of the kind from lesson 7.2: ${raw(FORMULA.curve)}. Loss is the model's average error per token (lower is better). B starts ahead and improves slowly; A starts behind and improves faster. Nothing is measured; the numbers are ours.</p>`,
      `<p>B is ahead at ${tok(CURVES.tokens[0])} tokens and at ${tok(CURVES.tokens[1])}, the size of the playbook's baseline. They tie near ${s.cross.toFixed(0)} billion (${raw(EXPR.cross)}), and A is ahead at ${tok(CURVES.tokens[3])} and at ${tok(CURVES.tokens[4])}. Someone who only ran ${tok(CURVES.tokens[1])} tokens would pick B, and be wrong for the final run.</p>`,
      `<p>The playbook asks evaluations for this property, among others: "${say('rank')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'A win at one token count is not a win at the final one, unless the curves have stopped crossing.' },
    changes: [['~', 'ranking holds only if curves do not cross']], metrics: chips('no noise here', 'recipe, not tokens', 'ranking flips'),
    scene: () => tableCard('Loss by tokens (made-up toy)', [['tokens', 14, 'start'], ['A', 250, 'end'], ['B', 330, 'end'], ['ahead', 406, 'end']],
      s.rows.map((r) => [r.label, f2(r.la), f2(r.lb), r.winner]), 'the order flips', 1),
  },
  {
    short: 'Question noise', chapter: 'concept', title: 'Noise one: the questions',
    body: [
      `<p>A benchmark score is the share of right answers over a fixed set of questions. A different set of questions from the same kind would give a slightly different score. The <b>standard error</b> says by how much, and for a share of right answers it is ${raw(EXPR.se)} (Miller's Bernoulli form). Here p is the share right and n the number of questions.</p>`,
      `<p>To save time, the playbook says: "${say('thousand')}". It notes this adds some noise. With ${fmtInt(EVAL.n)} questions and a score near ${pct(EVAL.p, 0)}, the standard error is ${pts(s.se, 2)}, and a ${EVAL.level}% band (the usual z of ${EVAL.z}) is ${pts(s.band, 1)} either way. For the gap between two scores it is ${raw(EXPR.diff)}: ${pts(s.diffSe, 2)}, a band of ${pts(s.diffBand, 1)}. A band of ${pts(EVAL.gapPoints, 0)} either way on one score would take ${fmtInt(s.nForOnePoint)} questions (our arithmetic).</p>`,
      `<p>We checked the formula against measured numbers. Madaan et al. report a per-model ${EVAL.level}% confidence interval, averaged over their checkpoints, of ${hella.ci} points for HellaSwag and ${copa.ci} for COPA; our formula's ${EVAL.level}% half-width gives ${f2(hella.ours)} and ${f2(copa.ours)}. They are close, so we read their figure as a half-width (our reading); we did not check their code. Scoring both arms on the same questions (a <b>paired</b> comparison) makes the gap tighter, since "${say('paired')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'A one-point gap on a thousand questions is well inside the noise of the questions alone.' },
    changes: [['+', 'a standard error on every score']], metrics: chips(`${pts(s.band, 1)} on a score`, 'the question set', `${pts(s.diffBand, 1)} on a gap`),
    scene: () => barsCard(`${EVAL.level}% band, in points`, [
      { label: 'one score', v: s.band, text: `${s.band.toFixed(1)} pts`, color: COL.hit },
      { label: 'a gap', v: s.diffBand, text: `${s.diffBand.toFixed(1)} pts`, color: COL.changed },
    ], `${pts(s.diffBand, 1)} on a gap`),
  },
  {
    short: 'Seed noise', chapter: 'concept', title: 'Noise two: the seed',
    body: [
      `<p>Even with the same questions, two runs of the same recipe differ. A <b>seed</b> is the number that sets the random start (the initial weights). Madaan et al. trained ten runs of a 7B model (Llama-2 shape, their own data mix), and say of them: "${say('seeds')}" And: "${say('seedTokens')}".</p>`,
      `<p>Their first results table lists the spread between the ten runs for each benchmark: ${raw(say('rowHella'))} and ${raw(say('rowCopa'))}. The seed spread (the fourth number in each row) is ${hella.seedSd} points for HellaSwag and ${copa.seedSd} for COPA, which has few questions. Their finding in general: "${say('seedBelow')}"</p>`,
      `<p>And their rule for ablations: "${say('seedWant')}" The playbook agrees, in softer words: "${say('reseed')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'A gap only counts if it is larger than the spread you get from rerunning the same recipe.' },
    changes: [['+', 'measure the seed spread first']], metrics: chips(`${hella.seedSd} to ${copa.seedSd} points`, 'same recipe', 'rerun to know'),
    scene: () => barsCard('Seed spread, ten 7B runs', s.cmp.map((m) => ({ label: m.name, v: m.seedSd, text: pc(m.seedSd, 2).replace('%', ''), color: COL.changed })), 'it varies by benchmark'),
  },
  {
    short: 'Toy A/B', chapter: 'concept', title: 'A toy: how often is the call wrong?',
    body: [
      `<p>Here are numbers for it. Two arms, A and B, scored in points of accuracy. Each run's score is the arm's true score plus a random seed shift with a spread of ${pts(TOY.seedSd, 1)}. That spread is our assumption, inside the range Madaan et al. measured; nothing here is a measurement. A gap for one run each has a spread of ${pts(s.oneRunSd, 2)}. We repeat each study ${fmtInt(TOY.runs)} times with seeded random numbers (the same in the Python cell).</p>`,
      `<p>First, make the two arms <i>identical</i>. With one seed each, B still looks better by at least ${pts(EVAL.gapPoints, 0)} in ${fmtInt(a0.looksWin)} of ${fmtInt(TOY.runs)} repeats (${pct(a0.looksWinP, 0)}). With ${a1.k} seeds each, in ${fmtInt(a1.looksWin)} (${pct(a1.looksWinP, 0)}).</p>`,
      `<p>Now make B truly ${pts(EVAL.gapPoints, 0)} better. With one seed each, B comes out ahead in ${pct(b0.bAheadP, 0)} of repeats; with ${b1.k} seeds, in ${pct(b1.bAheadP, 0)}. The ${EVAL.level}% band on the gap is ${raw(EXPR.band)}: ${pts(b0.half, 2)} for one seed and ${pts(b1.half, 2)} for ${b1.k}. A band of ${pts(EVAL.gapPoints, 0)} would take ${s.seedsNeeded} seeds an arm, which is rarely affordable (our arithmetic).</p>`,
    ],
    callout: { kind: 'warn', text: 'A change that does nothing often looks like a win when you run it once.' },
    changes: [['~', 'one run is a coin that leans']], metrics: chips(`${pts(TOY.seedSd, 1)} per run`, 'identical arms', `${pct(a0.looksWinP, 0)} fake wins`),
    scene: () => tableCard('Toy: identical arms vs a true gap', [['seeds', 14, 'start'], ['fake win', 230, 'end'], ['right call', 406, 'end']], [
      [String(a0.k), pct(a0.looksWinP, 0), pct(b0.bAheadP, 0)],
      [String(a1.k), pct(a1.looksWinP, 0), pct(b1.bAheadP, 0)],
    ], `${pct(a0.looksWinP, 0)} fake wins at one seed`, 0),
  },
  {
    short: 'Real gap', chapter: 'concept', title: 'How big a gap is real?',
    body: [
      `<p>The toy above used seed noise alone. A real comparison has both kinds. Madaan et al. set the two side by side: "${say('seedGround')}". Using our formula from the question-noise step and their measured seed spread, the seed variance is ${pct(s.seedShare[0].share, 0)} of the combined variance for ${hella.name} and ${pct(s.seedShare[1].share, 0)} for ${copa.name} (our arithmetic, treating their interval as a ${EVAL.level}% half-width). On both benchmarks the questions are the larger part.</p>`,
      `<p>The two add as variances, not as points. For a gap between two arms with k seeds each, the ${EVAL.level}% band is ${raw(EXPR.both)}. Seeds only shrink the first part. The second part, the question noise, does not change however many runs you train. In the toy, with ${fmtInt(EVAL.n)} questions and a seed spread of ${pts(TOY.seedSd, 1)}, the band is ${pts(s.gapRows[0].both, 1)} for ${s.gapRows[0].k} seed, ${pts(s.gapRows[1].both, 1)} for ${s.gapRows[1].k} and ${pts(s.gapRows[2].both, 1)} for ${s.gapRows[2].k}. It cannot fall below ${pts(s.floor, 1)}, the question floor.</p>`,
      `<p>So a gap needs to be about as large as that band before it is real for new questions of the same kind (our reading). Two ways to lower the floor: more questions, or scoring both arms on the same questions, which is the paired comparison from that step. More seeds alone will not do it. The ${pts(EVAL.gapPoints, 0)} gap of the last step sits far below even the best row here.</p>`,
    ],
    callout: { kind: 'warn', text: 'Past a few seeds, a bigger gap needs more questions or a paired comparison, not more runs.' },
    changes: [['+', 'add seed and question noise as variances']], metrics: chips(`${pts(s.floor, 1)} floor`, 'questions and seeds', 'gap past the band'),
    scene: () => tableCard(`${EVAL.level}% band on a gap, in points (toy)`, [['seeds', 14, 'start'], ['seed only', 230, 'end'], ['plus questions', 406, 'end']],
      s.gapRows.map((g) => [String(g.k), g.seedOnly.toFixed(1), g.both.toFixed(1)]), `${pts(s.floor, 1)} floor from questions`, 0),
  },
  {
    short: 'Fixed', chapter: 'concept', title: 'What must stay fixed',
    body: [
      `<p>The playbook's rule: "${say('oneVar')}" If two things change and the score moves, you cannot say which did it, and they can cancel. In a made-up case, one change adds ${pts(CHANGES.one, 1)} and the other costs ${pts(Math.abs(CHANGES.two), 1)}: you see ${pts(s.net, 1)}, far inside the ${pts(s.oneRunSd, 2)} spread of a one-run gap. Both effects are hidden.</p>`,
      `<p>So hold fixed the data and its order, the token count, the learning-rate schedule, the seed handling, the evaluation, and the library version (the playbook adds that a small library update or a two-line commit can shift results). Also watch the <b>parameter count</b>. The playbook warns that "${say('tied')}". By our count that is ${fmtB(s.g4.total)} against ${fmtB(s.untied.total)}, ${pct(s.untiedMore, 0)} more. Swapping to full multi-head attention takes it to ${fmtB(s.mha.total)}, which the playbook's table lists as "${say('mhaRow')}".</p>`,
      `<p>When a change moves the size, you adjust something else to compensate, or you accept that you are testing two things. Say which.</p>`,
    ],
    callout: { kind: 'tip', text: 'Diff the two configs before you launch: exactly one line should differ, and the parameter counts should match.' },
    changes: [['+', 'one change per run'], ['~', 'match parameter counts']], metrics: chips('hidden by mixing', 'all but one setting', 'one cause'),
    scene: () => textCard('Keep these the same', [
      'data, its mix and its order',
      'the token count and schedule',
      'the seed handling',
      'the evaluation and its prompts',
      'the library version',
      'the parameter count',
    ], 'change exactly one thing'),
  },
  {
    short: 'Score', chapter: 'concept', title: 'Pick a score that can tell arms apart',
    body: [
      `<p>Loss is not enough on its own. The playbook gives two cases: "${say('wiki')}" And: "${say('tokenizer')}"</p>`,
      `<p>For downstream tasks (benchmarks the model answers after training), the playbook, citing FineTasks and FineWeb2, lists these checks:</p><ul><li>${say('mono')}</li><li>${say('lowNoise')}</li><li>${say('rank')}</li></ul>`,
      `<p>It also asks that scores sit above random guessing early in training. A benchmark that fails these will not tell two arms apart, however many questions it has. For how to choose and check evaluations, see lesson 2.22.</p>`,
    ],
    callout: { kind: 'insight', text: 'Choose scores by how they behave across seeds and training time, not by how famous they are.' },
    changes: [['+', 'check the score before the ablation']], metrics: chips('low across seeds', 'same score and prompts', 'stable ranking'),
    scene: () => textCard('A score worth using', [
      'rises as training goes on',
      'barely moves between seeds',
      'above random early',
      'keeps the order of the arms',
    ], 'trust the score first'),
  },
  {
    short: 'Cost', chapter: 'concept', title: 'The bill for asking',
    body: [
      `<p>Ablations cost real GPU time. The playbook's compute table for SmolLM3 has these rows: ${raw(say('costMain'))}, ${raw(say('costRows'))}, ${raw(say('costReset'))}, and ${raw(say('costTotal'))}. The reset row is ${RESET.a[0]} GPUs for ${RESET.a[1]} days plus ${RESET.b[0]} GPUs for ${RESET.b[1]} days, which is ${fmtInt(s.resetHours)} GPU-hours (our arithmetic, matching the table).</p>`,
      `<p>Their own sentence: "${say('costText')}" Our arithmetic from the table: ${fmtInt(s.abl)} GPU-hours is ${pct(s.ablShareMain, 1)} of the main run and ${pct(s.ablShareTotal, 1)} of the total. The playbook also notes about a reported training cost of a well-known model: "${say('deepseek')}" The hidden cost is the research.</p>`,
      `<p>So budget for the tests as well as the run (lesson 7.9 turns GPU-hours into money).</p>`,
    ],
    callout: { kind: 'warn', text: 'Plan the compute for the main run plus the ablations plus a buffer. The tests were more than half the main run.' },
    changes: [['+', 'ablations and debugging in the budget']], metrics: chips('—', 'the tests have a price', `${pct(s.ablShareMain, 0)} of the main run`),
    scene: () => tableCard('SmolLM3 compute, GPU-hours', [['phase', 14, 'start'], ['GPU-hours', 406, 'end']],
      COST.filter((c) => c.key !== 'total').map((c) => [c.label, fmtInt(c.hours)]), `${pct(s.ablShareMain, 0)} of the main run`, 1),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'An ablation you can trust',
    body: [
      `<p>Write the baseline config down and reuse it. Change one thing per run, and check that the parameter count did not move by accident. Rerun the baseline with another seed to learn the noise, and put a standard error on every score before you read a gap.</p>`,
      `<p>Use small runs to rule things out, and confirm anything that helps on a longer run, because rankings can flip as tokens grow. Pick scores that are steady across seeds and keep their order. Count the cost of the tests in the budget.</p>`,
      `<p>Next: how peak speed, utilisation and overhead turn FLOPs into GPU-hours and money (lesson 7.9).</p>`,
    ],
    callout: { kind: 'tip', text: 'One change, a known noise level, a longer confirm run, and the cost counted.' },
    changes: [['+', 'a way to read a small result']], metrics: chips('measure it', 'all but one', 'real or noise'),
    scene: () => textCard('Before you trust a result', [
      'one change per run',
      'noise measured, not guessed',
      'gap larger than the noise',
      'confirmed on a longer run',
    ], 'real or noise'),
  },
];

export const lesson = {
  id: 't7-ablation-design', number: '7.8', track: 'Track 7: Scaling laws and research method', section: 'Lessons',
  title: 'Ablation design',
  summary: 'What a small test can tell you about a big run, how noisy a run is, and what must stay fixed so that a gap means something.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '7.9 From FLOPs to dollars', nextHref: '#/7.9/1',
  metrics: [{ key: 'noise', label: 'Noise' }, { key: 'fixed', label: 'Fixed' }, { key: 'verdict', label: 'Verdict' }],
  legend: [],
  goals: [
    { text: 'What transfers from a small run, and what does not', step: 4 },
    { text: 'How big the noise is, from questions and from seeds', step: 8 },
    { text: 'What must stay fixed between two arms', step: 9 },
    { text: 'What the tests cost', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t7-ablation-design.py', import.meta.url), 'The baseline run\'s arithmetic, the noise in a score, a seeded A/B study with one and three seeds, two loss curves that cross, and the compute share of the tests. Change the seed spread, the number of questions or the curves and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t7-ablation-design/math.js'),
  },
};
