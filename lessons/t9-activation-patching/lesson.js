// Lesson 9.14: activation patching. Every fact comes from ./math.js; no number is typed here
// (tests/check-t9-activation-patching.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, GATE, SWEEP, PROB, GPT2, SWEEPCOST, SOURCES, CHECKED, WORK, DEEPER, sc, pt, fmtInt,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), g = s.g, w = s.s, p = s.p, c = s.c;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'what is patched'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you learn') });
const row = (r) => [`${r.layer}[${r.idx}]`, sc(r.den), sc(r.noi)];

const steps = [
  {
    short: 'The question', chapter: 'problem', title: 'Switch it off, or swap it?',
    body: [
      `<p>A model answers a question correctly, and you want to know which part holds the fact it used. One way is to switch a part off: set a layer's output to zero and see whether the answer breaks (that is an <b>ablation</b>, lesson 9.13). If it breaks, the part mattered. But zero has no special meaning inside a model (the paper says: "${say('zeroMeaning')}"), and a break does not say what the part carried.</p>`,
      `<p>Activation patching asks a sharper question. Heimersheim and Nanda define it as: "${say('what')}" They set it against ablation: "${say('ablation')}"</p>`,
      `<p>We build the idea on two toys, because a toy lets you check every number: a three-node gate we wrote for this lesson, and the small network from lesson 9.2. Then we do the sum for a sweep over GPT-2 small. We ran no real model here. What the two papers found on real models is labelled as theirs.</p>`,
    ],
    callout: { kind: 'insight', text: 'Ablation removes a value. Patching swaps it for the value from another run, so the answer shows what that value carries.' },
    changes: [['+', 'a value from another run'], ['-', 'zero as the stand-in']], metrics: chips('one value', 'a second run', 'what it carries'),
    scene: () => textCard('Two ways to test one part', [
      'switch it off: the value is gone',
      'swap it: the value comes from another run',
      'the swap keeps everything else the same',
    ], 'swap, do not zero'),
  },
  {
    short: 'Three runs', chapter: 'concept', title: 'A clean run, a corrupted run, a patched run',
    body: [
      `<p>The procedure needs three runs of the model, each one a <b>forward pass</b> (one trip from input to output). Zhang and Nanda write that "${say('threeRuns')}": the first "${say('cleanRun')}", the second on the corrupted prompt, and the third "${say('patchRun')}".</p>`,
      `<p>The <b>clean</b> prompt is one the model answers correctly. The <b>corrupted</b> prompt is a close copy with one fact changed, so the model answers differently. A <b>cache</b> is the saved values of a run. The paper's reading of the result: "${say('restore')}"</p>`,
      `<p>The patched run is a forward hook of the kind from lesson 9.2: a function on one module that returns the saved value, which then replaces the module's output. In that lesson we patched one layer of a small network by hand. This lesson asks what to do with that move, and how to read it.</p>`,
    ],
    callout: { kind: 'tip', text: 'Three runs per patch: clean (save), corrupted (baseline), corrupted with one value replaced.' },
    changes: [['+', 'clean run and its cache'], ['+', 'corrupted baseline'], ['~', 'patched run']], metrics: chips('one component', 'a hook', 'how far it moves'),
    scene: () => textCard('One patch, three runs', [
      'first: run the clean prompt, save values',
      'second: run the corrupted prompt, note output',
      'third: corrupted prompt, one value replaced',
      'compare the third with the first two',
    ], 'copy one value'),
  },
  {
    short: 'The pair', chapter: 'concept', title: 'The two prompts decide what you find',
    body: [
      `<p>A patching result is about the difference between your two prompts and nothing else. Heimersheim and Nanda put it this way: "${say('sensitivity')}". So you choose the pair for the question you have. They use the sentence "John and Mary went to the store. John gave a bottle of milk to", where the model should say Mary (the indirect object, the person who receives the milk).</p>`,
      `<p>Swap one name and the pair shows where the model keeps name values. Swap which name is the receiver and it shows the value and the position of the receiver. Replace all the names and, the paper says, it helps find and confirm all the relevant components. Their advice for a first search: "${say('narrow')}".</p>`,
      `<p>There are two ways to make the corrupted prompt. <b>Symmetric token replacement</b> (STR) swaps the key words for related ones (the paper's example is The Eiffel Tower to The Colosseum). <b>Gaussian noise</b> (GN) adds a large amount of random noise to the embeddings, the number vectors that stand for the key words. Zhang and Nanda write: "${say('gn')}" and "${say('str')}".</p>`,
    ],
    callout: { kind: 'warn', text: 'Say in words what the pair changes and what it leaves alone; the result is only about that difference.' },
    changes: [['~', 'the pair sets the question']], metrics: chips('two prompts', 'one change each', 'a narrow question'),
    scene: () => tableCard('What each corruption traces', [['corrupted prompt', 14, 'start'], ['finds', 406, 'end']], [
      ['swap one name', 'where names live'],
      ['swap who receives', 'value and position'],
      ['change every name', 'all the parts'],
    ], 'one change per pair', 0),
  },
  {
    short: 'The score', chapter: 'concept', title: 'Turn the output into one number',
    body: [
      `<p>The output of a language model is a score for every possible next word, called a <b>logit</b> (before the scores are turned into probabilities). A common metric, and the one these papers favour, is the <b>logit difference</b>: the score of the right answer minus the score of the wrong one. Heimersheim and Nanda: "${say('logitDiff')}"</p>`,
      `<p>To compare patches, divide by the gap between the two baselines. For denoising the score is ${raw(EXPR.score)}. Zhang and Nanda describe the same scale: "${say('normal')}". The gate we build below makes this concrete. The clean run has a logit difference of ${g.and.clean} and the corrupted run ${g.and.corrupt}, on a scale we chose (${raw(EXPR.gateMap)}). A patch that changes nothing scores ${sc(g.and.den.a)}; one that brings the output to the clean value scores ${sc(g.and.den.c)}.</p>`,
      `<p>For noising (copy corrupted values into the clean run) the same idea is turned round: ${raw(EXPR.scoreNoise)}, the share of the behaviour that breaks.</p>`,
    ],
    callout: { kind: 'insight', text: 'Score = how much of the clean-to-corrupted gap the patch crosses.' },
    changes: [['+', 'logit difference'], ['+', 'a score from none to full']], metrics: chips('the output', 'two baselines', `${sc(g.and.den.a)} to ${sc(g.and.den.c)} scale`),
    scene: () => tableCard('Our gate: the two ends of the scale', [['run', 14, 'start'], ['logit difference', 406, 'end']], [
      ['clean run', String(g.and.clean)],
      ['corrupted run', String(g.and.corrupt)],
      ['score of the clean end', sc(g.and.den.c)],
      ['score of the corrupted end', sc(g.and.den.a)],
    ], 'a score for each patch', 0),
  },
  {
    short: 'Two directions', chapter: 'concept', title: 'Denoising and noising answer different questions',
    body: [
      `<p>You can copy in either direction. <b>Denoising</b> copies a clean value into the corrupted run. <b>Noising</b> copies a corrupted value into the clean run. The paper's wording for the two: "${say('denoise')}" and "${say('noise')}"</p>`,
      `<p><b>Sufficient</b> means: this value alone is enough to bring the behaviour back. <b>Necessary</b> means: without the clean value the behaviour is lost. Neither implies the other. The paper warns that "${say('mirrors')}".</p>`,
      `<p>So a sweep in one direction gives you half a picture. The next two steps show the gap on a case small enough to check by hand.</p>`,
    ],
    callout: { kind: 'tip', text: 'Denoising: is this value enough to fix the answer? Noising: does losing it break the answer?' },
    changes: [['+', 'denoising: clean into corrupt'], ['+', 'noising: corrupt into clean']], metrics: chips('either direction', 'a second sweep', 'enough or needed'),
    scene: () => textCard('Which question each direction asks', [
      'denoise: run corrupt, put clean value in',
      'it asks: was this value enough?',
      'noise: run clean, put corrupt value in',
      'it asks: was this value needed?',
    ], 'enough or needed'),
  },
  {
    short: 'An AND gate', chapter: 'concept', title: 'A gate where both inputs are needed',
    body: [
      `<p>The first paper has a hypothetical circuit of three components, A, B and C, where only C reaches the output. We built it in code with each node as a module and the patch as a forward hook (lesson 9.2). Inputs a and b are ${raw(EXPR.gateClean)} in the clean run and ${raw(EXPR.gateCorrupt)} in the corrupted run. The AND gate is ${raw(EXPR.gateAnd)}: c is on only when both inputs are on.</p>`,
      `<p>We ran every patch in both directions (our arithmetic). Denoising scored a ${sc(g.and.den.a)}, b ${sc(g.and.den.b)}, c ${sc(g.and.den.c)}. Noising scored a ${sc(g.and.noi.a)}, b ${sc(g.and.noi.b)}, c ${sc(g.and.noi.c)}. The paper predicts the same pattern: "${say('andDen')}" and "${say('andNoi')}"</p>`,
      `<p>Why: restoring a leaves b still corrupted, and the AND needs both. Breaking either input is enough to break the AND. Denoising found one node; noising found all three.</p>`,
    ],
    callout: { kind: 'warn', text: 'Where inputs are all needed, denoising reports only the last node; noising reports every input.' },
    changes: [['~', 'denoising: only c'], ['+', 'noising: a, b and c']], metrics: chips('three nodes', 'both directions', 'noising finds more'),
    scene: () => tableCard('AND gate: score of each patch', [['node', 14, 'start'], ['denoise', 270, 'end'], ['noise', 406, 'end']], [
      ['a', sc(g.and.den.a), sc(g.and.noi.a)],
      ['b', sc(g.and.den.b), sc(g.and.noi.b)],
      ['c', sc(g.and.den.c), sc(g.and.noi.c)],
    ], 'noising finds more', 2),
  },
  {
    short: 'An OR gate', chapter: 'concept', title: 'A gate where either input will do',
    body: [
      `<p>Now change the rule to an OR: ${raw(EXPR.gateOr)}. Same inputs, same hooks. Denoising scored a ${sc(g.or.den.a)}, b ${sc(g.or.den.b)}, c ${sc(g.or.den.c)}. Noising scored a ${sc(g.or.noi.a)}, b ${sc(g.or.noi.b)}, c ${sc(g.or.noi.c)} (our arithmetic). The directions have swapped roles. The paper: "${say('orNoi')}".</p>`,
      `<p>This is the shape of a backup. If two parts can each do the job, removing one does little because the other still works. We checked this with a plain ablation of a in the clean run: the OR gate lost ${sc(g.or.zeroA)} of its behaviour, the AND gate ${sc(g.and.zeroA)}. The paper describes the real version in the IOI circuit (the set of attention heads, small parallel units inside a layer, that a model uses for the name task above): "${say('backup')}"</p>`,
      `<p>A gate with two inputs is far simpler than a model. In a real one the structure is not known in advance, which is why the paper advises running both directions.</p>`,
    ],
    callout: { kind: 'warn', text: 'If a backup exists, noising or ablating one part can look harmless; denoising may still show it.' },
    changes: [['~', 'noising: only c'], ['+', 'denoising: a, b and c']], metrics: chips('three nodes', 'both directions', 'denoising finds more'),
    scene: () => tableCard('OR gate: score of each patch', [['node', 14, 'start'], ['denoise', 270, 'end'], ['noise', 406, 'end']], [
      ['a', sc(g.or.den.a), sc(g.or.noi.a)],
      ['b', sc(g.or.den.b), sc(g.or.noi.b)],
      ['c', sc(g.or.den.c), sc(g.or.noi.c)],
    ], 'denoising finds more', 2),
  },
  {
    short: 'A sweep', chapter: 'concept', title: 'A sweep on the lesson 9.2 network',
    body: [
      `<p>The paper's exploratory mode is: "${say('exploratory')}" We did the smallest version. Our metric is ${raw(EXPR.netLD)} on the network from lesson 9.2, for the clean input ${raw(EXPR.cleanIn)} and the corrupted input ${raw(EXPR.corruptIn)}. The baselines are ${w.clean} and ${w.corrupt}: a gap of ${w.gap} (${raw(EXPR.gapSum)}). We patched each of the ${SWEEP.layers.length} layers' ${s.width} outputs one at a time, in both directions.</p>`,
      `<p>The scores are not a tidy scale from none to full. ${w.over} of ${w.rows.length} neurons scored above ${sc(g.and.den.c)} in at least one direction, ${w.under} scored below ${sc(g.and.den.a)}, and ${w.zero} did nothing. The largest was l1[${w.hi.idx}] at ${sc(w.hi.den)}, the smallest l1[${w.lo.idx}] at ${sc(w.lo.den)}. Patching all of l2 scored ${sc(w.l2All.den)}, not ${sc(g.and.den.c)}, because l1's corrupted output still reaches the output along the skip (the path that adds a layer's input straight to its output). (Our arithmetic; our reading of why: one value can move the metric by more than the whole gap between the two inputs, and other parts pull the opposite way in the real run.)</p>`,
      `<p>Negative scores are the paper's "negative components": "${say('negative')}". Only ${w.differ} of the ${w.rows.length} neurons gave a different score in the two directions here; l2's output goes straight into a linear last layer, so patching one l2 neuron gives the same score in both directions (our reading). The gates show the case where they differ most.</p>`,
    ],
    callout: { kind: 'insight', text: 'A score above full or below none is a result: that part pushes the metric more than the inputs differ, or the opposite way.' },
    changes: [['+', 'scores outside none-to-full'], ['~', 'singles do not add to the whole']], metrics: chips('each neuron', `${w.rows.length} neurons`, `${w.over} over, ${w.under} under`),
    scene: () => tableCard('Toy network: score of each neuron', [['neuron', 14, 'start'], ['denoise', 270, 'end'], ['noise', 406, 'end']], w.rows.map(row), 'scores leave the scale', 2),
  },
  {
    short: 'The metric', chapter: 'concept', title: 'The same patch looks different under another metric',
    body: [
      `<p>Probability is the other obvious metric, and it behaves differently. The paper's example: "${say('probNonlinear')}". We worked it for two candidate answers only (our simplification), where the right answer's probability is ${raw(EXPR.sig)} of the logit difference x. A patch that adds ${PROB.add} logit points from a start of ${PROB.lowBase} moves the probability from ${pt(p.lowFrom)} to ${pt(p.lowTo)} percent, ${pt(p.low)} points. From a start of ${PROB.highBase} it moves from ${pt(p.highFrom)} to ${pt(p.highTo)} percent, ${pt(p.high)} points. Same patch, nearly four times the apparent size.</p>`,
      `<p>Zhang and Nanda: "${say('probAvoid')}" Logit difference has its own trap, which Heimersheim and Nanda name: "${say('falsePos')}." So check the two logits on their own for the parts that score high.</p>`,
    ],
    callout: { kind: 'tip', text: 'Use the logit difference, then look at each logit alone before you believe a high score.' },
    changes: [['~', 'probability: size depends on start'], ['+', 'check each logit alone']], metrics: chips('same patch', 'two metrics', `${pt(p.low)} or ${pt(p.high)} points`),
    scene: () => barsCard('Same patch, probability gain in points', [
      { label: 'low start', v: p.low, text: pt(p.low), color: COL.mixed },
      { label: 'even start', v: p.high, text: pt(p.high), color: COL.hit },
    ], 'same patch, two sizes'),
  },
  {
    short: 'The cost', chapter: 'concept', title: 'What a full sweep costs',
    body: [
      `<p>Each patch is one more forward pass, and a sweep patches every component at every position. For GPT-2 small, ${GPT2.layers} layers and ${GPT2.heads} heads per layer, from its config file. Take a prompt of ${SWEEPCOST.tokens} tokens (our choice).</p>`,
      `<p>Patching the residual stream at every layer and position: ${raw(EXPR.runs)} = ${fmtInt(c.resid)} patched runs. Patching every attention head (one of the parallel attention units in a layer) at every position (${FORMULA.sweep}): ${raw(EXPR.headRuns)} = ${fmtInt(c.heads)} patched runs. Add the ${SWEEPCOST.base} baseline runs and the total is ${fmtInt(c.all)} forward passes for one prompt pair (our arithmetic; we timed nothing). A real study runs many pairs.</p>`,
      `<p>That is why the first paper says to start coarse: "${say('lowGran')}". It also names a fast approximation for large models, attribution patching, which we did not test.</p>`,
    ],
    callout: { kind: 'tip', text: 'Start with the residual stream, narrow down, and only then patch heads one by one.' },
    changes: [['+', `${fmtInt(c.resid)} coarse patches`], ['~', `${fmtInt(c.heads)} fine patches`]], metrics: chips('GPT-2 small', `${fmtInt(c.all)} runs`, 'coarse first'),
    scene: () => barsCard('Patched runs for one prompt', [
      { label: 'residual', v: c.resid, text: fmtInt(c.resid), color: COL.hit },
      { label: 'every head', v: c.heads, text: fmtInt(c.heads), color: COL.changed },
    ], 'fine costs more'),
  },
  {
    short: 'Limits', chapter: 'concept', title: 'What a patching result does not say',
    body: [
      `<p>Three limits the authors state. First, scope: "${say('scope')}". A result on one pair of prompts says nothing about a different kind of prompt. Second, size: "${say('minimal')}" A part can be sufficient without being the smallest set that is. Third, joint effects: when a window of several layers is patched together, the effect belongs to the whole window, and Zhang and Nanda write that "${say('window')}".</p>`,
      `<p>And a patch only reaches what its hook can reach: one module's output (lesson 9.2). It does not say <i>which route</i> the effect took from that module to the output. Lesson 9.15 patches single paths for that, and lesson 9.18 tests whether a claimed circuit holds up.</p>`,
    ],
    callout: { kind: 'warn', text: 'A patching score is evidence about one pair of prompts and one metric, not a proof of what the part does.' },
    changes: [['~', 'about this prompt pair only']], metrics: chips('a result', 'one pair, one metric', 'evidence, not proof'),
    scene: () => textCard('What one patching result can claim', [
      'a part matters for the change between two prompts',
      'not that it matters for other prompts',
      'not that it is the smallest set',
      'not which route its effect takes',
    ], 'evidence, not proof'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'Pair, metric, both directions',
    body: [
      `<p>Choose a pair of prompts that differs in one thing, and say what it changes. Record the logit difference for the clean and corrupted runs. Patch one component at a time, in both directions, and score each patch on the scale between the two baselines. Read scores above full and below none as results. Check each logit alone before trusting a high score.</p>`,
      `<p>Run it with an eye on cost: coarse parts first, then finer. And keep the claim small. It is about this pair, this metric and these components.</p>`,
      `<p>Next: path patching, which patches one route between two components so that you can say which way an effect travels.</p>`,
    ],
    callout: { kind: 'tip', text: 'Both directions, a metric you can explain, a claim no bigger than the pair of prompts.' },
    changes: [['+', 'pair'], ['+', 'metric'], ['+', 'both directions']], metrics: chips('any component', 'one run per patch', 'a score per part'),
    scene: () => textCard('Activation patching in four lines', [
      'a pair of prompts that differs in one thing',
      'logit difference between the two baselines',
      'denoise and noise, one component at a time',
      'a claim about this pair and no more',
    ], 'pair, metric, directions'),
  },
];

export const lesson = {
  id: 't9-activation-patching', number: '9.14', track: 'Track 9: Interpretability', section: 'Lessons',
  title: 'Activation patching',
  summary: 'How copying one value from a clean run into a corrupted run (or the other way round) shows what that value carries, scored on two toys: a gate where denoising and noising disagree, and a small network where scores leave the scale; plus the cost of a full sweep on GPT-2 small.',
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '9.15 Path patching', nextHref: '#/9.15/1',
  metrics: [{ key: 'where', label: 'Patches' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Tells you' }],
  legend: [],
  goals: [
    { text: 'The three runs and what a patch changes', step: 2 },
    { text: 'The score, and why the prompt pair matters', step: 4 },
    { text: 'Denoising against noising, on an AND and an OR gate', step: 7 },
    { text: 'Metric pitfalls, the cost of a sweep, and the limits', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t9-activation-patching.py', import.meta.url), 'A three-node gate and the small network from lesson 9.2, patched in both directions and scored, then the probability example and the cost of a sweep. Change the gate rule, the inputs or the prompt length and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t9-activation-patching/math.js'),
  },
};
