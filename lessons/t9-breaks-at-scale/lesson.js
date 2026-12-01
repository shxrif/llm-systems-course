// Lesson 9.19: What breaks at scale. Every fact comes from ./math.js; no number is typed here
// (tests/check-t9-breaks-at-scale.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, GPT2, QWEN, CHIN, LIEB, MMLU, TOY, PASSES, SOURCES, CHECKED, WORK, DEEPER, fmtInt, pct, f2, times,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), g = s.gpt2, qn = s.qwen, ch = s.chin, c = s.c;
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (size, cost, result) => ({ size: metric(size, 'the model'), cost: metric(cost, 'the price'), learn: metric(result, 'what it means') });
const first = (m) => m.name.split(' ')[0];

const steps = [
  {
    short: 'The question', chapter: 'problem', title: 'The method worked on a small model',
    body: [
      `<p>Lesson 9.17 followed one behaviour through ${GPT2.name}. The paper's own summary: "${say('ioi')}". ${GPT2.name} has ${EXPR.gpt2Heads} attention heads, so the circuit is a small slice of a model that a person can still hold in their head.</p>`,
      `<p>This lesson asks what happens when the same recipe meets a much bigger model. The authors of a study on a very large model put the gap like this: "${say('smallModels')}" The authors of a later method paper add: "${say('manual')}"</p>`,
      `<p>Our setup is mixed on purpose. The counts below use three real shapes: ${GPT2.name} (its config file), ${QWEN.name} (our running model, lesson 2.4) and ${CHIN.name} (the shape the Chinchilla study reports). The measurements come from published papers and we name each model beside each one. We ran no model here, and no GPU.</p>`,
    ],
    callout: { kind: 'insight', text: 'Circuit hunting was shown on a model with a small head count; the question is what grows when that count grows.' },
    changes: [['+', 'three model shapes to compare']], metrics: chips(GPT2.name, 'to be counted', 'what breaks'),
    scene: () => textCard('Circuit hunting, small to large', [
      'a circuit found in a small model',
      'the same recipe on a much bigger one',
      'what costs more, what gets harder',
      'what still works',
    ], 'what breaks'),
  },
  {
    short: 'Count parts', chapter: 'concept', title: 'More heads, and many more pairs of heads',
    body: [
      `<p>A circuit is a set of parts and the connections between them (lesson 9.18 asks how to check one). So the first thing that grows is the number of parts and, faster, the number of connections.</p>`,
      `<p>The shapes: ${EXPR.gpt2Heads}; ${EXPR.qwenHeads}; ${EXPR.chinHeads}. That is ${times(s.headsX)} more heads in ${QWEN.name} than in ${GPT2.name}, and ${times(s.chinHeadsX)} more in ${CHIN.name} (our arithmetic).</p>`,
      `<p>Now count connections. A head can feed any head in a later layer, so we count head pairs across layers: ${raw(FORMULA.edges)}. That gives ${fmtInt(g.edges)} for ${GPT2.name}, ${fmtInt(qn.edges)} for ${QWEN.name} and ${fmtInt(ch.edges)} for ${CHIN.name}. In ${QWEN.name} the pair count is ${times(s.edgesX)} the small model's while the head count is ${times(s.headsX)}: pairs grow with the square of the parts. Real circuit graphs also include MLPs and separate query, key and value inputs, so the true counts are larger still.</p>`,
    ],
    callout: { kind: 'insight', text: 'Heads grow with depth times width; the connections between them grow with the square.' },
    changes: [['+', `${QWEN.name}: ${fmtInt(qn.edges)} head pairs`]], metrics: chips(`${fmtInt(ch.heads)} heads`, `${fmtInt(ch.edges)} pairs`, 'square growth'),
    scene: () => tableCard('Heads and head pairs by model', [['model', 14, 'start'], ['heads', 250, 'end'], ['pairs', 406, 'end']],
      s.sizes.map((m) => [m.name, fmtInt(m.heads), fmtInt(m.edges)]), `${times(s.edgesX)} more pairs`, 2),
  },
  {
    short: 'Count passes', chapter: 'concept', title: 'Counting forward passes',
    body: [
      `<p>Activation patching (lesson 9.14) copies one part's value from a clean run into a run on a changed prompt and measures the output. Doing that for every head means one run per head, per prompt. The Kramár paper says it directly: "${say('sweepCost')}"</p>`,
      `<p>Our arithmetic with the paper's prompt count: ${raw(FORMULA.sweep)}. For ${CHIN.name}: ${EXPR.chinSweep}. For ${QWEN.name}: ${fmtInt(qn.sweep)}. For ${GPT2.name}: ${fmtInt(g.sweep)}. These count heads only, one patch each, and leave out MLPs, positions and the clean runs. The same paper says it can get far worse: "${say('millions')}"</p>`,
      `<p>There is a cheaper first look. Direct effect means how much one part pushes the final scores on its own. Our reading, from the study's note that each part's input is a sum of the outputs before it: the final scores are a sum of the parts (up to a scaling step), so one forward pass collects every part's direct push for a prompt. For the same prompt set: ${fmtInt(PASSES.direct)} passes for ${fmtInt(LIEB.prompts)} prompts, against ${fmtInt(ch.sweep)}. The price is what it leaves out, which later steps return to.</p>`,
    ],
    callout: { kind: 'warn', text: 'A patching sweep costs one run per part per prompt, so cost grows with the number of heads.' },
    changes: [['+', `${CHIN.name} sweep: ${fmtInt(ch.sweep)} patches`]], metrics: chips(`${fmtInt(ch.sweep)} patches`, `${fmtInt(PASSES.direct)} for direct`, 'a cheap first look'),
    scene: () => barsCard('One patch per head, for the same prompts', s.sizes.map((m, i) => ({ label: first(m), v: m.sweep, text: fmtInt(m.sweep), color: i === 2 ? COL.hit : COL.mixed })), 'patches grow with heads'),
  },
  {
    short: 'A shortcut', chapter: 'concept', title: 'A cheap approximation, and what it misses',
    body: [
      `<p>Attribution patching replaces the many patched runs with a gradient (the slope of the output with respect to each part), computed in one backward pass. The edge version is described as "${say('twoPasses')}" for every edge in the graph.</p>`,
      `<p>It is an approximation, and the papers measure how rough. The AtP* authors "${say('falseNeg')}". The edge paper checked the approximation on one small-model task, a docstring task: "${say('docstring')}" Its finding there: "${say('weakCorr')}"</p>`,
      `<p>Our reading: use the cheap score to build a shortlist, never as the final answer. A part the cheap score ranks low may still matter (a false negative), and a score that disagrees with real patching in a small model gives no reason to trust it more in a large one. Confirm the shortlist with real patching (lesson 9.14).</p>`,
    ],
    callout: { kind: 'tip', text: 'Screen with the cheap score, then confirm the shortlist with real patching.' },
    changes: [['~', 'approximate scores: shortlist, then confirm']], metrics: chips('all heads', 'a backward pass', 'false negatives'),
    scene: () => textCard('Two stages for a big model', [
      'cheap score for every part',
      'shortlist the top of the list',
      'real patching on the shortlist',
      'report what the screen can miss',
    ], 'screen, then confirm'),
  },
  {
    short: 'It worked', chapter: 'concept', title: 'The standard tools still found something in a very large model',
    body: [
      `<p>The Chinchilla study ran the standard tools on a very large model: "${say('layers')}" That is ${EXPR.chinNodes} parts (heads plus MLPs; our arithmetic). The task: multiple-choice questions from MMLU, where the model must name the letter of the right answer. The authors' summary: "${say('scales')}"</p>`,
      `<p>The direct effects, averaged over ${fmtInt(LIEB.prompts)} prompts, were uneven: "${say('tail')}" The paper: "${say('share')}" direct effect, taken over all nodes. Then: "${say('fortyFive')}"</p>`,
      `<p>Our arithmetic: ${fmtInt(LIEB.topNodes)} of ${fmtInt(c.nodes)} parts is ${pct(c.shareNodes)}. So a short list of parts carries most of the positive direct push. Two cautions from the same paper: the ${fmtInt(LIEB.sharePct)} per cent counts only positive direct effects, and the total effect needs its own test, which the next steps take up.</p>`,
    ],
    callout: { kind: 'insight', text: 'The recipe does run on a very large model: a short list of parts stands out, with a long tail behind.' },
    changes: [['+', `${fmtInt(LIEB.topNodes)} of ${fmtInt(c.nodes)} parts stand out`]], metrics: chips(`${fmtInt(c.nodes)} parts`, `${fmtInt(LIEB.topNodes)} stand out`, pct(c.shareNodes)),
    scene: () => tableCard(`${CHIN.name}: direct effect, one task`, [['item', 14, 'start'], ['count', 406, 'end']], [
      ['parts in all', fmtInt(c.nodes)],
      ['parts that stand out', fmtInt(LIEB.topNodes)],
      ['of them, heads', fmtInt(LIEB.topHeads)],
      ['of them, MLPs', fmtInt(LIEB.topMlps)],
      ['share of all parts', pct(c.shareNodes)],
    ], 'a short list stands out', 4),
  },
  {
    short: 'Needs scale', chapter: 'concept', title: 'Some tasks exist only in the large model',
    body: [
      `<p>Why not study the behaviour in a smaller model? Because the behaviour may not be there. The Chinchilla paper picked this task partly for that reason: "${say('emerges')}" Its own footnote adds a caveat: "${say('rareNote')}" The paper's accuracy table gives five-shot MMLU accuracy for three sizes, scored by the answer's letter or by its text: "${say('tableRow')}" and "${say('onlyBig')}"</p>`,
      `<p>Read the letter column: ${fmtInt(MMLU[1].label)} per cent at the middle size, ${fmtInt(MMLU[2].label)} at the largest, a jump of ${fmtInt(s.mmluJump)} points (our arithmetic). The middle model does better when scored by the answer text (${fmtInt(MMLU[1].text)}) than by the letter (${fmtInt(MMLU[1].label)}). The authors read this as: "${say('lacks')}"</p>`,
      `<p>The consequence for circuit hunting: you cannot always practise on a small copy. The ability you want to explain may need the size where the search is dearest.</p>`,
    ],
    callout: { kind: 'insight', text: 'If a skill appears only at large size, a small model cannot stand in for it.' },
    changes: [['~', 'the task cannot be moved to a small model']], metrics: chips(`${CHIN.name}`, 'no small stand-in', `${fmtInt(MMLU[2].label)}% by letter`),
    scene: () => barsCard('Accuracy when scoring by the letter', MMLU.map((m, i) => ({ label: `${m.b}B model`, v: m.label, text: `${m.label}%`, color: i === 2 ? COL.hit : COL.mixed })), 'skill appears with size'),
  },
  {
    short: 'Not total', chapter: 'concept', title: 'Direct is not total, and parts cover for each other',
    body: [
      `<p>Total effect means what changes at the end when you swap one part, including everything downstream. In the Chinchilla study the two measures did not line up: "${say('trackOnly')}" The authors list one reason among their limits: "${say('compensates')}"</p>`,
      `<p>That is the Hydra effect, studied on Chinchilla ${MMLU[1].b}B, a mid-size model of the same family: "${say('hydra')}" The authors' framing: "${say('repair')}"</p>`,
      `<p>A circuit search that ablates one part at a time reads such a part as unimportant, because the answer survives. Our reading: the bigger the model, the more room there is for backups, so single-part tests undercount. The next step builds a small toy to show the size of the effect.</p>`,
    ],
    callout: { kind: 'warn', text: 'Zero effect from removing one part does not mean the part is unused.' },
    changes: [['~', 'single-part tests can miss backups']], metrics: chips('one part out', 'others make up', 'looks unimportant'),
    scene: () => textCard('Why one-at-a-time tests undercount', [
      'remove one head: answer survives',
      'another part makes up the effect',
      'the head looks unimportant',
      'remove the whole group instead',
    ], 'backups hide parts'),
  },
  {
    short: 'Redundancy toy', chapter: 'concept', title: 'A toy: groups of heads that share one job',
    body: [
      `<p>Here is a toy, our own and not a measurement of any model. One job needs a total strength of ${fmtInt(TOY.need)}. A group of r heads shares it, and each head has a strength drawn between ${fmtInt(TOY.lo)} and ${fmtInt(TOY.lo + TOY.span - 1)} (random numbers from the same Park-Miller rule as the Python cell, seed ${fmtInt(TOY.seed)}; groups too weak to do the job are redrawn). We remove one head at a time and call a head "flagged" if the job then fails. Over ${fmtInt(TOY.groups)} groups for each r:</p>`,
      `<p>With one head per job, ${pct(s.toy[0].flaggedShare, 0)} of heads are flagged. With two, ${pct(s.toy[1].flaggedShare)}. With three, ${pct(s.toy[2].flaggedShare)}. With four, ${pct(s.toy[3].flaggedShare)}. With ${fmtInt(s.toy[4].r)}, ${pct(s.toy[4].flaggedShare)}: single-head ablation finds nothing, although every one of those groups does a real job.</p>`,
      `<p>To break a ${fmtInt(s.toy[4].r)}-head job you have to remove ${f2(s.toy[4].meanRemoval)} heads together on average, and the number of ways to pick that many heads out of a real model is huge. This toy has plain redundancy only. The self-repair of the previous step makes a single-head test blind in the same way, and works across layers.</p>`,
    ],
    callout: { kind: 'insight', text: 'The more heads share a job, the fewer single-head tests show it, and the larger the set you must remove together.' },
    changes: [['+', `${fmtInt(s.toy[4].r)} per job: ${pct(s.toy[4].flaggedShare, 0)} flagged`]], metrics: chips('toy, seeded', `${fmtInt(s.toy[4].r)} per job`, `${pct(s.toy[4].flaggedShare, 0)} flagged`),
    scene: () => barsCard('Heads flagged by removing one at a time', s.toy.map((t, i) => ({ label: `${t.r} per job`, v: t.flaggedShare, text: pct(t.flaggedShare), color: i === 0 ? COL.hit : COL.mixed })), 'one at a time stops working'),
  },
  {
    short: 'Messier', chapter: 'concept', title: 'What a part means gets messier too',
    body: [
      `<p>Finding the parts is half of it. The Chinchilla authors then studied what the "correct letter" heads compute, and report: "${say('messy')}" Their summary of the whole study: "${say('noisy')}" And a plain remark on cost to people: "${say('labour')}"</p>`,
      `<p>Features are the other route (sparse autoencoders, lesson 9.12). The OpenAI scaling paper notes: "${say('saeBig')}" Its largest run: "${say('saeGpt4')}" (that is its report on a GPT-4 model, which we cannot inspect ourselves).</p>`,
      `<p>Our reading: a dictionary with millions of entries cannot be checked entry by entry by a person, so the checks have to be automated tests, and the failure modes of lesson 9.12 still apply to each entry.</p>`,
    ],
    callout: { kind: 'warn', text: 'More parts and more features means more things to check, and the checking is still mostly by people.' },
    changes: [['~', 'reading each part takes people and time']], metrics: chips('big dictionary', 'checks by hand', 'noisy readings'),
    scene: () => tableCard('What each route costs at scale', [['route', 14, 'start'], ['what grows', 406, 'end']], [
      ['patching sweep', 'runs per part'],
      ['cheap screen', 'false negatives'],
      ['single ablations', 'hidden backups'],
      ['feature dictionary', 'entries to check'],
    ], 'every route has a price', 1),
  },
  {
    short: 'Other answer', chapter: 'concept', title: 'One other answer: change the model',
    body: [
      `<p>If big dense models are hard to read, train models that are easier to read. A recent paper from OpenAI tries this: "${say('sparseWhy')}" Sparse here means most weights are exactly zero, so each neuron has only a few connections.</p>`,
      `<p>The reported trade: "${say('sparseTrade')}" And the limit the authors state themselves: "${say('sparseLimit')}"</p>`,
      `<p>Our reading: this does not read a model like ${QWEN.name}. It makes a smaller model that is easier to read, at a cost in capability. The authors also note: "${say('sparseDense')}" That is early work, so we state it as a direction, not a method you can use today on a large model.</p>`,
    ],
    callout: { kind: 'tip', text: 'Making models easier to read is a real route, but today it works on small models.' },
    changes: [['+', 'sparse weights: easier circuits, less capability']], metrics: chips('trained sparse', 'less capability', 'small models so far'),
    scene: () => textCard('Change the model, not the tools', [
      'most weights set to zero',
      'each neuron has few connections',
      'circuits are small and readable',
      'costs capability; small models so far',
    ], 'train to be readable'),
  },
  {
    short: 'What to claim', chapter: 'result', title: 'What you can claim about a big model',
    body: [
      `<p>What breaks: the number of parts and pairs of parts, the number of runs, the reliability of one-at-a-time tests, and the number of readings that need a person. What did not break: the standard tools ran on a ${CHIN.name} model and found a short list of parts for one task.</p>`,
      `<p>So a fair claim about a big model sounds like this: for this task and this prompt set, these parts carry this share of the effect, measured by this method, with these checks for backups. It does not say that the list is complete, or that the same parts do the job on other prompts.</p>`,
      `<p>Next: what interpretability has been used for on large models so far, and what not yet (lesson 9.20).</p>`,
    ],
    callout: { kind: 'tip', text: 'Say the task, the prompts, the method and the checks beside every circuit claim on a big model.' },
    changes: [['+', 'a way to word a claim about a big model']], metrics: chips('big model', 'plan the search', 'claim narrowly'),
    scene: () => textCard('A claim about a big model names', [
      'the model and the task',
      'the prompts used',
      'the method and its limits',
      'the checks for backups',
    ], 'claim narrowly'),
  },
];

export const lesson = {
  id: 't9-breaks-at-scale', number: '9.19', track: 'Track 9: Interpretability', section: 'Lessons',
  title: 'What breaks at scale',
  summary: 'Why does circuit hunting get harder on big models? Count the parts and runs, watch a toy hide heads from one-at-a-time tests, and read what a study on a very large model found.',
  minutes: 16, // reading time: our estimate, the one number not computed
  level: 'Advanced', nextLesson: '9.20 What it has been used for', nextHref: '#/9.20/1',
  metrics: [{ key: 'size', label: 'Model' }, { key: 'cost', label: 'Price' }, { key: 'learn', label: 'Means' }],
  legend: [],
  goals: [
    { text: 'Count parts, pairs and runs', step: 2 },
    { text: 'Screen cheaply, confirm with real patching', step: 4 },
    { text: 'Why one-at-a-time tests miss backups', step: 8 },
    { text: 'Word a claim about a big model', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t9-breaks-at-scale.py', import.meta.url), 'The counts for three model sizes and the redundancy toy. Change the number of prompts, the strengths or the seed and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t9-breaks-at-scale/math.js'),
  },
};
