// Lesson 8.23: merging models. Every fact comes from ./math.js; no number is typed here
// (tests/check-t8-merging-models.mjs fails if one is).
import {
  story, quiz, say, TOY, NET, PUB, CFG, EXPR, FORMULA, CMD, SOURCES, CHECKED, WORK, DEEPER, MERGEKIT_VERSION, fmtInt, pct, f1, f2, f3,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const qt = (k) => `"${esc(say(k))}"`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (setup, a, b, sa = 'skill A', sb = 'skill B') => ({ setup: metric(setup, 'where'), a: metric(a, sa), b: metric(b, sb) });
const R = s.by;
const GB = (x) => `${f1(x)} GB`;
const rowOf = (r) => [r.label, f2(r.a), f2(r.b)];

const steps = [
  {
    short: 'The goal', chapter: 'problem', title: 'Two fine-tunes of one base, and you want one model',
    body: [
      `<p>Suppose Qwen3-8B, the model we have used in this course, is fine-tuned twice from the same checkpoint: one team does skill A, another does skill B. You want one model that does both. The usual route is to mix the data and train again (lesson 8.6 shows what that can cost in forgetting). <b>Merging</b> is the other route: combine the finished weights with arithmetic, with no training run.</p>`,
      `<p>The Hugging Face Smol Training Playbook lists it in its post-training part: ${qt('smol')} We could not find a merging chapter on the saved page, so this lesson rests on the papers and the toolkit, not on that playbook. The DARE paper states the claim in one line: ${qt('dareNoGpu')}</p>`,
      `<p>We use two things. Our own toy: ${TOY.n} weights and two skills, computed here, not measured on any real model. And published results, each with its setup named. We did not merge any real model and ran nothing on a GPU. Each step adds one idea: task vectors, averaging, adding with a scale, the shared base, interference, TIES, DARE, then what a merge costs.</p>`,
    ],
    callout: { kind: 'insight', text: 'A merge is arithmetic on finished weights. It needs no new training run, but it needs a shared starting point.' },
    changes: [['+', 'one model with two skills'], ['-', 'no new training run']], metrics: chips('Qwen3-8B, two tunes', 'skill A', 'skill B', 'wanted', 'wanted'),
    scene: () => tableCard('The goal', [['model', 14, 'start'], ['skills it has', 406, 'end']], [
      ['base', 'neither'],
      ['fine-tune A', 'skill A'],
      ['fine-tune B', 'skill B'],
      ['merged', 'both, we hope'],
    ], 'merge, do not retrain'),
  },
  {
    short: 'Task vectors', chapter: 'concept', title: 'A task vector is what fine-tuning changed',
    body: [
      `<p>Fine-tuning moves every weight a little. A <b>task vector</b> is that movement, written down. The task arithmetic paper defines it: ${qt('taDef')} In symbols of our own: ${raw(EXPR.taskVector)}.</p>`,
      `<p>The paper adds that ${qt('taDir')} Merging works on these differences, not on the raw weights. The merged model is ${raw(EXPR.merged)}.</p>`,
      `<p>Our toy has ${TOY.n} weights. Skill A needs ${s.supSize} of them changed by ${TOY.a}, in a random direction for each. Skill B needs another ${s.supSize}, and ${s.overlap} weights are needed by both. Fine-tuning also drifts every weight by a random amount up to ${TOY.noise}. Our score for a skill is ${raw(EXPR.gain)}. So ${f2(R.a.a)} means the skill is fully there, zero means no help, and a negative number means worse than the base.</p>`,
      `<p>Each fine-tune alone has its own skill, and does badly on the other: model A scores ${f2(R.a.b)} on skill B. Our reading: part of the reason is the ${s.overlap} shared weights, where the two fine-tunes mostly push in opposite directions.</p>`,
    ],
    callout: { kind: 'insight', text: 'Merging adds up differences from one base. It does not combine two unrelated sets of weights.' },
    changes: [['+', 'task vector = fine-tuned minus base']], metrics: chips('toy, two fine-tunes', `A alone ${f2(R.a.a)}`, `A alone ${f2(R.a.b)}`),
    scene: () => tableCard('Toy: each fine-tune alone', [['model', 14, 'start'], ['skill A', 280, 'end'], ['skill B', 406, 'end']], [rowOf(R.a), rowOf(R.b)], 'each is bad at the other job'),
  },
  {
    short: 'Average', chapter: 'concept', title: 'Averaging: the simplest merge',
    body: [
      `<p>The simplest merge averages the weights: ${raw(EXPR.average)}. mergekit's guide says the same: ${qt('mkLinear')} The model soups paper showed it pays off when the models are siblings: ${qt('soupBasin')} And it costs nothing at run time: ${qt('soupAbs')}</p>`,
      `<p>The published number (not ours): Wortsman et al. fine-tuned a ViT-G/14 (an image model pretrained on JFT-3B) on ImageNet with many hyperparameter settings. The best single model scored ${PUB.soup.best} accuracy (the share of images whose top guess is right, in percent). The paper's greedy soup rule: ${qt('soupGreedy')} Its soup scored ${PUB.soup.soup}, a gain of ${f2(s.soupLift)} points. That is one image task with many models for the same job, not two skills.</p>`,
      `<p>Our toy has two different skills, so here an average is the sum of the task vectors with each cut to one half. Skill A scores ${f2(R.avg.a)} and skill B ${f2(R.avg.b)}. Each is far from ${f2(R.a.a)}, the score of the model built for it. Our reading: averaging two different skills halves each change.</p>`,
    ],
    callout: { kind: 'warn', text: 'Averaging siblings made for one job helps. Averaging models for two jobs shrinks both.' },
    changes: [['+', 'no training and no extra cost at run time'], ['-', 'each skill is diluted']], metrics: chips('toy, average', `A ${f2(R.avg.a)}`, `B ${f2(R.avg.b)}`),
    scene: () => tableCard('Toy: average of A and B', [['model', 14, 'start'], ['skill A', 280, 'end'], ['skill B', 406, 'end']], [rowOf(R.a), rowOf(R.b), rowOf(R.avg)], 'half of each', 2),
  },
  {
    short: 'Add and scale', chapter: 'concept', title: 'Adding the task vectors, with a scale',
    body: [
      `<p>Instead of averaging, add the task vectors and multiply the sum by a <b>scale</b> (a single number, often called lambda): ${raw(FORMULA.merge)}. The paper chooses the scale on a held-out set: ${qt('taValid')}</p>`,
      `<p>Published, with its setup: the paper starts from CLIP image models fine-tuned on eight image tasks, and ${qt('taNorm')} Result: ${qt('taPair')} With every task vector available, ${qt('taAll')}</p>`,
      `<p>Why can adding work? The paper's guess: ${qt('taOrtho')} In our toy the two vectors share only ${s.overlap} weights.</p>`,
      `<p>Our scale sweep (the toy has no held-out set, so we pick the scale on its own score, which flatters the result): scale one scores ${f2(R.sum.a)} and ${f2(R.sum.b)}. The best scale, ${f1(R.ta.lam)}, scores ${f2(R.ta.a)} and ${f2(R.ta.b)}. Our reading: past a point the shared weights get changed twice and the drift of the other vector adds up, so a scale under one is better.</p>`,
    ],
    callout: { kind: 'tip', text: 'Choose the scale on held-out tests for every skill, never on the same tests you report.' },
    changes: [['+', 'one number to tune'], ['-', 'needs held-out tests']], metrics: chips('toy, scale sweep', `best scale ${f1(R.ta.lam)}`, `mean ${f2(R.ta.mean)}`, 'our toy', 'both skills'),
    scene: () => tableCard('Toy: add the vectors, by scale', [['scale', 14, 'start'], ['skill A', 280, 'end'], ['skill B', 406, 'end']],
      s.lamCurve.filter((_, i) => i % 2 === 1).map((x) => [f1(x.lam), f2(x.a), f2(x.b)]), 'the best scale is not one', s.lamCurve.filter((_, i) => i % 2 === 1).findIndex((x) => x.lam === R.ta.lam)),
  },
  {
    short: 'Same start', chapter: 'concept', title: 'Why the models must share a base',
    body: [
      `<p>The task arithmetic paper says it twice. First: ${qt('taLimit')} And: ${qt('taInit')}</p>`,
      `<p>Why? A network's hidden units have no fixed order. Shuffle them, and the function stays the same. So two networks can compute the same thing with their units in different places. Averaging position by position then mixes unrelated units. We checked this with a tiny network (two inputs, ${NET.hidden} hidden units, one output, our own random weights): a copy with the hidden units shuffled differs from the original by ${f3(s.net.copy)} (mean squared output gap over ${NET.points} test inputs). The weight average of the two differs by ${f3(s.net.merged)}, against an output spread (mean squared output) of ${f3(s.net.spread)}.</p>`,
      `<p>Our reading: fine-tunes of one base keep each unit where it was, so their changes line up weight by weight. That is why the recipes need the same base. One tiny network does not show how large the gap is in a real model.</p>`,
    ],
    callout: { kind: 'warn', text: 'Check the base before anything else. Merging fine-tunes of different bases is not covered by these results.' },
    changes: [['+', 'one rule: same base, same architecture']], metrics: chips('tiny network', `copy ${f3(s.net.copy)}`, `merged ${f3(s.net.merged)}`, 'output gap', 'output gap'),
    scene: () => tableCard('Tiny network: output gap vs the original', [['model', 14, 'start'], ['gap', 406, 'end']], [
      ['units shuffled', f3(s.net.copy)],
      ['weights averaged', f3(s.net.merged)],
      ['output spread', f3(s.net.spread)],
    ], 'same function, bad average'),
  },
  {
    short: 'Interference', chapter: 'concept', title: 'Where two task vectors get in each other\'s way',
    body: [
      `<p>The TIES paper names two sources of interference: ${qt('tiesTwo')}</p>`,
      `<p>The first: ${qt('tiesRedundant')} A redundant change is one the skill does not need, such as the drift we gave every weight in the toy. In a sum, B's drift lands on weights A needs. The second: ${qt('tiesSign')} The paper adds that ${qt('tiesConflicts')}</p>`,
      `<p>In our toy ${s.overlap} weights are needed by both skills. On ${s.conflict} of them the two vectors have opposite signs, and on ${s.agree} they agree. With random signs about half would conflict; our draw has more.</p>`,
    ],
    callout: { kind: 'insight', text: 'Interference has two causes: changes nobody needs, and two models pulling one weight in opposite directions.' },
    changes: [['+', 'two named problems to fix']], metrics: chips('toy, shared weights', `${s.overlap} shared`, `${s.conflict} conflict`, 'needed by both', 'opposite signs'),
    scene: () => tableCard('Toy: where the vectors collide', [['weights', 14, 'start'], ['count', 406, 'end']], [
      ['skill A needs', String(s.supSize)],
      ['skill B needs', String(s.supSize)],
      ['needed by both', String(s.overlap)],
      ['opposite signs', String(s.conflict)],
      ['same sign', String(s.agree)],
    ], 'collisions', 3),
  },
  {
    short: 'TIES', chapter: 'concept', title: 'TIES: trim, elect a sign, merge the agreeing changes',
    body: [
      `<p>TIES has three steps. <b>Trim</b>: in each task vector keep only the biggest changes and set the rest to zero. <b>Elect</b>: for each weight, pick one sign: ${qt('tiesElect')} <b>Merge</b>: for each weight, average only the vectors that agree with that sign (the paper calls this the disjoint mean). ${qt('tiesZero')} Then scale and add to the base, as before. mergekit's guide: ${qt('mkTies')}</p>`,
      `<p>In our toy we keep the biggest ${pct(TOY.density, 0)} of each vector, ${s.keep} weights each. Of the ${s.keptSignal + s.keptNoise} changes kept in total, ${s.keptSignal} sit on weights a skill needs and ${s.keptNoise} are drift that was big enough to stay. Trimming alone, then adding at the best scale, scores a mean of ${f2(R.trim.mean)}, against ${f2(R.ta.mean)} without it. Full TIES scores ${f2(R.ties.mean)}. So in our toy trimming helped and electing a sign did not.</p>`,
      `<p>Our reading of why: where signs conflict, adding leaves both skills a damaged weight, while electing a sign gives the weight to one skill and takes it from the other. The paper's own test disagrees for its setups: ${qt('tiesAblate')} The toy is not a ranking.</p>`,
      `<p>Published, with its setup: CLIP visual encoders (ViT-B/32 and ViT-L/14) fine-tuned on eight image tasks, average accuracy over the tasks, with a validation set to choose the scale. Adding the task vectors scored ${f1(PUB.ties.vitB.ta)} and ${f1(PUB.ties.vitL.ta)}. TIES scored ${f1(PUB.ties.vitB.ties)} and ${f1(PUB.ties.vitL.ties)}. The separate fine-tuned models scored ${f1(PUB.ties.vitB.ft)} and ${f1(PUB.ties.vitL.ft)}. So even the better merge stayed ${f1(s.tiesLeftB)} and ${f1(s.tiesLeftL)} points below the models it merged (our arithmetic).</p>`,
    ],
    callout: { kind: 'insight', text: 'TIES removes small changes and settles sign fights. On published image results it beat plain adding, and still lost to the separate models.' },
    changes: [['+', 'trim, elect, merge'], ['-', 'a density to tune']], metrics: chips('toy, TIES', `A ${f2(R.ties.a)}`, `B ${f2(R.ties.b)}`),
    scene: () => tableCard('Published: CLIP, eight image tasks', [['merge', 14, 'start'], ['ViT-B/32', 300, 'end'], ['ViT-L/14', 406, 'end']], [
      ['each fine-tune', f1(PUB.ties.vitB.ft), f1(PUB.ties.vitL.ft)],
      ['add vectors', f1(PUB.ties.vitB.ta), f1(PUB.ties.vitL.ta)],
      ['TIES', f1(PUB.ties.vitB.ties), f1(PUB.ties.vitL.ties)],
    ], 'merged stays below the originals', 2),
  },
  {
    short: 'DARE', chapter: 'concept', title: 'DARE: drop most changes at random, then rescale',
    body: [
      `<p>DARE is a different way to thin a task vector. ${qt('dareDef')} In words: ${raw(EXPR.dare)}. With a drop rate of ${s.dare.p}, a change survives with chance ${f1(s.dare.keep)} and is multiplied by ${f1(s.dare.rescale)}, so on average it is ${f1(s.dare.expected)} times its old size (our arithmetic).</p>`,
      `<p>Why would dropping most changes be safe? The paper's claim is about SFT (supervised fine-tuning, training on example answers), and its "delta parameters" are the task vector's changes: ${qt('dareSft')} And for large models: ${qt('dareBig')} ${qt('dare90')} (WizardMath is a fine-tuned language model; the test is a set of school maths problems.) The rescale matters: ${qt('dareRescale')}</p>`,
      `<p>Two cautions. The paper also says: ${qt('dareAvg')} And our toy cannot test DARE: it scores the distance between weights, where any random drop costs something, while the paper's claim is about what the model outputs. So we leave DARE out of the toy and do not rank it. mergekit offers both <code>dare_linear</code> and <code>dare_ties</code>; the second adds the TIES sign election.</p>`,
    ],
    callout: { kind: 'warn', text: 'DARE rests on fine-tuning changes being redundant. Check that on your own models before relying on a high drop rate.' },
    changes: [['+', 'a thinner task vector'], ['-', 'randomness; a drop rate to tune']], metrics: chips('DARE paper', `drop ${s.dare.p}`, `rescale ${f1(s.dare.rescale)}`, 'drop rate', 'multiplier'),
    scene: () => textCard('DARE in three lines', [
      'drop most changes at random',
      `keep chance ${f1(s.dare.keep)}, rescale ${f1(s.dare.rescale)}`,
      `expected change: ${f1(s.dare.expected)} times the old one`,
    ], 'drop, then rescale'),
  },
  {
    short: 'Side by side', chapter: 'concept', title: 'The toy, side by side',
    body: [
      `<p>Same two task vectors, same score, seven rows. Mean is the average of the two skill scores.</p>`,
      `<p>${s.rows.map((r) => `${esc(r.label)}: ${f2(r.a)}, ${f2(r.b)}, mean ${f2(r.mean)}${r.lam ? `, scale ${f1(r.lam)}` : ''}`).join('; ')}.</p>`,
      `<p>Our reading: every merge beats either fine-tune alone on the mean, and none gets near ${f2(R.a.a)} on both skills. Tuning the scale helped, trimming helped a little more, and TIES landed below the tuned sum but above the untuned one in this one draw. The published image results show the same shape: merged scores below the separate models. A merge trades some of each skill for having both in one set of weights.</p>`,
    ],
    callout: { kind: 'warn', text: 'No row reaches both skills at full strength. Read the toy as a picture of the trade, not a ranking of methods.' },
    changes: [['~', 'seven merges, one score']], metrics: chips('toy, seven rows', `best mean ${f2(R.trim.mean)}`, `A alone ${f2(R.a.mean)}`, 'trim, add', 'mean score'),
    scene: () => barsCard('Toy: mean of the two skill scores', s.rows.map((r) => ({ label: r.label, v: r.mean, text: f2(r.mean), color: r.id === 'ties' || r.id === 'trim' ? COL.mixed : r.id === 'a' || r.id === 'b' ? COL.changed : COL.hit })), 'merges beat either alone'),
  },
  {
    short: 'Cost and tools', chapter: 'concept', title: 'What a merge costs, and the tool that does it',
    body: [
      `<p>Our arithmetic, from the Qwen3-8B weight index: one checkpoint is ${fmtInt(s.perModelBytes)} bytes, ${GB(s.perModelGB)} (${raw(EXPR.size)}, ${fmtInt(s.total)} weights in BF16, a two-byte number format). Reading ${CFG.models} models for a merge is ${GB(s.readGB)}. A task vector has one number per weight; keeping ${pct(TOY.density, 0)} of it leaves ${f1(s.trimmedB)} billion numbers (before storing where they sit).</p>`,
      `<p>The mergekit toolkit does the work: ${qt('mkLoad')} Its README adds: ${qt('mkCpu')} A merge is written as a settings file: ${qt('mkYaml')} Run it as ${raw(CMD.run + ' config.yml output-dir')}. The keys include ${raw(CMD.method)}, ${raw(CMD.base)}, and, per model, <code>weight</code> and ${raw(CMD.density)}, plus a global ${raw(CMD.lambda)}. Methods in its guide (version ${MERGEKIT_VERSION}) include <code>linear</code>, <code>slerp</code>, <code>task_arithmetic</code>, <code>ties</code> and <code>dare_ties</code>.</p>`,
      `<p>One more method you will see: SLERP. The guide says: ${qt('mkSlerp')} It takes exactly two models. We did not test it.</p>`,
      `<p>If your fine-tunes are LoRA adapters (lesson 8.7), the same arithmetic applies to the change they carry. This lesson does not cover adapter merging.</p>`,
    ],
    callout: { kind: 'tip', text: 'A merge is cheap next to training: read the checkpoints, do arithmetic, write one. Evaluating the result is the real cost.' },
    changes: [['+', 'runs on a CPU'], ['-', 'you still need held-out tests']], metrics: chips('Qwen3-8B, our sums', GB(s.readGB), `${f1(s.trimmedB)} billion`, 'all models read', 'kept after trim'),
    scene: () => tableCard('Qwen3-8B: size of a merge', [['what', 14, 'start'], ['size', 406, 'end']], [
      ['one checkpoint', GB(s.perModelGB)],
      [`read ${CFG.models} models`, GB(s.readGB)],
      [`${pct(TOY.density, 0)} of a task vector`, `${f1(s.trimmedB)} billion numbers`],
    ], 'cheap, but not free'),
  },
  {
    short: 'What to do', chapter: 'result', title: 'A plain order of work, and what we did not show',
    body: [
      `<p>Our reading, from the papers and the toolkit: first check that the models share a base and architecture. Score the base and each fine-tune on held-out tests for every skill, so you have a table to compare with. Start with the simplest merge, an average or a sum with a scale, and sweep the scale on those tests. Only if one skill is hurt, try trimming (TIES or DARE) and sweep its density on the same tests. Save the configuration file so the merge can be repeated.</p>`,
      `<p>What we could not show: any real merge, and any run on a GPU. The toy has ${TOY.n} weights and a score of our own. The published task arithmetic and TIES numbers are for image models (CLIP) and the soup number for an image model on ImageNet, not for chat models. The DARE paper has the language-model evidence, and its claims are its own. The Smol playbook's merging advice is not on the page we saved, so nothing here is attributed to it.</p>`,
      `<p>Next: how a model can be trained from feedback that a model wrote, guided by written principles (lesson 8.24).</p>`,
    ],
    callout: { kind: 'tip', text: 'Merge, then test every skill on held-out data. A merge can look fine and quietly lose half of a skill.' },
    changes: [['+', 'a checklist: base, scores, simple merge, trim, save the recipe']], metrics: chips('your own merge', 'score each skill', 'tune the scale', 'first', 'then'),
    scene: () => textCard('Order of work', [
      'same base and architecture',
      'score the base and each fine-tune',
      'average or add, sweep the scale',
      'trim only if a skill is hurt',
      'save the config file',
    ], 'test every skill'),
  },
];

export const lesson = {
  id: 't8-merging-models', number: '8.23', track: 'Track 8: Post-training', section: 'Lessons',
  title: 'Merging models',
  summary: 'How to combine fine-tuned models without training again: task vectors, averaging, adding with a scale, TIES and DARE, tried on a small toy and set beside published results, with the limits of each.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '8.24 Constitutional AI and AI feedback', nextHref: '#/8.24/1',
  metrics: [{ key: 'setup', label: 'Setup' }, { key: 'a', label: 'First figure' }, { key: 'b', label: 'Second figure' }],
  legend: [],
  goals: [
    { text: 'What a task vector is', step: 2 },
    { text: 'Why the scale and the shared base matter', step: 5 },
    { text: 'What TIES and DARE change', step: 8 },
    { text: 'What a merge costs and cannot do', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t8-merging-models.py', import.meta.url), `Builds two task vectors for a toy with ${TOY.n} weights, merges them (average, add, trim, TIES) and scores both skills, then shows a tiny network whose hidden units were shuffled. Change the density or the noise and run it again.`),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t8-merging-models/math.js'),
  },
};
