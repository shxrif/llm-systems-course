// Lesson 1.7: beyond AdamW. Every fact comes from ./math.js; no number is typed here
// (tests/check-t1-beyond-adamw.mjs fails if one is).
import {
  story, quiz, say, FORMULA, CMD, TOY, NS, CFG, BATCH_TOKENS, JB_NUM, SOURCES, CHECKED, fx, WORK, DEEPER, f2, f4, fGB, fmtInt, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (what, number, gives) => ({ what: metric(what, 'the idea'), number: metric(number, 'the number'), gives: metric(gives, 'what you get') });
const T2 = [['item', 14, 'start'], ['value', 406, 'end']];
const T4 = [['step', 14, 'start'], ['largest', 190, 'end'], ['smallest', 300, 'end'], ['spread', 406, 'end']];
const svRow = (r) => [r.k === 0 ? 'start' : `after ${r.k}`, f4(Math.max(...r.sv)), f4(Math.min(...r.sv)), f2(s.spread(r))];

const steps = [
  {
    short: 'State cost', chapter: 'problem', title: 'AdamW keeps two extra numbers for every weight',
    body: [
      `<p>Training does not only hold the model. The <b>optimizer</b> (the rule that turns gradients into weight changes) keeps its own memory too. AdamW (lesson 1.6) keeps two running averages per weight, so its state is as large as two more copies of the model. The 8-bit optimizers paper counts it: "${say('eBytes')}" It adds that "${say('eShare')}"</p>`,
      `<p>Take Qwen3-8B, which has ${fmtInt(s.total)} parameters (our sum from its config; the saved weight index agrees). At eight bytes each, AdamW state is ${fGB(s.mem.adamw)}, against ${fGB(s.weightsBytes)} for the BF16 weights (our arithmetic, FP32 states as the paper counts them; no GPU was used).</p>`,
      `<p>Two questions follow. Can an optimizer keep less? And can one use the shape of a weight matrix to take better steps? Muon says yes to both, with limits.</p>`,
    ],
    callout: { kind: 'insight', text: 'Optimizer state can outweigh the model it trains.' },
    changes: [['+', `Qwen3-8B, ${fmtInt(s.total)} parameters`]], metrics: chips('optimizer memory', fGB(s.mem.adamw), 'AdamW state'),
    scene: () => tableCard('Qwen3-8B, our arithmetic', T2, [
      ['weights, BF16', fGB(s.weightsBytes)], ['AdamW state, 32-bit', fGB(s.mem.adamw)],
    ], 'state > model', 1),
  },
  {
    short: 'A matrix', chapter: 'concept', title: 'AdamW sees numbers, Muon sees a matrix',
    body: [
      `<p>AdamW updates each weight from its own history. It never asks which row or column a weight sits in (our reading of lesson 1.6). Muon is built for weight matrices. The post defines it so: "${say('jDef')}"</p>`,
      `<p>A <b>matrix</b> here is a grid of weights that maps a vector of inputs to a vector of outputs, like one attention or MLP weight in Qwen3-8B. Muon starts like the momentum of lesson 1.4: it keeps one running average of the gradient. Then it changes the shape of that average before using it.</p>`,
      `<p>Not every weight is a hidden matrix. The post says: "${say('jScalars')}" So Muon is half of a pair, and AdamW stays in the run.</p>`,
    ],
    callout: { kind: 'insight', text: 'Muon is not a replacement for AdamW. It takes over the hidden matrices.' },
    changes: [['+', 'one rule for matrices, AdamW for the rest']], metrics: chips('matrix-wise update', 'hidden layers', 'AdamW for the rest'),
    scene: () => textCard('Who updates what', [
      'hidden weight matrices: Muon',
      'embeddings and output layer: AdamW',
      'norm scales and biases: AdamW',
    ], 'two optimizers'),
  },
  {
    short: 'Few directions', chapter: 'concept', title: 'Gradient updates are lopsided: a few directions win',
    body: [
      `<p>Every matrix stretches inputs more along some directions than others. The <b>singular values</b> are those stretch sizes, one per direction. The post reports what it saw in transformers: "${say('jLowRank')}"</p>`,
      `<p>Our toy makes that visible. It is a ${TOY.rows} by ${TOY.cols} matrix whose stretches we set to ${TOY.sv.join(', ')} (it is built in the Python cell below, from a seeded generator). After dividing by its overall size, the largest stretch is ${f4(Math.max(...s.first.sv))} and the smallest ${f4(Math.min(...s.first.sv))}: a spread of ${f2(s.spread(s.first))} to one (our arithmetic).</p>`,
      `<p>With such a spread, the step moves almost only along the first direction. The post's guess (it says "speculate"): "${say('jRare')}" ...and the sentence goes on to name "rare directions": small in the update, but important for learning.</p>`,
    ],
    callout: { kind: 'insight', text: 'Our reading: a lopsided update wastes most of its directions.' },
    changes: [['~', `spread ${f2(s.spread(s.first))} to one in the toy`]], metrics: chips('update stretches', f2(s.spread(s.first)), 'largest over smallest'),
    scene: () => tableCard('Our toy, before Newton-Schulz', T2, [
      ['largest stretch', f4(Math.max(...s.first.sv))], ['smallest stretch', f4(Math.min(...s.first.sv))], ['spread', f2(s.spread(s.first))],
    ], 'lopsided', 2),
  },
  {
    short: 'Orthogonalize', chapter: 'concept', title: 'Muon evens out the stretches',
    body: [
      `<p>Muon replaces the update with the nearest matrix whose stretches are all equal. Such a matrix is called <b>orthogonal</b>. The post: "${say('jOrtho')}" The exact way is the SVD (splitting a matrix into directions and stretches), then setting every stretch to one. The post rejects it: it "${say('jSvd')}"</p>`,
      `<p>So Muon uses a cheap iteration that only needs matrix multiplies, the kind GPUs do best. The iteration is named after Newton and Schulz.</p>`,
      `<p>An orthogonal update has a clean property: its size no longer depends on how lopsided the gradient was. Only the direction pattern is kept.</p>`,
    ],
    callout: { kind: 'tip', text: 'Think of it as keeping the directions of the update and throwing away how unequal they were.' },
    changes: [['+', 'all stretches pushed toward one size']], metrics: chips('orthogonalize', 'equal stretches', 'by matrix multiplies'),
    scene: () => textCard('Two ways to even out stretches', [
      'SVD: exact, far too slow',
      'Newton-Schulz: a few matrix multiplies',
      'Muon uses Newton-Schulz',
    ], 'NS, not SVD'),
  },
  {
    short: 'The iteration', chapter: 'concept', title: 'Newton-Schulz: three numbers, a few multiplies',
    body: [
      `<p>One step is ${raw(FORMULA.ns)}, where X is the update (scaled by its overall size first) and Xᵀ is X turned on its side. The page gives the three numbers: "${say('jCoef')}" and says how it got them: "${say('jTuned')}"</p>`,
      `<p>What it does to the stretches is simple. Each step changes every singular value x by the same curve, ${raw(FORMULA.poly)}, and leaves the directions alone. In our toy we checked this: the matrix and the curve agree on every stretch (our arithmetic). The curve is steep near zero, so small stretches grow fast.</p>`,
      `<p>The post runs it in ${raw(CMD.bf16)}: "${say('jBf16')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'Each step is the same curve applied to every stretch. Small ones grow, large ones are pulled back.' },
    changes: [['+', `${NS.steps} steps, three tuned numbers`]], metrics: chips('Newton-Schulz', `${NS.steps} steps`, 'matrix multiplies only'),
    scene: () => textCard('One Newton-Schulz step', [
      'A = X times X turned on its side',
      'B = b times A plus c times A times A',
      'new X = a times X plus B times X',
    ], 'three multiplies'),
  },
  {
    short: 'Five steps', chapter: 'concept', title: 'Five steps on our toy: lopsided to nearly even',
    body: [
      `<p>We ran the post's five steps on the toy in 64-bit numbers (the post uses ${raw(CMD.bf16)}). The spread of stretches went from ${f2(s.spread(s.first))} to one, to ${f2(s.spread(s.rows[1]))} after one step, and to ${f2(s.spread(s.last))} after ${NS.steps} (our arithmetic).</p>`,
      `<p>It does not land on exactly one. The final stretches run from ${f4(Math.min(...s.last.sv))} to ${f4(Math.max(...s.last.sv))}, and the distance from a perfectly orthogonal matrix was ${f4(s.rows[NS.steps - 1].err)} after step ${NS.steps - 1} and ${f4(s.last.err)} after step ${NS.steps}: it did not shrink every step. That is by design. The post allows a band of ${NS.lo} to ${NS.hi} for the limit, and says "${say('jLoose')}"</p>`,
      `<p>The coefficients were tuned for speed (fast growth of small stretches), so the stretches wander near one instead of settling on it. This is our reading of the post and of our run.</p>`,
    ],
    callout: { kind: 'insight', text: '"Nearly even" is the goal. The post chose speed over exact orthogonality.' },
    changes: [['~', `spread ${f2(s.spread(s.first))} → ${f2(s.spread(s.last))}`]], metrics: chips('after five steps', f2(s.spread(s.last)), 'spread, from the start'),
    scene: () => tableCard('Stretches along our toy\'s directions', T4, s.rows.filter((r) => [0, 1, 3, NS.steps].includes(r.k)).map(svRow), 'nearly even', 3),
  },
  {
    short: 'One step', chapter: 'concept', title: 'One Muon step, and which weights it owns',
    body: [
      `<p>A Muon step on one matrix: add the gradient into the momentum buffer (lesson 1.4), run Newton-Schulz on it, rescale, apply ${raw(CMD.zero)}, and update. The weight decay matters. The Moonlight paper names two fixes needed at scale: "${say('mTwo')}"</p>`,
      `<p>In Qwen3-8B, the matrices Muon would own are the four attention matrices and three MLP matrices in each of ${CFG.layers} layers. That is ${fmtInt(s.mat)} parameters, ${pct(s.matShare)} of the total (our arithmetic from the config). The rest is ${fmtInt(s.rest)}: embeddings, the output layer (the config does not tie them), and norms. The paper says: "${say('mAdamw')}"</p>`,
      `<p>So the picture holds for a real model: most of the weights are Muon's, but the rest still use AdamW.</p>`,
    ],
    callout: { kind: 'tip', text: 'Add up the two groups. They must equal the model total from its config.' },
    changes: [['+', `${pct(s.matShare)} of Qwen3-8B is hidden matrices`]], metrics: chips('Muon owns', pct(s.matShare), 'of the parameters'),
    scene: () => tableCard('Qwen3-8B parameters, our sum', [['group', 14, 'start'], ['count', 300, 'end'], ['share', 406, 'end']], [
      ['Muon: hidden matrices', fmtInt(s.mat), pct(s.matShare)], ['AdamW: the rest', fmtInt(s.rest), pct(s.restShare)],
    ], 'matrices', 0),
  },
  {
    short: 'Update size', chapter: 'concept', title: 'The size of a Muon update depends on the matrix shape',
    body: [
      `<p>An orthogonal matrix has a fixed total size, so a long matrix has smaller entries than a short one. The Moonlight paper shows that "${say('mRms')}" Here RMS means the typical size of an entry. Our rule: ${raw(FORMULA.rms)}.</p>`,
      `<p>For the toy it is ${f4(s.exactRms)}. For Qwen3-8B (our arithmetic, shapes from the config): ${s.shapes.map((x) => `${x.name} gives ${f4(x.rms)}`).join('; ')}. These are small and they differ.</p>`,
      `<p>AdamW updates have a known size: "${say('mRange')}" The paper multiplies each Muon update by ${raw(FORMULA.scale)} (our reading of their rule), which brings it to that range, and then "${say('mReuse')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'Without the rescale, a learning rate tuned for AdamW would be wrong for Muon, and wrong by a different amount for each shape.' },
    changes: [['+', 'rescale each matrix to AdamW-sized steps']], metrics: chips('update size', f4(s.shapes[0].rms), 'for a square matrix'),
    scene: () => tableCard('Orthogonal update, Qwen3-8B', [['matrix', 14, 'start'], ['entry size', 300, 'end'], ['scale', 406, 'end']],
      s.shapes.map((x) => [x.name, f4(x.rms), f2(x.scale)]), 'depends on shape', 2),
  },
  {
    short: 'Memory', chapter: 'concept', title: 'One buffer instead of two, and eight bits as the other route',
    body: [
      `<p>Muon's memory is simple. The post: "${say('jMem')}" The Moonlight paper puts it as: "${say('mHalf')}"</p>`,
      `<p>For Qwen3-8B (our arithmetic): Muon on the matrices at four bytes each and AdamW on the rest at eight bytes each is ${fGB(s.mem.hybrid)}, against ${fGB(s.mem.adamw)} for AdamW everywhere: a saving of ${pct(s.savedHybrid)}, not half, because ${pct(s.restShare)} of the weights still carry two numbers.</p>`,
      `<p>The other route keeps AdamW and shrinks its numbers. The 8-bit paper: "${say('eSame')}" and "${say('eCut')}" For our model that is ${fGB(s.mem.bit8)} (our arithmetic). The two routes could be combined; we have no source that measures that, so we do not claim it.</p>`,
    ],
    callout: { kind: 'tip', text: 'Two ways to cut state memory: keep fewer numbers (Muon) or store each in fewer bits (8-bit AdamW).' },
    changes: [['-', `${fGB(s.mem.adamw)} → ${fGB(s.mem.hybrid)} with Muon`]], metrics: chips('Muon + AdamW', fGB(s.mem.hybrid), `${pct(s.savedHybrid)} less`),
    scene: () => barsCard('Optimizer state, Qwen3-8B', [
      { label: 'AdamW', v: s.mem.adamw, text: fGB(s.mem.adamw), color: COL.changed },
      { label: 'Muon + AdamW', v: s.mem.hybrid, text: fGB(s.mem.hybrid), color: COL.mixed },
      { label: 'AdamW 8-bit', v: s.mem.bit8, text: fGB(s.mem.bit8), color: COL.hit },
    ], 'state memory'),
  },
  {
    short: 'Cost and wins', chapter: 'concept', title: 'The compute cost is small; the reported wins are the authors\' own',
    body: [
      `<p>Newton-Schulz adds matrix multiplies. The post bounds the extra work: ${raw(FORMULA.over)}, where T is the number of steps, m the model width and B the batch in tokens. It concludes: "${say('jOver')}" For Qwen3-8B with T = ${NS.steps}, m = ${CFG.hidden} and a batch of ${fmtInt(BATCH_TOKENS)} tokens (a batch size we assume), the bound is ${pct(s.over, 2)} (our arithmetic).</p>`,
      `<p>What does it buy? The post reports a ${JB_NUM.record} speed record and: "${say('jHours')}" That is ${f2(s.hoursRatio)} times as long for AdamW, in the author's setup. The Moonlight paper says: "${say('mTwice')}"</p>`,
      `<p>These are results from the people who built Muon, on their own models and data. We ran none of it. Our reading: a real gain, but measure it on your own run before you trust the number.</p>`,
    ],
    callout: { kind: 'warn', text: 'A published speed-up is for the author\'s setup. It is not a promise for yours.' },
    changes: [['+', `extra compute at most ${pct(s.over, 2)}`]], metrics: chips('Muon extra compute', pct(s.over, 2), 'upper bound'),
    scene: () => barsCard('Hours for the same result, reported', [
      { label: 'AdamW', v: JB_NUM.adamHours, text: `${JB_NUM.adamHours} h`, color: COL.changed },
      { label: 'Muon', v: JB_NUM.muonHours, text: `${JB_NUM.muonHours} h`, color: COL.hit },
    ], 'reported, not ours'),
  },
  {
    short: 'Tune first', chapter: 'concept', title: 'Tune the baseline first: the honest size of the speed-up',
    body: [
      `<p>A speed-up is always measured against something. That something is the <b>baseline</b>: the optimizer you compare with, here AdamW. If the baseline is badly tuned, any rival looks fast. Wen and co-authors tuned AdamW and ten other optimizers on four model sizes. Their summary: "${say('wBase')}" And: "${say('wCap')}"</p>`,
      `<p>Their speed-up means how much less data AdamW would need to reach the same loss. They get it this way: "${say('wMeth')}" On Muon's ${fx(s.claimed)}, they point at the baseline: "${say('wKimi')}" They add that an independent group found a smaller gain: "${say('wEss')}" Our reading: a poor learning rate for AdamW makes the rival look better than it is.</p>`,
      `<p>The gain also shrinks as the model grows: "${say('wDecay')}" And "${say('wSmall')}" The table gives the numbers they state. The paper shows them in text and figures, not in one table, so the rows are our collection (our reading). The ${s.speed[3].model} row is at a Chinchilla ratio of ${s.chin}: the data amount as a multiple of the compute-optimal amount (our gloss). Their words: "${say('wAt')}"</p>`,
      `<p>These are their Llama-style models, not Qwen3-8B, so we do not carry the numbers over. They do fit a scaling law and say: "${say('wSeven')}" That is a prediction from a fit, not a run. Our reading: tune AdamW first, then see what is left for Muon to win.</p>`,
    ],
    callout: { kind: 'warn', text: 'A big speed-up over an untuned baseline tells you about the baseline.' },
    changes: [['~', `claimed ${fx(s.claimed)}, tuned baseline ${fx(s.speed[3].x)} at the largest size`]], metrics: chips('vs tuned AdamW', fx(s.speed[3].x), `at ${s.speed[3].model}, not ${fx(s.claimed)}`),
    scene: () => tableCard('Speed-up over tuned AdamW, as stated', [['model', 14, 'start'], ['speed-up', 220, 'end'], ['as stated', 406, 'end']],
      s.speed.map((r) => [r.model, fx(r.x), r.note.split(',')[0]]), 'shrinks with size', 3),
  },
  {
    short: 'What breaks', chapter: 'concept', title: 'What went wrong when Muon met a big run',
    body: [
      `<p>Moonlight found the weights and layer outputs growing too large: "${say('mGrow')}" Weight decay, the same kind AdamW uses, was their fix.</p>`,
      `<p>Kimi K2 hit a different problem: "${say('kLogits')}" The usual guards did not fit; the report says QK-Norm "${say('kMla')}" Their answer was QK-Clip, and the result they report: "${say('kRun')}"</p>`,
      `<p>The lesson for you is that Muon is not a drop-in change. Our reading: log the largest attention score from the first step, and keep weight decay on.</p>`,
    ],
    callout: { kind: 'warn', text: 'A new optimizer can move the failure to a new place. Watch attention scores and weight sizes.' },
    changes: [['-', 'attention scores can explode']], metrics: chips('guards needed', 'decay + QK-Clip', 'in the big runs'),
    scene: () => textCard('Two reported problems at scale', [
      'weights grow past what bf16 holds well',
      'attention scores explode (Kimi K2)',
      'fixes: weight decay, QK-Clip',
    ], 'not drop-in'),
  },
  {
    short: 'Recap', chapter: 'result', title: 'When each one wins',
    body: [
      `<p>AdamW (lesson 1.6) is the safe default and works on every weight. Muon changes the update of hidden matrices: it evens out the stretches with ${NS.steps} cheap matrix steps. In our toy the spread went from ${f2(s.spread(s.first))} to ${f2(s.spread(s.last))}.</p>`,
      `<p>Our reading, from the sources above: try Muon on the hidden matrices when you train from scratch, your framework supports it, and you can afford a short tuning pass; it keeps one number per weight, so Qwen3-8B state drops to ${fGB(s.mem.hybrid)}. Use 8-bit AdamW when memory is the limit and you want to keep your recipe. Keep AdamW for embeddings, the output layer and norms either way.</p>`,
      `<p>Next: warmup and schedules, how the learning rate should start and end (lesson 1.8).</p>`,
    ],
    callout: { kind: 'tip', text: 'Change one thing at a time: optimizer first, then watch the curves.' },
    changes: [['+', 'hybrid: Muon for matrices, AdamW for the rest']], metrics: chips('Muon + AdamW', fGB(s.mem.hybrid), 'vs AdamW alone'),
    scene: () => textCard('Beyond AdamW', [
      'Muon: even out the matrix update',
      'cost: small extra compute, one buffer',
      'watch: weight decay, attention scores',
    ], 'Muon for matrices'),
  },
];

export const lesson = {
  id: 't1-beyond-adamw', number: '1.7', track: 'Track 1: How neural networks learn', section: 'Lessons',
  title: 'Beyond AdamW',
  summary: 'What Muon does to the update of a weight matrix, what it and 8-bit optimizers save in memory for Qwen3-8B, and what went wrong when Muon was scaled up.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '1.8 Warmup and schedules', nextHref: '#/1.8/1',
  metrics: [{ key: 'what', label: 'Idea' }, { key: 'number', label: 'Number' }, { key: 'gives', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What optimizer state costs for Qwen3-8B', step: 1 },
    { text: 'What Newton-Schulz does to the stretches of an update', step: 6 },
    { text: 'Which weights Muon owns and how its update is rescaled', step: 8 },
    { text: 'Memory, cost and the reported limits of Muon', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t1-beyond-adamw.py', import.meta.url), 'Our toy update matrix pushed through the five Newton-Schulz steps, then the Qwen3-8B memory and cost arithmetic. Change the stretches or the seed and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t1-beyond-adamw/math.js'),
  },
};
