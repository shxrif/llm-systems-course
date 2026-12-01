// Lesson 8.7: LoRA. Every fact comes from ./math.js; no number is typed here
// (tests/check-t8-lora.mjs fails if one is).
import {
  story, quiz, say, CMD, EXPR, FORMULA, RUN, TOY, MODEL, PEFT_VERSION,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, pct, f2, f4, times,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const [t1, t2, t4] = s.toys;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const qt = (k) => `"${esc(say(k))}"`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (trains, frozen, cost) => ({ trains: metric(trains, 'what is trained'), frozen: metric(frozen, 'what stays fixed'), cost: metric(cost, 'what it costs') });
const mb = (x) => `${x.toFixed(1)} MB`;
const modRows = s.mods.map((m) => [m.name, `${fmtInt(m.i)} to ${fmtInt(m.o)}`, fmtInt(m.adapter)]);

const steps = [
  {
    short: 'The cost', chapter: 'problem', title: 'Teaching a model a skill by changing every weight',
    body: [
      `<p>You have a base model and want it to learn a new skill, for example to answer in your company's format. The plain way is <b>full fine-tuning</b>: show the model examples and let training change every weight (lesson 8.3).</p>`,
      `<p>We follow Qwen3-8B, a model with ${fmtInt(s.N)} weights (our count from its config; it matches the size of its saved weight files, ${fmtInt(s.weightBytes)} bytes at two bytes a weight). Training a weight means more than storing it. Each trained weight also needs a gradient and two Adam numbers (lesson 1.6): ${fmtInt(RUN.extraPerTrained)} extra numbers each, ${fmtInt(s.fullExtra)} in all. Our arithmetic.</p>`,
      `<p>Question for this lesson: can we change the model's behaviour while training only a tiny part of it? <b>LoRA</b> (low-rank adaptation) says yes, with two thin matrices per layer.</p>`,
    ],
    callout: { kind: 'insight', text: 'Full fine-tuning trains every weight, and every trained weight carries extra numbers.' },
    changes: [['+', 'all weights trained'], ['-', 'extra numbers for each one']], metrics: chips(`${fmtInt(s.N)} weights`, 'nothing', `${fmtInt(s.fullExtra)} extra`),
    scene: () => textCard('Full fine-tuning of Qwen3-8B', [
      `weights: ${fmtInt(s.N)}, all trained`,
      `extra numbers: ${fmtInt(RUN.extraPerTrained)} per weight`,
      `in all: ${fmtInt(s.fullExtra)} extra numbers`,
      'question: train far fewer?',
    ], 'train far fewer?'),
  },
  {
    short: 'The change', chapter: 'concept', title: 'The change is a matrix too',
    body: [
      `<p>Take one layer, such as the query projection <code>q_proj</code> in each block. It holds a weight matrix W0 with ${fmtInt(s.qIn)} inputs and ${fmtInt(s.qOut)} outputs: ${fmtInt(s.qFull)} numbers. Fine-tuning changes it to W0 plus a change, called ΔW (delta W). ΔW has the same shape as W0, so a full update has the same ${fmtInt(s.qFull)} numbers.</p>`,
      `<p>The LoRA authors bet that this change is simpler than it looks. In their words: "${say('hypothesis')}" The word <b>rank</b> counts the independent directions a matrix has (lesson 0.2). A matrix with a low rank can be written as a product of two thin matrices.</p>`,
      `<p>That is a hypothesis the authors tested on their models, not a law. Later steps show a toy where it holds by construction, and a study where LoRA falls short.</p>`,
    ],
    callout: { kind: 'insight', text: 'The bet: the change ΔW has few independent directions, so it can be stored in far fewer numbers.' },
    changes: [['+', 'W0 plus a change ΔW']], metrics: chips(`${fmtInt(s.qFull)} per layer`, 'W0', 'not yet'),
    scene: () => textCard('One layer: q_proj', [
      `inputs: ${fmtInt(s.qIn)}`,
      `outputs: ${fmtInt(s.qOut)}`,
      `numbers in W0: ${fmtInt(s.qFull)}`,
      `numbers in a full ΔW: ${fmtInt(s.qFull)}`,
    ], 'ΔW is as big as W0'),
  },
  {
    short: 'Two thin matrices', chapter: 'concept', title: 'Replace ΔW by B times A',
    body: [
      `<p>LoRA writes the change as a product of two thin matrices: B, with one row per output and <code>r</code> columns, and A, with <code>r</code> rows and one column per input. PEFT's docs call r the ${qt('rankDoc')} W0 is frozen. Only A and B are trained.</p>`,
      `<p>The layer then computes ${raw(CMD.forward)}. PEFT's code is one line: ${raw(say('fwd'))}. The two matrices add ${raw(FORMULA.numbers)} numbers per wrapped layer.</p>`,
      `<p>For q_proj at rank ${fmtInt(RUN.rank)}: ${fmtInt(s.qAdapter)} numbers instead of ${fmtInt(s.qFull)}, which is ${pct(s.qShare, 2)} of the full change. The adapter stops saving anything when r reaches ${raw(EXPR.breakEven)}, here ${fmtInt(s.qBreakEven)} (our arithmetic). Typical ranks are far below that.</p>`,
    ],
    callout: { kind: 'tip', text: 'Trained numbers per layer: rank times (inputs plus outputs). W0 stays untouched.' },
    changes: [['+', 'B and A, trained'], ['~', 'W0 frozen']], metrics: chips(`${fmtInt(s.qAdapter)} per layer`, 'W0', `${pct(s.qShare, 2)} of ΔW`),
    scene: () => tableCard('q_proj, one layer', [['what', 14, 'start'], ['numbers', 406, 'end']], [
      ['full change ΔW', fmtInt(s.qFull)],
      [`B and A, rank ${RUN.rank}`, fmtInt(s.qAdapter)],
      ['share of ΔW', pct(s.qShare, 2)],
    ], 'two thin matrices', 1),
  },
  {
    short: 'Rank is a ceiling', chapter: 'concept', title: 'The rank sets how much B times A can learn',
    body: [
      `<p>A product of a thin matrix and a wide one cannot have more independent directions than the thin side, r. So rank is a ceiling on what the adapter can express. The paper's finding on GPT-3 175B: "${say('smallR')}".</p>`,
      `<p>Our toy shows the ceiling. One small layer (${fmtInt(TOY.d)} inputs, ${fmtInt(TOY.d)} outputs, ${fmtInt(s.toyFull)} numbers). The change we want has rank two by construction. We train adapters of rank ${t1.r}, ${t2.r} and ${t4.r} for ${fmtInt(s.toySteps)} plain gradient steps on ${fmtInt(TOY.n)} made-up inputs, with a scale of alpha ÷ r with alpha ${fmtInt(TOY.alpha)}. The loss starts at ${f4(t1.l0)} for all three.</p>`,
      `<p>After training, rank ${t1.r} has ${pct(t1.left, 1)} of the loss left: it cannot build a change that needs two directions. Rank ${t2.r} has ${pct(t2.left, 2)} left and rank ${t4.r} has ${pct(t4.left, 2)}. Rank ${t4.r} uses ${fmtInt(t4.params)} numbers, as many as the full change (${fmtInt(s.toyFull)}), so it saves nothing here. Toy data and the same inputs for training and loss, so this shows the ceiling, not how LoRA generalises. Our arithmetic.</p>`,
    ],
    callout: { kind: 'insight', text: 'If the change you need has more directions than r, the adapter cannot reach it.' },
    changes: [['+', 'rank = a ceiling']], metrics: chips(`rank ${t2.r} is enough here`, 'the toy layer', `${pct(t1.left, 0)} left at rank ${t1.r}`),
    scene: () => barsCard('Loss left after training (toy)', s.toys.map((t) => ({ label: `rank ${t.r}`, v: t.left, text: pct(t.left, 1), color: t.left > 0.1 ? COL.changed : COL.hit })), 'rank is a ceiling'),
  },
  {
    short: 'Start at zero', chapter: 'concept', title: 'B starts at zero, so the model starts unchanged',
    body: [
      `<p>If A and B both started random, B times A would be a random change on day one and would damage the model before it learned anything. LoRA sets B to zero. The paper says A starts as a random Gaussian (bell-shaped) draw and B at zero, so the change is zero at the start of training. PEFT's code starts A the way a normal linear layer does and B at zero: ${raw(say('kaiming'))}. Both are small random starts for A (our reading).</p>`,
      `<p>PEFT's docs: ${qt('noop')} They add: ${qt('noopDoc')} The config switch is ${raw(CMD.initZero)}, and it is the default.</p>`,
      `<p>A side effect we can see in the toy. At step zero the gradient of A is ${f4(t2.gA0)}, because B is zero, while the gradient of B is ${f4(t2.gB0)} (rank ${t2.r}). So B moves first, and then A starts to move. Our arithmetic on the toy.</p>`,
    ],
    callout: { kind: 'tip', text: 'At step zero the adapted model equals the base model. If it does not, the start values are wrong.' },
    changes: [['+', 'B = zero at the start']], metrics: chips('B first, then A', 'W0', 'no change at step zero'),
    scene: () => textCard('Step zero (toy, rank two)', [
      'B: all zeros',
      'A: small random numbers',
      `gradient of A: ${f4(t2.gA0)}`,
      `gradient of B: ${f4(t2.gB0)}`,
    ], 'B starts at zero'),
  },
  {
    short: 'The scale', chapter: 'concept', title: 'Alpha divided by r sets how loud the adapter is',
    body: [
      `<p>The adapter's output is multiplied by a scale. PEFT: ${qt('scaleDefault')} The settings are <code>r</code> and <code>lora_alpha</code> in ${raw(CMD.config)}. PEFT's defaults are both the same, so the scale starts at one.</p>`,
      `<p>The paper's reason (the paper's method section, in our words): the scale means you need to retune less when you change the rank, it sets alpha to the first rank it tries and does not tune it, and with Adam, tuning alpha is roughly like tuning the learning rate.</p>`,
      `<p>With alpha fixed at ${fmtInt(RUN.alpha)} (our choice, not a recommendation), a higher rank means a smaller scale, shown in the table. Another switch, <code>use_rslora</code>, divides by the square root of r instead: ${qt('rsDoc')} At rank ${fmtInt(RUN.rank)} that is a scale of ${f2(s.rs)} instead of ${f2(s.plain)}. Our arithmetic.</p>`,
    ],
    callout: { kind: 'warn', text: 'Rank, alpha and learning rate act together. Change one at a time and log all three.' },
    changes: [['+', 'scale = alpha divided by r']], metrics: chips('B and A', 'W0', `scale ${f2(s.plain)} at our rank`),
    scene: () => tableCard(`Scale with alpha ${RUN.alpha}`, [['rank', 14, 'start'], ['scale', 220, 'end'], ['all-linear numbers', 406, 'end']], s.scales.map((x) => [fmtInt(x.r), f2(x.s), fmtInt(x.params)]), 'higher rank, smaller scale', 1),
  },
  {
    short: 'Which layers', chapter: 'concept', title: 'Which layers get an adapter?',
    body: [
      `<p>You choose the layers with <code>target_modules</code>. PEFT: ${qt('allLinear')} Qwen3-8B has seven linear layers per block (four in attention, three in the feed-forward part), shown in the table with the adapter numbers at rank ${fmtInt(RUN.rank)}.</p>`,
      `<p>The original paper took the narrow route: ${qt('attnOnly')}, and tested only some of the attention matrices, for simplicity. In ${raw(CMD.qvList)} form on Qwen3-8B that is ${fmtInt(s.qv)} adapter numbers (${pct(s.qvShare, 3)} of the model's weights). Every linear layer gives ${fmtInt(s.all)} (${pct(s.allShare, 3)}), ${times(s.allVsQv)} as many (our arithmetic).</p>`,
      `<p>Which choice is better is a question for your task. The later study in step ten found that the choice of layers is one of the settings LoRA is sensitive to.</p>`,
    ],
    callout: { kind: 'tip', text: 'More layers means more trained numbers. Print the wrapped module names and check the list.' },
    changes: [['~', 'attention only, or every linear layer']], metrics: chips(`${fmtInt(s.all)} numbers`, 'W0', `${pct(s.allShare, 2)} of weights`),
    scene: () => tableCard(`Adapter numbers, rank ${RUN.rank}, one block`, [['layer', 14, 'start'], ['inputs to outputs', 250, 'end'], ['adapter', 406, 'end']], modRows, 'seven layers per block'),
  },
  {
    short: 'What gets cheaper', chapter: 'concept', title: 'What gets cheaper, and what does not',
    body: [
      `<p>With all linear layers at rank ${fmtInt(RUN.rank)}, we train ${fmtInt(s.all)} numbers, so gradients and Adam states exist only for those: ${fmtInt(s.loraExtra)} extra numbers against ${fmtInt(s.fullExtra)}, ${times(s.extraRatio)} fewer (our arithmetic). The paper's own wording: LoRA lowers the hardware barrier ${qt('optStates')}</p>`,
      `<p>Their measured example, GPT-3 175B, which is not our model: "${say('vram')}" The sentence gives no rank, hardware or batch size, so treat it as the authors' claim for their setup, not a number for Qwen3-8B.</p>`,
      `<p>What does not shrink. The frozen base weights must still be loaded: ${s.weightGB.toFixed(2)} GB for Qwen3-8B in BF16 (the size of its saved weight files). Our reading: the backward pass still runs through the frozen layers to reach adapters in earlier layers, so the activations it needs are still stored. We did not measure any of this on a GPU, so we give no total memory figure.</p>`,
    ],
    callout: { kind: 'warn', text: 'LoRA cuts the trained numbers and their extras. It does not shrink the base model or the activations.' },
    changes: [['-', 'gradient and Adam numbers for frozen weights'], ['~', 'base weights still loaded']], metrics: chips(`${fmtInt(s.all)} numbers`, `${s.weightGB.toFixed(2)} GB BF16`, `${times(s.extraRatio)} fewer extras`),
    scene: () => tableCard('Extra numbers while training', [['setup', 14, 'start'], ['extra numbers', 406, 'end']], [
      ['full fine-tuning', fmtInt(s.fullExtra)],
      [`LoRA, rank ${RUN.rank}, all linear`, fmtInt(s.loraExtra)],
      ['base weights, both', `${s.weightGB.toFixed(2)} GB`],
    ], 'extras shrink, base stays', 1),
  },
  {
    short: 'Merge', chapter: 'concept', title: 'Merge the adapter into the weights',
    body: [
      `<p>After training you can fold the adapter into the base: ${raw(CMD.merged)}. The layer is then one plain matrix again. The paper: "${say('noLatency')}" PEFT does it with ${raw(CMD.merge)}: ${qt('mergeDoc')} ${qt('sameArch')} ${qt('notInPlace')}</p>`,
      `<p>In PEFT's forward code a merged layer simply runs the base layer (the branch ${raw(say('mergedFwd'))}), with no extra matrices. In our toy the merged and the unmerged output agree to rounding error, in all three runs. Merging into BF16 weights rounds the sum to BF16, so a real merged model can differ slightly from the unmerged one (our reading).</p>`,
      `<p>Merging costs you the adapter as a separate file: one merged copy per skill. Serving many adapters over one base model keeps them apart instead (lesson 5.46).</p>`,
    ],
    callout: { kind: 'tip', text: 'Assign the result of the merge to a variable. It is not done in place.' },
    changes: [['+', 'one plain matrix again'], ['-', 'the separate adapter']], metrics: chips('nothing more', 'W0 plus the change', 'no extra latency'),
    scene: () => textCard('Merging', [
      'before: W0 x plus a scaled B (A x)',
      'after: one matrix, W0 plus a scaled B A',
      'same output, up to rounding',
      'serving many skills: keep adapters apart',
    ], 'merge into the base'),
  },
  {
    short: 'Limits', chapter: 'concept', title: 'LoRA is not free quality',
    body: [
      `<p>A study of LoRA against full fine-tuning on Llama-2-7B, for code and maths, found: "${say('learnsLess')}" Same study: "${say('forgetsLess')}" (the second sentence is the link to forgetting, lesson 8.6).</p>`,
      `<p>It also found that the gap depends on the data. "${say('highRanks')}" And on tuning: "${say('sensitive')}" Setup: Llama-2-7B, two domains, instruction finetuning and continued pretraining; we did not test Qwen3-8B.</p>`,
      `<p>So the two papers read differently, and both are measurements on specific models and tasks. Our reading: LoRA is a good first try when memory is tight or you want a small file per skill, but you should compare it with a full run on your own task before you trust it.</p>`,
    ],
    callout: { kind: 'insight', text: 'LoRA often learns less than a full run and also forgets less. Measure both on your task.' },
    changes: [['~', 'quality depends on rank, layers and data']], metrics: chips('adapter only', 'base model', 'learns less'),
    scene: () => tableCard('What the study found (Llama-2-7B)', [['setting', 14, 'start'], ['result', 406, 'end']], [
      ['usual low ranks', 'LoRA learns less'],
      ['outside the new domain', 'LoRA keeps more'],
      ['instruction data, high rank', 'can match full'],
    ], 'learns less, forgets less'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'Before you run LoRA',
    body: [
      `<p>Five checks. Count: the trainable numbers PEFT reports should match your rank times (inputs plus outputs) over the wrapped layers. Layers: print which modules got adapters. Scale: write down rank, alpha and learning rate for every run. Start: at step zero the outputs must equal the base model's. Compare: run full fine-tuning on a small version of your task at least once and keep the numbers.</p>`,
      `<p>What we could not show here: a run on real Qwen3-8B weights or on a GPU, and any PEFT code (we read it, we did not run it). Parameter counts and the toy are our arithmetic. The quotes come from the LoRA paper, the later comparison study and PEFT ${PEFT_VERSION}, saved on ${CHECKED}.</p>`,
      `<p>Next: QLoRA, which keeps the frozen base in four-bit form so a larger model fits on one GPU (lesson 8.8).</p>`,
    ],
    callout: { kind: 'tip', text: 'Count, list the layers, log the scale, check step zero, compare with full fine-tuning.' },
    changes: [['+', 'five checks before a run']], metrics: chips('B and A', 'base model', 'file and extras small'),
    scene: () => textCard('Before you run LoRA', [
      'count the trained numbers',
      'print the wrapped layers',
      'log rank, alpha, learning rate',
      'check step zero, then compare',
    ], 'check before you run'),
  },
];

export const lesson = {
  id: 't8-lora', number: '8.7', track: 'Track 8: Post-training', section: 'Lessons',
  title: 'LoRA',
  summary: 'How two thin matrices per layer add a new skill to a frozen Qwen3-8B: what they cost, what rank, scale and layer choice change, how to merge them, and where LoRA falls short.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '8.8 QLoRA', nextHref: '#/8.8/1',
  metrics: [{ key: 'trains', label: 'Trains' }, { key: 'frozen', label: 'Frozen' }, { key: 'cost', label: 'Cost' }],
  legend: [],
  goals: [
    { text: 'Count what LoRA trains', step: 3 },
    { text: 'Why B starts at zero and what alpha over r does', step: 5 },
    { text: 'What gets cheaper and what does not', step: 8 },
    { text: 'When LoRA falls short', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t8-lora.py', import.meta.url), 'Counts the adapter numbers for Qwen3-8B, then trains adapters of three ranks on a toy layer and checks that merging gives the same output. Change the rank list or the target rank and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t8-lora/math.js'),
  },
};
