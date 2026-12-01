// Lesson 3.4: Activations and recompute. Every fact comes from ./math.js; no number is typed here
// (tests/check-t3-activations-recompute.mjs fails if one is).
import {
  story, quiz, say, FORMULA, CMD, SHAPE, PAPER, PARTS, SCORE, BACK, DEMO, GPU, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, gb, gb2, pct, f6,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (what, number, gives) => ({ what: metric(what, 'the idea'), number: metric(number, 'the number'), gives: metric(gives, 'what you get') });
const T2 = (a, b) => [[a, 14, 'start'], [b, 406, 'end']];
const T3 = (a, b, c) => [[a, 14, 'start'], [b, 230, 'end'], [c, 406, 'end']];
const T4 = (a, b, c, d) => [[a, 14, 'start'], [b, 190, 'end'], [c, 300, 'end'], [d, 406, 'end']];
const SC5 = `${SCORE}as/h`;
const c1 = s.cases[0], c2 = s.cases[1], c4 = s.cases[3];
const [fa, fb] = s.fit;
const best = s.best, store = s.store;
const tag = (c) => `s=${c.s}, b=${c.b}`;

const steps = [
  {
    short: 'The gap', chapter: 'problem', title: 'The weights stay put. The activations do not.',
    body: [
      `<p>Lesson 3.3 counted what training keeps for every parameter: weights, gradients and optimizer states. That count does not change when you change the batch or the text length. This lesson counts the rest: <b>activations</b>, the intermediate results the forward pass saves so the backward pass can use them.</p>`,
      `<p>The Ultra-Scale Playbook says this about activation memory: "${say('upGrow')}". Take Qwen3-8B's width, depth and heads on one ${GPU.name} (${GPU.gb} GB): with a sequence of ${c2.s} tokens and a batch of ${c2.b}, keeping everything needs ${gb2(c2.none)} GB of activations by the count used here (our arithmetic), more than the whole card, before a single weight is loaded.</p>`,
      `<p>The count is the paper's formula, not a run of Qwen3-8B. The step on what one layer keeps says where it differs. No GPU run was made for this lesson.</p>`,
    ],
    callout: { kind: 'insight', text: 'Activations are the part of training memory you can change by changing the data you feed in.' },
    changes: [['+', `${gb2(c2.none)} GB of activations, ${tag(c2)}`]], metrics: chips('what grows', `${gb2(c2.none)} GB`, 'activations'),
    scene: () => barsCard(`Qwen3-8B shape, ${tag(c2)}, GB (our arithmetic)`, [
      { label: 'keep all', v: c2.none / 1e9, text: gb2(c2.none), color: COL.changed },
      { label: 'selective', v: c2.sel / 1e9, text: gb2(c2.sel), color: COL.mixed },
      { label: 'full', v: c2.full / 1e9, text: gb2(c2.full), color: COL.hit },
      { label: 'one card', v: s.card / 1e9, text: String(GPU.gb), color: COL.own },
    ], 'more than a card'),
  },
  {
    short: 'Why kept', chapter: 'concept', title: 'Why the forward pass keeps anything',
    body: [
      `<p>The backward pass needs the numbers the forward pass made (lesson 1.2). To get the gradient of a layer, it needs that layer's input and some of what was computed inside it. The simplest plan is to keep them all until backward uses them. The Playbook describes the alternative: "${say('upIdea')}".</p>`,
      `<p>That alternative has a name in PyTorch's docs: "${say('pcTrade')}" Checkpointed regions omit saving, and the docs say: "${say('pcOmit')}."</p>`,
      `<p>So there are two things to know about any layer: how many bytes its activations take, and how much work it takes to make them again. The rest of the lesson is that trade.</p>`,
    ],
    callout: { kind: 'tip', text: 'Keep it or make it again: that is the only choice recompute offers.' },
    changes: [['+', 'activation = saved for the backward pass']], metrics: chips('two choices', 'keep or redo', 'memory vs work'),
    scene: () => textCard('One layer, forward then backward', [
      'forward: make the outputs, save what backward needs',
      'backward: read the saved tensors',
      'then the saved tensors are freed',
      'recompute: save less, redo the forward',
    ], 'keep or redo'),
  },
  {
    short: 'One layer', chapter: 'concept', title: 'What one layer keeps for backward',
    body: [
      `<p>The paper counts the bytes one transformer layer keeps for backward. It assumes "${say('kSixteen')}", so two bytes per value (BF16 here), and "${say('kIgnore')}". Letters: s is the sequence length, b the batch size, h the hidden width, a the number of attention heads.</p>`,
      `<p>The parts, in units of s × b × h bytes: attention block ${PARTS[0][1]}, MLP block ${PARTS[1][1]}, two layer norms ${PARTS[2][1]}. That sums to ${s.parts}. On top come the attention scores, which grow with s squared: ${SC5} more units. In one line: ${raw(FORMULA.layer)}. The paper adds: "${say('kNoPar')}"</p>`,
      `<p>Our reading of where Qwen3-8B differs from the paper's block: its config has ${SHAPE.kv} key-value heads against ${SHAPE.a} attention heads, an MLP of width ${fmtInt(SHAPE.ff)} instead of four times ${fmtInt(SHAPE.h)}, and attention dropout of zero. The paper's count includes dropout masks ("${say('kDropMask')}"), which Qwen3-8B does not have, so the count runs a little high. So below we use the paper's formula at Qwen3-8B's width (${fmtInt(SHAPE.h)}), heads (${SHAPE.a}) and layers (${s.L}). It is a size estimate, not a measurement of Qwen3-8B.</p>`,
    ],
    callout: { kind: 'warn', text: 'The count belongs to the paper\'s block. Measure your own model before you trust it to the gigabyte.' },
    changes: [['+', `${s.parts} + ${SC5} units of s × b × h bytes`]], metrics: chips('per layer', `${s.parts} + ${SC5}`, 'units of sbh'),
    scene: () => tableCard('One layer, units of s × b × h bytes', T2('part', 'units'), [
      ...PARTS.map(([n, u]) => [n, String(u)]), ['sum of the three', String(s.parts)], ['attention scores', SC5],
    ], `${s.parts} + ${SC5}`, 3),
  },
  {
    short: 'Growth', chapter: 'concept', title: 'What grows with batch and with length',
    body: [
      `<p>Every term has a factor b, so doubling the batch doubles the activations. The ${s.parts}-unit part grows in a straight line with s. The scores part grows with s squared, since each of the s positions looks at all s others, in each of the ${SHAPE.a} heads. The Playbook: "${say('upBlow')}"</p>`,
      `<p>Here is how big the scores part is next to the rest for Qwen3-8B's width and heads. At s = ${s.grow[1].s} the term ${SC5} is ${s.grow[1].term.toFixed(0)}, against ${s.parts} for everything else. For the paper's GPT-3 example (${PAPER.a} heads, width ${fmtInt(PAPER.h)}, s = ${fmtInt(PAPER.s)}) it is also ${s.paperTerm.toFixed(0)}, because heads over width is the same ratio (our arithmetic).</p>`,
      `<p>So for long sequences, the scores dominate the count: ${pct(s.grow[3].shareScore, 1)} of one layer at s = ${s.grow[3].s} (our arithmetic). That is the part selective recompute goes after.</p>`,
    ],
    callout: { kind: 'insight', text: 'Double the batch: double the activations. Double the length: more than double.' },
    changes: [['~', 'linear in batch, faster than linear in length']], metrics: chips('score term', `${s.grow[1].term.toFixed(0)} to ${s.grow[3].term.toFixed(0)}`, `s = ${s.grow[1].s} to ${s.grow[3].s}`),
    scene: () => tableCard(`${SC5} against ${s.parts}, per layer`, T3('length s', `${SC5}`, 'score share'), s.grow.map((g) => [String(g.s), g.term.toFixed(0), pct(g.shareScore, 1)]), 'scores take over', 1),
  },
  {
    short: 'Whole model', chapter: 'concept', title: `Add up all ${s.L} layers`,
    body: [
      `<p>The whole model keeps ${raw(FORMULA.total)}. The paper's own total drops the embeddings and the output layer as small next to it. We do the same, so the logits and the embedding are not in our numbers (our reading).</p>`,
      `<p>For Qwen3-8B's width, depth and heads, with everything kept: ${s.cases.map((c) => `${tag(c)} needs ${gb2(c.none)} GB`).join('; ')} (our arithmetic). Compare with the ${GPU.gb} GB of one ${GPU.name}.</p>`,
      `<p>The Playbook's rule of thumb matches: activations are what blows up when the batch or the length grows. The weights and optimizer states of lesson 3.3 stay the same size throughout.</p>`,
    ],
    callout: { kind: 'warn', text: 'A batch that fits at one length can fail at double the length, even though nothing else changed.' },
    changes: [['+', `${gb2(c2.none)} GB at ${tag(c2)}`]], metrics: chips('keep everything', `${gb2(c1.none)} to ${gb2(c4.none)} GB`, 'by setting'),
    scene: () => tableCard('Keep everything, Qwen3-8B shape, GB', T2('setting', 'GB'), s.cases.map((c) => [tag(c), gb2(c.none)]), 'activations alone', 1),
  },
  {
    short: 'Full recompute', chapter: 'concept', title: 'Full recompute: keep only each layer\'s input',
    body: [
      `<p>The Playbook: "${say('upFull')}" The paper puts it as "${say('kFull')}". Per layer, only the input stays: ${raw(FORMULA.keep)}, so the whole model keeps ${gb2(c2.full)} GB at ${tag(c2)}, against ${gb2(c2.none)} GB (our arithmetic).</p>`,
      `<p>One more thing to count: while backward works on one layer, that layer's activations must exist again in full. So the peak is the kept inputs plus one layer: ${gb2(c2.full)} + ${gb2(c2.whole)} = ${gb2(c2.fullPeak)} GB (our reading, not in the paper's total).</p>`,
      `<p>The price is one more forward pass. The paper's FLOPs appendix says "${say('kBackward')}" (it counts only matrix multiplications: "${say('kGemm')}"). Our arithmetic: with backward at ${BACK} forwards, the extra forward is ${raw(FORMULA.extra)} = ${pct(s.extraFull, 1)} more work. The Playbook says: "${say('upFullCost')}" That figure is the Playbook's, for its own setting, not ours.</p>`,
    ],
    callout: { kind: 'insight', text: 'Full recompute turns most of the activation bill into about one third more work.' },
    changes: [['-', `${gb2(c2.none)} to ${gb2(c2.fullPeak)} GB at ${tag(c2)}`], ['+', `${pct(s.extraFull, 1)} more maths`]], metrics: chips('full recompute', `${gb2(c2.fullPeak)} GB peak`, `${pct(s.extraFull, 0)} more work`),
    scene: () => barsCard(`${tag(c2)}, GB (our arithmetic)`, [
      { label: 'keep all', v: c2.none / 1e9, text: gb2(c2.none), color: COL.changed },
      { label: 'full, peak', v: c2.fullPeak / 1e9, text: gb2(c2.fullPeak), color: COL.hit },
      { label: 'inputs only', v: c2.full / 1e9, text: gb2(c2.full), color: COL.own },
    ], 'about one third more work'),
  },
  {
    short: 'A toy chain', chapter: 'concept', title: 'A toy chain that checks the idea',
    body: [
      `<p>A small seeded chain of ${DEMO.n} layers (one per Qwen3-8B layer), each a simple formula, with a gradient through all of them. Each layer needs ${DEMO.inner} numbers for backward. Keeping everything stores ${store.peak} numbers and runs ${store.fwd} layer forwards. The gradient is ${f6(store.g)}.</p>`,
      `<p>Now keep only the input of every group of k layers and redo each group during backward, as Chen et al. describe: "${say('chenRecompute')}", "${say('chenCost')}". Table: for groups of ${best.k}, the peak is ${best.peak} numbers, the layer forwards double to ${best.fwd}, and the gradient is exactly the same number (our run, plain code).</p>`,
      `<p>The peak is the group inputs plus one group's worth: about ${DEMO.n} ÷ k + ${DEMO.inner} × k. Small groups keep too many inputs, large groups keep too many layers; in between is the low point. Real training code makes the same trade, one layer at a time (our reading).</p>`,
    ],
    callout: { kind: 'tip', text: 'Recompute changes memory and time, not the result. Same gradient, bit for bit, in this toy.' },
    changes: [['-', `${store.peak} to ${best.peak} numbers stored`], ['+', `${best.fwd} layer forwards, not ${store.fwd}`]], metrics: chips('toy chain', `${store.peak} to ${best.peak}`, 'same gradient'),
    scene: () => tableCard('Toy chain, groups of k layers', T3('group k', 'peak numbers', 'forwards'), [
      ...s.runs.map((r) => [String(r.k), String(r.peak), String(r.fwd)]), ['keep all', String(store.peak), String(store.fwd)],
    ], `${store.peak} down to ${best.peak}`, s.runs.findIndex((r) => r.k === best.k)),
  },
  {
    short: 'Selective', chapter: 'concept', title: 'Selective recompute: drop only the big, cheap part',
    body: [
      `<p>Full recompute pays for a whole forward pass. The paper asks which activations are big but cheap to redo: "${say('kSelIdea')}". The scores are such a part: "${say('kLowFlops')}". The Playbook: "${say('upSel')}"</p>`,
      `<p>Per layer, selective keeps the ${s.parts} units and drops the ${SC5} part. For Qwen3-8B's shape at ${tag(c2)}: ${gb2(c2.sel)} GB instead of ${gb2(c2.none)}, ${pct(c2.selSave, 1)} saved. At ${tag(c1)} it saves ${pct(c1.selSave, 1)}; the published GPT-3 case: "${say('upGpt3')}". Our arithmetic at that heads-to-width ratio and s = ${PAPER.s} gives ${pct(s.gpt3, 1)} saved. The cost figure is the paper's, for GPT-3; we did not measure it for Qwen3-8B.</p>`,
      `<p>Many training stacks already get this: the Playbook says FlashAttention works "${say('upFlash')}", so "${say('upFlashSel')}" (lesson 3.6). Our reading: if your attention kernel is fused, the keep-everything column over-counts, and the selective column is closer to what you hold.</p>`,
    ],
    callout: { kind: 'insight', text: 'Selective recompute throws away the part of the bill that is cheapest to rebuild.' },
    changes: [['-', `${pct(c2.selSave, 1)} of the count at ${tag(c2)}`]], metrics: chips('selective', `${gb2(c2.sel)} GB`, `${pct(c2.selSave, 0)} saved`),
    scene: () => tableCard('Keep everything vs selective, GB', T3('setting', 'all', 'selective'), s.cases.map((c) => [tag(c), gb2(c.none), gb2(c.sel)]), `${pct(c2.selSave, 1)} saved`, 1),
  },
  {
    short: 'What fits', chapter: 'concept', title: 'What fits in the room that is left',
    body: [
      `<p>Lesson 3.3's all-BF16 recipe leaves ${gb(s.left)} GB on one ${GPU.name} after the weights, gradients and Adam states (our arithmetic from that lesson). That recipe has the lost-update risk shown there, and we leave nothing for the CUDA context, the logits or fragmented memory, so read these as upper bounds.</p>`,
      `<p>Sequences per step that fit in ${gb(s.left)} GB: at s = ${fa.s}: keep everything ${fa.none}, selective ${fa.sel}, full ${fa.full}. At s = ${fb.s}: keep everything ${fb.none}, selective ${fb.sel}, full ${fb.full}. (Full is counted at its peak: the kept inputs plus one layer's full activations.)</p>`,
      `<p>Our reading: a longer sequence turns "full recompute is a nice saving" into "full recompute is the only way it runs". Longer text needs more recompute, not less.</p>`,
    ],
    callout: { kind: 'warn', text: 'Recompute is paid for with time. Turn on the least you need to fit.' },
    changes: [['+', `${fa.full} sequences at s = ${fa.s} with full recompute`]], metrics: chips('room left', `${gb(s.left)} GB`, `${fa.full} vs ${fa.none} sequences`),
    scene: () => tableCard(`Sequences in ${gb(s.left)} GB (our arithmetic)`, T4('length s', 'all', 'selective', 'full'), s.fit.map((f) => [String(f.s), String(f.none), String(f.sel), String(f.full)]), `${fa.none} against ${fa.full}`, 0),
  },
  {
    short: 'Use it', chapter: 'result', title: 'Pick the cheapest saving that fits',
    body: [
      `<p>What to remember: activations grow with batch and length; ${raw(FORMULA.layer)} is the paper's count per layer; selective recompute drops the ${SC5} part and costs little; full recompute keeps only the inputs and costs about ${pct(s.extraFull, 0)} more work.</p>`,
      `<p>In PyTorch the call is ${raw(CMD.checkpoint)}, and the docs say "${say('pcReentrant')}". For a run of layers there is ${raw(CMD.seq)}, and for choosing which operations to redo the docs have ${raw(CMD.policy)}: "${say('pcSelective')}" The docs also say how it works: "${say('pcRerun')}"</p>`,
      `<p>We have not run any of this on a GPU. Measure memory and step time on your own setup. Next: the roofline, a way to tell whether an operation waits on memory or on maths (lesson 3.5).</p>`,
    ],
    callout: { kind: 'tip', text: 'Our reading, an order of tries: fused attention, then selective, then full, then a smaller batch.' },
    changes: [['+', 'memory against time, per layer']], metrics: chips('the trade', `${pct(s.extraFull, 0)} more work`, 'for less memory'),
    scene: () => textCard('Activations and recompute', [
      'activations grow with batch and length',
      'selective: drop the scores, cheap',
      'full: keep inputs, one more forward',
      'same gradient either way',
    ], 'memory for time'),
  },
];

export const lesson = {
  id: 't3-activations-recompute', number: '3.4', track: 'Track 3: One GPU', section: 'Lessons',
  title: 'Activations and recompute',
  summary: `What the forward pass keeps for backward, how it grows with batch and length, and what full and selective recompute save and cost, with the paper's count at Qwen3-8B's width on one H100.`,
  minutes: 15, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '3.5 The roofline', nextHref: '#/3.5/1',
  metrics: [{ key: 'what', label: 'Idea' }, { key: 'number', label: 'Number' }, { key: 'gives', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Say what an activation is and why backward needs it', step: 2 },
    { text: 'Use the per-layer count and see what grows with batch and length', step: 4 },
    { text: 'Compare full and selective recompute: what each keeps and what it costs', step: 8 },
    { text: 'Work out what fits in the room left on one card', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t3-activations-recompute.py', import.meta.url), 'The paper\'s per-layer count at Qwen3-8B\'s shape, what fits in the room left on one H100, and a toy chain showing checkpoints give the same gradient. Change the sequence lengths or the group sizes and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t3-activations-recompute/math.js'),
  },
};
