// Lesson 3.4: Activations and recompute. Every fact comes from ./math.js; no number is typed here
// (tests/check-t3-activations-recompute.mjs fails if one is).
import {
  story, quiz, say, FORMULA, CMD, SHAPE, PAPER, PARTS, SCORE, BACK, DEMO, GPU, SOURCES, CHECKED, WORK, DEEPER,
  MATRIX, PCIE, SNIPPETS, SHAPES_S,
  fmtInt, gb, gb2, pct, times, fmtMs as ms, f6,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const pre = (x) => `<pre><code>${esc(x)}</code></pre>`;
const chips = (what, number, gives) => ({ what: metric(what, 'the idea'), number: metric(number, 'the number'), gives: metric(gives, 'what you get') });
const T2 = (a, b) => [[a, 14, 'start'], [b, 406, 'end']];
const T3 = (a, b, c) => [[a, 14, 'start'], [b, 230, 'end'], [c, 406, 'end']];
const T4 = (a, b, c, d) => [[a, 14, 'start'], [b, 190, 'end'], [c, 300, 'end'], [d, 406, 'end']];
const SC5 = `${SCORE}as/h`;
const c1 = s.cases[0], c2 = s.cases[1], c4 = s.cases[3];
const [fa, fb] = s.fit;
const best = s.best, store = s.store;
const c3 = s.cases[2], ln = s.line, mx = s.matrix, mv = s.move, some = s.some, half = some[2], all = some[some.length - 1];
const [sh7, sh70, shG] = s.shapes;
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
      `<p>Doubling the length does not hit every part alike. From ${c2.s} to ${c3.s} tokens the full count grows ${times(s.growAll)} (${gb2(c2.none)} to ${gb2(c3.none)} GB), because the scores part grows four times. A fused attention kernel does not store the scores (lesson 3.6); without them the count grows ${times(s.growSel, 0)} (${gb2(c2.sel)} to ${gb2(c3.sel)} GB). The KV cache of a chat (lesson 3.2) doubles too. Our arithmetic.</p>`,
    ],
    callout: { kind: 'warn', text: 'A batch that fits at one length can fail at double the length, even though nothing else changed.' },
    changes: [['+', `${gb2(c2.none)} GB at ${tag(c2)}`]], metrics: chips('keep everything', `${gb2(c1.none)} to ${gb2(c4.none)} GB`, 'by setting'),
    scene: () => tableCard('Keep everything, Qwen3-8B shape, GB', T2('setting', 'GB'), s.cases.map((c) => [tag(c), gb2(c.none)]), 'activations alone', 1),
  },
  {
    short: 'One step', chapter: 'concept', title: 'Memory over one training step',
    body: [
      `<p>The floor is what stays: the weights and, after the first update, the Adam states. In forward, activations pile up. In backward, the Playbook says, "${say('upClear')}", while gradients appear. The update reads the gradients, and ${raw(CMD.zero)} then drops them. When activations outweigh gradients, as here, backward is fullest at its start.</p>`,
      `<p>Take lesson 3.3's all-BF16 recipe at ${tag(c1)}, everything kept. Step one ends its forward pass at ${gb(ln.fwd1)} GB: weights plus activations, no Adam states yet. Step two ends it at ${gb(ln.fwd2)} GB, over the card's ${GPU.gb}. The Playbook: "${say('upOom')}" (OOM means out of memory).</p>`,
      `<p>The update can be a second top. On a GPU, PyTorch's Adam by default updates many tensors at once ("foreach"). The docs say this takes "${say('adamForeach')}", by about the size of the weights. Here that lifts the first update from ${gb(ln.upd1)} to ${gb(ln.upd1Foreach)} GB, also over the card; ${raw(CMD.foreach)} picks the loop. Our arithmetic.</p>`,
    ],
    callout: { kind: 'warn', text: 'One good step proves little. Run at least two before you trust that a setting fits.' },
    changes: [['+', `step two starts ${gb(ln.states)} GB higher`]], metrics: chips('two steps, not one', `${gb(ln.fwd1)}, then ${gb(ln.fwd2)} GB`, 'a real peak'),
    scene: () => tableCard(`${tag(c1)}, all BF16, GB (our arithmetic)`, T4('end of', 'stays', 'comes and goes', 'total'), [
      ['first forward', gb(ln.w), gb(ln.act), gb(ln.fwd1)],
      ['first backward', gb(ln.w), gb(ln.grads), gb(ln.back1)],
      ['first update', gb(ln.floor), gb(ln.grads), gb(ln.upd1)],
      ['second forward', gb(ln.floor), gb(ln.act), gb(ln.fwd2)],
    ], 'step two is higher', 3),
  },
  {
    short: 'Backward peak', chapter: 'concept', title: 'Why backward can fail when forward fitted',
    body: [
      `<p>Take one large matrix: ${fmtInt(MATRIX.n)} by ${fmtInt(MATRIX.n)}, in FP32, on ${MATRIX.batch} texts of ${fmtInt(MATRIX.s)} tokens. We chose the sizes so that one layer fills much of a card. The input x takes ${gb2(mx.x)} GB, the output y the same, the weights ${gb2(mx.w)}. We assume x and y are both still held. Forward total: ${gb(mx.fwd)} GB.</p>`,
      `<p>When backward starts, nothing has been freed, and new tensors join: the gradient of y (${gb2(mx.y)} GB) and the gradient of the weights (${gb2(mx.w)}). That makes ${gb(mx.first)} GB. In any layer after the first, x needs a gradient too: ${gb(mx.later)} GB, twice the forward figure. Our arithmetic.</p>`,
      `<p>The rule: ${raw(FORMULA.peak)}. In a model of ${s.L} layers only the layer in work holds the gradients of its input and output, so the extra is small next to the saved pile. The weight gradients of finished layers stay too, but those layers' activations are freed as they appear. On a card filled to the edge, the extra is still enough to end the run.</p>`,
    ],
    callout: { kind: 'insight', text: 'Backward begins with everything forward saved, and adds to it before it frees anything.' },
    changes: [['+', `${gb(mx.fwd)} to ${gb(mx.later)} GB for one matrix`]], metrics: chips('backward peak', `${gb(mx.later)} GB`, `forward: ${gb(mx.fwd)} GB`),
    scene: () => barsCard('One big matrix, GB (our arithmetic)', [
      { label: 'forward', v: mx.fwd / 1e9, text: gb(mx.fwd), color: COL.hit },
      { label: 'back, first', v: mx.first / 1e9, text: gb(mx.first), color: COL.mixed },
      { label: 'back, later', v: mx.later / 1e9, text: gb(mx.later), color: COL.changed },
    ], 'twice the forward figure'),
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
    short: 'Some layers', chapter: 'concept', title: 'Between none and full: redo only some layers',
    body: [
      `<p>Full recompute is not all or nothing. The recompute paper names a simple approach: "${say('kSimple')}". Say r of the L layers redo their work. Then ${raw(FORMULA.some)}, and the extra work is the full price times r ÷ L.</p>`,
      `<p>For Qwen3-8B's shape at ${tag(c2)}, with the scores already dropped: redoing no layer keeps ${gb2(some[0].kept)} GB. Redoing ${half.r} of ${s.L} keeps ${gb2(half.kept)} GB for ${pct(half.extra, 1)} more work. Redoing all of them keeps ${gb2(all.kept)} GB for ${pct(all.extra, 1)}. While backward redoes a layer, that layer's ${gb2(mv.bytes)} GB exists again, so add it once. Our arithmetic.</p>`,
      `<p>The paper's warning is about coarse steps. For MT-NLG, a very large model split over many GPUs, "${say('kCoarse')}".</p>`,
    ],
    callout: { kind: 'tip', text: 'Short by a few gigabytes? Redo a few layers, not all of them.' },
    changes: [['~', `${half.r} layers: ${gb2(half.kept)} GB, ${pct(half.extra, 1)} more work`]], metrics: chips('a dial', `${half.r} of ${s.L} layers`, `${gb2(half.kept)} GB kept`),
    scene: () => tableCard(`${tag(c2)}, scores dropped (our arithmetic)`, T3('layers redone', 'kept GB', 'extra work'), some.map((x) => [String(x.r), gb2(x.kept), pct(x.extra, 1)]), 'a dial, not a switch', 2),
  },
  {
    short: 'Move it', chapter: 'concept', title: 'Or move the activations to the CPU',
    body: [
      `<p>There is a third choice besides keeping and redoing: move the saved tensors to the CPU's memory and bring them back. PyTorch has a context manager for it, ${raw(CMD.cpu)}: "${say('saveCpu')}".</p>`,
      pre(SNIPPETS.cpu),
      `<p>Compare the two prices for one layer at ${tag(c2)}. Its ${gb2(mv.bytes)} GB takes ${ms(mv.copyS)} over PCIe, the link between CPU and GPU, at ${PCIE.gbs} GB/s each way (lesson 4.1), and the same again to come back. Redoing the layer's forward pass is about ${fmtInt(mv.flops / 1e9)} billion FLOPs (one FLOP is one add or multiply), or ${ms(mv.redoS)} at the H100's dense BF16 peak. Our arithmetic; both are floors, and real runs are slower.</p>`,
      `<p>Our reading: here redoing is cheaper, unless the copy can run while the GPU does other work. With ${raw('pin_memory=True')} the copy back is asynchronous, so some of it can hide that way.</p>`,
    ],
    callout: { kind: 'insight', text: 'Making a tensor again can be faster than fetching it.' },
    changes: [['~', `${ms(mv.copyS)} each way, or ${ms(mv.redoS)} to redo`]], metrics: chips('copy or redo', `${ms(mv.redoS)} to redo`, 'the cheaper one'),
    scene: () => barsCard('One layer, floors (our arithmetic)', [
      { label: 'copy out', v: mv.copyS, text: ms(mv.copyS), color: COL.changed },
      { label: 'copy back', v: mv.copyS, text: ms(mv.copyS), color: COL.changed },
      { label: 'redo it', v: mv.redoS, text: ms(mv.redoS), color: COL.hit },
    ], 'redoing is cheaper here'),
  },
  {
    short: 'What fits', chapter: 'concept', title: 'What fits in the room that is left',
    body: [
      `<p>Lesson 3.3's all-BF16 recipe leaves ${gb(s.left)} GB on one ${GPU.name} after the weights, gradients and Adam states (our arithmetic from that lesson). That recipe has the lost-update risk shown there, and we leave nothing for the CUDA context, the logits or fragmented memory, so read these as rough counts, not promises.</p>`,
      `<p>Sequences per step that fit in ${gb(s.left)} GB: at s = ${fa.s}: keep everything ${fa.none}, selective ${fa.sel}, full ${fa.full}. At s = ${fb.s}: keep everything ${fb.none}, selective ${fb.sel}, full ${fb.full}. (Full is counted at its peak: the kept inputs plus one layer's full activations.)</p>`,
      `<p>Our reading: a longer sequence turns "full recompute is a nice saving" into "full recompute is the only way it runs". Longer text needs more recompute, not less.</p>`,
      `<p>The table keeps room for the gradients during forward too. That is right with gradient accumulation (lesson 1.5), where they stay from one micro-batch to the next. Without it they are cleared before forward. Then one selective sequence at s = ${fb.s} ends its forward pass at ${gb(s.selFwd2)} GB and gets through, if the update also fits.</p>`,
      `<p>Which part wins changes with the batch. Take lesson 3.3's ${s.bpp} bytes of state per parameter, ${fmtInt(SHAPES_S)} tokens and the scores dropped, for three model shapes: 7B (${sh7.L} layers of width ${fmtInt(sh7.h)}), 70B (${sh70.L} of ${fmtInt(sh70.h)}) and GPT-3 (${shG.L} of ${fmtInt(shG.h)}). One sequence costs ${gb(sh7.act)} GB of activations against ${fmtInt(sh7.state / 1e9)} GB of state for a 7B shape, ${gb(sh70.act)} against ${fmtInt(sh70.state / 1e9)} for a 70B shape, and ${gb(shG.act)} against ${fmtInt(shG.state / 1e9)} for GPT-3. Activations pass the state at ${sh7.pass}, ${sh70.pass} and ${shG.pass} sequences, summed over all GPUs. Our arithmetic.</p>`,
    ],
    callout: { kind: 'warn', text: 'Recompute is paid for with time. Turn on the least you need to fit.' },
    changes: [['+', `${fa.full} sequences at s = ${fa.s} with full recompute`]], metrics: chips('room left', `${gb(s.left)} GB`, `${fa.full} vs ${fa.none} sequences`),
    scene: () => tableCard(`Sequences in ${gb(s.left)} GB (our arithmetic)`, T4('length s', 'all', 'selective', 'full'), s.fit.map((f) => [String(f.s), String(f.none), String(f.sel), String(f.full)]), `${fa.none} against ${fa.full}`, 0),
  },
  {
    short: 'Measure it', chapter: 'concept', title: 'Measure the peak instead of trusting the sum',
    body: [
      `<p>The sum is a plan. PyTorch's counters, all under ${raw('torch.cuda')}, say what happened. ${raw(CMD.alloc)} is the bytes in live tensors now. ${raw(CMD.peak)} is the highest that number has been since ${raw(CMD.reset)}. ${raw(CMD.reserved)} is what PyTorch's allocator (the part that hands out GPU memory) holds from the driver, in use or not. ${raw(CMD.summary)} prints it all as a table.</p>`,
      `<p>Read the peak after each phase, for two steps, because the Adam states appear in the first update:</p>`,
      pre(SNIPPETS.peak),
      `<p>${raw('nvidia-smi')} shows more than any of these. It counts the CUDA context (what the driver sets up for your program), and the docs warn that "${say('smi')}".</p>`,
    ],
    callout: { kind: 'tip', text: 'Plan with the sum, decide with the peak.' },
    changes: [['+', 'a peak for each phase']], metrics: chips('peak allocated', 'three reads per step', 'the phase that peaks'),
    scene: () => tableCard('What each counter counts', T2('counter', 'counts'), [
      ['memory_allocated', 'live tensors now'],
      ['max_memory_allocated', 'highest so far'],
      ['memory_reserved', 'held by PyTorch'],
      ['nvidia-smi', 'that, and the rest'],
    ], 'read the peak', 1),
  },
  {
    short: 'Snapshot', chapter: 'concept', title: 'Find the tensor that owns the peak',
    body: [
      `<p>A counter gives you a number, not a culprit. A memory snapshot records each allocation with the line of code that made it:</p>`,
      pre(SNIPPETS.snapshot),
      `<p>Drop the file on ${raw(CMD.viz)}. The viewer runs in your browser, and the docs say: "${say('noUpload')}" Its timeline draws every live tensor; point at a block to see the calls that made it.</p>`,
      `<p>A snapshot has a blind spot: "${say('invisible')}" The Playbook names one such cost: "${say('upKernels')}". So measure your own margin once: on a short run, take what ${raw('nvidia-smi')} shows minus your peak of live tensors, and keep that much free in later plans. We found no source for a fixed percentage.</p>`,
    ],
    callout: { kind: 'tip', text: 'Take the snapshot on a setting that fits, then look at what stands at the top.' },
    changes: [['+', 'a name for the peak']], metrics: chips('memory snapshot', 'every live tensor', 'the line to change'),
    scene: () => textCard('From peak to line of code', [
      'start recording',
      'run a few steps',
      'save the file, open the viewer',
      'point at the tallest block',
    ], 'which line owns the peak'),
  },
  {
    short: 'The error', chapter: 'concept', title: 'Out of memory: read the message, then the place',
    body: [
      `<p>The error line already says a lot. In PyTorch it reads, with your sizes filled in:</p>`,
      pre(SNIPPETS.oom),
      `<p>Allocated means live tensors. Reserved but unallocated means memory PyTorch holds and could not use for this request.</p>`,
      `<p>Then look at which line of your script failed. In forward or backward, suspect the activations. At the first ${raw('optimizer.step()')}, suspect the Adam states, which are created there (lesson 3.3), or the update's own work memory. In the forward pass of step two, suspect both together: the states now stand under the activations. At a later step, after many good ones, suspect a longer batch, free memory in small pieces, or a leak. This list is our reading of the earlier steps.</p>`,
    ],
    callout: { kind: 'insight', text: 'The place it failed tells you which part of the sum to doubt.' },
    changes: [['+', 'message, then place']], metrics: chips('where it failed', 'allocated, reserved', 'a suspect'),
    scene: () => tableCard('Where it failed', T2('place', 'first suspect'), [
      ['forward or backward', 'activations'],
      ['first update', 'Adam states'],
      ['second forward', 'states + activations'],
      ['much later', 'longer batch, or a leak'],
    ], 'where did it fail?'),
  },
  {
    short: 'Which kind', chapter: 'concept', title: 'A true shortage, small pieces, or a leak?',
    body: [
      `<p><b>A true shortage:</b> allocated is close to the card's capacity. You need fewer bytes. Check first that the fused attention kernel is on: without it the score matrices come back, ${gb2(c2.none)} GB against ${gb2(c2.sel)} at ${tag(c2)}.</p>`,
      `<p><b>Fragmentation</b>, free memory in pieces too small to use: reserved but unallocated is large. The error suggests ${raw(CMD.expand)}. The docs call it experimental and say: "${say('expand')}" A segment is one stretch of memory taken from the driver. Calling ${raw(CMD.empty)} is not the cure, since "${say('emptyCache')}".</p>`,
      `<p><b>A leak:</b> allocated rises a little every step. A common cause is ${raw(CMD.leak)}. The loss carries the record of how it was computed, so the docs say "${say('faqLeak')}". Write ${raw(CMD.noLeak)} instead.</p>`,
    ],
    callout: { kind: 'warn', text: 'A smaller batch hides a leak for a while. It does not fix it.' },
    changes: [['+', 'three kinds, three first moves']], metrics: chips('three kinds', 'allocated vs reserved', 'the right first move'),
    scene: () => tableCard('Which kind is it?', T2('what you see', 'what it is'), [
      ['allocated near capacity', 'a true shortage'],
      ['large reserved, unallocated', 'small pieces'],
      ['allocated rises every step', 'a leak'],
    ], 'three kinds'),
  },
  {
    short: 'The fixes', chapter: 'concept', title: 'Fixes in order: keep your experiment first',
    body: [
      `<p>First confirm that the state alone fits (lesson 3.3). If not, no batch fix helps. Then, for a true shortage:</p>`,
      `<p><b>One:</b> fused attention, if it is off. <b>Two:</b> a smaller micro-batch with gradient accumulation (lesson 1.5); the gradient is the same if you divide correctly. <b>Three:</b> selective recompute, if your kernel is not fused. <b>Four:</b> recompute some or all layers, up to ${pct(s.extraFull, 0)} more work. <b>Five:</b> 8-bit Adam states (lesson 1.7): lesson 3.3's ${s.bpp} bytes per parameter become ${s.bpp8}. <b>Six:</b> share the state over more GPUs (lessons 6.5 to 6.7) or move the optimizer to the CPU (lesson 6.7). <b>Seven:</b> a shorter sequence or a smaller model.</p>`,
      `<p>The seventh is last because it changes what you train, so results no longer compare. The others change how the same training is computed. The 8-bit states do round Adam's averages; their paper says they "${say('b8Same')}", but check your loss curve once. With one sequence per micro-batch, fix two has nothing left to give. The order is our reading, not a published rule.</p>`,
    ],
    callout: { kind: 'tip', text: 'Spend time before you change the experiment.' },
    changes: [['~', 'six fixes keep the experiment, one does not']], metrics: chips('an order', 'cheapest first', 'same experiment'),
    scene: () => tableCard('Fix, and what it costs', T2('fix', 'cost'), [
      ['fused attention', 'almost nothing'],
      ['smaller micro-batch', 'more passes'],
      ['selective recompute', 'a little work'],
      ['recompute layers', `up to ${pct(s.extraFull, 0)} more work`],
      ['8-bit Adam states', 'rounded averages'],
      ['more GPUs, or the CPU', 'traffic'],
      ['shorter text, smaller model', 'a new experiment'],
    ], 'keep the experiment', 6),
  },
  {
    short: 'Use it', chapter: 'result', title: 'Pick the cheapest saving that fits',
    body: [
      `<p>What to remember: activations grow with batch and length; ${raw(FORMULA.layer)} is the paper's count per layer; selective recompute drops the ${SC5} part and costs little; full recompute keeps only the inputs and costs about ${pct(s.extraFull, 0)} more work.</p>`,
      `<p>In PyTorch the call is ${raw(CMD.checkpoint)}, and the docs say "${say('pcReentrant')}". For a run of layers there is ${raw(CMD.seq)}, and for choosing which operations to redo the docs have ${raw(CMD.policy)}: "${say('pcSelective')}" The docs also say how it works: "${say('pcRerun')}"</p>`,
      `<p>We have not run any of this on a GPU. Measure memory and step time on your own setup. Next: the roofline, a way to tell whether an operation waits on memory or on maths (lesson 3.5).</p>`,
    ],
    callout: { kind: 'tip', text: 'Our reading, an order of tries: fused attention, then a smaller micro-batch with accumulation, then selective, then full, then a smaller batch.' },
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
  minutes: 24, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '3.5 The roofline', nextHref: '#/3.5/1',
  metrics: [{ key: 'what', label: 'Idea' }, { key: 'number', label: 'Number' }, { key: 'gives', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Say what an activation is and why backward needs it', step: 2 },
    { text: 'Use the per-layer count and see what grows with batch and length', step: 4 },
    { text: 'Compare full and selective recompute: what each keeps and what it costs', step: 10 },
    { text: 'Work out what fits in the room left on one card', step: 13 },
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
