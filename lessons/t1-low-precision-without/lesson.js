// Lesson 1.11: low precision without losing updates. Every fact comes from ./math.js; no number is typed here
// (tests/check-t1-low-precision-without.mjs fails if one is).
import {
  story, quiz, say, p2, FORMULA, CMD, FMT, GRAD, UPD, DYN, SOURCES, CHECKED, WORK, DEEPER, f1, f2, f4, fmtInt, pct, sci, gb,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (what, number, gives) => ({ what: metric(what, 'the idea'), number: metric(number, 'the number'), gives: metric(gives, 'what you get') });
const [r0, r4, r8, r14, r15, r16] = s.sc, [u1, u2] = s.up;
const T2 = [['item', 14, 'start'], ['value', 406, 'end']];
const T3 = [['format', 14, 'start'], ['largest', 190, 'end'], ['smallest nonzero', 406, 'end']];
const T4 = [['scale', 14, 'start'], ['zero in FP16', 190, 'end'], ['overflow', 406, 'end']];
const T5 = [['update', 14, 'start'], ['FP32', 140, 'end'], ['FP16', 230, 'end'], ['BF16', 320, 'end'], ['FP32 + copy', 410, 'end']];

const steps = [
  {
    short: 'Two losses', chapter: 'problem', title: 'In half precision, small gradients and small updates simply disappear',
    body: [
      `<p>Training one step means: compute gradients, then change each weight by a small update (lessons 1.1 and 1.6). To save memory and time, GPUs hold many of these numbers in ${s.bits16} bits instead of ${s.bits32}. The two common half-precision formats are <b>FP16</b> and <b>BF16</b>. FP32 is the usual full-size format.</p>`,
      `<p>Small numbers pay for this. Two things can go wrong, and neither prints an error. A gradient can be too small for the format and turn into exactly zero. An update can be too small next to its weight and be rounded away when added. The mixed-precision paper names the cures: "${say('mpThree')}"</p>`,
      `<p>The paper tested the first cure on a Mandarin speech model, trained with an FP16 forward and backward pass: "${say('mpLoss')}" (that is, when the FP32 master copy was left out). This lesson shows each failure with numbers we compute ourselves, then each cure. No GPU was used.</p>`,
    ],
    callout: { kind: 'warn', text: 'Low precision fails silently. The loss may only look a little worse.' },
    changes: [['-', 'tiny gradients become zero'], ['-', 'tiny updates are rounded away']], metrics: chips('half-precision training', 'two silent losses', 'three cures'),
    scene: () => textCard('What half precision can lose', [
      'a gradient below the format floor: zero',
      'an update next to a big weight: gone',
      'cures: loss scaling, BF16, FP32 copy',
    ], 'silent'),
  },
  {
    short: 'Range and gaps', chapter: 'concept', title: 'A half-precision number has a floor, a ceiling and gaps',
    body: [
      `<p>A floating-point number is split into three parts: one sign bit, some <b>exponent</b> bits and some <b>mantissa</b> bits (lesson 0.7). Our reading: exponent bits set how big and how small a number can be; mantissa bits set how finely it is written, that is, the gap between neighbours.</p>`,
      `<p>FP16 has ${FMT.fp16.e} exponent bits and ${FMT.fp16.m} mantissa bits. BF16 has ${FMT.bf16.e} and ${FMT.bf16.m}. FP32 has ${FMT.fp32.e} and ${FMT.fp32.m}. We computed the limits from those bit counts (our arithmetic). The largest FP16 value is ${fmtInt(FMT.fp16.max)}, and the smallest nonzero one is ${sci(FMT.fp16.minS)}. Anything smaller rounds to zero.</p>`,
      `<p>BF16 keeps the exponent of FP32. The BF16 paper says "${say('bfRange')}" and its table prints the largest BF16 value as ${s.paperBf}; our rounding gives ${sci(FMT.bf16.max)}. The price is a shorter mantissa: ${FMT.bf16.m} bits, against ${FMT.fp16.m} for FP16.</p>`,
    ],
    callout: { kind: 'insight', text: 'FP16 has fine gaps and a short range. BF16 has the long range of FP32 and coarse gaps.' },
    changes: [['+', `FP16 floor ${sci(FMT.fp16.minS)}`]], metrics: chips('FP16 floor', sci(FMT.fp16.minS), 'smaller is zero'),
    scene: () => tableCard('Limits we computed from the bits', T3, Object.values(FMT).map((f) => [f.name, sci(f.max), sci(f.minS)]), 'FP16 range is short', 1),
  },
  {
    short: 'Underflow', chapter: 'concept', title: 'Gradients below the floor become exact zeros',
    body: [
      `<p>Many real gradients are tiny. A histogram of the activation gradients of one detector network (Multibox SSD, collected across all layers in FP32 training) had this in its caption: "${say('mpZeros')}" (Micikevicius et al.). The paper also says why it matters: "${say('mpSmall')}"</p>`,
      `<p>To feel the size of it, we made ${fmtInt(GRAD.n)} gradients with sizes spread evenly over powers of two from ${p2(GRAD.lo)} to ${p2(GRAD.hi)}, using a seeded random generator. This is our made-up spread, not a measurement of any model. We rounded each one to FP16 the way the hardware does. At scale one, ${pct(r0.lost)} of them became exactly zero (our arithmetic).</p>`,
      `<p>PyTorch's documentation says the same in one line: "${say('ampFlush')}" The zero is not an error. The optimizer just sees no gradient and the weight never moves.</p>`,
    ],
    callout: { kind: 'warn', text: 'A zero gradient from underflow looks the same as a gradient that is truly zero.' },
    changes: [['-', `${pct(r0.lost)} of our gradients lost`]], metrics: chips('zeros in FP16', pct(r0.lost), 'of our made-up gradients'),
    scene: () => tableCard('Our made-up gradients, FP16', T2, [
      ['values', fmtInt(GRAD.n)], ['exact zeros', pct(r0.lost)], ['zeros in BF16', pct(r0.lostBf)],
    ], 'floor', 1),
  },
  {
    short: 'Loss scaling', chapter: 'concept', title: 'Loss scaling: multiply the loss, and every gradient moves up',
    body: [
      `<p>The fix is to move the gradients up before they are stored. <b>Loss scaling</b> multiplies the loss by a number S before the backward pass. PyTorch describes it: it "${say('ampScale')}". The paper explains why one multiplication is enough: "${say('mpChain')}"</p>`,
      `<p>Then you undo it. ${raw(FORMULA.unscale)}. The paper: "${say('mpUnscale')}" The scale is there only to keep small values alive on the way.</p>`,
      `<p>On our made-up gradients (our arithmetic): at scale one, ${pct(r0.lost)} are zero; at scale ${p2(r4.k)} (${fmtInt(r4.S)}), ${pct(r4.lost)}; at ${p2(r8.k)} (${fmtInt(r8.S)}), ${pct(r8.lost)}; at ${p2(r14.k)} (${fmtInt(r14.S)}), ${pct(r14.lost)}. In the paper, the SSD detector diverged in FP16 without scaling, and a small scale fixed it: "${say('mpSsd')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'Scale up, compute, divide back. The gradients are the same size at the update.' },
    changes: [['+', `scale ${p2(r14.k)}: ${pct(r14.lost)} lost`]], metrics: chips('loss scaling', `${p2(r14.k)}`, `${pct(r14.lost)} zeros`),
    scene: () => barsCard('Zeros in FP16 by scale', [r0, r4, r8].map((r, i) => ({ label: `${p2(r.k)}`, v: Math.max(r.lost, 0.002), text: pct(r.lost), color: [COL.changed, COL.mixed, COL.hit][i] })), 'scale it up'),
  },
  {
    short: 'Overflow', chapter: 'concept', title: 'Too much scale pushes numbers past the ceiling',
    body: [
      `<p>Why not scale by a huge number? The ceiling. The paper gives the rule for a fixed scale: pick it "${say('mpMax')}" Past that, values become infinity (inf). NaN means "not a number", the result of a sum like infinity minus infinity. The paper warns: "${say('mpOver')}"</p>`,
      `<p>Our made-up gradients show the edge (our arithmetic). At ${p2(r14.k)} and at ${p2(r15.k)} nothing overflowed (${pct(r15.over, 2)}). At ${p2(r16.k)} (${fmtInt(r16.S)}), the usual PyTorch starting scale, ${pct(r16.over, 2)} of values overflowed, because our largest gradients are just under two.</p>`,
      `<p>The paper sees the other side too: "${say('mpNoDown')}" So the best scale is the biggest one that does not overflow. It depends on the model, and it moves during training.</p>`,
    ],
    callout: { kind: 'warn', text: 'An overflow gives infinity or NaN. One bad step can ruin the weights.' },
    changes: [['-', `scale ${p2(r16.k)}: ${pct(r16.over, 2)} overflow`]], metrics: chips('overflow', pct(r16.over, 2), `at scale ${p2(r16.k)}`),
    scene: () => tableCard('Our made-up gradients, FP16', T4, s.sc.map((r) => [`${p2(r.k)}`, pct(r.lost), pct(r.over, 2)]), 'the ceiling', 4),
  },
  {
    short: 'Dynamic scale', chapter: 'concept', title: 'The scaler hunts for the biggest safe scale while you train',
    body: [
      `<p>A fixed scale cannot follow a changing run. The paper's last section already suggests the fix: "${say('mpDyn')}" PyTorch's ${raw(CMD.scaler)} does this. The source states the aim: "${say('gsBest')}"</p>`,
      `<p>Its rules, from the source (our reading): start at ${fmtInt(DYN.init)} (${p2(s.initK)}); if a step has infinity or NaN, skip that step and multiply the scale by ${DYN.back}; after ${fmtInt(DYN.every)} good steps in a row, multiply it by ${DYN.grow}. The source adds: "${say('gsRare')}"</p>`,
      `<p>We ran those rules for ${fmtInt(DYN.steps)} steps on made-up gradient peaks (sizes between ${p2(DYN.base[0])} and ${p2(DYN.base[1])}, with a rare spike up by a factor of ${p2(DYN.spikeUp)}). The scaler skipped ${s.dyn.skipped} steps and grew ${s.dyn.grew} times. A fixed ${p2(s.initK)} would have skipped ${fmtInt(s.dyn.fixedSkipped)} (our arithmetic, our made-up numbers).</p>`,
    ],
    callout: { kind: 'tip', text: 'Skipped steps are the price of finding the scale. A few are normal. Many in a row are a warning.' },
    changes: [['+', `${s.dyn.skipped} skipped vs ${fmtInt(s.dyn.fixedSkipped)}`]], metrics: chips('dynamic scaler', `${s.dyn.skipped} skips`, 'vs a fixed scale'),
    scene: () => barsCard('Steps skipped in our run', [
      { label: 'dynamic', v: s.dyn.skipped, text: fmtInt(s.dyn.skipped), color: COL.hit },
      { label: `fixed ${p2(s.initK)}`, v: s.dyn.fixedSkipped, text: fmtInt(s.dyn.fixedSkipped), color: COL.changed },
    ], 'search the scale'),
  },
  {
    short: 'Lost updates', chapter: 'concept', title: 'Even a good gradient can add nothing to a big weight',
    body: [
      `<p>The second loss happens when the gradient survives. The step is ${raw(FORMULA.step)}. If w is far larger than the update u, the sum falls between two neighbours in the format and rounds back to w. The paper: "${say('mpRatio')}" It explains: "${say('mpShift')}"</p>`,
      `<p>Our rule from the bit counts (our arithmetic): ${raw(FORMULA.absorb)}, where m is the mantissa bits. For a weight of one that is ${fmtInt(s.ratio.fp16)} times the update in FP16, but only ${fmtInt(s.ratio.bf16)} in BF16. For FP32 it is ${fmtInt(s.ratio.fp32)}.</p>`,
      `<p>We tested it: a weight of ${f1(UPD.w0)} receives the same update ${fmtInt(UPD.steps)} times. With ${u1.u} each time, the weight should reach ${f1(u1.ideal)}. FP16 ends at ${f1(u1.fp16)} and BF16 ends at ${f1(u1.bf16)}: neither ever moved. FP32 reaches ${f4(u1.fp32)} (our arithmetic).</p>`,
    ],
    callout: { kind: 'insight', text: 'The weight does not need to be large. It only needs to be much larger than the update.' },
    changes: [['-', `update ${u1.u}: weight stuck at ${f1(u1.fp16)}`]], metrics: chips('lost updates', `${fmtInt(s.ratio.fp16)} to one`, 'weight over update, FP16'),
    scene: () => tableCard(`${fmtInt(UPD.steps)} updates added to ${f1(UPD.w0)}`, T5, s.up.map((r) => [String(r.u), r.fp32.toFixed(4), r.fp16.toFixed(4), r.bf16.toFixed(4), r.copy16.toFixed(4)]), 'updates vanish', 0),
  },
  {
    short: 'Master copy', chapter: 'concept', title: 'The cure: update an FP32 master copy, use a half-precision copy to compute',
    body: [
      `<p>The paper's fix is to keep the real weights in FP32: "${say('mpMaster')}" The quick half-precision copy is only for the compute: "${say('mpCopy')}"</p>`,
      `<p>Run our test that way (our arithmetic). The master copy adds ${u1.u} each time in FP32 and reaches ${f4(u1.fp32)}. Its FP16 copy, which the forward pass would use, reads ${f4(u1.copy16)}. With ${u2.u} per step, FP16 alone ended at ${f4(u2.fp16)}, off from the ideal ${f1(u2.ideal)}; the master copy reaches ${f4(u2.fp32)}.</p>`,
      `<p>Is the problem real in our toy of lesson 1.3? Its first update to the weight ${s.toy.w1} is ${f4(s.toy.update)}, a ratio of ${f2(s.toy.ratio)}, far under the limit. The risk grows when weights get large or updates shrink late in training (lesson 1.8). Our reading: keep the master copy anyway, as the cost is memory, not speed.</p>`,
    ],
    callout: { kind: 'tip', text: 'Small updates pile up in FP32. The half-precision copy only has to be close enough to compute with.' },
    changes: [['+', 'weights updated in FP32']], metrics: chips('master copy', 'FP32 weights', 'keeps every update'),
    scene: () => tableCard(`Weight after ${fmtInt(UPD.steps)} updates of ${u1.u}`, T2, [
      ['ideal', f4(u1.ideal)], ['FP16 alone', f4(u1.fp16)], ['FP32 master', f4(u1.fp32)], ['its FP16 copy', f4(u1.copy16)],
    ], 'keep FP32 weights', 2),
  },
  {
    short: 'BF16', chapter: 'concept', title: 'BF16 fixes the range, not the gaps',
    body: [
      `<p>BF16 has the exponent of FP32, so our made-up gradients never reach its floor: ${pct(r0.lostBf)} became zero, against ${pct(r0.lost)} in FP16 (our arithmetic). The BF16 paper draws the conclusion: "${say('bfNoScale')}" That is why BF16 runs usually need no scaler.</p>`,
      `<p>The gaps are the cost. A single rounding is off by up to ${pct(s.relErr.bf16, 2)} in BF16 and ${pct(s.relErr.fp16, 3)} in FP16 (our arithmetic from the mantissa bits). Next to a weight of one, an update smaller than one part in ${fmtInt(s.ratio.bf16)} vanishes in BF16, and in our test it did: ${u1.u} per step never moved the weight.</p>`,
      `<p>So BF16 runs keep the FP32 copy as well. The BF16 paper's data flow does it: "${say('bfCopy')}" The playbook says: "${say('usDefault')}", with the FP32 copy of the weights on the side.</p>`,
    ],
    callout: { kind: 'insight', text: 'FP16 needs a scaler for the range. BF16 needs the FP32 copy because of the gaps.' },
    changes: [['+', `BF16: ${pct(r0.lostBf)} zeros, no scaler`], ['-', `BF16 gaps: ${fmtInt(s.ratio.bf16)} to one limit`]], metrics: chips('BF16', `${pct(r0.lostBf)} zeros`, 'but coarse gaps'),
    scene: () => tableCard('FP16 against BF16, our arithmetic', [['', 14, 'start'], ['FP16', 260, 'end'], ['BF16', 406, 'end']], [
      ['zeros in gradients', pct(r0.lost), pct(r0.lostBf)], ['needs a scaler', 'yes', 'no'], ['update lost at weight one', `${fmtInt(s.ratio.fp16)} to one`, `${fmtInt(s.ratio.bf16)} to one`],
    ], 'range or gaps', 1),
  },
  {
    short: 'Memory', chapter: 'concept', title: 'What it costs: Qwen3-8B with an FP32 copy',
    body: [
      `<p>The copy costs memory. Qwen3-8B has ${fmtInt(s.params)} parameters (our arithmetic: the saved weight index holds ${fmtInt(s.weightBytes)} bytes, and the model config says BF16, two bytes each). Per parameter, we follow the playbook's count: ${raw(FORMULA.mixed)}, counting BF16 weights, BF16 gradients, the FP32 copy and the two Adam states of lesson 1.6. Full FP32 training is ${raw(FORMULA.fp32)}.</p>`,
      `<p>Totals for the model state alone (no activations): ${gb(s.mem.fp32)} GB in FP32; ${gb(s.mem.mixed)} GB in BF16 with the FP32 copy; ${gb(s.mem.mixedAcc)} GB if gradients are kept in FP32 too (${raw(FORMULA.mixedAcc)}). The playbook says it plainly: "${say('usNoSave')}" It also "${say('usAcc')}"</p>`,
      `<p>So why do it? The playbook gives two reasons: faster half-precision operations, and it "${say('usAct')}" Our reading: mixed precision buys speed and activation memory, and pays for it in weight-side bytes.</p>`,
    ],
    callout: { kind: 'insight', text: 'Mixed precision moves memory around. It does not cut the model-state bytes.' },
    changes: [['~', `${gb(s.mem.fp32)} GB, same as FP32`]], metrics: chips('Qwen3-8B state', `${gb(s.mem.mixed)} GB`, 'weights, grads, Adam'),
    scene: () => barsCard('Model state, Qwen3-8B, our arithmetic', [
      { label: 'FP32', v: s.mem.fp32, text: `${gb(s.mem.fp32)} GB`, color: COL.changed },
      { label: 'BF16 mixed', v: s.mem.mixed, text: `${gb(s.mem.mixed)} GB`, color: COL.hit },
      { label: 'FP32 grads', v: s.mem.mixedAcc, text: `${gb(s.mem.mixedAcc)} GB`, color: COL.mixed },
    ], 'same bytes'),
  },
  {
    short: 'Recap', chapter: 'result', title: 'The three cures, in the order you meet them',
    body: [
      `<p>In half precision two things vanish: gradients below the format floor (FP16 floor ${sci(FMT.fp16.minS)}; ${pct(r0.lost)} of our made-up gradients) and updates smaller than the gap next to a weight (a limit of ${fmtInt(s.ratio.fp16)} to one in FP16, ${fmtInt(s.ratio.bf16)} to one in BF16).</p>`,
      `<p>Our reading, from the sources above: on FP16, use loss scaling, preferably the dynamic kind, plus an FP32 master copy. On BF16, skip the scaler but keep the FP32 master copy. Either way, expect about ${gb(s.mem.mixed)} GB of model state for Qwen3-8B and look elsewhere for the saving.</p>`,
      `<p>Next: reading loss curves and making first fixes, one change at a time (lesson 1.12).</p>`,
    ],
    callout: { kind: 'tip', text: 'Rule of thumb: scaler for FP16 range, FP32 copy for every half-precision run.' },
    changes: [['+', 'FP16: scaler and FP32 copy'], ['+', 'BF16: FP32 copy']], metrics: chips('low precision', 'scaler + FP32 copy', 'safe training'),
    scene: () => textCard('Low precision, safely', [
      'FP16: loss scaling, dynamic',
      'BF16: no scaler, coarse gaps',
      'both: FP32 master copy for weights',
    ], 'three cures'),
  },
];

export const lesson = {
  id: 't1-low-precision-without', number: '1.11', track: 'Track 1: How neural networks learn', section: 'Lessons',
  title: 'Low precision without losing updates',
  summary: 'Why tiny gradients and tiny updates vanish in FP16, and how loss scaling, BF16 and an FP32 master copy fix it, with our own rounding demos and the Qwen3-8B memory bill.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '1.12 Reading curves and first fixes', nextHref: '#/1.12/1',
  metrics: [{ key: 'what', label: 'Idea' }, { key: 'number', label: 'Number' }, { key: 'gives', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why a tiny gradient becomes exactly zero in FP16', step: 3 },
    { text: 'How loss scaling and the dynamic scaler work, and where they break', step: 5 },
    { text: 'Why a small update vanishes and what the FP32 master copy fixes', step: 8 },
    { text: 'What BF16 changes and what mixed precision costs in memory', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t1-low-precision-without.py', import.meta.url), 'Our rounding to FP16, BF16 and FP32, the made-up gradients and the scale table, the repeated small update, the dynamic scaler and the Qwen3-8B memory sums. Change the scale list or the update and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t1-low-precision-without/math.js'),
  },
};
