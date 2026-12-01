// Lesson 5.31: GPTQ. Every fact comes from ./math.js; no number is typed here
// (tests/check-gptq.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, PAPER, TOOLS, DEMO, GROUP, VERSION, SOURCES, CHECKED, WORK, DEEPER, REAL,
  fmtInt, fmtGB, fmtMB, fmtMs, times, pct, pctFine, f2, f4, f5, sgn, list, ints, GROUP_SMALL, CTX,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), d = s.d, z = s.z, b = s.bytes, P = PAPER, L0 = d.log[0];
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const abs = (x) => Math.abs(x);

const steps = [
  {
    short: 'The puzzle', chapter: 'problem', title: `Closer weights, or a closer answer?`,
    body: [
      `<p>Lesson 5.30 ended on a puzzle: the error in each weight and the error in what the layer says do not always agree. Here it is in numbers. Take a made-up layer of ${d.nRows} rows and ${d.nCols} columns of weights, and ${d.nSamples} made-up sample inputs that the layer receives. Round the weights to a four-bit (INT4) grid in two ways.</p>`,
      `<p><b>Plain rounding</b> (round to nearest, RTN) takes each weight to its closest grid value. <b>GPTQ</b> rounds one column at a time and, after each column, nudges the columns not yet rounded to pay back the error. Then we measure two things, both as sums of squares: how far the rounded weights are from the originals (<b>weight error</b>), and how far the layer's output is from the original output (<b>output error</b>).</p>`,
      `<p>Plain rounding: weight error ${f5(d.re.wtTotal)}, output error ${f4(d.re.outTotal)}. GPTQ: weight error ${f5(d.ge.wtTotal)}, which is ${times(d.wtX, 1)} worse; output error ${f4(d.ge.outTotal)}, which is ${times(d.outX)} better. The weights ended farther from the originals, yet the layer answers closer to the original answer. The rest of the lesson shows how, and when it does not work.</p>`,
      `<p>We follow Qwen3-8B on one H100 with vLLM ${VERSION}, as in lessons 5.25 to 5.30. The demo numbers are made up and were run by us; nothing here ran on a GPU.</p>`,
    ],
    callout: { kind: 'insight', text: 'Judge a rounding by what the layer answers, not by how close each weight is.' },
    changes: [['+', `output error ${times(d.outX)} lower`], ['-', `weight error ${times(d.wtX, 1)} higher`]], metrics: chips('one linear layer', 'sample inputs', `${times(d.outX)} lower output error`),
    scene: () => tableCard('The same layer, rounded two ways (our demo)', [['error', 14, 'start'], ['plain', 290, 'end'], ['GPTQ', 406, 'end']], [
      ['weight error', f5(d.re.wtTotal), f5(d.ge.wtTotal)],
      ['output error', f4(d.re.outTotal), f4(d.ge.outTotal)],
    ], `${times(d.outX)} lower output error`, 1),
  },
  {
    short: 'The goal', chapter: 'concept', title: `Aim at the layer's answer`,
    body: [
      `<p>GPTQ works on one linear layer at a time. The paper states the goal as finding a matrix of rounded weights "${say('goal')}". In symbols, ${raw(FORMULA.goal)}: <b>W</b> is the layer's weights, <b>X</b> is what the layer receives, taken from a small set of real text run through the model (the <b>calibration data</b>), and <b>Ŵ</b> is the rounded copy.</p>`,
      `<p>The grid of allowed values is chosen first: in the paper's setup it "${say('gridFixed')}", and only then do the weights move. In our demo each row gets one scale by the rule ${raw(FORMULA.scale)} (compressed-tensors' formula for symmetric weights: ${code('scaleFormula')}), so the codes run from minus eight to seven. The scales are ${d.scales.map(f5).join(' and ')}.</p>`,
      `<p>The second ingredient is a table called H (the Hessian), ${raw(FORMULA.hessian)}. It has one number for every pair of inputs, built from the ${d.nSamples} sample inputs. A number is large when two inputs are big at the same time. The diagonal says how strongly an input fires; the numbers off the diagonal say which inputs move together. There is one H per layer, because every row of weights sees the same inputs.</p>`,
      `<p>In our demo the first two inputs are near twins: H holds ${d.H[0][0]} for the first input with itself, ${d.H[0][1]} with its twin and ${d.H[0][2]} with a third input (the twins' correlation is ${f2(d.corr01)}; a negative entry means two inputs tend to move in opposite directions). Two inputs that move together are one input counted twice. If the weight on one of them loses a little in rounding, the weight on the other can take it up and the output stays the same.</p>`,
    ],
    callout: { kind: 'insight', text: 'Two inputs that move together can pay each other back.' },
    changes: [['+', `aim: the layer's output, ${FORMULA.goal}`]], metrics: chips('one layer', 'one H per layer', 'same answer, not same weights'),
    scene: () => tableCard('H for the first input (our demo)', [['paired with', 14, 'start'], ['H', 406, 'end']], [
      ['itself', String(d.H[0][0])], ['its twin', String(d.H[0][1])], ['a third input', String(d.H[0][2])], ['a fourth input', String(d.H[0][3])],
    ], 'near twins share a big H', 1),
  },
  {
    short: 'One column', chapter: 'concept', title: `Round one column, repay it on the others`,
    body: [
      `<p>One step by hand, on the first row of weights: ${list(DEMO.W[0], 2)}. The first weight, ${DEMO.W[0][0].toFixed(2)}, sits between two grid values (scale ${d.scales[0].toFixed(3)}). It rounds to code ${L0.code}, value ${L0.value.toFixed(3)}: the error is ${sgn(L0.err)}, rounded down.</p>`,
      `<p>Plain rounding stops here. GPTQ asks the columns not yet rounded to pay the error back. It builds on OBQ (Optimal Brain Quantization). The paper describes OBQ as handling each row on its own, "${say('obq')}". Our reading: GPTQ is OBQ with the same column order for every row, which the step on what makes it fast enough explains.</p>`,
      `<p>The amount each later column moves is ${raw(FORMULA.update)}. Here j is the column just rounded, and U is a triangular table made from the inverse of H (the step on what makes it fast enough says how); row j of U says how each later column should repay. The near twin moves by ${sgn(d.move1)}: it carries almost the same signal as the first input. Our reading: adding that to its weight gives back almost all of the ${f4(abs(L0.err))} the layer's output lost. The other six columns move by at most ${f4(d.moveRest)}.</p>`,
    ],
    callout: { kind: 'tip', text: 'The repair goes mostly to the column whose input looks most like the one just rounded.' },
    changes: [['~', `first column rounds ${sgn(L0.err)} off`], ['+', `its twin moves ${sgn(d.move1)}`]], metrics: chips('first column', `error ${sgn(L0.err)}`, `twin moves ${sgn(d.move1)}`),
    scene: () => tableCard('After the first column, the others move by', [['column', 14, 'start'], ['moves by', 406, 'end']],
      L0.later.map((x, i) => [i === 0 ? 'its twin' : `later column ${i}`, sgn(x)]), 'the twin repays most', 0),
  },
  {
    short: 'The whole row', chapter: 'concept', title: `Down the row, left to right`,
    body: [
      `<p>Repeat for every column, left to right: round the column to the grid, measure its error, push that error onto the columns to its right. The value a column holds when its turn comes is no longer the original. The second column arrives as ${f4(d.log[1].reached)} instead of ${DEMO.W[0][1].toFixed(2)}, and the fifth as ${f4(d.log[4].reached)} instead of ${DEMO.W[0][4].toFixed(2)}.</p>`,
      `<p>Over both rows, plain rounding and GPTQ pick different codes for ${d.codesDiffer} of ${d.nWeights} weights. In the first row, the last four columns end at codes ${ints(d.tailGptq)} instead of ${ints(d.tailRtn)}.</p>`,
      `<p>The price shows in the weights themselves. For those last four columns the distance from the original is ${list(d.tailErrGptq, 3)} with GPTQ against ${list(d.tailErrRtn, 3)} with plain rounding. The last column has no later column to push onto, so whatever error reaches it stays. The paper notes the same about late columns: "${say('lastCols')}".</p>`,
    ],
    callout: { kind: 'warn', text: 'Late columns repay less, and each weight can end farther from its original; only the layer\'s output is repaired.' },
    changes: [['~', `${d.codesDiffer} of ${d.nWeights} codes differ from plain rounding`]], metrics: chips('first row', 'weights drift', 'output kept'),
    scene: () => tableCard('First row, one column at a time (our demo)', [['column', 14, 'start'], ['reached', 150, 'end'], ['code', 270, 'end'], ['error', 406, 'end']],
      d.log.map((l) => [String(l.col), sgn(l.reached), sgn(l.code, 0), sgn(l.err)]), 'errors flow to the right'),
  },
  {
    short: 'When it helps', chapter: 'concept', title: `When it helps, and when it does not`,
    body: [
      `<p>Our inputs were built to overlap, so it is fair to ask how general the gain is. Three cases on the same weights.</p>`,
      `<p><b>Overlapping inputs, both rows.</b> Output error ${f4(d.re.outTotal)} with plain rounding, ${f4(d.ge.outTotal)} with GPTQ: ${times(d.outX)} lower. The second row alone goes from ${f4(d.re.out[1])} to ${f4(d.ge.out[1])} (${times(d.row1X)} lower).</p>`,
      `<p><b>The first row alone.</b> ${f4(d.re.out[0])} with plain rounding, ${f4(d.ge.out[0])} with GPTQ: slightly worse. GPTQ is greedy. Each column gets the best repair for the columns still to come, and that does not promise a gain in every row.</p>`,
      `<p><b>Inputs that never move together.</b> We replaced the inputs by ${DEMO.spread} times the identity, one sample per input, so H has only a diagonal. There is nothing to push an error onto, and GPTQ gave exactly the same codes as plain rounding (largest difference ${d.diagDiff}).</p>`,
      `<p>So the repair pays only where inputs overlap, and it pays in the layer's output, not in the weights. How much the inputs of a real layer overlap is not measured in this lesson.</p>`,
    ],
    callout: { kind: 'warn', text: 'A greedy repair: it helps when inputs overlap, can lose in a single row, and does nothing when they do not.' },
    changes: [['+', `overlap: ${times(d.outX)} lower`], ['~', 'one row slightly worse'], ['-', 'no overlap: no change']], metrics: chips('same weights', 'three input patterns', 'gain only with overlap'),
    scene: () => tableCard('Output error, plain vs GPTQ (our demo)', [['case', 14, 'start'], ['plain', 290, 'end'], ['GPTQ', 406, 'end']], [
      ['both rows', f4(d.re.outTotal), f4(d.ge.outTotal)],
      ['first row', f4(d.re.out[0]), f4(d.ge.out[0])],
      ['second row', f4(d.re.out[1]), f4(d.ge.out[1])],
      ['inputs apart', 'same codes', 'same codes'],
    ], 'gain only when inputs overlap', 0),
  },
  {
    short: 'Fast enough', chapter: 'concept', title: `What makes it fast enough for a big model`,
    body: [
      `<p>The method before GPTQ, OBQ, rounded each row in its own order and updated that row's inverse after every weight, so every row needed its own inverse. The paper says its runtime "${say('cubic')}" on the width of the layer. GPTQ makes three changes.</p>`,
      `<p><b>One order for all rows.</b> The paper: "${say('sameOrder')}". Then the set of columns still to do is the same for every row, and one inverse of H serves the whole layer. OBQ's cleverer order turned out to add little: "${say('arbitrary')}". So any fixed order will do, and GPTQ goes left to right.</p>`,
      `<p><b>Lazy batches.</b> The paper's choice: "${say('block')}". The rest of the matrix is updated once per block. Its reason: "${say('lazy')}" Our check on the demo: block sizes ${ints(DEMO.blocks)} give identical codes (largest difference ${d.blockDiff}). That proves the algebra on a toy; it says nothing about GPU speed.</p>`,
      `<p><b>A stable factor.</b> Updating an inverse again and again piles up rounding errors in floating point, and the inverse can end up unusable for this job (indefinite). Of that failure the paper says: "${say('indefinite')}". The cure is a small constant added to H's diagonal (dampening: "${say('damp')}") and rows read from a Cholesky factor, which is the triangular table U above. In our demo the constant is ${EXPR.lam}, that is ${d.lam}. As a second check, recomputing the inverse from scratch at every step gives identical codes (difference ${d.directDiff}).</p>`,
      `<p>H is one square table per layer, a row and a column for every input. llm-compressor builds it as ${code('hessSq')} with ${code('hessFp32')}, that is, in FP32. For Qwen3-8B, our arithmetic: ${EXPR.hessSmall} (${fmtMB(s.hess.small)}) for the layers that take ${fmtInt(s.dims.d)} inputs, and ${EXPR.hessBig} (${fmtMB(s.hess.big)}) for the down projection, which takes ${fmtInt(s.dims.ffn)}.</p>`,
    ],
    callout: { kind: 'insight', text: 'Same order for every row means one H per layer; that is what lets the method scale.' },
    changes: [['+', 'one H per layer'], ['+', `blocks of ${P.block} columns`], ['+', 'Cholesky factor and dampening']], metrics: chips('quantization time', 'one H per layer', 'same codes as the slow way'),
    scene: () => textCard('Three changes from OBQ', [
      'one column order for every row',
      'one H per layer, not one per weight',
      'blocks of columns, the rest updated once',
      'a Cholesky factor and dampening',
    ], 'one H serves every row'),
  },
  {
    short: 'A real model', chapter: 'concept', title: `On a real model: blocks, calibration text, hours`,
    body: [
      `<p>"One-shot" means compressing without retraining: the paper wants post-training methods "${say('noRetrain')}". On a real network GPTQ works block by block: "${say('blockwise')}". Each block sees the output of the blocks already rounded: "${say('partial')}".</p>`,
      `<p>The calibration text is small. The paper: "${say('calib')}" (${EXPR.calib}). Tools differ. The llm-compressor INT4 example uses ${TOOLS.llcSamples} samples of up to ${fmtInt(P.calib.tokens)} tokens (${EXPR.calib512}) and advises: "${say('llcMatch')}" The GPTQModel example takes ${fmtInt(TOOLS.gptqmodelSamples)} C4 samples. Three sourced counts from three places. Matching your deployment data is the tools' advice; the paper tested only generic web text.</p>`,
      `<p>Time, from the paper's runtime table (one A100, ${P.year} code): ${P.billions.opt13} billion parameters in ${P.minutes.opt13.toFixed(1)} minutes, ${P.billions.opt66} billion in ${P.hours.opt66.toFixed(1)} hours, ${P.billions.opt175} billion in ${P.hours.opt175.toFixed(1)} hours; a ${P.billions.bloom71} billion BLOOM in ${P.minutes.bloom71.toFixed(1)} minutes. Between the two biggest, about ${s.time.rate.toFixed(0)} billion parameters per hour ${EXPR.rate}. A ${P.billions.ask} billion model would then take about ${s.time.ask.toFixed(1)} hours: our extrapolation, not a measurement. We did not run Qwen3-8B, so we have no time for it. Hugging Face's guide: "${say('hfCal')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'Plan for minutes to hours of one-time work per model, then serve the result as many times as you like.' },
    changes: [['+', `calibration text: ${P.calib.samples} samples in the paper`]], metrics: chips('before serving', 'minutes to hours', 'a rounded copy'),
    scene: () => tableCard('Time to quantize, one A100 (paper)', [['model', 14, 'start'], ['time', 406, 'end']], [
      [`OPT ${P.billions.opt13}B`, `${P.minutes.opt13.toFixed(1)} min`], [`OPT ${P.billions.opt30}B`, `${P.minutes.opt30.toFixed(1)} min`],
      [`OPT ${P.billions.opt66}B`, `${P.hours.opt66.toFixed(1)} h`], [`OPT ${P.billions.opt175}B`, `${P.hours.opt175.toFixed(1)} h`],
      [`BLOOM ${P.billions.bloom71}B`, `${P.minutes.bloom71.toFixed(1)} min`],
    ], 'minutes to hours', 3),
  },
  {
    short: 'What it buys', chapter: 'concept', title: `What it buys: quality on the largest models`,
    body: [
      `<p>The paper's yardstick is <b>perplexity</b>: how surprised the model is by held-out text (lower is better). OPT-${P.billions.opt175}B on WikiText2: ${P.opt175.base} in sixteen bits. At four bits, plain rounding gives ${P.opt175.rtn4} and GPTQ ${P.opt175.gptq4}. The paper: "${say('gap4')}". BLOOM-${P.billions.bloom176}B: ${P.bloom176.base} in sixteen bits, ${P.bloom176.rtn4} with plain rounding, ${P.bloom176.gptq4} with GPTQ at four bits.</p>`,
      `<p>At three bits plain rounding collapses to ${fmtInt(P.opt175.rtn3)}, while GPTQ gives ${P.opt175.gptq3}. Smaller groups of weights sharing a scale help a little more: ${P.opt175.g128} with groups of ${P.block} (the table prints the same figure for groups of ${P.groupBig} on this dataset; its other columns improve with the smaller group). The paper's note on groups: "${say('groupFit')}".</p>`,
      `<p>Larger models were generally easier to quantize, with one exception, OPT-${P.billions.opt66}B. Its authors write: "${say('deadUnits')}".</p>`,
      `<p>Limits of this evidence: OPT and BLOOM from ${P.year}, perplexity only, one A100. We have no GPTQ perplexity for Qwen3-8B, from the paper or from any saved source, and we ran none.</p>`,
    ],
    callout: { kind: 'insight', text: `At four bits GPTQ stayed ${f2(s.ppl.gptqGap)} perplexity above sixteen bits on the largest model; plain rounding lost ${s.ppl.rtnGap.toFixed(1)}.` },
    changes: [['~', `perplexity ${P.opt175.base} to ${P.opt175.gptq4} with GPTQ`], ['-', `${P.opt175.rtn4} with plain rounding`]], metrics: chips(`OPT-${P.billions.opt175}B weights`, 'one-time rounding', `${f2(s.ppl.gptqGap)} perplexity lost`),
    scene: () => barsCard(`OPT-${P.billions.opt175}B perplexity, WikiText2 (paper)`, [
      { label: 'sixteen bits', v: P.opt175.base, text: String(P.opt175.base), color: COL.own },
      { label: 'GPTQ, four-bit', v: P.opt175.gptq4, text: String(P.opt175.gptq4), color: COL.hit },
      { label: 'GPTQ, three-bit', v: P.opt175.gptq3, text: String(P.opt175.gptq3), color: COL.mixed },
      { label: 'plain, four-bit', v: P.opt175.rtn4, text: String(P.opt175.rtn4), color: COL.changed },
    ], `${f2(s.ppl.gptqGap)} above sixteen bits`),
  },
  {
    short: 'The bytes', chapter: 'concept', title: `The bytes for Qwen3-8B, against a real file`,
    body: [
      `<p>Lesson 5.30 counted the BF16 weights of Qwen3-8B: ${fmtGB(REAL.bf16)}. There is a community four-bit GPTQ copy on the Hugging Face Hub (not Qwen's own; made with GPTQModel, group size ${GROUP}, symmetric): ${fmtInt(b.int4)} bytes, ${times(b.x4)} smaller. Its eight-bit sibling: ${fmtInt(b.int8)} bytes, ${times(b.x8)} smaller. We read the file sizes from the Hub's listing and did not download the weights.</p>`,
      `<p>Our estimate from Qwen3-8B's config adds up: the codes, FP16 scales per group, packed zero points, an int32 index per input column, and the embeddings, output layer and norms kept in BF16. It gives ${fmtInt(b.est4)} bytes for the four-bit file, ${pctFine(b.off4)} off the real one, and ${fmtInt(b.est8)} for the eight-bit file, ${pctFine(b.off8)} off. So we know what is inside.</p>`,
      `<p>Why not four times smaller? The embeddings, output layer and norms stay in BF16: ${fmtGB(b.restGB)}, which is ${pct(b.restShare4)} of the four-bit file. And each quantized weight costs ${b.bitsPer4.toFixed(2)} bits once the scales, zero points and index are counted.</p>`,
      `<p>Groups cost bits: a scale shared by a group costs ${raw(FORMULA.group)} per weight, so group size ${GROUP} costs ${s.groups.g128.toFixed(3)} bit and group size ${GROUP_SMALL} costs ${s.groups.g32.toFixed(3)} bit. Going from ${GROUP} to ${GROUP_SMALL} adds ${s.groups.extra.toFixed(3)} bit per weight (${EXPR.groupCost}); note that is a smaller group, not a larger one.</p>`,
    ],
    callout: { kind: 'tip', text: 'Count the whole file: scales, zero points and the layers left in BF16 are part of the size.' },
    changes: [['-', `${fmtGB(REAL.bf16)} to ${fmtGB(b.int4)} at four bits`]], metrics: chips('weight file', `${fmtGB(b.int4)} four-bit`, `${times(b.x4)} smaller`),
    scene: () => tableCard('Qwen3-8B weight files', [['file', 14, 'start'], ['size', 270, 'end'], ['smaller', 406, 'end']], [
      ['BF16 (Qwen)', fmtGB(REAL.bf16), 'base'], ['GPTQ, eight-bit', fmtGB(b.int8), times(b.x8)], ['GPTQ, four-bit', fmtGB(b.int4), times(b.x4)],
    ], `${times(b.x4)} smaller at four bits`, 2),
  },
  {
    short: 'The step', chapter: 'concept', title: `What it does to a decode step: a floor, not a speed-up`,
    body: [
      `<p>A decode step reads the weights (lesson 5.25). At context ${fmtInt(CTX)} on the H100 the BF16 floor is ${fmtMs(s.fl.bf16)}: the fewest milliseconds a step can take if the GPU only moves bytes at its peak. With the real eight-bit file the floor is ${fmtMs(s.fl.int8)}, with the real four-bit file ${fmtMs(s.fl.int4)}: ${times(s.floorX.int8)} and ${times(s.floorX.int4)} lower than BF16. Our arithmetic.</p>`,
      `<p>These are floors by our model, not measurements. Our floor counts every stored weight, including the embedding table that a decode step only looks up; lesson 5.12's model and the BF16 floor of lesson 5.25 count it the same way. The other reading leaves the embedding table out (${fmtGB(s.emb)}, from the config's vocabulary size times hidden size times two bytes, and it stays BF16 in the quantized files too): the floors become ${fmtMs(s.flNo.bf16)} for BF16, ${fmtMs(s.flNo.int8)} for eight bits and ${fmtMs(s.flNo.int4)} for four bits, so ${times(s.floorXNo.int8)} and ${times(s.floorXNo.int4)} lower than BF16. Our arithmetic. They count only reading bytes. They leave out turning four-bit codes back into numbers inside the kernel, the attention maths and everything else a real server does. We have no GPU here and ran nothing.</p>`,
      `<p>The paper measured a real case: OPT-${P.billions.opt175}B at three bits, one token at a time. On an A100, ${P.latency.a100.fp16} ms in FP16 (it needed ${P.gpus.a100[0]} GPUs) against ${P.latency.a100.bit3} ms on ${P.gpus.a100[1]} GPU: ${times(s.lat.a100)}. On A6000 cards, ${P.latency.a6000.fp16} ms (${P.gpus.a6000[0]} GPUs) against ${P.latency.a6000.bit3} ms (${P.gpus.a6000[1]} GPUs): ${times(s.lat.a6000)}. These compare different numbers of GPUs, so they are not same-hardware speed-ups. The kernel works by ${say('kernel')}; the authors list the limit: "${say('noSpeed')}".</p>`,
      `<p>Our reading: if the arithmetic, not the reading of weights, limits a step (large batches, lesson 5.12), fewer weight bytes help less. Also, the output layer is read at every step and is ${fmtGB(z.headBytes)} of the ${fmtGB(b.int4)} file, in BF16. Our arithmetic.</p>`,
    ],
    callout: { kind: 'warn', text: 'Our floors count bytes alone, embedding table included; measure tokens per second yourself before you promise a speed-up.' },
    changes: [['-', `floor ${fmtMs(s.fl.bf16)} to ${fmtMs(s.fl.int4)}`]], metrics: chips('decode step', 'bytes read', `floor ${fmtMs(s.fl.int4)}`),
    scene: () => barsCard(`Decode step floor, context ${fmtInt(CTX)} (our arithmetic)`, [
      { label: 'BF16', v: s.fl.bf16, text: fmtMs(s.fl.bf16), color: COL.changed },
      { label: 'GPTQ eight-bit', v: s.fl.int8, text: fmtMs(s.fl.int8), color: COL.mixed },
      { label: 'GPTQ four-bit', v: s.fl.int4, text: fmtMs(s.fl.int4), color: COL.hit },
    ], 'floors, not measurements'),
  },
  {
    short: 'What loads', chapter: 'concept', title: `Which GPTQ files vLLM loads`,
    body: [
      `<p>vLLM ${VERSION} runs GPTQ files through one class; its docstring reads: "${say('className')}" It is registered under ${CMD.names}, which are one loader with three names. Its table of allowed (bits, symmetric) pairs holds only ${code('typeMap4')} and ${code('typeMap8')} that is, four bits symmetric and eight bits symmetric. Anything else raises "${say('unsupported')}". Read from the code, not run.</p>`,
      `<p>The grid is a separate matter. The paper rounds on "${say('asym')}", while vLLM's loader takes symmetric files. The repair does not care. In the paper's words, "${say('anyGrid')}".</p>`,
      `<p><b>Activation ordering</b> (act-order) is an option in the tools that rounds columns in order of how strongly their input fires, largest H diagonal first. It is an add-on, not the algorithm: the paper's own finding is that any fixed order does nearly as well. llm-compressor defaults to static ordering, "${say('actorder')}". compressed-tensors describes it: "${say('actStatic')}". vLLM no longer supports the group-wise kind. Its error begins "${say('descAct')}" and gives the fix: "${say('descActFix')}" "${say('descActEnd')}"</p>`,
      `<p>The settings in the real four-bit Qwen3-8B file (the keys vLLM reads are ${CMD.cfg}) say: four bits, group size ${GROUP}, no activation ordering, symmetric, output layer not quantized. By our reading these pass the loader's checks. We did not run it. It was made with ${raw(CMD.quantizer)}, whose own dampening setting is ${TOOLS.gptqmodelDamp}; llm-compressor's default is ${TOOLS.llcDamp}.</p>`,
      `<p>Two roads lead to vLLM. vLLM's quantization page: "${say('vllmStart')}". Its recipe for four-bit weights is ${raw(CMD.recipe)}.</p>`,
      `<p><b>Road one</b>, a community file made with GPTQModel, like the one above: by our reading vLLM loads it with the class above, so the checks above apply. <b>Road two</b>, llm-compressor: its example saves with ${code('saveComp')}. Our reading: that file is in compressed-tensors format, which vLLM reads with its compressed-tensors loader, not the class above. That loader has its own check on activation ordering, and its error begins "${say('ctActorder')}" and says the same kind is no longer supported; the fix it gives: "${say('ctActorderFix')}" without activation ordering. Read from the code, not run.</p>`,
    ],
    callout: { kind: 'tip', text: 'Before you build a file, check its bit width, symmetry and activation ordering against what the engine accepts.' },
    changes: [['+', 'four or eight bits, symmetric'], ['-', 'group-wise activation ordering']], metrics: chips('vLLM loader', 'a file in the right format', 'loads, by our reading'),
    scene: () => textCard('What the vLLM loader accepts for GPTQ', [
      'four bits, symmetric: yes',
      'eight bits, symmetric: yes',
      'anything else: error at load',
      'group-wise activation ordering: error',
    ], 'check before you build'),
  },
  {
    short: 'Quiet failures', chapter: 'concept', title: `Quiet ways it goes wrong`,
    body: [
      `<p><b>Dead inputs.</b> An input that never fires in the calibration text has a zero on H's diagonal. llm-compressor's code comment: "${say('dead')}" the weights, that is, the weight columns of dead inputs are set to zero. Our reading: if your real traffic does fire that input, the layer now ignores it. No source we saved measures how often this bites.</p>`,
      `<p><b>A silent switch to plain rounding.</b> If the factorization fails for a layer, llm-compressor falls back to plain rounding for it and logs a warning that those modules were quantized with ${code('fallback')}. The warning's advice starts: "${say('fallbackFix')}" and goes on to more calibration samples or shuffled data. A model can come out part GPTQ, part plain rounding, so read the log.</p>`,
      `<p><b>Mismatched calibration text.</b> The tools advise text like your deployment data. The paper used generic web text and still got its results; it did not test the mismatch. We found no source that says how often it matters.</p>`,
      `<p><b>Docs against code.</b> The GPTQModifier docstring's sample recipe sets ${raw(say('llcDocDamp'))}, while the code's default is ${raw(say('llcDamp'))}. Trust the code.</p>`,
    ],
    callout: { kind: 'warn', text: 'GPTQ can turn into plain rounding on some layers without failing the run: read the log.' },
    changes: [['~', 'some layers may fall back to plain rounding']], metrics: chips('quantization run', 'read the log', 'know what you rounded'),
    scene: () => textCard('Check after a GPTQ run', [
      'any layers rounded the plain way?',
      'inputs with zero H: their weights are zeroed',
      'calibration text like your traffic?',
      'trust the code over the docs page',
    ], 'read the log'),
  },
  {
    short: 'Summary', chapter: 'result', title: `Keep what the layer says`,
    body: [
      `<p>GPTQ rounds a layer's columns left to right. After each column it pushes the rounding error onto the columns not yet rounded, using H, a table of which inputs move together. The aim is the layer's output, not each weight: in our demo the weight error rose ${times(d.wtX, 1)} while the output error fell ${times(d.outX)}. With inputs that never move together it gives the same codes as plain rounding.</p>`,
      `<p>The authors name its limits. It does not quantize activations: "${say('noAct')}". Speed comes only from fewer bytes read: "${say('noSpeed')}". Against AWQ: Hugging Face's picker lists GPTQ for "${say('hfBest')}" and says "${say('hfLead')}" Our saved sources disagree on which is ahead, each on its own models and tests. The AWQ paper: "${say('awqAhead')}" Kurtic et al.: "${say('kurticAhead')}" Lesson 5.32 teaches AWQ, and lesson 5.34 how to test on your own traffic.</p>`,
      `<p>Not done here: a GPTQ run on Qwen3-8B, a perplexity or a speed for the community file, any kernel timing. The floors are floors.</p>`,
      `<p>Next: AWQ (lesson 5.32).</p>`,
    ],
    callout: { kind: 'tip', text: 'Round, then repay the error on the columns still to come, and judge the result by the layer\'s answer.' },
    changes: [['+', 'error repaid on later columns'], ['~', 'judged on the layer output']], metrics: chips('one layer', 'calibration text', 'same answer, fewer bytes'),
    scene: () => textCard('GPTQ in four lines', [
      'round a column to the grid',
      'push its error onto the later columns',
      'the aim: the same layer output',
      'weight-only; speed from fewer bytes read',
    ], 'repay the error, keep the answer'),
  },
];

export const lesson = {
  id: 'gptq', number: '5.31', track: 'Track 5: Inference engineering', section: 'F. Smaller numbers',
  title: 'GPTQ',
  summary: `How rounding one column at a time and repaying the error on the other columns keeps a layer's output close, what it costs to run, and what it does to Qwen3-8B's bytes, with a demo you can run.`,
  minutes: 18, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '5.32 AWQ', nextHref: '#/5.32/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why the layer output, not the weights, is the aim', step: 2 },
    { text: 'The repair, by hand and for a whole row', step: 4 },
    { text: 'When it helps and when it does not', step: 5 },
    { text: 'The bytes and the floor for Qwen3-8B', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./gptq.py', import.meta.url), 'The Qwen3-8B byte counts and decode floor, then GPTQ on the made-up two-row layer with its step log and checks. Change the weights, the sample inputs or the block size and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/gptq/math.js'),
  },
};
