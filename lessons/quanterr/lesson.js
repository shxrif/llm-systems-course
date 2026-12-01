// Lesson 5.30: where quantization error comes from. Every fact comes from ./math.js; no number is typed here
// (tests/check-quanterr.mjs fails if one is).
import {
  story, quiz, say, CMD, FORMULA, EXPR, DEMO, HAND, GRID, TWO, REAL, CFG, OUT, PAPER, GROUPS, SCALE_BYTES,
  SOURCES, CHECKED, WORK, DEEPER, M, G, CTX, label, fmtInt, fmtMs, fmtGB, fmtMB, times, pct, f2, f3, f4, f5, perSec,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), d = s.demo, T = DEMO.sizes[0], G1 = DEMO.sizes[1], G2 = DEMO.sizes[2];
const clean = d.clean[T], big = d.big[T], inn = d.inside[G1].inn, out = d.inside[G1].out, inn2 = d.inside[G2].inn, out2 = d.inside[G2].out;
const R = s.rot;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (what, price, gives) => ({ what: metric(what, 'what we look at'), price: metric(price, 'what it costs'), gives: metric(gives, 'what we learn') });
const bitsName = (b) => `INT${b}`;
const HEAD = s.head, I4 = s.int4g128, I8 = s.sizes[1], REAL_RATIO = s.est.ratio;
const SHORT = ['BF16', label({ bits: DEMO.wide, group: G1 }), label({ bits: DEMO.bits, group: G1 }), 'real file', 'head too'];
const [NE_BF, NE_I8, , NE_REAL] = s.floorsNoEmb;
const F = s.floors, F_BF = F[0], F_I8 = F[1], F_I4 = F[2], F_REAL = F[3], F_HEAD = F[4];

const steps = [
  {
    short: 'The question', chapter: 'problem', title: 'Fewer bytes to read, at what price?',
    body: [
      `<p>Lesson 5.25 gave a floor for one decode step: the GPU must read every weight, so a step cannot take less than the bytes it reads divided by memory bandwidth. For Qwen3-8B in BF16 on one H100 that is ${fmtGB(M.weightBytes)} of weights, and a floor of ${fmtMs(s.plain)} a token (${perSec(s.plainTok)}) at a context of ${fmtInt(CTX)} tokens. It is a floor by our model, not a measurement. Our floor counts every stored weight, including the embedding table that a decode step only looks up, the same model as lesson 5.12 and the BF16 floor. (In this course a GB is a billion bytes.)</p>`,
      `<p><b>Quantization</b> stores each weight in fewer bits. An ${bitsName(DEMO.bits)} weight is one of only ${fmtInt(s.grid.levels4)} values, so the file is smaller and the floor is shorter. But a weight moved onto a coarser grid is a different number. That difference is the <b>quantization error</b>. In the bars below, ${label({ bits: DEMO.bits, group: G1 })} means groups of ${G1}: one scale for every ${G1} weights. A later step explains groups.</p>`,
      `<p>This lesson asks three things: where the error comes from, how big outliers and group scales make it worse or contain it, and how many bytes we really save.</p>`,
    ],
    callout: { kind: 'insight', text: 'Fewer bits means fewer bytes to read, but every weight is now rounded.' },
    changes: [['+', 'fewer bytes per step'], ['-', 'exact weights']], metrics: chips('Qwen3-8B weights', 'rounding error', 'a shorter floor'),
    scene: () => barsCard('Weights Qwen3-8B reads per step', [
      { label: 'BF16', v: M.weightBytes, text: fmtGB(M.weightBytes), color: COL.own },
      { label: label({ bits: DEMO.wide, group: G1 }), v: I8.bytes, text: fmtGB(I8.bytes), color: COL.mixed },
      { label: label({ bits: DEMO.bits, group: G1 }), v: I4.bytes, text: fmtGB(I4.bytes), color: COL.hit },
    ], 'fewer bytes, rounded weights'),
  },
  {
    short: 'Bytes by part', chapter: 'concept', title: 'Only the matrices shrink',
    body: [
      `<p>A <b>weight</b> is one stored number. Counted from Qwen3-8B's config, the model has ${fmtInt(s.p.total)} of them, which matches the Hugging Face count. Four parts: the ${fmtInt(s.p.linear)} weights in the big matrices of every layer (attention and feed-forward, ${pct(s.p.linearShare)} of all), the ${fmtInt(s.p.embed)}-weight embedding table (a lookup of one row per token), the ${fmtInt(s.p.head)}-weight output layer <code>lm_head</code> (it turns the last hidden state into one score per token), and ${fmtInt(s.p.norms)} norm weights. Qwen3-8B does not share the embedding with the output layer, so they are two separate matrices.</p>`,
      `<p>The usual recipe in vLLM's docs quantizes the matrices and leaves the output layer alone: ${code('recipe')}. The recipe's ${raw(CMD.w4)} means four-bit weights and sixteen-bit activations (a later step says more). The embedding is a lookup, not a matrix multiply, so our reading is that it stays too. A later step checks that reading against a real file. So ${fmtInt(s.p.rest)} weights, ${pct(s.p.restShare)}, stay sixteen-bit (${fmtGB(s.p.restBytes)}). For a model this small that is a lot.</p>`,
    ],
    callout: { kind: 'insight', text: 'Quantizing the matrices cannot shrink a file by the full bit ratio: the output layer and norms stay sixteen-bit, and our reading is that the embedding does too.' },
    changes: [['~', `${pct(s.p.restShare)} of the weights stay in BF16 (our reading)`]], metrics: chips('count of weights', 'none yet', `${pct(s.p.linearShare)} can shrink`),
    scene: () => tableCard('Qwen3-8B weights, by part', [['part', 14, 'start'], ['weights', 406, 'end']], [
      ['matrices', fmtInt(s.p.linear)],
      ['embedding', fmtInt(s.p.embed)],
      ['lm_head', fmtInt(s.p.head)],
      ['norms', fmtInt(s.p.norms)],
      ['total', fmtInt(s.p.total)],
    ], 'only the matrices shrink', 4),
  },
  {
    short: 'The grid', chapter: 'concept', title: 'Rounding onto a grid',
    body: [
      `<p>Quantizing means choosing a <b>grid</b> of evenly spaced values and moving each weight to the nearest grid point. The <b>scale</b> S is the gap between two neighbours. A <b>zero point</b> Z is the whole number that stands for the real value zero. The weight is stored as a small whole number q, and read back as ${raw(FORMULA.affine)}.</p>`,
      `<p>Hugging Face's guide works one example: a range from ${GRID.lo} to ${GRID.hi} stored in ${bitsName(DEMO.wide)}, ${fmtInt(s.grid.steps)} steps. The scale S is ${f4(s.grid.S)}, Z is ${s.grid.Z}. "${say('hfExample')}"</p>`,
      `<p>A weight is never moved by more than half a step. If weights lie evenly between grid points, the typical error is about step ÷ the square root of twelve (a textbook rule, not in our saved sources). We checked it on made-up weights: ${f5(d.theory)} predicted, ${f5(clean.rms)} measured.</p>`,
      `<p>How many grid points? ${bitsName(DEMO.wide)} has ${fmtInt(s.grid.levels8)}, ${bitsName(DEMO.bits)} has ${fmtInt(s.grid.levels4)}. "${say('hfInt4')}"</p>`,
    ],
    callout: { kind: 'tip', text: `Rule of thumb: ${FORMULA.rms}. Halve the step, halve the error.` },
    changes: [['+', `${fmtInt(s.grid.levels4)} values at ${bitsName(DEMO.bits)}`], ['~', 'weight moved to nearest point']], metrics: chips('one weight', `up to half a step`, `${f3(s.grid.err)} error here`),
    scene: () => tableCard(`The Hugging Face example, ${bitsName(DEMO.wide)}`, [['item', 14, 'start'], ['value', 406, 'end']], [
      ['range', `${GRID.lo} to ${GRID.hi}`],
      ['scale S', f4(s.grid.S)],
      ['zero point Z', String(s.grid.Z)],
      [`${GRID.x} stored as`, String(s.grid.q)],
      ['read back', f3(s.grid.back)],
      ['error', f3(s.grid.err)],
    ], 'half a step at most', 5),
  },
  {
    short: 'The rule', chapter: 'concept', title: 'The rule the engine toolchain uses',
    body: [
      `<p>Plain rounding to the nearest grid point has a name in the papers: RTN, round to nearest. "${say('gRtn')}" The GPTQ paper's grid: "${say('gRow')}"</p>`,
      `<p>The four-bit file we open later is <b>symmetric</b> (its config says so). A symmetric rule needs no zero point, only the scale. The rule below is the compressed-tensors rule, which vLLM's tools use. The real file was made by gptqmodel, and no saved source shows that tool uses the same divisor, so for that file the rule is our reading.</p>`,
      `<p>In ${raw('calculate_qparams')} the scale is ${code('ctScale')}, where ${code('ctSpan')}: the highest code minus the lowest. For ${bitsName(DEMO.bits)} the codes run from ${DEMO.qmin} to ${DEMO.qmax}, so the span is ${DEMO.qmax} − (${DEMO.qmin}) = ${s.span}, and half of that is ${s.half}. That is the divisor. A different function finds the codes: it sets ${code('ctPow')} (that is ${s.grid.levels4}) and then ${code('ctMin')} and ${code('ctMax')}. The rounding function then does ${code('ctClamp')} and ${code('ctRound')}, with the code range passed in as <code>min</code> and <code>max</code> (our reading).</p>`,
      `<p>Our reading of that code, and our arithmetic: the largest weight lands at ${s.half} steps from zero, but the highest code is one lower than that, so it is cut to the top code. Take ${HAND.w[HAND.w.length - 1]} as the largest weight: the scale is ${f2(s.hand.scale)}, the top code is ${s.hand.plusCode}, and it reads back as ${f2(s.hand.plusBack)}. The biggest weight reads back ${f2(s.hand.plusErr)} low, exactly half a step (${f2(s.hand.halfStep)}). The most negative weight lands at minus ${s.half}, inside the range, and rounds to ${s.hand.minusCode}, half a step past it. So the top of the grid clips by half a step.</p>`,
    ],
    callout: { kind: 'tip', text: `Symmetric rule: ${CMD.scaleRule}.` },
    changes: [['+', 'the rule needs one scale, no zero point'], ['~', 'top code clips by half a step']], metrics: chips('scale rule', `half a step at the top`, `${f2(s.hand.scale)} scale here`),
    scene: () => tableCard(`${bitsName(DEMO.bits)} symmetric, largest weight ${HAND.w[HAND.w.length - 1]}`, [['item', 14, 'start'], ['value', 406, 'end']], [
      ['divisor', String(s.half)],
      ['scale', f2(s.hand.scale)],
      ['top code', String(s.hand.plusCode)],
      ['reads back', f2(s.hand.plusBack)],
      ['error', f2(s.hand.plusErr)],
      ['bottom code', String(s.hand.minusCode)],
    ], 'the top clips', 4),
  },
  {
    short: 'One outlier', chapter: 'concept', title: 'One big weight stretches the grid',
    body: [
      `<p>The scale follows the largest value in the list it covers. "${say('hfOutlier')}" An <b>outlier</b> is a value far outside the others.</p>`,
      `<p>Our demo, with made-up weights (no real Qwen3-8B weight was read; the sources give no outlier sizes for it): ${fmtInt(DEMO.n)} weights drawn near zero with spread ${DEMO.sigma}, in ${bitsName(DEMO.bits)}, one scale for all. Then we plant one weight ${DEMO.big}, ${fmtInt(d.bigSigmas)} times the spread (our choice, not a measured value). The scale grows from ${f5(clean.scale)} to ${f5(big.scale)}, ${times(d.stretch, 1)} bigger. Of the other ${fmtInt(big.count)} weights, ${pct(big.zeroShare)} now round to zero (${pct(clean.zeroShare)} before). The typical error goes from ${pct(d.sigmaShareClean, 0)} to ${pct(d.sigmaShareBig, 0)} of the weights' own spread: the grid has stopped telling them apart. LLM.int8() describes the same effect for activations: "${say('liEmpty')}"</p>`,
      `<p>SmoothQuant puts a number on it: ${raw(FORMULA.levels)}. "${say('sqLevels')}" SmoothQuant writes it for eight-bit activations; we use the same formula for our four-bit weights, where the other weights keep ${f2(d.levels)} levels of ${fmtInt(s.grid.levels4)}.</p>`,
      `<p>More bits survive it: at ${bitsName(DEMO.wide)}, the same demo has a typical error of ${pct(d.int8.sigmaShare)} of the spread.</p>`,
    ],
    callout: { kind: 'warn', text: 'One outlier does not break itself. It breaks every other weight that shares its scale.' },
    changes: [['~', `${times(d.stretch, 1)} bigger step`], ['-', `${pct(big.zeroShare)} of the others round to zero (${pct(clean.zeroShare)} before)`]], metrics: chips('one scale, one outlier', `${pct(big.zeroShare)} rounded to zero`, `${f2(d.levels)} usable levels`),
    scene: () => barsCard('Other weights that round to zero (made up)', [
      { label: 'no outlier', v: clean.zeroShare, text: pct(clean.zeroShare), color: COL.hit },
      { label: 'one outlier', v: big.zeroShare, text: pct(big.zeroShare), color: COL.changed },
    ], 'the grid is stretched'),
  },
  {
    short: 'Groups', chapter: 'concept', title: 'Groups keep the damage in one place',
    body: [
      `<p>The fix is more than one scale. Scales come in three sizes. One for the whole tensor. One per row of the matrix: "${say('hfChannel')}" Or one per <b>group</b>, a run of neighbouring weights that share one scale. "${say('hfNarrower')}" The LLM.int8() paper's words: "${say('liBlock')}"</p>`,
      `<p>By hand, with eight weights and one big one: ${HAND.w.join(', ')}. The rule is the one from the earlier step: symmetric ${bitsName(DEMO.bits)}, scale = absmax ÷ ${s.half}. A tie goes to the even code (our rounding; the code calls torch.round, whose tie rule is not in our saved sources). The weight ${HAND.w[4]} is exactly half a step when the scale is ${f2(s.hand.scale)}, so it rounds to zero. There are ${s.hand.rows[0].small} non-zero small weights (one more small weight is already zero). In groups of ${s.hand.rows[0].g}, ${s.hand.rows[0].lost} of the ${s.hand.rows[0].small} round to zero. In groups of ${s.hand.rows[1].g}, ${s.hand.rows[1].lost}. In groups of ${s.hand.rows[2].g}, ${s.hand.rows[2].lost}.</p>`,
      `<p>Same in the ${fmtInt(DEMO.n)}-weight demo. With groups of ${G1}, only the group that holds the outlier suffers: its other ${fmtInt(inn.count)} weights are ${pct(inn.zeroShare)} zeros, while the other ${fmtInt(out.count)} weights are ${pct(out.zeroShare)}, close to the ${pct(d.clean[G1].zeroShare)} of the no-outlier run with groups of ${G1}. With groups of ${G2}, the damaged group has ${fmtInt(inn2.count)} others, ${pct(inn2.zeroShare)} zeros, and ${fmtInt(out2.count)} weights elsewhere are ${pct(out2.zeroShare)}. Over all the other weights the typical error, as a share of the weights' own spread, falls from ${pct(d.bigShare[T], 0)} (one scale) to ${pct(d.bigShare[G1], 0)} and ${pct(d.bigShare[G2], 0)}.</p>`,
    ],
    callout: { kind: 'insight', text: 'Groups do not remove outliers. They fence each one into its own group.' },
    changes: [['-', `damage in one group, not the tensor`]], metrics: chips('scale per group', 'more scales to store', `${s.hand.rows[2].lost} lost, from ${s.hand.rows[0].lost}`),
    scene: () => tableCard('Eight weights, one big one', [['group size', 14, 'start'], ['non-zero small weights rounded to zero', 406, 'end']], s.hand.rows.map((r) => [String(r.g), `${r.lost} of ${r.small}`]), 'smaller groups lose less', 2),
  },
  {
    short: 'The price', chapter: 'concept', title: 'What a group costs',
    body: [
      `<p>Each group stores one scale, a sixteen-bit number (${fmtInt(SCALE_BYTES)} bytes). Spread over the group, that is ${raw(FORMULA.group)} (scale only; "${say('hfGroupCost')}"). For example, ${s.costs.map((c) => `groups of ${c.g} add ${f3(c.scale)} bit per weight, ${f3(c.total4)} in all at ${bitsName(DEMO.bits)}`).join('; ')}. Hugging Face says GPTQ "${say('hfDefault')}".</p>`,
      `<p>Our accounting counts the scale only. A real file also stores zero points (the whole number that stands for real zero, as in the step on the grid) and an index (our reading: one whole number per input column that says which group it is in). The symmetric rule does not need zero points, but the GPTQ layout keeps a packed zero-point tensor anyway: vLLM's loader code declares a <code>qzeros</code> tensor, and the real-file step uses it in the byte count (our reading). For Qwen3-8B in groups of ${G1}, the scales add up to ${fmtMB(I4.scales)} (our arithmetic).</p>`,
      `<p>Some four-bit float formats build the group scale into the format. NVIDIA's table, MXFP4 column: "${say('mxfp4')}". NVFP4 column: "${say('nvfp4')}". LLM Compressor stores the MXFP4 scale in one byte: "${say('mxByte')}". That is ${f2(s.mx.mxfp4.bits)} bits per value for MXFP4 and ${f2(s.mx.nvfp4.bits)} for NVFP4, our arithmetic; the blog says of NVFP4: "${say('nvfp4Bits')}" It adds a second scale on top: "${say('nvfp4Tensor')}", which those bits leave out. These formats belong to lesson 5.33.</p>`,
    ],
    callout: { kind: 'tip', text: `Smaller groups contain outliers better and cost more bits. GPTQ defaults to groups of ${G1} (Hugging Face).` },
    changes: [['+', `${f3(s.costs[0].scale)} bit per weight at ${G1}`], ['+', `${f2(s.costs[2].scale)} bit at ${GROUPS[2]}`]], metrics: chips('one scale per group', `${f3(s.costs[0].scale)} to ${f2(s.costs[2].scale)} bit per weight`, 'contained outliers'),
    scene: () => tableCard('Cost of a sixteen-bit scale per group', [['group', 14, 'start'], ['extra bits', 250, 'end'], ['total', 406, 'end']], s.costs.map((c) => [String(c.g), f3(c.scale), f3(c.total4)]), 'smaller groups cost more', 0),
  },
  {
    short: 'Whole model', chapter: 'concept', title: 'Not four times smaller',
    body: [
      `<p>Take the bytes for the matrices (bits plus scales) and add the ${fmtGB(s.p.restBytes)} that stays BF16 (${EXPR.rest}). Our arithmetic for Qwen3-8B, against BF16 at ${fmtGB(s.p.bf16Bytes)}:</p>`,
      `<p>${s.sizes.map((x) => `${x.name}: ${fmtGB(x.bytes)} (${times(x.ratio)} smaller)`).join('; ')}. These ratios are our estimate (scales only) divided into the BF16 weights.</p>`,
      `<p>Sixteen bits down to ${DEMO.bits} would make the file ${times(s.fullFourX, 0)} smaller. Our estimate at groups of ${G1} is ${times(I4.ratio)}, because ${pct(s.p.restShare)} of the weights stay sixteen-bit and the scales add a little. The real file in the next step also stores zero points and an index. Its ratio against the BF16 file is ${times(REAL_RATIO)}, the number to quote. If the output layer were also quantized (${label({ bits: DEMO.bits, group: G1 })} for it too), the file would be ${fmtGB(HEAD.bytes)}, ${fmtGB(s.headSaved)} less. The usual recipe keeps it, as the step on parts said (our reading, confirmed in the real-file step).</p>`,
    ],
    callout: { kind: 'warn', text: 'Quote the whole file, not the bit ratio. The part that stays sixteen-bit matters most for a small model.' },
    changes: [['~', `${times(I4.ratio)} instead of ${times(s.fullFourX, 0)}`]], metrics: chips('Qwen3-8B, whole file', `${fmtGB(s.p.restBytes)} stays BF16`, `${fmtGB(I4.bytes)} at ${label({ bits: DEMO.bits, group: G1 })}`),
    scene: () => tableCard('Qwen3-8B after rounding (our arithmetic)', [['setting', 14, 'start'], ['size', 270, 'end'], ['smaller (scales only)', 406, 'end']], s.sizes.map((x) => [x.name, fmtGB(x.bytes), times(x.ratio)]), 'not four times', 3),
  },
  {
    short: 'A real file', chapter: 'concept', title: 'Our estimate against a real four-bit file',
    body: [
      `<p>A community file, <code>${REAL.repo}</code> (not an official Qwen file; made with ${REAL.maker}), has a config you can read: bits ${CFG.bits}, group size ${CFG.group_size}, symmetric ${String(CFG.sym)}, <code>desc_act</code> ${String(CFG.desc_act)}, <code>lm_head</code> ${String(CFG.lm_head)}. vLLM's GPTQ loader reads those keys: ${code('vllmKeys')}</p>`,
      `<p>Our estimate of the layout (our reading, not a look inside the file): ${EXPR.estimate}. That is ${fmtInt(s.est.total)} bytes. The real two files, ${raw(EXPR.shards)}, add up to ${fmtInt(s.est.real)}, ${fmtInt(s.est.diff)} bytes more (${pct(s.est.diffShare, 3)}). The GPTQ format stores zero points even when the file is symmetric (our reading). We did not trace those bytes, and a matching total can hide errors that cancel, so the match supports our total, not each piece.</p>`,
      `<p>The Hub's own count for the file lists ${fmtInt(REAL.hubInt)} weights in the integer type (the file packs several codes into each whole number; the Hub counts each four-bit code as one weight, our reading from the match) and ${fmtInt(REAL.hubBf16)} in BF16. The first is exactly our count of the matrices; the second is exactly our embedding, output layer and norms. So our earlier reading holds: they stay BF16. The five BF16 files add up to ${fmtInt(s.est.bf16File)} bytes. Real file against BF16 file: ${fmtInt(s.est.bf16File)} ÷ ${fmtInt(s.est.real)} = ${times(REAL_RATIO)} smaller, the number lesson 5.31 prints too. ${pct(s.est.restShare)} of the four-bit file is the BF16 rest.</p>`,
    ],
    callout: { kind: 'insight', text: `Our byte total matches the real file to ${pct(s.est.diffShare, 3)}. The Hub parameter split confirms which weights stay BF16. The sizes of scales, zero points and index are our reading.` },
    changes: [['+', `${times(REAL_RATIO)} smaller than the BF16 file`]], metrics: chips('a real checkpoint', `${fmtGB(s.est.real)} on disk`, `${pct(s.est.diffShare, 3)} off our estimate`),
    scene: () => tableCard('Estimate against the real file (bytes)', [['piece', 14, 'start'], ['bytes', 406, 'end']], [
      [`${DEMO.bits}-bit codes`, fmtInt(s.est.qweight)],
      ['sixteen-bit scales', fmtInt(s.est.scales)],
      ['zero points', fmtInt(s.est.qzeros)],
      ['index', fmtInt(s.est.gidx)],
      ['BF16 rest', fmtInt(s.est.rest)],
      ['our estimate', fmtInt(s.est.total)],
      ['real file', fmtInt(s.est.real)],
    ], 'estimate meets the file', 6),
  },
  {
    short: 'The floor', chapter: 'concept', title: 'What the floor allows',
    body: [
      `<p>Same floor model as lesson 5.25, one decode step at a context of ${fmtInt(CTX)}: weights, plus the KV cache read, plus one token written, at the H100's ${G.bandwidthTBs} TB/s (the data-sheet peak). Batch of one. The KV cache stays BF16 in every row. INT8 here means weights only. Our floor counts every stored weight, including the embedding table that a decode step only looks up. Floors by our model: ${F.map((f) => `${f.name} ${fmtGB(f.bytes)}, ${fmtMs(f.s)} (${times(f.speedup)} lower than BF16)`).join('; ')}.</p>`,
      `<p>The other reading leaves out the embedding table (${EXPR.embedBytes}, ${fmtGB(s.embedBytes)}, from the config). Then: ${[[F_BF, NE_BF, ''], [F_I8, NE_I8, ' (our estimate)'], [F_REAL, NE_REAL, '']].map(([f, n, note]) => `${f.name}${note} ${fmtGB(n.bytes)}, ${fmtMs(n.s)} (${times(n.speedup)} lower than BF16)`).join('; ')}.</p>`,
      `<p>These are floors by our model, not speeds. They ignore the cost of unpacking four-bit codes and how close a real kernel gets to full bandwidth. Hugging Face: "${say('hfDequant')}" It also says: "${say('hfQuarter')}" Our floor for the real file is ${times(F_REAL.speedup)} lower, not four times.</p>`,
      `<p>The GPTQ paper measured a speed-up, for another model: its ${PAPER.optBits}-bit OPT-175B went from ${PAPER.optMs[0]} ms to ${PAPER.optMs[1]} ms a token (${times(s.paperX)}) on A100 GPUs, but its FP16 run used ${PAPER.gpus[0]} GPUs and the ${PAPER.optBits}-bit run ${PAPER.gpus[1]} (${say('gTable')}). They explain: "${say('gKernel')}" No source we saved measures Qwen3-8B.</p>`,
    ],
    callout: { kind: 'warn', text: 'A floor by our model is not a speed. Measure on your GPU.' },
    changes: [['-', `${fmtMs(F_BF.s)} to ${fmtMs(F_REAL.s)} floor`]], metrics: chips('one decode step', 'not measured', `floor ${times(F_REAL.speedup)} lower`),
    scene: () => barsCard('Step floor, ms (our arithmetic)', F.map((f, i) => ({ label: SHORT[i], v: f.s, text: fmtMs(f.s), color: i === 0 ? COL.own : COL.hit })), 'a floor by our model, not a result'),
  },
  {
    short: 'Other outliers', chapter: 'concept', title: 'The other half: outliers in activations',
    body: [
      `<p>Everything so far rounded <b>weights</b>. The big outliers in the papers are in <b>activations</b>, the numbers flowing between layers. LLM.int8(): "${say('liActs')}" SmoothQuant sees the same: "${say('sqFixed')}", about ${fmtInt(OUT.sqTimes)} times larger than most values. The two papers studied OPT, BLOOM and GLM models, not Qwen3. LLM.int8() saw plain eight-bit rounding fail from about ${OUT.liSlowB} billion parameters: "${say('liScale')}" Qwen3-8B is bigger than that, but we have no measurement of its outliers.</p>`,
      `<p>That matters only if activations are quantized too. Hugging Face: "${say('hfWeightOnly')}" A ${CMD.w4} file (four-bit weights, sixteen-bit activations) does not meet them. A ${CMD.w8} file (eight-bit weights and activations) is where they bite. Its fix in LLM.int8(): ${pct(OUT.liDimShare, 1)} of the feature dimensions go through a sixteen-bit multiply, the rest through eight-bit, "${say('liMixed')}"</p>`,
      `<p>LLM.int8()'s run-time note has two halves. "${say('liSlow')}" Then: "${say('liFast')}" Qwen3-8B is above ${OUT.liSlowB} billion parameters, and the paper has no measurement for a model of its size. GPTQ's paper: "${say('gInt8')}" Our reading: fewer bytes help speed only with a kernel built for them (GPTQ's paper credits its kernel: "${say('gKernel')}"); that is lesson 5.33's subject. A third way, moving the difficulty from activations into the weights, is SmoothQuant's trick (lesson 5.32).</p>`,
    ],
    callout: { kind: 'insight', text: `In our made-up demo, groups contain a weight outlier; real Qwen3-8B weights were not measured. Activation outliers matter when activations are quantized, as in ${CMD.w8}.` },
    changes: [['~', 'outliers sit in activations, in a few fixed channels']], metrics: chips('LLM.int8(), SmoothQuant', 'seen in other models', `${CMD.w4} avoids them`),
    scene: () => textCard('Two places for outliers', [
      'weights: groups contain our planted one',
      'activations: fixed channels, large',
      `${CMD.w4}: activations stay sixteen-bit`,
      `${CMD.w8}: activations rounded too`,
    ], 'weights now, activations later'),
  },
  {
    short: 'Rotate first', chapter: 'concept', title: 'Rotate before you round',
    body: [
      `<p>One outlier stretches the scale. So spread the outlier out before rounding. A <b>rotation</b> turns a list of numbers into a new list with the same total length, but with the big value shared among many entries. The QuaRot paper (Ashkboos et al.) does this to a whole model. Its abstract: "${say('quarot')}" We read only the abstract, not the method or its tables.</p>`,
      `<p>Why does it work? Our reading: a rotation keeps the length of the list (the square root of the sum of squares) but not the largest entry. Our made-up list has one planted outlier of ${f2(DEMO.big)}. After a Hadamard rotation (a fixed, standard kind of rotation, our choice for this demo) the length stays ${f3(R.normBefore)} against ${f3(R.normAfter)}, yet the largest entry drops from ${f3(R.maxBefore)} to ${f3(R.maxAfter)}, about ${times(R.shrink, 1)} smaller. The scale follows the largest entry, so the grid gets finer for everyone.</p>`,
      `<p>The check, on the same ${fmtInt(DEMO.n)} made-up weights, one ${bitsName(DEMO.bits)} scale for the whole list: the typical error is ${pct(R.shareBefore, 0)} of the spread without the rotation and ${pct(R.shareAfter, 0)} with it. Zeros among the weights fall from ${pct(R.zerosBefore, 0)} to ${pct(R.zerosAfter, 0)}. Rotating back gives the original list up to rounding noise of the computer, so the model output does not change if nothing is rounded. This is our demo on made-up weights, not a measurement of QuaRot or of any real model.</p>`,
    ],
    callout: { kind: 'insight', text: 'A rotation keeps the length of the list and shrinks its largest entry, so one scale fits everything better. This is our made-up demo, not a QuaRot result.' },
    changes: [['~', `largest entry ${times(R.shrink, 1)} smaller after rotation (our demo)`]], metrics: chips('our made-up weights', 'a rotation to apply', `error ${pct(R.shareBefore, 0)} to ${pct(R.shareAfter, 0)} of the spread`),
    scene: () => barsCard('Typical error, as a share of the spread (our demo)', [
      { label: 'rounded as is', v: R.shareBefore, text: pct(R.shareBefore, 0), color: COL.own },
      { label: 'rotated first', v: R.shareAfter, text: pct(R.shareAfter, 0), color: COL.hit },
    ], 'rotate, then round'),
  },
  {
    short: 'Two errors', chapter: 'concept', title: 'Closest weight, or closest answer?',
    body: [
      `<p>Error can be measured at three levels: on the weights (W minus its rounded copy), on the layer's output (what that difference does to real inputs), and on the task (a score on a test). They need not agree.</p>`,
      `<p>A tiny example, made up. Two weights ${TWO.w[0]} and ${TWO.w[1]}, always multiplied by the same input (${TWO.x[0]}) and added, on a grid with step ${TWO.step}. By <b>squared weight error</b> we mean the sum of the squared differences between each weight and its rounded copy. Rounding each to the nearest point gives ${s.two.near.join(' and ')}: each weight moves by ${f2(s.two.nearMove)}, so the squared weight error is ${f4(s.two.nearW)}, but the layer's answer is ${f2(s.two.nearSum)} instead of ${f2(s.two.truth)}, off by ${f2(s.two.nearOut)}. Round one down and one up, ${s.two.alt.join(' and ')}: the weights move by ${s.two.altMoves.map(f2).join(' and ')}, so the squared weight error is larger, ${f4(s.two.altW)} (${times(s.two.wRatio)}), yet the answer is ${f2(s.two.altSum)}, off by only ${f2(s.two.altOut)}, ${times(s.two.outRatio, 0)} better.</p>`,
      `<p>So "round each weight as close as possible" is not "make the layer's answers as close as possible". The next lesson, GPTQ (5.31), uses real inputs to choose the rounding so the answers stay close.</p>`,
    ],
    callout: { kind: 'insight', text: 'What counts is the layer output. Errors on the same input can cancel.' },
    changes: [['~', 'squared weight error up, output error down']], metrics: chips('two weights, one answer', `squared weight error ${times(s.two.wRatio)}`, `answer ${times(s.two.outRatio, 0)} closer`),
    scene: () => tableCard('Two weights, same input (made up)', [['choice', 14, 'start'], ['squared weight error', 270, 'end'], ['answer off by', 406, 'end']], [
      [`nearest: ${s.two.near.join(', ')}`, f4(s.two.nearW), f2(s.two.nearOut)],
      [`other: ${s.two.alt.join(', ')}`, f4(s.two.altW), f2(s.two.altOut)],
    ], 'the answer is what counts', 1),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'Where the error comes from, in order',
    body: [
      `<p>Four sources. The <b>grid</b>: every weight moves by up to half a step. The <b>outlier</b>: one big value sets the scale and the rest lose their detail. The <b>group scale</b>: contains the outlier in its group, for a price in bits. The <b>layer</b>: what counts is the output, not each weight.</p>`,
      `<p>And three limits on the gain: ${pct(s.p.restShare)} of the weights stay sixteen-bit, so the real file is ${times(REAL_RATIO)} smaller than the BF16 file, not ${times(s.fullFourX, 0)}; the floor of ${fmtMs(F_REAL.s)} is a floor by our model, not a speed; and activation outliers belong to the weight-and-activation methods.</p>`,
      `<p>Next: GPTQ (lesson 5.31).</p>`,
    ],
    callout: { kind: 'tip', text: 'Read the config, count the bytes by part, say what the floor counts, and compare outputs, not weights.' },
    changes: [['+', 'grid, outlier, group, layer']], metrics: chips('all', 'four sources of error', `${times(REAL_RATIO)} smaller file`),
    scene: () => textCard('Where quantization error comes from', [
      'the grid: up to half a step',
      'the outlier: stretches one scale',
      'the group: fences the outlier, costs bits',
      'the layer: the output is what counts',
    ], 'grid, outlier, group, layer'),
  },
];

export const lesson = {
  id: 'quanterr', number: '5.30', track: 'Track 5: Inference engineering', section: 'F. Smaller numbers',
  title: 'Where quantization error comes from',
  summary: `How rounding onto a grid creates error, how one outlier and a group scale make it worse or contain it, what a four-bit Qwen3-8B file really weighs, and what that allows for the decode floor.`,
  minutes: 18, // reading time: our estimate, the one number not computed
  level: 'Advanced', nextLesson: '5.31 GPTQ', nextHref: '#/5.31/1',
  metrics: [{ key: 'what', label: 'Looks at' }, { key: 'price', label: 'Costs' }, { key: 'gives', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What stays sixteen-bit, and the real byte count', step: 2 },
    { text: 'How a grid and one outlier make error', step: 5 },
    { text: 'What groups contain, and what they cost', step: 6 },
    { text: 'What the decode floor allows', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./quanterr.py', import.meta.url), 'Bytes by part, the rounding grid, one outlier against groups, file sizes and the decode floor for Qwen3-8B. Change the outlier size, the group size or the bits and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/quanterr/math.js'),
  },
};
