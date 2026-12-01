// Lesson 5.32: AWQ. Every fact comes from ./math.js; no number is typed here
// (tests/check-awq.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, PAPER, GB, HR, HFB, HAND, DEMO, NAME, GROUP, VERSION, SOURCES, CHECKED, WORK, DEEPER, SCALE_BYTES, ZERO_BITS,
  fmtInt, fmtMs, fmtGB, times, pct, f2, f3, f4, f5, sgn, bytesStr, CTX, HEADER_BYTES,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), d = s.d, e = s.e, H = s.h.rows, P = PAPER, T1 = P.t1.opt67, hr = s.hr, gb = s.gb;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const plain = (k) => say(k).split(String.fromCharCode(96)).join('');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const sizes = P.sizes.map((x) => `${x}B`), SCALE_BITS = SCALE_BYTES * 8, gapMs = s.gptqGap * 1000;
const alphaRows = [0, 2, 5, 9, 14, 19].map((i) => d.curve[i]);
const unit = H[1], first = H[0], last = H[H.length - 1], stop = H[2];

const steps = [
  {
    short: 'The puzzle', chapter: 'problem', title: `Which weights deserve protection?`,
    body: [
      `<p>Lesson 5.31's GPTQ rounds the weights column by column and repays each column's error on the weights still to come. AWQ (Activation-aware Weight Quantization, Lin et al., MLSys ${P.year}) starts from a different question: do all the weights matter equally? The paper's first experiment says no.</p>`,
      `<p>The setup in ${NAME.tab1} of the paper: the model is ${NAME.opt67}, the weights are rounded to three bits (${NAME.int3}), in groups of ${GROUP} weights that share one scale, and the score is perplexity on ${NAME.wiki} (how surprised the model is by real text; lower is better). In full precision (FP16) it scores ${f2(T1.fp16)}. Plain rounding (round to nearest, RTN) wrecks it: ${f2(T1.rtn)}.</p>`,
      `<p>Now keep a few weight channels out of the rounding, in FP16. A <b>channel</b> here is one input channel: a column of a weight matrix, the weights that all multiply the same input feature (the paper calls the inputs a layer receives its activations). Keep ${P.t1.shares[0]}% of the channels, chosen by how big their inputs are, and perplexity falls to ${f2(T1.act[0])}; keep ${P.t1.shares[1]}% and it falls to ${f2(T1.act[1])}; keep ${P.t1.shares[2]}% and it is ${f2(T1.act[2])}. Choose the same number of channels by how big their weights are and it hardly moves: ${f2(T1.weight[0])}, ${f2(T1.weight[1])}, ${f2(T1.weight[2])}. Choose at random: ${f2(T1.random[0])}, ${f2(T1.random[1])}, ${f2(T1.random[2])}. The caption says: "${say('t1Caption')}"</p>`,
      `<p>The paper repeats it for ${NAME.opt13}: ${f2(P.t1.opt13.fp16)} in FP16, ${f2(P.t1.opt13.rtn)} with plain rounding, ${f2(P.t1.opt13.act[1])} with ${P.t1.shares[1]}% kept by input size.</p>`,
      `<p>Why would inputs matter more than weights? A rounding error in a weight is multiplied by the input that weight meets. The same small error on an input of size ${HAND.x} spoils the output ${HAND.x} times more than on an input of size one (our arithmetic). The authors' hypothesis: "${say('whyAct')}" Every number in this step is the paper's, for ${NAME.opt67} at three bits and perplexity; it is not Qwen3 and not four bits. We ran nothing on a GPU.</p>`,
    ],
    callout: { kind: 'insight', text: 'Which channels matter is read from the size of the inputs, not from the weights.' },
    changes: [['+', `kept by input size: ${f2(T1.act[1])}`], ['-', `kept by weight size: ${f2(T1.weight[1])}, hardly better than plain rounding ${f2(T1.rtn)}; at random: no better`]],
    metrics: chips('a few weight channels', 'kept in FP16', `${f2(T1.act[1])} against ${f2(T1.rtn)}`),
    scene: () => tableCard(`${NAME.opt67}, three bits, perplexity (the paper)`, [['kept in FP16', 14, 'start'], ['by input', 262, 'end'], ['by weight', 336, 'end'], ['random', 406, 'end']], [
      ['none (RTN)', f2(T1.rtn), f2(T1.rtn), f2(T1.rtn)],
      ...P.t1.shares.map((sh, i) => [`${sh}%`, f2(T1.act[i]), f2(T1.weight[i]), f2(T1.random[i])]),
    ], `by input size: ${f2(T1.act[1])}`, 2),
  },
  {
    short: 'Scale up, input down', chapter: 'concept', title: `Make a weight bigger before rounding, and its input smaller`,
    body: [
      `<p>Keeping a few channels in FP16 works but makes the file awkward. The authors say so: "${say('mixedHard')}". AWQ protects the same channels without leaving the four-bit format.</p>`,
      `<p>The trick is an identity. Take one weight w and the input x it meets. Multiply the weight by a number s above one and divide the input by s: before any rounding nothing changes, ${raw(FORMULA.identity)}. With our numbers (a made-up group of eight weights, the fourth one is the one that meets a big input): the weight ${HAND.w[HAND.at]} times ${unit.s} is ${f4(unit.scaledW)}; its input ${HAND.x} divided by ${unit.s} is ${unit.xs}; the product is ${unit.product.toFixed(1)}, the same as ${unit.plain.toFixed(1)} before. Scaling alone is a free change of variables.</p>`,
      `<p>Rounding is what sees the change. The step of the grid comes from the largest weight in the group, ${raw(FORMULA.step)} (the rule from lesson 5.30). Here the largest is ${s.h.oldMax}, so the step is ${f4(first.step)}, and rounding can be off by half a step, ${f4(first.bound)}. Scale the weight up by ${unit.s} and, as long as it does not become the largest, the step stays, but the error is divided by s when the weight goes back to its own scale: at worst ${f4(unit.bound)}. The paper puts it as ${raw(FORMULA.ratio)}, and notes the premise: "${say('maxSame')}".</p>`,
      `<p>This is the gain at one weight. The next step shows what it costs the others.</p>`,
    ],
    callout: { kind: 'insight', text: 'Scaling is free before rounding; only the rounding sees it, on a grid that is finer for that weight.' },
    changes: [['+', `worst error of that weight: ${f4(first.bound)} to ${f4(unit.bound)}`], ['~', 'the layer\'s answer is unchanged before rounding']],
    metrics: chips('one weight column', 'one s per channel', `${f4(first.bound)} to ${f4(unit.bound)}`),
    scene: () => textCard('One weight scaled up (our arithmetic)', [
      `weight ${HAND.w[HAND.at]} × ${unit.s} = ${f4(unit.scaledW)}`,
      `input ${HAND.x} ÷ ${unit.s} = ${unit.xs}`,
      `product ${unit.product.toFixed(1)}, as before: ${unit.plain.toFixed(1)}`,
      `worst rounding error ${f4(first.bound)} to ${f4(unit.bound)}`,
    ], 'same answer, finer grid for it'),
  },
  {
    short: 'Not free', chapter: 'concept', title: `Why not scale as much as possible?`,
    body: [
      `<p>Because the other weights share the grid. Our group of eight again, scaling the same weight up by more. Once the scaled weight passes the old largest (${s.h.oldMax}), it becomes the largest, the step grows with s, and the other seven weights are rounded on a coarser grid. From ${stop.s} on, the worst error of the scaled weight stops improving at ${f4(s.h.floorBound)}, while the squared error of the other seven grows from ${f5(first.others)} at s = ${first.s} to ${f5(last.others)} at s = ${last.s}. Our arithmetic.</p>`,
      `<p>The paper shows the same trade in ${NAME.tab2}: it multiplies the ${P.t1.shares[1]}% salient channels of ${NAME.opt67} by s and measures perplexity (${NAME.int3}, ${NAME.wiki}). At s = ${P.t2.s[0]} (plain rounding) ${f2(P.t2.ppl[0])}; at ${P.t2.s[1]}, ${f2(P.t2.ppl[1])}; at ${P.t2.s[2]}, ${f2(P.t2.ppl[2])}; at ${P.t2.s[3]}, ${f2(P.t2.ppl[3])}; at ${P.t2.s[4]}, ${f2(P.t2.ppl[4])}. The share of groups whose step grew: ${P.t2.changed.map((x) => `${x}%`).join(', ')}. "${say('t2Caption')}"</p>`,
      `<p>Our demo shows the same U shape on made-up numbers. It is one layer of ${DEMO.outRows} rows and ${DEMO.inCh} input channels, rounded to four bits with one group per row; two input channels get inputs ${DEMO.boost} times bigger than the rest. We score the layer by the squared error of its output divided by the squared size of its output (${raw(FORMULA.rel)}), on ${DEMO.nTest} test tokens the search never saw. Scaling only the two big channels: s = ${d.sweep[0].s} gives ${f5(d.sweep[0].test)}; s = ${d.bestSweep.s}, ${f5(d.bestSweep.test)}; s = ${d.sweep[5].s}, ${f5(d.sweep[5].test)}; s = ${d.worstSweep.s}, ${f5(d.worstSweep.test)}, worse than not scaling at all. Made-up data, so only the shape counts.</p>`,
    ],
    callout: { kind: 'warn', text: 'Scaling a channel up pays only until it becomes the largest weight in its group; after that the others pay.' },
    changes: [['+', `salient weight's worst error stops improving at ${f4(s.h.floorBound)}`], ['-', `the other seven: ${f5(first.others)} to ${f5(last.others)}`]],
    metrics: chips('the group\'s step', 'coarser grid for rest', `best near s = ${d.bestSweep.s}`),
    scene: () => tableCard('Scale one weight up, group of eight (our arithmetic)', [['s', 14, 'start'], ['step', 130, 'end'], ['worst error', 270, 'end'], ['other seven', 406, 'end']],
      H.map((r) => [String(r.s), f4(r.step), f4(r.bound), f5(r.others)]), `the others pay: ${f5(first.others)} to ${f5(last.others)}`, 3),
  },
  {
    short: 'One rule', chapter: 'concept', title: `One rule for every channel, one number to search`,
    body: [
      `<p>AWQ does not pick channels. It gives every input channel a scale from its average input size on a small calibration set (a few samples of real text run through the model): ${raw(FORMULA.rule)}. The authors: "${say('stat')}" α. It balances protecting the loud channels against hurting the quiet ones: "${say('gridSearch')}"</p>`,
      `<p>The search is a grid. The paper uses ${P.grid} values of α: "${say('grid20')}" α. For each value the layer is rounded with those scales and the error of its output is measured on the calibration set; the best α is kept, one per layer. Our grid: ${raw(EXPR.grid)}.</p>`,
      `<p>On our made-up layer, plain rounding (α = ${f3(d.curve[0].a)}) has a calibration error of ${f5(d.curve[0].calib)}. The error falls to ${f5(d.best.calib)} at α = ${f3(d.best.a)}, then climbs to ${f5(d.curve[d.curve.length - 1].calib)} at α = ${f3(d.curve[d.curve.length - 1].a)}. On the ${DEMO.nTest} test tokens, plain rounding scores ${f5(d.rtn.test)} and the searched scales ${f5(d.best.test)}: ${times(d.ratio)} of the error. The big channels' average input is ${d.xRatio.toFixed(1)} times the median channel's, and their scale ends up ${d.best.sSal.toFixed(2)} times the median scale. Note the change from the sweep above: there we scaled only the two big channels by one fixed s; the search scales every channel, each by its own average input to the power α, and the ${d.xRatio.toFixed(1)} times is measured on this demo's random inputs.</p>`,
      `<p>Keeping the two big channels in FP16, the way the first experiment did, gives ${f5(d.mixed.test)}: ${times(d.mixedRatio)}. So scaling protects less than FP16 does, but it keeps the four-bit format. The paper's ${NAME.tab3} on ${NAME.opt67}: "${say('t3Text')}"; its numbers there are ${f2(P.t3.opt67.keep1)} for ${P.t1.shares[1]}% kept in FP16 and ${f2(P.t3.opt67.awq)} for AWQ. Our reading: that AWQ row is the full method, the search for α plus the clipping step below, while the row for one fixed s = ${P.t2.s[3]} is ${f2(P.t3.opt67.s2)} (the ${f2(s.t3gap)} gap is not the scaling alone).</p>`,
      `<p>A control: run the same search with the <i>weights'</i> size as the signal instead. The best α gives ${f5(d.byWeight.test)}, against ${f5(d.rtn.test)} for plain rounding: ${times(d.weightRatio)}. In our made-up layer every weight is drawn the same way, so the weights are equal in size across channels by construction, and this control could not have helped. It only shows that the search follows whatever signal exists. The evidence on a real model is the paper's ${NAME.tab1} (the first step): ${f2(T1.act[1])} when channels are chosen by input size, ${f2(T1.weight[1])} by weight size, for ${NAME.opt67}.</p>`,
      `<p>The paper adds a further clipping step on top: "${say('clip')}" Clipping means cutting off the largest weights a little so the step is smaller. We did not model it.</p>`,
    ],
    callout: { kind: 'insight', text: 'One exponent per layer, searched on a small grid, sets every channel\'s scale from its average input.' },
    changes: [['+', `test error ${times(d.ratio)} of plain rounding`], ['~', `weight-size control (equal by construction): ${times(d.weightRatio)}`]],
    metrics: chips('one α per layer', `${P.grid} candidates scored`, `${times(d.ratio)} of the error`),
    scene: () => tableCard('Layer-output error against α (made-up layer)', [['α', 14, 'start'], ['calibration error', 406, 'end']],
      alphaRows.map((r) => [f3(r.a), f5(r.calib)]), `best α ${f3(d.best.a)}`, alphaRows.findIndex((r) => r.a === d.best.a)),
  },
  {
    short: 'Nothing extra', chapter: 'concept', title: `Where the divide by s goes`,
    body: [
      `<p>The scaled weights are stored, but the input must be divided by s. That divide costs nothing at run time because it is folded into the operation before: "${say('fused')}" (our reading: the previous layer's own weights or norm scale absorb it). llm-compressor's AWQ lists where the divide goes. Qwen3 uses its default list (the code line ${raw(say('lcQwen'))} points Qwen3 at it): <code>${esc(say('lcMap'))}</code></p>`,
      `<p>In plain words: the input norm feeds the query, key and value projections, so its scale takes the divide; the value projection feeds the output projection; the post-attention norm feeds the gate and up projections; the up projection feeds the down projection. Our reading: after AWQ the model has the same shapes and the same operations as before, with different numbers.</p>`,
      `<p>The same identity appears in SmoothQuant (a method for rounding weights and activations to eight bits): "${say('sqEquiv')}", and "${say('sqFuse')}". Its goal is the opposite side of the layer: "${say('sqMigrate')}" Its own algorithm is not taught here.</p>`,
      `<p>Why only weights? The paper: "${say('weightOnly')}" At batch size one, a decode step does about one operation per byte read in FP16 (the paper's roofline text gives about one for FP16; its figure is for a seven-billion-parameter Llama model on an ${NAME.rtx}, batch size one, FP16 FasterTransformer code). For four bits: "${say('intensity')}", which fits a fourfold gain (${times(P.speed.perByte, 0)}; our reading of the paper's wording). Activations stay in sixteen bits, the setting called ${NAME.w4a16}.</p>`,
    ],
    callout: { kind: 'tip', text: 'The divide is folded into the layer before, so the file has the same shape and no extra step to run.' },
    changes: [['+', 'scale folded into the previous layer'], ['~', 'weights only; activations stay in sixteen bits']],
    metrics: chips('the layer before', 'nothing at run time', 'same shapes'),
    scene: () => textCard('Where the divide by s is folded (default mappings)', [
      'input norm → query, key, value',
      'value projection → output projection',
      'post-attention norm → gate, up',
      'up projection → down projection',
    ], 'the divide costs nothing'),
  },
  {
    short: 'Little data', chapter: 'concept', title: `The search needs only averages`,
    body: [
      `<p>GPTQ (lesson 5.31) rebuilds each layer's weights from second-order data. AWQ does not: "${say('noBackprop')}". The authors argue the other method can overfit: "${say('gptqOverfit')}" The AWQ search reads one number per channel from the calibration text, plus the layer's output for each grid value. The paper says: "${say('onlyAverage')}"</p>`,
      `<p>The paper tests this on ${NAME.opt67} at three bits, group size ${GROUP}. It uses a "${say('calib')}", that is ${P.calib.awq} against ${P.calib.gptq}, ${times(s.calibX, 0)} fewer by our arithmetic (the paper words it as ten times). And when the calibration text came from a different source than the test text: "${say('shift')}". Setup: ${NAME.opt67}, three bits, two slices of the Pile dataset (medical abstracts and emails).</p>`,
      `<p>Do not stretch this to Qwen3 or to four bits. The paper "Quantization Hurts Reasoning?" (the paper in the last step's third test) ran its own calibration test, on ${NAME.dsr1} at three bits (its ${NAME.tab2}, in its section on calibration data), not the AWQ paper's test. It says: "${say('hrDomain')}" For GPTQ: "${say('hrCalibGptq')}". In the same table AWQ moves by ${P.hrCalib.awq} (our reading: small but not zero), and the paper concludes: "${say('hrRobust')}". The robustness claim above is for ${NAME.opt67}; this one is for a reasoning model. The AWQ paper also shows AWQ together with GPTQ at two bits: "${say('int2')}" We read it as: the two can be used together. We do not teach that combination.</p>`,
    ],
    callout: { kind: 'tip', text: 'A small calibration set is a fair start for AWQ; confirm on your own prompts.' },
    changes: [['+', `${P.calib.awq} sequences against ${P.calib.gptq}`], ['~', 'measured for one model at three bits only']],
    metrics: chips('calibration text', 'averages only', `${P.calib.awq} against ${P.calib.gptq}`),
    scene: () => tableCard(`Calibration data (the paper, ${NAME.opt67}, three bits)`, [['', 14, 'start'], ['AWQ', 290, 'end'], ['GPTQ', 406, 'end']], [
      ['sequences needed', String(P.calib.awq), String(P.calib.gptq)],
      ['worse on other text', `${P.shift.awq[0]}-${P.shift.awq[1]}`, `${P.shift.gptq[0]}-${P.shift.gptq[1]}`],
    ], `${times(s.calibX, 0)} fewer sequences`, 0),
  },
  {
    short: 'The real file', chapter: 'concept', title: `Qwen3-8B's AWQ file, counted to the byte`,
    body: [
      `<p>Qwen publishes a four-bit AWQ file of our model: ${raw(CMD.repo)} (an official Qwen upload). Its <code>config.json</code> carries the settings (${raw(CMD.cfg)}): four bits, group size ${GROUP}, a zero point, the GEMM version, and a backend field that says AutoAWQ. The zero point makes it an asymmetric grid: each group has a scale and a zero point, so the sixteen codes can cover the group's smallest to largest weight (lesson 5.30).</p>`,
      `<p>The tensor names come from the file's header (the list of tensors at the start of each of the two shard files; we read the two shard headers, not the weights). For the up projection of the first layer: ${raw(CMD.tensors)}. <code>qweight</code> is ${raw(EXPR.upIn)} ${NAME.i32} integers holding eight four-bit codes each; <code>qzeros</code> is ${raw(EXPR.upZ)}, one four-bit zero point per group per output column (${e.groupsPerUp} groups of ${GROUP} inputs); <code>scales</code> is ${raw(EXPR.upS)}, one sixteen-bit number per group per output column.</p>`,
      `<p>Our arithmetic, from the layout: four-bit codes ${raw(EXPR.codes)}, scales ${raw(EXPR.scales)} (one ${SCALE_BITS}-bit number per ${GROUP} weights), zero points ${raw(EXPR.zeros)} (one ${ZERO_BITS}-bit number per ${GROUP} weights), the BF16 rest ${raw(EXPR.rest)} (embedding, output layer and norms, as in lesson 5.30) and the two shard headers ${raw(EXPR.headers)}. Total ${raw(EXPR.total)}. The real file is ${bytesStr(e.real)}: the estimate is off by ${e.diff} bytes. The counts come from the model's own shapes and the layout; the one number we copied is the size of the two headers, which we cannot predict. So a gap of zero checks our sums and our reading of the layout. It is not a prediction made without the file.</p>`,
      `<p>That is ${raw(FORMULA.bits)} = ${e.bitsPer.toFixed(3)} bits per quantized weight, and the file is ${times(e.ratio)} smaller than the BF16 files. The community GPTQ file counted in lesson 5.31 is ${fmtInt(-e.vsGptq)} bytes larger: another maker and another layout (symmetric, with an index per input column).</p>`,
      `<p>A match to the byte shows we read the layout correctly. It says nothing about quality or speed; both come next, with their setups.</p>`,
    ],
    callout: { kind: 'insight', text: 'An AWQ file is four-bit codes plus a small scale and zero point per group; the BF16 rest is a big share of what is left.' },
    changes: [['+', `${bytesStr(e.real)}, matched by our estimate`], ['~', `${e.bitsPer.toFixed(3)} bits per quantized weight`]],
    metrics: chips('the Hub file', `${pct(e.restShare)} is BF16 rest`, `${times(e.ratio)} smaller`),
    scene: () => tableCard('Qwen3-8B AWQ file, by part (our arithmetic)', [['part', 14, 'start'], ['bytes', 406, 'end']], [
      ['four-bit codes', fmtInt(e.codes)], ['scales', fmtInt(e.scales)], ['zero points', fmtInt(e.zeros)], ['BF16 rest', fmtInt(e.rest)], ['file headers', fmtInt(HEADER_BYTES)], ['total = real file', fmtInt(e.real)],
    ], `${bytesStr(e.real)}, to the byte`, 5),
  },
  {
    short: 'The floor', chapter: 'concept', title: `What the smaller file allows: a floor`,
    body: [
      `<p>A decode step reads all the weights (lesson 5.25). At context ${fmtInt(CTX)} on one H100 the BF16 floor is ${fmtMs(s.fl.bf16)}: the fewest milliseconds a step can take if the GPU only moves bytes at its peak. With the real AWQ file the floor is ${fmtMs(s.fl.awq)}, ${times(s.floorX)} lower; that is ${Math.round(s.tokensPerS)} steps a second for one chat, and one step makes one token. The community GPTQ file's floor is ${fmtMs(s.fl.gptq)}: the same within ${f4(gapMs)} ms. Our arithmetic.</p>`,
      `<p>These are floors by our model, not measurements. Our floor counts every stored weight, including the embedding table that a decode step only looks up (${fmtGB(s.emb)}, BF16 in both files). The other reading leaves the table out: the floors become ${fmtMs(s.flNo.bf16)} and ${fmtMs(s.flNo.awq)}, ${times(s.floorXNo)} lower. Our arithmetic. The floor is ${times(s.floorX)} lower while the file is ${times(e.ratio)} smaller, mostly because both floors also read the same KV bytes (the keys and values of the context).</p>`,
      `<p>This is one chat alone. With many requests in a batch, each request adds its own KV read (the keys and values of its context), so a floor for a batch has to be computed for that batch; we do not do that here. At the AWQ floor the BF16 KV read and write is ${pct(s.kvShare)} of the bytes.</p>`,
      `<p>A floor counts bytes only. It leaves out the work of turning four-bit codes back into numbers inside the kernel: the paper counts "${say('dequant')}" per weight. We have no GPU here and ran nothing.</p>`,
    ],
    callout: { kind: 'warn', text: 'Our floor counts bytes alone, embedding table included; measure tokens per second yourself before you promise a speed-up.' },
    changes: [['-', `floor ${fmtMs(s.fl.bf16)} to ${fmtMs(s.fl.awq)}`]],
    metrics: chips('decode step', 'bytes read', `floor ${fmtMs(s.fl.awq)}`),
    scene: () => barsCard(`Decode step floor, context ${fmtInt(CTX)} (our arithmetic)`, [
      { label: 'BF16', v: s.fl.bf16, text: fmtMs(s.fl.bf16), color: COL.changed },
      { label: 'AWQ file', v: s.fl.awq, text: fmtMs(s.fl.awq), color: COL.hit },
      { label: 'GPTQ file', v: s.fl.gptq, text: fmtMs(s.fl.gptq), color: COL.mixed },
    ], 'floors, not measurements'),
  },
  {
    short: 'What was measured', chapter: 'concept', title: `The measured speed-ups were on other setups`,
    body: [
      `<p>The AWQ paper measured real speed with its own inference system, TinyChat, against Hugging Face FP16 code: "${say('speedAll')}". The test: "${say('speedSetup')}" Part of the gain is not four-bit at all: "${say('fusion')}", ${times(s.speed.x)} from fusing kernels in FP16, before the four-bit kernels added ${times(P.speed.add, 1)}. These are consumer and edge GPUs (the ${NAME.rtx} among them) at batch size one with a Hugging Face baseline: not an H100, not vLLM, not Qwen3.</p>`,
      `<p>Hugging Face's own benchmark rows show how much the kernel matters. Setup: ${NAME.hfModel}, Hugging Face <code>generate</code>, tokens per second; "${say('hfBatch')}" On the GPU the page says: "${say('hfGpu')}" Our reading: that covers the rows we use (none is an FP8 method). The page adds: "${plain('hfCompile')}" Ours are the plain throughput column; the dataset keeps torch.compile and Marlin in separate columns, and they are empty for the AWQ, AutoGPTQ and bitsandbytes rows, so those rows used neither. ${HFB.rows.map(([n, v]) => `${n} ${f2(v)}`).join('; ')}; and BF16 rises to ${f2(HFB.compile.bf16)} with <code>torch.compile</code>. Four-bit AWQ and the four-bit bitsandbytes format are ${times(s.hfb.x, 1)} apart: our reading, the kernel and the engine matter as much as the algorithm. We timed none of them.</p>`,
      `<p>One more setup to keep apart: "Give Me BF16 or Give Me Death" tested ${NAME.l31} on ${NAME.vllmOld} (an older engine than ${VERSION}) on three GPU types. Its summary: "${say('gbCost')}" (our reading: synchronous means one request at a time; asynchronous continuous batching means many requests at once). Lesson 5.34 returns to that choice.</p>`,
    ],
    callout: { kind: 'warn', text: 'Never mix setups: a speed-up measured on a small GPU with a Hugging Face baseline says little about vLLM on an H100.' },
    changes: [['~', 'measured gains were on desktop GPUs at batch size one'], ['-', `no AWQ timing for Qwen3-8B in our sources`]],
    metrics: chips('Hugging Face kernels', 'kernels differ', `${times(s.hfb.x, 1)} apart`),
    scene: () => tableCard(`Tokens per second, ${NAME.hfModel}, batch one (HF)`, [['method', 14, 'start'], ['tokens/s', 406, 'end']],
      HFB.rows.map(([n, v]) => [n, f2(v)]), `same bits, ${times(s.hfb.x, 1)} apart`, 0),
  },
  {
    short: 'The paper\'s numbers', chapter: 'concept', title: `What it cost in the paper: ${NAME.llama2} and perplexity`,
    body: [
      `<p>${NAME.tab4} of the paper, ${NAME.llama2} ${sizes[0]}, ${sizes[1]} and ${sizes[2]}, ${NAME.wiki} perplexity, four-bit weights, group size ${GROUP}. FP16: ${P.ppl.fp16.map(f2).join(', ')}. Plain rounding: ${P.ppl.int4.rtn.map(f2).join(', ')}. GPTQ: ${P.ppl.int4.gptq.map(f2).join(', ')}. AWQ: ${P.ppl.int4.awq.map(f2).join(', ')}. The paper's text: "${say('t4Text')}"</p>`,
      `<p>The gaps are small. On ${sizes[2]} the extra perplexity over FP16 is ${f2(s.ppl.d4[2].rtn)} for plain rounding, ${f2(s.ppl.d4[2].gptq)} for GPTQ and ${f2(s.ppl.d4[2].awq)} for AWQ; AWQ is ahead of GPTQ by ${f2(s.ppl.gap4_70)} (our arithmetic). At three bits (${NAME.llama2} ${sizes[2]}, ${NAME.wiki} perplexity, group size ${GROUP}): plain ${f2(P.ppl.int3.rtn[2])}, GPTQ ${f2(P.ppl.int3.gptq[2])}, AWQ ${f2(P.ppl.int3.awq[2])}, a gap of ${f2(s.ppl.gap3_70)}. GPTQ's worst four-bit cell in that table is ${NAME.llama1} ${sizes[0]} (one of the table's separate LLaMA columns, ${NAME.wiki} perplexity): ${f2(P.ppl.llama1_7.gptq)} against AWQ's ${f2(P.ppl.llama1_7.awq)} and FP16's ${f2(P.ppl.fp16Llama1)}. At three bits the same model is ${f2(P.ppl.llama1_7.gptq3)} for GPTQ against ${f2(P.ppl.llama1_7.awq3)} for AWQ.</p>`,
      `<p>Maths word problems (${NAME.gsm}, ${NAME.tab8}, four bits, group size ${GROUP}; the three numbers in each row are ${NAME.llama2} ${sizes[0]}, ${sizes[1]} and ${sizes[2]}, in that order): FP16 ${P.gsm.fp16.map(f2).join(', ')}; AWQ ${P.gsm.awq.map(f2).join(', ')}; GPTQ ${P.gsm.gptq.map(f2).join(', ')}; plain rounding ${P.gsm.rtn.map(f2).join(', ')}. Against FP16, AWQ keeps ${s.gsm.awq.map((x) => pct(x, 2)).join(', ')}, GPTQ keeps ${s.gsm.gptq.map((x) => pct(x, 1)).join(', ')} (our arithmetic): the smaller models lose more. On code (${NAME.mbpp}, ${NAME.codellama}, first-try pass rate) FP16 scores ${f2(P.mbpp.fp16)}, GPTQ ${f2(P.mbpp.gptq)}, AWQ ${f2(P.mbpp.awq)}. AWQ above FP16 here is a difference in score on one test, not a sign of a better model (our reading).</p>`,
      `<p>These are the paper's numbers on Llama models. Perplexity says how well the model predicts text, not whether its answers are right. No saved source gives a perplexity for Qwen3-8B under AWQ.</p>`,
    ],
    callout: { kind: 'insight', text: 'At four bits the paper sees small losses that shrink with model size; the gaps between methods are smaller still.' },
    changes: [['+', `AWQ ahead of GPTQ by ${f2(s.ppl.gap4_70)} at four bits, ${f2(s.ppl.gap3_70)} at three (${sizes[2]})`], ['~', `${NAME.llama2}, perplexity; not Qwen3`]],
    metrics: chips(`${NAME.llama2} perplexity`, `${sizes[2]}: +${f2(s.ppl.d4[2].awq)} over FP16`, `ahead by ${f2(s.ppl.gap4_70)}`),
    scene: () => tableCard(`${NAME.llama2} perplexity, four bits, group size ${GROUP} (the paper)`, [['model size', 14, 'start'], [sizes[0], 250, 'end'], [sizes[1], 330, 'end'], [sizes[2], 406, 'end']], [
      ['FP16', ...P.ppl.fp16.map(f2)], ['plain rounding', ...P.ppl.int4.rtn.map(f2)], ['GPTQ', ...P.ppl.int4.gptq.map(f2)], ['AWQ', ...P.ppl.int4.awq.map(f2)],
    ], `${sizes[2]}: AWQ ahead by ${f2(s.ppl.gap4_70)}`, 3),
  },
  {
    short: 'Three tests', chapter: 'concept', title: `Close, and the order depends on the test`,
    body: [
      `<p>Three sources compare AWQ with GPTQ, each on its own setup. <b>One</b>, the AWQ paper: ${NAME.llama2_70}, perplexity (lower is better), four bits, group size ${GROUP}: AWQ ${f2(P.ppl.int4.awq[2])}, GPTQ ${f2(P.ppl.int4.gptq[2])}. AWQ is ahead by ${f2(s.ppl.gap4_70)}.</p>`,
      `<p><b>Two</b>, "Give Me BF16 or Give Me Death": ${NAME.llama3}, four-bit weight-only, group size ${GROUP}. Its GPTQ is a variant: "${say('gbGptq')}" Real-world average of three tasks (Arena-Hard, HumanEval, MBPP): BF16 ${GB.b8.real[0]}, GPTQ ${GB.b8.real[1]} (${sgn(gb.gptq8)}), AWQ ${GB.b8.real[2]} (${sgn(gb.awq8)}). On the academic average AWQ is ahead by ${f2(gb.acad8)}. The authors: "${say('gbText')}". They list three reasons, the first being: "${say('gbAbsmax')}". On the larger ${NAME.llama3_70} the real-world average is ${GB.b70.real[0]} for BF16, ${GB.b70.real[1]} for GPTQ and ${GB.b70.real[2]} for AWQ.</p>`,
      `<p><b>Three</b>, "Quantization Hurts Reasoning?": Qwen3-8B, asymmetric weights with group size ${GROUP}, the average of five reasoning benchmarks (${HR.tasks.join(', ')}), Lighteval with vLLM, temperature ${HR.temp}, top-p ${HR.topP}, up to ${fmtInt(HR.maxTokens)} generated tokens, ${HR.seeds} seeds. BF16 ${HR.bf16}. Four bits: AWQ ${HR.awq4} (${sgn(-hr.awq4)}), GPTQ ${HR.gptq4} (${sgn(-hr.gptq4)}). Three bits: AWQ ${HR.awq3} (${sgn(-hr.awq3)}), GPTQ ${HR.gptq3} (${sgn(-hr.gptq3)}). AWQ keeps ${pct(hr.recAwq4)} of the BF16 average at four bits, GPTQ ${pct(hr.recGptq4)}, and AWQ ${pct(hr.recAwq3)} at three. On the paper's main-table models (not Qwen3-8B, whose table is in an appendix) the authors count: "${say('hrCount')}" They recommend AWQ as the default for weight-only reasoning models. The paper's GPTQ setup says: "${say('hrGptqData')}" (our reading: the GPTQ rows here were calibrated on reasoning text, the domain the paper found best for GPTQ, as in the step on little data).</p>`,
      `<p>The average hides the hard tasks. From the same table (our arithmetic): at four bits AWQ loses ${hr.awqTask[0].toFixed(1)} points on ${HR.tasks[0]} and ${hr.awqTask[4].toFixed(1)} on ${HR.tasks[4]}; GPTQ loses ${hr.gptqTask[4].toFixed(1)} on ${HR.tasks[4]}. The authors' own reading of their table: "${say('hrText')}"</p>`,
      `<p>Our reading: on perplexity (AWQ ahead by ${f2(s.ppl.gap4_70)}) and on the Qwen3 reasoning average (AWQ ahead by ${hr.gap4.toFixed(1)}) the two are close. On the ${NAME.l31} real-world average GPTQ is clearly ahead, by ${gb.gap8.toFixed(1)} points, and the authors call that a wider margin. The order flips with the test. The three differ in model, task, GPTQ variant, clipping and calibration set, so nothing here says one method overtook the other. Test both on your own prompts: lesson 5.34.</p>`,
    ],
    callout: { kind: 'insight', text: `AWQ and GPTQ are close on perplexity and on the Qwen3 average, but GPTQ is clearly ahead on the ${NAME.l31} real-world average; which one wins depends on the model, the task and the setup.` },
    changes: [['~', `perplexity: AWQ ahead by ${f2(s.ppl.gap4_70)}`], ['~', `real-world tasks: GPTQ ahead by ${gb.gap8.toFixed(1)}`], ['~', `reasoning: AWQ ahead by ${hr.gap4.toFixed(1)}`]],
    metrics: chips('three published tests', 'different setups', 'three orders'),
    scene: () => tableCard('AWQ against GPTQ, four bits, three tests', [['test', 14, 'start'], ['AWQ', 290, 'end'], ['GPTQ', 406, 'end']], [
      [`${NAME.llama2} perplexity, lower`, f2(P.ppl.int4.awq[2]), f2(P.ppl.int4.gptq[2])],
      [`${NAME.l31} real-world, higher`, String(GB.b8.real[2]), String(GB.b8.real[1])],
      ['Qwen3 reasoning, higher', String(HR.awq4), String(HR.gptq4)],
    ], 'the order flips with the test', 0),
  },
  {
    short: 'Making one', chapter: 'concept', title: `Making one, and which AWQ you are running`,
    body: [
      `<p>AutoAWQ, the library whose file layout the Qwen file uses (${raw(CMD.tensors)}), is on its way out. vLLM ${VERSION}'s docs: "${plain('vqDeprecated')}" and "${say('vqAdopted')}" llm-compressor. Hugging Face transformers loads AWQ files but does not make them (its method table says "${say('hfPreOnly')}", which we read as: it loads such files and does not make them), and its docs warn: "${say('hfDown')}"</p>`,
      `<p>The llm-compressor route: ${raw(CMD.recipe)}. In the README's words, "${plain('lcRecipe')}". The scheme is asymmetric, so it stores zero points; lesson 5.31's GPTQ route used a symmetric scheme. The output layer is left out and stays BF16, as in lesson 5.30. The modifier searches ${P.grid} grid points (${raw(say('lcGrid'))}) and, by our reading of its code, scores each by the output of the parent block (${raw(say('lcLoss'))}), not by one layer alone. Its files are not in the AutoAWQ layout. The example's own comment says: "${say('lcSave')}" and the Hugging Face page for that format lists tensors named ${raw(plain('ctNames'))}. The check of ${raw(CMD.tensors)} in the step on the real file would fail on such a file.</p>`,
      `<p><b>Three things are called AWQ:</b> the paper's rule, the AutoAWQ library, and llm-compressor's <code>AWQModifier</code>. The modifier's default also uses the weights: "${say('lcDuo')}" With the option off: "${say('lcDuoOff')}" In plain maths, with x the channel's average input size, w its average weight size and α the grid value, the first rule is ${raw(FORMULA.rule)} and the default is ${raw(FORMULA.duo)} (our reading of the code). The first matches the paper's rule apart from one step; the second, the default, adds the weights. After both rules the code divides every scale by ${raw(FORMULA.norm)}: "${say('lcNorm')}" By our reading that is one constant per layer and leaves the rounded result unchanged, so we left it out. The saved Qwen3-8B example sets the option to "both": "${say('lcBoth')}" No source we saved says which is better for Qwen3-8B. By our reading the setting does not change the file layout, so the file cannot tell you which one made it; read the recipe the maker published.</p>`,
      `<p>The vLLM ${VERSION} loader, read from the code and not run: ${raw(CMD.names)} all map to one class (${raw(say('nameAwq'))}, ${raw(say('nameMarlin'))}, ${raw(say('nameAuto'))}), described as "${say('vaaClass')}" It takes four-bit codes (${raw(say('vaaMap'))}); an eight-bit request gets an error that points to the Marlin backend instead (our reading of the message; Marlin is vLLM's fast kernel for weight-only layers). A layer the fast kernel cannot take logs "${say('vaaFallback')}" and runs slower. The fast kernel keeps activations in sixteen bits: "${say('marlin16')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'Read the recipe, not just the file: the same tool with its weight option on or off makes files with the same layout and different scales.' },
    changes: [['+', 'llm-compressor: AWQ, then asymmetric four-bit rounding'], ['-', 'AutoAWQ: deprecated in vLLM\'s docs']],
    metrics: chips('quantization run', 'minutes to hours', 'a file to load-test'),
    scene: () => textCard('What to check on an AWQ file', [
      'quant_method says awq',
      'four-bit codes, group size, zero point',
      'which tool made the scales',
      'vLLM load log: slow-path warning?',
    ], 'read the config, then the load log'),
  },
  {
    short: 'Summary', chapter: 'result', title: `Protect the channels the inputs make loud`,
    body: [
      `<p>AWQ scales each input channel's weights up by its average input size to a power α, divides the input by the same amount in the layer before (nothing extra to run), searches α on ${P.grid} grid points for each layer, and then rounds everything to four bits. On our made-up layer that left ${times(d.ratio)} of plain rounding's error; keeping the two loud channels in FP16 would leave ${times(d.mixedRatio)}.</p>`,
      `<p>For Qwen3-8B: the real file is ${bytesStr(e.real)}, ${times(e.ratio)} smaller than BF16, matched to the byte by our estimate. The decode floor by our model is ${fmtMs(s.fl.awq)} against ${fmtMs(s.fl.bf16)}, for one chat and counting every stored weight. One paper measures ${hr.awq4.toFixed(1)} points lost on a five-benchmark reasoning average at four bits and ${hr.awq3.toFixed(1)} at three. In the three published tests we read, the two are close on perplexity and on the Qwen3 reasoning average, and GPTQ is clearly ahead on the ${NAME.l31} real-world average; the order depends on the test.</p>`,
      `<p>Not done here: a perplexity or a speed for Qwen3-8B under AWQ (no saved source gives one), any run on a GPU, the paper's clipping search in code, a floor for a batch of requests, and any claim that AWQ beats GPTQ or the reverse.</p>`,
      `<p>Next: FP8 and FP4 for serving (lesson 5.33).</p>`,
    ],
    callout: { kind: 'tip', text: 'Scale the channels the inputs make loud before rounding; then test AWQ and GPTQ on your own prompts.' },
    changes: [['+', 'channels protected by scaling, not by FP16'], ['~', 'close to GPTQ on two tests, behind on one; the order depends on the test']],
    metrics: chips('one layer at a time', 'calibration + search', 'finer for loud inputs'),
    scene: () => textCard('AWQ in four lines', [
      'scale loud input channels up before rounding',
      'divide the input by the same, in the layer before',
      'search one exponent per layer, then round to four bits',
      'weight-only; speed from fewer bytes read',
    ], 'protect the loud channels'),
  },
];

export const lesson = {
  id: 'awq', number: '5.32', track: 'Track 5: Inference engineering', section: 'F. Smaller numbers',
  title: 'AWQ',
  summary: `How scaling the weights of loud input channels up before rounding, and their inputs down, protects quality in four bits, what the search does, what Qwen3-8B's real AWQ file weighs, and how AWQ compares with GPTQ across three published tests, with a demo you can run.`,
  minutes: 22, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '5.33 FP8 and FP4 for serving', nextHref: '#/5.33/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why the size of the inputs, not the weights, marks the channels that matter', step: 1 },
    { text: 'Scaling up a weight and scaling its input down, by hand', step: 2 },
    { text: 'The search for one exponent per layer', step: 4 },
    { text: 'The real Qwen3-8B AWQ file to the byte, and its floor', step: 8 },
    { text: 'AWQ against GPTQ: why the order depends on the test', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./awq.py', import.meta.url), 'The Qwen3-8B AWQ file to the byte and its decode floor, the hand example, then the activation-aware scaling search on the made-up layer. Change the weights, the seed, the number of big channels or the grid and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/awq/math.js'),
  },
};
