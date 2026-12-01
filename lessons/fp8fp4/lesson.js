// Lesson 5.33: FP8 and FP4 for serving. Every fact comes from ./math.js; no number is typed here
// (tests/check-fp8fp4.mjs fails if one is).
import {
  story, quiz, say, qhtml, CMD, FORMULA, EXPR, REAL, H100, BENCH, DEMO, BATCHES, PREFILL, CTX, G, LAYER, VERSION, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, fmtMs, fmtUsRaw, fmtGB, times, pct, pct4, f2, f3, f5, perSec, bitsOf,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const [bf, fp8, awq, gptq, mxf, nvf] = s.files;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const q = qhtml;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const x1 = (v) => v.toFixed(1);
const f1 = x1;
const ms2 = (x) => `${x.toFixed(2)} ms`;
const R = s.roof.rows;                     // ceilings at B = R[0].B ... R[4].B, then the largest batch
const dec = (B) => s.bf.decode.find((d) => d.B === B).rows;
const bn = Object.fromEntries(BENCH.four.map((r) => [r.short, r]));

const steps = [
  {
    short: 'The question', chapter: 'problem', title: 'After rounding, what does the GPU multiply?',
    body: [
      `<p>Lessons 5.30 to 5.32 rounded weights to fewer bits. Rounding is only half the job: the GPU still has to multiply. There are two designs, and the name says which. A scheme is written W, then the weight bits, then A, then the activation bits. Activations are the numbers the layers pass to each other for the tokens being computed.</p>`,
      `<p><b>Weight-only</b> (${CMD.w4a16}: four-bit weights, sixteen-bit activations). Hugging Face: "${q('hfWeightOnly')}" <b>Weight-and-activation</b> (${CMD.w8a8}): the activations are rounded too. Hugging Face says these methods "${q('hfWeightAct')}" "${q('hfNeedsHw')}"</p>`,
      `<p>Our question: why do kernels (the GPU programs that do the multiply) decide the speed? We follow Qwen3-8B on one H100 with vLLM ${VERSION}, as in lesson 5.30: one chat, ${CTX} tokens of context, and the floor of ${fmtMs(s.plain)} per step for BF16. A <b>floor</b> is the fewest milliseconds a step can take by our model of the bytes and the math, never a measurement. Nothing in this lesson was run on a GPU, and no weight was downloaded.</p>`,
    ],
    callout: { kind: 'insight', text: 'A format on disk is a promise. The kernel decides what the GPU really multiplies.' },
    changes: [['+', 'two ways to multiply']], metrics: chips('the matmul', 'unpacking work', 'bytes or math'),
    scene: () => tableCard('What multiplies', [['scheme', 14, 'start'], ['stored as', 226, 'end'], ['matmul runs in', 406, 'end']], [
      [CMD.w16a16, 'sixteen-bit', 'sixteen-bit'],
      [CMD.w4a16, 'four-bit', 'sixteen-bit'],
      [CMD.w8a16, 'eight-bit', 'sixteen-bit'],
      [CMD.w8a8, 'eight-bit', 'eight-bit'],
      [CMD.w4a4, 'four-bit', 'four-bit'],
    ], 'two ways to multiply', 3),
  },
  {
    short: 'FP8 formats', chapter: 'concept', title: 'FP8: two ways to spend eight bits',
    body: [
      `<p>FP8 stores each number in eight bits: one sign bit, some <b>exponent</b> bits (which power of two) and some <b>mantissa</b> bits (the digits inside that power). Two splits exist. vLLM's docs: E4M3 "${q('fp8E4M3')}" and E5M2 "${q('fp8E5M2')}". Our check against the FP8 paper's table: the top of E4M3 is ${fmtInt(s.maxE4M3)} and of E5M2 is ${fmtInt(s.maxE5M2)}. "${q('fp8Tradeoff')}"</p>`,
      `<p>The paper's advice: "${q('fp8Recommend')}" Serving uses E4M3; the vLLM online schemes below store E4M3 data.</p>`,
      `<p>Both INT8 and FP8 use eight bits, but they place the values differently. INT8 with one scale has evenly spaced values. E4M3 spacing doubles at every power of two: the gap is ${s.gaps[0]} near one, ${s.gaps[1]} near sixteen and ${s.gaps[2]} near two hundred fifty-six. A single INT8 scale over the same range has one gap, ${f2(s.int8Gap)}, everywhere (our arithmetic). So FP8 is fine-grained for small values and coarse for large ones; INT8 spaces its codes evenly over whatever range its scale covers, whether that scale is per channel or per token.</p>`,
    ],
    callout: { kind: 'tip', text: 'E4M3 for weights and activations; E5M2 trades precision for range.' },
    changes: [['+', 'E4M3 and E5M2']], metrics: chips('one byte per value', 'range or precision', `top ${fmtInt(s.maxE4M3)} or ${fmtInt(s.maxE5M2)}`),
    scene: () => tableCard('The two FP8 encodings', [['', 14, 'start'], ['E4M3', 226, 'end'], ['E5M2', 406, 'end']], [
      ['exponent bits', String(s.fp8.e4m3.exp), String(s.fp8.e5m2.exp)],
      ['mantissa bits', String(s.fp8.e4m3.man), String(s.fp8.e5m2.man)],
      ['largest value', fmtInt(s.maxE4M3), fmtInt(s.maxE5M2)],
    ], 'two ways to spend eight bits', 2),
  },
  {
    short: 'FP8 scales', chapter: 'concept', title: 'Where the FP8 scales live, and the real file',
    body: [
      `<p>Eight bits cannot cover every tensor's range, so each FP8 tensor carries scales (lesson 5.30). Three layouts exist. <b>Per tensor</b> (${raw(CMD.perTensor)}, vLLM's online route): one scale per weight tensor; "${q('onlineTensor')}". <b>Per channel</b> (LLM Compressor's ${raw(CMD.fp8dyn)}): "${q('fp8Channel')}" and "${q('fp8Token')}", so "${q('fp8NoCalib')}" <b>Per block</b> (${raw(CMD.perBlock)}): weights in ${CMD.wBlock}s and activations in ${CMD.aBlock}s (vLLM's table: "${q('onlineBlock')}"). Hugging Face's fine-grained FP8: "${q('hffBlock')}".</p>`,
      `<p>The real file, official from Qwen: ${raw(CMD.fp8Repo)}. Its config.json says ${raw(CMD.cfgScheme)}, ${raw(CMD.cfgBlock)} and ${raw(CMD.cfgAct)}. Dynamic means the activation scales are computed at run time, as in the per-token scheme. In its safetensors header each linear weight is F8_E4M3, with one BF16 scale for every ${s.block} by ${s.block} block: for ${raw('up_proj')} that is ${s.upBlocks[0]} by ${s.upBlocks[1]} scales.</p>`,
      `<p>A correction for older notes. The command ${raw(CMD.oldFlag)} on a BF16 model fails at vLLM ${VERSION}: its FP8 config code reads ${code('fp8OldIf')} and then raises "${q('fp8OldA')} ${q('fp8OldB')}" (two adjacent string pieces in the code; the message then points to the online-quantization docs). Our reading of the code; we did not run it, and we did not trace how a BF16 model reaches that line. Two working routes: load an FP8 file (${raw(CMD.serve)}), or quantize at load time with ${raw(CMD.online)} or ${raw(CMD.onlineBlock)}. The docs say of the per-tensor route: "${q('onlineLimited')}"</p>`,
    ],
    callout: { kind: 'warn', text: `${CMD.oldFlag} does not quantize a BF16 model in vLLM ${VERSION} (our reading of the code, not run). Load an FP8 file or use ${CMD.perTensor} or ${CMD.perBlock}.` },
    changes: [['+', 'scales per tensor, channel or block']], metrics: chips('each FP8 tensor', 'one scale per block', 'no calibration data'),
    scene: () => tableCard('FP8 scale layouts', [['layout', 14, 'start'], ['weights', 226, 'end'], ['activations', 406, 'end']], [
      [CMD.perTensor, 'per tensor', 'per token on Ada, Hopper'],
      [CMD.fp8dyn, 'per channel', 'per token'],
      [CMD.perBlock, CMD.wBlock, CMD.aBlock],
    ], 'where the scales live', 2),
  },
  {
    short: 'The FP8 file', chapter: 'concept', title: 'The real FP8 file, to the byte',
    body: [
      `<p>${raw(CMD.fp8Repo)} has two safetensors files of ${fmtInt(REAL.fp8.files[0])} and ${fmtInt(REAL.fp8.files[1])} bytes: ${fmtInt(s.f8.real)} bytes, ${fmtGB(s.f8.real, 3)}. Our arithmetic from the config and the headers: ${EXPR.fp8file} = ${fmtInt(s.f8.est)} bytes. The difference is ${fmtInt(s.f8.diff)} bytes. Per quantized weight that is ${EXPR.fp8bits} = ${bitsOf(s.f8.bitsPerWeight, 3)}: the scales cost almost nothing at this block size.</p>`,
      `<p>The file is ${times(s.f8.ratio)} smaller than the BF16 files (${fmtGB(s.f8.bf16File)}), not ${times(s.fp8Rate, 0)}, because the embedding, the output layer and the norms stay BF16: ${fmtGB(s.p.restBytes)}, ${pct(s.f8.restShare)} of the FP8 file (as in 5.30).</p>`,
      `<p>The floor (lesson 5.30's model: the weights, the context's KV read and one token's KV write, at ${G.bandwidthTBs} TB/s): BF16 ${fmtMs(bf.s)}, the FP8 file ${fmtMs(fp8.s)}: a ratio of our floors of ${times(fp8.speedup)}, ${perSec(fp8.tokensPerS)} by our floor. That is a floor by our model for one chat, not a measurement. The floor ratio sits a little below the file ratio (${times(s.f8.ratio)}) because both floors also read the same KV cache. Our floor counts every stored weight, including the embedding table (${fmtGB(s.nt.emb)}, BF16 in every file) that a decode step only looks up. The other reading leaves the table out: BF16 ${fmtMs(s.nt.bf16)}, the FP8 file ${fmtMs(s.nt.fp8)} (${times(s.nt.fp8x)}), the AWQ file ${fmtMs(s.nt.awq)} (${times(s.nt.awqx)}). Our arithmetic. The FP8 file is the one that can use the H100's FP8 tensor cores (next step). vLLM's docs claim "${q('fp8Docs')}" with no model, GPU or batch named, so it is a docs claim we cannot reproduce, and it is not the same quantity as our floor.</p>`,
      `<p>Quality: Give Me BF16 (${EXPR.gbSetup}): "${q('gbLossless')}" That is Llama-3.1, not Qwen3-8B. We found no FP8 quality number for Qwen3-8B in a saved source; lesson 5.34 plans the test.</p>`,
    ],
    callout: { kind: 'insight', text: 'FP8 halves the bytes of the quantized layers, not of the whole file: the BF16 rest stays.' },
    changes: [['+', `${fmtGB(s.f8.real, 3)}, ${times(s.f8.ratio)} smaller`]], metrics: chips('file on disk', fmtGB(s.f8.real, 3), `${times(fp8.speedup)} floor`),
    scene: () => tableCard('Qwen3-8B-FP8 (official file)', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['file bytes', fmtInt(s.f8.real)],
      ['our estimate', fmtInt(s.f8.est)],
      ['difference', `${fmtInt(s.f8.diff)} B`],
      ['bits per weight', f3(s.f8.bitsPerWeight)],
      ['floor, one chat', fmtMs(fp8.s)],
    ], `${times(s.f8.ratio)} smaller than BF16`, 4),
  },
  {
    short: 'The H100', chapter: 'concept', title: 'What an H100 can multiply in FP8, and in FP4',
    body: [
      `<p>NVIDIA's H100 page lists tensor-core rates for FP64, TF32, BF16, FP16, FP8 and INT8. The TF32, BF16, FP16, FP8 and INT8 rows are marked "with sparsity"; the FP64 rows are not. For the SXM card: BF16 ${fmtInt(H100.bf16SparseTF)} and FP8 ${fmtInt(H100.fp8SparseTF)} teraFLOPS. Dense is half, which is our derived reading (the Hopper blog says sparsity doubles the rate): ${x1(s.denseBf16)} for BF16 and ${fmtInt(s.denseFp8)} for FP8. NVIDIA's words: "${q('hopperFp8')}" The page has no FP4 row (we searched the saved page text). FP4 math starts with Blackwell: "${q('nvBlackwell')}"</p>`,
      `<p>Which GPUs run the FP8 matmul itself? Compute capability is NVIDIA's number for a GPU generation; vLLM's tables also write it as SM. vLLM: "${q('fp8Hw')}" The same page's table of versions: "${q('smVersions')}" So it is ${CMD.cc89}: Ada, Hopper and Blackwell, not "H100 and newer". Older GPUs: "${q('fp8Marlin')}" Hugging Face's fine-grained FP8 loader lists "${q('hffHw')}".</p>`,
      `<p>LLM Compressor recommends, for Hopper, "${q('lcsHopper')}" and for Ampere "${q('lcsAmpere')}". Our reading: the page gives throughput (Hopper) and memory (Ampere) as the reasons. Its table note: "${q('lcsColumn')}"</p>`,
    ],
    callout: { kind: 'tip', text: `FP8 math needs ${CMD.cc89}. On an H100 the FP8 rate is twice the BF16 rate and there is no FP4 rate.` },
    changes: [['+', 'FP8 at twice the BF16 rate'], ['-', 'no FP4 tensor-core row']], metrics: chips('tensor cores', 'FP8 needs Ada or newer', `FP8 rate ${times(s.fp8Rate, 0)} BF16`),
    scene: () => tableCard('H100 SXM tensor cores (TFLOPS)', [['format', 14, 'start'], ['page, sparse', 226, 'end'], ['dense (ours)', 406, 'end']], [
      ['BF16', fmtInt(H100.bf16SparseTF), x1(s.denseBf16)],
      ['FP8', fmtInt(H100.fp8SparseTF), fmtInt(s.denseFp8)],
      ['FP4', 'no row', 'none'],
    ], 'FP8 runs at twice BF16', 1),
  },
  {
    short: 'Roofline', chapter: 'concept', title: 'Memory time against compute time',
    body: [
      `<p>A step is <b>memory-bound</b> when its time is set by reading bytes, and <b>compute-bound</b> when it is set by multiplying (lesson 5.25). Hugging Face: "${q('hfCompute')}" To see where the line falls, take one layer, ${raw('up_proj')} (${LAYER.in} inputs, ${LAYER.out} outputs), with B tokens at once. Rule: ${FORMULA.roof}; ${FORMULA.compute}.</p>`,
      `<p>Our assumptions: the weights and the layer's inputs and outputs cross memory once; compute runs at the dense peaks; no dequantization cost, no kernel overhead, no tiling. So these are ceilings for one layer, not predictions. Ceiling speed-up over BF16 at ${R[0].B}, ${R[1].B}, ${R[2].B}, ${R[3].B} and ${R[4].B} tokens: FP8 ${CMD.w8a8} ${times(R[0].x[1])} at every size, if its outputs are kept at one byte too (our assumption): its bytes then halve and its rate doubles. With a sixteen-bit output it would be ${times(s.roof.wideOut[0].x)} at ${s.roof.wideOut[0].B}, ${times(s.roof.wideOut[1].x)} at ${s.roof.wideOut[1].B} and ${times(s.roof.wideOut[2].x)} at ${s.roof.wideOut[2].B} tokens. FP8 ${CMD.w8a16} ${times(R[0].x[2])}, ${times(R[1].x[2])}, ${times(R[2].x[2])}, ${times(R[3].x[2])}, ${times(R[4].x[2])}. INT4 ${CMD.w4a16} ${times(R[0].x[3])}, ${times(R[1].x[3])}, ${times(R[2].x[3])}, ${times(R[3].x[3])}, ${times(R[4].x[3])}.</p>`,
      `<p>Rule: ${FORMULA.cross}, for one layer with no KV read and ignoring activation bytes. BF16 turns compute-bound at about ${fmtInt(Math.round(s.roof.cross[0].B))} tokens, FP8 ${CMD.w8a8} at about ${fmtInt(Math.round(s.roof.cross[1].B))}, FP8 ${CMD.w8a16} at about ${fmtInt(Math.round(s.roof.cross[2].B))}, INT4 ${CMD.w4a16} at about ${fmtInt(Math.round(s.roof.cross[3].B))} (${fmtInt(Math.round(s.roof.crossNoScales))} if its scales are ignored): its compute still runs at the BF16 rate. Counting the activation bytes of the table's own model, BF16 crosses at about ${fmtInt(Math.round(s.roof.crossAct))}. Past that, a weight-only format has no more to give; ${CMD.w8a8} keeps its doubling in this one layer. A whole decode step reads the KV cache and stays memory-bound (next step).</p>`,
    ],
    callout: { kind: 'insight', text: 'Weight-only gains fade as tokens per step grow. In one layer W8A8 keeps its factor because the math itself gets faster; a whole decode step stays memory-bound.' },
    changes: [['+', 'crossover batch per format']], metrics: chips('one linear layer', 'ignores dequantizing', `${times(R[0].x[3])} at one token`),
    scene: () => tableCard('Ceiling speed-up over BF16, one layer', [['tokens at once', 14, 'start'], [CMD.w8a8, 170, 'end'], [CMD.w8a16, 290, 'end'], [CMD.w4a16, 406, 'end']],
      R.slice(0, 5).map((r) => [String(r.B), times(r.x[1]), times(r.x[2]), times(r.x[3])]), 'ceilings fall with tokens', 1),
  },
  {
    short: 'Batch and prefill', chapter: 'concept', title: 'Decode batches against a prefill chunk',
    body: [
      `<p>A whole decode step also reads each request's KV cache. At ${CTX} tokens of context one request's KV read takes ${fmtUsRaw(s.bf.kvUs)} at ${G.bandwidthTBs} TB/s, while its linear-layer math takes ${fmtUsRaw(s.bf.mathUs)} at the BF16 rate (${fmtUsRaw(s.bf.mathUsFp8)} at the FP8 rate). Our arithmetic, attention's own math left out (lesson 5.12). So by the floor a decode batch stays memory-bound at every batch size, and each request adds bytes.</p>`,
      `<p>Floors by batch size (${BATCHES.join(', ')} chats), each with every request's KV read (one H100, context ${CTX}): at ${BATCHES[2]} chats, BF16 ${fmtMs(dec(BATCHES[2])[0].s)}; the FP8 file ${fmtMs(dec(BATCHES[2])[1].s)} (${times(dec(BATCHES[2])[1].speedup)}); the AWQ file ${fmtMs(dec(BATCHES[2])[2].s)} (${times(dec(BATCHES[2])[2].speedup)}). At ${BATCHES[3]} chats: ${times(dec(BATCHES[3])[1].speedup)} and ${times(dec(BATCHES[3])[2].speedup)}. At one chat: ${times(dec(BATCHES[0])[1].speedup)} and ${times(dec(BATCHES[0])[2].speedup)}. The four-bit gain shrinks because KV bytes do not shrink.</p>`,
      `<p>Where the doubled FP8 rate shows: a fresh ${fmtInt(PREFILL)}-token prompt chunk (lesson 5.12's budget, no earlier KV to read). BF16 floor ${fmtMs(s.bf.prefill[0].s)}, compute-bound. The FP8 file ${fmtMs(s.bf.prefill[1].s)} (${times(s.bf.prefill[1].speedup)}); this counts only the linear layers, as above: attention's own math and the output layer are left out, so the ratio is for the linear layers. The four-bit AWQ file ${fmtMs(s.bf.prefill[2].s)} (${times(s.bf.prefill[2].speedup)}): weight-only kernels have no math advantage. Give Me BF16 (${EXPR.gbSetup}) says the same in words: "${q('gbPhases')}"</p>`,
      `<p>Its serving tests: "${q('gbSync')}" and for many queries "${q('gbAsync')}" "${q('gbCross')}" Different engine and models from ours, so we read it as the same shape as our ceilings, not as a match.</p>`,
    ],
    callout: { kind: 'insight', text: 'Decode is memory-bound, so bytes decide it. Prefill is compute-bound, so only a faster matmul helps.' },
    changes: [['+', 'floors per batch and for prefill']], metrics: chips('whole model, one H100', 'every request adds KV', `prefill: ${times(s.bf.prefill[1].speedup)} for FP8`),
    scene: () => tableCard('Floor speed-up over BF16', [['case', 14, 'start'], ['FP8 file', 226, 'end'], ['AWQ file', 406, 'end']], [
      ...BATCHES.map((B) => [`decode, ${B} chats`, times(dec(B)[1].speedup), times(dec(B)[2].speedup)]),
      [`prefill chunk`, times(s.bf.prefill[1].speedup), times(s.bf.prefill[2].speedup)],
    ], 'prefill is where FP8 pays', 4),
  },
  {
    short: 'Dequantizing', chapter: 'concept', title: 'Dequantizing is work, and the same bits can run at different speeds',
    body: [
      `<p>A weight-only kernel must turn each code back into a sixteen-bit number before the multiply. The AWQ paper counts it: "${q('awqOps')}" The paper counts this in its CPU discussion. That is ${s.dqOps} operations to prepare a weight and one to use it. The paper then contrasts two cases. For ${CMD.w8a8}, which keeps one precision for storage and compute: "${q('awqEpilogue')}" (the epilogue is the last step of a kernel, after the multiply). For ${CMD.w4a16}: "${q('awqLoop')}". Hugging Face: "${q('hfDequant')}" Our ceilings above leave this work out. Our reading: a real ${CMD.w4a16} kernel falls off earlier.</p>`,
      `<p>The Hugging Face benchmark shows how much the kernel matters: ${EXPR.hfSetup}, tokens per second. "${q('hfsBatch')}" The page names the hardware only for its largest model ("${q('hfsHardware')}"). For the Llama 3.1 8B rows it does not say, so we compare no FP8 row with a BF16 row, and we cannot say these numbers belong to an H100 or to any one card.</p>`,
      `<p>Eight four-bit tools run at ${f2(s.bench.lo)} to ${f2(s.bench.hi)} tokens/s, a ${times(s.bench.spread)} spread. They are different tools with different four-bit files, so the spread mixes kernel and library. The cleaner pairs: torchao int4wo ${f2(bn.torchao.tps)} against ${f2(bn.torchao.compiled)} with torch.compile on the same weights (${times(s.bench.aoX)}); GPTQModel ${f2(bn.GPTQModel.tps)} against ${f2(bn.GPTQModel.marlin)} with Marlin (${times(s.bench.marlinX)}). Compiled BF16 in the same table is ${f2(BENCH.bf16.compiled)} tokens/s, so our reading is that torchao's ${f2(bn.torchao.compiled)} is close to it, not far above. The two rows come from one table whose card is unnamed, so we draw no ratio between an eight-bit row and BF16. Run with Hugging Face transformers, per its docs; not vLLM.</p>`,
    ],
    callout: { kind: 'warn', text: 'Same bit width does not mean same speed: the kernel and the library decide.' },
    changes: [['~', `${times(s.bench.spread)} spread across four-bit tools`]], metrics: chips('the kernel', 'unpack and scale', `${f2(s.bench.lo)} to ${f2(s.bench.hi)} tok/s`),
    scene: () => barsCard('Four-bit tools, tokens/s (batch one)', [
      ...[0, 1, 3, 6, 7].map((i) => BENCH.four[i]).map((r) => ({ label: r.short, v: r.tps, text: f2(r.tps), color: COL.mixed })),
      { label: 'ao, compiled', v: bn.torchao.compiled, text: f2(bn.torchao.compiled), color: COL.hit },
    ], 'same bits, different speed; last bar: torch.compile'),
  },
  {
    short: 'Which kernel', chapter: 'concept', title: 'The kernel decides the format that really runs',
    body: [
      `<p>LLM Compressor's guide: "${q('lcgKernel')}" A word list first. GEMM is the matmul. MoE experts are the separate sub-networks inside a mixture-of-experts model. Humming is one more kernel on the list below. For plain MXFP4 the same guide says: "${q('lcgMxUse')}" Its example is under ${CMD.mxfp4fp8} (MXFP4 weights, declared FP8 activations), for dense layers, not MoE experts: "${q('lcgHumming')}" And: "${q('lcgNoKernel')}" The checkpoint declares one thing; the kernel that gets selected decides.</p>`,
      `<p>vLLM does not hide the choice: "${q('kernelSel')}" For block-quantized FP8 checkpoints on CUDA "${q('kernelOrder')}" The Qwen3-8B-FP8 file is block-quantized, so this is the path it takes (our reading; we did not trace it to a kernel name on an H100). On GPUs without FP8 math: "${q('kernelOld')}" And "${q('kernelNoFallback')}" List the backends with ${raw(CMD.help)}; ${raw(CMD.backend)} picks one for all quantized linear layers.</p>`,
      `<p>So the fallbacks are real but not silent. FP8 on a GPU without ${CMD.cc89} runs as ${CMD.w8a16}. An FP4 file without a native kernel: "${q('nvfp4Fallback')}" MXFP8 online: "${q('onlineMx')}" (SM is the same number as compute capability). In vLLM, Marlin keeps activations sixteen-bit: "${q('marlin16')}" The real risk is the one in the first paragraph: a file declared ${CMD.w8a8} or ${CMD.w4a4} can run as ${CMD.w8a16} or ${CMD.w4a16}.</p>`,
      `<p>Two more facts for old notes. Hugging Face's FP-Quant page still documents an emulation path for FP4 off Blackwell: "${q('hfqEmulate')}" But vLLM ${VERSION} says: "${q('fpQuantGone')}" Hugging Face's TGI page lists FP8 among its options ("${q('tgiList')}") and says "${q('tgiFly')}" It names no hardware or kernels, and our engine is vLLM.</p>`,
    ],
    callout: { kind: 'tip', text: 'Read the start-up log: it names the kernel for each layer. A weight-only kernel means sixteen-bit activations.' },
    changes: [['~', 'declared format and running format can differ']], metrics: chips('start-up log', 'one line per layer', 'the real format'),
    scene: () => textCard('Which kernel ran?', [
      'declared: the checkpoint says W8A8 or W4A4',
      'chosen: vLLM picks a kernel at load',
      'logged: a line names it for each layer',
      'if weight-only, activations stay sixteen-bit',
    ], 'the kernel decides'),
  },
  {
    short: 'FP4 formats', chapter: 'concept', title: 'FP4: sixteen codes and a block scale',
    body: [
      `<p>FP4 here is E2M1. NVIDIA describes the structure: "${q('nvE2M1')}" And the values: "${q('nvValues')}" We built the grid from the bit pattern: eight magnitudes with the top at ${s.gridTop}, and ${s.codes} codes with the sign. With so few codes, a block scale is part of the format (lesson 5.30).</p>`,
      `<p><b>MXFP4</b> (the Open Compute Project's microscaling format): blocks of ${s.mx.block} values and an E8M0 scale (our reading of the name: eight exponent bits and no mantissa, so every scale is a power of two). The MX paper's table row reads "${q('mxTable')}" (format, block size, scale format, scale bits, element format, element bits). LLM Compressor: "${q('lcgMxScale')}" The shared exponent is the exponent of the block's largest value minus the exponent of the element format's largest number (${FORMULA.mxScale} for this grid); elements are divided by the scale and clamped. The paper notes "${q('mxOther')}".</p>`,
      `<p><b>NVFP4</b>: blocks of ${s.nv.block} and a fractional scale. NVIDIA: "${q('nvTwoLevel')}" "${q('nvFraction')}"</p>`,
      `<p>Cost per weight: ${FORMULA.bpw}. MXFP4 ${EXPR.mxBits} = ${s.mxBits}; NVFP4 ${EXPR.nvBits} = ${s.nvBits}, as the MR-GPTQ paper says: "${q('mrBits')}" For comparison INT4 with a sixteen-bit scale: ${s.int4Bits} at group ${s.groups[0]} and ${s.int4g32Bits} at group ${s.groups[1]}. NVIDIA's "${q('nvFootprint')}" is right per value (our arithmetic: ${f2(s.fp4.perValueVsFp16)} and ${f2(s.fp4.perValueVsFp8)}). For the whole Qwen3-8B file it is less, ${times(s.fp4.nvVsBf16)} against the BF16 files and ${times(s.fp4.nvVsFp8)} against the FP8 file, because ${pct(s.p.restShare)} of the weights stay BF16.</p>`,
      `<p>Real byte counts, from two community uploads (an NVIDIA-published NVFP4 file for Qwen3-8B also exists, ${raw(CMD.nvidiaNv)}; it is in the Hub search we saved, but we did not open it): ${raw(REAL.nvfp4.repo)}, ${fmtInt(s.fp4.nvReal)} bytes. Its codes take ${fmtInt(s.fp4.u8Nv)} (half a byte per weight), its E4M3 scales ${fmtInt(s.fp4.e4m3Nv)}, plus ${REAL.nvfp4.f32} FP32 scalars. Our estimate ${fmtInt(s.fp4.nvEst)} is ${fmtInt(s.fp4.nvDiff)} bytes (${pct4(s.fp4.nvDiffShare)}) below; two safetensors headers could explain that, but we did not read them. ${raw(REAL.mxfp4.repo)}: its code tensor is ${fmtInt(s.fp4.u8Mx)} bytes, exactly half a byte per weight plus one E8M0 byte per ${s.mx.block}; the file is ${fmtInt(s.fp4.mxReal)} against our ${fmtInt(s.fp4.mxEst)} (${fmtInt(s.fp4.mxDiff)} bytes, ${pct(s.fp4.mxDiffShare, 3)}); the Hub lists ${fmtInt(REAL.mxfp4.extraBf16)} extra BF16 values (${fmtInt(s.fp4.mxExtraBytes)} bytes), which we did not trace.</p>`,
    ],
    callout: { kind: 'insight', text: 'Block size and scale format are part of an FP4 format, and they decide its cost and its error.' },
    changes: [['+', 'MXFP4: block, power-of-two scale'], ['+', 'NVFP4: smaller block, fractional scale']], metrics: chips('every block of weights', `${s.mxBits} or ${s.nvBits} per weight`, 'a smaller file'),
    scene: () => tableCard('Two FP4 formats', [['', 14, 'start'], ['MXFP4', 226, 'end'], ['NVFP4', 406, 'end']], [
      ['block of values', String(s.mx.block), String(s.nv.block)],
      ['block scale', 'E8M0', 'E4M3'],
      ['tensor scale', 'none', 'FP32'],
      ['bits per weight', String(s.mxBits), String(s.nvBits)],
    ], 'block size and scale', 3),
  },
  {
    short: 'Power-of-two scale', chapter: 'concept', title: 'Why the scale format matters',
    body: [
      `<p>A power-of-two scale can only be a power of two. With ${FORMULA.mxScale} (the MX paper's example recipe; it allows others, and our arithmetic below uses this one), a block's largest value lands between ${s.mxLo} and just under ${s.mxHi} on a grid whose top is ${s.gridTop}. NVIDIA: "${q('nvPow2')}" NVFP4's scale (${FORMULA.nvScale}) puts the maximum near ${s.gridTop}. Our arithmetic on one block (tensor scale left out): if its largest value is ${s.demo.table[0].a}, ${s.demo.table[1].a} or ${s.demo.table[4].a}, the power-of-two scale lands it exactly on a grid point (error ${pct(s.demo.table[0].mxErr)}). At ${s.demo.table[2].a} it lands at ${f2(s.demo.table[2].pos)}, exactly halfway between four and six; our code sends a tie to the smaller value, so it rounds down to four: ${pct(s.demo.table[2].mxErr)} off. At ${s.demo.table[3].a} it lands at ${f2(s.demo.table[3].pos)}, above the top, and is clipped to six: ${pct(s.demo.table[3].mxErr)} off. At ${s.demo.table[5].a} it lands at ${f2(s.demo.table[5].pos)} and rounds up to six: ${pct(s.demo.table[5].mxErr)} off. The worst case is a maximum just under ${s.mxHi}: it is clipped to ${s.gridTop}, off by ${pct(s.demo.worstClip, 0)}. NVFP4's fractional scale keeps these six values within ${pct(Math.max(...s.demo.table.map((r) => r.nvErr)))}.</p>`,
      `<p>A demo on made-up weights (bell-shaped, ${fmtInt(DEMO.n)} of them, round to nearest only; Python cell below). Relative squared error, plain: INT4 g${s.groups[0]}: ${f5(s.demo.clean.int4g128)}, INT4 g${s.groups[1]}: ${f5(s.demo.clean.int4g32)}, MXFP4: ${f5(s.demo.clean.mxfp4)}, NVFP4: ${f5(s.demo.clean.nvfp4)}. With about one weight in a thousand ${DEMO.big} times larger (${s.demo.outliers} of them): ${f5(s.demo.big.int4g128)}, ${f5(s.demo.big.int4g32)}, ${f5(s.demo.big.mxfp4)}, ${f5(s.demo.big.nvfp4)}. Our reading: small blocks and a fractional scale contain outliers; the sixteen-value block costs ${f2(s.extraBits)} bits more than MXFP4. Rounding alone: GPTQ, rotations or training change these numbers.</p>`,
      `<p>The MR-GPTQ paper's abstract: "${q('mrAbstractNv')}" and "${q('mrAbstractMx')}" Its rotation (a Hadamard transform) helps MXFP4 but not NVFP4: "${q('mrHadamard')}"</p>`,
      `<p>Real numbers, from the paper's ${CMD.table10} (not our runs): average recovery (our reading of the table: the quantized model's average score as a share of the BF16 model's), Qwen3-8B, the authors' kernels inside vLLM (the paper's own tasks: GSM8K, MMLU, Winogrande and HellaSwag in its main tests; we did not trace the exact list behind this table, nor the GPU of this run). NVFP4: round-to-nearest ${f1(s.recovery.nvfp4.rtn)}%, GPTQ ${f1(s.recovery.nvfp4.gptq)}%, MR-GPTQ with rotation ${f1(s.recovery.nvfp4.mr)}%. MXFP4: round-to-nearest ${f1(s.recovery.mxfp4.rtn)}%, GPTQ ${f1(s.recovery.mxfp4.gptq)}%, MR-GPTQ ${f1(s.recovery.mxfp4.mr)}%, and ${f1(s.recovery.mxfp4.qat)}% with quantization-aware training. The abstract ends: "${q('mrNotUpgrade')}" and goes on to praise format-specific methods. Its results: "${q('mrSimilar')}" Our reading: Blackwell hardware is the reason to use FP4, not accuracy.</p>`,
    ],
    callout: { kind: 'warn', text: `With the MX paper's example recipe, a power-of-two scale can put a block's largest value off by up to a quarter in the worst case (a fifth in the worst of our six). Round-to-nearest MXFP4 gives up accuracy that NVFP4 keeps (our arithmetic and the paper's table).` },
    changes: [['~', 'E8M0 scale: coarse', ], ['+', 'E4M3 scale: fine']], metrics: chips('the block scale', `+${f2(s.extraBits)} bits per weight`, `${f1(s.recovery.nvfp4.rtn)}% and ${f1(s.recovery.mxfp4.rtn)}%`),
    scene: () => tableCard('Rounding error, made-up weights', [['scheme', 14, 'start'], ['plain', 226, 'end'], ['with outliers', 406, 'end']], [
      [`INT4 g${s.groups[0]}`, f5(s.demo.clean.int4g128), f5(s.demo.big.int4g128)],
      [`INT4 g${s.groups[1]}`, f5(s.demo.clean.int4g32), f5(s.demo.big.int4g32)],
      ['MXFP4', f5(s.demo.clean.mxfp4), f5(s.demo.big.mxfp4)],
      ['NVFP4', f5(s.demo.clean.nvfp4), f5(s.demo.big.nvfp4)],
    ], 'the scale format shows', 3),
  },
  {
    short: 'FP4 on H100', chapter: 'concept', title: 'FP4 on our H100: a smaller file, not a faster matmul',
    body: [
      `<p>The H100 has no FP4 rate (see the H100 step). LLM Compressor says FP4 checkpoints also load on older GPUs (Ampere and newer). "${q('lcsOld')}" For NVFP4: "${q('nvfp4Fallback')}" Hugging Face's own NVFP4 loader is stricter: "${q('hfnHw')}" Where FP4 does speed up, on Blackwell, the MR-GPTQ authors report "${q('mrKernels')}". The layer-wise number is for one layer: "${q('mrLayer')}" The end-to-end number is for MXFP4: "${q('mrE2E')}" These are their kernels on B200, not Hopper; no source we saved measures an FP4 file on Hopper.</p>`,
      `<p>The floors of the real files on one H100, one chat, context ${CTX} (floors by our model, ratios of our floors; our arithmetic): BF16 ${fmtMs(bf.s)}; FP8 file ${fmtMs(fp8.s)} (${times(fp8.speedup)}); AWQ file, official ${raw(CMD.awqRepo)}, ${fmtMs(awq.s)} (${times(awq.speedup)}); GPTQ file, community ${raw(CMD.gptqRepo)}, ${fmtMs(gptq.s)} (${times(gptq.speedup)}); MXFP4 file ${fmtMs(mxf.s)} (${times(mxf.speedup)}); NVFP4 file ${fmtMs(nvf.s)} (${times(nvf.speedup)}). Our reading of the vLLM docs, not run: only the FP8 row runs ${CMD.w8a8} on the H100's tensor cores; the AWQ, GPTQ and NVFP4 rows run weight-only through Marlin. The MXFP4 row is a bytes floor only: its config says ${raw(CMD.fpQuant)} and ${raw(CMD.hadamard)}, which is our reading of an FP-Quant file with a Hadamard rotation, so not plain round-to-nearest, and vLLM ${VERSION} removed that method (see the kernel step), so we do not expect it to load there. The FP4 floors are byte counts: they leave out unpacking and how close a kernel gets to ${G.bandwidthTBs} TB/s. They are floors by our model, never what to expect.</p>`,
      `<p>One more correction to old notes: "NVFP4 needs calibration" is half true. LLM Compressor's NVFP4 entry says "${q('lcgNvfp4Calib')}" (that is for ${CMD.w4a4}), and also "${q('lcgNvfp4A16')}" For MXFP4: "${q('lcgMxCalib')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'On an H100 an FP4 file saves bytes. Only Blackwell multiplies FP4.' },
    changes: [['+', 'FP4 as a memory format on Hopper']], metrics: chips('H100, Marlin', 'activations in BF16', `${times(nvf.speedup)} floor, bytes`),
    scene: () => barsCard('Floor, one chat, one H100', [
      { label: 'BF16', v: bf.s, text: fmtMs(bf.s), color: COL.changed },
      { label: 'FP8 file', v: fp8.s, text: fmtMs(fp8.s), color: COL.own },
      { label: 'AWQ file', v: awq.s, text: fmtMs(awq.s), color: COL.hit },
      { label: 'MXFP4 file', v: mxf.s, text: fmtMs(mxf.s), color: COL.mixed },
      { label: 'NVFP4 file', v: nvf.s, text: fmtMs(nvf.s), color: COL.mixed },
    ], 'FP4 files: a bytes floor'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'Which kernel ran, and what did it buy?',
    body: [
      `<p>Weight-only formats (${CMD.w4a16}) win by moving fewer bytes, so they help decode at small batch and fade as tokens per step grow. ${CMD.w8a8} FP8 is the one format whose matmul runs on the H100's tensor cores at twice the BF16 rate (${CMD.cc89}); it helps prefill chunks, and by our floors it also halves the bytes of the quantized layers. A whole decode step stays memory-bound by our floor, so it gains only through those bytes. FP4 on Hopper is a memory format: MXFP4 and NVFP4 differ in block size and scale, with NVFP4's smaller block and fractional scale keeping more accuracy under round-to-nearest.</p>`,
      `<p>Before you trust a speed-up: read the kernel in the start-up log, ask whether your traffic is decode-bound or prefill-bound, and compare quality on your own prompts. Every speed number in this lesson is a floor or a borrowed measurement with its setup named.</p>`,
      `<p>Next: choosing a precision (lesson 5.34).</p>`,
    ],
    callout: { kind: 'tip', text: 'Log first, then floor, then your own test.' },
    changes: [['+', 'kernel, phase, quality: three checks']], metrics: chips('your server', 'read the log', 'the format that ran'),
    scene: () => textCard('Before you pick a format', [
      'read the kernel line in the start-up log',
      'weight-only: fewer bytes, helps decode',
      'W8A8: faster math, helps prefill',
      'FP4 on Hopper: a memory format',
    ], 'the kernel decides'),
  },
];

export const lesson = {
  id: 'fp8fp4', number: '5.33', track: 'Track 5: Inference engineering', section: 'F. Smaller numbers',
  title: 'FP8 and FP4 for serving',
  summary: `Weight-only against weight-and-activation, why the kernel decides the speed, FP8 as the real H100 path, FP4 as a format and a memory saving on Hopper, with floors from real Qwen3-8B files (vLLM ${VERSION}).`,
  minutes: 22, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '5.34 Choosing a precision', nextHref: '#/5.34/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What the GPU multiplies: weight-only or both', step: 1 },
    { text: 'FP8 on the H100 and the real file', step: 4 },
    { text: 'Why batch size and phase decide the gain', step: 7 },
    { text: 'The kernel decides the format that runs', step: 9 },
    { text: 'FP4 as a format, and on Hopper', step: 12 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./fp8fp4.py', import.meta.url), 'The FP8 file bytes, the floors of the real files, the roofline of one layer, and the four-bit rounding demo with the block-maximum table. Change the batch, the block size or the outlier size and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/fp8fp4/math.js'),
  },
};
