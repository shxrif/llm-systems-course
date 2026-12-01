// Lesson 5.34: choosing a precision. Every fact comes from ./math.js; no number is typed here
// (tests/check-precision.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, HR, AWQP, GB1, GB4, GB2, GBMODELS, GBPERF, STAT, DOCS, DEMO, UTIL, BATCHES, CARD_BYTES,
  VERSION, SOURCES, CHECKED, WORK, DEEPER, HW, hwRow, fmtInt, fmtMs, fmtGB, times, pct, f1, f2, f4, pts, fmtN,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const F = s.byKey, cap = s.cap.rows, cap1 = s.caps[1].rows, last = s.batch[s.batch.length - 1], first = s.batch[0];
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const q = (k) => esc(say(k));
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (binds, format, gain) => ({ binds: metric(binds, 'what binds'), format: metric(format, 'which format'), gain: metric(gain, 'what you get') });
const gb2 = (b) => (b / 1e9).toFixed(2);
const tf = (x) => x.toFixed(1);
const [crBf, crFp, crW4] = s.cross;
const kind = (f) => (f.who === 'community' ? `${f.name} *` : f.name);
const dir = (r) => (r.diff < 0 ? 'lower' : 'higher');
const runLine = (r) => `${f2(Math.abs(r.diff))} points ${dir(r)}, interval plus or minus ${f2(r.half)}`;

const steps = [
  {
    short: 'Which limit', chapter: 'problem', title: 'Does it fit? The wrong first question',
    body: [
      `<p>You serve Qwen3-8B with vLLM ${VERSION} on one H100, as in lessons 5.25 to 5.33. A <b>precision</b> is the number format of the weights: BF16 uses sixteen bits for each, FP8 eight, the four-bit formats four. The question for this lesson: given a GPU, a model and a quality limit, which format, and how do you test it on your traffic?</p>`,
      `<p>The usual advice starts with fit: a model too big for the card gets four bits first. Check it for our case. The BF16 file is ${fmtGB(F.bf16.bytes)} on a card sold as ${s.cardGB} GB. It fits with ${fmtGB(CARD_BYTES - F.bf16.bytes)} to spare, so size is not the limit.</p>`,
      `<p>Four limits can bind instead. <b>Memory room</b>: the weight file, the cache pool, and how many requests fit at once. <b>Time per token</b> at light load. <b>Throughput</b> at heavy load. <b>Quality</b>: how much loss you accept. A format that helps one limit can do nothing for another, so name the one that binds first. We take them in turn.</p>`,
      `<p>One warning for the whole lesson: no source we have measures a quantized Qwen3-8B on an H100, and we ran no GPU. Sizes, floors and room are our arithmetic on real file sizes. Quality numbers belong to the paper that measured them, on its own setup; we name the setup each time. The lesson ends with a procedure and a test, not one pick.</p>`,
    ],
    callout: { kind: 'insight', text: 'Name the limit that binds first. The format follows from it.' },
    changes: [['+', 'four limits to check, not one']],
    metrics: chips('fit does not bind', 'none chosen yet', `${gb2(F.bf16.bytes)} of ${s.cardGB} GB`),
    scene: () => barsCard('Weight files against the card (listed)', [
      { label: 'card, sold', v: CARD_BYTES, text: `${s.cardGB} GB`, color: COL.own },
      { label: 'BF16 file', v: F.bf16.bytes, text: fmtGB(F.bf16.bytes), color: COL.changed },
      { label: 'FP8 file', v: F.fp8.bytes, text: fmtGB(F.fp8.bytes), color: COL.mixed },
      { label: 'AWQ file', v: F.awq.bytes, text: fmtGB(F.awq.bytes), color: COL.hit },
    ], 'it fits easily'),
  },
  {
    short: 'The files', chapter: 'concept', title: 'The real files, side by side',
    body: [
      `<p>The files you can choose from are real. Two are Qwen's own: an FP8 file (each block of weights shares one scale; its config lists a dynamic activation scheme, so our reading is that it belongs to the W8A8 FP8 family named below) and an AWQ file (four-bit weights, lesson 5.32). Three are community files, marked with a star: GPTQ (lesson 5.31) and two four-bit float formats, NVFP4 and MXFP4 (lesson 5.33). Sizes are the Hub's listing, summed over the weight files. We downloaded none.</p>`,
      `<p>Beside each size, the <b>floor by our model</b>: the bytes of the file plus the cache bytes of one chat, divided by ${s.bw} TB/s (lesson 5.25's model, context ${s.ctx}). It is the fewest milliseconds our model allows. A real step is slower, and nothing here is measured. BF16: ${fmtMs(F.bf16.s)}. FP8 file: ${fmtMs(F.fp8.s)} (${times(F.fp8.x)} lower). AWQ file: ${fmtMs(F.awq.s)} (${times(F.awq.x)} lower). The GPTQ and NVFP4 files: ${fmtMs(F.gptq.s)} and ${fmtMs(F.nvfp4.s)}.</p>`,
      `<p>Our model counts every stored weight, including the embedding table, as read at every step. A decode step only looks up a few rows of that table, so reading only those rows would lower every floor: without the table, BF16 ${fmtMs(s.noEmb.bf16)}, FP8 file ${fmtMs(s.noEmb.fp8)}, AWQ file ${fmtMs(s.noEmb.awq)} (our arithmetic; lessons 5.30 and 5.31 count it the same way).</p>`,
      `<p>The MXFP4 file's floor (${fmtMs(F.mxfp4.s)}) is size arithmetic only. Its config names the FP-Quant format, and the vLLM ${VERSION} quantization page says: "${q('fpQuantGone')}" So we do not know that this file loads in vLLM ${VERSION}. The NVFP4 file is a compressed-tensors checkpoint, the format that page points to.</p>`,
      `<p>Why is the AWQ file not four times smaller? In the AWQ and FP8 files, whose headers we saved, the embedding, the output layer and the norms are BF16: ${pct(s.keep.share)} of the BF16 weights, which is ${pct(s.keep.awq, 0)} of the AWQ file and ${pct(s.keep.fp8, 0)} of the FP8 file. The configs we saved for the GPTQ, NVFP4 and MXFP4 files also leave the output layer alone; we saved no header for those three. Quantizing the output layer too would save about ${s.keep.headSaved.toFixed(2)} GB at four bits (our arithmetic). The recipe on vLLM's FP8 page leaves it alone with this line in the recipe: ${code('ignoreHead')} (a list holding the layer name; the trailing comma is part of the source line).</p>`,
      `<p>An H100 is a Hopper card, and the LLM Compressor docs list the FP4 formats for Blackwell, so there is no FP4 activation speed-up here. The docs, about the compressed-tensors checkpoints they write: "${q('fp4Load')}" Marlin is a weight-only kernel: it reads four-bit weights and keeps activations in sixteen bits. So weights are read at four bits and our floor for the NVFP4 file is lower, ${times(F.nvfp4.x)} lower than BF16; no source we saved times it.</p>`,
    ],
    callout: { kind: 'warn', text: 'A floor is by our model: the file decides the bytes, the kernel decides the speed.' },
    changes: [['-', `${fmtGB(F.bf16.bytes)} to ${fmtGB(F.awq.bytes)} (AWQ file)`], ['-', `floor ${fmtMs(F.bf16.s)} to ${fmtMs(F.awq.s)}`]],
    metrics: chips('time per token', 'any smaller file', `floor ratio ${times(F.awq.x)}`),
    scene: () => tableCard('Files (listed), floors (derived); * community', [['file', 14, 'start'], ['size', 196, 'end'], ['floor', 306, 'end'], ['vs BF16', 406, 'end']],
      s.files.map((f) => [kind(f), fmtGB(f.bytes), fmtMs(f.s), times(f.x)]), 'floors by our model', 2),
  },
  {
    short: 'Cache room', chapter: 'concept', title: 'Freed bytes become room for the cache',
    body: [
      `<p>Lesson 5.7's pool: vLLM takes a share of the card, subtracts the weight file, and gives the rest to the KV cache (the stored keys and values of running requests). ${FORMULA.pool}. In vLLM ${VERSION} the share depends on the extensible KV cache, which sizes the pool from the memory vLLM measures instead of a fixed share. The source, vLLM's config file, says of the setting that picks the share: "${q('gmu')}" It adds, about the extensible KV cache: "${q('gmuCuda')}" So the ${VERSION} default on CUDA is ${f1(UTIL.extensible)}. We use the older fixed share, ${UTIL.other}, as a more cautious count (our choice), so the pool is ${EXPR.pool}. The results at ${f1(UTIL.extensible)} come beside it.</p>`,
      `<p>What this arithmetic leaves out, so you can discount it: the card is counted at its sold ${s.cardGB} GB, while NVIDIA's MIG example lists ${fmtInt(s.smiMiB)} MiB for an ${EXPR.smi} (about ${f1(s.smiGB)} GB), which is more; and the activations, CUDA graphs and other reserve are not subtracted, because their size is in no source we saved. Take the comparison between files more seriously than any one count. One BF16 token of cache is ${fmtInt(s.perTok)} bytes, so a request of ${s.ctx} tokens holds ${(s.reqBytes / 1e6).toFixed(1)} MB.</p>`,
      `<p>BF16 file: pool ${fmtGB(cap[0].pool)}, ${fmtInt(cap[0].tokens)} tokens, ${f1(cap[0].req)} requests of ${s.ctx} tokens, or ${f1(cap[0].long)} requests at the model's longest, ${fmtInt(s.longCtx)} tokens. FP8 file: ${fmtGB(cap[1].pool)} (${times(cap[1].x, 3)}), ${f1(cap[1].req)} and ${f1(cap[1].long)}. AWQ file: ${fmtGB(cap[2].pool)} (${times(cap[2].x, 3)}), ${f1(cap[2].req)} and ${f1(cap[2].long)}. All derived.</p>`,
      `<p>In tokens: the freed bytes divided by the cache bytes per token give ${fmtInt(s.freed.fp8.tokens)} more tokens with the FP8 file and ${fmtInt(s.freed.awq.tokens)} with the AWQ file. At utilisation ${f1(UTIL.extensible)}, the ${VERSION} default, the pools are ${fmtGB(cap1[0].pool)}, ${fmtGB(cap1[1].pool)} and ${fmtGB(cap1[2].pool)}, which is ${f1(cap1[0].req)}, ${f1(cap1[1].req)} and ${f1(cap1[2].req)} requests of ${s.ctx} tokens, and the gains are ${times(cap1[1].x, 3)} and ${times(cap1[2].x, 3)}. We headline ${UTIL.other} because it is the more cautious count; the gains are close either way.</p>`,
      `<p>That is not the three to five times more requests that some people claim; no source we saved states that figure. Our reading, from the pool formula: the pool grows by the file bytes freed divided by the pool before, so three to five times needs BF16 weights that fill most of the card. Our arithmetic for a made-up model with ${fmtGB(s.rule.bytes, 0)} of BF16 weights and a file a quarter the size: the pool goes from ${fmtGB(s.rule.pool0)} to ${fmtGB(s.rule.pool1)}, which is ${times(s.rule.x, 1)}. Here the cache already had ${fmtGB(cap[0].pool)}: the pool grows by ${pct(cap[1].more, 0)} to ${pct(cap[2].more, 0)}.</p>`,
    ],
    callout: { kind: 'insight', text: `Freed weight bytes become cache room. For this model on this card the pool grows ${pct(cap[1].more, 0)} to ${pct(cap[2].more, 0)}, not threefold.` },
    changes: [['+', `pool ${fmtGB(cap[0].pool)} to ${fmtGB(cap[2].pool)}`], ['+', `${f1(cap[0].req)} to ${f1(cap[2].req)} requests`]],
    metrics: chips('cache room', 'FP8 or AWQ file', `pool ${times(cap[2].x)}`),
    scene: () => barsCard(`Requests of ${s.ctx} tokens that fit (derived)`, [
      { label: 'BF16 file', v: cap[0].req, text: f1(cap[0].req), color: COL.changed },
      { label: 'FP8 file', v: cap[1].req, text: f1(cap[1].req), color: COL.mixed },
      { label: 'AWQ file', v: cap[2].req, text: f1(cap[2].req), color: COL.hit },
    ], 'a gain, not a multiple'),
  },
  {
    short: 'Room or speed', chapter: 'concept', title: 'Room is not speed',
    body: [
      `<p>More requests fit does not mean more requests arrive. If your load stays below the pool, the extra room sits empty and the only change you see is the time of each step. If your load fills the pool, the freed bytes let the batch grow, and a bigger batch costs less per token because the weights are read once per step for all of them (our reading).</p>`,
      `<p>So the floor must be for the batch, not for one chat: every request's cache is read at every step. Floor of one step with R requests at context ${s.ctx}: ${FORMULA.floor}, with the cache part counted R times.</p>`,
      `<p>With ${fmtInt(first.R)} request: BF16 ${fmtMs(first.bf16.s)}, FP8 file ${fmtMs(first.fp8.s)}, AWQ file ${fmtMs(first.awq.s)}, so the AWQ floor is ${times(first.awqx)} shorter. At ${fmtInt(s.batch[1].R)} requests the AWQ gain is ${times(s.batch[1].awqx)}; at ${fmtInt(s.batch[2].R)}, ${times(s.batch[2].awqx)}; at ${fmtInt(last.R)}, the whole BF16 pool, ${times(last.awqx)} (FP8 file ${times(last.fp8x)}). All derived.</p>`,
      `<p>The reason: at ${fmtInt(last.R)} requests the caches are ${pct(last.bf16.kvShare, 0)} of the bytes read, so the weight file counts for less. We checked the other limit too: counting the layer weights only, the math floor at that batch is ${fmtMs(last.bf16.comp)}, below the ${fmtMs(last.bf16.mem)} memory floor, so memory still sets it. Shrinking the cache itself is lesson 5.35.</p>`,
    ],
    callout: { kind: 'warn', text: 'The gain from fewer weight bytes is biggest at light load and shrinks as the batch fills the pool.' },
    changes: [['~', `AWQ floor gain ${times(first.awqx)} to ${times(last.awqx)}`]],
    metrics: chips('load level', 'smaller weight file', `${times(first.awqx)} down to ${times(last.awqx)}`),
    scene: () => tableCard('Floor of one step, many requests (derived)', [['requests', 14, 'start'], ['BF16', 128, 'end'], ['FP8', 214, 'end'], ['AWQ', 300, 'end'], ['AWQ gain', 406, 'end']],
      s.batch.map((b) => [fmtInt(b.R), fmtMs(b.bf16.s, 1), fmtMs(b.fp8.s, 1), fmtMs(b.awq.s, 1), times(b.awqx)]), 'the gain shrinks with load', s.batch.length - 1),
  },
  {
    short: 'Light or heavy', chapter: 'concept', title: 'Light load or heavy load',
    body: [
      `<p>Two formats matter on this card. <b>W4A16</b>: four-bit weights and sixteen-bit activations (the AWQ and GPTQ files). <b>W8A8</b>: eight-bit weights and activations, FP8 on Hopper (Qwen's FP8 file is the one we count here, our reading from its dynamic activation scheme). An outside study (Give Me BF16: ${GBMODELS} served with ${GBPERF}, so a different setup from ours) found: "${q('gbRec')}" and "${q('gbMixed')}" Where one overtakes the other: "${q('gbCross')}"</p>`,
      `<p>The LLM Compressor docs give one pick per GPU generation, not per load. For Hopper: "${q('hopper')}". For Ampere: "${q('ampere')}". Our reading: the Hopper line matches the heavy-load result of the outside study above; the Ampere line is about memory.</p>`,
      `<p>Why the answer might flip, in our arithmetic, for the linear layers only. Take the weight matmuls of one layer. One step takes the longer of two times: reading the weights, or doing the math. They are equal at a batch of ${FORMULA.cross}. The two in that formula is one multiply and one add per weight per token. (Batch here means tokens in the step; in decode that is about one per running request.) This model leaves out the cache reads, the embedding table and the output layer. Peak math rates are the H100 page's numbers with sparsity halved: ${tf(crBf.tf)} teraFLOPS for BF16, ${tf(crFp.tf)} for FP8.</p>`,
      `<p>A format <b>turns</b> at the batch where reading and math take equally long: below it the step is limited by reading, above it by math. BF16 turns at ${fmtN(crBf.b)}. FP8 W8A8 turns at ${fmtN(crFp.b)} too: it reads half as many bytes, but its math runs ${times(s.ceil.fp8, 0)} as fast. W4A16 turns at ${fmtN(crW4.b)}: it reads about a quarter of the bytes (${f2(crW4.bits)} bits per weight: four bits plus a ${s.awqGroup.scaleBits}-bit scale and a ${s.awqGroup.zeroBits}-bit zero point shared by each group of ${s.awqGroup.group} weights, the layout of the AWQ file by our arithmetic from its saved headers) but still does the math at the BF16 rate. Below its turn a format is limited by reading, so the smaller file wins.</p>`,
      `<p>Past ${fmtN(crW4.b)}, W4A16 is limited by BF16 math, which fades its lead; FP8 W8A8 is limited by reading half the BF16 bytes. The two ceilings cross where BF16 math time equals FP8 read time: ${fmtN(s.overtake.b)} (same formula, FP8 bytes at the BF16 rate). In this layers-only model that is the one flip: W4A16 ahead below it, FP8 W8A8 ahead above it. ${fmtN(crW4.b)} is only where W4A16 stops being limited by reading. Above ${fmtN(crBf.b)} FP8 keeps its ${times(s.ceil.fp8, 0)} while W4A16 has no byte advantage left.</p>`,
      `<p>That flip leaves out the cache reads. Count them at context ${s.ctx}, as in the batch floors above, and the step stays limited by reading at every batch the pool allows, even if we give every file the BF16 math rate. The AWQ file then has the lower floor at every batch: at ${fmtInt(last.R)} requests ${fmtMs(last.awq.s)} against ${fmtMs(last.fp8.s)} for the FP8 file. So our floor does not show FP8 ahead at heavy load. The docs' FP8 pick may rest on effects our floor leaves out. Our reading: the crossing could return with a short context or a small cache; we did not compute where. Only a measurement can settle it.</p>`,
      `<p>On top of this, dequantizing adds work. The Hugging Face quantization concept guide: "${q('hfDequant')}" It also says: "${q('hfOutweigh')}" The AWQ paper counts the step: "${q('awqDeq')}" Our reading: real W4A16 may turn earlier than our ceiling says, because our table ignores the dequantizing work.</p>`,
      `<p>On Blackwell the docs recommend "${q('blackwell')}", and one paper cautions: "${q('mrFp4')}". Ours is not a Blackwell card.</p>`,
    ],
    callout: { kind: 'tip', text: 'Light load: four-bit weights. For heavy load the docs name FP8 W8A8 on Hopper, but our floor with the cache counted does not show it ahead. Measure.' },
    changes: [['+', `layers-only flip near ${fmtN(s.overtake.b)} tokens per step`], ['~', 'with the cache counted, the AWQ floor stays lower']],
    metrics: chips('load and GPU', 'W4A16 or FP8 W8A8', `layers flip near ${fmtN(s.overtake.b)}`),
    scene: () => tableCard('Layers only: where the math limits (derived)', [['format', 14, 'start'], ['bits', 176, 'end'], ['peak TF', 296, 'end'], ['turns at', 406, 'end']],
      [...s.cross, s.overtake].map((c) => [c.name, c.bits.toFixed(2), tf(c.tf), fmtN(c.b)]), 'the batch where math limits', 2),
  },
  {
    short: 'Which GPU', chapter: 'concept', title: 'Which formats run on which GPU',
    body: [
      `<p>A good format on paper is no use if your engine will not run it on your card. vLLM ${VERSION} lists, in its quantization docs, which format runs on which GPU generation. Our H100 is the Hopper column. The page defines its yes: a mark "${q('hwYes')}" So yes means the format runs. It does not mean the format is faster.</p>`,
      `<p>The rows we care about, copied from that page (the table below). On Hopper, every row runs except ${HW.rows.filter((r) => !r.cells[HW.gens.length - 1]).map((r) => r.name).join(' and ')}. That row is the only one with no NVIDIA column marked; the page marks it for the Arm CPU only. By the page, FP8 W8A8 is the narrowest NVIDIA row: ${HW.gens.filter((g, i) => hwRow('FP8 W8A8').cells[i]).join(' and ')}. The AMD GPU column also marks it.</p>`,
      `<p>Ampere is where the cost shows. The FP8 page says: "${q('hwFp8Cc')}" and "${q('hwFp8Old')}" It adds that "${q('hwNoFp8')}" land on weight-only Marlin kernels. Our reading: on an Ampere card an FP8 file saves memory but the math still runs in sixteen bits, which is the room-is-not-speed point from earlier in this lesson. This is our inference from the docs, not a timing.</p>`,
      `<p>Two limits on this table. It has no Blackwell column and no NVFP4 or MXFP4 row, so it says nothing about those formats; for them we only have the LLM Compressor picks quoted earlier. The Marlin row has a note on Turing: "${q('hwTuring')}" And the page itself warns: "${q('hwChange')}" So look up your own version. We ran nothing on these GPUs; the table is the docs' claim, copied.</p>`,
    ],
    callout: { kind: 'tip', text: 'Look up your GPU generation in the docs for your vLLM version before you shortlist a file. Yes means it runs, not that it is faster.' },
    changes: [['+', `a version-stamped table: ${VERSION}`], ['~', 'FP8 W8A8 needs Ada or Hopper (AMD GPU too)']],
    metrics: chips('your GPU generation', 'one the docs list', 'runs, not speed'),
    scene: () => tableCard(`vLLM ${VERSION}: runs on (docs table)`, [['format', 14, 'start'], ...HW.gens.map((g, i) => [g, [170, 228, 290, 342, 402][i], 'end'])],
      HW.rows.map((r) => [r.name, ...r.cells.map((c, i) => (c ? (r.turingStar && i === 1 ? 'yes*' : 'yes') : 'no'))]), 'copied from the docs page, not measured', HW.rows.length - 1),
  },
  {
    short: 'Four bits', chapter: 'concept', title: 'What four bits cost on Qwen3-8B',
    body: [
      `<p>The one paper in our set that tests Qwen3-8B itself is Quantization Hurts Reasoning? (five reasoning tasks, vLLM as the engine, ${HR.seeds} seeds, answers up to ${fmtInt(HR.maxTokens)} tokens). Average score: BF16 ${HR.bf16.avg}. AWQ at four bits ${HR.awq4.avg} (${pts(HR.awq4.drop)}). GPTQ at four bits ${HR.gptq4.avg} (${pts(HR.gptq4.drop)}). At three bits ${HR.awq3.avg} and ${HR.gptq3.avg} (${pts(HR.awq3.drop)} and ${pts(HR.gptq3.drop)}). Eight-bit weights and activations (SmoothQuant) ${HR.sq8.avg}. The paper's method section speaks of quantizing "${q('hrInt')}", so our reading is that this row is not an FP8 measurement.</p>`,
      `<p>As <b>recovery</b> (${CMD.recovery}; our arithmetic): AWQ ${pct(s.hr.rec.awq4)}, GPTQ ${pct(s.hr.rec.gptq4)}, AWQ at three bits ${pct(s.hr.rec.awq3)}.</p>`,
      `<p>Is that lossless? The paper's abstract says "${q('hrAbstract')}", and its section on bit-width says "${q('hrNearly')}" The paper also colours a drop of ${HR.bands.lossless} percent or less "lossless" and ${HR.bands.lossless} to ${HR.bands.fair} percent "fair". Our reading of that colour rule: Qwen3-8B at four bits, ${pts(HR.awq4.drop)} and ${pts(HR.gptq4.drop)} points, is fair. Read as a share of the BF16 score the drops are ${pct(s.hr.relDrop.awq4)} and ${pct(s.hr.relDrop.gptq4)}, also inside the fair band. The paper's own words on this model: "${q('hr4bit')}" For eight-bit weights and activations: "${q('hr8bit')}" Whether four bits counts as lossless for you depends on your limit.</p>`,
      `<p>No source here measures Qwen3-8B in FP8. On ${GBMODELS}, the same outside study says "${q('gbLossless')}" across its benchmarks. That makes FP8 the likely safe step up, not a measured one for this model.</p>`,
      `<p>The loss is not even. AWQ minus BF16, in points: ${HR.tasks[0]} ${pts(s.hr.delta.awq4[0])}, ${HR.tasks[4]} ${pts(s.hr.delta.awq4[4])}, ${HR.tasks[3]} ${pts(s.hr.delta.awq4[3])}, ${HR.tasks[2]} ${pts(s.hr.delta.awq4[2])}, ${HR.tasks[1]} ${pts(s.hr.delta.awq4[1])}. GPTQ: ${HR.tasks[4]} ${pts(s.hr.delta.gptq4[4])}, ${HR.tasks[0]} ${pts(s.hr.delta.gptq4[0])}. The paper finds harder tasks lose up to four times as much as easy ones. ${HR.tasks[0]} has only ${HR.aime} problems and the BF16 cell moves by plus or minus ${HR.bf16.aimeSd} across seeds, so a gap of that size is near the noise (our reading).</p>`,
    ],
    callout: { kind: 'warn', text: `At four bits Qwen3-8B loses about ${f1(-HR.awq4.drop)} to ${f1(-HR.gptq4.drop)} points of average score: fair on the paper's colour bands (our reading), and mostly on the hard tasks.` },
    changes: [['-', `${pts(HR.awq4.drop)} points (AWQ, four bits)`], ['-', `${pts(HR.gptq4.drop)} points (GPTQ, four bits)`]],
    metrics: chips('quality', 'four-bit weights', `${pct(s.hr.rec.awq4)} recovery`),
    scene: () => tableCard('Qwen3-8B, four bits minus BF16, points', [['task', 14, 'start'], ['AWQ', 270, 'end'], ['GPTQ', 406, 'end']], [
      ...HR.tasks.map((t, i) => [t, pts(s.hr.delta.awq4[i]), pts(s.hr.delta.gptq4[i])]),
      ['average', pts(HR.awq4.drop), pts(HR.gptq4.drop)],
    ], 'measured in the paper', HR.tasks.length),
  },
  {
    short: 'Ties, one reversal', chapter: 'concept', title: 'AWQ against GPTQ: ties and one reversal',
    body: [
      `<p>Which four-bit method is better, AWQ or GPTQ? Three sources, no single order. The AWQ paper, written by AWQ's own authors (Llama-2-70B, WikiText-2 perplexity, lower is better): FP16 ${AWQP.ppl.fp16}, GPTQ ${AWQP.ppl.gptq}, AWQ ${AWQP.ppl.awq}. A gap of ${f2(s.tri.ppl.gap)}, a tie. On GSM8K the same paper has AWQ ${f2(AWQP.gsm.awq)}, GPTQ ${f2(AWQP.gsm.gptq)}, FP16 ${f2(AWQP.gsm.fp16)}: both close to FP16, so our reading is that it does not rank them either.</p>`,
      `<p>Give Me BF16 (${GBMODELS}; here Llama-3.1-8B-Instruct): on academic tests AWQ leads by ${f2(s.tri.academic.gap)} points (${GB1.academic.awq} against ${GB1.academic.gptq}). On real-world tasks such as chat and code, GPTQ leads by ${f1(s.tri.real.gap)}: BF16 ${GB1.real.bf16}, GPTQ ${GB1.real.gptq}, AWQ ${GB1.real.awq}. Their words: "${q('gbReal')}" This is the one real reversal of the three.</p>`,
      `<p>Quantization Hurts Reasoning? (Qwen3-8B): AWQ ${HR.awq4.avg} against GPTQ ${HR.gptq4.avg}. AWQ leads by ${f1(s.tri.hurts.gap)}, no larger than the spreads across the seeds (plus or minus ${HR.awq4.sd} and ${HR.gptq4.sd}), so our reading is that this data cannot rank them. The paper's ${EXPR.hrSection} conclusion, drawn from its distilled Qwen models, not from Qwen3-8B: "${q('hrAwqPref')}"</p>`,
      `<p>Our reading, across three studies on three models: perplexity cannot rank AWQ against GPTQ, and the order changes with the model, the task and the measure. The AWQ paper reasons that "${q('awqPerplexity')}". Dettmers and Zettlemoyer found, on older model families (zero-shot tests, none of them Qwen): "${q('kbCorr')}" Our reading: perplexity can track accuracy across many models and still fail to rank two close methods. Use it as a cheap first check, never as the decision. That is the reason to test on your own tasks.</p>`,
    ],
    callout: { kind: 'insight', text: 'In our reading perplexity cannot rank AWQ against GPTQ: a first check, never the decision.' },
    changes: [['~', 'AWQ against GPTQ: ties, and one reversal']],
    metrics: chips('quality', 'AWQ or GPTQ', 'no fixed order'),
    scene: () => tableCard('Who is ahead at four bits (papers)', [['source', 14, 'start'], ['ahead', 316, 'end'], ['by', 406, 'end']], [
      ['AWQ paper, perplexity', 'AWQ', f2(s.tri.ppl.gap)],
      ['Give Me BF16, tests', 'AWQ', f2(s.tri.academic.gap)],
      ['Give Me BF16, real tasks', 'GPTQ', f2(s.tri.real.gap)],
      ['Hurts Reasoning, Qwen3-8B', 'AWQ', f2(s.tri.hurts.gap)],
    ], 'no fixed order'),
  },
  {
    short: 'Size and task', chapter: 'concept', title: 'Smaller models and harder tasks lose more',
    body: [
      `<p>When a model does not fit, the question changes: squeeze a big model, or run a small one at full width? Dettmers and Zettlemoyer, on older model families (zero-shot tests, not reasoning, none of them Qwen): "${q('kbRuns')}". Their finding: "${q('kb4bit')}" Their own example: "${q('kbExample')}"</p>`,
      `<p>The AWQ paper's Llama-2 numbers point the same way. GSM8K: the ${AWQP.big}B model at four bits (AWQ) ${f2(AWQP.gsm.awq)}, the ${AWQP.small}B model at sixteen bits ${f2(AWQP.gsm13.fp16)}. The files are about ${s.tri.bits70} GB and ${s.tri.bits13} GB (our arithmetic: parameters times bits divided by eight), so the bits are not equal, but the big squeezed model is far ahead. That is the case where fit binds. For Qwen3-8B on ${s.cardGB} GB it does not.</p>`,
      `<p>The other direction: smaller models lose more. Give Me BF16 (its DeepSeek-R1-Distill Qwen models, on reasoning tasks): W4A16 recovers ${GB4.mid.w4} percent at ${GB4.mid.name} and ${GB4.small.w4} percent at ${GB4.small.name} (AIME 2024: ${GB4.small.aime[0]} down to ${GB4.small.aime[1]} at the small size). The paper: "${q('gbSmall')}" Qwen3-8B sits near the larger of those two sizes, and its ${pct(s.hr.rec.awq4)} fits that side (our reading: different model, different tasks).</p>`,
      `<p>One question no source here answers for Qwen3: whether the damage grows with the number of tokens a model was trained on. A paper on it (abstract only): "${q('kumar')}" Lesson 7.14 takes it up. Qwen3's own training-token count is not in our sources, so we make no claim.</p>`,
    ],
    callout: { kind: 'tip', text: 'Bigger models squeeze better and smaller ones worse; at this size, test.' },
    changes: [['~', `recovery ${GB4.mid.w4} at ${GB4.mid.name}, ${GB4.small.w4} at ${GB4.small.name}`]],
    metrics: chips('quality', 'four-bit weights', `${GB4.small.w4}% at ${GB4.small.name}`),
    scene: () => barsCard('Give Me BF16: recovery against BF16, percent', [
      { label: `W4A16 ${GB4.mid.size}B`, v: GB4.mid.w4, text: String(GB4.mid.w4), color: COL.mixed },
      { label: `W4A16 ${GB4.small.size}B`, v: GB4.small.w4, text: String(GB4.small.w4), color: COL.changed },
      { label: `W8A8-FP ${GB4.mid.size}B`, v: GB4.mid.fp, text: String(GB4.mid.fp), color: COL.hit },
      { label: `W8A8-FP ${GB4.small.size}B`, v: GB4.small.fp, text: String(GB4.small.fp), color: COL.hit },
    ], 'small models lose more'),
  },
  {
    short: 'The test', chapter: 'concept', title: 'Test on your traffic: same prompts, same engine',
    body: [
      `<p>No source measures Qwen3-8B in FP8, AWQ or GPTQ on an H100 through vLLM. So the decision needs a test, and the test starts by writing the limit as recovery: ${FORMULA.recovery}, on the same task. Give Me BF16 reports it for ${GBMODELS}: "${q('gbRecover')}" Averages on its ${EXPR.gbV1}: eight-bit ${GB2.w8} percent, W4A16 ${GB2.w4} percent; the worst task, TruthfulQA at the smallest size, ${GB2.worst} percent. The same paper is less rosy elsewhere: its real-world average for the AWQ file is ${GB1.real.awq} against ${GB1.real.bf16} for BF16, which is ${pct(s.tri.realRec.awq)} (our arithmetic), and its W4A16 recoveries on reasoning models run from ${GB4.small.w4} at ${GB4.small.name} to ${GB4.top.w4} at ${GB4.top.name}. Qwen3-8B on reasoning: ${pct(s.hr.rec.awq4)}.</p>`,
      `<p>Pick the cut-off before you look. The reasoning paper's bands are one convention to borrow: lossless is a drop of ${HR.bands.lossless} percent or less, fair ${HR.bands.lossless} to ${HR.bands.fair}, risky ${HR.bands.fair} or more (its table caption: "${q('hrBands')}"). It is a convention, not a standard.</p>`,
      `<p><b>Paired replay.</b> Send the same prompts through the BF16 model and the quantized one with the same sampling settings, and compare prompt by prompt. Only the prompts where they disagree tell you about the difference, which is why the next steps count them.</p>`,
      `<p><b>Same engine.</b> Run it in the engine you will serve with. The reasoning paper's setup line reads "${q('hrVllm')}", and the vLLM FP8 page tests with ${raw(CMD.lmEval)}. The kernel that runs sets the numbers. For FP8 the docs say: "${q('kernelLog')}" That startup log line is documented for FP8 only; the AWQ page we saved shows none. For AWQ we have vLLM's code: Marlin (a weight-only kernel, as above) is used only when ${raw(say('batchEnv'))}, with the comment ${raw(say('marlinBatch'))}. Batch invariant means the same answer whatever batch a request runs in. So our reading is that with ${raw(CMD.batchInv)} set, vLLM picks another kernel for AWQ. Record that setting, and the kernel line for FP8.</p>`,
    ],
    callout: { kind: 'tip', text: 'Same prompts, same sampling, same engine and version. Change only the precision.' },
    changes: [['+', 'recovery against BF16, on your prompts']],
    metrics: chips('quality', 'paired replay', 'recovery on your tasks'),
    scene: () => textCard('The replay', [
      'the same prompts through both models',
      'the same sampling and the same engine',
      'compare prompt by prompt',
      'score = quantized divided by BF16',
    ], 'change only the precision'),
  },
  {
    short: 'Record', chapter: 'concept', title: 'What to record, and one trap',
    body: [
      `<p>Record, for each run: the task score (not only perplexity), the length of each answer, latency percentiles and throughput at your real concurrency, memory, the kernel line from the log (documented for FP8), and the ${raw(CMD.batchInv)} setting.</p>`,
      `<p>Answer length is a cheap alarm. In the reasoning paper (its DeepSeek-R1-Distill models, not Qwen3-8B), four-bit weights, eight-bit weights, activations and cache, and a four-bit cache all kept answer lengths close to BF16: "${q('hrLenSame')}" With more aggressive settings, three-bit weights and four-bit weights with four-bit activations, answers grew, most in its smallest model: "${q('hrLenLong')}" A longer answer from the quantized model is a symptom; read those prompts first.</p>`,
      `<p>Test at the length you serve, and more than once. That paper allows answers up to ${fmtInt(HR.maxTokens)} tokens: "${q('hrSeeds')}" Even so, its BF16 ${HR.tasks[0]} score moves by plus or minus ${HR.bf16.aimeSd}.</p>`,
      `<p><b>The BOS trap.</b> BOS is the "beginning of sequence" token that some models expect at the start of a prompt. Qwen3-8B's tokenizer lists ${raw('bos_token')} as null in the saved Hub listing, so it has none to forget. vLLM's FP8 page warns in general: "${q('bosNote')}" and "${q('bosLm')}" For a model that uses one, a test that leaves it out can show a quantization loss that is really a prompt-format error (our reading): add ${raw(CMD.bos)}. For Qwen3 our reading is that the check is that both runs use the same chat template and send the same first tokens. Look at the first tokens of the prompt you send.</p>`,
    ],
    callout: { kind: 'warn', text: 'A prompt mismatch can look like a quantization loss. Check the first tokens of both runs before you blame the format.' },
    changes: [['+', 'answer length as an alarm'], ['+', 'same first tokens in both runs']],
    metrics: chips('quality', 'a longer record', 'fewer false alarms'),
    scene: () => tableCard('Record on every run', [['what', 14, 'start'], ['why', 406, 'end']], [
      ['task score', 'not only perplexity'],
      ['answer length', 'longer is a symptom'],
      ['latency, throughput', 'at your concurrency'],
      ['kernel line', 'it sets the numbers'],
      ['first tokens', 'same in both runs'],
    ], 'record more than accuracy'),
  },
  {
    short: 'How many', chapter: 'concept', title: 'How many prompts you need',
    body: [
      `<p>Accuracy on a test set is a noisy number. The vLLM FP8 page prints its own example: GSM8K on ${DOCS.n} samples gives ${DOCS.acc} with a standard error of ${DOCS.se} (the row: "${q('docsRow')}"). Our check, ${CMD.noise}, gives ${f4(s.stat.se)}, or ${f1(s.stat.sePts)} points. An interval of ${STAT.z} standard errors is plus or minus ${f1(s.stat.two)} points. That is the interval on one model's score. The gap between two models has its own interval: wider if they run on different prompts, narrower if they run on the same prompts (our reading). The paired demo below, at the same size, gives intervals of roughly plus or minus three points. Either way a one-point change cannot be seen at that size.</p>`,
      `<p>Pairing helps. Let d be the share of prompts where the two models differ in right or wrong. Our textbook arithmetic (no saved source states it): ${FORMULA.need}, with a margin of ${STAT.margin} for a ${STAT.level} percent interval of plus or minus ${f1(s.stat.marginPts)} point on the difference. d ${f2(STAT.d[0])}: ${fmtInt(s.stat.n[0].n)} prompts. d ${f2(STAT.d[1])}: ${fmtInt(s.stat.n[1].n)}. d ${f2(STAT.d[2])}: ${fmtInt(s.stat.n[2].n)}. d ${f2(STAT.d[3])}: ${fmtInt(s.stat.n[3].n)}. Two separate samples at accuracy ${STAT.p} need ${fmtInt(s.stat.unpaired)} per model. At d ${f2(STAT.dMid)}, a margin of plus or minus ${s.stat.widePts} points needs ${fmtInt(s.stat.wide)}. The margin is the half-width of the interval, not the power to see a loss. You only learn d by running both models, so start with a pilot of a few hundred prompts, and run BF16 against itself too: with sampling on, two runs of the same model already differ on some prompts, so d is not all quantization (our reasoning).</p>`,
      `<p>A seeded demo (made-up prompts, Park-Miller random numbers; the Python cell runs it). The quantized model is truly ${f1(-s.stat.trueDiff)} point worse, and the models differ on ${pct(s.stat.dDemo, 0)} of prompts. Three runs on ${DEMO.small} prompts: ${s.stat.runs[0].map(runLine).join('; ')}. Runs whose interval excludes zero: ${s.stat.seen[0]} of ${DEMO.seeds.length}.</p>`,
      `<p>The same demo on ${fmtInt(s.stat.nDemo)} prompts, the number the arithmetic gives for this d: ${s.stat.runs[1].map(runLine).join('; ')}. Runs that exclude zero: ${s.stat.seen[1]} of ${DEMO.seeds.length}, and each interval is about plus or minus ${f1(s.stat.runs[1][0].half)}. One run tells you little; that is why the paper repeats with seeds and why a margin should come with every number. The ${s.stat.seen[1]} of ${DEMO.seeds.length} is one seeded demo, not a rate.</p>`,
      `<p>Sizing for a margin is not sizing for detection. When the true loss equals the margin, the interval reaches zero about half the time, so a true one-point loss shows at that size only about half the time (our arithmetic). To see a loss reliably, size for a margin well below it: for plus or minus ${f1(s.stat.smallPts)} point at the same d, ${fmtInt(s.stat.nSmall)} prompts.</p>`,
    ],
    callout: { kind: 'warn', text: 'A test on a few hundred prompts cannot see a one-point change. Count the prompts where the models differ, and size for a margin below the loss you care about.' },
    changes: [['+', `${fmtInt(s.stat.n[1].n)} to ${fmtInt(s.stat.n[2].n)} prompts for a one-point margin`]],
    metrics: chips('quality', 'a bigger replay', `${fmtInt(s.stat.n[1].n)} prompts, d ${f2(STAT.d[1])}`),
    scene: () => tableCard('Prompts for a one-point margin (derived)', [['models differ on', 14, 'start'], ['prompts', 406, 'end']], [
      ...s.stat.n.map((x) => [f2(x.d), fmtInt(x.n)]),
      ['unpaired, each model', fmtInt(s.stat.unpaired)],
    ], 'count the disagreements', 1),
  },
  {
    short: 'Calibration', chapter: 'concept', title: 'Calibrate on your traffic, keep a slice back',
    body: [
      `<p>Some formats need <b>calibration data</b>: text the algorithm runs through the model to choose its scales (GPTQ and AWQ, lessons 5.31 and 5.32). Not all do. Of its dynamic FP8 recipe ${raw(CMD.fp8Dyn)}, the vLLM FP8 page says: "${q('noCal')}"</p>`,
      `<p>Where there is calibration, the text you pick matters, and by method. The AWQ paper: "${q('awqCalib')}" Earlier work found the choice of text does not matter much. The reasoning paper, on reasoning models: "${q('hrCalibNot')}" Its table was run on DeepSeek-R1-Distill-Qwen-1.5B, not on Qwen3-8B ("${q('hrCalibModel')}"). Its finding: "${q('hrCalib')}" So in that paper GPTQ was the sensitive method and AWQ much less (our reading). Give Me BF16 found "${q('gbRandom')}"</p>`,
      `<p>So calibrate on one slice of your traffic and test on another. If they overlap, the test measures the calibration, not the model (our reasoning).</p>`,
      `<p>The recipe also decides which parts stay BF16: the FP8 recipe above keeps the output layer. LLM Compressor documents a section called "${q('mixed')}"; we have not tested mixed recipes, so treat them as a later option if the plain file misses your limit.</p>`,
    ],
    callout: { kind: 'tip', text: 'Calibrate on one slice of your traffic and test on a different slice.' },
    changes: [['+', 'two slices: calibrate, then test']],
    metrics: chips('quality', 'calibration text', 'no leak into the test'),
    scene: () => textCard('Two slices of your traffic', [
      'slice A: calibration text (GPTQ, AWQ)',
      'slice B: the test prompts',
      'FP8 dynamic: no calibration text',
      'never test on slice A',
    ], 'keep the slices apart'),
  },
  {
    short: 'Procedure', chapter: 'result', title: 'The procedure, and what stays unmeasured',
    body: [
      `<p><b>First</b>, name the limit that binds: cache room, time per token at light load, throughput at heavy load, or quality. <b>Second</b>, list the files that exist for your model and card, read their sizes on the Hub, and check that your engine version loads each one. <b>Third</b>, work out each file's floor and cache room (derived). <b>Fourth</b>, shortlist by GPU generation (the docs' table), by your load level and by the limit from the first step. <b>Fifth</b>, replay your traffic: paired, several seeds, the same engine, the same first tokens, answer lengths recorded. <b>Sixth</b>, choose by the limit you named first, among files whose recovery stays inside your limit: if cache room binds, the smallest file; if time per token at light load, the lowest floor; if throughput at heavy load, the best measured throughput, because our floors cannot rank the files there.</p>`,
      `<p>For Qwen3-8B on this H100, what the sources support. Fit does not bind. At light load the AWQ file has the lowest floor (${fmtMs(F.awq.s)}, ${times(F.awq.x)}). For heavy load the docs recommend "${q('hopper')}" on Hopper, and the outside study found FP8 essentially lossless on ${GBMODELS}. Our floor at ${fmtInt(last.R)} requests does not show it ahead: ${fmtMs(last.awq.s)} for the AWQ file against ${fmtMs(last.fp8.s)} for the FP8 file. Only a measurement can settle that. If your limit is tight, remember that four bits cost ${f1(-HR.awq4.drop)} to ${f1(-HR.gptq4.drop)} points on this model, which is fair in the paper's colour rule (our reading). The MXFP4 community file is in the FP-Quant format that the vLLM ${VERSION} docs say was removed, so check that your engine loads a file before you plan around it.</p>`,
      `<p>What stays unmeasured: Qwen3-8B in FP8; perplexity of its AWQ and GPTQ files; any vLLM ${VERSION} timing of a quantized Qwen3-8B on an H100. That gap is why the last column of the report below is yours to fill. Next: shrinking the cache itself (lesson 5.35).</p>`,
    ],
    callout: { kind: 'tip', text: 'Show the procedure and the test, and say which cells are listed, derived or measured.' },
    changes: [['+', 'a report with a quality column to fill']],
    metrics: chips('your limit', 'chosen by test', 'a measured pick'),
    scene: () => tableCard('Report: size listed, floor and room derived', [['file', 14, 'start'], ['size', 130, 'end'], ['floor', 214, 'end'], ['room', 304, 'end'], ['quality', 406, 'end']], [
      ['BF16', gb2(F.bf16.bytes), fmtMs(F.bf16.s), f1(cap[0].req), 'base'],
      ['FP8', gb2(F.fp8.bytes), fmtMs(F.fp8.s), f1(cap[1].req), 'measure'],
      ['AWQ', gb2(F.awq.bytes), fmtMs(F.awq.s), f1(cap[2].req), 'measure'],
    ], 'quality: you measure', 2),
  },
];

export const lesson = {
  id: 'precision', number: '5.34', track: 'Track 5: Inference engineering', section: 'F. Smaller numbers',
  title: 'Choosing a precision',
  summary: `Which limit binds, what each format buys on Qwen3-8B and an H100, what four bits cost, and how to test the choice on your traffic with vLLM ${VERSION}.`,
  minutes: 18, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '5.35 Quantizing the KV cache', nextHref: '#/5.35/1',
  metrics: [{ key: 'binds', label: 'What binds' }, { key: 'format', label: 'Format' }, { key: 'gain', label: 'Gain' }],
  legend: [],
  goals: [
    { text: 'Why fit is not the first question', step: 1 },
    { text: 'What freed bytes buy: room, not speed', step: 3 },
    { text: 'Light load against heavy load', step: 5 },
    { text: 'Which formats your GPU runs', step: 6 },
    { text: 'What four bits cost on Qwen3-8B', step: 7 },
    { text: 'The test and its size', step: 12 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./precision.py', import.meta.url), 'File sizes and floors for Qwen3-8B, cache room on the card, the batch where the math starts to limit, the size of a paired test, and a seeded demo of three runs. Change the context, the utilisation or the share of prompts where the models differ, and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/precision/math.js'),
  },
};
