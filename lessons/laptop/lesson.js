// Lesson 5.37: a quantized model on a laptop. Every fact comes from ./math.js; no number is typed here
// (tests/check-laptop.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, MAC, FILES, BLOCKS, GGML, M1, README, MLXB, MLXQ, SETUP, KV_TOK, WINDOW, M, CTX,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, fmtMs, fmtGB, gib, times, pct, p1, f1, f2, f3, tps, M1_16,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const F = s.f;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const q = (k) => esc(say(k)).split('`').map((x, i) => (i % 2 ? `<code>${x}</code>` : x)).join('');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (floor, file, result, subs = ['decode floor', 'file in memory', 'what you get']) => ({ floor: metric(floor, subs[0]), file: metric(file, subs[1]), result: metric(result, subs[2]) });
const gbOf = (k) => fmtGB(F[k].bytes);
const row = (k) => `${F[k].name} ${gbOf(k)}`;

const steps = [
  {
    short: 'The move', chapter: 'problem', title: 'Same model, a smaller machine',
    body: [
      `<p>Lessons 5.30 to 5.35 ran Qwen3-8B on an H100: ${s.h100.cardGB} GB of memory, read at ${s.h100.tbs} TB/s. This lesson moves the same model to a ${MAC.name} with an ${MAC.chip} chip. Apple lists "${q('ram16')}" and "${q('bw200')}". <b>Unified memory</b> means one pool of RAM that the CPU and the GPU both use, so the model, macOS and your apps share it.</p>`,
      `<p>Generating text (<b>decode</b>) reads every weight once for every token, so the time per token cannot go below a floor: ${FORMULA.floor}. It is a floor by our model (lesson 5.12): every stored byte, one request, a best case. For the BF16 file on the H100: ${EXPR.h100Floor} = ${fmtMs(s.h100.s, 2)} (the ${fmtMs(s.h100.plain, 2)} of earlier lessons also counts the cache). On this Mac: ${EXPR.macFloor} = ${fmtMs(F.bf16.s)}, ${times(s.bwRatio)} slower, ${tps(F.bf16.tokS)} at best.</p>`,
      `<p>It also does not fit in practice. Units: ${FORMULA.units}, so ${fmtInt(F.bf16.bytes)} bytes is ${fmtGB(F.bf16.bytes)}, or ${gib(F.bf16.gib)}. The file is ${gib(F.bf16.gib)} of ${MAC.ramGB} GiB (we read Apple's GB as GiB; an assumption) and leaves ${gib(F.bf16.left)} for macOS, your apps and the cache. So: which files fit, how fast can they go, and how do you check on your own Mac? We ran no model on a Mac for this lesson. The numbers are arithmetic, or rows other people measured with their setup named beside them.</p>`,
    ],
    callout: { kind: 'insight', text: 'Decode floor = bytes of weights divided by memory bandwidth. A smaller file and faster memory both shorten it.' },
    changes: [['+', 'a laptop as the machine']], metrics: chips(fmtMs(F.bf16.s), gib(F.bf16.gib), 'does not fit', ['floor, our model', 'file size', 'in practice']),
    scene: () => tableCard('Qwen3-8B in BF16, two machines', [['item', 14, 'start'], ['H100', 270, 'end'], [MAC.chip, 406, 'end']], [
      ['memory', `${s.h100.cardGB} GB`, `${MAC.ramGB} GB`],
      ['bandwidth', `${s.h100.tbs} TB/s`, `${MAC.bwGBs} GB/s`],
      ['floor', fmtMs(s.h100.s, 2), fmtMs(F.bf16.s)],
      ['tokens/s, best', f1(s.h100.tokS), f1(F.bf16.tokS)],
    ], 'the floor moves with bandwidth', 2),
  },
  {
    short: 'Real files', chapter: 'concept', title: 'Fewer bytes, a shorter floor',
    body: [
      `<p>Real files, sizes from the Hub's listing (nothing downloaded). For llama.cpp, the official GGUF files from Qwen's own repository ${raw(FILES.q4.repo)}: ${[row('q8'), row('q6'), row('q5'), row('q4')].join(', ')}. For MLX, two community conversions in ${raw('mlx-community')} (not made by Qwen; their quality was not checked): ${row('mlx8')} and ${row('mlx4')}.</p>`,
      `<p>The floor of each, ${EXPR.q4Floor} for the Q4_K_M file = ${fmtMs(F.q4.s)}: ${['bf16', 'q8', 'q6', 'q5', 'q4', 'mlx4'].map((k) => `${F[k].name} ${fmtMs(F[k].s)} (${tps(F[k].tokS)})`).join('; ')}. These count the weights only, for one request; lesson 5.35's cache comes back later in this lesson.</p>`,
      `<p>The two four-bit files differ: the MLX file is ${f2(s.gap.gb)} GB smaller than the Q4_K_M file. The next two steps show why a "four-bit" file is not four bits per weight.</p>`,
    ],
    callout: { kind: 'tip', text: `Rule of thumb: ${FORMULA.floor}.` },
    changes: [['+', 'floor from a real file size']], metrics: chips(fmtMs(F.q4.s), gib(F.q4.gib), tps(F.q4.tokS), ['floor, our model', 'file size', 'best case, our model']),
    scene: () => barsCard('Decode floor, one request', [
      { label: F.bf16.name, v: F.bf16.s, text: fmtMs(F.bf16.s), color: COL.changed },
      { label: F.q8.name, v: F.q8.s, text: fmtMs(F.q8.s), color: COL.mixed },
      { label: F.q4.name, v: F.q4.s, text: fmtMs(F.q4.s), color: COL.hit },
      { label: F.mlx4.name, v: F.mlx4.s, text: fmtMs(F.mlx4.s), color: COL.hit },
    ], 'fewer bytes, less time'),
  },
  {
    short: 'Block cost', chapter: 'concept', title: 'What a bit costs: a scale per block',
    body: [
      `<p>Lesson 5.30: a quantized weight is a small whole number plus a scale that turns it back into a size. One scale serves a <b>block</b> of weights. llama.cpp's Q4_0 block has ${GGML.QK4_0} weights; in the source: ${code('a_q4_0')} with ${code('qk40')} and a half-precision number ${code('half')} (two bytes). So ${EXPR.q4Block} = ${f2(BLOCKS[0].bits)} bits per weight: four for the number, ${EXPR.scale} = ${f2(s.scaleBits)} for the scale.</p>`,
      `<p>Q8_0 is the same idea with eight-bit numbers: ${code('a_q8_0')}, ${BLOCKS[1].bytes} bytes for ${BLOCKS[1].n} weights = ${f2(BLOCKS[1].bits)} bits. The K types use blocks of ${GGML.QK_K} weights with small scales inside (${code('qk')}, ${code('kScale')}): Q4_K is ${BLOCKS[2].bytes} bytes for a block = ${f2(BLOCKS[2].bits)} bits, which the source comment confirms: "${q('q4kBits')}". Q5_K is ${BLOCKS[3].bytes} bytes = ${f2(BLOCKS[3].bits)} bits and Q6_K is ${BLOCKS[4].bytes} bytes = ${f2(BLOCKS[4].bits)} bits.</p>`,
      `<p>How to read the names (our reading; no saved page spells it out): the number is the main bit width, and K marks the types with blocks of ${GGML.QK_K} weights. A suffix such as _M is not defined in any page we saved, so we do not define it. The files priced in the last step (Q4_K_M, Q5_K_M, Q6_K) use the K types. Q4_0 and Q8_0 are the older, simpler types: they show the idea here, and the measured row in a later step uses them.</p>`,
      `<p>Formula: ${FORMULA.bits}. It is the same arithmetic as the group scale of lesson 5.30; here the block sizes come from the real struct definitions.</p>`,
    ],
    callout: { kind: 'insight', text: 'A four-bit type costs more than four bits, because every block carries its scale.' },
    changes: [['+', 'bits per weight from block bytes']], metrics: chips('—', `${f2(BLOCKS[0].bits)} bits, Q4_0`, 'scale cost counted', ['not used here', 'bits per weight', 'what is counted']),
    scene: () => tableCard('Block layouts in ggml-common.h', [['type', 14, 'start'], ['bytes', 150, 'end'], ['weights', 250, 'end'], ['bits each', 406, 'end']],
      BLOCKS.map((b) => [b.name, String(b.bytes), String(b.n), f2(b.bits)]), 'count the bytes yourself', 2),
  },
  {
    short: 'A mix', chapter: 'concept', title: 'A Q4_K_M file is a mix, not a block',
    body: [
      `<p>A file named Q4_K_M is not made of Q4_K blocks only. The quantize tool has a switch for that: "${q('pure')}". So a default file mixes types (our reading: some tensors stay at a higher type), and its whole-file figure sits above the block figure. The quantize README measures Llama-3.1-8B (hardware not stated). Its columns: ${q('rdCols')}. Three rows: ${q('rdQ4')}; ${q('rdQ6')}; ${q('rdQ8')}.</p>`,
      `<p>The real Qwen3-8B Q4_K_M file: ${EXPR.q4Bits} = ${f3(F.q4.bpw)} bits per weight, about ${f2(s.mixExtra)} above the pure Q4_K block (our reading: the type mix, plus a little for the tokenizer and metadata the file also holds). The Q8_0 file is ${f3(F.q8.bpw)}, near its block figure of ${f2(BLOCKS[1].bits)}.</p>`,
      `<p>MLX quantizes differently. Its default mode is <b>affine</b>: each group of weights stores a <b>scale</b> and a <b>bias</b> (our gloss: a stored number is turned back into a size as number × scale + bias). The library's table of defaults (${code('mlxDefaults')}) says ${MLXQ.group} weights per group and ${MLXQ.bits4} bits. We assume the scale and the bias take ${MLXQ.bf16Bits} bits each, because the model is a ${MLXQ.bf16Bits}-bit model (an assumption). Then a group costs ${MLXQ.bits4} + ${MLXQ.scaleBiasBits} ÷ ${MLXQ.group} = ${f2(s.mlxAffine.bits4)} bits per weight. The real four-bit file is ${f3(F.mlx4.bpw)}. Our reading: so nearly every tensor is in the format, the embedding and output matrices (${p1(s.e.share)} of the parameters) included. Had they stayed BF16 the average would be ${MLXQ.bf16Bits} × ${p1(s.e.share)} + ${f2(s.mlxAffine.bits4)} × ${p1(s.e.rest)} = ${f2(s.e.ifBf16)} bits.</p>`,
    ],
    callout: { kind: 'warn', text: `Do not size a Q4_K_M file at a flat ${f1(BLOCKS[2].bits)} bits; the real Qwen3-8B file is ${f3(F.q4.bpw)}.` },
    changes: [['~', 'file bits differ from block bits']], metrics: chips('—', `${f3(F.q4.bpw)} bits, Q4_K_M`, `${f3(F.mlx4.bpw)} bits, MLX`, ['not used here', 'real file', 'real file']),
    scene: () => barsCard('Bits per weight', [
      { label: 'Q4_K block', v: BLOCKS[2].bits, text: f2(BLOCKS[2].bits), color: COL.own },
      { label: 'MLX 4-bit', v: F.mlx4.bpw, text: f3(F.mlx4.bpw), color: COL.hit },
      { label: 'Q4_K_M file', v: F.q4.bpw, text: f3(F.q4.bpw), color: COL.mixed },
      { label: 'Q8_0 file', v: F.q8.bpw, text: f3(F.q8.bpw), color: COL.changed },
    ], 'a file is a mix'),
  },
  {
    short: 'GGUF', chapter: 'concept', title: 'GGUF is the file, not the method',
    body: [
      `<p>GGUF is the file format llama.cpp reads. The specification lists its goals; one is "${q('ggufFull')}". The tokenizer (the part that cuts text into the pieces the model reads) travels inside (the transformers docs): "${q('hfTok')}"</p>`,
      `<p>The layout, in order:</p><ul><li>a header, with counts;</li><li>the metadata, pairs of a name and a value: ${code('ggufKv')};</li><li>a description of every <b>tensor</b> (one named block of numbers, such as one weight matrix): ${code('ggufInfo')};</li><li>the tensor data, ${code('ggufData')}, padded to an alignment (a fixed boundary) so the file can be <b>mapped</b>: with mmap the file is used as if it were already in memory, with no copy step (the spec: "${q('ggufMmap')}").</li></ul>`,
      `<p>The quantization is not in the format. Each tensor's description names its own type, and one field only records the majority: "${q('ggufType')}" So the same format holds a BF16 file, a Q8_0 file or a Q4_K_M file.</p>`,
      `<p>Making one takes two steps (the README: "${q('twoSteps')}" convert, then quantize). Calibration is optional: the tool accepts an importance matrix, and on accuracy loss the README says: "${q('imatrix')}" The README also says: "${q('loaded')}" Our reading: quantizing Qwen3-8B yourself would have to load its BF16 GGUF (${fmtGB(s.gg.bytes)} listed, ${gib(s.gg.gib)}), which leaves ${gib(s.gg.left)} of ${MAC.ramGB} GiB for macOS. Download Qwen's file; practise by hand on the small Qwen3 model (${fmtGB(s.small.bytes)}).</p>`,
    ],
    callout: { kind: 'insight', text: 'GGUF is a container: metadata, tokenizer and tensors, each tensor with its own type.' },
    changes: [['+', 'one file with tokenizer and types']], metrics: chips('—', 'one file', 'any type inside', ['not used here', 'format', 'inside']),
    scene: () => textCard('Inside a GGUF file', [
      'header: magic, version, counts',
      'metadata: key-value pairs, tokenizer',
      'tensor infos: name, shape, type',
      'tensor data: aligned, can be mapped',
    ], 'one file, any type'),
  },
  {
    short: 'MLX', chapter: 'concept', title: 'MLX: Apple\'s own route',
    body: [
      `<p>The MLX README: "${q('mlxDesc')}". Its unified-memory note: "${q('mlxUnified')}" The Hugging Face transformers page says the same of the Mac: "${q('hfUnified')}" That means no copying between CPU memory and GPU memory, and no second pool: the model competes with macOS for the same ${MAC.ramGB} GB.</p>`,
      `<p>The package for language models is mlx-lm: "${q('mlmDesc')}" It quantizes with ${code('mlmConvert')} into its own files (the Hub's MLX files are safetensors, not GGUF; safetensors is a file format that stores weights as plain arrays of numbers, our gloss). So there are two routes on a Mac: llama.cpp reads GGUF and runs on the GPU through <b>Metal</b> (Apple's GPU interface; the build guide: "${q('metal')}"); mlx-lm reads MLX files.</p>`,
      `<p>The Hugging Face transformers library can also read GGUF, but its page says: "${q('hfLegacy')}" (To dequantize is to expand back to full-size numbers.) Qwen3 is not one of the two architectures that page names, so (our reading; the page names no type for this loader) a GGUF would be expanded to a dense model at load, as large as the BF16 file, and would not fit here. Use llama.cpp or mlx-lm.</p>`,
    ],
    callout: { kind: 'tip', text: 'Two routes: llama.cpp with a GGUF file, mlx-lm with an MLX file. Run one at a time.' },
    changes: [['+', 'unified memory and two engines']], metrics: chips('—', `${MAC.ramGB} GB shared`, 'two routes', ['not used here', 'memory', 'engines']),
    scene: () => textCard('Two routes on one Mac', [
      'llama.cpp: a GGUF file, Metal GPU',
      'mlx-lm: an MLX file, unified memory',
      'both share one pool of memory',
      'one heavy model at a time',
    ], 'one memory, two engines'),
  },
  {
    short: 'One row', chapter: 'concept', title: `One measured row: an ${MAC.chip} in ${SETUP.year}`,
    body: [
      `<p>The one measured row for this chip is in the llama.cpp discussion on Apple Silicon. Setup: ${M1.model} (${M1.paramsB} billion parameters, a different model from ours), llama-bench with the post's rule: "${q('ppTg')}", GPU on, ${MAC.chip} with ${M1.gpu} GPU cores, ${SETUP.build}. The post kept that old build "${q('evenBuild')}" and says "${q('newerBuilds')}". The row: ${code('rowM1Pro')} (columns: ${code('hdr')}).</p>`,
      `<p>This row is the ${M1.gpu}-core GPU model of the ${MAC.chip}; check your own Mac's core count. The same post has a ${M1_16.gpu}-core row, a little higher for Q4_0 (${M1_16.tg} tokens/s against ${M1.rows[2].tg}): ${code('rowM1Pro16')}. The shares below are for the ${M1.gpu}-core row.</p>`,
      `<p>Our reading, with the floor of each file (${FORMULA.floor}) and the share of it that the measured generation reached (${FORMULA.frac}; for Q4_0 ${EXPR.frac}). The file sizes are in GiB, so each is turned into bytes before the division. Per file: ${s.m1.map((r) => `${r.k} (${r.gib} GiB) floor ${f1(r.bound)} tokens/s, measured ${r.tg} tokens/s, so ${p1(r.frac)}`).join('; ')}.</p>`,
      `<p>Same build, same four-bit file (Q4_0), other chips, one row each with its GPU cores named (the post has more rows for some chips): ${s.chips.map((c) => `${c.name} (${c.gpu} GPU cores, ${c.bw} GB/s) ${p1(c.frac)}`).join(', ')}. The share falls on the faster chips, so generation is not limited by bandwidth alone there (our reading of the post's rows). That is why the prediction below uses this chip's own shares.</p>`,
    ],
    callout: { kind: 'warn', text: 'One old build, one other model: a row to learn a method from, not a speed for Qwen3-8B.' },
    changes: [['+', 'measured share of the floor']], metrics: chips(`${f1(s.m1[2].bound)} tokens/s`, `${M1.rows[2].gib} GiB, Q4_0`, `${p1(s.m1[2].frac)} of the floor`, ['floor, Llama-2-7B Q4_0', 'file size', 'measured by others']),
    scene: () => barsCard(`${M1.model} on ${MAC.chip}: share of floor`, s.m1.map((r, i) => ({ label: r.k, v: r.frac, text: p1(r.frac), color: [COL.changed, COL.mixed, COL.hit][i] })), 'one old measured row', 340),
  },
  {
    short: 'Prompt and write', chapter: 'concept', title: 'Fewer bits speed up writing, not reading',
    body: [
      `<p>llama-bench reports two speeds: "${q('benchPp')}" and "${q('benchTg')}" in tokens per second. The post defines the batch sizes: "${q('ppTg')}". A <b>batch</b> is the group of tokens processed together in one go. Three sources show the same shape, each with its setup named: the ${MAC.chip} row above (${M1.model}, F16 to Q4_0), the llama.cpp quantize README (${README.model}, F16 to Q4_K_M, hardware not stated), and the mlx-lm benchmark (${MLXB.model}, bf16 to q4, ${MLXB.setup}).</p>`,
      `<p>Prompt speed stays near where it was (the smaller file over the F16 or bf16 one): ${times(s.ratio.m1.pp)} on the ${MAC.chip} row, ${times(s.ratio.readme.pp)} in the quantize README, ${times(s.ratio.mlx.pp)} in the mlx-lm benchmark. Generation speed rises: ${times(s.ratio.m1.tg)}, ${times(s.ratio.readme.tg)} and ${times(s.ratio.mlx.tg)}, in the same order. On the ${MAC.chip} row the file shrank ${times(s.ratio.m1.size)}.</p>`,
      `<p>Our explanation (no saved laptop source states it): generation reads every weight for each token, so fewer bytes help. Prompt processing reuses each weight it reads for hundreds of tokens, so the limit is the arithmetic the chip must do, and fewer bits do not reduce that.</p>`,
    ],
    callout: { kind: 'insight', text: 'Quantizing buys generation speed and room. It does not buy prompt speed.' },
    changes: [['+', 'two speeds, two limits']], metrics: chips('—', 'bits fall', `generation ${times(s.ratio.m1.tg)}`, ['not used here', 'what changes', 'measured by others']),
    scene: () => tableCard('Bits fall: speed ratios, by setup', [['setup', 14, 'start'], ['prompt', 300, 'end'], ['generation', 406, 'end']], [
      [M1.model, times(s.ratio.m1.pp), times(s.ratio.m1.tg)],
      [README.model, times(s.ratio.readme.pp), times(s.ratio.readme.tg)],
      [MLXB.model, times(s.ratio.mlx.pp), times(s.ratio.mlx.tg)],
    ], 'prompt flat, generation up', 2),
  },
  {
    short: 'Prediction', chapter: 'concept', title: 'A prediction for Qwen3-8B, and what it is not',
    body: [
      `<p>Method: the floor times the share of it that this chip reached. For Q4_K_M the floor is ${tps(s.pred.q4.bound)}; the chip reached ${p1(s.lo)} (Q4_0) to ${p1(s.hi)} (Q8_0) of its floors, so we predict ${f1(s.pred.q4.lo)} to ${f1(s.pred.q4.hi)} tokens/s. For Q8_0: floor ${tps(s.pred.q8.bound)}, at ${p1(s.m1[1].frac)}, about ${f1(s.pred.q8.at)} tokens/s. The shares and floors are shown rounded and the predictions use the unrounded ones, so multiplying the shown numbers can differ in the last digit. For the MLX four-bit file the floor is ${tps(s.pred.mlx4.bound)}; the only MLX rows we have are another chip and another model, so we make no prediction.</p>`,
      `<p>This is a prediction, not a measurement. It borrows shares from another model (${M1.model}), another type (Q4_0 for the Q4_K_M file) and an old build; the post says newer builds are faster. It also ignores the cache. If your measurement differs, that is a finding: change one thing at a time to find out why.</p>`,
      `<p>Write the prediction down before you run the lab, then put your measured number beside it with the setup: chip, model, file, engine, build.</p>`,
    ],
    callout: { kind: 'warn', text: 'A prediction from a different model and build is a guess with arithmetic. Measure it.' },
    changes: [['+', 'a range to test']], metrics: chips(tps(s.pred.q4.bound), `${f1(s.pred.q4.lo)} to ${f1(s.pred.q4.hi)}`, 'prediction only', ['floor, our model', 'predicted tokens/s', 'not measured']),
    scene: () => tableCard('Predicted, not measured', [['file', 14, 'start'], ['floor', 214, 'end'], ['predicted', 406, 'end']], [
      [F.q4.name, f1(s.pred.q4.bound), `${f1(s.pred.q4.lo)} to ${f1(s.pred.q4.hi)}`],
      [F.q8.name, f1(s.pred.q8.bound), f1(s.pred.q8.at)],
      [F.mlx4.name, f1(s.pred.mlx4.bound), 'no basis'],
    ], 'a prediction to test', 0),
  },
  {
    short: 'The cache', chapter: 'concept', title: 'The cache starts to matter on a small file',
    body: [
      `<p>Qwen3-8B's BF16 cache is ${fmtInt(KV_TOK)} bytes per token (lesson 5.34's figure). At the chat length of earlier lessons (${CTX} tokens) it is ${gib(s.cache[0].kvGiB)}; at ${fmtInt(s.cache[1].n)} tokens ${gib(s.cache[1].kvGiB)}; at ${fmtInt(s.cache[2].n)}, ${gib(s.cache[2].kvGiB)}; at ${fmtInt(s.cache[3].n)}, ${gib(s.cache[3].kvGiB)}. The Q4_K_M file is ${gib(F.q4.gib)}, so the cache equals it at about ${fmtInt(s.cross.tokens)} tokens, inside the model's ${fmtInt(M.maxContext)}-token limit. On the H100 the weights were ${fmtGB(F.bf16.bytes)} and the cache small beside them; here the file is small.</p>`,
      `<p>Floor with the cache read added (Q4_K_M, one request, BF16 cache, by our model): ${fmtMs(F.q4.s)} with none, then ${s.cache.map((c) => `${fmtMs(c.s)} at ${fmtInt(c.n)} (+${pct(c.more)})`).join(', ')}.</p>`,
      `<p>The knobs. llama.cpp stores the cache as f16 by default, for K (${code('benchCtk')}) and for V (${code('benchCtv')}), and accepts q8_0 and q4_0 types. Set both flags. With blocks of ${BLOCKS[1].bits} and ${BLOCKS[0].bits} bits per weight, that is ${gib(s.cache[3].q8GiB)} and ${gib(s.cache[3].q4GiB)} for K and V together at ${fmtInt(s.cache[3].n)} tokens (our arithmetic: the block bits ÷ ${MLXQ.bf16Bits} of the BF16 size; lesson 5.35). mlx-lm's ${raw('--kv-bits')} starts only late: ${code('kvStart')}, so at ${CTX} tokens it changes nothing. A rotating cache (a cache of fixed size, ${raw('--max-kv-size')}, lesson 5.36) of ${fmtInt(WINDOW)} tokens would hold ${gib(s.window.kvGiB)}. We measured none of these.</p>`,
    ],
    callout: { kind: 'tip', text: 'On a small file, long contexts cost speed and memory sooner. llama-bench has -d (depth), which fills the cache first; the lab step uses it.' },
    changes: [['+', 'cache joins the floor']], metrics: chips(fmtMs(s.cache[2].ms / 1000), gib(s.cache[2].kvGiB), `+${pct(s.cache[2].more)} at ${fmtInt(s.cache[2].n)}`, ['floor at that context', 'cache size', 'more than no cache']),
    scene: () => tableCard('BF16 cache and floor, Q4_K_M', [['context', 14, 'start'], ['cache', 200, 'end'], ['floor', 300, 'end'], ['more', 406, 'end']],
      s.cache.map((c) => [fmtInt(c.n), gib(c.kvGiB), fmtMs(c.s), `+${pct(c.more)}`]), 'the cache grows into the file', 2),
  },
  {
    short: 'Quality', chapter: 'concept', title: 'What it costs in quality: not measured here',
    body: [
      `<p>No saved source measures the quality of the Qwen3-8B Q4_K_M or MLX four-bit files, and we ran nothing. The README says only that the process "${q('accLoss')}" perplexity or a divergence score. Perplexity is a score of how surprised the model is by a text (lower is better); a divergence score measures how far the quantized model's output odds are from the original's (our glosses; the README does not define them). So we state it plainly: quality, not measured here.</p>`,
      `<p>The one place speed and quality sit side by side is the mlx-lm benchmark: ${MLXB.model}, ${MLXB.setup}, MMLU-Pro (a multiple-choice test set, our gloss). Rows: ${code('mlbBf16')}; ${code('mlbQ8')}; ${code('mlbQ4')}. Eight bits: ${f2(s.quality.d8)} points; four bits: ${f2(s.quality.d4)} points, while generation went from ${MLXB.bf16.tg} to ${MLXB.q8.tg} to ${MLXB.q4.tg} tokens/s. Another model, one task, another chip: a shape, not a promise.</p>`,
      `<p>To measure your own: lesson 5.34's recovery, the quantized score divided by the BF16 score on the same prompts. mlx-lm ships a command (${code('mlbEval')}); for a GGUF this lesson gives no command; use a perplexity run or your own test set.</p>`,
    ],
    callout: { kind: 'warn', text: 'Speed is easy to measure and quality is not. Decide the quality limit before you pick the file.' },
    changes: [['~', 'quality unmeasured here']], metrics: chips('—', `${f2(s.quality.d4)} points`, 'quality not measured', ['not used here', 'four-bit MMLU-Pro change', 'for Qwen3-8B']),
    scene: () => tableCard(`${MLXB.model} on ${MLXB.chip}`, [['precision', 14, 'start'], ['MMLU-Pro', 250, 'end'], ['tokens/s', 406, 'end']], [
      ['bf16', f2(MLXB.bf16.mmlu), f1(MLXB.bf16.tg)],
      ['q8', f2(MLXB.q8.mmlu), f1(MLXB.q8.tg)],
      ['q4', f2(MLXB.q4.mmlu), f1(MLXB.q4.tg)],
    ], 'quality not measured here', 2),
  },
  {
    short: 'The lab', chapter: 'concept', title: 'The lab: run it on your Mac',
    body: [
      `<p>Nothing below was run for this lesson. The commands are adapted from the saved pages (flags and syntax from them; model and file names ours; not run). Installs and downloads need your go-ahead: ${row('q4')}, ${row('q8')} and ${row('mlx4')} come to ${f2(s.dl.total)} GB on disk, and the small model for the by-hand step adds ${fmtGB(s.small.bytes)}. Run one model at a time; they share the memory.</p>`,
      `<ol><li>Build llama.cpp (needs git and cmake; the README also lists an installer script, Docker and release downloads): ${raw(CMD.build)}</li>` +
      `<li>Check the flags of your build: ${raw(CMD.help)}</li>` +
      `<li>Measure the Q4_K_M file: ${raw(CMD.bench4)}</li>` +
      `<li>Then the Q8_0 file: ${raw(CMD.bench8)}</li>` +
      `<li>MLX, install: ${raw(CMD.pip)}</li>` +
      `<li>MLX, generate: ${raw(CMD.generate)}. Read the last lines: Prompt, Generation (tokens-per-sec) and Peak memory (the code prints them: ${code('genMem')}).</li>` +
      `<li>MLX, the benchmark page's command, for a prompt of ${MLXB.promptLen} and ${MLXB.genLen} generated tokens: ${raw(CMD.mlxBench)}</li>` +
      `<li>The cache. llama-bench has -d (depth), which fills the cache before the test (${code('benchDepth')}): ${raw(CMD.depth)}</li>` +
      `<li>The same with both cache types set: ${raw(CMD.cacheType)}</li>` +
      `<li>By hand, on the small Qwen3 model (${fmtGB(s.small.bytes)}, floor ${fmtMs(s.small.s)}, ${tps(s.small.tokS)}). Convert (needs the repository's Python requirements): ${raw(CMD.convert)}</li>` +
      `<li>Plan the quantization; nothing is written (${code('dryRun')}): ${raw(CMD.dry)}</li>` +
      `<li>Then quantize for real: ${raw(CMD.quantize)}</li></ol>`,
      `<p>How to read your results. The llama-bench flags are the post's (${code('postCmd')}; we leave out its delay option). Read its table (${code('benchTable')}): the row marked pp is prompt speed, the row marked tg is generation speed, in tokens per second. Divide tg by the floor to get your share, and compare it with the prediction. The llama-bench README: "${q('benchNoTok')}" Compare tg at the depth with tg at none, against the floors of the cache step.</p>`,
      `<p>The lab builds the newest llama.cpp, so your numbers will differ from the post's rows. To compare with its table, the post asks: "${q('postCommit')}". Write each result beside its setup. The file you build is not the file Qwen ships, and its quality is unchecked.</p>`,
    ],
    callout: { kind: 'tip', text: 'Predict first, measure second, then explain the gap. One model at a time.' },
    changes: [['+', 'commands from the saved docs']], metrics: chips(tps(s.pred.q4.bound), `${f2(s.dl.total)} GB to fetch`, 'your own numbers', ['floor, our model', 'download size', 'measured by you']),
    scene: () => textCard('Lab order', [
      'build llama.cpp, read its help',
      'llama-bench: Q4_K_M, then Q8_0',
      'mlx-lm: generate, then benchmark',
      'depth and cache type, then by hand',
    ], 'predict, then measure'),
  },
  {
    short: 'Carry away', chapter: 'result', title: 'What to carry away',
    body: [
      `<p>The floor is ${FORMULA.floor}, so the file decides the speed: ${F.bf16.name} ${fmtMs(F.bf16.s)}, ${F.q8.name} ${fmtMs(F.q8.s)}, ${F.q4.name} ${fmtMs(F.q4.s)}, ${F.mlx4.name} ${fmtMs(F.mlx4.s)}. A file's real bits are above its block bits. GGUF is the container, MLX the other route. Prompt speed barely moves; generation rises. Our prediction for Q4_K_M is ${f1(s.pred.q4.lo)} to ${f1(s.pred.q4.hi)} tokens/s, and the lab is where it is tested.</p>`,
      `<p>What this lesson cannot do: no published number applies to Qwen3-8B on this chip; the one measured row is old and another model; quality is not measured; many users at once are not covered (use each request's cache read, as in lesson 5.34); newer kernels are not covered.</p>`,
      `<p>Next: several GPUs at once, starting with splitting one model's layers across cards (lesson 5.38).</p>`,
    ],
    callout: { kind: 'tip', text: 'File size, then floor, then a prediction, then your own measurement with the setup beside it.' },
    changes: [['+', 'predict, measure, compare']], metrics: chips(fmtMs(F.q4.s), gib(F.q4.gib), `${f1(s.pred.q4.lo)} to ${f1(s.pred.q4.hi)} tokens/s`, ['floor, our model', 'file size', 'predicted, not measured']),
    scene: () => textCard('A model on a laptop', [
      'floor = bytes ÷ bandwidth',
      'a file is a mix, bits above its blocks',
      'prompt flat, generation up',
      'predicted, then measured by you',
    ], 'bytes decide the floor'),
  },
];

export const lesson = {
  id: 'laptop', number: '5.37', track: 'Track 5: Inference engineering', section: 'F. Smaller numbers',
  title: 'A quantized model on a laptop',
  summary: `How the file size sets the speed on a ${MAC.name}, what GGUF, llama.cpp and MLX are, one measured row and a prediction for Qwen3-8B, and the commands to test it on your own Mac.`,
  minutes: 20, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '5.37a A model in the browser and on a phone', nextHref: '#/5.37a/1',
  metrics: [{ key: 'floor', label: 'Floor' }, { key: 'file', label: 'File' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'The floor: bytes divided by bandwidth', step: 1 },
    { text: 'Real file sizes and bits per weight', step: 4 },
    { text: 'GGUF and MLX', step: 5 },
    { text: 'Prompt speed against generation speed', step: 8 },
    { text: 'A prediction, and how to test it', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./laptop.py', import.meta.url), `File sizes and floors for Qwen3-8B on a ${MAC.bwGBs} GB/s Mac, the bits per weight of each block type, the shares reached by the measured row, the prediction, and the cache. Change the bandwidth or the file and run it again.`),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/laptop/math.js'),
  },
};
