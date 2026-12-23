// Lesson 3.11: FP8 and FP4 training. Every fact comes from ./math.js; no number is typed here
// (tests/check-t3-fp8-fp4-training.mjs fails if one is).
import {
  story, quiz, say, FORMULA, EXPR, CMD, DEMO, SR, GRID, H100, SOURCES, CHECKED, WORK, DEEPER, GPU, FMT, fmtInt, fmtDec, pct, times, f1, f3, gb,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (what, number, gives) => ({ what: metric(what, 'the idea'), number: metric(number, 'the number'), gives: metric(gives, 'what you get') });
const T3 = (a, b, c) => [[a, 14, 'start'], [b, 250, 'end'], [c, 406, 'end']];
const r = s.d.rows, f = s.f, k = s.k, m8 = s.mx8, rh = s.rht;
const row = (x) => [x.name, f3(x.err), pct(x.zero, 0)];
const ERR_COLS = T3('scheme', 'error', 'zeroed');

const steps = [
  {
    short: 'Speed, and the catch', chapter: 'problem', title: 'Eight and four bits are fast, and tiny',
    body: [
      `<p>A <b>GEMM</b> is a matrix multiply, the main work of a linear layer. The ${GPU.name} datasheet lists "${say('h100bf16')}" and "${say('h100fp8')}". Both rows carry the star, read at the foot of the table as "${say('h100star')}", so the ratio holds: FP8 matrix multiply runs at ${times(s.ratio, 0)} the BF16 rate (our arithmetic). The Ultra-Scale Playbook agrees: "${say('usTwice')}".</p>`,
      `<p>The catch is range. The FP8 form E4M3 tops out at ${f.e4m3.max}, and its smallest step is ${fmtDec(f.e4m3.min)}. A value of ${fmtDec(DEMO.sigma)}, the size of a typical small number in our toy, sits so low that the step is ${times(s.stepRatio, 1)} the value itself. Rounding it gives zero or nearly twice the value (number formats: lesson 0.7).</p>`,
      `<p>So low-precision training multiplies values by a <b>scale</b> before rounding, and divides by it afterwards. This lesson shows why one scale is not enough, how groups of values get their own, and where the kernels differ. The toy numbers are made up and seeded. No GPU run was made, so we measure no speed.</p>`,
    ],
    callout: { kind: 'insight', text: 'The matrix multiply gets fast. The scale is what keeps the numbers inside the format.' },
    changes: [['+', `${times(s.ratio, 0)} the BF16 matmul rate on the datasheet`]], metrics: chips('FP8 against BF16', `${times(s.ratio, 0)} the rate`, 'H100 SXM datasheet'),
    scene: () => barsCard('Tensor-core rate, teraFLOPS (datasheet)', [
      { label: 'BF16', v: H100.bf16, text: fmtInt(H100.bf16), color: COL.hit },
      { label: 'FP8', v: H100.fp8, text: fmtInt(H100.fp8), color: COL.changed },
    ], `FP8 is ${times(s.ratio, 0)} the rate`),
  },
  {
    short: 'Three ranges', chapter: 'concept', title: 'Three small formats and the window each one covers',
    body: [
      `<p>A float stores a sign, some <b>exponent</b> bits (how big) and some <b>mantissa</b> bits (how fine). E4M3 means four exponent bits and three mantissa bits. The FP8 paper defines two FP8 forms, E4M3 and E5M2. The FP4 element form E2M1 has two exponent bits and one mantissa bit (the NVFP4 paper lists its values).</p>`,
      `<p>The largest E4M3 value is ${raw(EXPR.e4)} = ${f.e4m3.max}. E5M2 reaches ${fmtInt(f.e5m2.max)}. E2M1 has only ${f.e2m1.count} positive values: ${EXPR.fp4} (our count from the paper's list).</p>`,
      `<p>The ratio of largest to smallest is the format's <b>window</b>. Anything above it saturates, and anything below it rounds to zero or to the smallest step. E4M3 spans ${fmtInt(f.e4m3.ratio)}. E2M1 spans ${f.e2m1.ratio}. Real tensors do not fit a window that small, which is why a scale comes first.</p>`,
    ],
    callout: { kind: 'tip', text: 'FP4 has seven positive values. Everything else must be moved by a scale.' },
    changes: [['+', 'largest value and window per format']], metrics: chips('window of E2M1', `${f.e2m1.ratio} to one`, `${f.e2m1.count} positive values`),
    scene: () => tableCard('Value windows (our counts)', T3('format', 'largest', 'top ÷ bottom'), [
      ...FMT.map((x) => [x.name, fmtInt(f[x.key].max), fmtInt(f[x.key].ratio)]),
    ], `E2M1 spans ${f.e2m1.ratio}`, 2),
  },
  {
    short: 'A scale', chapter: 'concept', title: 'A scale slides the data into the window',
    body: [
      `<p>The rule is two lines. ${raw(FORMULA.scale)}. ${raw(FORMULA.store)}. The largest absolute value of the group is called its <b>amax</b>. After the scale, the group's biggest value lands exactly on the format's top.</p>`,
      `<p>The FP8 paper puts it this way: "${say('f8Scale')}" It adds that "${say('f8PerTensor')}". Our reading: so the scale is chosen per tensor and not once for the whole network.</p>`,
      `<p>Our toy: ${fmtInt(s.d.n)} made-up values of size about ${fmtDec(DEMO.sigma)}, plus ${DEMO.outliers} outliers at least ${fmtInt(DEMO.outMult)} times bigger. We report the <b>error</b> of the ordinary values only: the size of the rounding mistakes divided by the size of the values (our measure). With no scale FP8 gives ${f3(r.f8none.err)}, and ${pct(r.f8none.zero, 0)} of the ordinary values are zeroed. One scale for the tensor lowers the error to ${f3(r.f8tensor.err)}. Better, but still far from exact.</p>`,
    ],
    callout: { kind: 'insight', text: 'A scale is the cheapest fix: one extra number per group, and the data fits the window.' },
    changes: [['+', 'scale = amax ÷ top of the format']], metrics: chips('FP8, no scale', f3(r.f8none.err), `with a scale ${f3(r.f8tensor.err)}`),
    scene: () => tableCard('FP8 on the toy, ordinary values', ERR_COLS, [row(r.f8none), row(r.f8tensor)], `error falls to ${f3(r.f8tensor.err)}`, 1),
  },
  {
    short: 'One outlier', chapter: 'concept', title: 'A few huge values set the scale for everyone',
    body: [
      `<p>The scale comes from the amax, and the amax comes from the biggest value. In our toy the ${DEMO.outliers} outliers push the tensor amax to ${f3(s.d.amax)}. For FP4 the tensor scale is then ${f3(s.d.amax)} ÷ ${GRID.e2m1[GRID.e2m1.length - 1]} = ${f1(s.scale4)}. An ordinary value of ${fmtDec(DEMO.sigma)} becomes ${fmtDec(s.scaled4)}, far below the smallest FP4 step.</p>`,
      `<p>Result: ${pct(r.f4tensor.zero, 0)} of the ordinary values round to zero, and the error is ${f3(r.f4tensor.err)}, which means the tensor carries no information about them. FP8 with one tensor scale suffers less (${f3(r.f8tensor.err)}) because its window is far wider, but it still loses accuracy.</p>`,
      `<p>DeepSeek-V3 names the cause: "${say('dsOutliers')}" DeepSeek treats that as a real risk, so its answer is not a bigger window. It is a smaller group (our reading).</p>`,
    ],
    callout: { kind: 'warn', text: 'One scale per tensor lets the largest value decide how every other value is rounded.' },
    changes: [['~', `FP4 with one tensor scale: ${pct(r.f4tensor.zero, 0)} zeroed`]], metrics: chips('FP4, tensor scale', `${pct(r.f4tensor.zero, 0)} zeroed`, `error ${f3(r.f4tensor.err)}`),
    scene: () => barsCard('Error on the ordinary values', [
      { label: 'FP8 none', v: r.f8none.err, text: f3(r.f8none.err), color: COL.mixed },
      { label: 'FP8 tensor', v: r.f8tensor.err, text: f3(r.f8tensor.err), color: COL.own },
      { label: 'FP4 tensor', v: r.f4tensor.err, text: f3(r.f4tensor.err), color: COL.changed },
    ], 'the outliers decide'),
  },
  {
    short: 'Tiles and blocks', chapter: 'concept', title: 'DeepSeek-V3: a scale for each small tile',
    body: [
      `<p>DeepSeek-V3 trains in FP8 with a scale per small group. The report: "${say('dsGroups')}". So activations get <b>tiles</b> of shape ${raw(EXPR.tile)} (one row, ${DEMO.tile} values) and weights get <b>blocks</b> of shape ${raw(EXPR.block)}. They compute the amax online: "${say('dsOnline')}".</p>`,
      `<p>With groups this small, an outlier only harms its own group. In our toy, the outliers fall in ${s.outTiles} of the ${s.tiles} tiles, and the other tiles keep a scale made for ordinary values. The error of the ordinary values drops from ${f3(r.f8tensor.err)} to ${f3(r.f8tile.err)} (our toy; tile shape ${raw(EXPR.tile)}).</p>`,
      `<p>One more choice: "${say('dsE4m3')}". Earlier recipes used E5M2 in the two backward multiplies, the report says. DeepSeek reports that small groups make the narrower window enough (our reading of the report; we did not test this).</p>`,
    ],
    callout: { kind: 'insight', text: 'A smaller group means the outlier hurts fewer values, and the format can keep its fine steps.' },
    changes: [['+', `tile ${EXPR.tile} for activations, block ${EXPR.block} for weights`]], metrics: chips('FP8 tile scales', f3(r.f8tile.err), `tensor scale ${f3(r.f8tensor.err)}`),
    scene: () => tableCard('FP8 on the toy: group size', ERR_COLS, [row(r.f8none), row(r.f8tensor), row(r.f8tile)], `tiles: ${f3(r.f8tile.err)}`, 2),
  },
  {
    short: 'MX and NVFP4', chapter: 'concept', title: 'FP4 needs blocks: MXFP4 and NVFP4',
    body: [
      `<p>An <b>MX</b> format (microscaling) gives each block of values its own scale. In the NVFP4 paper: "${say('nvMx')}". The MX scale (called UE8M0 in the paper) holds only powers of two, so a block amax can only be matched to the top of FP4 roughly, rounding the scale up so nothing overflows (appendix B of that paper).</p>`,
      `<p>NVFP4 changes three things: "${say('nvBlock')}", and "${say('nvScaleType')}", and a third scale for the whole tensor stays in FP32. Two levels: ${raw(FORMULA.enc)}; then ${raw(FORMULA.blockScale)}. The paper: "${say('nvTwo')}".</p>`,
      `<p>On our toy the FP4 error is ${f3(r.f4tensor.err)} with one tensor scale, ${f3(r.f4mx.err)} with a power-of-two scale per ${DEMO.mx} values, and ${f3(r.f4nv.err)} with the two-level scale per ${DEMO.nv}. The price is bits: ${raw(EXPR.mxBits)} = ${s.bits.mx} bits per value for MX, ${raw(EXPR.nvBits)} = ${s.bits.nv} for NVFP4 (our arithmetic). The paper's own side-by-side run: "${say('nvBetter')}". Its setup: "${say('nvSetup')}". It is the paper's run, not ours.</p>`,
    ],
    callout: { kind: 'tip', text: 'Smaller blocks and a finer scale cost about a quarter of a bit per value, and buy accuracy.' },
    changes: [['+', 'block scale in E4M3 plus a tensor scale in FP32']], metrics: chips('FP4 error', `${f3(r.f4tensor.err)} to ${f3(r.f4nv.err)}`, 'tensor to two-level'),
    scene: () => tableCard('FP4 on the toy: how the scale is shared', ERR_COLS, [row(r.f4tensor), row(r.f4mx), row(r.f4nv)], `two-level: ${f3(r.f4nv.err)}`, 2),
  },
  {
    short: 'MXFP8', chapter: 'concept', title: 'The same blocks in eight bits: MXFP8',
    body: [
      `<p><b>MXFP8</b> puts E4M3 values in MX blocks: one power-of-two scale per ${DEMO.mx} values, ${raw(EXPR.mx8Bits)} = ${m8.bits} bits each (our arithmetic). NVIDIA's MXFP8 paper gives two rules for matching BF16. One: "${say('m8All')}".</p>`,
      `<p>Two: round the scale up. With X the scale and V a value, "${say('m8Up')}". The open MX standard suggests rounding down, the paper says.</p>`,
      `<p>Say a block's largest value is ${m8.amax}: ${m8.amax} ÷ ${m8.top} = ${f3(m8.ratio)}. Rounded up, the scale is ${m8.up.scale}: ${m8.up.div} is stored as ${m8.up.stored} and comes back as ${m8.up.back}, off by ${m8.up.off}. Rounded down, it is ${m8.down.scale}: ${m8.down.div} is clipped to ${m8.down.stored}, off by ${m8.down.off}. Error on our toy: ${f3(m8.toyUp)} up, ${f3(m8.toyDown)} down.</p>`,
      `<p>The paper's test: "${say('m8Run')}". Perplexity (how badly a model predicts unseen text) differed from the BF16 run's by less than ${m8.gapPct}%. The run imitated MXFP8 on older Hopper cards, so it shows accuracy, not speed (our reading).</p>`,
    ],
    callout: { kind: 'tip', text: 'Round a power-of-two scale up: a slightly coarser block is better than a clipped largest value.' },
    changes: [['+', `one power-of-two scale per ${DEMO.mx} E4M3 values`]], metrics: chips('MXFP8 on the toy', `${f3(m8.toyUp)} error`, `rounded down ${f3(m8.toyDown)}`),
    scene: () => tableCard(`MXFP8: a block whose largest value is ${m8.amax}`, [['scale', 14, 'start'], ['stored', 170, 'end'], ['back', 290, 'end'], ['off by', 406, 'end']],
      [['up', m8.up], ['down', m8.down]].map(([n, x]) => [`${n}, ${x.scale}`, String(x.stored), String(x.back), String(x.off)]), 'round the scale up', 0),
  },
  {
    short: 'In the kernel', chapter: 'concept', title: 'Where the scale is applied in the kernel',
    body: [
      `<p>A matrix multiply adds up products along an inner dimension, called K. For the Qwen3-8B layers that read the hidden state, K is ${fmtInt(k.hidden)} (the hidden size in its config). A <b>tensor scale</b> does not depend on where you are along K, so the kernel can multiply by it once, on the finished result (our reading). The FP8 paper says: "${say('f8Out')}". The result leaves the multiply in a wider format, and the scale goes on afterwards.</p>`,
      `<p>A <b>block scale</b> changes along K. The kernel must scale each block's partial sum before adding it to the next. The NVFP4 paper: "${say('nvHw')}" Per output value that is ${k.tileH} scale steps for ${EXPR.tile} tiles at K = ${fmtInt(k.hidden)}, and ${k.nvH} for NVFP4's ${EXPR.nvBlock} blocks (our arithmetic), against ${k.one} for a tensor scale.</p>`,
      `<p>DeepSeek-V3 ran on cards that could not do this natively: "${say('dsPerTensorHw')}" The Blackwell Tensor Cores in the NVFP4 paper read the block scales themselves. That is the main way the kernels differ (our reading).</p>`,
    ],
    callout: { kind: 'insight', text: 'A tensor scale is applied once. A block scale is applied once per block, inside the multiply.' },
    changes: [['+', `scale steps per output value at K = ${fmtInt(k.hidden)}`]], metrics: chips('scale steps per output', `${k.one} / ${k.tileH} / ${k.nvH}`, 'tensor, tile, block'),
    scene: () => tableCard(`Scale steps per output value, K = ${fmtInt(k.hidden)}`, T3('scale shared by', 'group', 'steps'), [
      ['whole tensor', 'all', String(k.one)], ['FP8 tile', String(DEMO.tile), String(k.tileH)], ['NVFP4 block', String(DEMO.nv), String(k.nvH)],
    ], `${k.nvH} steps per output`, 2),
  },
  {
    short: 'Accumulate high', chapter: 'concept', title: 'Adding up in higher precision',
    body: [
      `<p>The products are added up in an <b>accumulator</b>. If that adder is narrow, small terms vanish against a big running sum. DeepSeek-V3 measured the problem on its cards: "${say('dsAcc')}", and "${say('dsAccErr')}" for random matrices at K = ${fmtInt(k.hidden)}.</p>`,
      `<p>Their fix, in the report's words: "${say('dsPromote')}". The copy happens every ${DEMO.tile} elements, the same size as the tile, so the tile scale can be applied at the same moment (our reading of their figure and text).</p>`,
      `<p>The report says the scale multiply on the CUDA Cores comes "${say('dsCheap')}". We did not time it. Blackwell moves this work into the Tensor Cores (previous step).</p>`,
    ],
    callout: { kind: 'warn', text: 'A narrow adder can undo a good scale. Both numbers in the report are DeepSeek\'s own, on its own cards.' },
    changes: [['+', 'partial sums promoted to FP32 every tile']], metrics: chips('promotion interval', `${DEMO.tile} elements`, 'partials to FP32'),
    scene: () => textCard('Accumulating one tile at a time', [
      'tensor core: multiply a tile',
      'copy the partial sum to FP32',
      'apply the tile scale, add up',
      'repeat along K',
    ], 'FP32 adds the tiles'),
  },
  {
    short: 'Backward pass', chapter: 'concept', title: 'The backward pass sees the tensor from the other side',
    body: [
      `<p>Each linear layer has three matrix multiplies: forward (<b>Fprop</b>), the gradient of the input (<b>Dgrad</b>) and the gradient of the weight (<b>Wgrad</b>), the last two in the backward pass (lesson 1.2). The backward pass transposes tensors, so the inner dimension changes, and scales along the old dimension no longer fit.</p>`,
      `<p>DeepSeek-V3 pays for this in memory traffic (our reading): "${say('dsTranspose')}". Activations go from ${raw(EXPR.tile)} tiles to ${raw(EXPR.back)} tiles.</p>`,
      `<p>The NVFP4 paper names a second problem: "${say('nvChain')}". Its fix for weights: "${say('nv2d')}". Weights use ${raw(EXPR.nv2d)} blocks and activations keep ${raw(EXPR.nvBlock)} blocks. That is why the weight scale is two-dimensional there, and why a recipe's tile shape matters (our reading).</p>`,
    ],
    callout: { kind: 'tip', text: 'If the forward and backward passes round the same weight two ways, they differentiate two different functions.' },
    changes: [['+', `weights in ${EXPR.nv2d} blocks, activations in ${EXPR.nvBlock}`]], metrics: chips('weight block shape', EXPR.nv2d, 'same view both ways'),
    scene: () => textCard('Forward and backward views', [
      `forward: tiles of ${EXPR.tile}`,
      `backward: tiles of ${EXPR.back}`,
      `NVFP4 weights: ${EXPR.nv2d}, same both ways`,
      'activations: one row at a time',
    ], 'two views, one weight'),
  },
  {
    short: 'Rounding gradients', chapter: 'concept', title: 'Round to nearest loses small gradients; chance does not',
    body: [
      `<p>Round-to-nearest always sends the same value the same way. The NVFP4 paper: "${say('nvSrWhy')}". Its recipe: "${say('nvSr')}"</p>`,
      `<p><b>Stochastic rounding</b> rounds a value up or down at random, up with a chance equal to how far it sits between the two neighbours. Our toy adds ${fmtInt(SR.n)} copies of ${SR.value} on the FP4 grid, where the neighbours are ${SR.lo} and ${SR.hi}. The exact sum is ${f1(s.sr.exact)}. Round to nearest gives ${f1(s.sr.nearestSum)}, every copy rounds to ${SR.lo}. Stochastic rounding gives ${f1(s.sr.stoch)} (seeded; it rounds up ${fmtInt(s.sr.ups)} times).</p>`,
      `<p>Gradients are sums of many small pieces, so a bias of this kind adds up (our reading). The tiny toy only shows the idea; it is not a training run.</p>`,
    ],
    callout: { kind: 'insight', text: 'On average, stochastic rounding keeps the sum right. Round-to-nearest can lose all of it.' },
    changes: [['+', 'stochastic rounding for gradients']], metrics: chips('sum of small values', `${f1(s.sr.nearestSum)} to ${f1(s.sr.stoch)}`, `exact ${f1(s.sr.exact)}`),
    scene: () => barsCard(`Sum of ${fmtInt(SR.n)} copies of ${SR.value}`, [
      { label: 'exact', v: s.sr.exact, text: f1(s.sr.exact), color: COL.hit },
      { label: 'nearest', v: Math.max(s.sr.nearestSum, 1), text: f1(s.sr.nearestSum), color: COL.changed },
      { label: 'chance', v: s.sr.stoch, text: f1(s.sr.stoch), color: COL.own },
    ], 'nearest lost the sum'),
  },
  {
    short: 'Rotating outliers', chapter: 'concept', title: 'Spread one huge value out before the multiply',
    body: [
      `<p>The NVFP4 recipe protects the weight gradient in a second way, against outliers. Before the Wgrad multiply, both inputs are multiplied by a random <b>Hadamard matrix</b> of size ${raw(EXPR.rht)}: plus and minus ones, times a constant, with some signs flipped at random.</p>`,
      `<p>That is a rotation (lesson 5.30 shows the idea). It shares one large value among all the entries. Both inputs get the same rotation, so it cancels when they are multiplied; only the rounding in between sees the spread-out values.</p>`,
      `<p>Our example: one value of ${rh.big} among ${rh.zeros} zeros becomes ${rh.size} values of size ${rh.after}. The block's largest value falls from ${rh.big} to ${rh.after}, so its scale can be finer.</p>`,
      `<p>The paper reports that "${say('nvRhtBig')}". It leaves the other two multiplies alone: "${say('nvRht')}". In a small test, "${say('nvRhtSmall')}" (RHT is its short name for random Hadamard transform). Its guess at the cause: the rotation adds rounding error of its own, which offsets the gain.</p>`,
    ],
    callout: { kind: 'insight', text: 'A rotation shares an outlier among its neighbours, and it cancels in the product.' },
    changes: [['+', 'rotated inputs for the weight gradient']], metrics: chips('largest in a block', `${rh.big} to ${rh.after}`, 'a finer scale'),
    scene: () => barsCard(`Largest of ${rh.size} values (our example)`, [
      { label: 'before', v: rh.big, text: String(rh.big), color: COL.changed },
      { label: 'rotated', v: rh.after, text: String(rh.after), color: COL.hit },
    ], 'the outlier is shared out'),
  },
  {
    short: 'What stays high', chapter: 'concept', title: 'What stays in higher precision, and the bytes',
    body: [
      `<p>Neither recipe quantizes everything. DeepSeek-V3: "${say('dsKeep')}". The NVFP4 paper: "${say('nvDiverge')}", and it recommends: "${say('nvKeep')}" in higher precision. In its main run it also kept the first two blocks in BF16 (the paper says so).</p>`,
      `<p>The state that training keeps per parameter stays wide. DeepSeek-V3: "${say('dsMaster')}", and "${say('dsMoments')}". Counting those four: ${s.bpp.ds} bytes per parameter, against ${s.bpp.bf16} in lesson 3.3 (our arithmetic; the report's text names no separate working copy, so we add none). The NVFP4 paper also keeps its state in FP32: "${say('nvMaster')}"</p>`,
      `<p>For Qwen3-8B that is ${gb(s.bytes.ds)} GB against ${gb(s.bytes.bf16)} GB, still ${times(s.dsOver)} the ${GPU.gb} GB of one ${GPU.name} (our arithmetic). What FP8 and FP4 change is the matmul rate, the stored activations (lesson 3.4; our reading) and the weight copy the multiply reads: ${f1(s.wGB.bf16)} GB in BF16, ${f1(s.wGB.fp8)} GB in FP8, ${f1(s.wGB.nv)} GB at ${s.bits.nv} bits per value (weights only, our arithmetic; lesson 3.2).</p>`,
    ],
    callout: { kind: 'warn', text: 'Low-precision matmuls do not shrink the optimizer state. Count that part separately.' },
    changes: [['~', `state ${s.bpp.bf16} bytes to ${s.bpp.ds} bytes per parameter by this list`]], metrics: chips('Qwen3-8B state', `${gb(s.bytes.bf16)} to ${gb(s.bytes.ds)} GB`, `${GPU.gb} GB card`),
    scene: () => barsCard('Qwen3-8B training state, GB', [
      { label: 'one card', v: GPU.gb, text: String(GPU.gb), color: COL.own },
      { label: 'BF16 recipe', v: s.bytes.bf16 / 1e9, text: gb(s.bytes.bf16), color: COL.mixed },
      { label: 'DeepSeek list', v: s.bytes.ds / 1e9, text: gb(s.bytes.ds), color: COL.changed },
    ], 'still above one card'),
  },
  {
    short: 'Where it runs', chapter: 'result', title: 'What runs on which card, and what has been shown',
    body: [
      `<p>The ${GPU.name} datasheet lists an FP8 row and no FP4 row. The NVFP4 paper's Blackwell table lists the FP4 formats. The Transformers FP-Quant page: "${say('fpqUse')}" About cards without Blackwell: "${say('fpqEmu')}" For QAT the page says to set ${raw(CMD.master)} "${say('fpqMaster')}", and adds: "${say('fpqQat')}" ${raw(CMD.pseudo)}. So on our card FP4 is a way to test accuracy, not to train faster (our reading).</p>`,
      `<p>Published evidence, each with its own setup. DeepSeek-V3, FP8: "${say('dsLoss')}". Its setup: "${say('dsScope')}". NVIDIA, NVFP4: "${say('nvAbstract')}", and "${say('nvTrack')}". The NVFP4 paper also says "${say('nvScope')}", so it gives no speed numbers. We ran none either.</p>`,
      `<p>The rule to keep: write the element format, the scale format and the group size together, and name which layers stay wide. Next: when one card is not enough, the cards have to talk to each other (lesson 4.1).</p>`,
    ],
    callout: { kind: 'tip', text: 'Say it in one line: element format, scale format, group size, and the layers kept wide.' },
    changes: [['+', 'FP8 on Hopper, FP4 on Blackwell']], metrics: chips('H100 and FP4', 'emulation only', 'no speed gain'),
    scene: () => textCard('One recipe, in one line', [
      'element: E4M3 or E2M1',
      'scale: per tensor, tile or block',
      'accumulate: FP32',
      'kept wide: head, norms, attention',
    ], 'name all four'),
  },
];

export const lesson = {
  id: 't3-fp8-fp4-training', number: '3.11', track: 'Track 3: One GPU', section: 'Lessons',
  title: 'FP8 and FP4 training',
  summary: `Why FP8 and FP4 need scales, why one scale per tensor fails when a few values are huge, how tile and block scales fix it, and how the kernels apply them, checked against the DeepSeek-V3 and NVFP4 papers and tried on a seeded toy.`,
  minutes: 18, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '4.1 GPU links', nextHref: '#/4.1/1',
  metrics: [{ key: 'what', label: 'Idea' }, { key: 'number', label: 'Number' }, { key: 'gives', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Read the value window of E4M3, E5M2 and E2M1', step: 2 },
    { text: 'Say why one scale per tensor fails with outliers', step: 4 },
    { text: 'Tell tile, MX and NVFP4 scales apart', step: 6 },
    { text: 'Explain how a kernel applies a block scale', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t3-fp8-fp4-training.py', import.meta.url), 'The value windows of three small formats, a seeded toy that rounds made-up values with six ways of sharing a scale, stochastic rounding, and the bytes. Change the outlier size or the group size and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t3-fp8-fp4-training/math.js'),
  },
};
