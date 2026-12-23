// Lesson 3.7: from PyTorch to a fast kernel. Every fact comes from ./math.js; no number is typed here
// (tests/check-t3-pytorch-fast-kernel.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, MLP, SOFT, VEC, MAT, WARP, WARP_BYTES, SEG, GATHER, VERSIONS, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, fmtMs, fmtUs, fmtMB, fmtKB, times, pct, f2,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const code = (k) => `<code>${esc(say(k))}</code>`;
const chips = (a, b, c) => ({ a: metric(a, 'what it is'), b: metric(b, 'what it costs'), c: metric(c, 'what you get') });

const steps = [
  {
    short: 'The trips', chapter: 'problem', title: 'Every PyTorch operation is a trip to memory',
    body: [
      `<p>A GPU kernel is one small program that runs on the GPU. When you write a PyTorch model, each operation (a multiply, an activation, a sum) usually runs as its own kernel (our reading of the Triton tutorial's operation-by-operation counts in step three). Each kernel reads its inputs from the card's main memory (HBM, lesson 3.1) and writes its result back. The next kernel reads that result again.</p>`,
      `<p>Our example is the gated MLP in Qwen3-8B on one H100 SXM. Hugging Face's model code (transformers ${VERSIONS.transformers}) has this line: ${code('mlpLine')} Here <code>act_fn</code> is set from the config: ${code('actFn')} For Qwen3-8B the config says SiLU (an activation function).</p>`,
      `<p>So the middle of the line is two operations: SiLU on the gate values, then a multiply with the up values. For one prefill chunk of ${fmtInt(MLP.tokens)} tokens (our choice), each of those tensors holds ${fmtInt(MLP.tokens)} × ${fmtInt(MLP.inter)} values, ${fmtMB(s.tensor)} in BF16 (our arithmetic). This lesson asks: what does fusing the two into one kernel buy, what does <code>torch.compile</code> do for you, and what is a coalesced load?</p>`,
    ],
    callout: { kind: 'insight', text: 'On big tensors the cost of a simple operation is the bytes it moves, not the maths.' },
    changes: [['+', 'one kernel per operation']], metrics: chips('kernel', 'a trip per operation', 'bytes to count'),
    scene: () => textCard('Qwen3-8B, one MLP line', [
      'SiLU of the gate values',
      'multiply by the up values',
      'two kernels, two trips',
      'each reads and writes HBM',
    ], 'count the trips'),
  },
  {
    short: 'compile', chapter: 'concept', title: 'What torch.compile does',
    body: [
      `<p>${CMD.compile} (or <code>torch.compile(model)</code>) wraps a function or a model. PyTorch's docs split the work in two. First, TorchDynamo: "${say('dynamo')}" Then TorchInductor, the default backend: "${say('inductor')}" and on NVIDIA GPUs "${say('tritonKey')}"</p>`,
      `<p>The Ultra-Scale Playbook says the same in one line: torch.compile "${say('usCompile')}" Triton is a language for writing GPU kernels in Python (next steps).</p>`,
      `<p>The PyTorch quotes above are from ${VERSIONS.torch}. Newer versions can also use NVIDIA's own kernels for matrix multiplies. The ${VERSIONS.torchNew} release blog: "${say('nvgemm')}" CUTLASS is NVIDIA's kernel library, and CuTe DSL is its Python language (lesson 3.7a). This backend first came in ${VERSIONS.torchNvgemm}. Its kernels are "${say('nvgemmRival')}": PyTorch tries each kind and keeps the fastest (ATen is PyTorch's own library of operations). You turn it on yourself, with the setting <code>max_autotune_gemm_backends</code>, used in Inductor's <code>max_autotune</code> mode.</p>`,
      `<p>Compiling takes time. Hugging Face's docs warn: "${say('slowFirst')}" Later calls reuse the result. The PyTorch docstring says what is kept: "${say('cacheUse')}" Our reading: a service pays the compile once at start-up; a notebook pays it again after every restart.</p>`,
    ],
    callout: { kind: 'insight', text: 'torch.compile captures a graph, then writes Triton kernels for it.' },
    changes: [['+', 'Dynamo captures, Inductor writes kernels']], metrics: chips('graph + generated code', 'a slow first call', 'generated kernels'),
    scene: () => textCard('torch.compile', [
      'Dynamo: capture the graph',
      'Inductor: generate the kernels',
      'Triton: the code it writes',
      'first call compiles, later calls reuse',
    ], 'capture, then generate'),
  },
  {
    short: 'Softmax', chapter: 'concept', title: 'Fusion by counting: the Triton softmax',
    body: [
      `<p>Triton's fused-softmax tutorial (${VERSIONS.triton}) counts the trips for a stable softmax of an M by N matrix. The eager version is five operations (row max, subtract, exp, row sum, divide). Its own comments add them up: "${say('softTotal')}" A fused kernel would read the matrix once and write it once: ${FORMULA.softFused} each way. The tutorial's conclusion: "${say('softGain')}" which is ${FORMULA.softRatio}.</p>`,
      `<p>For ${fmtInt(SOFT.rows)} rows (the tutorial's benchmark: "${say('softRows')}") and ${fmtInt(SOFT.cols)} columns (our pick), FP32: eager moves ${fmtMB(s.soft.eagerBytes)}, fused ${fmtMB(s.soft.fusedBytes)}, a ratio of ${times(s.soft.ratio, 3)}. At the H100's ${EXPR.bw} that is ${fmtUs(s.soft.eagerS)} against ${fmtUs(s.soft.fusedS)} (floors by our model, not measured: the tutorial does not say which GPU it ran on).</p>`,
      `<p>There is a catch the tutorial states up front: its kernel suits "${say('softFits')}" because it loads a whole row into the chip's fast memory. Our reading: the row has to fit in the chip's fast memory (shared memory, lesson 3.1), so very wide rows need a different kernel.</p>`,
    ],
    callout: { kind: 'tip', text: 'Fusion pays when the operations are bandwidth-bound: count reads and writes before and after.' },
    changes: [['-', 'five trips become one']], metrics: chips('softmax', 'a fused kernel', `${times(s.soft.ratio, 0)} fewer bytes`),
    scene: () => barsCard('Softmax traffic (our arithmetic)', [
      { label: 'eager', v: s.soft.eagerBytes, text: fmtMB(s.soft.eagerBytes), color: COL.changed },
      { label: 'fused', v: s.soft.fusedBytes, text: fmtMB(s.soft.fusedBytes), color: COL.hit },
    ], 'read once, write once'),
  },
  {
    short: 'Our MLP', chapter: 'concept', title: 'Fusing the gated MLP: what it saves',
    body: [
      `<p>Now the same counting for Qwen3-8B's MLP: SiLU reads one tensor and writes one; the multiply reads two and writes one. That is ${s.passes.eager} whole-tensor passes. A fused kernel reads gate and up and writes the result: ${s.passes.fused} passes.</p>`,
      `<p>At ${fmtInt(MLP.tokens)} tokens one tensor is ${EXPR.eager} = ${fmtMB(s.tensor)}. Eager moves ${fmtMB(s.eagerBytes)} per layer, fused ${fmtMB(s.fusedBytes)}. At ${EXPR.bw} (${FORMULA.traffic}) that is ${fmtUs(s.perLayer.eagerS)} against ${fmtUs(s.perLayer.fusedS)}. Over ${MLP.layers} layers: ${fmtMs(s.model.eagerS)} against ${fmtMs(s.model.fusedS)}, ${fmtMs(s.saved)} saved, a ratio of ${times(s.ratio)}. Floors by our model, not measured.</p>`,
      `<p>Is that a lot? Our step-floor model (lesson 5.12) puts the same ${fmtInt(MLP.tokens)}-token chunk at ${fmtMs(s.prefill)} (${s.prefillBound}-bound), so the saving is ${pct(s.savedShare, 1)} of the floor. Real, but small beside the matrix multiplications. In decode with one chat, one tensor is only ${fmtKB(s.one.tensor)}: all ${MLP.layers} layers' eager traffic is ${fmtUs(s.one.s)}, ${pct(s.one.share, 2)} of the ${fmtMs(s.plain)} step floor (same model). There, fusion saves few bytes. Our reading: what it can still save is the number of kernels launched (lesson 5.21).</p>`,
    ],
    callout: { kind: 'warn', text: 'Fusing helps most where tensors are big: training and long prefill, not one-token decode.' },
    changes: [['-', `${s.passes.eager} passes become ${s.passes.fused}`]], metrics: chips('SiLU * up', 'one fused kernel', `${fmtMs(s.saved)} saved (floor)`),
    scene: () => tableCard('Gated MLP, one chunk (floors)', [['item', 14, 'start'], ['eager', 300, 'end'], ['fused', 406, 'end']], [
      ['passes', String(s.passes.eager), String(s.passes.fused)],
      ['bytes', fmtMB(s.eagerBytes, 0), fmtMB(s.fusedBytes, 0)],
      ['per layer', fmtUs(s.perLayer.eagerS), fmtUs(s.perLayer.fusedS)],
      ['all layers', fmtMs(s.model.eagerS), fmtMs(s.model.fusedS)],
    ], `${times(s.ratio)} fewer bytes`, 3),
  },
  {
    short: 'In the matmul', chapter: 'concept', title: 'Fuse the small step into the matrix multiply',
    body: [
      `<p>Step four fused the two small operations with each other. A better partner is the matrix multiply beside them. The gate multiply must write its ${fmtMB(s.tensor)} result anyway. If SiLU runs inside that kernel, just before each value is stored, SiLU's own read and write disappear. Such work at the end of a multiply is called an <b>epilogue</b>.</p>`,
      `<p>PyTorch's ${VERSIONS.torchNew} blog describes its earlier, unfused CUTLASS kernels: "${say('epiWithout')}" Now: "${say('epiTriton')}"</p>`,
      `<p>Count the small work in one layer. Separate: ${s.epi.separate.passes} passes, ${fmtUs(s.epi.separate.smallS)}. Fused together: ${s.epi.together.passes} passes, ${fmtUs(s.epi.together.smallS)}. SiLU inside the gate multiply, the product inside the up multiply: ${s.epi.inside.passes} pass (up reads the SiLU result), ${fmtUs(s.epi.inside.smallS)}.</p>`,
      `<p>The MLP's three multiplies are ${s.epi.gflops.toFixed(1)} GFLOPs each, ${fmtUs(s.epi.threeS, 0)} together at the dense peak. So the small work falls ${times(s.epi.smallCut, 0)}, but the whole MLP gets only ${times(s.epi.mlpCut)} faster. The part you did not touch limits the gain. (Floors by our model, without SiLU's few FLOPs.)</p>`,
    ],
    callout: { kind: 'insight', text: 'Small work next to a compute-bound multiply can be made almost free. The multiply itself still takes its time.' },
    changes: [['-', `${s.epi.separate.passes} passes become ${s.epi.inside.passes}`]], metrics: chips('epilogue fusion', 'a fusing multiply', `MLP ${times(s.epi.mlpCut)} (floor)`),
    scene: () => tableCard('One layer, one chunk (floors)', [['small work', 14, 'start'], ['passes', 210, 'end'], ['time', 300, 'end'], ['whole MLP', 406, 'end']], [
      ['separate', String(s.epi.separate.passes), fmtUs(s.epi.separate.smallS), fmtUs(s.epi.separate.totalS, 0)],
      ['fused together', String(s.epi.together.passes), fmtUs(s.epi.together.smallS), fmtUs(s.epi.together.totalS, 0)],
      ['in the multiply', String(s.epi.inside.passes), fmtUs(s.epi.inside.smallS), fmtUs(s.epi.inside.totalS, 0)],
    ], 'one extra pass left', 2),
  },
  {
    short: 'First kernel', chapter: 'concept', title: 'A first Triton kernel: vector add',
    body: [
      `<p>${CMD.jit} marks a Python function as a Triton kernel. The tutorial's first one adds two vectors. A Triton <b>program</b> is one running copy of the kernel; each copy handles one block of the data. The tutorial's launch comment (SPMD means many copies of one program, each on different data): "${say('spmd')}" The comment inside the kernel: "${say('program')}"</p>`,
      `<p>The block of addresses is built in one line: ${code('offsets')} <code>tl.arange</code> gives the numbers zero up to the block size; adding the block's start gives that program's addresses. Then the guard: "${say('mask')}" with ${code('maskLine')} The tutorial passes tensors straight in: "${say('ptr')}"</p>`,
      `<p>The tutorial tests a vector of ${fmtInt(VEC.size)} values and launches it with blocks of ${fmtInt(VEC.block)}: ${code('launch')} The number of programs is ${FORMULA.grid}, where ceil rounds up: ${EXPR.grid} gives ${s.vec.programs} programs. The last one has only ${s.vec.last} real values, so ${fmtInt(s.vec.masked)} lanes (slots in a block with no data) are masked off. Our arithmetic on the tutorial's sizes.</p>`,
    ],
    callout: { kind: 'insight', text: 'A Triton kernel describes one block of data; the launch makes enough blocks to cover the vector.' },
    changes: [['+', 'one program per block, a mask for the tail']], metrics: chips('program', 'a mask for the tail', `${s.vec.programs} programs`),
    scene: () => tableCard('Vector add, tutorial sizes', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['values', fmtInt(VEC.size)],
      ['block', fmtInt(VEC.block)],
      ['programs', String(s.vec.programs)],
      ['masked lanes', fmtInt(s.vec.masked)],
    ], 'one program per block', 2),
  },
  {
    short: 'Bandwidth', chapter: 'concept', title: 'Why a vector add is a bandwidth test',
    body: [
      `<p>The tutorial reports speed as gigabytes per second: ${code('gbps')} The three is the three passes over the data: read x, read y, write the sum. Our reading: adding is so cheap next to those trips that the kernel's time is the time to move the bytes.</p>`,
      `<p>That gives a floor for the tutorial's biggest benchmark size (${code('benchSizes')}, so the top size is ${fmtInt(VEC.benchTop)} FP32 values): ${fmtMB(s.vec.bytes, 0)} moved, which at the H100's ${EXPR.bw} cannot take less than ${fmtMs(s.vec.s)} (${FORMULA.traffic}, our arithmetic). Our reading: a Triton kernel and PyTorch's own add should both land near that floor.</p>`,
      `<p>Our reading: this is why the first Triton kernel is not the goal. The goal is to remove trips that PyTorch makes between operations, as in steps three, four and five. A kernel that merely matches one operation gains nothing.</p>`,
    ],
    callout: { kind: 'tip', text: 'For a bandwidth-bound kernel, divide bytes by bandwidth and compare that floor with your measurement.' },
    changes: [['+', 'a floor to compare against']], metrics: chips('vector add', `${fmtMB(s.vec.bytes, 0)} moved`, `${fmtMs(s.vec.s)} floor`),
    scene: () => textCard('Vector add, top benchmark size', [
      'read x, read y, write the sum',
      `${fmtMB(s.vec.bytes, 0)} in three passes`,
      `${fmtMs(s.vec.s)} at the datasheet bandwidth`,
      'a floor, not a measurement',
    ], 'bytes over bandwidth'),
  },
  {
    short: 'Warps', chapter: 'concept', title: 'Coalesced loads: what a warp asks for',
    body: [
      `<p>A GPU runs threads in groups called <b>warps</b>: "${say('warpSize')}" The CUDA guide's rule for loads: "${say('coalesce')}" For recent cards: "${say('rule')}" A <b>transaction</b> here is one fetch of a ${SEG}-byte piece of memory.</p>`,
      `<p>The best case: "${say('simple')}" Our arithmetic: ${EXPR.warp}, and ${SEG}-byte pieces: that is ${s.strides[0].segs} pieces, all of it used. The order does not matter either: "${say('permuted')}"</p>`,
      `<p>So coalesced means: the ${WARP} threads of a warp ask for neighbouring addresses, so the card fetches as few pieces as it can. The guide ranks it first: "${say('priority')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'Count the pieces a warp touches; fewer pieces for the same data is better.' },
    changes: [['+', 'neighbouring threads, neighbouring addresses']], metrics: chips('warp load', `${s.strides[0].segs} pieces for ${WARP_BYTES} bytes`, 'all fetched bytes used'),
    scene: () => textCard('One warp, one load', [
      `${WARP} threads, one value each`,
      `${SEG}-byte pieces of memory`,
      'neighbouring addresses: few pieces',
      'scattered addresses: many pieces',
    ], 'few pieces, all used'),
  },
  {
    short: 'Strides', chapter: 'concept', title: 'Strides, rows and columns',
    body: [
      `<p>Now spread the addresses out. The guide: "${say('stride2')}" and "${say('strideMax')}" Its advice: "${say('avoid')}" Our count for ${WARP} threads that each read one FP32 value, with a stride of ${s.strides.map((x) => x.stride).join(', ')} values: ${s.strides.map((x) => `${x.segs} pieces (${pct(x.useful, 1)} useful)`).join('; ')}. Shifting a perfect read by one value costs ${s.offset} pieces (${pct(s.offsetUseful, 0)} useful): the guide says "${say('misaligned')}" for that.</p>`,
      `<p>The caution: pieces fetched is an upper bound on waste, because caches help. For the shifted copy kernel the guide measured on a V100 about nine tenths of full speed, where the pieces say four fifths, "${say('cache910')}" Our reading: count pieces first, then measure.</p>`,
      `<p>Where it bites in practice: a BF16 matrix stored row by row. A warp reading a row (${WARP} neighbouring values) touches ${s.bf16.row} pieces, all useful. A warp reading a column of a ${fmtInt(MAT.cols)}-wide matrix has addresses ${fmtInt(s.bf16.colStrideBytes)} bytes apart: ${s.bf16.col} pieces for ${WARP * MAT.bytes} useful bytes, ${pct(s.bf16.colUseful, 2)} useful. And random reads from a table of ${fmtInt(GATHER.table)} FP32 values touch about ${f2(s.gather)} pieces per warp in our seeded run (our simulation).</p>`,
    ],
    callout: { kind: 'warn', text: 'Let the fastest-changing thread index walk along the contiguous axis, not across rows.' },
    changes: [['~', 'column reads waste most of each piece']], metrics: chips('stride or column', `${s.bf16.col} pieces for ${WARP * MAT.bytes} bytes`, `${pct(s.bf16.colUseful, 2)} useful`),
    scene: () => barsCard('Useful share of fetched bytes', [
      { label: 'row read', v: s.bf16.rowUseful, text: pct(s.bf16.rowUseful, 0), color: COL.hit },
      { label: 'shifted', v: s.offsetUseful, text: pct(s.offsetUseful, 0), color: COL.hit },
      { label: 'stride', v: s.strides[1].useful, text: pct(s.strides[1].useful, 0), color: COL.mixed },
      { label: 'column read', v: s.bf16.colUseful, text: pct(s.bf16.colUseful, 2), color: COL.changed },
    ], 'a column wastes the pieces'),
  },
  {
    short: 'In Triton', chapter: 'concept', title: 'Coalescing when you write Triton',
    body: [
      `<p>In the vector-add kernel the addresses are ${code('offsets')} Inside one block they run one after another, so (our reading) neighbouring elements are neighbouring addresses and the loads are the good case above. The same shape appears in the fused softmax: it builds the addresses of one row from the row's start plus a run of column numbers, so each row is read along its contiguous axis.</p>`,
      `<p>The danger is writing an index that jumps. If a block's addresses step by a whole row length, you have rebuilt the column read. Our reading: Triton lets you write the pointers, so it does not stop you from writing bad ones. The Ultra-Scale Playbook is also frank about the limit: "${say('tritonLimit')}" Our reading of that page: shared-memory layout and scheduling inside an SM (one of the GPU's compute units) are what CUDA adds.</p>`,
      `<p>The Playbook's ladder from easy to flexible: PyTorch is easy but slow, torch.compile is easy and fast but not flexible, Triton is "${say('ladderTriton')}" and CUDA is "${say('ladderCuda')}" Lesson 3.7a compares the newer kernel languages that sit between the last two.</p>`,
    ],
    callout: { kind: 'tip', text: 'Before you run a Triton kernel, read each pointer line and ask which index changes fastest.' },
    changes: [['+', 'write contiguous offsets']], metrics: chips('pointer lines', 'a check by eye', 'good loads'),
    scene: () => textCard('The ladder', [
      'PyTorch: easy, slow',
      'torch.compile: easy, fast, less flexible',
      'Triton: harder, faster, more flexible',
      'CUDA: hardest, fastest, most flexible',
    ], 'go down only when needed'),
  },
  {
    short: 'Try order', chapter: 'concept', title: 'Start from compile, go down only when needed',
    body: [
      `<p>The Playbook's advice for a new kernel: start from compile, and read what it wrote. Set ${raw(CMD.logs)}; then "${say('logsOut')}" And: "${say('startFrom')}"</p>`,
      `<p>Compile has options. Hugging Face's docs: the default mode "${say('modeDefault')}" The reduce-overhead mode "${say('modeReduce')}" The max-autotune mode "${say('modeMax')}" PyTorch's own docstring adds a warning for reduce-overhead: "${say('noPromise')}" and describes it as "${say('cudaGraphs')}" (CUDA graphs: lesson 5.21).</p>`,
      `<p>One more option: ${raw(CMD.fullgraph)}. PyTorch: "${say('fullgraphDoc')}" Hugging Face: it "${say('graphBreak')}" A graph break is a point where the capture stops, for example at Python code it cannot trace. Without the flag, the docstring says "${say('discover')}" so some parts may run as normal PyTorch: check how many kernels you really got. A function can also be compiled again: "${say('recompile')}" The docstring sets a limit on how many compiled versions one frame keeps, "${say('fallback')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'Order: measure, compile, read the generated kernels, then write your own only if the bytes say there is room.' },
    changes: [['+', 'read the generated kernel first']], metrics: chips('compile modes', 'a long first call', 'a kernel to start from'),
    scene: () => textCard('When it does not help', [
      'a graph break splits the capture',
      'a guard failure compiles again',
      'reduce-overhead has no guarantee',
      'check the kernel count in the log',
    ], 'read the output code'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What to try, in order',
    body: [
      `<p>One: count bytes. Read plus write, divided by the datasheet bandwidth, is the floor (lesson 3.1). Two: if you measure far above it, put ${CMD.compile} on the function and look at the generated kernels. Three: if one operation still sits far above its floor, or the generated code reads a column where it should read a row, write or fix a Triton kernel and check its pointer lines.</p>`,
      `<p>What we did not do: no GPU, PyTorch or Triton run. Every byte count here is our arithmetic on counts printed by the tutorials and the CUDA guide; the Python cell on this page replays those counts and the warp-piece counts with plain loops. The sizes of the saving are floors, and a real run decides.</p>`,
      `<p>Next: which kernel language to choose when Triton is not enough (lesson 3.7a).</p>`,
    ],
    callout: { kind: 'tip', text: 'Bytes first, then compile, then a kernel: stop as soon as you are near the floor.' },
    changes: [['+', 'floor, compile, kernel']], metrics: chips('three steps', 'one experiment each', 'less guessing'),
    scene: () => textCard('From PyTorch to a kernel', [
      'count bytes, get the floor',
      'compile, read the kernels',
      'write a kernel for the gap',
      'check the loads are coalesced',
    ], 'floor, compile, kernel'),
  },
];

export const lesson = {
  id: 't3-pytorch-fast-kernel', number: '3.7', track: 'Track 3: One GPU', section: 'Lessons',
  title: 'From PyTorch to a fast kernel',
  summary: `What torch.compile and a first Triton kernel buy, counted as trips to memory on Qwen3-8B's gated MLP, and why a warp's coalesced loads decide a kernel's speed.`,
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '3.7a Which kernel language? Triton, CuTe, ThunderKittens, TileLang, cuTile', nextHref: '#/3.7a/1',
  metrics: [{ key: 'a', label: 'What' }, { key: 'b', label: 'Costs' }, { key: 'c', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why fusing saves memory trips', step: 3 },
    { text: 'What torch.compile does', step: 2 },
    { text: 'Read a first Triton kernel', step: 6 },
    { text: 'Count the pieces one warp touches', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t3-pytorch-fast-kernel.py', import.meta.url), 'The Triton tutorial\'s softmax counts, our gated-MLP counts (with the small steps apart, together, and inside the multiplies), the pieces one warp touches for strides, rows and columns, and the vector-add grid. Change the tokens, the width or the stride and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t3-pytorch-fast-kernel/math.js'),
  },
};
