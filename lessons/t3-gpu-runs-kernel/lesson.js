// Lesson 3.5a: how a GPU runs a kernel. Every fact comes from ./math.js; no number is typed here
// (tests/check-t3-gpu-runs-kernel.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, HW, DEMO, H100, M, SOURCES, CHECKED, WORK, DEEPER, fmtInt, fmtMs, pct, f1, times,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (a, b, c) => ({ a: metric(a, 'what it is'), b: metric(b, 'what to check'), c: metric(c, 'what you get') });
const r = s.rows;

const steps = [
  {
    short: 'The question', chapter: 'problem', title: 'The same maths can be fast or slow',
    body: [
      `<p>Lesson 3.5 gave a floor: reading the Qwen3-8B weights once takes at least ${fmtMs(s.readW)} on an H100 SXM (${EXPR.readW}, floors by our model). A real program can only be slower than a floor. This lesson is about why it often is, and how the way a program is laid out on the GPU decides how close it gets.</p>`,
      `<p>A <b>kernel</b> is one small function that the GPU runs on thousands of <b>threads</b> at once. A thread is one copy of that function, with its own index. Every program in this track, from a matrix multiply to FlashAttention, is built from kernels.</p>`,
      `<p>We will meet five ideas in order: blocks and warps (who runs where), occupancy (how the GPU hides waiting), divergence (threads that disagree), coalescing (how loads are grouped) and shared memory (a small fast scratchpad). Each one has a number we can compute. We ran no GPU for this lesson; all of it is arithmetic on rules the vendor documents.</p>`,
    ],
    callout: { kind: 'insight', text: 'The floor says what the hardware allows. The layout of threads and loads decides how much of it you get.' },
    changes: [['+', `floor: ${fmtMs(s.readW)} per weight read`]], metrics: chips('many threads', 'floor vs layout', fmtMs(s.readW)),
    scene: () => textCard('A kernel on the GPU', [
      'one function, thousands of threads',
      'threads grouped into blocks',
      'blocks placed on SMs',
      'loads grouped per warp',
    ], 'same maths, different speed'),
  },
  {
    short: 'Threads and blocks', chapter: 'concept', title: 'Threads, blocks and the grid',
    body: [
      `<p>You launch a kernel with a <b>grid</b> of <b>blocks</b>, and each block holds a number of threads (written ${raw(CMD.launch)}). A block is a group of threads that can cooperate and share a fast memory. Each thread finds its own piece of work from its index. NVIDIA's guide shows the usual line: "${say('index')}" That is: block number times block size, plus the thread's place in its block.</p>`,
      `<p>The Hopper blog says the hierarchy now reads "${say('hierarchy')}" A <b>cluster</b> is a new level above the block: "${say('cluster')}". We do not need clusters here.</p>`,
      `<p>There is a limit on the block. The blog's table of per-SM limits gives, for the H100: "${say('blockSize')}". So a block is at most ${fmtInt(HW.maxBlockThreads)} threads.</p>`,
    ],
    callout: { kind: 'tip', text: 'A thread works out its job from two numbers: which block it is in, and where it sits in the block.' },
    changes: [['+', 'grid, block, thread']], metrics: chips('grid of blocks', 'index per thread', `${fmtInt(HW.maxBlockThreads)} threads max`),
    scene: () => tableCard('The levels of the hierarchy', [['level', 14, 'start'], ['what it is', 406, 'end']], [
      ['grid', 'all blocks of one launch'],
      ['cluster', 'blocks run together (H100)'],
      ['block', `up to ${fmtInt(HW.maxBlockThreads)} threads`],
      ['thread', 'one copy of the kernel'],
    ], 'work from the index', 2),
  },
  {
    short: 'Warps and SMs', chapter: 'concept', title: 'Blocks sit on SMs; threads run in warps',
    body: [
      `<p>A block is handed to one <b>SM</b> (streaming multiprocessor, one of the GPU's many small processors). The blog says: "${say('sms')}" Inside an SM the hardware runs threads in fixed groups called <b>warps</b>. The guide describes the style: "${say('simt')}": one instruction is issued for the whole warp, and each of its threads applies it to its own data.</p>`,
      `<p>The warp size and the per-SM limits are in the blog's table of per-SM limits: "${say('table4')}". So a warp is ${HW.warp} threads, one SM can hold up to ${HW.maxWarpsSm} warps (${fmtInt(HW.maxThreadsSm)} threads) at once, and up to ${HW.maxBlocksSm} blocks.</p>`,
      `<p>Our arithmetic: ${EXPR.resident} = ${fmtInt(s.residentThreads)} threads can be resident on the whole card at one time, ${fmtInt(s.residentWarps)} warps. The guide's tip follows from the warp: "${say('multiple32')}" A block of ${DEMO.block} threads is ${s.warpsPerBlock} warps with none left over.</p>`,
    ],
    callout: { kind: 'insight', text: 'A warp is the unit the hardware really schedules: the same instruction for every thread in it.' },
    changes: [['+', `warp = ${HW.warp} threads`]], metrics: chips(`warp = ${HW.warp} threads`, 'block size multiple', `${fmtInt(s.residentThreads)} resident`),
    scene: () => tableCard('Limits per SM (H100)', [['limit', 14, 'start'], ['value', 406, 'end']], [
      ['threads per warp', `${HW.warp}`],
      ['warps per SM', `${HW.maxWarpsSm}`],
      ['threads per SM', fmtInt(HW.maxThreadsSm)],
      ['blocks per SM', `${HW.maxBlocksSm}`],
      ['SMs on the card', `${H100.sms}`],
    ], `${fmtInt(s.residentThreads)} threads at once`, 4),
  },
  {
    short: 'Enough blocks', chapter: 'concept', title: 'A launch that is too small leaves SMs idle',
    body: [
      `<p>The guide says: "${say('moreBlocks')}" Here is why it matters for our model. Take one token's hidden vector: ${fmtInt(DEMO.hidden)} numbers (the Qwen3-8B config, lesson 5.7). A small kernel, say a normalisation or a residual add, gives one number to each thread. With ${DEMO.block} threads per block (our choice), ${FORMULA.blocks} gives ${EXPR.blocks} = ${s.grid.blocks} blocks.</p>`,
      `<p>The H100 SXM has ${H100.sms} SMs. If each block lands on its own SM, ${s.grid.blocks} SMs work and ${s.grid.idle} sit idle: at most ${pct(s.grid.busy, 1)} of the card is in use (our arithmetic, assuming one block per SM; the hardware may place several blocks on one SM, which is no better).</p>`,
      `<p>Such a kernel is tiny and short, so it does not take long, but it cannot use the card's bandwidth either. This is one reason a decode step is made of many small kernels that cost time of their own, and why lesson 3.6 fuses them.</p>`,
    ],
    callout: { kind: 'warn', text: 'Fewer blocks than SMs means some SMs have nothing to do. Count blocks before you count anything else.' },
    changes: [['~', `${s.grid.blocks} blocks on ${H100.sms} SMs`]], metrics: chips(`${s.grid.blocks} blocks`, `more than ${H100.sms} SMs?`, `${pct(s.grid.busy, 1)} busy at most`),
    scene: () => barsCard('Blocks vs SMs for one hidden vector', [
      { label: 'blocks', v: s.grid.blocks, text: fmtInt(s.grid.blocks), color: COL.own },
      { label: 'SMs', v: H100.sms, text: fmtInt(H100.sms), color: COL.hit },
    ], `${pct(s.grid.busy, 1)} of SMs busy`),
  },
  {
    short: 'Latency hiding', chapter: 'concept', title: 'Many warps hide the waiting',
    body: [
      `<p>Global memory is slow to answer: "${say('hundreds')}". A GPU does not wait idly. When one warp is waiting, the SM switches to another warp that is ready. The guide says: "${say('hideGlobal')}" and, of short arithmetic waits, "${say('hidden')}"</p>`,
      `<p>That only works if there are other warps to run. The guide defines the measure: "${say('occupancy')}" Occupancy is limited by what each block uses. Take a block of ${DEMO.tile} by ${DEMO.tile} threads, which is ${fmtInt(s.occ.tileThreads)} threads. Our arithmetic from that table: ${fmtInt(HW.maxThreadsSm)} ÷ ${fmtInt(s.occ.tileThreads)} gives ${s.occ.byThreads} blocks by thread count. Two tiles of ${fmtInt(s.occ.tileOne)} bytes each need ${fmtInt(s.occ.tileBytes)} bytes of shared memory per block, so ${H100.smemKB} KB would allow ${s.occ.bySmem}. The smaller number wins: ${s.occ.resident} blocks, ${s.occ.warpsActive} of ${HW.maxWarpsSm} warps, occupancy ${pct(s.occ.share)}.</p>`,
      `<p>Registers also count. The guide says "${say('full')}" (that line is about the V100; the table of per-SM limits gives the same ${fmtInt(HW.regsSm)} registers per SM and ${fmtInt(HW.maxThreadsSm)} threads for the H100, so our arithmetic ${fmtInt(HW.regsSm)} ÷ ${fmtInt(s.occ.resident * s.occ.tileThreads)} = ${s.occ.regs} is the same). And more occupancy is not always better: "${say('occBlocks')}".</p>`,
    ],
    callout: { kind: 'tip', text: 'Latency is hidden by having other warps ready. Registers, shared memory and block size decide how many are.' },
    changes: [['+', `${s.occ.warpsActive} of ${HW.maxWarpsSm} warps resident`]], metrics: chips('active ÷ max warps', 'what limits blocks', `${pct(s.occ.share)} occupancy`),
    scene: () => tableCard('Blocks that fit on one SM', [['limit', 14, 'start'], ['blocks', 406, 'end']], [
      ['by threads', `${s.occ.byThreads}`],
      ['by shared memory', `${s.occ.bySmem}`],
      ['by block count', `${HW.maxBlocksSm}`],
      ['resident (smallest)', `${s.occ.resident}`],
    ], `${pct(s.occ.share)} occupancy`, 3),
  },
  {
    short: 'Divergence', chapter: 'concept', title: 'Threads in a warp that disagree',
    body: [
      `<p>Because a warp issues one instruction at a time, an <code>if</code> is a problem when its threads split. The guide: "${say('diverge')}" and then "${say('serial')}" So a warp that splits runs both sides, one after the other, with part of its threads idle each time.</p>`,
      `<p>It depends on which threads split. Take a block of ${fmtInt(s.div.threads)} threads, which is ${s.div.warps} warps (our demo). If the test is "thread number is even", every warp has even and odd threads: ${s.div.parity} of ${s.div.warps} warps diverge. If the test is "warp number is even", all ${HW.warp} threads of a warp agree: ${s.div.aligned} diverge. The guide gives this second case: "${say('aligned')}"</p>`,
      `<p>Our reading: for a transformer, most kernels have no thread-dependent branches in the main loop, so divergence is a smaller worry than loads. It shows up at edges, like the last partial block, and in code that picks tokens or experts per thread.</p>`,
    ],
    callout: { kind: 'tip', text: 'Branch on something every thread of a warp shares, such as the warp number, not on the thread number.' },
    changes: [['~', `${s.div.parity} → ${s.div.aligned} divergent warps`]], metrics: chips('split branch in a warp', 'whole warps agree?', `${s.div.aligned} divergent`),
    scene: () => barsCard(`Divergent warps out of ${s.div.warps}`, [
      { label: 'thread even', v: s.div.parity, text: fmtInt(s.div.parity), color: COL.changed },
      { label: 'warp even', v: Math.max(s.div.aligned, 0.001), text: fmtInt(s.div.aligned), color: COL.hit },
    ], 'branch on the warp'),
  },
  {
    short: 'Coalescing', chapter: 'concept', title: 'Coalesced loads: one warp, as few transactions as possible',
    body: [
      `<p>A load by a warp is one request for ${HW.warp} addresses. The guide: "${say('coalesce')}" For modern cards the rule is: "${say('rule')}" A <b>transaction</b> here is one ${HW.sectorBytes}-byte piece of memory; we call it a sector.</p>`,
      `<p>The best case is the guide's own: "${say('fourTx')}" Our arithmetic: ${HW.warp} threads × ${DEMO.fp32} bytes = ${s.guide.bytesPerWarp} bytes, in ${s.guide.coalesced} sectors of ${HW.sectorBytes} bytes, every byte used. Our small counting function gives ${s.guide.coalesced}, and ${s.guide.misaligned} when the row starts one word late, which matches the guide: "${say('misaligned')}".</p>`,
      `<p>The rule: neighbouring threads should read neighbouring words. Our reading, for a weight matrix stored row by row: if neighbouring threads each take a different row of it, their loads are a whole row apart and are not coalesced; if neighbouring threads take neighbouring columns of the same row, their loads are adjacent and are. How each Qwen3-8B matrix is stored decides which case you have. That is a pure layout question, with no change to the maths.</p>`,
    ],
    callout: { kind: 'insight', text: 'Neighbouring threads, neighbouring addresses. Then the warp\'s load is as few sectors as it can be.' },
    changes: [['+', `${s.guide.coalesced} sectors for a clean warp load`]], metrics: chips(`${HW.sectorBytes}-byte sector`, 'adjacent addresses', `${s.guide.coalesced} sectors, all used`),
    scene: () => tableCard(`One warp, ${DEMO.fp32}-byte words`, [['pattern', 14, 'start'], ['sectors', 406, 'end']], [
      ['adjacent words', `${s.guide.coalesced}`],
      ['start one word late', `${s.guide.misaligned}`],
      [`stride of ${r[1].stride}`, `${s.guide.stride2}`],
      [`stride of ${DEMO.tile}`, `${s.guide.stride32}`],
    ], 'count the sectors', 0),
  },
  {
    short: 'Strided reads', chapter: 'concept', title: 'What a stride costs the weight read',
    body: [
      `<p>The guide, for floats on a Tesla V100, on a stride of two: "${say('stride2')}" and "${say('stride2eff')}" Also: "${say('fullFetch')}" for any piece of which only a few words were asked. And as strides grow: "${say('stride32')}" Its conclusion: "${say('avoid')}"</p>`,
      `<p>Now put Qwen3-8B on it. The weights are BF16, ${DEMO.bf16} bytes each. Our counting function, from the guide's rule, gives for a warp with a stride of ${r[0].stride}, ${r[1].stride}, ${r[2].stride}, ${r[3].stride} and ${r[4].stride} words: ${r.map((x) => `${x.sectors}`).join(', ')} sectors; the share of moved bytes that are used is ${r.map((x) => pct(x.eff, 2)).join(', ')}.</p>`,
      `<p>If the bytes moved set the time, the ${fmtMs(s.readW)} weight read becomes ${r.map((x) => fmtMs(x.readS)).join(', ')} (${FORMULA.time}). Floors by our model: real caches and reuse between warps may soften this (our reading; we did not measure it), so read these as the size of the risk and not as a prediction. The guide's own bandwidth figures are for a V100, not an H100. The lesson stands: a layout choice can cost a factor of ${f1(s.worst.readS / s.readW)} on a bandwidth-bound read.</p>`,
    ],
    callout: { kind: 'warn', text: 'Memory-bound work is paid in bytes moved, not bytes wanted. A stride makes you move bytes you do not use.' },
    changes: [['~', `${fmtMs(s.readW)} → up to ${fmtMs(s.worst.readS)}`]], metrics: chips('stride between threads', 'bytes used ÷ moved', `${pct(s.worst.eff, 1)} at worst here`),
    scene: () => barsCard('Qwen3-8B weight read by stride', r.map((x, i) => ({ label: `stride ${x.stride}`, v: x.readS, text: fmtMs(x.readS), color: i === 0 ? COL.hit : COL.changed })), 'bytes moved decide'),
  },
  {
    short: 'Shared memory', chapter: 'concept', title: 'Shared memory: a scratchpad for the block',
    body: [
      `<p><b>Shared memory</b> is a small memory on each SM that all threads of a block can read and write. The guide: "${say('smemFast')}" The blog's table for the H100: "${say('smemSize')}".</p>`,
      `<p>It does two jobs. First, reuse. In a tiled matrix multiply each block loads a tile once and uses it many times. The guide: "${say('onlyOnce')}" Our arithmetic: take a product of two square matrices, each ${fmtInt(s.tile.naive)} by ${fmtInt(s.tile.naive)} (the hidden size). A naive kernel reads each element of an input matrix ${fmtInt(s.tile.naive)} times from global memory; with tiles of ${s.tile.reuse} by ${s.tile.reuse}, ${fmtInt(s.tile.tiled)} times. That is ${s.tile.reuse} times fewer global reads. Second, fixing loads: "${say('sharedFix')}"</p>`,
      `<p>Threads in a block must wait for each other before using a tile that others wrote. The guide says why: "${say('syncNeeded')}" In code that is the call ${raw(CMD.syncthreads)}, and the tile is declared with ${raw(CMD.shared)}. Reuse is the point of lesson 3.6: FlashAttention keeps its working tiles on chip so that they are not written to HBM and read again.</p>`,
    ],
    callout: { kind: 'insight', text: 'Shared memory pays when a loaded value is used many times, or when it lets global loads be coalesced.' },
    changes: [['+', `${s.tile.reuse}× fewer global reads`]], metrics: chips('on-chip scratchpad', 'reuse count', `${times(s.tile.reuse)} fewer reads`),
    scene: () => barsCard('Global reads per element, matrix multiply', [
      { label: 'naive', v: s.tile.naive, text: fmtInt(s.tile.naive), color: COL.changed },
      { label: 'tiled', v: s.tile.tiled, text: fmtInt(s.tile.tiled), color: COL.hit },
    ], `${times(s.tile.reuse)} fewer`),
  },
  {
    short: 'Bank conflicts', chapter: 'concept', title: 'Shared memory has banks: a column read can serialise',
    body: [
      `<p>Shared memory is split into <b>banks</b>, so that a warp can read many words in one go. The guide: "${say('banks')}" And the cost of a clash: "${say('conflict')}" One exception is a broadcast: "${say('broadcast')}", where no clash happens.</p>`,
      `<p>Our counting function, from the rule that successive words go to successive banks: a warp reading along a row (stride ${s.banks.row}) has a conflict degree of ${s.banks.row}, so no conflict. Reading a column of a ${DEMO.tile} by ${DEMO.tile} tile means a stride of ${DEMO.tile} words, and the degree is ${s.banks.column}: the guide's "${say('sameBank')}". (The guide's example writes a column while copying a tile; reading a column is the same pattern, our reading.) The read takes ${s.banks.column} turns instead of one.</p>`,
      `<p>The fix: "${say('pad')}". A row of ${DEMO.tile + 1} words makes the column stride ${DEMO.tile + 1}, and the degree falls to ${s.banks.padded}. Cost: ${fmtInt(s.banks.padBytes)} bytes per tile instead of ${fmtInt(s.banks.plainBytes)}, ${pct(s.banks.padCost, 1)} more (our arithmetic).</p>`,
    ],
    callout: { kind: 'tip', text: 'If a warp reads a column from a tile, pad the rows by one word.' },
    changes: [['~', `${s.banks.column}-way → ${s.banks.padded}-way`]], metrics: chips(`${HW.banks} banks`, 'column stride', `${s.banks.padded}-way after padding`),
    scene: () => tableCard('Conflict degree in the tile', [['access', 14, 'start'], ['degree', 406, 'end']], [
      ['row, stride one', `${s.banks.row}`],
      ['stride of two', `${s.banks.pairs}`],
      [`column, stride ${DEMO.tile}`, `${s.banks.column}`],
      [`padded, stride ${DEMO.tile + 1}`, `${s.banks.padded}`],
    ], 'pad by one word', 2),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'Five checks on any kernel',
    body: [
      `<p>One: blocks. Are there more blocks than SMs (${H100.sms} on this card), with a block size that is a multiple of ${HW.warp}? Two: occupancy. Do registers and shared memory leave enough warps to hide the waiting? Three: divergence. Do all threads of a warp take the same side of each branch? Four: coalescing. Do neighbouring threads read neighbouring words? Five: shared memory. Is each value reused, and is a column read padded?</p>`,
      `<p>For Qwen3-8B on one H100 SXM the floor stays ${fmtMs(s.readW)} for one weight read. The layout can only move you away from it, up to ${f1(s.worst.readS / s.readW)} times worse in our worst stride. These are floors and counts by our model; we ran no GPU, so none of it is a measurement.</p>`,
      `<p>Next: fusion and FlashAttention (lesson 3.6), which use shared memory and registers to cut trips to HBM. Lesson 3.7 shows how Triton writes these layouts for you.</p>`,
    ],
    callout: { kind: 'tip', text: 'Blocks, occupancy, divergence, coalescing, reuse. Check them in that order, then call the profiler.' },
    changes: [['+', 'five checks before blaming the maths']], metrics: chips('five checks', 'launch, loads, reuse', 'close to the floor'),
    scene: () => textCard('Kernel checklist', [
      'blocks: more than SMs, size a multiple of the warp',
      'occupancy: enough warps resident',
      'divergence: warps agree on every branch',
      'coalescing: neighbours read neighbours',
      'shared memory: reuse it, pad the columns',
    ], 'layout sets the speed'),
  },
];

export const lesson = {
  id: 't3-gpu-runs-kernel', number: '3.5a', track: 'Track 3: One GPU', section: 'Lessons',
  title: 'How a GPU runs a kernel: threads, warps and shared memory',
  summary: `What blocks, warps, occupancy, coalesced loads and shared memory mean on an H100, with counts you can reproduce for a Qwen3-8B weight read.`,
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '3.6 Fusion and FlashAttention', nextHref: '#/3.6/1',
  metrics: [{ key: 'a', label: 'What' }, { key: 'b', label: 'Check' }, { key: 'c', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Threads, blocks, warps and SMs', step: 3 },
    { text: 'Occupancy and divergence', step: 5 },
    { text: 'Coalesced loads and what a stride costs', step: 8 },
    { text: 'Shared memory and bank conflicts', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t3-gpu-runs-kernel.py', import.meta.url), 'Sectors per warp, the strided Qwen3-8B weight read, launch size, occupancy, divergence and bank conflicts. Change the strides or the block size and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t3-gpu-runs-kernel/math.js'),
  },
};
