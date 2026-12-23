// Lesson 3.1: reading a GPU datasheet. Every fact comes from ./math.js; no number is typed here
// (tests/check-t3-reading-gpu-datasheet.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, H100, BLOG, CARDS, M, SOURCES, CHECKED, WORK, DEEPER, fmtInt, fmtMs, fmtUs, tf, times, pct, f1,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (a, b, c) => ({ a: metric(a, 'what it is'), b: metric(b, 'what to check'), c: metric(c, 'what you get') });
const GBs = (x) => fmtInt(x);
const c4 = s.cards;

const steps = [
  {
    short: 'The question', chapter: 'problem', title: 'Two numbers on a page. Which one limits Qwen3-8B?',
    body: [
      `<p>NVIDIA's H100 page lists, for the SXM card, a BF16 Tensor Core rate of ${tf(H100.bf16s)} and a memory bandwidth of ${H100.bwTBs} TB/s. A <b>datasheet</b> is that kind of table: peak numbers a chip can reach in its best case. Peak means a ceiling, not what a program gets.</p>`,
      `<p>We read it with one example for this whole track: Qwen3-8B in BF16 (two bytes per number) on one H100 SXM, the same setup as lesson 5.12. We ask three things. What does each row mean? Which rows apply to this model? And which row decides how fast one token comes out?</p>`,
      `<p>Hardware names first. <b>HBM</b> is the GPU's main memory. <b>L2</b>, <b>shared memory</b> and <b>registers</b> are smaller, faster memories on the chip. <b>Tensor cores</b> are the units that do matrix multiplies. "With sparsity" is a star on some rows. We take them one at a time.</p>`,
    ],
    callout: { kind: 'insight', text: 'A datasheet gives ceilings. Reading it means knowing which ceiling your job hits first.' },
    changes: [['+', 'one card, one model, one question']], metrics: chips('peak numbers', 'card and footnote', 'a speed limit'),
    scene: () => tableCard('Two rows of the page (H100 SXM)', [['row', 14, 'start'], ['value', 406, 'end']], [
      ['BF16 Tensor Core*', tf(H100.bf16s)],
      ['GPU Memory', `${H100.memGB} GB`],
      ['Memory bandwidth', `${H100.bwTBs} TB/s`],
      ['Power (TDP)', `up to ${H100.tdpW} W`],
    ], 'which row limits it?', 0),
  },
  {
    short: 'The page', chapter: 'concept', title: 'The table has two columns: pick yours',
    body: [
      `<p>The Product Specifications table has an H100 SXM column and an H100 NVL column. The page's own form-factor row reads "${say('formRow')}". The two columns differ in memory and bandwidth, where the page reads "${say('memRow')}", and in power, where it reads "${say('tdpRow')}".</p>`,
      `<p>So the first rule is boring and strict: write the exact card beside every number. In this course "H100" means the SXM card with ${H100.memGB} GB, and its bandwidth is ${H100.bwTBs} TB/s. The NVL card would give different floors.</p>`,
      `<p>Nameplate memory is not what you can use. The ${H100.memGB} GB on the page shows up in ${raw(CMD.smi)} as a slightly different count; lesson 5.7 uses the count the driver reports.</p>`,
    ],
    callout: { kind: 'tip', text: 'Same chip name, different column, different numbers. Pick the column, then copy.' },
    changes: [['+', 'card = SXM column']], metrics: chips('two columns', 'SXM or NVL', `${H100.memGB} GB, ${H100.bwTBs} TB/s`),
    scene: () => tableCard('Same page, two cards', [['row', 14, 'start'], ['SXM', 290, 'end'], ['NVL', 406, 'end']], [
      ['memory', `${H100.memGB} GB`, `${H100.nvlMemGB} GB`],
      ['bandwidth', `${H100.bwTBs} TB/s`, `${H100.nvlBwTBs} TB/s`],
    ], 'choose your column', 0),
  },
  {
    short: 'Sparsity', chapter: 'concept', title: '"With sparsity" doubles the number',
    body: [
      `<p>Look at the footnote: "${say('star')}". It sits under the Tensor Core rows: ${say('bf16Row')}; ${say('fp8Row')}. The first value is the SXM card. NVIDIA's Hopper blog post says what the star does: "${say('sparsityDouble')}".</p>`,
      `<p>So the dense rate is half of the starred one (${FORMULA.dense}, our arithmetic). For BF16: ${EXPR.dense}. The FP64 and FP32 rows have no star, so they are plain peaks.</p>`,
      `<p>Dense is what an ordinary model gets. Lesson 5.12's floor already uses ${tf(s.dense.bf16)}; this lesson shows where it comes from. Quoting the starred number as "the H100's speed" overstates it by a factor of two for a dense model.</p>`,
    ],
    callout: { kind: 'warn', text: 'A starred number is a sparse number. For a normal model, halve it.' },
    changes: [['~', `${fmtInt(H100.bf16s)} → ${f1(s.dense.bf16)} dense`]], metrics: chips('star = sparse', 'halve for dense', `${f1(s.dense.bf16)} teraFLOPS`),
    scene: () => tableCard('Page vs dense (our arithmetic)', [['format', 14, 'start'], ['page', 270, 'end'], ['dense', 406, 'end']], [
      ['BF16', fmtInt(H100.bf16s), f1(s.dense.bf16)],
      ['FP8', fmtInt(H100.fp8s), fmtInt(s.dense.fp8)],
      ['TF32', fmtInt(H100.tf32s), f1(s.dense.tf32)],
    ], 'halve the star', 0),
  },
  {
    short: 'What sparse is', chapter: 'concept', title: 'What the sparse rate needs',
    body: [
      `<p>The sparse rate is not free. It needs weights in a fixed pattern, called ${raw(CMD.pattern)} ("two of four"): the paper defines it as a pattern where "${say('twoFour')}" Then, in the paper's words: "${say('twoX')}"</p>`,
      `<p>Our toy makes the rule concrete. ${s.toy.vals.length} whole numbers from a seeded generator; in each group of four we keep the two largest in size and zero the other two. The first group, ${s.toy.before}, becomes ${s.toy.after}. Half the values are kept; they hold ${pct(s.toy.mass)} of the total size in this toy. Real networks are pruned and then trained again to win the loss back: the paper describes "${say('retrain')}"</p>`,
      `<p>Our reading: a published dense checkpoint like Qwen3-8B has not been pruned to this pattern (its config has no such setting), so the starred rows do not apply to it. We use the dense row.</p>`,
    ],
    callout: { kind: 'insight', text: 'The sparse rate only applies to weights that were pruned to the pattern, and then trained to keep their quality.' },
    changes: [['+', `a pattern: keep ${s.toy.kept} of ${s.toy.vals.length}`]], metrics: chips(`pattern ${CMD.pattern}`, 'is the model pruned?', 'use the dense row'),
    scene: () => barsCard('Toy: size kept by the pattern', [
      { label: 'values kept', v: s.toy.keepShare, text: pct(s.toy.keepShare), color: COL.own },
      { label: 'size kept', v: s.toy.mass, text: pct(s.toy.mass), color: COL.hit },
    ], 'half the values'),
  },
  {
    short: 'Tensor cores', chapter: 'concept', title: 'Tensor cores: the fast lane for matrix maths',
    body: [
      `<p>The Hopper blog defines them: "${say('tensorDef')}" (MMA means multiply and accumulate.) On the SMs the blog says: "${say('sms')}" An SM (streaming multiprocessor) is one of the GPU's many small processors. On the tensor cores it says: "${say('tensorCount')}".</p>`,
      `<p>Our arithmetic: ${tf(s.dense.bf16)} spread over ${H100.tensorTotal} tensor cores is about ${f1(s.perTensor)} teraFLOPS each. The page's plain FP32 row is ${tf(H100.fp32)}, so the dense BF16 tensor rate is ${times(s.lane)} the plain FP32 rate. Our reading: work that is not a matrix multiply, such as a softmax or a layer norm, does not get that fast lane.</p>`,
      `<p>That is why a model's speed depends on the share of its time spent in matrix multiplies, and why lesson 3.5 will ask whether each operation is memory-bound or compute-bound. Our reading: for the weights of Qwen3-8B, almost all the maths is matrix multiplies.</p>`,
    ],
    callout: { kind: 'insight', text: 'The big compute number belongs to matrix multiplies on tensor cores, not to all code on the GPU.' },
    changes: [['+', `${times(s.lane)} over plain FP32`]], metrics: chips(`${H100.sms} SMs`, 'a matrix multiply?', `${times(s.lane)} fast lane`),
    scene: () => tableCard('Peak rates (SXM page)', [['unit', 14, 'start'], ['teraFLOPS', 406, 'end']], [
      ['BF16 tensor, dense', f1(s.dense.bf16)],
      ['FP64 tensor', fmtInt(H100.fp64Tensor)],
      ['FP32 plain', fmtInt(H100.fp32)],
      ['FP64 plain', fmtInt(H100.fp64)],
    ], `${times(s.lane)} fast lane`, 0),
  },
  {
    short: 'HBM', chapter: 'concept', title: 'HBM: big, off the chip, and always read again',
    body: [
      `<p>HBM stands for high-bandwidth memory. The Hopper blog traces it back (this line is about the HBM2 generation): "${say('hbmName')}" For the SXM card the blog says: "${say('hbmStacks')}". It also names the place in the hierarchy: "${say('hierarchy')}"</p>`,
      `<p>Our arithmetic with the page's ${H100.bwTBs} TB/s: reading all ${H100.memGB} GB takes ${EXPR.readAll} = ${fmtMs(s.readAll)}. Qwen3-8B's weights are ${f1(s.weightsGB)} GB (its safetensors index, lesson 5.7). One pass over them: ${EXPR.readW} = ${fmtMs(s.readW)}.</p>`,
      `<p>The maths for one token at the dense BF16 rate takes ${fmtUs(s.compute1)}. So the read is about ${times(s.ratio)} longer than the maths. Decoding one chat is limited by memory, not by tensor cores. All of these are floors by our model: peaks from the page, nothing measured here.</p>`,
    ],
    callout: { kind: 'insight', text: 'For one chat, the weights must be read from HBM for every token. That read, not the maths, sets the floor.' },
    changes: [['+', `${fmtMs(s.readW)} to read the weights`]], metrics: chips('off-chip DRAM', 'bytes ÷ bandwidth', fmtMs(s.readW)),
    scene: () => barsCard('One token, floors by our model', [
      { label: 'read weights', v: s.readW, text: fmtMs(s.readW), color: COL.changed },
      { label: 'the maths', v: s.compute1, text: fmtUs(s.compute1), color: COL.hit },
    ], `${times(s.ratio)} longer`),
  },
  {
    short: 'On-chip', chapter: 'concept', title: 'L2, shared memory, registers: fast but small',
    body: [
      `<p>Closer to the maths there are three smaller memories. The Hopper blog's table gives: "${say('l2Table')}" (A100, H100 SXM, H100 PCIe), "${say('smemTable')}", and "${say('regTable')}". The CUDA guide ranks them: "${say('latencyOrder')}" and says "${say('smemOnChip')}".</p>`,
      `<p>Reading HBM is slow in time as well as in bandwidth: the same guide notes "${say('hundreds')}". The L2 cache exists to save those trips; the blog says it is for "${say('l2Why')}"</p>`,
      `<p>Our arithmetic, taking MB as a million bytes: Qwen3-8B's weights are ${times(s.weightsPerL2)} the size of the ${H100.l2MB} MB L2. Across the card, registers add up to ${fmtInt(s.regTotalKB)} KB and shared memory to at most ${fmtInt(s.smemTotalKB)} KB (${H100.sms} SMs times the per-SM size). Every on-chip memory is tiny beside ${f1(s.weightsGB)} GB, so each token streams the weights from HBM. What fits on-chip is a small tile of work at a time (lesson 3.6 shows how FlashAttention exploits that).</p>`,
    ],
    callout: { kind: 'tip', text: 'Small and close is fast, big and far is slow. A model larger than the L2 is read from HBM again every step.' },
    changes: [['+', 'four levels: registers, shared, L2, HBM']], metrics: chips('on the chip', 'does it fit?', `${times(s.weightsPerL2)} too big for L2`),
    scene: () => tableCard('Where data lives (H100 SXM)', [['level', 14, 'start'], ['size', 406, 'end']], [
      ['registers / SM', `${H100.regKB} KB`],
      ['shared memory / SM', `up to ${H100.smemKB} KB`],
      ['L2 cache', `${H100.l2MB} MB`],
      ['HBM', `${H100.memGB} GB`],
    ], 'fast and small to big', 3),
  },
  {
    short: 'The ratio', chapter: 'concept', title: 'Dividing the two peaks',
    body: [
      `<p>Divide the dense compute rate by the memory bandwidth and you get how many operations a GPU can do while it moves one byte: ${EXPR.ridge} = ${f1(s.ridge)} FLOPs per byte (${FORMULA.ridge}). That is the ratio between the two peaks. A job that does fewer operations per byte than this waits for memory; a job that does more waits for the tensor cores. Lesson 3.5 builds the full picture (the roofline).</p>`,
      `<p>Our arithmetic: decoding one token in BF16 does about two operations per parameter and reads two bytes per parameter, so one operation per byte, far below ${f1(s.ridge)}. More chats at once reuse the same weight read. In the step-floor model of lesson 5.12 (weights only, no cache), the maths first takes longer than the read at ${fmtInt(s.ridgeTokens)} tokens in one step. That is a little above the plain ratio. Our reading: that model counts maths only in the layers and leaves both vocabulary tables out, so it does maths on fewer weights than it reads. Our arithmetic, not a measurement.</p>`,
      `<p>With the cache read added at the course's example chat, one plain step floors at ${fmtMs(s.plain)}: the number used in lessons 5.12 to 5.29. It is built from this page's two peak numbers.</p>`,
    ],
    callout: { kind: 'insight', text: 'One chat is far on the memory side. Batching moves work toward the compute side.' },
    changes: [['+', `${f1(s.ridge)} FLOPs per byte`]], metrics: chips('compute ÷ bandwidth', 'is your job below it?', `${fmtInt(s.ridgeTokens)} tokens to cross`),
    scene: () => barsCard('Tokens per step: when maths catches up', [
      { label: 'one chat', v: 1, text: fmtInt(1), color: COL.changed },
      { label: 'crossover', v: s.ridgeTokens, text: fmtInt(s.ridgeTokens), color: COL.own },
    ], 'memory first, maths later'),
  },
  {
    short: 'Traps', chapter: 'concept', title: 'The same chip, printed differently',
    body: [
      `<p>The Hopper blog's own table prints BF16 as "${say('blogBf16')}" (SXM, then PCIe; dense, then sparse). The table is marked: "${say('prelim')}" So it is a forecast. The product page gives ${fmtInt(H100.bf16s)} with sparsity, which is ${f1(s.dense.bf16)} dense. The blog's ${fmtInt(BLOG.bf16Dense)} is about ${pct(s.blogOff, 1)} higher (our arithmetic).</p>`,
      `<p>Other rows moved too. The blog printed "${say('blogFp64')}" for FP64 on SXM, and the page prints ${fmtInt(H100.fp64)}. Bandwidth: the blog has "${say('blogBw')}" (A100, SXM, PCIe) and adds "${say('blogRate')}"; the page says ${H100.bwTBs} TB/s, which is ${fmtInt(s.bwPage)} GB/s.</p>`,
      `<p>Rules we use: take the vendor's current spec page for the shipping card; keep the sparse or dense label with every number; never mix a launch blog and a product page in one calculation; and say that peak is a ceiling that real programs sit under.</p>`,
    ],
    callout: { kind: 'warn', text: 'A launch blog can be a forecast. When two pages disagree, use the product page and say so.' },
    changes: [['~', 'blog table is preliminary']], metrics: chips('two documents', 'which is final?', 'use the page'),
    scene: () => tableCard('Hopper blog vs product page', [['item', 14, 'start'], ['blog', 280, 'end'], ['page', 406, 'end']], [
      ['BF16 dense', fmtInt(BLOG.bf16Dense), f1(s.dense.bf16)],
      ['FP64', fmtInt(BLOG.fp64), fmtInt(H100.fp64)],
      ['bandwidth GB/s', GBs(BLOG.bwGBs), GBs(s.bwPage)],
    ], 'prefer the page', 0),
  },
  {
    short: 'Four cards', chapter: 'concept', title: 'Four NVIDIA cards, four balances',
    body: [
      `<p>Read four SXM cards the same way. The A100 page prints BF16 dense, then sparse: "${say('a100Bf16')}". The H200 page prints only the sparse ${fmtInt(c4.by.h200.bf16s)} and warns: "${say('h200Prelim')}" The B200 is printed per box of eight GPUs, so we divide: "${say('dgxMem')}" is ${c4.by.b200.memGB} GB and ${c4.by.b200.bwTBs} TB/s each (DGX B200 page). The HGX page prints BF16 for the box as a sparse rate: ${EXPR.boxBf16} = ${tf(c4.by.b200.dense)} dense (a petaFLOPS is a thousand teraFLOPS).</p>`,
      `<p>The last two columns are our arithmetic: dense BF16 FLOPs per byte, and the time to read Qwen3-8B's weights once.</p>`,
      `<p>The H200 has the H100's exact BF16 peak, with ${times(c4.h200.bw, 2)} the bandwidth and ${times(c4.h200.mem, 2)} the memory. So the floor for one chat drops. A long prompt read in one big step is limited by maths in our model, so its floor stays. The B200 raises both: ${times(c4.b200.bw, 2)} the bandwidth and ${times(c4.b200.maths, 2)} the maths, so its ratio, the balance between the two peaks, stays close to the H100's. It also has an FP4 row, which the H100 page lacks: ${c4.b200.fp4PF} petaFLOPS dense per GPU. These are floors; we ran no card.</p>`,
    ],
    callout: { kind: 'insight', text: 'A newer card can raise only one of the two peaks. Check which one your job waits for.' },
    changes: [['~', `weight read: ${fmtMs(c4.by.h100.readS)} on H100, ${fmtMs(c4.by.h200.readS)} on H200`]], metrics: chips('four datasheets', 'per GPU or per box?', 'ratio and read time'),
    scene: () => tableCard('Per GPU, dense BF16 (read = our floor)', [['card', 14, 'start'], ['GB', 112, 'end'], ['TB/s', 182, 'end'], ['teraFLOPS', 274, 'end'], ['ratio', 328, 'end'], ['read ms', 406, 'end']],
      c4.rows.map((r) => [r.name, String(r.memGB), r.bwTBs.toFixed(2), Number.isInteger(r.dense) ? fmtInt(r.dense) : f1(r.dense), r.ratio.toFixed(0), (r.readS * 1000).toFixed(2)]), 'H200: only memory moved', CARDS.findIndex((c) => c.name === 'H200')),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'Reading a datasheet, in order',
    body: [
      `<p>Five checks. One: which column, SXM or NVL. Two: which rows carry the star; halve them for a dense model. Three: which memory is meant, HBM or one of the small ones on the chip. Four: is the table final or preliminary. Five: divide the two peaks to see which side your job is on.</p>`,
      `<p>For Qwen3-8B on one H100 SXM that gives a first floor: ${fmtMs(s.readW)} to read the weights, ${fmtUs(s.compute1)} of maths, ${f1(s.ridge)} FLOPs per byte at the crossover. These are floors by our model. We ran no GPU for this lesson, so none of them is a measurement.</p>`,
      `<p>Next: other accelerators at a glance (lesson 3.1a, optional), then the bytes a model takes (lesson 3.2).</p>`,
    ],
    callout: { kind: 'tip', text: 'Column, star, memory, final or preliminary, ratio. Then write "floor" next to the answer.' },
    changes: [['+', 'five checks before quoting a number']], metrics: chips('five checks', 'column, star, memory', 'an honest floor'),
    scene: () => textCard('Datasheet checklist', [
      'which card: SXM or NVL column',
      'which rows have a star: halve them',
      'which memory: HBM or on-chip',
      'final or preliminary table',
      'compute ÷ bandwidth: which side?',
    ], 'check before you quote'),
  },
];

export const lesson = {
  id: 't3-reading-gpu-datasheet', number: '3.1', track: 'Track 3: One GPU', section: 'Lessons',
  title: 'Reading a GPU datasheet',
  summary: `What HBM, the on-chip caches, tensor cores and "with sparsity" mean on the H100 SXM page, and how to turn the page into a first speed limit for Qwen3-8B.`,
  minutes: 15, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '3.1a Not only NVIDIA: AMD, Trainium, Groq and Cerebras at a glance (optional)', nextHref: '#/3.1a/1',
  metrics: [{ key: 'a', label: 'What' }, { key: 'b', label: 'Check' }, { key: 'c', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Which column and which footnote', step: 3 },
    { text: 'What tensor cores and HBM are', step: 6 },
    { text: 'Small fast memories vs big slow ones', step: 7 },
    { text: 'Turn two peaks into a floor', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t3-reading-gpu-datasheet.py', import.meta.url), 'The dense rate, the ratio of the two peaks, one read of the Qwen3-8B weights, the sparsity toy and the four cards side by side. Change the bandwidth or the pattern and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t3-reading-gpu-datasheet/math.js'),
  },
};
