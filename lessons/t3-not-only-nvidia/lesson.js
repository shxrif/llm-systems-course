// Lesson 3.1a: not only NVIDIA. Every fact comes from ./math.js; no number is typed here
// (tests/check-t3-not-only-nvidia.mjs fails if one is).
import {
  story, quiz, say, BF16B, FORMULA, EXPR, W, LLAMA_W, CEREBRAS, LPU, SN40L, SPARSE, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, fmtGB, fmtMs, fmtUs, f0, f1, f2, times, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const tps = (x) => `${fmtInt(Math.round(x))} tokens/s`;
const q = (k) => `"${say(k)}"`;
const TWO = [['item', 14, 'start'], ['value', 406, 'end']];

const steps = [
  {
    short: 'Other chips', chapter: 'problem', title: 'Same model, a different chip',
    body: [
      `<p>Every lesson so far used one chip, the NVIDIA H100. Other companies sell accelerators too: AMD (Instinct), AWS (Trainium), Cerebras, Groq, SambaNova. This lesson reads their own sheets and asks one question: how do they trade memory size, memory speed and links to make decode fast?</p>`,
      `<p>Decode means writing one token at a time (lesson 5.1). Each token needs every weight read from memory once, so for one chat the memory speed (<b>bandwidth</b>, the bytes the memory can send per second) sets the fastest possible step. We use one rule on every chip: ${FORMULA.floor}.</p>`,
      `<p>Our model is Qwen3-8B in BF16 (a number format that takes ${BF16B} bytes per weight), ${fmtInt(W)} bytes of weights, ${fmtGB(s.wGB)}. On the H100 SXM the rule gives ${fmtMs(s.h.floorMs)}. Lesson 5.12 gets ${fmtMs(s.plainMs)} because it also reads one chat's cache, which adds ${fmtMs(s.cacheMs)}. These are floors by our model, our arithmetic on the vendors' peak numbers. Nothing here ran on any chip.</p>`,
    ],
    callout: { kind: 'insight', text: 'One rule for every chip: bytes to read divided by bytes per second.' },
    changes: [['+', 'a rule that works on any chip']], metrics: chips('vendor sheets', 'bytes ÷ bandwidth', `${fmtMs(s.h.floorMs)} on an H100`),
    scene: () => tableCard('One H100 SXM, Qwen3-8B', TWO, [
      ['weights', fmtGB(s.wGB)],
      ['bandwidth', `${s.h.bwTBs} TB/s`],
      ['floor per token', fmtMs(s.h.floorMs)],
      ['tokens per second', tps(s.h.tps)],
    ], 'bytes ÷ bandwidth', 2),
  },
  {
    short: 'Four numbers', chapter: 'concept', title: 'Four numbers on every sheet',
    body: [
      `<p>Read four things on any accelerator sheet. <b>Memory size</b>: does the model, and its cache, fit? <b>Memory bandwidth</b>: how fast can weights be read? <b>Compute</b>: how many multiply-adds per second, in the number format you will use. <b>Link</b>: how fast chips talk to each other, when one chip is not enough (lesson 4.1).</p>`,
      `<p>Two kinds of memory appear in this lesson. <b>HBM</b> (high bandwidth memory) is stacked memory packaged next to the chip: big, fast, off the die. <b>SRAM</b> is memory built into the chip itself: much faster, much smaller. Cerebras says GPUs have very little of it: ${q('cerGpuSram')}</p>`,
      `<p>The chips differ in how they spend their silicon on these four numbers. The rest of the lesson goes through them, always with the same model and the same rule. Where a sheet gives a number "with sparsity", we do not use it (below).</p>`,
    ],
    callout: { kind: 'tip', text: 'Size, bandwidth, compute, link. Note the unit and the number format beside each.' },
    changes: [['+', 'four numbers to read']], metrics: chips('on the sheet', 'four numbers', 'a fair comparison'),
    scene: () => textCard('What to copy from a sheet', [
      'memory size: GB or GiB?',
      'memory bandwidth: TB/s',
      'compute: dense, in BF16',
      'link: one way or both?',
    ], 'size, speed, compute, link'),
  },
  {
    short: 'AMD MI355X', chapter: 'concept', title: 'AMD MI355X: more memory, more bandwidth',
    body: [
      `<p>AMD's page for the MI355X says: ${q('amdHead')} Against the H100 SXM that is ${times(s.aMem)} the memory and ${times(s.aBw)} the bandwidth.</p>`,
      `<p>Our arithmetic for Qwen3-8B: ${fmtMs(s.a.floorMs)} per token, ${tps(s.a.tps)}, ${times(s.miVsH)} the H100's floor rate. The weights fill little of the memory, so room is left for cache: at ${f0(s.kvKiB)} KiB of cache per token (BF16, lesson 3.2) about ${fmtInt(s.a.room)} tokens against ${fmtInt(s.h.room)} on the H100. That counts weights and cache only, no activations or engine overhead.</p>`,
      `<p>The sheet also lists MXFP6 and MXFP4, small number formats for weights (lesson 3.2). AMD documents vLLM on these chips: ${q('rocmVllm')} We did not run it. Whether it matches vLLM on an H100 for your model is a measurement you have to make.</p>`,
    ],
    callout: { kind: 'insight', text: 'Our reading: the MI355X spends its design on capacity and bandwidth, the two numbers decode wants.' },
    changes: [['+', `${times(s.aBw)} the bandwidth`], ['+', `${times(s.aMem)} the memory`]], metrics: chips('HBM', `${fmtMs(s.a.floorMs)} floor`, `${tps(s.a.tps)} ceiling`),
    scene: () => tableCard('H100 SXM and MI355X (our arithmetic)', [['item', 14, 'start'], ['H100', 290, 'end'], ['MI355X', 406, 'end']], [
      ['memory', `${f0(s.h.memGB)} GB`, `${f0(s.a.memGB)} GB`],
      ['bandwidth', `${s.h.bwTBs} TB/s`, `${s.a.bwTBs} TB/s`],
      ['floor', fmtMs(s.h.floorMs), fmtMs(s.a.floorMs)],
      ['cache room', `${f0(s.h.roomK)}k tokens`, `${f0(s.a.roomK)}k tokens`],
    ], 'bandwidth and capacity', 2),
  },
  {
    short: 'Trainium2', chapter: 'concept', title: 'AWS Trainium2: watch the units',
    body: [
      `<p>AWS's Neuron docs describe Trainium2: ${q('trnMem')} Each chip has its own link: ${q('trnLink')}</p>`,
      `<p>Mind the unit. A GiB (gibibyte) is a little bigger than a GB (gigabyte). In bytes: ${FORMULA.gib}. So ${s.gib} GiB is ${fmtGB(s.gibGap, 1)}, ${pct(s.gibGapPct, 1)} more than ${s.gib} GB. Reading ${s.gib} GiB as ${s.gib} GB would understate the memory. In GB, Trainium2 holds ${fmtGB(s.gibGap, 1)} against the H100's ${f0(s.h.memGB)} GB.</p>`,
      `<p>Our arithmetic: ${fmtMs(s.t.floorMs)} per token, ${tps(s.t.tps)}, ${times(s.tVsH, 2)} the H100's rate. Its bandwidth is lower than the H100's, so for one chat of this model it is slower on paper. The link is a different matter: before comparing ${f0(s.h.linkGBs)} GB/s of NVLink with ${f2(s.t.linkTBs)} TB/s of NeuronLink, check whether each sheet counts one way or both (lesson 4.1).</p>`,
    ],
    callout: { kind: 'warn', text: 'GiB and GB differ. Convert before you compare memory sizes.' },
    changes: [['~', 'GiB read as GB would be wrong']], metrics: chips('HBM', `${fmtMs(s.t.floorMs)} floor`, `${fmtGB(s.gibGap, 1)} of memory`),
    scene: () => tableCard('Trainium2 as the sheet says it', TWO, [
      ['memory', `${s.gib} GiB`],
      ['same memory in GB', fmtGB(s.gibGap, 1)],
      ['bandwidth', `${s.t.bwTBs} TB/s`],
      ['floor per token', fmtMs(s.t.floorMs)],
    ], 'GiB is not GB', 1),
  },
  {
    short: 'Dense compute', chapter: 'concept', title: 'Compute: dense, and where it stops mattering',
    body: [
      `<p>Compute sheets list each number format two ways. NVIDIA's H100 page marks its BF16 row with "${say('h100Sparse')}" and the Hopper blog says sparsity is ${q('sparsityDouble')} so dense BF16 is half of the printed ${fmtInt(SPARSE.h100Bf16TF)}: ${f1(s.h100Dense)} teraFLOPS. AMD prints both rows: ${q('amdBf16')} Trainium2 lists ${q('trnBf16')} and a separate sparse row.</p>`,
      `<p>Use the dense numbers. Trainium2's sheet does not label its ${f0(s.t.flopsTF)} row, but it lists a separate sparse row, so we read ${f0(s.t.flopsTF)} as dense. Then ask: how many chats must share one step before compute time equals weight-reading time? In short, ${FORMULA.ridge}. We call that count the <b>ridge</b>. Below it, a step is limited by memory; above it, by compute. For BF16 weights it is a count of chats because each weight costs two FLOPs and two bytes (lesson 5.12). Our arithmetic: H100 ${f1(s.h.ridge)}, MI355X ${f1(s.a.ridge)}, Trainium2 ${f1(s.t.ridge)}.</p>`,
      `<p>The three are close. For the batches a decode engine usually runs, all three are limited by memory, not compute. SambaNova's table gives ${f0(SN40L.bf16TF)} teraFLOPS BF16 (it does not say dense or sparse; we read it as dense), ridge ${f1(s.sn.ridge)} on its HBM. So for decode, memory bandwidth is the number that tells chips apart.</p>`,
    ],
    callout: { kind: 'insight', text: 'Below the ridge, only bandwidth matters. All four chips have a ridge of a few hundred chats.' },
    changes: [['+', 'ridge: where compute takes over']], metrics: chips('dense BF16', `ridge ${f1(s.h.ridge)}`, 'memory-bound below it'),
    scene: () => barsCard('Ridge, chats per step (dense BF16)', [
      { label: 'H100', v: s.h.ridge, text: f1(s.h.ridge), color: COL.own },
      { label: 'MI355X', v: s.a.ridge, text: f1(s.a.ridge), color: COL.mixed },
      { label: 'Trainium2', v: s.t.ridge, text: f1(s.t.ridge), color: COL.hit },
      { label: 'SN40L', v: s.sn.ridge, text: f1(s.sn.ridge), color: COL.changed },
    ], 'a few hundred chats'),
  },
  {
    short: 'Cerebras', chapter: 'concept', title: 'Cerebras: keep the weights on the chip',
    body: [
      `<p>Cerebras's launch post does our arithmetic for Llama3.1 70B: ${q('cerMove')} ${q('cerTen')} For a thousand tokens a second: ${q('cerThousand')} Our check: ${fmtInt(CEREBRAS.blogParams)} parameters at ${CEREBRAS.blogBytesEach} bytes each is ${f0(s.cer.blogGB)} GB, and ${CEREBRAS.tenTps} tokens a second is ${f1(s.cer.blogTenTBs)} TB/s. It agrees. For Qwen3-8B a thousand tokens a second needs ${f1(s.cer.thousandTBs)} TB/s, the bandwidth of ${s.cer.h100sFor1000} H100 cards together (links ignored).</p>`,
      `<p>Cerebras's answer is to put the weights in SRAM: ${q('cerSram')} and ${q('cerBw')} Qwen3-8B fills ${pct(s.cer.fillPct, 1)} of it. Our floor: ${f2(s.cer.floorUs)} µs per token, ${tps(s.cer.tps)}. The post also says ${q('cerFit')}; our check: ${CEREBRAS.singleChipModelB} billion parameters at ${CEREBRAS.blogBytesEach} bytes is ${f0(s.cer.singleChipBytes / 1e9)} GB, which fits ${CEREBRAS.sramGB} GB, and ${f0(s.cer.blogGB)} GB needs ${s.cer.blogSystems} systems.</p>`,
      `<p>Two cautions. The post says the chip has ${fmtInt(CEREBRAS.h100x)}x an H100's bandwidth; with the H100's ${s.h.bwTBs} TB/s our arithmetic gives ${f0(s.cer.h100Ratio)}×, so treat ${fmtInt(CEREBRAS.h100x)} as rounded. And the speed claim: ${q('cerClaim')} (post of ${EXPR.cerDate}, batch not stated; weights per the post: ${q('cer16')}). Llama 3.1 8B's floor on this chip is ${tps(s.cer.llamaCeiling)}, so the claim is ${pct(s.cer.sharePct, 2)} of that. Our reading: on this chip weight reading is not the limit; the post does not say what is. It adds: ${q('cerVary')}</p>`,
    ],
    callout: { kind: 'warn', text: 'A vendor speed claim is one model, one format, one date. Copy all three beside the number.' },
    changes: [['+', 'weights live in on-chip SRAM'], ['~', 'claim far below the floor']], metrics: chips('SRAM on the chip', `${pct(s.cer.fillPct, 1)} of ${CEREBRAS.sramGB} GB`, `${tps(s.cer.tps)}`),
    scene: () => tableCard('WSE-3 and Qwen3-8B (our arithmetic)', TWO, [
      ['SRAM on the chip', `${CEREBRAS.sramGB} GB`],
      ['bandwidth', `${CEREBRAS.bwPBs} PB/s`],
      ['weights fill', pct(s.cer.fillPct, 1)],
      ['floor per token', fmtUs(s.cer.floorUs, 2)],
    ], 'the weights fit on the chip', 3),
  },
  {
    short: 'Groq LPU', chapter: 'concept', title: 'Groq 3 LPU: small, very fast, many chips',
    body: [
      `<p>NVIDIA's blog on its Groq 3 LPX system (the Groq 3 LPU of NVIDIA's Vera Rubin platform) says: ${q('lpuSram')} and ${q('lpuBw')} That is ${times(s.lpu.bwVsH100, 1)} the H100's bandwidth on a chip with ${pct(s.lpu.sramPct, 2)} of its memory.</p>`,
      `<p>Qwen3-8B's weights are ${f1(s.lpu.chipsBy)} chips' worth of SRAM, so you need ${s.lpu.chips} chips before any cache. They must talk: ${q('lpuLinks')} and ${q('lpuLinkAgg')} Our check: that line rate is ${f2(s.lpu.linkOneWayTBs)} TB/s each way, ${f2(s.lpu.rawBothTBs)} both ways, a little more than NVIDIA's figure; the blog does not say why. The rack table (${q('lpuRack')}) is also a little off per chip: ${LPU.rackChips} chips at ${LPU.bwTBs} TB/s is ${f1(s.lpu.rackSumPBs)} PB/s, not ${LPU.rackPBs}. We use the per-chip numbers.</p>`,
      `<p>The chip is run by its compiler: ${q('lpuCompiler')} We can only bound the speed. If one chip works at a time, layer after layer, the floor is ${fmtUs(s.lpu.layerUs)} per token (${tps(s.lpu.layerTps)}). If all ${s.lpu.chips} read their share at once and links cost nothing, ${fmtUs(s.lpu.parallelUs)} (${tps(s.lpu.parallelTps)}). The second figure is the lowest time any layout could reach; the first applies if the chips take turns. Real time per token is above the second figure, and the blog gives no latency or tokens-per-second number for a model, so we cannot say by how much.</p>`,
    ],
    callout: { kind: 'insight', text: 'Fast memory is small. A big model then needs many chips, and the links become part of the memory system.' },
    changes: [['+', `${s.lpu.chips} chips just for weights`]], metrics: chips('SRAM, compiler-placed', `${s.lpu.chips} chips for weights`, `${fmtUs(s.lpu.layerUs)} floor`),
    scene: () => tableCard('One Groq 3 LPU and one H100', [['item', 14, 'start'], ['LPU', 290, 'end'], ['H100', 406, 'end']], [
      ['memory', `${LPU.sramMB} MB`, `${f0(s.h.memGB)} GB`],
      ['bandwidth', `${LPU.bwTBs} TB/s`, `${s.h.bwTBs} TB/s`],
      ['chips for weights', String(s.lpu.chips), 'one'],
    ], 'fast and small', 2),
  },
  {
    short: 'SambaNova', chapter: 'concept', title: 'SambaNova SN40L: three memory tiers',
    body: [
      `<p>The SN40L paper describes a different trade: ${q('snTiers')} Its table: ${q('snTable')} The paper's text says HBM is "about ${SN40L.textTBs} TB/s", its table ${SN40L.hbmTBs}; we use the table.</p>`,
      `<p>Our arithmetic for Qwen3-8B: from HBM ${fmtMs(s.sn.hbmFloorMs)} per token (${tps(s.sn.hbmTps)}); from DDR, the big slow tier, ${fmtMs(s.sn.ddrFloorMs)} (${tps(s.sn.ddrTps)}), ${times(s.sn.ddrSlower, 0)} slower. The big tier is for holding many models, not reading them in the step: DDR holds about ${s.sn.copies} copies of Qwen3-8B, HBM only ${s.sn.hbmCopies}. The paper's own system keeps many models ready: ${q('snCoe')}</p>`,
      `<p>Switching has a price: ${q('snLoad')} Moving our ${fmtGB(s.wGB)} at that rate takes at most ${fmtMs(s.sn.switchMs, 1)} (our arithmetic, the rate is "over" and for a node of several chips). The paper's argument is the memory wall: ${q('snWall')}</p>`,
    ],
    callout: { kind: 'insight', text: 'A small fast tier plus a big slow tier suits hosting many models; for one model, the fast tier sets the speed.' },
    changes: [['+', 'a big, slow third tier']], metrics: chips('SRAM, HBM, DDR', `${times(s.sn.ddrSlower, 0)} slower in DDR`, `${s.sn.copies} copies fit in DDR`),
    scene: () => tableCard('SN40L tiers and Qwen3-8B', [['tier', 14, 'start'], ['size', 200, 'end'], ['speed', 300, 'end'], ['floor', 406, 'end']], [
      ['HBM', `${SN40L.hbmGiB} GiB`, `${SN40L.hbmTBs} TB/s`, fmtMs(s.sn.hbmFloorMs, 1)],
      ['DDR', `${SN40L.ddrTiB} TiB`, `${SN40L.ddrGBs} GB/s`, fmtMs(s.sn.ddrFloorMs, 1)],
    ], 'capacity or speed', 1),
  },
  {
    short: 'Mixing', chapter: 'concept', title: 'Mixing chips, and the software question',
    body: [
      `<p>NVIDIA's own answer to the small-fast versus big-slow trade is to use both in one serving loop. Its blog says LPX ${q('lpuSplit')} Our reading: attention reads a cache that grows with every chat, so it wants big memory; the FFN and expert weights are fixed, so they suit a small fast memory spread over many chips. The same blog says ${q('lpuDraft')} (speculative decoding, lesson 5.25) and ${q('lpuSmallBatch')}</p>`,
      `<p>So the question is not only which chip is fastest. It is which chip does which part, and whether your engine can drive it. AMD documents vLLM on Instinct (above). For Trainium2 we saved the architecture page only; whether and how vLLM runs there we did not check. An engine that lists a chip is the start of a benchmark, not the end.</p>`,
      `<p>One more limit of everything above: the floors use peak numbers from each vendor's own sheet or post, with no check by anyone else, and no engine, no kernels, no links. Real systems are slower than their floors, by amounts we did not measure.</p>`,
    ],
    callout: { kind: 'tip', text: 'Before buying, find the engine support page for the chip, then benchmark with your own prompts.' },
    changes: [['+', 'split attention and FFN across chip kinds']], metrics: chips('serving loop', 'engine support', 'measure yourself'),
    scene: () => textCard('A mixed decode loop (NVIDIA, our reading)', [
      'GPUs: prefill and attention over the cache',
      'LPUs: FFN and expert weights',
      'NVIDIA Dynamo routes work between them',
      'check engine support per chip',
    ], 'each chip does its part'),
  },
  {
    short: 'Summary', chapter: 'result', title: 'Six chips, one rule',
    body: [
      `<p>The same rule, ${FORMULA.floor}, for Qwen3-8B in BF16 and one chat at a time. The two SRAM rows are the fastest by far, and need the model to fit in the fast memory, or many chips.</p>`,
      `<p>Carry four things. Read size, bandwidth, dense compute and link, with units. Below the ridge only bandwidth matters. Fast memory is small and big memory is slow, and each design picks a point on that line. And a floor is a floor: ${EXPR.h100} gives ${fmtMs(s.h.floorMs)} on an H100, and the real step is longer.</p>`,
      `<p>Next: what weights cost in each number format, and what the cache costs per token (lesson 3.2).</p>`,
    ],
    callout: { kind: 'tip', text: 'Same model, same rule: only the bandwidth and the place the weights live change.' },
    changes: [['+', 'one rule, six chips']], metrics: chips('all chips', 'bytes ÷ bandwidth', 'a floor, not a result'),
    scene: () => tableCard('Qwen3-8B, one chat, floors (our arithmetic)', [['chip', 14, 'start'], ['bandwidth', 250, 'end'], ['tokens/s', 406, 'end']],
      s.rows.map((r) => [r.name, r.bwText, fmtInt(Math.round(r.tps))]), 'bytes ÷ bandwidth', 5),
  },
];

export const lesson = {
  id: 't3-not-only-nvidia', number: '3.1a', track: 'Track 3: One GPU', section: 'Lessons',
  title: 'Not only NVIDIA: AMD, Trainium, Groq and Cerebras at a glance',
  summary: 'How other accelerators trade memory size, memory speed and links for decode speed, read from their own sheets with one rule: weight bytes divided by bandwidth.',
  minutes: 15, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '3.2 Bytes for inference', nextHref: '#/3.2/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'The four numbers to read on a sheet', step: 2 },
    { text: 'Dense versus sparse compute, and the ridge', step: 5 },
    { text: 'Fast small memory versus big slow memory', step: 6 },
    { text: 'What a floor does and does not tell you', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t3-not-only-nvidia.py', import.meta.url), 'The floors for Qwen3-8B on each chip from the vendors\' numbers. Change a bandwidth or the weight bytes and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t3-not-only-nvidia/math.js'),
  },
};
