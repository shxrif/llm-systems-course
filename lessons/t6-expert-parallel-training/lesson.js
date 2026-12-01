// Lesson 6.11: Expert parallel in training. Every fact comes from ./math.js; no number is typed here
// (tests/check-t6-expert-parallel-training.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, DEMO, M, R, TOK, BF, PER_PARAM, CFS, GPU, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, f1, f2, gb, mb, pct, times, fmtMs, gflop,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), d = s.demo, [c1, c125, c2] = d.caps, mbn = s.mb, ds = s.ds;
const [e1, e8, e16, e32] = s.rows;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'what it is'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const T2 = [['item', 14, 'start'], ['value', 406, 'end']];
const T3 = (a, b, c) => [[a, 14, 'start'], [b, 230, 'end'], [c, 406, 'end']];
const T4 = (a, b, c, e) => [[a, 14, 'start'], [b, 160, 'end'], [c, 280, 'end'], [e, 406, 'end']];
const T5 = (a, b, c, e, g) => [[a, 14, 'start'], [b, 120, 'end'], [c, 210, 'end'], [e, 310, 'end'], [g, 406, 'end']];

const steps = [
  {
    short: 'Uneven experts', chapter: 'problem', title: 'The experts do not get equal work',
    body: [
      `<p>A <b>mixture-of-experts</b> layer (MoE) replaces one feed-forward block with many small ones, the <b>experts</b>. A router sends each token to its top <b>k</b> experts. ${M.name} has ${M.experts} experts per layer and k of ${M.k}. <b>Expert parallel</b> (EP) puts different experts on different GPUs. Lesson 4.8 did this for serving. In our reading, training adds three problems: the backward pass, memory for the optimizer, and routing that is uneven.</p>`,
      `<p>Take ${R} GPUs, each feeding ${fmtInt(TOK)} tokens into one layer. If routing were perfectly even, each expert would get ${EXPR.even} (our arithmetic). The router does not promise that. One token picks an expert at most once, so the worst case for one expert is every token in the group: ${fmtInt(s.worst)}, which is ${times(s.worstOver, 0)} the even share (our arithmetic: experts ÷ k).</p>`,
      `<p>This lesson asks what <b>capacity</b>, <b>dropless routing</b> and <b>grouped matrix multiplies</b> change when that unevenness meets real GPUs.</p>`,
    ],
    callout: { kind: 'insight', text: 'Experts live on different GPUs, so an expert that gets more tokens than its share slows one GPU and the step waits for it.' },
    changes: [['+', `${fmtInt(s.even)} tokens per expert, even`], ['~', `up to ${fmtInt(s.worst)} when uneven`]], metrics: chips('uneven routing', `${times(s.worstOver, 0)} worst case`, `${fmtInt(s.even)} tokens, even`),
    scene: () => barsCard('Tokens for one expert, one layer', [
      { label: 'even share', v: s.even, text: fmtInt(s.even), color: COL.hit },
      { label: 'worst case', v: s.worst, text: fmtInt(s.worst), color: COL.changed },
    ], `worst case ${times(s.worstOver, 0)}`),
  },
  {
    short: 'Where they live', chapter: 'concept', title: 'Expert parallel splits only the experts',
    body: [
      `<p>The Ultra-Scale Playbook: "${say('epDef')}" It also says what stays the same: "${say('epOnlyMoe')}" Used alone, EP leaves the rest repeated: "${say('epRedundant')}" Its answer: "${say('epDp')}".</p>`,
      `<p>What does that do to memory? One expert of ${M.name} is ${EXPR.expert}. All experts: ${fmtInt(s.expAll)}. Everything else (attention, embeddings, routers) is ${fmtInt(s.other)}, copied on every GPU. With Adam in mixed precision, ${PER_PARAM} bytes per parameter (lesson 6.5), the states per GPU are (experts ÷ EP + the rest) × ${PER_PARAM}.</p>`,
      `<p>Our arithmetic, model states only (activations not counted): one GPU would need ${gb(e1.bytes)} GB. With EP of ${e8.ep} it is ${gb(e8.bytes)} GB, still above the ${GPU.gb} GB of an ${GPU.name}. With EP of ${e16.ep} it is ${gb(e16.bytes)} GB and fits. The copied part alone is ${gb(s.floor)} GB: that is the floor EP cannot lower.</p>`,
    ],
    callout: { kind: 'warn', text: 'Expert parallel shrinks the expert part only; the copied attention and embeddings set a floor, and the optimizer states still need sharding (lesson 6.5).' },
    changes: [['+', 'experts split across GPUs'], ['~', 'attention and embeddings stay copied']], metrics: chips('experts only', `${gb(s.floor)} GB floor`, `${gb(e16.bytes)} GB at EP ${e16.ep}`),
    scene: () => tableCard('States per GPU (our arithmetic)', T4('EP size', 'experts', 'GB', 'fits'), s.rows.map((r) => [String(r.ep), String(r.local), gb(r.bytes), r.fits ? 'yes' : 'no']), `${gb(e16.bytes)} GB at EP ${e16.ep}`, 2),
  },
  {
    short: 'All-to-all', chapter: 'concept', title: 'Two all-to-alls around every MoE layer',
    body: [
      `<p>The playbook: "${say('epAll2All')}" An <b>all-to-all</b> is a collective where every GPU sends a different piece to every other GPU (lesson 4.8 drew it). The first one, <b>dispatch</b>, sends each token's hidden vector to the GPUs holding its experts. The second, <b>combine</b>, brings the outputs back. Megatron-LM advises: "${say('mcDispatcher')}"</p>`,
      `<p>Sizes for ${M.name} (our arithmetic, even routing, every copy sent separately). A hidden vector is ${M.hidden} numbers of ${BF} bytes. Each GPU produces ${fmtInt(TOK)} × ${M.k} = ${fmtInt(s.copies)} token copies per layer, and ${FORMULA.a2a} gives ${mb(s.a2aBytes)} MB per all-to-all. On NVLink at ${s.nvGBs} GB/s each way (lesson 4.1) that is ${fmtMs(s.a2aS)}.</p>`,
      `<p>The backward pass reverses the route, so our reading is that it needs the same two exchanges again: four per layer in a full step.</p>`,
    ],
    callout: { kind: 'tip', text: 'Count four all-to-alls per MoE layer per step: dispatch and combine, forward and backward.' },
    changes: [['+', 'dispatch and combine, forward and back']], metrics: chips('four per layer', `${mb(s.a2aBytes)} MB each`, `${fmtMs(s.a2aS)} on NVLink`),
    scene: () => tableCard('One all-to-all, one GPU (ours)', T2, [
      ['hidden vector', `${fmtInt(s.row)} bytes`], ['token copies', fmtInt(s.copies)], ['bytes sent', `${mb(s.a2aBytes)} MB`], ['time on NVLink', fmtMs(s.a2aS)],
    ], `${fmtMs(s.a2aS)} each`, 3),
  },
  {
    short: 'Is it hidden?', chapter: 'concept', title: 'Exchange time against expert math',
    body: [
      `<p>Compare it with the math. One expert copy costs ${FORMULA.flops} = ${fmtInt(s.flopsPer)} FLOPs, so ${fmtInt(s.copies)} copies cost ${gflop(s.fwdFlops)} GFLOP per layer. At the dense BF16 rate of an ${GPU.name}, ${EXPR.dense} (the page's starred number is the sparse rate; the Hopper blog says sparsity is "${say('double')}", so we halve it; our reading), that is at least ${fmtMs(s.fwdS)}. It is a floor: real kernels do not reach the peak.</p>`,
      `<p>Forward only: ${fmtMs(s.fwdS)} of math against ${fmtMs(s.fwdComm)} of exchange. A full step has about three times the forward math (the usual rule that backward costs twice the forward; our reading) and four exchanges: ${fmtMs(s.fwdBwdCompute)} of math against ${fmtMs(s.fwdBwdComm)}, a ratio of ${f2(s.ratio)}.</p>`,
      `<p>Our one-node ratio is the same size as a figure in the DeepSeek-V3 report, but that is a different setup (its own cluster, experts spread over several nodes; our reading is that those links are slower than NVLink). The report says "${say('dsRatio')}" It is a loose comparison, not a match. Its answer is to overlap: "${say('dsFour')}" and "${say('dsOverlap')}" Without overlap, the GPU would wait for the wire as long as it works.</p>`,
    ],
    callout: { kind: 'insight', text: 'When exchange time is about equal to expert math, the exchange has to be hidden behind compute or half the step is waiting.' },
    changes: [['~', 'exchange as long as the math']], metrics: chips('one node, even', `${fmtMs(s.fwdBwdComm)} exchange`, `${fmtMs(s.fwdBwdCompute)} math`),
    scene: () => barsCard('One MoE layer, forward and back', [
      { label: 'expert math', v: s.fwdBwdCompute, text: fmtMs(s.fwdBwdCompute), color: COL.hit },
      { label: 'all-to-all', v: s.fwdBwdComm, text: fmtMs(s.fwdBwdComm), color: COL.changed },
    ], `ratio ${f2(s.ratio)}`),
  },
  {
    short: 'Capacity', chapter: 'concept', title: 'Capacity: the same box for every expert',
    body: [
      `<p>Lesson 2.16 introduced the <b>capacity factor</b>. In training it makes shapes fixed. Megatron-LM's formula: "${say('mcCapForm')}" Switch Transformer on a factor above one: "${say('capBuffer')}" And on overflow: "${say('capDropped')}"</p>`,
      `<p>For ${M.name} on ${R} GPUs, the even share is ${fmtInt(s.even)} tokens per expert. With capacity factors ${CFS.map(f2).join(', ')}, each expert gets room for ${s.capRows.map((r) => fmtInt(r.cap)).join(', ')} tokens, so one GPU with ${s.perGpu} experts computes ${s.capRows.map((r) => fmtInt(r.slots)).join(', ')} rows (our arithmetic), whether or not they are filled.</p>`,
      `<p>So every point of factor above one is extra compute and memory on empty rows: "${say('capWaste')}" Megatron-LM adds where the drop happens: "${say('mcBeforeA2A')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'A capacity factor trades quality (dropped tokens) against wasted rows. It buys fixed shapes.' },
    changes: [['+', 'fixed shape per expert'], ['-', 'overflow tokens skip the expert']], metrics: chips('fixed boxes', `${pct(s.capRows[1].extra, 0)} extra at ${f2(CFS[1])}`, 'fixed shapes'),
    scene: () => tableCard(`Rows per GPU, ${M.name} (ours)`, T3('capacity factor', 'tokens per expert', 'rows per GPU'), s.capRows.map((r) => [f2(r.cf), fmtInt(r.cap), fmtInt(r.slots)]), 'fixed boxes', 1),
  },
  {
    short: 'Dropping costs', chapter: 'concept', title: 'What dropping costs in quality',
    body: [
      `<p>A dropped token is not lost from the batch; it skips the expert and rides the residual path (Switch quote above). But it still hurts. The MegaBlocks paper: "${say('mbImbalanced')}" It trained small mixture-of-experts language models on The Pile with ${mbn.experts} experts and top-one routing; the setup: "${say('mbSetup3')}"</p>`,
      `<p>Result, in the paper's words: "${say('mbLoss')}" The paper puts the second gain at ${times(mbn.ratio, 2)} the first. And the price of avoiding drops by raising capacity, in its words: "${say('mbCost')}" times, in order to avoid dropping tokens. Worse, the paper cites Hwang et al. (the Tutel authors), not its own runs: "${say('mbEleven')}"</p>`,
      `<p>Those are measurements on small models, not on ${M.name}. Our reading: the cheaper fix is to stop using a capacity at all.</p>`,
    ],
    callout: { kind: 'warn', text: 'Dropping tokens costs quality; raising capacity to avoid it costs compute. Both are bad ways to handle uneven routing.' },
    changes: [['-', 'dropped tokens lose their expert'], ['~', 'a safe capacity can be very large']], metrics: chips('MegaBlocks paper', `${mbn.mathOver}× math to avoid drops`, `${f2(mbn.lossDropless)} vs ${f2(mbn.lossCap1)} loss gain`),
    scene: () => barsCard('Loss drop, MegaBlocks paper', [
      { label: `capacity ${f2(CFS[0])}`, v: mbn.lossCap1, text: f2(mbn.lossCap1), color: COL.changed },
      { label: 'no drops', v: mbn.lossDropless, text: f2(mbn.lossDropless), color: COL.hit },
    ], `${times(mbn.ratio, 2)} larger gain`),
  },
  {
    short: 'Dropless', chapter: 'concept', title: 'Dropless: each expert takes what arrives',
    body: [
      `<p><b>Dropless</b> routing sets no capacity. Megatron-LM's default: "${say('mcDropless')}" Each expert's group of tokens has whatever size routing gave it. The capacity switches are separate options: "${say('mcCap')}" with padding only when asked: "${say('mcPad')}"</p>`,
      `<p>Our toy shows the counts: ${DEMO.g} GPUs, ${DEMO.e} experts, ${DEMO.t} tokens per GPU, each token picks ${DEMO.k}, a skewed router of ours (seeded). That is ${d.n} token copies, ${d.mean} per expert on average. The counts are ${d.counts.join(', ')}: the busiest expert gets ${d.hot}, ${times(d.hotOver, 1)} the average.</p>`,
      `<p>The shapes are now different for every expert and change every step. That breaks the equal-size multiply that capacity made possible. The next step is the fix.</p>`,
    ],
    callout: { kind: 'insight', text: 'Dropless means variable group sizes: nothing is dropped and nothing is padded to a capacity.' },
    changes: [['+', 'no token dropped'], ['~', 'group sizes vary every step']], metrics: chips('no capacity', 'variable shapes', 'every token kept'),
    scene: () => tableCard('Toy: copies per expert (ours)', [['expert', 14, 'start'], ['copies', 406, 'end']], d.counts.map((c, i) => [String(i), String(c)]), `busiest ${d.hot}`, 0),
  },
  {
    short: 'Grouped GEMM', chapter: 'concept', title: 'Grouped matrix multiplies for uneven groups',
    body: [
      `<p>A <b>GEMM</b> is one general matrix multiply. The expert's work is three of them (gate, up, down). The usual way to run all experts together is one batched multiply, and MegaBlocks says it "${say('mbBmm')}" That is the capacity constraint again. MegaBlocks' answer: "${say('mbVariable')}" so each expert takes the rows it got.</p>`,
      `<p>Megatron-LM's version is the grouped multiply: "${say('mcGrouped')}" And: "${say('mcGroupedEff')}" Our reading: running each local expert one after another leaves the GPU idle between small jobs; a grouped call hands over the whole list of sizes at once.</p>`,
      `<p>Kernels like round sizes. MegaBlocks pads each group a little: "${say('mbPad')}" In our toy the block is ${DEMO.block} rows: the ${d.n} real copies become ${d.padded} computed rows after padding, far fewer than the ${c2.slots} that a capacity factor of ${f2(CFS[2])} computes. In the toy, a plain loop makes ${d.launchesSeq} calls per GPU; a grouped call makes ${d.launchesGrouped}, and both give the same sum.</p>`,
    ],
    callout: { kind: 'tip', text: 'Grouped multiplies need no capacity: sizes come as a list, so the cost of uneven groups is a little block padding.' },
    changes: [['+', 'one grouped call per GPU'], ['~', 'small padding to blocks']], metrics: chips('variable sizes', `${d.padded - d.n} padded rows`, `${d.launchesGrouped} call, not ${d.launchesSeq}`),
    scene: () => tableCard('Toy: three ways to run the experts', T3('way', 'calls per GPU', 'padding'), [
      ['loop', String(d.launchesSeq), 'none'], ['batched', String(d.launchesGrouped), 'to capacity'], ['grouped', String(d.launchesGrouped), 'to blocks'],
    ], 'grouped, small padding', 2),
  },
  {
    short: 'The toy', chapter: 'concept', title: 'Same router, four policies: a toy to run',
    body: [
      `<p>Each toy copy carries a number and each expert multiplies it by its index plus one, so a total tells you which copies were computed. The seeded Python cell below prints this table.</p>`,
      `<p>Capacity ${f2(CFS[0])} drops ${c1.dropped} copies (${pct(c1.share)}) and its total, ${c1.sum}, is short of the full ${d.full}. Capacity ${f2(CFS[1])} drops ${c125.dropped}. Capacity ${f2(CFS[2])} still drops ${c2.dropped} and computes ${c2.slots} rows for ${d.n} copies, ${c2.empty} of them empty. Dropless keeps all ${d.n}, matches the full total ${d.full}, and computes ${d.padded} rows.</p>`,
      `<p>Our toy is tiny and its router is made up, so these ratios are not a prediction for ${M.name}. It shows the trade: capacity buys fixed shapes with drops or waste; dropless buys no drops and needs variable shapes.</p>`,
    ],
    callout: { kind: 'insight', text: 'Capacity pays in drops or empty rows; dropless pays in variable shapes, which grouped multiplies handle.' },
    changes: [['+', 'dropless matches the full total'], ['-', 'capacity loses copies']], metrics: chips('a toy run', `${c2.slots} rows at ${f2(CFS[2])}`, `${d.padded} rows, none dropped`),
    scene: () => tableCard('Toy policies (ours)', T5('policy', 'dropped', 'rows', 'empty', 'sum'), [
      ...d.caps.map((c) => [`cap ${f2(c.cf)}`, String(c.dropped), String(c.slots), String(c.empty), String(c.sum)]),
      ['dropless', String(d.droplessDropped), String(d.padded), String(d.padded - d.n), String(d.full)],
    ], 'same router', 3),
  },
  {
    short: 'Busiest GPU', chapter: 'concept', title: 'Dropless still waits for the busiest GPU',
    body: [
      `<p>Dropless removes drops, not imbalance. Experts sit on GPUs, so the GPU with the hottest experts decides how long the layer takes. In our toy the ${DEMO.g} GPUs receive ${d.gpu.join(', ')} copies against an even share of ${d.even}. The busiest has ${times(d.busyOver, 1)} its share, and the others wait: balance ${f2(d.balance)} (even share ÷ busiest, our arithmetic).</p>`,
      `<p>It is worst early: Megatron-LM warns "${say('mcEarly')}" Our reading: memory follows the busiest expert too, because its rows must exist. One more cost of variable shapes, from the same guide: "${say('mcDynamic')}" when capacity is not set, so capturing the layer in a CUDA graph (recording the GPU work once and replaying it) is harder (our reading).</p>`,
      `<p>The cure is balance in the router itself. DeepSeek-V3 reports: "${say('dsNoDrop')}" Lesson 2.16 covered how its balancing works.</p>`,
    ],
    callout: { kind: 'warn', text: 'With dropless routing the busiest GPU sets the step time, so a balanced router is part of the speed.' },
    changes: [['~', 'step time set by the busiest GPU']], metrics: chips('uneven GPUs', `balance ${f2(d.balance)}`, 'nothing dropped'),
    scene: () => barsCard('Toy: copies per GPU (ours)', d.gpu.map((v, i) => ({ label: `GPU ${i}`, v, text: String(v), color: v === d.max ? COL.changed : COL.hit })), `busiest ${d.max}, even ${d.even}`),
  },
  {
    short: 'A big layout', chapter: 'concept', title: 'How a large run lays experts out',
    body: [
      `<p>The DeepSeek-V3 report names its layout: "${say('dsLayout')}" Eight nodes of ${ds.perNode} GPUs make ${ds.ep} expert-parallel GPUs (our arithmetic), so ${ds.experts} routed experts give ${ds.perGpu} per GPU. Expert parallel is crossing nodes, where links are slower than NVLink (lesson 4.1).</p>`,
      `<p>So its router is built for the wire: "${say('dsNodes')}" (IB is InfiniBand, the cable network between nodes.) The Ultra-Scale Playbook notes the same idea. The experts' weights are split; the optimizer states are still sharded across replicas by ZeRO-1 (lesson 6.5).</p>`,
      `<p>Our reading: EP is not a stand-alone choice. It is the expert-side partner of data parallel, and its all-to-alls have to hide behind compute on the slowest link they cross.</p>`,
    ],
    callout: { kind: 'insight', text: 'In a large run the expert-parallel group spans nodes, so the router limits how many nodes one token may visit.' },
    changes: [['+', 'EP across nodes'], ['~', 'router limits nodes per token']], metrics: chips('large run', `${ds.ep} GPUs, ${ds.nodes} nodes`, `${ds.perGpu} experts per GPU`),
    scene: () => textCard('DeepSeek-V3 training layout (its report)', [
      `pipeline stages: ${ds.pp}`, `expert parallel: ${ds.ep} GPUs over ${ds.nodes} nodes`, 'data parallel: ZeRO-1', `nodes per token: at most ${ds.maxNodes}`,
    ], `${ds.perGpu} experts per GPU`),
  },
  {
    short: 'What to set', chapter: 'result', title: 'The settings that matter, and how to choose',
    body: [
      `<p>In Megatron-LM the switches are: ${raw(CMD.ep)} for the expert-parallel size, ${raw(CMD.grouped)} for grouped multiplies, ${raw(CMD.disp)} for the exchange, and ${raw(CMD.cap)} (with ${raw(CMD.pad)}) only if you want a capacity. Without a capacity factor, nothing is dropped.</p>`,
      `<p>A reading of this lesson: start dropless with grouped multiplies and the all-to-all dispatcher; choose the expert-parallel size so the states fit with room for activations; watch the busiest expert and the busiest GPU early in the run; add a capacity only if overloaded experts break the step or the memory. Measure; our sizes and times are arithmetic, and nothing here was run on a GPU.</p>`,
      `<p>Next: a real layout (lesson 6.12).</p>`,
    ],
    callout: { kind: 'tip', text: 'Dropless plus grouped multiplies is the default to try; a capacity is a tool for when one expert overloads.' },
    changes: [['+', 'four switches to know']], metrics: chips('your choice', 'watch the busiest GPU', 'no drops by default'),
    scene: () => textCard('Megatron-LM switches', [
      'expert parallel size', 'grouped multiplies', 'all-to-all dispatcher', 'capacity factor: optional',
    ], 'start dropless'),
  },
];

export const lesson = {
  id: 't6-expert-parallel-training', number: '6.11', track: 'Track 6: Distributed training', section: 'Lessons',
  title: 'Expert parallel in training',
  summary: `What capacity, dropless routing and grouped matrix multiplies change when ${M.name} trains with experts spread over ${R} GPUs.`,
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '6.12 A real layout: Llama 3 405B', nextHref: '#/6.12/1',
  metrics: [{ key: 'where', label: 'What' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What expert parallel splits, and what it leaves copied', step: 2 },
    { text: 'Why the all-to-alls must hide behind compute', step: 4 },
    { text: 'Capacity against dropless routing', step: 7 },
    { text: 'What grouped multiplies fix', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t6-expert-parallel-training.py', import.meta.url), 'The sizes for Qwen3-30B-A3B on one node, and a seeded toy router that shows capacity drops, dropless routing and grouped multiplies. Change the skew weights or the capacity factors and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t6-expert-parallel-training/math.js'),
  },
};
