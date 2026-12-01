// Lesson 6.12: a real layout, Llama 3 405B. Every fact comes from ./math.js; no number is typed here
// (tests/check-t6-real-layout-llama.mjs fails if one is).
import {
  story, quiz, say, FORMULA, EXPR, M, TABLE4, FIG5, BUBBLE_V, ORDER, GPU, LINK, NODE, RACK, POD, BYTES, BITS, TOKENS_T, TP_PER_LAYER,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, gb, times, pct, fmtMB, fmtGB, fmtMs, f1, f2,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const [R1, R2, R3] = s.rows;
const metric = (v, sub) => ({ v, tone: '', sub });
const chips = (a, b, c) => ({ a: metric(a, 'what we look at'), b: metric(b, 'what it shows'), c: metric(c, 'what it costs') });
const G = (b) => `${gb(b)} GB`;
const bil = (x) => `${(x / 1e9).toFixed(1)} billion`;
const D = (d) => d.toUpperCase();
const link = (d) => (d === 'tp' ? 'NVLink' : 'network');

const steps = [
  {
    short: 'The run', chapter: 'problem', title: 'The biggest run in the Llama 3 paper',
    body: [
      `<p>Lesson 6.1 drew the map of parallelism on a small cluster. This lesson reads a real layout: the settings Meta used to pre-train Llama 3 405B. On the hardware, the paper says: "${say('l3Compute')}". And: "${say('l3Server')}"</p>`,
      `<p>From the sizes in Table 3 of the paper (${fmtInt(M.L)} layers, hidden size ${fmtInt(M.h)}, feed-forward width ${fmtInt(M.ff)}) we add up ${fmtInt(s.psi)} parameters, about ${bil(s.psi)} (our arithmetic). As training state at ${s.bytesPer} bytes per parameter (lesson 6.1) that is ${fmtInt(s.stateGB)} GB, which is ${fmtInt(s.stateCards)} cards of ${GPU.gb} GB for the state alone.</p>`,
      `<p>Table 4 of the paper lists three settings of the four kinds of parallelism. The question: why did each degree land where it did? We take them one at a time.</p>`,
    ],
    callout: { kind: 'insight', text: 'A real layout is a table of four numbers whose product is the GPU count. Each number has a reason.' },
    changes: [['+', `${fmtInt(s.psi)} parameters`], ['+', `${TABLE4.length} settings to explain`]],
    metrics: chips(bil(s.psi), 'one model', `${fmtInt(R2.gpus)} GPUs`),
    scene: () => tableCard('Llama 3 405B, Table 4 of the paper', [['GPUs', 14, 'start'], ['TP CP PP DP', 190, 'start'], ['tokens', 406, 'end']],
      s.rows.map((r) => [fmtInt(r.gpus), `${r.tp}  ${r.cp}  ${r.pp}  ${r.dp}`, fmtInt(r.seq)]), 'three real settings', -1),
  },
  {
    short: 'Checks', chapter: 'concept', title: 'Two checks the table must pass',
    body: [
      `<p>First, the four degrees multiply to the GPU count: ${FORMULA.gpus}. For the first row, ${R1.tp} × ${R1.cp} × ${R1.pp} × ${R1.dp} = ${fmtInt(R1.prod)}. All three rows pass (the test runs them).</p>`,
      `<p>Second, the batch. ${FORMULA.tokens}. The paper lists sequences per data-parallel group, so for the first row: ${R1.dp} × ${R1.bpd} × ${fmtInt(R1.seq)} = ${fmtInt(R1.tokens)} tokens. The paper prints a rounded figure; all three rows give the same ${fmtInt(R1.tokens)} (our arithmetic). Context parallelism does not multiply the batch: it cuts one sequence into pieces.</p>`,
      `<p>One more check on the model. ${FORMULA.flops} (lesson 3.2). The training budget in the paper is ${EXPR.budget}. Divide: ${f1(s.impliedTokens / 1e12)} trillion tokens. The paper's own words: "${say('l3Tokens')}". That is the same ${TOKENS_T} trillion. The numbers agree (our arithmetic).</p>`,
    ],
    callout: { kind: 'tip', text: 'Multiply before you read. If a published layout does not multiply out, you have misread a column.' },
    changes: [['+', `${fmtInt(R1.tokens)} tokens in every batch`]],
    metrics: chips(`${fmtInt(R1.tokens)} tokens`, 'same in each row', 'a fixed batch'),
    scene: () => tableCard('The batch is the same in each row', [['GPUs', 14, 'start'], ['DP × sequences × length', 406, 'end']],
      s.rows.map((r) => [fmtInt(r.gpus), `${r.dp} × ${r.bpd} × ${fmtInt(r.seq)}`]), `${fmtInt(R1.tokens)} tokens each`, -1),
  },
  {
    short: 'Ranks', chapter: 'concept', title: 'GPUs as a grid: four coordinates each',
    body: [
      `<p>The paper numbers the GPUs so that each one has four coordinates, one per kind of parallelism. Its order is "${say('l3Order')}": as the GPU number counts up, the tensor-parallel index changes fastest. As a formula (our reading of the paper's Figure 5): ${FORMULA.stride}.</p>`,
      `<p>The paper draws ${FIG5.tp * FIG5.cp * FIG5.pp * FIG5.dp} GPUs with degree ${FIG5.tp} in each. Its text says "${say('l3Groups')}" The first two GPUs share a tensor-parallel group. Our code reproduces this: the groups of GPU ${s.f5.tp[0]} are ${ORDER.map((d) => `${D(d)} [${s.f5[d].join(', ')}]`).join(', ')}. The rule: the step between neighbours in a group is the product of all the degrees listed before it.</p>`,
      `<p>In the long-sequence row, the tensor-parallel group is ${R3.tp} neighbouring GPU numbers, the context group is spaced ${fmtInt(R3.stride.cp)} apart, the pipeline group ${fmtInt(R3.stride.pp)} apart and the data-parallel group ${fmtInt(R3.stride.dp)} apart. Groups with a small step sit close together in the building.</p>`,
    ],
    callout: { kind: 'insight', text: 'The order sets who sits close. The first in the list sits closest, and the paper puts the most talkative split there.' },
    changes: [['+', 'four coordinates for every GPU']],
    metrics: chips(`${D(ORDER[0])} first`, 'who sits close', 'the order decides'),
    scene: () => tableCard('Step between group members, long-sequence row', [['split', 14, 'start'], ['group size', 250, 'end'], ['step in GPU number', 406, 'end']],
      ORDER.map((d) => [D(d), String(R3.sz[d]), fmtInt(R3.stride[d])]), 'neighbours by order', 0),
  },
  {
    short: 'Tensor', chapter: 'concept', title: `Why tensor parallelism stops at ${NODE}: one server`,
    body: [
      `<p>Tensor parallelism cuts every matrix and sends messages inside every layer (lesson 6.1). The paper: "${say('l3Inner')}" A server has ${NODE} GPUs joined by NVLink, which NVIDIA lists for the H100 as "${say('nvlink')}". Between servers the paper says "${say('l3Net')}", which is ${s.tp.netGBs} GB/s per GPU (our arithmetic: ${LINK.ibGbit} gigabits ÷ ${BITS} bits per byte), ${times(s.tp.ratio, 0)} slower.</p>`,
      `<p>Our rough count for the second row (${fmtInt(R2.seq)} tokens, ${R2.tflops} TFLOPs per GPU from the table). One tensor-parallel message is ${fmtInt(R2.seq)} tokens × ${fmtInt(M.h)} × ${BYTES.w} bytes = ${fmtMB(s.tp.msg)}. With ${TP_PER_LAYER} all-reduces per layer (lesson 4.6) and ${s.tp.layersPer} layers per pipeline stage on average, a GPU sends ${fmtGB(s.tp.bytes)} per sequence. Its share of the compute takes ${fmtMs(s.tp.compute)}.</p>`,
      `<p>On NVLink those bytes take ${fmtMs(s.tp.nvS)}, ${pct(s.tp.nvShare, 1)} of the compute time. Over the network they would take ${fmtMs(s.tp.netS)}, ${pct(s.tp.netShare, 1)}. We ignore ring factors and overlap, so this is a size, not a prediction. It shows why the tensor-parallel degree stops at the server size.</p>`,
    ],
    callout: { kind: 'warn', text: 'Tensor parallelism across servers would put its messages on the slow link in every layer.' },
    changes: [['~', `TP = ${R1.tp}: one server`], ['-', `${pct(s.tp.netShare, 0)} of compute on the network, avoided`]],
    metrics: chips(`${fmtMs(s.tp.nvS)} on NVLink`, `${fmtMs(s.tp.netS)} on network`, `${pct(s.tp.nvShare, 1)} of compute`),
    scene: () => barsCard('TP messages per sequence, one GPU (ms)', [
      { label: 'compute', v: s.tp.compute * 1000, text: fmtMs(s.tp.compute), color: COL.own },
      { label: 'NVLink', v: s.tp.nvS * 1000, text: fmtMs(s.tp.nvS), color: COL.hit },
      { label: 'network', v: s.tp.netS * 1000, text: fmtMs(s.tp.netS), color: COL.changed },
    ], 'why TP stays in a server'),
  },
  {
    short: 'Memory', chapter: 'concept', title: 'What each GPU has to hold',
    body: [
      `<p>The paper states the goal: the layout "${say('l3Fit')}". Tensor and pipeline parallelism cut the model ${R1.m} ways (${R1.tp} × ${R1.pp}). Context parallelism does not cut parameters: every context-parallel GPU holds the same share (our reading).</p>`,
      `<p>If that were all, each GPU would hold ${G(R1.noShard)} of training state at ${s.bytesPer} bytes per parameter (our arithmetic with lesson 6.1's count; the paper does not give its bytes). That fits in ${GPU.gb} GB, but leaves only ${G(s.roomNoShard)} for activations.</p>`,
      `<p>So the data-parallel copies also shard the state. The paper calls this FSDP (fully sharded data parallelism, lesson 6.6). The next step shows what it keeps whole and what it splits.</p>`,
    ],
    callout: { kind: 'insight', text: 'Model parallelism cuts the model. The data-parallel group then shards what is left.' },
    changes: [['-', `${R1.m}-way cut of the state`], ['~', 'the rest is sharded by FSDP']],
    metrics: chips(G(R1.noShard), 'before DP sharding', `${G(s.roomNoShard)} left`),
    scene: () => barsCard('State per GPU from the model cut alone (GB)', [
      { label: 'the card', v: s.card, text: G(s.card), color: COL.own },
      { label: 'TP × PP cut', v: R1.noShard, text: G(R1.noShard), color: COL.changed },
    ], 'not much room left'),
  },
  {
    short: 'FSDP', chapter: 'concept', title: 'Data parallel is FSDP, without resharding',
    body: [
      `<p>The paper: "${say('l3Fsdp')}" In our reading: the optimizer states and gradients are split across the data-parallel group, but each GPU keeps its whole weight shard after the forward pass, so backward needs no second gather of the weights.</p>`,
      `<p>Our arithmetic (${BYTES.w} bytes of weights, ${BYTES.g + BYTES.o} for the rest). The weights kept are ${G(R1.held)} per GPU in every row. The sharded rest is ${G(R1.shard)}, ${G(R2.shard)} and ${G(R3.shard)} in the three rows, so the totals are ${G(R1.state)}, ${G(R2.state)} and ${G(R3.state)}. Full resharding would give ${G(R1.z3)}, ${G(R2.z3)} and ${G(R3.z3)}.</p>`,
      `<p>So the saved gather costs a few gigabytes of an ${GPU.gb} GB card: the paper trades a little memory for less traffic. The paper also notes "${say('l3Fp32')}", so real gradients are larger than our ${BYTES.g}-byte count; treat our totals as a lower bound. Data parallelism is the outermost split: "${say('l3Outer')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'FSDP without resharding keeps weights whole: a small memory cost buys one fewer gather.' },
    changes: [['+', `${G(R1.held)} of weights kept per GPU`], ['-', 'the second weight gather']],
    metrics: chips(G(R2.state), 'per GPU, second row', `${G(R2.room)} left over`),
    scene: () => tableCard('State per GPU (GB), our arithmetic', [['GPUs', 14, 'start'], ['kept', 170, 'end'], ['sharded', 290, 'end'], ['total', 406, 'end']],
      s.rows.map((r) => [fmtInt(r.gpus), gb(r.held), gb(r.shard), gb(r.state)]), 'weights kept, rest sharded', -1),
  },
  {
    short: 'Pipeline', chapter: 'concept', title: `Pipeline parallel: ${R1.pp} stages and a bubble`,
    body: [
      `<p>Pipeline parallelism gives each group of GPUs a block of layers (lesson 6.9). The model has ${fmtInt(M.L)} layers and the table uses ${R1.pp} stages. The paper balances the ends: "${say('l3Ends')}" In our reading, one layer fewer on each end stage gives ${s.midStages} middle stages of ${s.mid} layers and two end stages of ${s.ends}: ${s.midStages} × ${s.mid} + ${s.endStages} × ${s.ends} = ${fmtInt(M.L)}. The paper does not list its layer counts, so this is a possible split, not a quote.</p>`,
      `<p>The cost is idle time while the pipeline fills and drains: the bubble. The paper gives its size with ${FORMULA.bubble}, where PP is the number of stages, M the number of micro-batches (small pieces of the batch) and V the number of stages each GPU group holds. We read it as idle time over useful time.</p>`,
      `<p>A what-if (our arithmetic): if one sequence were one micro-batch, M would equal the sequences per group in the table. The three rows then give ${s.rows.map((r) => f2(r.bubble[0])).join(', ')} for V = ${BUBBLE_V[0]}, and ${s.rows.map((r) => f2(r.bubble[1])).join(', ')} for V = ${BUBBLE_V[1]} (the paper's Figure 6 example). The paper does not give its micro-batch size or V for Table 4, so we do not claim the real bubble. It does say the usual schedules have a limit: "${say('l3Batch')}" and it changes its schedule so the batch can be set freely.</p>`,
    ],
    callout: { kind: 'warn', text: 'Fewer micro-batches per stage means a larger bubble. That is why the paper made its schedule flexible.' },
    changes: [['-', `${s.mid} layers per middle stage`], ['+', 'a bubble to hide']],
    metrics: chips(`${R1.pp} stages`, `${s.mid} and ${s.ends} layers`, 'a bubble'),
    scene: () => tableCard('Bubble ratio, what-if M = sequences per group', [['GPUs', 14, 'start'], ['M', 170, 'end'], [`V = ${BUBBLE_V[0]}`, 290, 'end'], [`V = ${BUBBLE_V[1]}`, 406, 'end']],
      s.rows.map((r) => [fmtInt(r.gpus), String(r.bpd), f2(r.bubble[0]), f2(r.bubble[1])]), 'fewer micro-batches, more bubble', -1),
  },
  {
    short: 'Context', chapter: 'concept', title: `Context parallel: ${R3.cp} only for the long run`,
    body: [
      `<p>The first two rows have context parallelism of ${R1.cp}: no cut. At ${fmtInt(R1.seq)} tokens the paper says "${say('l3NoCkpt')}" Only the long-sequence row (${fmtInt(R3.seq)} tokens, ${times(R3.seq / R1.seq, 0)} longer) uses ${R3.cp}. The paper: "${say('l3Cp')}"</p>`,
      `<p>The split is not into ${R3.cp} blocks. ${FORMULA.chunks}: ${s.cp.chunks} chunks of ${fmtInt(s.cp.chunkTok)} tokens, and "${say('l3CpTwo')}". Rank ${s.cp.first} gets the first chunk and the last, rank ${s.cp.last} gets chunks ${s.cp.lastChunks.join(' and ')}.</p>`,
      `<p>Why pair them? Attention is causal: a token looks only backward, so a later chunk has more tokens to look at and does more work (our reading). Our arithmetic, in units where the work of a chunk grows with its position: with plain contiguous blocks the busiest rank does ${times(s.cp.imbalance, 0)} the work of the idlest. With the paired chunks every rank does the same, ${s.cp.zigMax} units.</p>`,
    ],
    callout: { kind: 'tip', text: 'Pair an early chunk with a late one, and every rank gets the same attention work.' },
    changes: [['+', `${s.cp.chunks} chunks, two per rank`], ['~', 'equal work for every rank']],
    metrics: chips(`${s.cp.chunks} chunks`, 'equal work', 'keys and values move'),
    scene: () => barsCard('Attention work per rank (relative units)', [
      { label: 'first, plain', v: s.cp.contigMin, text: String(s.cp.contigMin), color: COL.hit },
      { label: 'last, plain', v: s.cp.contigMax, text: String(s.cp.contigMax), color: COL.changed },
      { label: 'any, paired', v: s.cp.zigMax, text: String(s.cp.zigMax), color: COL.own },
    ], 'paired chunks balance the work'),
  },
  {
    short: 'All-gather', chapter: 'concept', title: 'Gather the keys and values: a choice grouped attention makes cheap',
    body: [
      `<p>Each rank holds its queries but needs the keys and values of every earlier token. The paper: its context parallelism "${say('l3CpGather')}". This is not the ring way of lesson 6.10. The paper gives two reasons; one is that "${say('l3Gqa')}".</p>`,
      `<p>GQA (grouped-query attention) means several query heads share one key-value head: ${M.heads} query heads, ${M.kv} key-value heads. After the tensor-parallel split, each GPU has ${s.cp.qHeads} query heads and ${s.cp.kvHeads} key-value head (our arithmetic).</p>`,
      `<p>For the whole ${fmtInt(R3.seq)}-token sequence in one layer, one GPU's queries are ${fmtMB(s.cp.qBytes)}, while its keys and values together are ${fmtMB(s.cp.kvBytes)}; the queries alone are ${times(s.cp.qOverK, 0)} the size of the keys alone. Only the small tensors travel. A rank receives the other ${pct(s.cp.recvShare, 1)} of them. The paper adds that the gather time stays exposed, not hidden behind compute, and judges it small beside the attention work.</p>`,
    ],
    callout: { kind: 'insight', text: 'Sharing key-value heads makes the gathered tensors small. That makes the simple gather a good choice.' },
    changes: [['+', 'keys and values gathered']],
    metrics: chips(fmtMB(s.cp.kvBytes), 'keys and values', `${times(s.cp.qOverK, 0)} smaller than Q`),
    scene: () => barsCard('One layer, whole sequence, one GPU (MB)', [
      { label: 'queries', v: s.cp.qBytes / 1e6, text: fmtMB(s.cp.qBytes), color: COL.changed },
      { label: 'keys + values', v: s.cp.kvBytes / 1e6, text: fmtMB(s.cp.kvBytes), color: COL.hit },
    ], 'only the small ones travel'),
  },
  {
    short: 'Placement', chapter: 'concept', title: 'Where the groups sit in the building',
    body: [
      `<p>The paper describes the network: "${say('l3Rack')}", and racks are joined "${say('l3Pod')}". Its parallelism methods and its scheduler are "${say('l3Topo')}".</p>`,
      `<p>Our arithmetic for the long-sequence row, from the GPU numbers of the ranks step. Take the first GPU: its tensor group touches ${R3.tpSrv} server, its context group ${R3.cpSrv} servers, its pipeline group ${R3.ppSrv} servers and its data-parallel group ${R3.dpSrv} servers. One copy of the model (TP × CP × PP) spans ${fmtInt(R3.replica)} GPUs, ${s.racksPerReplica} racks of ${RACK}, which is less than the ${fmtInt(POD)} GPUs of a pod. So, if the scheduler packs a copy together as the paper says it tries to, only data parallelism needs to cross pods.</p>`,
      `<p>The group sizes follow the same order as the links: ${ORDER.map((d) => `${D(d)} on ${link(d)}`).join(', ')}. That is the paper's rule: "${say('l3Inner')}" Our placement picture is our reading; the paper does not publish its exact placement.</p>`,
    ],
    callout: { kind: 'warn', text: 'The placement is our reading from the paper rules, not a published map.' },
    changes: [['+', `a model copy fits inside a pod`], ['~', 'only data parallelism crosses pods']],
    metrics: chips(`${fmtInt(R3.replica)} GPUs a copy`, `${s.racksPerReplica} racks`, 'less than a pod'),
    scene: () => tableCard('Servers touched by the first GPU (long-sequence row)', [['split', 14, 'start'], ['servers', 230, 'end'], ['link', 406, 'end']],
      [['tp', R3.tpSrv], ['cp', R3.cpSrv], ['pp', R3.ppSrv], ['dp', R3.dpSrv]].map(([d, n]) => [D(d), String(n), link(d)]), 'groups by link', 0),
  },
  {
    short: 'The result', chapter: 'result', title: 'Doubling the GPUs, and how to read any layout',
    body: [
      `<p>Compare the first two rows. The GPU count rises ${times(s.scale.gpusX, 0)} and only data parallelism changes (${R1.dp} to ${R2.dp}). The batch stays at ${fmtInt(R1.tokens)} tokens, so each group gets fewer sequences (${R1.bpd} to ${R2.bpd}). The paper: "${say('l3Drop')}"</p>`,
      `<p>Our arithmetic with ${FORMULA.flops}: one batch is ${f1(R1.flopsStep / 1e18)} EFLOPs, ${f1(R1.stepS)} s at ${R1.tflops} TFLOPs per GPU on the smaller cluster and ${f1(R2.stepS)} s at ${R2.tflops} on the larger: ${times(s.scale.stepX, 2)} faster for ${times(s.scale.gpusX, 0)} the GPUs. The paper writes: "${say('l3Mfu')}". Our MFU from the table's TFLOPs and the dense peak (the datasheet's "${say('h100Bf16')}" is with sparsity, so dense is half) is ${pct(R2.mfuOwn, 1)} for the second row against ${R2.mfu}% printed; we read the table's TFLOPs as rounded.</p>`,
      `<p>To read any layout: multiply the degrees, multiply the batch, put the talkative split on the fast link, count memory per GPU, and ask which split grew when the cluster grew. Lesson 6.13 turns to the other lever: syncing less often.</p>`,
    ],
    callout: { kind: 'tip', text: 'Each degree has a reason: tensor for the fast link, pipeline and FSDP for memory, context for length.' },
    changes: [['+', 'a way to read any layout']],
    metrics: chips(`${times(s.scale.stepX, 2)} faster`, `${times(s.scale.gpusX, 0)} the GPUs`, `${R2.mfu}% from ${R1.mfu}%`),
    scene: () => textCard('Four numbers, four reasons', [
      'TP: inside one server, on NVLink',
      'CP: only for the long sequences',
      'PP: layers across servers, with a bubble',
      'DP (FSDP): the outermost, shards the rest',
    ], 'each degree has a reason'),
  },
];

export const lesson = {
  id: 't6-real-layout-llama', number: '6.12', track: 'Track 6: Distributed training', section: 'Lessons',
  title: 'A real layout: Llama 3 405B',
  summary: 'Why tensor, pipeline, context and data parallelism landed where they did in the Llama 3 405B pre-training layouts, checked with our own arithmetic against the paper tables. No GPU was run.',
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '6.13 Syncing less often', nextHref: '#/6.13/1',
  metrics: [{ key: 'a', label: 'Look at' }, { key: 'b', label: 'Shows' }, { key: 'c', label: 'Costs' }],
  legend: [],
  goals: [
    { text: 'Check that a layout multiplies out', step: 2 },
    { text: 'Say why tensor parallelism stays in a server', step: 4 },
    { text: 'Count the state each GPU holds under FSDP', step: 6 },
    { text: 'Explain the paired chunks of context parallelism', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t6-real-layout-llama.py', import.meta.url), 'The parameter count of Llama 3 405B from its Table 3, the checks on Table 4, the rank groups of Figure 5, the state per GPU, the paired chunks and the tensor-parallel traffic. Change a degree and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t6-real-layout-llama/math.js'),
  },
};
