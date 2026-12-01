// Lesson 6.1: the map of distributed training. Every fact comes from ./math.js; no number is typed here
// (tests/check-t6-map.mjs fails if one is).
import {
  story, quiz, say, FORMULA, LL, SEQ, SEQS, CLUSTER, NODE, LAYOUTS, L3_TABLE, ZERO_STAGES, GPU,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, gb, times, pct, f1, mb, secs,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (need, cuts, cost) => ({ need: metric(need, 'what a step needs'), cuts: metric(cuts, 'what gets cut'), cost: metric(cost, 'what it costs') });
const G = (b) => `${gb(b)} GB`;
const bil = (x) => `${(x / 1e9).toFixed(2)} billion`;
const lay = (id) => s.lay.find((l) => l.id === id);
const zeroName = (l) => (l.zero ? `ZeRO-${l.zero}` : 'none');

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'Press run on a 70B model',
    body: [
      `<p>Our running example is Llama 3.1 70B, trained on H100 cards with ${GPU.gb} GB each. Its config file gives ${fmtInt(LL.L)} layers, a hidden size of ${fmtInt(LL.h)} and a feed-forward width of ${fmtInt(LL.ff)}. Adding up every matrix (our arithmetic, below) gives ${fmtInt(s.psi)} parameters, about ${bil(s.psi)}.</p>`,
      `<p>One <b>training step</b> reads a batch of text, runs the model forward, runs backward to get gradients, and updates the weights. The question for this lesson: what does that step need, and which kind of parallelism cuts which part of it? This is a map. The maths of each cut comes in later lessons; here we only count.</p>`,
      `<p>We count four things: bytes for the weights and their training state, bytes for activations, the work in FLOPs (one FLOP is one add or multiply), and what must travel between GPUs.</p>`,
    ],
    callout: { kind: 'insight', text: 'Parallelism is a set of cuts. Each cuts one thing, and each pays in traffic.' },
    changes: [['+', 'a model with no room on one card']], metrics: chips('a 70B model', 'nothing yet', 'none yet'),
    scene: () => textCard('One step of Llama 3.1 70B', [
      `${fmtInt(LL.L)} layers, hidden size ${fmtInt(LL.h)}`,
      `${fmtInt(s.psi)} parameters`,
      `one H100 card: ${GPU.gb} GB`,
      'four things to count',
    ], 'count before you split'),
  },
  {
    short: 'Weights', chapter: 'concept', title: 'The weights alone are too big',
    body: [
      `<p>Each parameter is stored in BF16 (a half-size number that takes two bytes). ${fmtInt(s.psi)} × ${LL.bytesPer} bytes = ${fmtInt(s.weights)} bytes. The saved index file of the model lists a total of ${fmtInt(LL.indexBytes)} bytes, so our count matches it to the byte.</p>`,
      `<p>That is ${G(s.weights)}. One card holds ${GPU.gb} GB (NVIDIA's H100 page: "${say('h100')}", the SXM column is the first). So even to <i>run</i> the model you need at least ${s.weightCards} cards, before a single gradient.</p>`,
      `<p>Training needs much more than the weights. The next step counts it.</p>`,
    ],
    callout: { kind: 'tip', text: 'Check your parameter count against the total size in the index file: bytes ÷ bytes per weight.' },
    changes: [['+', `${G(s.weights)} of weights`]], metrics: chips(G(s.weights), 'nothing yet', `${s.weightCards} cards`),
    scene: () => barsCard('Weights against one card (GB)', [
      { label: 'one card', v: s.card, text: G(s.card), color: COL.own },
      { label: 'the weights', v: s.weights, text: G(s.weights), color: COL.changed },
    ], 'weights alone do not fit'),
  },
  {
    short: 'State', chapter: 'concept', title: 'Sixteen bytes for every parameter',
    body: [
      `<p>Lesson 3.3 counted what mixed-precision Adam keeps per parameter: weights ${s.bf16} bytes, gradients ${s.bf16}, and ${s.kParts} for the optimizer side (an FP32 copy of the weights, plus Adam's two running averages, each ${s.fp32} bytes). That is ${s.bpp} bytes per parameter. The ZeRO paper calls these the <b>model states</b>.</p>`,
      `<p>${FORMULA.bytes}: ${fmtInt(s.psi)} × ${s.bpp} = ${G(s.state)}, which is ${s.overCard.toFixed(2)} cards of ${GPU.gb} GB, so at least ${s.minCards} cards for the state alone (our arithmetic).</p>`,
      `<p>The Llama 3 paper states the goal of its layout in these terms: the layout "${say('l3Fit')}". The state is the first thing every kind of parallelism has to cut.</p>`,
    ],
    callout: { kind: 'insight', text: FORMULA.bytes },
    changes: [['+', `${G(s.state)} of training state`]], metrics: chips(G(s.state), 'weights and optimizer', `${s.minCards} cards or more`),
    scene: () => tableCard('Bytes per parameter (lesson 3.3)', [['part', 14, 'start'], ['bytes', 406, 'end']],
      [...s.parts.map(([n, b]) => [n, String(b)]), ['total', String(s.bpp)]], `${G(s.state)} for 70B`, 4),
  },
  {
    short: 'Activations', chapter: 'concept', title: 'Activations come on top',
    body: [
      `<p>Backward needs the values the forward pass produced, the <b>activations</b> (lesson 3.4). They grow with the sequence length and the batch. Korthikanti et al. count them per layer; their formula is "${say('korthNoMp')}", so it is the count before any of the splits in this lesson.</p>`,
      `<p>For one ${fmtInt(SEQ)}-token sequence at Llama 3.1 70B's width, depth and heads (our arithmetic with their formula): keeping everything, ${G(s.act.none)}. Dropping the attention scores and recomputing them, ${G(s.act.sel)}. Keeping only each layer's input and recomputing the rest, ${G(s.act.full)}.</p>`,
      `<p>Even the smallest of these takes over a tenth of a card. And this is for one sequence, with the state still to add. So the card holds the share of the state that is left, plus whatever activations fit in the rest.</p>`,
    ],
    callout: { kind: 'warn', text: 'Activations are not in the sixteen bytes. Leave room for them when you divide the state.' },
    changes: [['+', `${G(s.act.sel)} to ${G(s.act.full)} of activations per sequence`]], metrics: chips(G(s.act.sel), 'recompute or split', 'extra forward work'),
    scene: () => barsCard(`Activations, one ${fmtInt(SEQ)}-token sequence (GB)`, [
      { label: 'keep all', v: s.act.none, text: G(s.act.none), color: COL.changed },
      { label: 'no scores', v: s.act.sel, text: G(s.act.sel), color: COL.mixed },
      { label: 'inputs only', v: s.act.full, text: G(s.act.full), color: COL.hit },
    ], 'keep less, recompute more'),
  },
  {
    short: 'Time', chapter: 'concept', title: 'The work: why one card is also too slow',
    body: [
      `<p>Lesson 3.2 counted training work as ${FORMULA.flops}. For Llama 3.1 70B that is ${(s.flopsTok / 1e9).toFixed(0)} billion FLOPs per token, and ${(s.flopsSeq / 1e15).toFixed(2)} quadrillion (PFLOPs) for one ${fmtInt(SEQ)}-token sequence.</p>`,
      `<p>The H100 page lists BF16 at "${say('h100Bf16')}" with a star: the figure is with sparsity, so the dense number is half, ${f1(s.peakTf)} teraFLOPS. At that peak, which no real run reaches, one sequence takes ${s.oneGpuSeq.toFixed(2)} s on one card. A step of ${fmtInt(SEQS)} sequences (our pick) takes ${secs(s.oneGpuStep)} on one card and ${secs(s.clusterStep)} on ${CLUSTER} cards, if the work splits perfectly. These are floors by our arithmetic, not measurements.</p>`,
      `<p>So there are two reasons to use many GPUs: the state does not fit, and one card is too slow. Different cuts help with different reasons.</p>`,
    ],
    callout: { kind: 'insight', text: 'Memory says how to cut the model. Time says how many GPUs.' },
    changes: [['+', `${secs(s.oneGpuStep)} on one card, at peak`]], metrics: chips(`${(s.flopsSeq / 1e15).toFixed(2)} PFLOPs a sequence`, 'work across cards', 'traffic between cards'),
    scene: () => barsCard(`One step of ${fmtInt(SEQS)} sequences, at peak`, [
      { label: 'one card', v: s.oneGpuStep, text: secs(s.oneGpuStep), color: COL.changed },
      { label: `${CLUSTER} cards`, v: s.clusterStep, text: secs(s.clusterStep), color: COL.hit },
    ], 'time is the second reason'),
  },
  {
    short: 'Data and ZeRO', chapter: 'concept', title: 'Data parallel splits the batch; ZeRO splits the state',
    body: [
      `<p><b>Data parallelism</b> (DP) gives every GPU a full copy of the model and a different slice of the batch. After backward, the GPUs average their gradients so all copies take the same update (lesson 6.2). Megatron-LM's paper describes it: "${say('megaDp')}"</p>`,
      `<p>It cuts the work per GPU, not the memory. The ZeRO paper says plain data parallelism "${say('zeroDp')}". On ${CLUSTER} GPUs each still holds ${G(lay('dp').bytes)}.</p>`,
      `<p><b>ZeRO</b> shards that redundant state over the data-parallel GPUs, in three stages. On ${CLUSTER} GPUs, per GPU (our arithmetic): ${s.zs.map((z) => `${z.name} (${z.cuts}) ${G(z.bytes)}, ${times(z.ratio, 1)} less`).join('; ')}. FSDP is, in our reading, the same idea as the last stage (lesson 6.6). Llama 3's training used FSDP (fully sharded data parallelism); the paper describes it as "${say('l3Fsdp')}".</p>`,
    ],
    callout: { kind: 'tip', text: `ZeRO-1 alone cannot reach ${times(s.zLimit, 0)}: the weights and gradients stay whole. Only the last stage cuts them.` },
    changes: [['~', 'DP: same state, smaller batch each'], ['-', `ZeRO: ${G(s.zs[2].bytes)} per GPU at ${CLUSTER} ranks`]],
    metrics: chips('a full copy each', 'DP: batch; ZeRO: state', 'gradient sync a step'),
    scene: () => tableCard(`State per GPU on ${CLUSTER} GPUs, DP only`, [['sharding', 14, 'start'], ['GB', 406, 'end']],
      [['none', gb(lay('dp').bytes)], ...s.zs.map((z) => [z.name, gb(z.bytes)])], 'sharding the state', 3),
  },
  {
    short: 'Tensor', chapter: 'concept', title: 'Tensor parallel cuts every layer',
    body: [
      `<p><b>Tensor parallelism</b> (TP) splits each weight matrix across GPUs. The Llama 3 paper: "${say('l3Tp')}" Megatron-LM splits a layer so that, in its MLP block, it "${say('megaMlp')}"; lessons 4.5 and 4.6 show how.</p>`,
      `<p>Every GPU now holds a share of every layer, so the state falls with the TP degree: ${G(lay('tp').bytes)} per GPU at degree ${lay('tp').tp} with ${lay('tp').dp} copies (our arithmetic). The degree must divide the head counts: ${LL.heads} query heads give ${s.heads.perTp} per GPU, and ${LL.kv} key-value heads give ${s.heads.kvPerTp} per GPU, at degree ${lay('tp').tp}.</p>`,
      `<p>The price is traffic in the middle of every layer. In our count (lesson 4.6), each layer does ${s.tp.msgs / LL.L} all-reduces per sequence, forward and backward, each on a tensor of ${mb(s.msg)} (${fmtInt(SEQ)} tokens × ${fmtInt(LL.h)} × ${LL.bytesPer} bytes): ${s.tp.msgs} messages, ${G(s.tp.bytes)} of message bytes per sequence. That is why TP stays inside a server: the Llama 3 paper says "${say('l3Nvlink')}" and NVIDIA lists "${say('nvlink')}". One InfiniBand port (NDR, ${s.links.ibGBs} GB/s our arithmetic from the datasheet's ${say('ibPort')}) is ${times(s.links.ratio, 0)} slower (the sources do not say whether each figure counts one direction or both, so the ratio is rough).</p>`,
    ],
    callout: { kind: 'warn', text: 'TP traffic grows with the tokens and happens in every layer. Keep it on the fastest link.' },
    changes: [['-', `state ${times(lay('tp').ratio, 0)} smaller per GPU at TP ${lay('tp').tp}`], ['+', `${s.tp.msgs} all-reduces per sequence`]],
    metrics: chips(`${G(lay('tp').bytes)} per GPU`, 'every layer', `${G(s.tp.bytes)} per sequence`),
    scene: () => barsCard('Link speed per GPU or port (GB/s)', [
      { label: 'NVLink', v: s.links.nvGBs, text: String(s.links.nvGBs), color: COL.hit },
      { label: 'InfiniBand', v: s.links.ibGBs, text: String(s.links.ibGBs), color: COL.changed },
    ], 'TP needs the fast one'),
  },
  {
    short: 'Pipeline', chapter: 'concept', title: 'Pipeline parallel cuts the layers',
    body: [
      `<p><b>Pipeline parallelism</b> (PP) gives each group of GPUs a block of consecutive layers, called a stage. The Llama 3 paper: "${say('l3Pp')}". GPipe adds the trick that keeps the stages busy: "${say('gpipe')}"</p>`,
      `<p>With ${s.pp.stages} stages, each holds ${s.pp.perStage} of the ${fmtInt(LL.L)} layers (lessons 4.7 and 6.9). Only the activations at a stage border cross the wire: one tensor of ${mb(s.msg)} per micro-batch of one sequence, at each of ${s.pp.boundaries} borders. Going forward and coming back (the gradient has the same size, our reading), that is ${s.pp.msgs} messages, ${G(s.pp.bytes)} of message bytes (our arithmetic). Compare ${G(s.tp.bytes)} for TP in the same step. That small traffic is why pipeline stages can sit in different servers.</p>`,
      `<p>The costs are different: idle time while the pipeline fills and drains (the <b>bubble</b>), and the first and last stages hold the embedding matrices, about ${pct(s.embedShare, 0)} of the parameters, so stages are uneven (the Llama 3 paper lists memory imbalance and computation imbalance among its pipeline problems). The ZeRO paper summarises it: "${say('zeroPp')}".</p>`,
    ],
    callout: { kind: 'insight', text: 'PP sends little but leaves GPUs idle. TP sends a lot and keeps them busy.' },
    changes: [['-', `${s.pp.perStage} layers per GPU group at ${s.pp.stages} stages`], ['+', 'a bubble to hide']],
    metrics: chips('a block of layers', 'the layers', `${mb(s.msg)} per border`),
    scene: () => barsCard(`Bytes sent per sequence, TP against PP (GB)`, [
      { label: 'TP, all layers', v: s.tp.bytes, text: G(s.tp.bytes), color: COL.changed },
      { label: 'PP, borders', v: s.pp.bytes, text: G(s.pp.bytes), color: COL.hit },
    ], 'PP sends much less'),
  },
  {
    short: 'Sequence and experts', chapter: 'concept', title: 'Context parallel cuts the sequence',
    body: [
      `<p><b>Context parallelism</b> (CP) cuts along the token axis. The Llama 3 paper: "${say('l3Cp')}" It matters when the sequence is long, because activations grow with it: at ${fmtInt(L3_TABLE[2].seq)} tokens (${times(s.seqRatio, 0)} longer than ${fmtInt(SEQ)}) the paper's last row runs context parallelism at degree ${L3_TABLE[2].cp}. The cost is that attention needs keys and values from other chunks (lesson 6.10).</p>`,
      `<p>Two more names you will meet. <b>Sequence parallelism</b> (lesson 6.8) cuts the activations that tensor parallelism leaves full-size (Korthikanti et al. introduce it; our reading). <b>Expert parallelism</b> spreads the experts of a mixture-of-experts model; Llama 3.1 70B is dense, with no experts, so it does not apply here (lessons 4.8 and 6.11).</p>`,
    ],
    callout: { kind: 'tip', text: 'Short sequences: skip CP. Long sequences: it is the cut that fits activations.' },
    changes: [['-', 'activations split along the sequence'], ['+', 'keys and values travel']],
    metrics: chips('a long sequence', 'tokens per GPU', 'keys and values move'),
    scene: () => textCard('Where each cut applies', [
      'DP: the batch',
      'ZeRO and FSDP: the state, across copies',
      'TP: every matrix, inside a server',
      'PP: blocks of layers',
      'CP: the tokens of one sequence',
    ], 'every cut has a target'),
  },
  {
    short: 'The map', chapter: 'concept', title: 'The map: what each cut removes and costs',
    body: [
      `<p>Put the five cuts side by side for Llama 3.1 70B at ${fmtInt(SEQ)} tokens (our reading of the sources above):</p>`,
      `<p><b>DP</b>: cuts the batch per GPU. Costs a gradient sync once per step, of ${G(s.dpGrad.whole)} of BF16 gradients at no model split, ${G(s.dpGrad.tp8)} per GPU at TP ${lay('tp').tp}, ${G(s.dpGrad.tp8pp8)} at TP ${lay('tpall').tp} with PP ${lay('tpall').pp}. It does not grow with the tokens.</p>`,
      `<p><b>ZeRO and FSDP</b>: cut the state across copies. Cost: extra gathers of the weights and shards of the gradients (lesson 6.6).</p>`,
      `<p><b>TP</b>: cuts every layer. Cost: ${s.tp.msgs} messages of ${mb(s.msg)} per sequence. <b>PP</b>: cuts the layers. Cost: a bubble and ${mb(s.msg)} per border. <b>CP</b>: cuts the tokens. Cost: keys and values move.</p>`,
    ],
    callout: { kind: 'insight', text: 'DP and ZeRO traffic follows the model. TP, PP and CP traffic follows the tokens.' },
    changes: [['~', 'each cut pays in a different kind of traffic']],
    metrics: chips('five cuts', 'one target each', 'traffic of its own'),
    scene: () => textCard('Cut and price', [
      'DP: batch; gradients once per step',
      'ZeRO: state; gathers of weights',
      'TP: matrices; messages every layer',
      'PP: layers; a bubble',
      'CP: tokens; keys and values',
    ], 'each cut has a price'),
  },
  {
    short: 'Layouts', chapter: 'concept', title: `Six layouts on ${CLUSTER} GPUs`,
    body: [
      `<p>The layouts combine as a product: ${FORMULA.gpus}. Count the state per GPU for ${CLUSTER} cards, ${NODE} in each server (the Llama 3 paper: "${say('l3Gpus')}"), in the formula ${FORMULA.zero3} when ZeRO-3 shards the copies. Our arithmetic, state only, before activations, dividing the layers evenly:</p>`,
      `<p>${s.lay.map((l) => `TP ${l.tp}, PP ${l.pp}, DP ${l.dp}, ${zeroName(l)}: ${G(l.bytes)} (${l.fits ? 'fits' : 'does not fit'})`).join('; ')}.</p>`,
      `<p>Plain copies and ZeRO-1 fail. ZeRO-3 over all ${CLUSTER} fits, tied with the last layout for the most room, but every step gathers weights across the whole cluster. Tensor parallelism inside a server plus pipeline stages across servers also fits. Which is better depends on the network and the activations, and the later lessons measure it.</p>`,
    ],
    callout: { kind: 'tip', text: 'Check each layout twice: the product equals the GPU count, and the state fits with room for activations.' },
    changes: [['+', `${s.fitCount} of ${s.layoutCount} layouts fit`]],
    metrics: chips('state per GPU', 'set by the layout', 'traffic of its own'),
    scene: () => tableCard(`${CLUSTER} GPUs, state per GPU`, [['layout', 14, 'start'], ['shard', 250, 'start'], ['GB', 406, 'end']],
      s.lay.map((l) => [`TP ${l.tp} PP ${l.pp} DP ${l.dp}`, zeroName(l), gb(l.bytes)]), 'which layouts fit', 4),
  },
  {
    short: 'A real run', chapter: 'result', title: 'A real layout, and where we go next',
    body: [
      `<p>Meta's paper lists the settings of Llama 3 405B pre-training (a different model from our 70B, on H100 cards): ${L3_TABLE.map((r) => `${fmtInt(r.gpus)} GPUs with TP ${r.tp}, CP ${r.cp}, PP ${r.pp}, DP ${r.dp} at ${fmtInt(r.seq)} tokens`).join('; ')}. In each row the four degrees multiply to the GPU count: ${s.l3.map((r) => fmtInt(r.prod)).join(', ')}.</p>`,
      `<p>Tensor parallelism at the server size, pipeline across servers, data parallelism (FSDP) for the rest, and context parallelism only for the long sequences: the same map, used at scale. Lesson 6.12 reads this layout in full.</p>`,
      `<p>Next: how data parallelism makes eight GPUs that see different data end each step with the same weights (lesson 6.2).</p>`,
    ],
    callout: { kind: 'tip', text: 'Count first, split second: state, activations, work, traffic.' },
    changes: [['+', 'four cuts used together']],
    metrics: chips('four counts', 'the right cut each', 'the right link'),
    scene: () => textCard('Llama 3 405B, pre-training', [
      ...s.l3.map((r) => `${fmtInt(r.gpus)}: TP ${r.tp} CP ${r.cp} PP ${r.pp} DP ${r.dp}`),
      `longest sequence: ${fmtInt(L3_TABLE[2].seq)} tokens`,
    ], 'the same map at scale'),
  },
];

export const lesson = {
  id: 't6-map', number: '6.1', track: 'Track 6: Distributed training', section: 'Lessons',
  title: 'The map',
  summary: `What one training step of a 70B model needs in memory, work and traffic, and which kind of parallelism cuts which part. Counting only, with Llama 3.1 70B on H100 cards.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '6.2 Data parallel', nextHref: '#/6.2/1',
  metrics: [{ key: 'need', label: 'Needs' }, { key: 'cuts', label: 'Cuts' }, { key: 'cost', label: 'Costs' }],
  legend: [],
  goals: [
    { text: 'Count the state, activations and work of a step', step: 3 },
    { text: 'Say what data parallel and ZeRO each cut', step: 6 },
    { text: 'Compare tensor and pipeline traffic', step: 8 },
    { text: 'Check a layout: the product and the memory', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t6-map.py', import.meta.url), `The parameter count of Llama 3.1 70B from its config, the bytes of one training step, and the state per GPU for six layouts on ${CLUSTER} GPUs. Change a layout and run it again.`),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t6-map/math.js'),
  },
};
