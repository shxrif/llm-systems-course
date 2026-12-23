// Lesson 4.8: Expert parallel. Every fact comes from ./math.js; no number is typed here
// (tests/check-t4-expert-parallel.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, DEMO, M, R, R2, T, SOURCES, CHECKED, WORK, DEEPER, VERSION,
  fmtInt, fmtGB, fmtMB, fmtMs, fmtUs, times, pct, f2,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), u = s.uni, h = s.hot;
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const vec = (a) => `[${a.join(', ')}]`;
const gpus = Array.from({ length: DEMO.g }, (_, g) => g);
const nodeGpus = Array.from({ length: R }, (_, g) => g);

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'A model made of experts, too big to copy',
    body: [
      `<p>Our example for this lesson is Qwen3-30B-A3B, a <b>mixture-of-experts</b> (MoE) model: instead of one big feed-forward network in each layer, it has many small ones, called <b>experts</b>, and each token uses only a few of them. Its config says ${raw(say('qwenExperts'))} and ${raw(say('qwenK'))}. (Lesson 5.42 serves this model; here we only need how the experts are spread out.) The setup: one node of ${R} H100 GPUs, BF16 weights.</p>`,
      `<p>Its weights in BF16 are ${fmtGB(s.weights)} (parameter count from the model's Hugging Face page, two bytes each: our arithmetic). The H100 page lists "${say('h100mem')}". The weights fit one card, but our reading is that they leave little room for the working memory of long chats, and a copy on every GPU repeats the cost on every GPU.</p>`,
      `<p>Our arithmetic from the config shapes: the experts hold ${fmtGB(s.expAll)} of those ${fmtGB(s.weights)}, ${pct(s.expShare)}. The question: how are experts spread over GPUs, and what does moving tokens to them cost?</p>`,
    ],
    callout: { kind: 'insight', text: 'In an MoE model the experts are almost all of the weights, so they are what we split.' },
    changes: [['+', `${fmtGB(s.expAll)} of experts to place`]], metrics: chips('every MoE layer', fmtGB(s.expAll), 'experts to split'),
    scene: () => barsCard('Weights against one card', [
      { label: 'one card', v: s.gb.card * 1e9, text: fmtGB(s.gb.card * 1e9), color: COL.own },
      { label: 'all weights', v: s.weights, text: fmtGB(s.weights), color: COL.mixed },
      { label: 'the experts', v: s.expAll, text: fmtGB(s.expAll), color: COL.changed },
    ], 'experts are most of it'),
  },
  {
    short: 'The layer', chapter: 'concept', title: 'What an expert layer does to a token',
    body: [
      `<p>In an MoE layer a small <b>router</b> scores every expert for each token and keeps the top ${s.k}. Each chosen expert is a feed-forward network; the layer's output for the token is the sum of their outputs, each scaled by its routing weight. The other ${s.E - s.k} experts do nothing for this token.</p>`,
      `<p>One expert here has ${fmtInt(s.expertParams)} parameters, ${fmtMB(s.expertBytes)} in BF16 (our arithmetic: three matrices of hidden size times the expert's inner size). The model has ${s.L} such layers with ${s.E} experts each. DeepSeek-V3, our second example, has ${s.ds.E} routed experts, ${s.ds.k} per token (${raw(say('dsExperts'))}), in ${s.ds.moe} of its ${s.ds.layers} layers (${raw(say('dsDense'))}: the first layers are ordinary dense ones).</p>`,
      `<p>Two facts matter for what follows. A token's chosen experts can be any of them, so we cannot know in advance where its work will happen. And different tokens choose different experts.</p>`,
    ],
    callout: { kind: 'tip', text: 'Router picks a few experts per token; the token needs those experts, wherever they sit.' },
    changes: [['+', `${s.k} of ${s.E} experts per token`]], metrics: chips('each MoE layer', `${s.k} of ${s.E} experts`, 'a weighted sum'),
    scene: () => textCard('One MoE layer', [
      'a router scores every expert',
      `the top ${s.k} of ${s.E} are kept`,
      'each runs on the token',
      'outputs are added, weighted',
    ], 'few experts, any of them'),
  },
  {
    short: 'Placement', chapter: 'concept', title: 'Give each GPU a block of experts',
    body: [
      `<p><b>Expert parallelism</b> (EP) is that split. Hugging Face's docs: "${say('hfIdea')}" In practice each GPU holds several experts: the docs say the expert list is cut into equal blocks (their text: "${say('hfBlocks')}" the group size) and the group size "${say('hfDivide')}".</p>`,
      `<p>For us: ${FORMULA.experts}. ${EXPR.per} experts on each of ${R} GPUs, as in the table: GPU g holds the experts from g × ${s.per} up to the next block. Each GPU then holds ${fmtGB(s.perGpuExp)} of experts instead of ${fmtGB(s.expAll)} (our arithmetic).</p>`,
      `<p>The parts that are not experts (attention, embeddings, routers: ${fmtGB(s.other)}) need a plan too. vLLM's docs give an example of eight GPUs split as tensor parallel two times data parallel four: "${say('vllmGroup')}". Our assumption: attention stays whole on every GPU (data parallel attention, as the docs say for tensor parallel size one), so each GPU keeps the full ${fmtGB(s.other)} and adds its block, ${fmtGB(s.perGpu)} in all.</p>`,
    ],
    callout: { kind: 'insight', text: 'Experts are split by block; everything else is kept whole on each GPU (in this layout).' },
    changes: [['+', `${s.per} experts per GPU`], ['-', `${fmtGB(s.expAll)} → ${fmtGB(s.perGpuExp)} of experts per GPU`]], metrics: chips('each GPU', `${s.per} experts`, `${fmtGB(s.perGpu)} of weights`),
    scene: () => tableCard('Which GPU holds which experts', [['GPU', 14, 'start'], ['experts', 200, 'end'], ['expert weights', 406, 'end']],
      nodeGpus.map((g) => [`GPU ${g}`, `${g * s.per} to ${(g + 1) * s.per - 1}`, fmtGB(s.perGpuExp)]), 'a block each'),
  },
  {
    short: 'The catch', chapter: 'concept', title: 'The token is not where its expert is',
    body: [
      `<p>Each GPU also holds its own tokens (here: its own requests, data parallel). A token on one GPU may pick an expert on a second GPU and another on a third. So the token's vector must travel to those GPUs, be processed there, and come back. The Hugging Face docs describe the whole layer: "${say('hfDispatch')}"</p>`,
      `<p>An <b>all-to-all</b> is a collective in which every GPU sends a different piece to every other GPU (lesson 4.3). Sending to the experts is called <b>dispatch</b>; sending the results back is <b>combine</b>. The docs add: "${say('hfOnly')}"</p>`,
      `<p>That is the price of splitting experts: unlike the all-reduce of lesson 4.2, where every GPU ends with the same data, here each GPU gets different data, and how much depends on what the routers chose.</p>`,
    ],
    callout: { kind: 'warn', text: 'Tokens must go to their experts and come back: two all-to-all calls in every MoE layer.' },
    changes: [['+', 'dispatch to the experts'], ['+', 'combine back to the tokens']], metrics: chips('every MoE layer', 'two all-to-all calls', 'only routed tokens move'),
    scene: () => textCard('One layer, one token', [
      'router picks experts on other GPUs',
      'dispatch: send the token there',
      'experts run on what they receive',
      'combine: send the outputs back',
    ], 'out to the experts and back'),
  },
  {
    short: 'A small run', chapter: 'concept', title: 'Dispatch on four GPUs: who sends what',
    body: [
      `<p>A small case we run in code (ours, seeded): ${DEMO.g} GPUs, ${DEMO.e} experts, ${s.demoPer} per GPU, each GPU holding ${DEMO.t} tokens, each token choosing ${DEMO.k} experts with equal chance. The GPU for an expert is ${FORMULA.owner}.</p>`,
      `<p>The table counts copies, one per (token, expert) pair as the docs describe: row g is GPU g's sends, column d the destination. The diagonal stays home. In all, ${u.local} of ${u.copies} copies (${pct(u.local / u.copies, 0)}) stayed; the rest crossed the wire. A random router keeps about one in ${DEMO.g}; this is a small sample.</p>`,
      `<p>The last column shows another effect: the loads are not equal. GPU ${u.recv.indexOf(u.max)} received ${u.max} copies, the average is ${u.avg}. The busiest GPU finishes last, and all wait for it: balance (average over busiest) is ${f2(u.balance)}. Step ten returns to this.</p>`,
    ],
    callout: { kind: 'insight', text: 'Even a fair router gives uneven loads in a small batch; the busiest GPU sets the pace.' },
    changes: [['+', `${u.copies} copies sent`]], metrics: chips('all-to-all', `${u.copies - u.local} copies on the wire`, `balance ${f2(u.balance)}`),
    scene: () => tableCard('Copies sent: row sends, column receives', [['from', 14, 'start'], ...gpus.map((g, i) => [`to ${g}`, 140 + i * 68, 'end']), ['sum', 406, 'end']],
      [...gpus.map((g) => [`GPU ${g}`, ...u.sent[g].map(String), String(u.sent[g].reduce((a, b) => a + b, 0))]), ['received', ...u.recv.map(String), String(u.copies)]], `${u.local} of ${u.copies} stay home`),
  },
  {
    short: 'Combine', chapter: 'concept', title: 'Combine brings the results back: calls per step',
    body: [
      `<p>After the experts run, each result goes back to the GPU that holds the token, along the same paths in reverse, and is added up with the routing weights. That is the second all-to-all. The docs list the cost of this layout: "${say('hfTwo')}" (A CUDA graph is a recorded set of GPU work that replays fast. Our reading: the host sync is the CPU waiting to learn how many tokens arrive.)</p>`,
      `<p>Count the calls: ${FORMULA.calls}. For Qwen3-30B-A3B that is ${EXPR.calls}, a pair in each of ${s.L} layers, in every step of the engine. DeepSeek-V3 has ${s.ds.moe} MoE layers, so ${s.ds.calls} calls (our arithmetic). Every call has a start-up cost whatever its size (lesson 4.4).</p>`,
      `<p>The docs also name an alternative, the all-reduce way, for the case where the GPUs of a group share one batch: "${say('hfAllReduce')}" The docs say the dispatch way only moves the routed tokens and works for any layout, so it avoids that waste.</p>`,
    ],
    callout: { kind: 'tip', text: 'Two all-to-all calls per MoE layer, so calls per step are twice the layer count.' },
    changes: [['+', `${s.calls} all-to-all calls per step`]], metrics: chips('every step', `${s.calls} calls`, 'dispatch and combine'),
    scene: () => tableCard('All-to-all calls per step', [['model', 14, 'start'], ['MoE layers', 250, 'end'], ['calls', 406, 'end']], [
      ['Qwen3-30B-A3B', String(s.L), String(s.calls)],
      ['DeepSeek-V3', String(s.ds.moe), String(s.ds.calls)],
    ], 'twice the layers', 0),
  },
  {
    short: 'Bytes', chapter: 'concept', title: 'Count the bytes in one call',
    body: [
      `<p>One token's vector is ${EXPR.row}. A token with chosen experts on other GPUs is sent there. Two ways to count, both ours, both assuming a router that picks experts with equal chance: a copy for every chosen expert on another GPU, ${FORMULA.copies} = ${f2(s.hiCopies)} copies; or one copy per other GPU that holds a chosen expert, ${f2(s.loCopies)} copies (a token's ${s.k} experts land on ${f2(s.dis)} different GPUs on average, ${s.E} experts over ${R} GPUs). Which one an engine does depends on its kernels; we show both as a range.</p>`,
      `<p>With ${T} tokens on each GPU (our pick for a busy step): ${FORMULA.bytes}. That is ${fmtMB(s.hi)} or ${fmtMB(s.lo)} per GPU per call, one way. Combine sends the same amount back.</p>`,
      `<p>The link: lesson 4.1 gives NVLink at ${s.nvGBs} GB/s each way per H100. ${FORMULA.time}: ${fmtUs(s.tHiLayer)} or ${fmtUs(s.tLoLayer)} per call, and over ${s.calls} calls ${fmtMs(s.tHiStep)} or ${fmtMs(s.tLoStep)} per step (our arithmetic; start-up costs are extra). For scale: just reading ${fmtGB(s.perGpu)} of weights from memory takes ${fmtMs(s.readS)} (at the H100 SXM memory speed of lesson 4.1). Nothing here was run on a GPU.</p>`,
    ],
    callout: { kind: 'warn', text: 'These are bandwidth bounds from a formula, not measurements; start-up costs and uneven loads come on top.' },
    changes: [['+', `${fmtMB(s.lo)} to ${fmtMB(s.hi)} per call`], ['~', `${fmtMs(s.tLoStep)} to ${fmtMs(s.tHiStep)} per step`]], metrics: chips('one GPU, one call', `${fmtMB(s.lo)} to ${fmtMB(s.hi)}`, `${fmtMs(s.tLoStep)} per step`),
    scene: () => barsCard('Time per step, one node (our model)', [
      { label: 'read weights', v: s.readS, text: fmtMs(s.readS), color: COL.own },
      { label: 'one per expert', v: s.tHiStep, text: fmtMs(s.tHiStep), color: COL.changed },
      { label: 'one per GPU', v: s.tLoStep, text: fmtMs(s.tLoStep), color: COL.mixed },
    ], 'less than the weight read'),
  },
  {
    short: 'Nodes', chapter: 'concept', title: 'Past one node: the slow wire sets the time',
    body: [
      `<p>Put the experts on two nodes, ${R2} GPUs: ${s.per2} experts each. About ${pct(s.ibShare, 0)} of a token's destination GPUs are now on the other node (our assumption: even routing), and that traffic goes over InfiniBand, not NVLink. Lesson 4.1: ${s.ibGBs} GB/s each way per GPU, ${times(s.wireRatio, 0)} below NVLink.</p>`,
      `<p>Our arithmetic, one copy per GPU: per call, ${fmtMB(s.ibB)} cross to the other node (${fmtUs(s.tIbLayer)}) and ${fmtMB(s.nvB)} go over NVLink (${fmtUs(s.tNvLayer)}). If both wires work at once, the slow one sets the time: ${fmtUs(s.tIbLayer)} against ${fmtUs(s.tLoLayer)} on one node, ${times(s.crossRatio)} longer.</p>`,
      `<p>DeepSeek's report, on their own GPU cluster (not H100): "${say('dsNvlink')}" Their answer: "${say('dsFourNodes')}" Their kernels send each token over InfiniBand once and forward it inside the node over NVLink. The DeepEP library offers "${say('deepep')}".</p>`,
      `<p>Newer hardware offers another way out. NVIDIA's GB200 NVL72 is one rack with "${say('nvl72')}" (lesson 4.1). A group of ${R2} GPUs fits inside it, so nothing touches InfiniBand. The same bytes, ${fmtMB(s.rack.bytes)} per GPU per call, at ${s.rack.gbs} GB/s each way (its NVLink speed per GPU in lesson 4.1) take ${fmtUs(s.rack.t)} instead of ${fmtUs(s.tIbLayer)} (our arithmetic: bandwidth only, same even routing). Part of that gain is the newer link, ${times(s.rack.x, 0)} the H100's; at the H100's ${s.nvGBs} GB/s it would be ${fmtUs(s.rack.tH100)}. A group of more than ${s.rack.gpus} GPUs still has to leave the rack.</p>`,
    ],
    callout: { kind: 'insight', text: 'Crossing nodes puts the slow wire in charge; engines try to send each token across it only once.' },
    changes: [['~', `${fmtUs(s.tLoLayer)} → ${fmtUs(s.tIbLayer)} per call`]], metrics: chips('between nodes', `${fmtUs(s.tIbLayer)} per call`, `${times(s.crossRatio)} longer`),
    scene: () => barsCard('Time of one dispatch (our model)', [
      { label: 'one node', v: s.tLoLayer, text: fmtUs(s.tLoLayer), color: COL.mixed },
      { label: 'two: NVLink', v: s.tNvLayer, text: fmtUs(s.tNvLayer), color: COL.hit },
      { label: 'two: IB', v: s.tIbLayer, text: fmtUs(s.tIbLayer), color: COL.changed },
      { label: 'one rack', v: s.rack.t, text: fmtUs(s.rack.t), color: COL.own },
    ], 'the slow wire decides'),
  },
  {
    short: 'DeepSeek', chapter: 'concept', title: 'A real layout: DeepSeek-V3',
    body: [
      `<p>The report describes two stages. Prefill (reading the prompt): "${say('dsPrefill')}" With ${s.ds.E} experts over ${s.dsP} GPUs, ${s.ds.ep32} each (our arithmetic), and "${say('dsEight')}"</p>`,
      `<p>Decode (writing the answer): "${say('dsDecode')}" For the experts: "${say('dsOne')}" (the report adds that some other GPUs hold redundant and shared experts). Our reading: a bigger group spreads the weights thinner, but each token must reach more GPUs, and more of them are across the slow wire.</p>`,
      `<p>The report says the cost of this is hidden by overlap: "${say('dsOverlap')}" Lesson 4.8a covers overlap.</p>`,
    ],
    callout: { kind: 'tip', text: 'Prefill uses a smaller group, decode a much larger one; both spread experts, in different amounts.' },
    changes: [['+', `${s.ds.ep32} experts per GPU in prefill`], ['+', 'one expert per GPU in decode']], metrics: chips('prefill', `${s.dsP} GPUs`, 'decode: one each'),
    scene: () => tableCard('DeepSeek-V3 expert groups (their report)', [['stage', 14, 'start'], ['GPUs', 250, 'end'], ['experts each', 406, 'end']], [
      ['prefill', String(s.dsP), `${s.ds.ep32} plus extra`],
      ['decode', String(s.dsD), 'one'],
    ], 'bigger group in decode'),
  },
  {
    short: 'Imbalance', chapter: 'concept', title: 'When tokens pile onto a few experts',
    body: [
      `<p>Routers are not fair. In real models some experts are called more than others. Our small demo makes this extreme on purpose (ours): the same ${DEMO.g} GPUs and tokens, but the chance of an expert is proportional to one over its place in the list, counted from one, so the first experts, all on GPU ${gpus[0]}, are hot.</p>`,
      `<p>GPU ${gpus[0]} now receives ${h.recv[0]} copies, GPU ${h.recv.length - 1} only ${h.recv[h.recv.length - 1]}; the average is ${h.avg}. ${FORMULA.balance} gives ${f2(h.balance)}, down from ${f2(u.balance)}. Everyone waits for GPU ${gpus[0]}. DeepSeek: "${say('dsBalance')}" Their fix: it "${say('dsRedundant')}"</p>`,
      `<p>Copies of hot experts on other GPUs share the load. How engines pick and move those copies is lesson 5.42a. Here the point is only that the cost of expert parallel is not just bytes: uneven loads waste GPU time.</p>`,
    ],
    callout: { kind: 'warn', text: 'The busiest GPU sets the speed; a skewed router leaves the others idle.' },
    changes: [['-', `balance ${f2(u.balance)} → ${f2(h.balance)}`]], metrics: chips('busiest GPU', `${h.max} of ${h.copies} copies`, `balance ${f2(h.balance)}`),
    scene: () => barsCard('Copies received, skewed router (ours)', gpus.map((g) => ({ label: `GPU ${g}`, v: h.recv[g], text: String(h.recv[g]), color: g === 0 ? COL.changed : COL.mixed })), `balance ${f2(h.balance)}`),
  },
  {
    short: 'In engines', chapter: 'concept', title: 'How engines set it up',
    body: [
      `<p>vLLM v0.34.0's docs: "${say('vllmDp')}" and the group size is computed: ${raw(say('vllmSize'))} (tensor parallel size times data parallel size). So with attention data parallel and expert layers split over the same GPUs, the all-to-all runs over all of them.</p>`,
      `<p>The Hugging Face docs list the choice we met: the dispatch way (its listed cost: "${say('hfTwo')}"), and the all-reduce way, which needs the group to share a batch. Which all-to-all kernels carry the tokens is a setting in vLLM; the docs list several, and the DeepEP ones are meant for multi-node use. Lesson 5.42 walks through them.</p>`,
      `<p>What we did not do: run any of this. Every time and size above is our arithmetic, and the engines' real timings include start-up costs and uneven loads. Measure on your hardware before relying on a number.</p>`,
    ],
    callout: { kind: 'tip', text: 'Expert group size is tensor size times data size in vLLM; dispatch is the general way, all-reduce a special case.' },
    changes: [['~', 'group size = TP × DP']], metrics: chips('serving engine', 'one flag', 'a group size'),
    scene: () => textCard('Engine settings', [
      'attention: data parallel (or tensor)',
      'experts: split over the whole group',
      'group size = tensor × data',
      'kernels: set by a backend flag',
    ], 'one group for the experts'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What to remember',
    body: [
      `<p>In an MoE model the experts are nearly all of the weights (${pct(s.expShare)} for Qwen3-30B-A3B, our arithmetic), so expert parallelism cuts the expert list into equal blocks, one per GPU: ${EXPR.per} experts each on ${R} GPUs. The count must divide evenly.</p>`,
      `<p>The price: in every MoE layer, tokens go out to their experts (dispatch) and come back (combine), two all-to-all calls, ${s.calls} per step here. Our bandwidth bound: ${fmtMs(s.tLoStep)} to ${fmtMs(s.tHiStep)} per step on one node, longer when the group spans nodes, because the slow wire sets the time.</p>`,
      `<p>And uneven routing leaves GPUs idle: balance fell from ${f2(u.balance)} to ${f2(h.balance)} in our skewed demo. Next: how to hide the communication behind compute (lesson 4.8a).</p>`,
    ],
    callout: { kind: 'tip', text: 'Expert parallel: split experts in blocks, pay two all-to-all calls per layer, watch the balance.' },
    changes: [['+', 'experts split by block'], ['+', 'dispatch and combine per layer']], metrics: chips('experts', `${s.per} per GPU`, `${s.calls} calls per step`),
    scene: () => textCard('Expert parallel', [
      'split experts into blocks, one per GPU',
      'dispatch tokens out, combine back',
      FORMULA.bytes,
      'slow wire and hot experts cost time',
    ], 'two all-to-all per layer'),
  },
];

export const lesson = {
  id: 't4-expert-parallel', number: '4.8', track: 'Track 4: Many GPUs', section: 'Lessons',
  title: 'Expert parallel',
  summary: 'How the experts of a mixture-of-experts model are spread over GPUs, what the two all-to-all calls per layer move, and why the slow wire and a skewed router cost time, with Qwen3-30B-A3B on one node as the example.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '4.8a Hiding communication behind compute', nextHref: '#/4.8a/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Which GPU holds which experts', step: 3 },
    { text: 'Dispatch and combine', step: 5 },
    { text: 'Bytes and time of one call', step: 7 },
    { text: 'Slow wires and hot experts', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t4-expert-parallel.py', import.meta.url), 'The experts per GPU, the bytes and time of one all-to-all call, and a routing run on four GPUs with an even and a skewed router. Change the tokens per GPU, the GPU count or the skew and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t4-expert-parallel/math.js'),
  },
};
