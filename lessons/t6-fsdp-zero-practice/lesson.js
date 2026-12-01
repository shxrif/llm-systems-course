// Lesson 6.7: FSDP and ZeRO in practice. Every fact comes from ./math.js; no number is typed here
// (tests/check-t6-fsdp-zero-practice.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, DEMO, GPU, TOK, PLANS, ACTS, SOURCES, CHECKED, WORK, DEEPER,
  RATE_TFLOPS, LINK_GBPS, HOST_GB, OFF_BOX, fmtInt, gb, gb2, pct, fmtMs,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard } from '../prefix/lesson.js';

const s = story(), d = s.demo, h = s.hyb;
const [p1, p2, p3, p2o] = PLANS;
const [a0, a1] = s.acts, [t2, t3] = s.traffic, [o1, , , o8] = s.off, [l1, l2, l3] = s.longest;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (choice, cost, result) => ({ choice: metric(choice, 'the choice'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const T2 = [['item', 14, 'start'], ['value', 406, 'end']];
const T3 = (a, b, c) => [[a, 14, 'start'], [b, 230, 'end'], [c, 406, 'end']];
const T4 = (a, b, c, e) => [[a, 14, 'start'], [b, 190, 'end'], [c, 300, 'end'], [e, 406, 'end']];

const steps = [
  {
    short: 'Four choices', chapter: 'problem', title: 'You have a node of GPUs and a model: what do you switch on?',
    body: [
      `<p>Take Qwen3-8B (${EXPR.psi}), trained with Adam in mixed precision (lesson 3.3) on one node of ${s.n} ${GPU.name} cards with ${GPU.gb} GB each. If every GPU keeps a full copy, the model states need ${gb(s.plain)} GB per GPU (our arithmetic). That does not fit.</p>`,
      `<p><b>ZeRO</b> (Zero Redundancy Optimizer) splits ("shards") the training state over the data-parallel GPUs: stage one the optimizer states, stage two also the gradients, stage three also the weights (lesson 6.5). PyTorch's <b>FSDP</b> (fully sharded data parallel, lesson 6.6) offers the same stages under other names.</p>`,
      `<p>Knowing the stages is not yet a decision. This lesson answers four questions in order: how many GPUs does memory need, which stage is worth its cost, when does offloading to the CPU pay, and what breaks first when you push. Every number we compute is our arithmetic on Qwen3-8B; the quoted ones come from the sources. There is no GPU run behind any of it.</p>`,
    ],
    callout: { kind: 'insight', text: 'Memory tells you what is possible. Step time and what breaks first tell you what is sensible.' },
    changes: [['+', `${gb(s.plain)} GB per GPU, plain`]], metrics: chips('none yet', `${gb(s.plain)} GB per GPU`, `${GPU.gb} GB available`),
    scene: () => textCard('Four questions, in order', ['how many GPUs does memory need', 'which stage is worth its cost', 'when does the CPU help', 'what breaks first'], 'choose in order'),
  },
  {
    short: 'The budget', chapter: 'concept', title: 'The model states are not the only bill: activations come first',
    body: [
      `<p><b>Activations</b> are the numbers the forward pass keeps so the backward pass can use them (lesson 3.4). They grow with the tokens each GPU processes, and no ZeRO stage shards them. Take one sequence of ${TOK} tokens per GPU.</p>`,
      `<p>Lesson 3.4's count for Qwen3-8B: ${gb(a0.bytes)} GB with ${ACTS[0].name} recompute, ${gb(a1.bytes)} GB with ${ACTS[1].name} (one extra forward pass, in exchange for far fewer saved numbers). What is left of ${GPU.gb} GB is the room for model states: ${gb(a0.room)} GB and ${gb(a1.room)} GB.</p>`,
      `<p>Treat these as lower bounds. The paper behind the count says: "${say('ignore')}". Buffers and fragmentation take more on a real run.</p>`,
    ],
    callout: { kind: 'tip', text: 'Subtract the activations from the card first. What remains is the budget for the states.' },
    changes: [['~', `room for states: ${gb(a0.room)} or ${gb(a1.room)} GB`]], metrics: chips('count activations', `${gb(a0.bytes)} or ${gb(a1.bytes)} GB`, `${gb(a1.room)} GB room`),
    scene: () => tableCard(`Activations, ${TOK} tokens per GPU`, T3('recompute', 'kept GB', 'room GB'), s.acts.map((a) => [a.name, gb(a.bytes), gb(a.room)]), 'the room that remains', 0),
  },
  {
    short: 'How many GPUs', chapter: 'concept', title: 'The fewest GPUs memory allows, stage by stage',
    body: [
      `<p>Bytes per parameter on N GPUs (lesson 6.5): stage one holds four plus twelve over N, stage two two plus fourteen over N, stage three sixteen over N. Find the smallest N whose bytes times ${fmtInt(s.psi)} parameters fit in the room.</p>`,
      `<p>With ${ACTS[0].name} recompute: stage one needs ${s.minN[0][0]} GPUs, stage two ${s.minN[1][0]}, stage three ${s.minN[2][0]}. With ${ACTS[1].name}: ${s.minN[0][1]}, ${s.minN[1][1]} and ${s.minN[2][1]}. (Our arithmetic. Stage one stops at ${gb(s.floor1)} GB however many GPUs you add, because the weights and gradients stay whole.)</p>`,
      `<p>This is a floor on the GPU count, not the answer. Each GPU does its own batch, so ${s.n} GPUs process ${fmtInt(s.tokStep)} tokens per step. At most ${fmtInt(s.tokS)} tokens per second for the node by our model, counting compute alone and no traffic (the next step adds traffic). More GPUs buy tokens per second, not just memory.</p>`,
    ],
    callout: { kind: 'insight', text: 'Memory sets the fewest GPUs. Your deadline sets how many you actually want.' },
    changes: [['+', `${s.minN[1][0]} GPUs is the floor for stage two`]], metrics: chips('stage one to three', `${s.minN[0][0]} to ${s.minN[2][0]} GPUs`, `${s.n} GPUs, all fit`),
    scene: () => tableCard('Fewest GPUs that fit', T3('stage', ACTS[0].name, ACTS[1].name), [p1, p2, p3].map((p, i) => [p.short, String(s.minN[i][0]), String(s.minN[i][1])]), 'memory floor', 1),
  },
  {
    short: 'Which stage', chapter: 'concept', title: 'Which stage: pay in traffic only when memory forces you',
    body: [
      `<p>Compute first. A step costs about ${FORMULA.flops} FLOPs for the forward and backward pass (Ψ is the parameter count; lesson 3.9; attention extra and the extra forward pass of recompute left out). With our round rate of ${RATE_TFLOPS} TFLOP/s per GPU (lesson 6.3), that is ${EXPR.compute} = ${fmtMs(s.compute)} for ${TOK} tokens.</p>`,
      `<p>Traffic from lesson 6.5 on ${s.n} GPUs: stage two sends ${gb2(t2.bytes)} GB per GPU, stage three ${gb2(t3.bytes)} GB. On our teaching link of ${LINK_GBPS} GB/s that is ${fmtMs(t2.s)} and ${fmtMs(t3.s)}.</p>`,
      `<p>Two bounds, both by our model. If all traffic hid behind compute, the step would last ${fmtMs(t2.floor)} either way (a floor). If none hid, ${fmtMs(t2.ceiling)} for stage two and ${fmtMs(t3.ceiling)} for stage three (a ceiling). Real runs land between; how much hides is lesson 6.6.</p>`,
      `<p>Our reading: stages one and two cost the same traffic, so take stage two when it fits and keep the room for activations. Move to stage three only when the weights themselves leave no room, and measure the step time. The FSDP authors say it plainly: "${say('fullShard')}".</p>`,
    ],
    callout: { kind: 'tip', text: `Stage three can add up to ${pct(t3.extraOver)} of the compute time if nothing hides. Take it when you must.` },
    changes: [['~', `${fmtMs(t2.floor)} floor, ${fmtMs(t2.ceiling)} to ${fmtMs(t3.ceiling)} ceiling`]], metrics: chips('stage two first', `up to ${fmtMs(t3.s)} traffic`, `${fmtMs(t2.floor)} floor`),
    scene: () => tableCard('Step time, our model', T4('stage', 'traffic', 'floor', 'ceiling'), [[p2.short, fmtMs(t2.s), fmtMs(t2.floor), fmtMs(t2.ceiling)], [p3.short, fmtMs(t3.s), fmtMs(t3.floor), fmtMs(t3.ceiling)]], 'floor and ceiling', 0),
  },
  {
    short: 'Past one node', chapter: 'concept', title: 'More than one node: shard inside a node, replicate between nodes',
    body: [
      `<p>Inside a node the GPUs talk over fast links. Between nodes they use network cards. The DGX H100 guide lists the network cards as "${say('nicCards')}", and each as "${say('nic')}". Our arithmetic: ${EXPR.nic}. Our reading: one card per GPU.</p>`,
      `<p>If you shard over every GPU of ${h.w} (two nodes), each collective spans both nodes. <b>Hybrid sharding</b> avoids that. The FSDP paper: "${say('hybrid')}". PyTorch names it ${raw(CMD.hybrid)}: "${say('apiHybrid')}" The gradient step changes: "${say('hybridRs')}"</p>`,
      `<p>Our arithmetic for ${h.w} GPUs, groups of ${h.f}: the states take ${FORMULA.hybrid}, so ${gb(h.gpu)} GB per GPU, against ${gb(h.fullGpu)} GB with full sharding over all. What crosses between nodes is only the gradient slice: ${gb2(h.cross)} GB per GPU per step, about ${fmtMs(h.crossS)} on one card. Inside a node the traffic is stage three's: ${gb2(h.inside)} GB.</p>`,
    ],
    callout: { kind: 'warn', text: 'Hybrid sharding keeps the slow network out of the big collectives. The price is more memory per GPU.' },
    changes: [['+', `${gb2(h.cross)} GB between nodes`], ['~', `${gb(h.gpu)} GB per GPU, not ${gb(h.fullGpu)} GB`]], metrics: chips('shard in a node', `${gb(h.gpu)} GB per GPU`, `${fmtMs(h.crossS)} between nodes`),
    scene: () => tableCard(`${h.w} GPUs, two ways`, T3('plan', 'GB per GPU', 'between nodes'), [[`full, all ${h.w}`, gb(h.fullGpu), 'every collective'], [`hybrid, ${h.f} each`, gb(h.gpu), `${gb2(h.cross)} GB`]], 'what crosses', 1),
  },
  {
    short: 'Offload: what', chapter: 'concept', title: 'When sharding is not enough: move the optimizer to the CPU',
    body: [
      `<p>Suppose you have fewer GPUs than the memory floor. Host memory (the CPU's RAM) is large: a DGX H100 lists "${say('ram')}". <b>Offload</b> moves some of the state there.</p>`,
      `<p>ZeRO-Offload's rule: "${say('offWhat')}" With several GPUs: "${say('offOwn')}" The traffic is the smallest possible: "${say('offMin')}", where M is the parameter count.</p>`,
      `<p>The GPU keeps the weights whole and its gradient slice: ${FORMULA.offGpu}. For Qwen3-8B that is ${gb(o1.gpu)} GB on ${o1.n} GPU and ${gb(o8.gpu)} GB on ${s.n} (our arithmetic). The CPU holds the optimizer states, ${gb(s.hostNeed)} GB for the whole node, ${pct(s.hostShare)} of ${HOST_GB} GB of host memory. So stage two with offload fits on ${s.minN[3][0]} GPU.</p>`,
      `<p>The names: ${raw(CMD.dsOffload)} in DeepSpeed ("${say('dsOffload')}"), and in PyTorch ${raw(CMD.cpuOffload)} ("${say('apiOffload')}"). Our reading: the PyTorch switch moves more than the optimizer, since it offloads the parameters too.</p>`,
    ],
    callout: { kind: 'insight', text: 'Offload buys memory with PCIe time and CPU work. Use it when GPUs, not time, are what you lack.' },
    changes: [['-', `${gb(s.plain)} → ${gb(o1.gpu)} GB on one GPU`], ['+', `${gb(s.hostNeed)} GB in host memory`]], metrics: chips('optimizer to CPU', `${gb(s.hostNeed)} GB of host RAM`, `${gb(o1.gpu)} GB on a GPU`),
    scene: () => tableCard('Stage two + optimizer offload', T3('GPUs', 'GPU GB', 'host GB, node'), s.off.map((o) => [String(o.n), gb(o.gpu), gb(o.cpuEach * o.n)]), 'GPU memory freed', 0),
  },
  {
    short: 'Offload: price', chapter: 'concept', title: 'The price of offload: PCIe time, split across the GPUs',
    body: [
      `<p>Every step each GPU sends its gradient slice down to the CPU and gets the updated weights back: ${FORMULA.offTraffic}. The link is PCIe. The H100 page lists "${say('pcie')}". Our reading: that figure counts both directions together, so ${fmtInt(s.pcieGBs)} GB/s each way. (For comparison, the ZeRO-Offload paper lists "${say('offPcie')}" for its own test machine, ${OFF_BOX}. That is an older machine, not our setup.)</p>`,
      `<p>Our arithmetic against the compute floor of ${fmtMs(s.compute)}: on ${o1.n} GPU, ${fmtMs(o1.t)} each way, ${pct(o1.ratio)} of the compute time. On ${s.n} GPUs, ${fmtMs(o8.t)}, ${pct(o8.ratio)}. The cost falls as more GPUs split the job.</p>`,
      `<p>What this leaves out is the CPU's own work, the Adam update. We have no number for it here, so we make no claim. The paper warns: "${say('offSmall')}". With a small batch the GPU has little to hide it behind.</p>`,
    ],
    callout: { kind: 'warn', text: 'Offload is cheap on many GPUs and costly on one. Measure it at your batch size.' },
    changes: [['+', `${fmtMs(o1.t)} each way on one GPU`], ['-', `${fmtMs(o8.t)} each way on ${s.n} GPUs`]], metrics: chips('offload', `${pct(o1.ratio)} to ${pct(o8.ratio)} of compute`, `${fmtMs(o8.t)} on ${s.n} GPUs`),
    scene: () => tableCard('PCIe time per step, each way', T3('GPUs', 'time', 'of compute'), s.off.map((o) => [String(o.n), fmtMs(o.t), pct(o.ratio)]), 'split across GPUs', 0),
  },
  {
    short: 'The toy', chapter: 'concept', title: 'Hybrid sharding on a toy: same weights, different routes',
    body: [
      `<p>Our toy has ${d.n} GPUs in ${d.r} groups of ${d.f}, and ${DEMO.p} weights. Each GPU has its own data (a target number per weight, seeded) and its own gradient. All use momentum SGD in numbers that stay exact in binary.</p>`,
      `<p>Plain data parallel averages the gradients over all ${d.n} GPUs. The hybrid run does what the paper describes: reduce-scatter inside the group, all-reduce of the slice between the groups, update the slice, all-gather inside the group. After ${DEMO.steps} steps every GPU holds the same weights as plain: ${d.same ? 'yes' : 'no'}, exactly equal.</p>`,
      `<p>Numbers sent per GPU per step: ${d.inside} inside the group and ${d.between} between the groups, ${d.total} in all. The plain run sends the same ${d.plainSent} in total, but all of it over one big group. The Python cell below prints this.</p>`,
    ],
    callout: { kind: 'insight', text: 'Hybrid sharding changes who talks to whom, not the training result.' },
    changes: [['+', 'hybrid matches plain, exactly']], metrics: chips('a toy run', `${d.between} between groups`, `${d.inside} inside`),
    scene: () => tableCard('Toy, numbers sent per GPU per step', T2, [['inside the group', String(d.inside)], ['between the groups', String(d.between)], ['same weights as plain', d.same ? 'yes' : 'no']], 'same weights', 2),
  },
  {
    short: 'What breaks', chapter: 'concept', title: 'What breaks first when you push',
    body: [
      `<p><b>Activations.</b> They grow with sequence length and no stage shards them. On ${s.n} GPUs, one sequence per GPU, our arithmetic from lesson 3.4's count: stage one stops at ${l1.sel} tokens with ${ACTS[0].name} recompute and ${l1.full} with ${ACTS[1].name}; stage two at ${l2.sel} and ${l2.full}; stage three at ${l3.sel} and ${l3.full}. A longer sequence runs out of memory long before the weights do.</p>`,
      `<p><b>Memory behaviour near the limit.</b> The FSDP paper: "${say('defrag')}" Its remedy: "${say('limiter')}" Our reading: close to the limit you see slow, uneven steps before an out-of-memory error.</p>`,
      `<p><b>The network and the CPU.</b> Full sharding across nodes puts every collective on the network (see the step on more than one node), and offload with a small batch leaves the GPU waiting for the CPU (see the step on the price of offload).</p>`,
      `<p><b>The result itself.</b> The authors also warn: "${say('equiv')}" Check a sharded run against a small unsharded one before you trust the loss curve.</p>`,
    ],
    callout: { kind: 'warn', text: 'Long sequences hit activation memory first. Sharding does not shrink them; recompute does.' },
    changes: [['~', `longest sequence, stage two: ${l2.sel} or ${l2.full}`]], metrics: chips('longer sequences', 'activations first', `${l2.sel} to ${l2.full} tokens`),
    scene: () => tableCard(`Longest sequence on ${s.n} GPUs`, T3('stage', ACTS[0].name, ACTS[1].name), [l1, l2, l3].map((l) => [l.plan.short, String(l.sel), String(l.full)]), 'activations limit', 1),
  },
  {
    short: 'The order', chapter: 'result', title: 'The order to decide in',
    body: [
      `<p>One: add the model states and the activations, and find the memory floor in GPUs. Two: use more GPUs if time matters, because tokens per second grow with them. Three: take stage two when it fits, since it costs no extra traffic, and stage three only when the weights force it. Four: past one node, shard inside the node and replicate between nodes. Five: offload the optimizer only when the GPUs you have cannot hold the rest, and only after you have measured the PCIe time and the CPU update at your batch size.</p>`,
      `<p>In names: ${raw(CMD.dsStage)} sets the stage in DeepSpeed; ${raw(CMD.hybrid)} and ${raw(CMD.cpuOffload)} are the PyTorch switches for the last two. All numbers here are our arithmetic on one example, with a compute rate and a link speed we picked. Measure on your own cluster before you commit.</p>`,
      `<p>Next: sequence parallelism (lesson 6.8).</p>`,
    ],
    callout: { kind: 'tip', text: 'Memory floor, then stage two, then stage three, then hybrid, then offload. Measure at each move.' },
    changes: [['+', 'five decisions, in order']], metrics: chips('your order', 'measure each move', `${gb(o8.gpu)} GB, not ${gb(s.plain)}`),
    scene: () => textCard('Decide in this order', ['memory floor in GPUs', 'stage two before stage three', 'hybrid past one node', 'offload last, measured'], 'smallest move first'),
  },
];

export const lesson = {
  id: 't6-fsdp-zero-practice', number: '6.7', track: 'Track 6: Distributed training', section: 'Lessons',
  title: 'FSDP and ZeRO in practice',
  summary: `How many GPUs Qwen3-8B needs, which ZeRO or FSDP stage to pick, when to offload to the CPU, and what breaks first.`,
  minutes: 15, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '6.8 Sequence parallelism', nextHref: '#/6.8/1',
  metrics: [{ key: 'choice', label: 'Choice' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Find the memory floor in GPUs', step: 3 },
    { text: 'Pick the smallest stage that fits', step: 4 },
    { text: 'Decide when offload pays', step: 7 },
    { text: 'Know what breaks first', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t6-fsdp-zero-practice.py', import.meta.url), 'The memory floor, the step floor and ceiling, the offload price and the hybrid toy for Qwen3-8B. Change the sequence length or the GPU count and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t6-fsdp-zero-practice/math.js'),
  },
};
