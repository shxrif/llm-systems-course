// Lesson 5.42a: expert load balancing and all-to-all kernels in serving. Every fact comes from ./math.js; no number is typed here
// (tests/check-eplb.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, NOISE, DEMO, VLLM, DS_MINUTES, STEP_MS, MOVE, KERN, CONC, TRT, SGLANG, LAT_US, EPOCH_US, HBM, EX,
  MSI, VERSION, SOURCES, CHECKED, WORK, DEEPER, fmtInt, ms, sec, gb, times, pct, f1, f2, f3, sgn,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), d = s.d, ex0 = s.ex[0], ex1 = s.ex[1], mv = s.move, k = s.k, v3 = s.mem[0], mg = s.ms;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (key) => `<code>${esc(say(key))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const qt = (key) => `"${esc(say(key))}"`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const COLS2 = [['item', 14, 'start'], ['value', 406, 'end']];
const ids = (a) => a.join(', ');
const nodeOf = (nd) => `experts ${ids(nd.logicals)}`;

const steps = [
  {
    short: 'The problem', chapter: 'problem', title: 'The busiest GPU sets the pace',
    body: [
      `<p>In a mixture-of-experts model each layer has many small expert networks, and a router sends every token to a few of them. With <b>expert parallelism</b> the experts are spread over the GPUs of a group (full lesson 4.8, coming); lesson 5.42 shows how the tokens travel. Each GPU in the group is called a <b>rank</b>. A layer is done only when the busiest rank is done, so what matters is <b>balancedness</b>: ${FORMULA.balanced}. One means every rank is equally busy; vLLM logs the same number, and SGLang's blog measures it too.</p>`,
      `<p>Even a perfectly fair router gives a lopsided step when the batch is small. Our simulation (uniform choice; each of a token's top-${NOISE.topK} choices drawn independently, which a real router does not do; ${NOISE.experts} experts on ${NOISE.ranks} ranks; mean of ${NOISE.trials} trials; Park–Miller numbers, a fixed random-number recipe, so the Python cell gets the same results): ${s.noise.map((r) => `${fmtInt(r.n)} tokens give ${f2(r.b)}`).join(', ')}. The busiest rank decides, so at ${fmtInt(s.noise[0].n)} tokens the layer takes ${times(s.noise[0].slow)} as long as a perfect split would (our arithmetic).</p>`,
      `<p>Real routing adds skew on top. TensorRT-LLM measured ${TRT.model} on ${TRT.gpus} GB200 GPUs and found: ${qt('trtCommon')} Also: ${qt('trtStable')} But ${qt('trtDiff')} A placement that fits one hour's traffic may not fit the next. The rest of the lesson is how serving engines react.</p>`,
    ],
    callout: { kind: 'insight', text: 'The busiest rank sets the layer time: balancedness, average over maximum, is the number to watch.' },
    changes: [['+', 'balancedness: average ÷ maximum']], metrics: chips('every MoE layer', `${times(s.noise[0].slow)} at ${fmtInt(s.noise[0].n)} tokens`, 'balancedness'),
    scene: () => barsCard('Balancedness, fair router (our simulation)', s.noise.map((r) => ({ label: `${fmtInt(r.n)} tokens`, v: r.b, text: f2(r.b), color: r.b < 0.7 ? COL.changed : r.b < 0.9 ? COL.mixed : COL.hit })), 'luck alone unbalances'),
  },
  {
    short: 'Redundant experts', chapter: 'concept', title: 'A second copy of the busy expert',
    body: [
      `<p>Training tries to keep experts evenly used (lessons 2.16 and 2.17), but it cannot know what your users will ask today (our reading). DeepSeek's serving answer: ${qt('v3Redundant')} Which experts: ${qt('v3Periodic')}</p>`,
      `<p>Three words, as vLLM's code defines them. A <b>logical expert</b> is an expert of the model. A <b>redundant expert</b> is a copy: ${qt('glossRedundant')} A <b>physical expert</b> is a copy placed on one GPU. So ${FORMULA.redundantFormula}. Their example: ${qt('glossTotal')} ${qt('glossPhysical')}</p>`,
      `<p>DeepSeek's own prefill setup: ${qt('v3Prefill')} ${qt('v3Own')} The copies are placed so the cross-node traffic does not grow: ${qt('v3Within')}.</p>`,
    ],
    callout: { kind: 'tip', text: 'A redundant expert is a second copy of a busy expert on another GPU; the copies share that expert\'s tokens.' },
    changes: [['+', `${s.glossary.redundant} redundant experts`]], metrics: chips('on another GPU', 'memory for the copy', 'copies share the load'),
    scene: () => tableCard('Expert counts, DeepSeek-R1 example', COLS2, [
      ['logical experts', fmtInt(s.glossary.logical)], ['redundant experts', fmtInt(s.glossary.redundant)],
      ['physical experts', fmtInt(s.glossary.physical)], [`per GPU, ${s.glossary.ranks} ranks`, fmtInt(s.glossary.local)],
    ], 'copy the busy one', 3),
  },
  {
    short: 'Loop one', chapter: 'concept', title: 'EPLB, loop one: copy the busiest expert',
    body: [
      `<p>DeepSeek published its balancing code, <b>EPLB</b>. Its README example has two layers; we walk the first. Twelve experts have these loads (tokens counted over a window): ${ids(ex0.w)}. They sit in ${EX.groups} <b>expert groups</b> of three (experts that are placed together), on ${EX.nodes} nodes of four GPUs each, ${EX.gpus} GPUs in all, and ${EX.replicas} physical slots are available, so ${ex0.extra} are copies. Group loads: ${ids(ex0.groupLoad)}.</p>`,
      `<p>First, groups go to nodes: ${qt('eplbPack')} The greedy rule (heaviest group first, to the lighter node that has room) gives the first node ${nodeOf(ex0.nodes[0])} with load ${fmtInt(s.nodeLoads[0])} and the second node ${nodeOf(ex0.nodes[1])} with load ${fmtInt(s.nodeLoads[1])}. It is not even, and we say so.</p>`,
      `<p>Then loop one, inside each node: ${qt('eplbRep')} Each time, the copy goes to the expert with the ${FORMULA.replicate}. The first node copies ${ids(ex0.nodes[0].added.map((e) => `expert ${e} (load ${ex0.w[e]})`))}; the second copies ${ids(ex0.nodes[1].added.map((e) => `expert ${e} (load ${ex0.w[e]})`))}. Each copy then carries half of that expert's tokens.</p>`,
      `<p>The code comes in two policies. ${qt('eplbHier')} ${qt('eplbGlobal')} What the load numbers are is left to you: ${qt('eplbPredict')}</p>`,
    ],
    callout: { kind: 'insight', text: 'Loop one copies the expert with the highest load per copy, again and again, until the slots are full.' },
    changes: [['+', `${ex0.extra} copies of the hottest experts`]], metrics: chips('inside each node', `${ex0.extra} extra slots`, 'hot experts split'),
    scene: () => tableCard('README example, first layer', [['node', 14, 'start'], ['load', 160, 'end'], ['copied experts', 406, 'end']], ex0.nodes.map((nd, i) => [`node ${['A', 'B'][i]}`, fmtInt(s.nodeLoads[i]), ids(nd.added)]), 'copy the hottest', 1),
  },
  {
    short: 'Loop two', chapter: 'concept', title: 'EPLB, loop two: pack the copies onto GPUs',
    body: [
      `<p>Loop two: ${qt('eplbGpu')} In code: sort the slots by load, heaviest first, and put each on the GPU with the least load that still has a free place. Each GPU gets the same number of slots (${fmtInt(EX.replicas / EX.gpus)} here).</p>`,
      `<p>We ported the algorithm to JavaScript and to the Python cell below, and ran it on the README example. The first layer gives the same ${EX.replicas} numbers the README prints (${ex0.match ? 'identical' : 'DIFFERENT'}), and the second too (${ex1.match ? 'identical' : 'DIFFERENT'}); the test compares them. The slots per GPU for the first layer are ${ex0.perGpu.map((g, i) => `GPU ${i}: ${ids(g)}`).join('; ')}.</p>`,
      `<p>Is it balanced? Each copy carries its expert's load divided by its copies. The GPU loads are ${ex0.loads.map((x) => f1(x)).join(', ')}, balancedness ${f3(ex0.bal)} for the first layer and ${f3(ex1.bal)} for the second (our arithmetic; the README does not state it). Not one: slots are whole, a copy takes an equal share, and the groups stay together on a node, which costs some balance. Our reading: the plan trades a little balance for no extra cross-node traffic.</p>`,
    ],
    callout: { kind: 'insight', text: 'A plan is never perfectly even: whole slots, equal splits and keeping groups on a node all cost some balance.' },
    changes: [['~', `balancedness ${f3(ex0.bal)} and ${f3(ex1.bal)}`]], metrics: chips('on each GPU', 'heaviest first', `${f3(ex0.bal)}, first layer`),
    scene: () => tableCard('README, first layer, per GPU', [['GPU', 14, 'start'], ['slots', 190, 'end'], ['load', 406, 'end']], ex0.perGpu.map((g, i) => [`GPU ${i}`, ids(g), f1(ex0.loads[i])]), 'heaviest first', 4),
  },
  {
    short: 'Our demo', chapter: 'concept', title: 'A seeded demo: skew, plan, and a change of traffic',
    body: [
      `<p>Our demo, the same in JavaScript and in the Python cell. <b>The skew is an assumption of ours, not data</b>: ${DEMO.experts} experts on ${DEMO.gpus} GPUs, top-${DEMO.topK}, expert number r (after a shuffle) gets a weight of one over r; the hottest expert then takes ${pct(d.hotShare, 0)} of all picks. Each pick is drawn independently, and each pick goes to a random copy of its expert.</p>`,
      `<p>Steps: measure ${fmtInt(DEMO.windowTokens)} tokens (${fmtInt(d.windowPairs)} picks) of this traffic; plan with the global policy and ${DEMO.redundant} redundant slots, ${d.perGpu} per GPU; then route ${fmtInt(DEMO.steps)} steps of ${DEMO.stepTokens} tokens (${fmtInt(d.stepPairs)} picks) and average the balancedness. ${d.copied} experts got copies, the most-copied has ${d.mostCopies}.</p>`,
      `<p>Results: a fair router with no plan ${f3(d.fair)} (the noise floor for this batch). Skewed, no plan: ${f3(d.before)}, so a layer takes ${times(d.wasted)} as long as a perfect split. Skewed, with the plan: ${f3(d.after)}, back at the noise floor: a plan removes the skew, not the luck. Now the traffic changes to a different set of hot experts (another shuffle) and the old plan stays: ${f3(d.stale)}. A new plan from a fresh window: ${f3(d.replanned)}.</p>`,
      `<p>Our reading: this is why engines re-plan on a timer. The numbers belong to this toy; real skew, layer by layer, is what the measured studies show.</p>`,
    ],
    callout: { kind: 'warn', text: 'A plan fixes the skew it measured. When traffic changes, it helps again only after the next re-plan.' },
    changes: [['+', `${f3(d.before)} to ${f3(d.after)} with a plan`]], metrics: chips('on every layer', `${DEMO.redundant} redundant slots`, `${f2(d.before)} to ${f2(d.after)}`),
    scene: () => barsCard('Balancedness, our demo (assumed skew)', [
      { label: 'fair router', v: d.fair, text: f3(d.fair), color: COL.hit }, { label: 'skewed', v: d.before, text: f3(d.before), color: COL.changed },
      { label: 'skew + plan', v: d.after, text: f3(d.after), color: COL.hit }, { label: 'shifted, old', v: d.stale, text: f3(d.stale), color: COL.changed },
      { label: 'shifted, new', v: d.replanned, text: f3(d.replanned), color: COL.hit },
    ], 'a plan fixes skew'),
  },
  {
    short: 'Online', chapter: 'concept', title: 'Online: record, re-plan on a timer, move',
    body: [
      `<p>An engine runs the loop while serving. vLLM ${VERSION}: ${qt('vCollects')} The flags are ${raw(CMD.enable)} and ${raw(CMD.cfg)} with a JSON of settings; the code refuses to start without expert parallelism (${raw(CMD.ep)}): ${code('vNeedEp')} The defaults: ${code('vWindow')} and ${code('vInterval')}. Both count engine steps.</p>`,
      `<p>Steps are not seconds. At decode step times we assume (${STEP_MS.join(', ')} ms are our choices, not measurements) the default interval is ${s.time.map((t) => `${sec(t.interval, 0)} at ${ms(t.ms, 0)}`).join(', ')}, and the window ${s.time.map((t) => sec(t.window, 0)).join(', ')}. DeepSeek's report says about every ${DS_MINUTES} minutes, which is ${s.time.map((t) => `${fmtInt(t.dsSteps)} steps at ${ms(t.ms, 0)}`).join(', ')}: vLLM's default re-plans ${times(s.time[2].ratio, 0)} to ${times(s.time[0].ratio, 0)} as often (our arithmetic). Neither is a tuned recommendation.</p>`,
      `<p>The redundant count has a trap. vLLM's docs describe ${raw(CMD.redundant)} as: ${qt('vGlobal')} But the glossary example, ${EXPR.glossary}, shows the number is for the whole group (our reading). When you leave it unset, the code picks the smallest value that divides evenly: ${code('vAuto')}. ${s.auto.map((a) => `${a.E} experts at EP ${a.ep} give ${a.r}, ${a.per} slots per rank`).join('; ')}.</p>`,
    ],
    callout: { kind: 'tip', text: 'Window: how much load history to average. Interval: how often to re-plan. Both count engine steps, not seconds.' },
    changes: [['+', `re-plan every ${fmtInt(VLLM.interval)} steps`]], metrics: chips('background, on a timer', `window ${fmtInt(VLLM.window)} steps`, `${sec(s.time[1].interval, 0)} at ${ms(s.time[1].ms, 0)}`),
    scene: () => tableCard('vLLM defaults at assumed step times', [['step time', 14, 'start'], ['re-plan every', 230, 'end'], ['window', 406, 'end']], s.time.map((t) => [ms(t.ms, 0), sec(t.interval, 0), sec(t.window, 0)]), 'every N steps', 1),
  },
  {
    short: 'Moving', chapter: 'concept', title: 'Moving the weights while serving',
    body: [
      `<p>A new plan means copying expert weights between GPUs. TensorRT-LLM names two ways. All at once: ${qt('trtBulk')} Layer by layer: ${qt('trtLayer')} Their target: ${qt('trtItl')} and ${qt('trtGoal')}. Where the pool of weights lives matters: ${qt('trtPool')}</p>`,
      `<p>Our arithmetic, DeepSeek-V3 in FP8, ${MOVE.experts} experts plus ${MOVE.redundant} redundant on ${MOVE.ranks} GPUs: ${fmtInt(mv.slots)} slots per GPU. ${EXPR.slot} is one slot; ${fmtInt(mv.slots)} slots is ${gb(mv.bytes)} per GPU, the worst case in which every slot changes. At ${MOVE.nicGBs} GB/s, one network card of a DGX H100 (${qt('dgxNic')}), that is ${sec(mv.nic)}; at ${MOVE.nvlGBs} GB/s, one direction of NVLink, ${ms(mv.nvlMs, 0)}. The first is the same order as TensorRT-LLM's stall estimate above (other hardware and precision). These are floors by our model: peak link speeds, no overhead. Layer by layer in ${MOVE.iters} steps of ${MOVE.itlMs} ms needs about ${f1(mv.needGBs)} GB/s per GPU: more than one card gives, less than NVLink.</p>`,
      `<p>Doing it live is hard. TensorRT-LLM hit a deadlock: ${qt('trtMutex')}. And slow kernels: ${qt('trtTlb')} (GB200, small batch). Our reading: moving weights while serving is a memory-system problem, not only a bandwidth one.</p>`,
    ],
    callout: { kind: 'warn', text: 'A bulk move stalls serving for about a second; a layer-by-layer move needs steady bandwidth and careful memory handling.' },
    changes: [['+', `${gb(mv.bytes)} per GPU, worst case`]], metrics: chips('GPU to GPU', `${sec(mv.nic)} over one card`, `${f1(mv.needGBs)} GB/s by layer`),
    scene: () => tableCard('One full move, V3 FP8 (our arithmetic)', COLS2, [
      ['weights per GPU', gb(mv.bytes)], [`over ${MOVE.nicGBs} GB/s card`, sec(mv.nic)], [`over ${MOVE.nvlGBs} GB/s NVLink`, ms(mv.nvlMs, 0)], ['layer by layer', `${f1(mv.needGBs)} GB/s`],
    ], 'bulk stalls, layers do not', 3),
  },
  {
    short: 'Memory', chapter: 'concept', title: 'The memory price of a redundant slot',
    body: [
      `<p>Copies live in GPU memory. vLLM's docs: ${qt('vMemFormula')} ${qt('vMem')} Our arithmetic from the saved configs (an expert is three matrices, gate, up and down): ${EXPR.slot} = ${gb(v3.slot)}, which is ${f2(v3.gib)} GiB (binary gigabytes), so the docs read as GiB (our reading). As typed, their formula divides all experts by the ranks, so it gives the whole expert memory per rank, not the extra; the extra is one slot (our reading).</p>`,
      `<p>The price depends on the model: ${s.mem.map((m) => `${m.name} (${m.dtype}) ${gb(m.slot)}, ${pct(m.share)} of an ${gb(HBM, 0)} card`).join('; ')}.</p>`,
      `<p>That memory comes out of the same pool the cache uses: ${qt('vMemKv')} Each extra slot per GPU is cache you do not have, so pick the redundant count on purpose; DeepSeek's setup uses one extra slot per GPU in prefill.</p>`,
    ],
    callout: { kind: 'tip', text: 'Every redundant slot per GPU costs one expert times all MoE layers, taken from the cache budget.' },
    changes: [['+', `${gb(v3.slot)} per slot for V3`]], metrics: chips('GPU memory', `${gb(v3.slot)} per slot (V3)`, 'less cache room'),
    scene: () => tableCard('One redundant slot per GPU', [['model', 14, 'start'], ['slot', 270, 'end'], ['of a card', 406, 'end']], s.mem.map((m) => [m.name, gb(m.slot), pct(m.share)]), 'a slot costs cache', 0),
  },
  {
    short: 'What it buys', chapter: 'concept', title: 'What it buys, where it stops, and the other school',
    body: [
      `<p>SGLang tested EPLB serving DeepSeek ${say('sgSetup')}: ${qt('sgEplb')} They also found ${qt('sgCorr')} and ${qt('sgInev')} The catch, in their words: ${qt('sgInDist')} Those are their numbers on their setup, not ours.</p>`,
      `<p>Our demo shows the same shape: the plan lifts a skewed layer to the noise floor (${f3(d.before)} to ${f3(d.after)}) and loses its value when the load moves (${f3(d.stale)}).</p>`,
      `<p>So is a timer enough? TensorRT-LLM says the imbalance holds for tens to hundreds of steps. UltraEP's abstract (we read the abstract only) disagrees for some traffic: ${qt('ultPeriodic')} Its answer, for training and prefill inside one rack: ${qt('ultEvery')}. DeepSeek's report mentions the idea too: ${qt('v3Dynamic')} vLLM ${VERSION} ships a backend of this kind, described in its own code as a ${code('vMoon')}. We teach the timer as the main line, because it is what engines ship; per-step balancing is an open question for decode.</p>`,
    ],
    callout: { kind: 'warn', text: 'Their gains came from the same data they planned on; real traffic shifts.' },
    changes: [['+', `${times(SGLANG.prefill)} prefill, ${times(SGLANG.decode)} decode (SGLang)`]], metrics: chips('large-scale decode', 'a re-plan timer', `${times(SGLANG.decode)} in SGLang`),
    scene: () => barsCard('Throughput gain from EPLB (SGLang)', [
      { label: 'prefill', v: SGLANG.prefill, text: times(SGLANG.prefill), color: COL.mixed }, { label: 'decode', v: SGLANG.decode, text: times(SGLANG.decode), color: COL.hit },
    ], 'their setup, not ours'),
  },
  {
    short: 'DeepEP', chapter: 'concept', title: 'DeepEP: dispatch, combine and two modes',
    body: [
      `<p>Two steps move the tokens in every MoE layer. <b>Dispatch</b> sends each token to the ranks that hold its chosen experts; <b>combine</b> brings the expert outputs back and adds them (full lesson 4.3, coming; hiding them behind compute is full lesson 4.8a, coming). <b>DeepEP</b> is DeepSeek's library of GPU kernels for both.</p>`,
      `<p>It has two kinds of kernel. In SGLang's words: ${qt('sgNormal')} ${qt('sgLow')} ${qt('sgLowMem')} vLLM's backends named for them are ${CMD.backends}; a third, ${CMD.v2backend}, uses DeepEP's newer unified buffer (see the last step).</p>`,
      `<p>They run on the GPU's own compute blocks, called SMs (streaming multiprocessors), so they compete with the model's compute: ${qt('v3Sms')} (DeepSeek-V3's report) and the current README: ${qt('depSm')}.</p>`,
      `<p>For redundant experts DeepEP gives the copy, not the planner: ${qt('depLb')} (${raw(CMD.prefetch)}), and ${qt('depCaller')}</p>`,
    ],
    callout: { kind: 'insight', text: 'Normal kernels for big prefill batches, low-latency kernels for small decode batches; both use GPU compute units.' },
    changes: [['+', `${KERN.sms} compute units for communication`]], metrics: chips('on the GPU', `${KERN.sms} units (V3 report)`, 'dispatch and combine'),
    scene: () => tableCard('DeepEP kernel modes', [['mode', 14, 'start'], ['used for', 190, 'end'], ['aims at', 406, 'end']], [['normal', 'prefill', 'throughput'], ['low-latency', 'decode', 'least delay']], 'two modes, two phases', 1),
  },
  {
    short: 'Kernel cost', chapter: 'concept', title: 'What the all-to-all costs: bytes and time',
    body: [
      `<p>Why all-to-all and not all-gather? ${FORMULA.ag}; ${FORMULA.a2a}. TensorRT-LLM's blog: ${qt('trtAg')} Expected distinct ranks one token reaches, if ${KERN.topK} distinct experts of ${KERN.experts} are picked uniformly (our arithmetic; real routing is skewed): ${k.rows.map((r) => `${r.ranks} ranks: ${f2(r.dedup)} against ${r.allGather} for all-gather`).join('; ')}.</p>`,
      `<p>Time. SGLang: ${qt('sgDispatch')} (decode, ${KERN.nodes} nodes of H100). Over ${KERN.layers} layers: ${ms(k.sg)} against ${ms(k.un)} per step, a gap of ${ms(k.gap)}. DeepSeek's service reports ${qt('dsSpeed')}, a step of ${ms(k.stepLo, 1)} to ${ms(k.stepHi, 1)}, so the gap is ${pct(k.shareLo, 0)} to ${pct(k.shareHi, 0)} of it. Two different setups, our arithmetic: indicative only.</p>`,
      `<p>We have no source for all-to-all latency. Our only figure is Epoch AI's, inside their model: ${qt('epochLat')}. It is for an all-reduce, not an all-to-all, and not measured by us. If dispatch and combine each paid it in every layer: ${k.latency.map((l) => `${l.us} µs gives ${ms(l.ms)}`).join(', ')} per step. SGLang's ${fmtInt(k.perLayer)} µs per dispatch is higher than all three; they write: ${qt('sgBusy')} Waiting for the slowest rank is where imbalance shows up (our reading).</p>`,
    ],
    callout: { kind: 'insight', text: 'All-to-all sends each token only where it is needed; its time is mostly latency and waiting for the slowest rank.' },
    changes: [['+', `${ms(k.gap)} gap per step in SGLang`]], metrics: chips('network and GPU', `${ms(k.sg)} a step, SGLang`, `${ms(k.un)} in a unit test`),
    scene: () => tableCard(`Dispatch time per step, ${KERN.layers} layers`, COLS2, [
      [`SGLang decode, ${KERN.dispatchMs.sglang} ms a layer`, ms(k.sg)], [`DeepEP unit test, ${KERN.dispatchMs.unit} ms`, ms(k.un)], ['gap', ms(k.gap)],
    ], 'kernel time adds up', 2),
  },
  {
    short: 'NCCL EP', chapter: 'concept', title: 'NCCL EP: the summary and the table',
    body: [
      `<p>NCCL is NVIDIA's collective library. NCCL EP, from NVIDIA, is a ${qt('ncAbs')}: dispatch and combine calls (${raw(CMD.dispatch)}, ${raw(CMD.combine)}) in two modes, low latency (LL) and high throughput (HT). ${qt('ncLl')} for decode; ${qt('ncHt')} for prefill and training. It builds on NCCL's Device API: ${qt('ncLsa')} ${qt('ncGin')} It says it needs far less memory than DeepEP's low-latency kernels: ${qt('ncMem')}</p>`,
      `<p>How fast is it? The abstract: ${qt('ncCompetitive')} The conclusion: ${qt('ncOnPar')} Its Table VII (vLLM 0.10, Qwen3-30B-A3B, concurrency ${CONC}, NCCL EP against DeepEP with NVSHMEM) says: ${s.nc.map((r) => `${r.gpus} GPUs: output ${f1(r.out[0])} against ${f1(r.out[1])} tokens/s (${sgn(r.outPct)}), inter-token latency ${r.itl[0]} against ${r.itl[1]} ms (${sgn(r.itlPct)})`).join('; ')} (our arithmetic on the printed pairs). The paper's own text: ${qt('ncTrails')}. The table supports that text, not the summaries. The largest latency gap is a little above the upper end of the range the paper prints (our arithmetic).</p>`,
      `<p>Two cautions. The paper's kernel tests say ${qt('ncHost')}, which, they say, makes NCCL EP look slower than its kernels are; Table VII is end to end. And ${qt('ncExp')} In the same table both libraries lose throughput as GPUs grow at fixed concurrency: DeepEP ${s.ncclTrend.out.map(f1).join(' to ')} tokens/s (our reading: fewer requests per GPU, as each of ${CONC} requests spreads thinner).</p>`,
    ],
    callout: { kind: 'warn', text: `Abstract: competitive. Conclusion: on par. Table: ${f1(s.outRange[0])} to ${f1(s.outRange[1])} percent behind. Quote the table.` },
    changes: [['~', `${sgn(s.nc[0].outPct)} to ${sgn(s.nc[2].outPct)} throughput`]], metrics: chips('NCCL, GPU-started', `${sgn(s.nc[2].outPct)} throughput`, 'one API, experimental'),
    scene: () => barsCard('NCCL EP behind DeepEP, throughput (paper)', s.nc.map((r) => ({ label: `${r.gpus} GPUs`, v: -r.outPct, text: sgn(r.outPct), color: COL.mixed })), 'the table says behind'),
  },
  {
    short: 'Split attention', chapter: 'concept', title: 'The next step: attention and experts on separate GPUs',
    body: [
      `<p>Wide expert parallelism spreads the experts over many GPUs, but each GPU still runs attention and experts together. <b>Attention</b> is the part that reads the KV cache; the <b>FFN</b> (feed-forward network) is the expert part, made of big matrix multiplies. They want different things. Our reading: one GPU group has to be a compromise between the two. The MegaScale-Infer paper starts from this: ${qt('msSparse')}.</p>`,
      `<p>Its worked example, in its words: ${qt('msA100')}. A matrix multiply fills the GPU when the batch is at least compute speed divided by memory speed: ${mg.b} tokens (our arithmetic on their numbers, for ${MSI.model} on one ${MSI.gpu}). But each token goes to only ${MSI.topK} of ${MSI.experts} experts, so one expert sees ${mg.perExpert} tokens, and its compute is ${pct(mg.util, 0)} used. To give every expert ${mg.b} tokens, the whole group must decode ${mg.group} tokens at once, if routing is even (our arithmetic; real routing is skewed). Memory for the KV cache and the delay a user accepts both cap the batch of one attention group.</p>`,
      `<p>Their answer: ${qt('msSplit')} ${qt('msAgg')} So attention GPUs can be many, each with its own batch, all feeding the same expert GPUs.</p>`,
      `<p>The split has a cost, in the paper's words: ${qt('msIdle')} Attention waits while experts work, and the other way round. Their fix: ${qt('msPing')} Their rule for how many micro-batches hide the network time is ${raw(EXPR.msMicro)}. With a network time of ${mg.micro[0].r} of the compute time that is ${mg.micro[0].m} micro-batches; with ${mg.micro[1].r}, ${mg.micro[1].m}. Both ratios are our assumed examples, not their measurements. The traffic changes too: ${qt('msMN')} A new communication library handles it.</p>`,
      `<p>What they measured: ${qt('msGain')} The setup matters. The paper's body ties the ${times(MSI.gain)} to its Scaled-MoE model against TensorRT-LLM, on its first cluster: ${qt('msCluster')}. Decoding only, with ${qt('msTbt')} (TBT is the time between two output tokens.) Those are their numbers on their cluster. We ran nothing, we read the text of the page and not its figures, and we did not check whether vLLM or SGLang ship this design.</p>`,
    ],
    callout: { kind: 'insight', text: 'Wide expert parallelism spreads the experts. The split goes further: attention and experts get their own GPUs, so each can have its own batch size.' },
    changes: [['+', `${times(MSI.gain)} per-GPU decode throughput (MegaScale-Infer's setup)`]], metrics: chips('split apart', 'extra network traffic', `${times(MSI.gain)} in their paper`),
    scene: () => tableCard(`Expert batch, ${MSI.model} on ${MSI.gpu} (paper example)`, COLS2, [
      ['batch that fills the GPU', fmtInt(mg.b)], ['tokens one expert sees at that batch', fmtInt(mg.perExpert)], ['expert compute used', pct(mg.util, 0)], ['tokens the group needs to fill every expert', fmtInt(mg.group)],
    ], 'attention replicas fill the experts', 3),
  },
  {
    short: 'Pin versions', chapter: 'result', title: 'Names drift: pin the version your engine pins',
    body: [
      `<p>Three names for one library. vLLM ${VERSION}'s two backends named for the kernel modes still use the first one, ${raw(CMD.v1)}, the V1 class (in its saved code: ${code('vV1Ht')} and ${code('vV1')}). Its newer backend uses ${raw(CMD.v2)}: ${qt('vV2')} On DeepEP's main branch: ${qt('depSplit')}; ${qt('depUnified')}; ${qt('depV1')} So older tutorials, your engine and the newest library can disagree. Install the DeepEP version your engine pins.</p>`,
      `<p>One more library, UCCL-EP, for other hardware: ${qt('ucclSame')} DeepEP. Its numbers are in images we did not read, so we use none.</p>`,
      `<p>What we did not do: nothing here ran on a GPU or through vLLM, DeepEP, NCCL EP or SGLang. The balancing demo is a simulation with an assumed skew; the sizes and times are floors by our model; the only latency source is Epoch's ${EPOCH_US} microseconds, which we vary (${LAT_US.join(', ')}).</p>`,
      `<p>Next: routing requests across replicas (lesson 5.43).</p>`,
    ],
    callout: { kind: 'tip', text: 'Measure balancedness first, plan on a timer, count the memory, pin the library version, read the table.' },
    changes: [['+', 'pin the version your engine pins']], metrics: chips('your launch script', 'a version check', 'no name surprises'),
    scene: () => textCard('Before you turn it on', [
      'log balancedness on real traffic',
      'set window and interval on purpose',
      'count the memory of each slot',
      'pin the all-to-all library version',
      'read the end-to-end table',
    ], 'check, then enable'),
  },
];

export const lesson = {
  id: 'eplb', number: '5.42a', track: 'Track 5: Inference engineering', section: 'G. More than one GPU',
  title: 'Expert load balancing and all-to-all kernels in serving',
  summary: `How online expert rebalancing works (DeepSeek's EPLB, walked on its own example and a seeded demo), what a re-plan costs in time and memory, and what DeepEP and NCCL EP change, with vLLM ${VERSION} as the engine.`,
  minutes: 22, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '5.43 Routing across replicas', nextHref: '#/5.43/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why the busiest GPU sets the pace', step: 1 },
    { text: 'The two EPLB loops, on DeepSeek\'s own example', step: 3 },
    { text: 'Re-plan timing, weight moves and memory', step: 6 },
    { text: 'DeepEP kernels and their cost', step: 10 },
    { text: 'NCCL EP: summary against table', step: 12 },
    { text: 'Attention and experts on separate GPUs', step: 13 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./eplb.py', import.meta.url), 'The EPLB port checked on the README example, the seeded skew demo, and the memory, move and kernel arithmetic. Change the skew, the number of redundant slots or the step time and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/eplb/math.js'),
  },
};
