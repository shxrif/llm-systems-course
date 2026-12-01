// Lesson 5.45: autoscaling and cold start. Every fact comes from ./math.js; no number is typed here
// (tests/check-autoscale.mjs fails if one is).
import {
  story, quiz, say as sayRaw, EXPR, FORMULA, CMD, MODELS, PATH, FMA, START, P2P, SAT, SCENE, SIM, HPA, PROBE, OSS, TOKENS, VERSION, BENCH_VERSION,
  SOURCES, CHECKED, WORK, DEEPER, GiB, fmtInt, f1, f2, sec1, secAuto, gbs, fmtGB, fmtGiB, times, pct, rate,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const say = (k) => sayRaw(k).split('`').join('');   // the saved files are Markdown: show the words without the backticks
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const [cold, warm, hot] = s.lag;
const [m8, m32, m70] = s.models;
const row = (k) => s.rows.find((r) => r.key === k);
const hpaText = (e) => `${EXPR.hpa(e)} = ${e.desired}`;

const steps = [
  {
    short: 'The lag', chapter: 'problem', title: 'Traffic jumps. The new copy is not ready.',
    body: [
      `<p>You serve ${m32.name} on H100 GPUs with vLLM ${VERSION}, one <b>replica</b> (one copy of the model server) per GPU. At noon the load jumps from ${SCENE.from} to ${SCENE.to} requests a second. One replica serves ${SCENE.cap} a second (our assumption, not a measurement). You decide to add a replica. How many requests are waiting when it is ready?</p>`,
      `<p>That depends on how long a new replica takes to start. llm-d measured three ways to get one (${m32.name}, one H100 per replica, ${FMA.runs}-run means, a cluster that is not ours): a <b>cold start</b>, where a new pod loads the model, takes ${sec1(cold.s)}; a <b>warm</b> start on a launcher process that is already running takes ${sec1(warm.s)}; a <b>hot</b> start that wakes a sleeping vLLM takes ${sec1(hot.s)}. The report puts it first: "${say('fmaDrives')}" and the results follow.</p>`,
      `<p>While the new copy starts, the backlog grows at the gap between arrivals and capacity: ${FORMULA.backlog}. ${EXPR.backlog(cold)} = ${fmtInt(cold.backlog)} requests after the cold start; ${EXPR.backlog(warm)} = ${fmtInt(warm.backlog)} after the warm one; ${EXPR.backlog(hot)} = ${fmtInt(hot.backlog)} after the hot one. That is our arithmetic. One seeded toy run with random arrivals (the Python cell below) gave ${fmtInt(s.sim.cold)}, ${fmtInt(s.sim.warm)} and ${fmtInt(s.sim.hot)}: close, and not equal, because arrivals are random.</p>`,
      `<p>The plan question has two halves. When do you add GPUs: that is what to measure and how a controller reacts (the next three steps). How long do the weights take to load: that is the rest of the lesson. Times here are floors by our model unless we say they were measured.</p>`,
    ],
    callout: { kind: 'insight', text: `The same decision leaves ${fmtInt(cold.backlog)}, ${fmtInt(warm.backlog)} or ${fmtInt(hot.backlog)} requests waiting, depending on how fast a new copy starts.` },
    changes: [['+', 'a lag between deciding and serving']], metrics: chips('during the lag', `${fmtInt(cold.backlog)} waiting (cold)`, `${fmtInt(hot.backlog)} waiting (hot)`),
    scene: () => barsCard('Waiting when the new copy is ready', s.lag.map((l, i) => ({ label: l.key, v: l.backlog, text: fmtInt(l.backlog), color: [COL.changed, COL.mixed, COL.hit][i] })), 'same load, three starts'),
  },
  {
    short: 'Not GPU use', chapter: 'concept', title: 'What not to scale on',
    body: [
      `<p>The obvious signal is how busy the GPU or CPU looks. llm-d says why that fails: "${say('unreliable')}" Batching (serving many requests in one pass) keeps the GPU busy whatever the queue is.</p>`,
      `<p>The project's own Helm example scales on CPU: ${raw(say('helmCpu'))} (the chart's default, switched off until you enable autoscaling). Our reading: it is a placeholder, because the server's CPU use says little about GPU work waiting. vLLM's production-stack tutorial scales on a queue instead: "${say('prodWaiting')}" And Hugging Face's TGI says of its metrics: "${say('tgiQueue')}"</p>`,
      `<p>Why not scale on utilization and wait? llm-d calls utilization metrics lagging indicators: they show saturation only after latency has spiked. Its signal guide says queue depth and KV pressure rise before latency does. Near full load, waiting grows steeply (lesson 5.15 covers it), so a late signal is costly.</p>`,
    ],
    callout: { kind: 'warn', text: 'A busy GPU looks the same whether the server is comfortable or saturated.' },
    changes: [['-', 'CPU and GPU use as the trigger']], metrics: chips('the metric you pick', 'a signal that lags', 'scaling tracks load'),
    scene: () => textCard('What the examples scale on', [
      'vLLM Helm chart: CPU use (placeholder)',
      'production-stack tutorial: waiting requests',
      'llm-d: queue, saturation, tokens, latency',
      'TGI: queue size and queue time',
    ], 'scale on waiting work'),
  },
  {
    short: 'Four signals', chapter: 'concept', title: 'Four signals that count work',
    body: [
      `<p>llm-d scales on signals from its router: "${say('signals')}" In plain words:</p>`,
      `<p><b>Queue depth</b>: how many requests wait, per replica. <b>Saturation</b>: one ratio for how loaded the whole pool is; above one means overloaded. llm-d's saturation detector holds an ideal per replica for both ends: "${say('satQueue')}" (default ${SAT.queue}) and "${say('satKv')}" (default ${SAT.kv}). The KV use is how full the KV pool is (lesson 5.7).</p>`,
      `<p><b>Token backlog</b>: a count of requests treats a short prompt and a long one alike. llm-d: "${say('tokenAware')}" Here that is ${EXPR.tokens} = ${s.tokenRatio} times as much work. Its token-aware path turns the backlog into seconds of queue wait. <b>Estimated latency</b>: scale on the predicted time to first token against a target.</p>`,
      `<p>Our reading: each step down the list knows more about the work and needs more set-up. Waiting requests are the easiest start; token backlog matters when prompt sizes vary a lot. vLLM's metrics page lists ${code('vllmWaiting')} and, for KV use, <code>vllm:kv_cache_usage_perc</code>: "${say('vllmKv')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'Start with waiting requests. Move to token backlog when prompt sizes differ a lot.' },
    changes: [['+', 'four signals that count work']], metrics: chips('router or engine', 'set-up per signal', 'scaling tracks work'),
    scene: () => tableCard('What each signal counts', [['signal', 14, 'start'], ['counts', 406, 'end']], [
      ['queue depth', 'requests waiting'],
      ['saturation', 'a ratio, over one is overload'],
      ['token backlog', 'seconds of queue wait'],
      ['latency', 'time to first token vs target'],
    ], 'count work, not busy', 2),
  },
  {
    short: 'Control law', chapter: 'concept', title: 'How many replicas to ask for',
    body: [
      `<p>Most setups use Kubernetes's horizontal pod autoscaler (HPA). Its rule: ${FORMULA.hpa}. The docs give one case: "${say('hpaDouble')}" It also skips small changes: "${say('hpaTol')}"</p>`,
      `<p>Four cases. ${s.hpa.map((e) => `${hpaText(e)} (ratio ${f2(e.ratio)})${e.inside ? ', inside the tolerance, so it stays at ' + e.cur : ''}`).join('; ')}. The first row uses numbers from llm-d's benchmark: an average of ${FMA.running} running requests per replica against a trigger of ${FMA.runTarget}. The other metrics are ours, to show the rule.</p>`,
      `<p>Up fast, down slow. Kubernetes holds scale-down back: its flag ${raw('--horizontal-pod-autoscaler-downscale-stabilization')} is a "${say('hpaDown')}" llm-d's benchmark sets scale-up with ${FMA.upStab} s of waiting and ${FMA.upPods} pod every ${FMA.upEvery} s, and scale-down with ${FMA.downStab} s and ${FMA.downPods} pod every ${FMA.downEvery} s, checking its metric every ${FMA.poll} s. AIBrix's autoscaler makes the fast side explicit: ${raw(say('kpa'))}. Dynamo's planner predicts load, because "${say('dynamo')}" Prediction is a topic of its own; we only name it.</p>`,
    ],
    callout: { kind: 'insight', text: 'Ask for replicas in proportion to how far the signal is over target. Give them back slowly.' },
    changes: [['+', 'a rule: current × metric ÷ target']], metrics: chips('the autoscaler', `a ${FMA.poll} s check`, 'a replica count'),
    scene: () => tableCard('The rule, four cases', [['replicas, metric vs target', 14, 'start'], ['result', 406, 'end']],
      s.hpa.map((e) => [`${e.cur}, ${e.metric} vs ${e.target}`, e.inside ? `stays ${e.cur}` : `${e.desired} replicas`]), 'ratio times replicas', 3),
  },
  {
    short: 'Cold start', chapter: 'concept', title: `Where ${fmtInt(Math.round(START.total))} seconds go`,
    body: [
      `<p>A <b>cold start</b> has four parts: get a node, get the image, get the weights into GPU memory, and warm up. The warm-up is the engine's own set-up: measure memory, size the KV pool, capture CUDA graphs (recorded GPU work that replays fast, lesson 5.21).</p>`,
      `<p>llm-d measured one cold start of ${m32.name} on one H100. The setup, in the report's words: ${code('setup')}. The report says: "${say('oneData')}" From pod scheduled to serving-ready: ${sec1(START.total)}. The first ${sec1(START.container)} are container start and imports; model loading took ${sec1(START.load)}, of which ${f2(START.read)} s were the safetensors read into the GPU (the rest, ${sec1(s.cold.loadOther)}, is download and other work, and the report does not split it); engine init took ${sec1(START.init)}, with ${sec1(START.graph)} of CUDA graph capture. The parts add to ${sec1(s.cold.parts)}, a little off the total: the report's table gives ${sec1(START.tableLoad)} for the load, and its log line ${sec1(START.load)}.</p>`,
      `<p>What is not in the number. Node provisioning: "${say('node')}", so unknown here. Image pull was ${sec1(START.pull)} with ${say('streaming')}; the report does not say whether that overlaps the container start, and other registries are unknown. Its snapshot total "${say('exclImage')}". The other benchmark, on an OpenShift cluster, measured ${sec1(FMA.startup[0])} for the same model and calls it "${say('fmaStartDef')}". Two real numbers, two clusters, neither ours: "${say('moveFigs')}"</p>`,
    ],
    callout: { kind: 'warn', text: `Weight loading was ${pct(s.cold.shareLoad)} of this cold start. A faster disk cannot fix the other ${pct(s.cold.rest)}.` },
    changes: [['+', 'four parts, three of them measured']], metrics: chips('node, image, GPU', `${sec1(START.total)} measured`, `${pct(s.cold.shareLoad)} is the load`),
    scene: () => tableCard(`One cold start, ${m32.name} (llm-d)`, [['part', 14, 'start'], ['seconds', 406, 'end']], [
      ['node', 'unknown'],
      ['image pull (apart)', sec1(START.pull)],
      ['container and imports', sec1(START.container)],
      ['load weights', sec1(START.load)],
      ['engine init', sec1(START.init)],
      ['pod scheduled to ready', sec1(START.total)],
    ], 'load is under half', 3),
  },
  {
    short: 'Bytes and disks', chapter: 'concept', title: 'How long is the read? Bytes over speed',
    body: [
      `<p>The load moves every stored weight. The size is the <code>total_size</code> in the model's safetensors index: ${m8.name} ${fmtInt(m8.bytes)} bytes (${fmtGB(m8.bytes)}), ${m32.name} ${fmtInt(m32.bytes)} bytes (${fmtGB(m32.bytes)}, ${fmtGiB(m32.bytes)}), ${m70.name} ${fmtGB(m70.bytes)}. They are two bytes per weight (lesson 5.34) and include the embedding table and the output head, both stored. llm-d's log says ${fmtGiB(START.weightsGiB * GiB)} for ${m32.name}: ${f2(s.llmdGap)} GiB apart.</p>`,
      `<p>Our floor for one path: ${FORMULA.floor}. It ignores every other hop, so a real load is slower. The speeds, each with its source: a gp3 volume gives ${rate(PATH.gp3)} included, up to ${rate(PATH.gp3max)} if you pay (AWS: "${say('gp3Base')}"). A p5.48xlarge's EBS link is ${rate(PATH.p5ebs)}, in AWS's table of "${say('ebsCols')}". llm-d measured a warm NFS volume at about ${rate(PATH.nfs)} per tensor-parallel rank. The DistServe testbed's cross-node link was ${rate(PATH.l25)}; the Splitwise paper's A100 cluster had ${rate(PATH.l200)}.</p>`,
      `<p>So ${m32.name} over a gp3 baseline takes at least ${sec1(row('gp3').q32)}; at the gp3 maximum, ${sec1(row('gp3max').q32)}; over a ${rate(PATH.l25)} link, ${sec1(row('l25').q32)}. ${m8.name} needs a quarter of that. A disk that gives ${gbs(row('gp3').gbs)} cannot load a large model in a minute, whatever loader you choose.</p>`,
    ],
    callout: { kind: 'insight', text: 'Floors by our model: weight bytes divided by the speed of one path. A real load is never faster.' },
    changes: [['+', 'floor = bytes ÷ speed']], metrics: chips('disk or network', `${sec1(row('gp3').q32)} at gp3 base`, `${sec1(row('p5ebs').q32)} on p5 EBS`),
    scene: () => tableCard('Floor seconds to read the weights', [['path', 14, 'start'], ['GB/s', 190, 'end'], [m8.name, 300, 'end'], [m32.name, 406, 'end']],
      ['gp3', 'gp3max', 'nfs', 'l25', 'p5ebs', 'l200'].map((k) => [row(k).short, f2(row(k).gbs), secAuto(row(k).q8), secAuto(row(k).q32)]), 'bytes ÷ speed', 0),
  },
  {
    short: 'Near the GPU', chapter: 'concept', title: 'Close to the GPU, and what was measured',
    body: [
      `<p>Closer to the GPU the floors shrink. ConnectX-7's specification lists "${say('ndr')}" for an InfiniBand NDR port: ${rate(PATH.nic)}, or ${f2(row('nic').gbs)} GB/s (our arithmetic). NVIDIA's H100 page prints "${say('pcie')}", the two directions added; one direction is ${rate(PATH.pcie)} (our halving). llm-d measured GPU to GPU over RDMA at about ${rate(PATH.p2p)} with ${say('rank')}: ${f2(P2P.p2pS)} s, against ${sec1(P2P.nfsS)} from warm NFS for the same bytes (${gbs(s.p2p.nfsRate)} and ${gbs(s.p2p.p2pRate)}, our arithmetic).</p>`,
      `<p>The slowest hop sets the time: disk, then host memory, then PCIe, then GPU memory. Tensor parallel (lesson 5.38) does not make a shared network disk faster: all shards still come through the same volume or link, unless each GPU reads from its own path. Our reading.</p>`,
      `<p>Now the measured ${m32.name} load: ${fmtGiB(START.weightsGiB * GiB)} in ${sec1(START.load)} is ${gbs(s.cold.effective)} including the download; the safetensors read alone, ${f2(START.read)} s, is ${gbs(s.cold.readRate)}. Both are above the gp3 baseline rate and below the gp3 maximum, but we do not know that cluster's disk or network, and no Hub download speed is saved, so we draw no conclusion about which hop was slow.</p>`,
    ],
    callout: { kind: 'insight', text: `The measured load ran at ${gbs(s.cold.effective)} to ${gbs(s.cold.readRate)}, far under the ${rate(PATH.pcie)} bus rate, so the bus was not the limit (our reading).` },
    changes: [['~', 'measured rate far under the bus floor']], metrics: chips('the slowest hop', `${gbs(s.cold.effective)} measured`, `${sec1(row('pcie').q32)} bus floor`),
    scene: () => tableCard(`${m32.name} floor and measured, seconds`, [['path', 14, 'start'], ['GB/s', 220, 'end'], [m8.name, 310, 'end'], [m32.name, 406, 'end']], [
      [row('nic').short, f2(row('nic').gbs), secAuto(row('nic').q8), secAuto(row('nic').q32)],
      [row('pcie').short, f2(row('pcie').gbs), secAuto(row('pcie').q8), secAuto(row('pcie').q32)],
      [row('p2p').short, f2(row('p2p').gbs), secAuto(row('p2p').q8), secAuto(row('p2p').q32)],
      ['llm-d read', f2(s.cold.readRate), '–', secAuto(START.read)],
      ['llm-d load', f2(s.cold.effective), '–', secAuto(START.load)],
    ], 'the slowest hop wins', 4),
  },
  {
    short: 'Loaders', chapter: 'concept', title: 'Loaders: safetensors, streaming, direct to GPU',
    body: [
      `<p>Why safetensors? TGI: "${say('tgiShard')}" The safetensors page says only that it is "${say('sftFast')}", with no number, and we found no load speed in the saved pages.</p>`,
      `<p>In vLLM ${VERSION} the flag ${raw(CMD.loadFormat)} defaults to <code>auto</code>: safetensors, with PyTorch bin files as the fallback. The default safetensors strategy (${raw(CMD.strategy)}): "${say('lazy')}" On a network disk vLLM can read ahead: "${say('autoPrefetch')}" The docs say of eager reading: "${say('eager')}" It pulls the files into host memory first. And of prefetch: "${say('prefetch')}"</p>`,
      `<p>Other loaders in the same list: Run:ai Model Streamer, "${say('streamer')}"; fastsafetensors, "${say('fastsft')}", which llm-d's table lists as "${say('fastLimit')}" for ${OSS}. Neither vLLM page gives a speed, so we give none. Another one is for restarts on the same node: "${say('daemon')}" Our reading: that helps a restart, not a new node.</p>`,
    ],
    callout: { kind: 'tip', text: 'Change one load setting at a time and read the load time from the log.' },
    changes: [['+', 'loaders that overlap read and copy']], metrics: chips('host memory and PCIe', 'RAM for eager reads', 'less time idle'),
    scene: () => textCard('Ways to read the checkpoint', [
      'default: memory-mapped, lazy',
      'eager or prefetch: for network disks',
      'Run:ai streamer: reads run side by side',
      'fastsafetensors: GPU direct storage',
    ], 'same bytes, other path'),
  },
  {
    short: 'Skip the work', chapter: 'concept', title: 'Skip the work instead of speeding it up',
    body: [
      `<p>Compile cache. vLLM compiles parts of the model on first start. Point ${raw(CMD.cacheRoot)} at storage that outlives the pod. llm-d warns: "${say('noGuarantee')}" and "${say('nodeLocal')}" In its ModelExpress report, copying the compile cache from a running replica did this: "${say('compile')}" Even then: "${say('graphsPerPod')}" That report's model is ${OSS}, not ours.</p>`,
      `<p>Snapshots. llm-d's GKE guide saves a whole running server, weights and captured graphs included, and restores it on a new node: pod scheduled to ready went from ${sec1(START.total)} to ${sec1(START.restoreS)}, ${times(s.snapshotX)} (our arithmetic). Weights are not read from disk. It is one run on one platform (GKE, a sandbox called gVisor, Spot machines) and leaves out node provisioning.</p>`,
      `<p>Peer to peer. ModelExpress: "${say('follow')}" The first pod downloads; the others take weights from its GPU. Measured on ${OSS}, ${fmtGB(P2P.rankGB * 1e9)} per rank: ${sec1(P2P.nfsS)} from warm NFS against ${f2(P2P.p2pS)} s, ${times(s.p2p.x)} faster. "${say('envOnly')}" It needs a running seed replica and a fast network (our reading).</p>`,
    ],
    callout: { kind: 'insight', text: 'The biggest wins skip the work: a cache, a saved process, or weights copied from a peer.' },
    changes: [['-', 'compile, load or both, by reuse']], metrics: chips('storage, node, peer', 'a cache to keep', `${sec1(START.total)} to ${sec1(START.restoreS)}`),
    scene: () => tableCard('Measured, by llm-d, in seconds', [['what was skipped', 14, 'start'], ['before to after', 406, 'end']], [
      [`compile cache (${OSS})`, `${f1(P2P.compileFrom)} to ${f1(P2P.compileTo)}`],
      [`weights from peer (${OSS})`, `${f1(P2P.nfsS)} to ${f2(P2P.p2pS)}`],
      [`pod snapshot (${m32.name})`, `${f1(START.total)} to ${f1(START.restoreS)}`],
    ], 'skip, do not speed up', 2),
  },
  {
    short: 'Sleep mode', chapter: 'concept', title: 'Keep the process, move the weights',
    body: [
      `<p>vLLM's sleep mode keeps the server running and moves its weights out of GPU memory. "${say('sleep1')}" The process, imports and captured graphs stay. Turn it on with ${raw(CMD.sleepFlag)} and ${raw(CMD.devMode)}, and mind the docs: "${say('devEndpoints')}" They also say: "${say('sleepRam')}"</p>`,
      `<p>llm-d measured it on ${m32.name} (one H100, vLLM ${BENCH_VERSION}): sleeping took ${sec1(START.sleepS)} to copy ${f2(START.sleepGiB)} GiB of weights to host memory, ${gbs(s.sleep.sleepRate)} (our arithmetic); waking took ${f2(START.wakeS)} s, ${gbs(s.sleep.wakeRate)}. The PCIe floor for that copy is ${f2(s.sleep.pcieFloor)} s at ${rate(PATH.pcie)}; the wake took ${times(s.sleep.wakeOver)} that. Our reading: the wake takes seconds, small next to the ${sec1(START.load)} first load.</p>`,
      `<p>In its autoscaling benchmark the <b>hot</b> pass pre-loads every replica, then lets them sleep, so a scale-up only wakes one (the report's table: "${say('fmaHot')}"). Average pod start-up fell to ${sec1(hot.s)}. The costs: host memory for every sleeping replica (${f2(START.sleepGiB)} GiB each for this model), and a sleeping replica's KV cache is gone, so a woken one starts with an empty prefix cache (full lesson 5.43, coming).</p>`,
    ],
    callout: { kind: 'warn', text: 'A sleeping replica still holds host memory, and the sleep endpoints must stay off the public network.' },
    changes: [['+', 'wake in seconds, not minutes'], ['-', 'host memory per sleeping replica']], metrics: chips('GPU and host memory', `${f2(START.sleepGiB)} GiB of RAM each`, `${f2(START.wakeS)} s wake`),
    scene: () => tableCard(`Sleep and wake, ${m32.name} (llm-d)`, [['step', 14, 'start'], ['seconds', 250, 'end'], ['GB/s', 406, 'end']], [
      ['sleep, to host', f1(START.sleepS), f2(s.sleep.sleepRate)],
      ['wake_up', f2(START.wakeS), f2(s.sleep.wakeRate)],
      ['PCIe floor', f2(s.sleep.pcieFloor), f2(PATH.pcie.bps / 1e9)],
    ], 'weights move, process stays', 1),
  },
  {
    short: 'What it buys', chapter: 'concept', title: 'What fast start-up buys',
    body: [
      `<p>The benchmark: ${m32.name}, one H100 per replica, KEDA (an autoscaler add-on) scaling on pool saturation, ${fmtInt(FMA.inTokens)} input tokens per request, a load of ${f1(FMA.rps[0])} requests a second for ${FMA.secs[0]} s and then ${FMA.rps[1]} for ${FMA.secs[1]} s. Results are ${FMA.runs}-run means, and the report warns that small gaps are not significant.</p>`,
      `<p>Results, cold, warm, hot: pod start-up ${FMA.startup.map(sec1).join(', ')}; P95 time to first token (the time nearly every request beats) ${s.fma.ttftS.map(sec1).join(', ')}; failed requests per run ${FMA.failures.map(f1).join(', ')}; average replicas ${FMA.replicas.map(f2).join(', ')}. The hot start was ${times(s.fma.fasterX, 0)} faster to serve, cut the P95 time to first token by ${pct(s.fma.ttftDrop)} and used ${pct(s.fma.replicaDrop, 1)} fewer replicas on average (our arithmetic). Our reading: it scaled out sooner, so it needed fewer copies to stay ahead.</p>`,
      `<p>Limits. One cluster, one model, a step-shaped load. These saturation results used an older setting: "${say('fmaOld')}" The queue-signal pass in the same report has the same order. The price of the fast side is capacity kept ready: the hot pass pre-loads every replica and lets them sleep. What idle replicas cost is the subject of full lesson 5.47, coming.</p>`,
    ],
    callout: { kind: 'insight', text: 'A short lag lets you run fewer copies. The lag is paid for in copies kept ahead of the load.' },
    changes: [['-', `start-up ${sec1(cold.s)} to ${sec1(hot.s)}`], ['-', `${pct(s.fma.replicaDrop)} fewer replicas on average`]], metrics: chips('the whole fleet', 'spare memory or GPUs', `${pct(s.fma.ttftDrop)} lower P95 TTFT`),
    scene: () => barsCard('P95 time to first token, seconds', s.lag.map((l, i) => ({ label: l.key, v: s.fma.ttftS[i], text: sec1(s.fma.ttftS[i]), color: [COL.changed, COL.mixed, COL.hit][i] })), `${pct(s.fma.ttftDrop)} lower, one benchmark`),
  },
  {
    short: 'The answer', chapter: 'result', title: 'The answer, and who owns the rest',
    body: [
      `<p>Our reading of the plan question. Add a GPU when the waiting work, in requests, tokens or seconds, will not drain inside your latency target. A new copy then needs ${sec1(cold.s)} before it helps, in llm-d's cold run, unless you keep it warm: then ${sec1(hot.s)}. Those are llm-d's numbers, not ours; the floors of the weight load (bytes over the slowest path) are lower bounds on the load part only.</p>`,
      `<p>Named, not taught: scale to zero (KEDA supports it), predictive scaling (Dynamo's planner), and warm pools. Tools move: llm-d says "${say('wva')}"</p>`,
      `<p>Hand-offs. A new replica starts with an empty prefix cache (full lesson 5.43, coming). A slow start must not be killed by a probe: vLLM's Kubernetes guide sets a startup probe as ${code('probe')}, which waits up to ${PROBE.period} s times ${PROBE.threshold}, ${fmtInt(s.probeWindow)} s (our arithmetic), long enough for the ${sec1(START.total)} cold start (full lesson 5.44, coming). The platforms that run all of this: full lesson 5.45a, coming. LoRA adapters: full lesson 5.46, coming. The cost of idle replicas: full lesson 5.47, coming.</p>`,
    ],
    callout: { kind: 'tip', text: 'Measure your own cold start, split it into parts, and fix the biggest part first.' },
    changes: [['+', 'signal, rule and lag']], metrics: chips('your fleet', 'spare copies', 'no pile-up'),
    scene: () => textCard('Autoscaling in one card', [
      'signal: waiting work over target',
      'rule: ceil(current × metric ÷ target)',
      `lag: ${sec1(cold.s)} cold, ${sec1(hot.s)} hot`,
      'measure your own cold start',
    ], 'measure, then add'),
  },
];

export const lesson = {
  id: 'autoscale', number: '5.45', track: 'Track 5: Inference engineering', section: 'H. The fleet',
  title: 'Autoscaling and cold start',
  summary: `When to add GPUs, which signal to scale on, and why a new replica takes minutes: the weight load, the other parts of a cold start, and the tricks that skip them, with vLLM ${VERSION} and llm-d's measured runs.`,
  minutes: 17, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '5.45a The platform layer', nextHref: '#/5.45a/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What to scale on, and the rule', step: 3 },
    { text: 'Where a cold start goes', step: 5 },
    { text: 'Weight-load floors: bytes over speed', step: 6 },
    { text: 'Skipping the work: caches, snapshots, sleep', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./autoscale.py', import.meta.url), 'The weight-load floors, the backlog while a new replica starts (formula and a seeded run), the autoscaler rule and the sleep rates. Change a speed, a lag or a load and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/autoscale/math.js'),
  },
};
