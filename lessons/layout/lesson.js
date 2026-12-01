// Lesson 5.40: choosing a TP x PP layout. Every fact comes from ./math.js; no number is typed here
// (tests/check-layout.mjs fails if one is).
import {
  story, quiz, say, name, CMD, FORMULA, EXPR, LINK, NODE, MODEL, PAPER_NAME, TPS, LAT_US, EPOCH_US, SYNC_BATCH, DEMO, PREC, UTIL, HBM_GB, TWO_NODES, DB, CTX,
  EXT_UTIL, VERSION, SOURCES, CHECKED, WORK, DEEPER, fmtInt, fmtMs, fmtUs, fmtGB, times, pct, list,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (fits, room, speed, speedLabel = 'weight-read floor') => ({ fits: metric(fits, 'does it fit'), room: metric(room, 'room for the cache'), speed: metric(speed, speedLabel) });
const N = { q8: MODEL.q8.name, q32: MODEL.q32.name, l70: MODEL.l70.name, l405: MODEL.l405.name };
const GBPS = (x) => `${x} GB/s`;
const tpHeads = TPS.filter((tp) => tp > 1).map((tp) => `TP${tp}`);
const tokens = (l) => fmtInt(l.tokens);
const need = s.need, one = s.one, cp = s.copies, l2 = s.l70two, bf = s.bf, be = s.be;
const gpuCount = (n) => (n.raw === n.withShare ? String(n.raw) : `${n.raw} to ${n.withShare}`);
const yes = (b) => (b ? 'yes' : 'no');

const steps = [
  {
    short: 'The question', chapter: 'problem', title: 'Which layout for this model on these machines?',
    body: [
      `<p>You have a model and some machines. One DGX H100 node holds ${NODE.gpus} H100 GPUs; NVIDIA's guide says "${say('dgxGpus')}". The model can be spread over those GPUs in several ways, and over more nodes in several more. Which way is best?</p>`,
      `<p>Three things decide it. <b>Bytes</b>: do the weights fit, and how much room is left for the KV cache (the saved keys and values of every chat, lesson 5.7)? <b>Links</b>: GPUs inside a node talk fast, GPUs in different nodes talk slowly. <b>Time per token</b>: more GPUs read the weights sooner, but they have to sync more often.</p>`,
      `<p>Three tools, one line each. <b>Tensor parallel</b> (TP) cuts every layer's matrices across GPUs, so each GPU reads a slice of every layer (lesson 5.38). <b>Pipeline parallel</b> (PP) cuts the stack of layers into stages, one group of GPUs per stage (lesson 5.39). A <b>copy</b> (vLLM calls it data parallel) is the whole model again, serving its own chats. A layout says how many of each.</p>`,
      `<p>We follow vLLM ${VERSION} on H100 SXM GPUs with chats of ${CTX} tokens, as in lessons 5.38 and 5.39, with ${N.q32} as the main model. Every time here is a floor by our model, never a measurement: the bytes of every stored weight, embedding table included, read once at the card's memory speed. NVIDIA's H100 page lists "${say('h100Bw')}" for the SXM card, so floor = ${FORMULA.floor}. There are three kinds of floor. Most count the weight read only. The step on syncs adds each sync's ring time (its time on the wire, best case) and its fixed delay. The step on crossing nodes adds the fixed delay only. Every cache size is an upper bound, and we split the weights evenly over the GPUs. Nothing here ran on a GPU.</p>`,
    ],
    callout: { kind: 'insight', text: 'Start with bytes: the weights decide how many GPUs, then the cache decides how many more.' },
    changes: [['+', 'a layout to choose: TP, PP and copies']], metrics: chips('the first question', '—', '—'),
    scene: () => barsCard('Weights in BF16, GB', [
      { label: N.q32, v: s.bytes.q32, text: fmtGB(s.bytes.q32), color: COL.hit },
      { label: N.l70, v: s.bytes.l70, text: fmtGB(s.bytes.l70), color: COL.mixed },
      { label: N.l405, v: s.bytes.l405, text: fmtGB(s.bytes.l405), color: COL.changed },
      { label: 'one node', v: s.bytes.node, text: fmtGB(s.bytes.node, 0), color: COL.own },
    ], 'bytes come first', 280),
  },
  {
    short: 'Bytes', chapter: 'concept', title: 'Count the bytes before anything else',
    body: [
      `<p>vLLM's own advice starts here: "${say('vllmFits')}" One step up: "${say('vllmNode')}", share it across the node's GPUs with tensor parallelism. Past one node: "${say('vllmCommon')}"</p>`,
      `<p>So count. ${N.q32} is ${fmtGB(s.bytes.q32)} (the index of its saved files, two bytes per weight). One H100 has ${HBM_GB} GB, and vLLM does not hand all of it to the cache. Its config says: "${say('gmu')}" and "${say('gmuExt')}" (the extensible KV cache is a cache that vLLM sizes from the memory it measures). So on CUDA, vLLM ${VERSION} defaults to ${EXT_UTIL.toFixed(1)}, and ${UTIL} is the fixed fallback. We use ${UTIL} as a cautious fixed share (our choice) for every number here. ${N.q32} fits one GPU and leaves ${fmtGB(one[0].poolGB, 2)} for the cache at ${UTIL}; at ${EXT_UTIL.toFixed(1)} it would leave ${fmtGB(s.ext.poolGB, 2)}, ${tokens(s.ext)} tokens (our arithmetic). ${N.l70} is ${fmtGB(s.bytes.l70)}: at least ${need.l70.raw} GPUs.</p>`,
      `<p>${N.l405} is the case that does not fit a node. Counted from its saved config (${s.layers.l405} layers, ${fmtInt(MODEL.l405.hidden)} wide, ${fmtInt(MODEL.l405.inter)} in the feed-forward layers), it has ${s.params405.toFixed(1)} billion parameters, ${fmtGB(s.bytes.l405)} at two bytes each. ${EXPR.gpus405} = ${need.l405.exact.toFixed(2)}: ${need.l405.raw} H100s by memory alone, ${need.l405.withShare} at our ${UTIL} share, more than the ${NODE.gpus} in a node. In ${PREC.bf16} no one-node layout exists. Our arithmetic.</p>`,
      `<p>Precision is the first lever: if every weight took one byte, the same model would be ${fmtGB(s.bytes.fp8)}, ${need.fp8.raw} GPUs. What precision does to quality is lesson 5.34; a later step comes back to what it does to the layout.</p>`,
    ],
    callout: { kind: 'tip', text: `Weights alone already set the GPU count: ${FORMULA.minTp}.` },
    changes: [['+', 'GPU count from weight bytes']], metrics: chips('by weight bytes', `${fmtGB(one[0].poolGB, 2)} left`, '—'),
    scene: () => tableCard(`GPUs the weights need (${PREC.bf16} unless noted)`, [['model', 14, 'start'], ['weights', 276, 'end'], ['GPUs', 406, 'end']], [
      [N.q32, fmtGB(s.bytes.q32), gpuCount(need.q32)],
      [N.l70, fmtGB(s.bytes.l70), gpuCount(need.l70)],
      [`${N.l405} ${PREC.bf16}`, fmtGB(s.bytes.l405), gpuCount(need.l405)],
      [`${N.l405} ${PREC.fp8}, one byte`, fmtGB(s.bytes.fp8), gpuCount(need.fp8)],
    ], 'count GPUs by bytes', 2),
  },
  {
    short: 'Track 4 in brief', chapter: 'concept', title: 'Four ideas from Track 4, one line each',
    body: [
      `<p>Track 4 (links, collectives, the basics of tensor and pipeline parallelism) is not built yet, so here is each idea we need.</p>`,
      `<p><b>Links</b> (full lesson 4.1, coming). Inside the node the GPUs are joined by NVSwitch chips (switches that link every GPU to every other): "${say('dgxSwitch')}" That is ${LINK.nvlinkTotal} GB/s for both directions together, so ${LINK.nvlinkDir} GB/s each way (our halving; the JAX scaling book says "${say('jaxLinks')}"). Out of the node, the guide lists "${say('dgxCards')}" (InfiniBand is a fast network used between servers), and: "${say('dgxNic')}" The guide does not say one card per GPU; by our reading it is one each, so ${EXPR.nic} per GPU, our arithmetic. The JAX quote above agrees: its per-node figure divided by the GPUs in a node gives the same. That is ${times(LINK.slower, 0)} less than inside the node.</p>`,
      `<p>An older HDR card is slower: "${say('hdr')}", ${EXPR.hdr}, ${GBPS(LINK.hdrGBs)}. By our reading the DGX H100's cards are NDR: the ConnectX-7 table says "${say('ndr')}", ${LINK.ndrGbps} Gb/s, which matches the guide's figure.</p>`,
      `<p><b>Collectives</b> (full lessons 4.2 and 4.3, coming). An all-reduce leaves every GPU with the sum of all the GPUs' pieces. For S bytes over n GPUs at B bytes per second, nccl-tests (NVIDIA's test programs for NCCL, the library that runs collectives between GPUs) gives the best case ${raw(say('ncclBound'))}, our shorthand ${FORMULA.ring}. Each call also has a fixed delay. The only figure we saved is Epoch AI's: the "${say('epochLat')}". It belongs to their model, not to vLLM's own kernels and not to our measurements, so wherever the delay matters below we show ${LAT_US.map((u) => fmtUs(u)).join(', ')}. Epoch's reading: "${say('epochLatency')}"</p>`,
      `<p><b>Tensor parallel</b> (full lesson 4.5, coming). Each layer has two halves, attention and the feed-forward block, and each half ends in one all-reduce. Add one all-reduce at the start (the embedding) and one gather at the end (the scores over the vocabulary; vLLM's code says "${say('logitsGather')}"): ${s.colls.q32} syncs per step for ${N.q32} (lesson 5.38 counts them). <b>Pipeline stages</b> (full lesson 4.7, coming): cut the layers into groups; one pair of activation tensors crosses each cut, instead of a sync in every layer.</p>`,
    ],
    callout: { kind: 'tip', text: 'Inside a node: fast links and many syncs. Between nodes: slow links, so send as little as possible.' },
    changes: [['+', 'fast inside, slow between nodes']], metrics: chips('—', '—', `${LINK.nvlinkDir} vs ${LINK.nicGBs} GB/s`, 'link speed per GPU'),
    scene: () => tableCard('Two speeds, per GPU', [['link', 14, 'start'], ['speed', 406, 'end']], [
      ['inside a node, each way', GBPS(LINK.nvlinkDir)],
      ['out of the node, NDR card', GBPS(LINK.nicGBs)],
      ['out of the node, HDR card', GBPS(LINK.hdrGBs)],
      ['base delay of an all-reduce, Epoch', fmtUs(EPOCH_US)],
    ], 'fast inside, slow out', 1),
  },
  {
    short: 'One node', chapter: 'concept', title: 'Inside one node, pick TP by the cache you need',
    body: [
      `<p>${N.q32} has ${s.layers.q32} layers, ${s.heads.q32} query heads and ${s.heads.kvq32} KV heads (its saved config). Room for the cache is ${UTIL} of the card minus the weights each GPU holds. Each GPU also keeps only its share of the KV heads, so the cache per token per GPU shrinks too. At TP${one[0].tp} the room is ${fmtGB(one[0].poolGB, 2)}: ${tokens(one[0])} tokens, ${fmtInt(one[0].chats)} chats of ${CTX}. At TP${one[1].tp}: ${tokens(one[1])}. At TP${one[2].tp}: ${tokens(one[2])}. At TP${one[3].tp}: ${tokens(one[3])}. ${NODE.gpus} times the GPUs gives ${times(s.roomGain, 1)} the room, because weights and cache both shrink per GPU. Upper bounds, our arithmetic.</p>`,
      `<p>Which sizes are allowed? vLLM's Qwen3 code asserts "${say('headsDiv')}", and once TP passes the KV heads it copies them: "${say('kvCopy')}" Each KV head would be copied ${s.tp16.copies} times at TP${s.tp16.tp}, the room per token stops shrinking, and the room is ${fmtInt(s.tp16.tokens)} tokens, only ${pct(s.wideMore)} more than TP${one[3].tp} for twice the GPUs, with the second half in another node.</p>`,
      `<p>So choose the smallest TP whose room covers your chats, then check time per token. Our example target (not from a source): ${EXPR.needOne}. TP${one[0].tp} holds ${tokens(one[0])}: no. TP${one[s.smallest].tp} holds ${tokens(one[s.smallest])}: yes. The weight-read floor is ${fmtMs(one[s.smallest].floor)} there against ${fmtMs(one[3].floor)} at TP${one[3].tp}, which is what the next step weighs. vLLM tells you the real numbers when it starts: "${say('kvLine')}" and "${say('concLine')}" (the example in its docs, not our run). "${say('addMore')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'Room grows faster than the GPU count, so the smallest TP that covers your chats is a good start.' },
    changes: [['~', 'size TP by tokens of cache, not by node size']], metrics: chips('at any TP', `${fmtInt(one[0].tokens)} to ${fmtInt(one[3].tokens)}`, `${fmtMs(one[3].floor)} to ${fmtMs(one[0].floor)}`),
    scene: () => tableCard(`${N.q32} on one node`, [['layout', 14, 'start'], ['tokens', 200, 'end'], ['chats', 300, 'end'], ['floor', 406, 'end']],
      one.map((l) => [name(l), tokens(l), fmtInt(l.chats), fmtMs(l.floor)]), 'room grows faster than TP', s.smallest),
  },
  {
    short: 'Syncs', chapter: 'concept', title: 'What more TP costs: the syncs',
    body: [
      `<p>More TP means a faster weight read and more syncs. We show it on ${N.q8}, where the weights are small and the syncs stand out. Each step has ${s.q8.coll} syncs: ${s.q8.layerSyncs} all-reduces in the layers, one all-reduce in the embedding and one gather of the logits (${s.q8.allReduces} all-reduces and ${s.q8.gathers} gather). Our model prices the gather like an all-reduce, though it moves more bytes. At batch ${SYNC_BATCH} each carries ${EXPR.msg} = ${s.q8.msgKiB.toFixed(0)} KiB. The best-case ring time of such a message, with B = ${LINK.nvlinkDir} GB/s each way inside the node, is tiny. The fixed delay is what counts, so the table varies it.</p>`,
      `<p>Floor of one step = weight read + ${s.q8.coll} × (ring time + delay), our arithmetic. One GPU: ${fmtMs(s.q8.one)}. At ${fmtUs(LAT_US[1])} (Epoch's number) TP${TPS[3]} gives ${fmtMs(s.sync30[3].total)}, ${times(s.sync30[3].speed)} over one GPU for ${TPS[3]} times the GPUs. At ${fmtUs(LAT_US[2])} it gives ${fmtMs(s.syncRows[2].rows[3].total)}, ${times(s.syncRows[2].rows[3].speed)}: no faster than one GPU. At ${fmtUs(LAT_US[0])} it gives ${fmtMs(s.syncRows[0].rows[3].total)}, ${times(s.syncRows[0].rows[3].speed)}.</p>`,
      `<p>No saved source gives the delay for vLLM. It may use its own all-reduce for small messages, which may be faster; we did not measure it. Databricks measured something close. Its MBU is the share of the card's memory bandwidth in use: "${say('dbMbu')}" (TensorRT-LLM on A100-40G, batch one, ${fmtInt(DB.tokens)}-token requests). The lesson: the fewer syncs, the better, so take the smallest TP that gives the room and the latency you need.</p>`,
    ],
    callout: { kind: 'warn', text: `The delay of one all-reduce is not known for vLLM: at ${fmtUs(LAT_US[2])} even TP${TPS[3]} is no faster than one GPU.` },
    changes: [['~', 'step floor = weight read + syncs']], metrics: chips('—', '—', `${times(s.syncRows[0].rows[3].speed, 1)} to ${times(s.syncRows[2].rows[3].speed, 2)}`, `speed-up at TP${TPS[3]}, floor with syncs`),
    scene: () => tableCard(`${N.q8}, batch ${SYNC_BATCH}: speed-up over one GPU`, [['delay', 14, 'start'], [tpHeads[0], 230, 'end'], [tpHeads[1], 320, 'end'], [tpHeads[2], 406, 'end']],
      s.syncRows.map((r) => [fmtUs(r.lat), times(r.rows[1].speed), times(r.rows[2].speed), times(r.rows[3].speed)]), 'the delay decides', LAT_US.indexOf(EPOCH_US)),
  },
  {
    short: 'Copies', chapter: 'concept', title: 'Copies keep the step short but cost room',
    body: [
      `<p>A copy is the whole model again, so its weights are paid again. On ${NODE.gpus} GPUs, ${N.q32}: ${cp.map((l) => `${name(l)} holds ${fmtInt(l.total)} tokens, floor ${fmtMs(l.floor)} per copy`).join('; ')}. Going from one group to ${NODE.gpus} one-GPU copies cuts the room ${times(s.copyLoss, 1)} (upper bounds, our arithmetic).</p>`,
      `<p>Inside one node all GPUs are already one fast group, so one wide group has the most room and the shortest weight-read floor. Copies pay when you have more GPUs than the weights and the cache need: a second node, next step. Throughput of copies against one group was not modelled: no saved source measures it.</p>`,
      `<p>In vLLM the GPUs of one copy are a product: "${say('world')}" (a third factor, for prefill context parallel, is lesson 5.40a's). Copies are a separate setting: "${say('dpField')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'Each copy pays the weights again, so copies lose cache room; they win when a node would be left over.' },
    changes: [['~', 'copies trade room for independence']], metrics: chips('each copy holds it', `${fmtInt(cp[3].total)} to ${fmtInt(cp[0].total)}`, `${fmtMs(cp[0].floor)} to ${fmtMs(cp[3].floor)}`),
    scene: () => tableCard(`${N.q32} on ${NODE.gpus} GPUs`, [['layout', 14, 'start'], ['tokens', 250, 'end'], ['floor per copy', 406, 'end']],
      cp.map((l) => [name(l), fmtInt(l.total), fmtMs(l.floor)]), 'copies cost room', 0),
  },
  {
    short: 'Two nodes', chapter: 'concept', title: 'Two nodes for a model that fits one',
    body: [
      `<p>${N.l70} is ${fmtGB(s.bytes.l70)}. On one GPU it does not fit; on one node at TP${s.l70one[3].tp} each GPU holds ${fmtGB(s.l70one[3].perGpuGB)} and the room is ${tokens(s.l70one[3])} tokens, floor ${fmtMs(s.l70one[3].floor)}. Our example target (not from a source): ${EXPR.need}. One node cannot hold it. Halving the cache bytes with an ${PREC.fp8} cache (lesson 5.35, if the accuracy cost is acceptable) would hold ${tokens(s.l70fp8)}, enough. Or add a second node.</p>`,
      `<p>With ${TWO_NODES} GPUs: <b>${name(l2[0])}</b> holds ${fmtInt(l2[0].total)} tokens, floor ${fmtMs(l2[0].floor)} per copy, and every sync stays inside a node. <b>${name(l2[1])}</b> holds ${fmtInt(l2[1].total)} tokens; the floor is ${fmtMs(l2[1].floor)} too, because the stages run one after another and a token passes through both (lesson 5.39), and it adds one send across the nodes. <b>${name(l2[2])}</b> holds ${fmtInt(l2[2].total)}: only ${s.heads.kvl70} KV heads, so each is copied ${l2[2].copies} times, and its ${s.colls.l70} syncs cross the node boundary. Its floor of ${fmtMs(l2[2].floor)} leaves those syncs out. The first two hold the target; ${name(l2[2])} does not.</p>`,
      `<p>Our reading: our numbers do not show copies winning. Two copies hold ${pct(s.copiesShare, 0)} of what ${name(l2[1])} holds, so copies give up ${pct(s.copiesLoss, 0)} of the room, at the same floor; the stages add one small send (${fmtUs(s.sendUs, 1)}, next step). The floor model cannot show a throughput gain. The case for copies rests on Epoch's claim and on keeping every sync inside a node: "${say('epochPp')}" (high-bandwidth memory is the GPU's fast memory). In a toy, ${DEMO.chats} made-up chats of ${fmtInt(DEMO.min)} to ${fmtInt(DEMO.max)} tokens (lengths from Park-Miller random numbers, a simple repeatable formula, seed ${DEMO.seed}; not real traffic) need ${fmtInt(s.demo.total)} tokens. Each chat goes to the pool with the most room left and must fit whole in it, or it is turned away. One node admits ${s.demo.one} of them; ${name(l2[0])} admits ${s.demo.two}; ${name(l2[1])} admits ${s.demo.pp}; ${name(l2[2])} admits ${s.demo.wide}. Throughput was not measured.</p>`,
    ],
    callout: { kind: 'insight', text: 'If the model fits one node, a second node is often used for a second copy. Our numbers do not show it winning; the case rests on Epoch\'s claim.' },
    changes: [['+', 'second node: copies first']], metrics: chips('one node fits it', `${fmtInt(l2[0].total)} tokens`, fmtMs(l2[0].floor)),
    scene: () => tableCard(`${N.l70}, ${TWO_NODES} GPUs`, [['layout', 14, 'start'], ['tokens', 250, 'end'], ['holds target', 406, 'end']],
      l2.map((l) => [name(l), fmtInt(l.total), yes(l.fitsNeed)]), 'copies keep the step short', 0),
  },
  {
    short: 'Across nodes', chapter: 'concept', title: `When one node cannot hold the weights: ${N.l405}`,
    body: [
      `<p>${N.l405} in ${PREC.bf16} is ${fmtGB(s.bytes.l405)}: two nodes, ${fmtGB(bf[0].perGpuGB)} of weights and ${fmtGB(bf[0].poolGB)} of room on each GPU. The saved config says ${s.heads.l405cfg} KV heads (Meta's paper table says ${s.heads.l405paper}, which would change the room; the last paragraph of this step shows how), and with them either layout below holds ${tokens(bf[0])} tokens; weights dominate, so the layout hardly changes the room. vLLM's docs give two ways: "${say('vllmCommon')}" and, as the alternative, one group across everything, the same page's ${raw(CMD.tp16)}.</p>`,
      `<p>The difference is where the syncs go. With ${name(bf[1])} all ${s.colls.l405} syncs per step (${EXPR.colls}; the logits one is a gather, priced like an all-reduce) cross the node boundary. With ${name(bf[0])} they all stay inside a node, and one send crosses at the cut: two tensors, each TP rank (one GPU's place in its tensor group) sending one eighth, ${fmtUs(s.sendUs, 1)} of bandwidth time at batch ${SYNC_BATCH} on one ${GBPS(LINK.nicGBs)} card (our arithmetic; its start-up delay has no source). vLLM's code says: "${say('ppGather')}" The receiving node's all-gather inside the node is left out of our numbers.</p>`,
      `<p>Floors here count the weight read and the fixed delay of each sync only; ring time and the send are left out of both sides. ${name(bf[1])} is ${fmtMs(be.wide)} of weight reading plus ${be.nc} × t<sub>x</sub>, where t<sub>x</sub> is the fixed delay of one all-reduce that crosses the nodes (not the whole call). ${name(bf[0])} is ${fmtMs(be.nodeW)} plus ${be.nc} in-node syncs at ${fmtUs(EPOCH_US)}: ${fmtMs(be.node)}. They are equal when t<sub>x</sub> = ${FORMULA.break}: the in-node delay plus ${fmtUs(be.perUs, 1)}. With Epoch's ${fmtUs(EPOCH_US)}: ${fmtUs(be.us, 1)}. For in-node delays of ${s.beIn.map((b) => fmtUs(b.lat)).join(', ')} it is ${s.beIn.map((b) => fmtUs(b.us, 1)).join(', ')}.</p>`,
      `<p>How big is what we left out? One all-reduce at batch ${SYNC_BATCH} carries ${fmtInt(s.ring.msg)} bytes. By our arithmetic its best-case ring time over ${TWO_NODES} GPUs on ${GBPS(LINK.nicGBs)} cards is ${fmtUs(s.ring.cross, 1)}, and inside a node at ${GBPS(LINK.nvlinkDir)} it is ${fmtUs(s.ring.inNode, 1)}. So a whole cross-node call lasts at least ${fmtUs(s.ring.cross, 1)} plus its delay, and the table below is a table of delays. Put the ring times and the ${fmtUs(s.sendUs, 1)} send into both sides and the break-even falls to ${fmtUs(s.ring.beRing, 1)}. Both figures are arithmetic on a delay no source measures.</p>`,
      `<p>We cannot say which wins, because no saved source measures a crossing; nccl-tests on two nodes would. Outside evidence points both ways. SGLang measured long-prompt prefill (reading the prompt, chunk by chunk) on nodes of H20 GPUs (another NVIDIA GPU, not ours) with Qwen3-235B-A22B-FP8 and DeepSeek-V3.1: "${say('sglangPp')}" Meta's paper, ${PAPER_NAME} with ${PREC.fp8} feed-forward layers on H100 hosts, decoding (TTIT is the time to produce each next token): "${say('metaDecode')}" Moonshot's guide for Kimi-K2: "${say('kimiUnit')}" That is a minimum size for a mixture-of-experts model, not a comparison of one wide group with node-sized groups. The rule: crossing nodes costs a lot per step, so do it only when the alternatives cost more.</p>`,
      `<p>One more caution. The Llama 3 paper's table says: "${say('llamaTable')}" Its columns are the three model sizes, so ${N.l405} has ${s.heads.l405paper} KV heads, not the saved config's ${s.heads.l405cfg}. Weights would be ${fmtGB(s.bytes.l405paper)}, the break-even ${fmtUs(s.be8.us, 1)} instead of ${fmtUs(be.us, 1)}, and the room ${tokens(s.paperHeads.tp8pp2)} tokens at ${name(bf[0])} and ${tokens(s.paperHeads.tp16)} at ${name(bf[1])}. Our numbers use the config; the question stays open.</p>`,
    ],
    callout: { kind: 'warn', text: `Which layout wins for ${N.l405} depends on a cross-node sync time we do not have. Measure it.` },
    changes: [['~', `break-even ${fmtUs(be.us)} at Epoch's delay`]], metrics: chips('two nodes', `${fmtGB(bf[0].poolGB)} per GPU`, `${fmtMs(s.sweep[0].wide)} or ${fmtMs(be.node)}`, `step floor, ${fmtUs(s.sweep[0].x)} crossing delay`),
    scene: () => tableCard(`${N.l405} floor per step`, [['cross-node delay', 14, 'start'], [name(bf[1]), 250, 'end'], [name(bf[0]), 406, 'end']],
      s.sweep.map((r) => [fmtUs(r.x), fmtMs(r.wide), fmtMs(r.node)]), 'a number we lack', -1),
  },
  {
    short: 'Fewer bytes', chapter: 'concept', title: 'Or shrink the bytes and stay in one node',
    body: [
      `<p>Meta's paper on million-token prompts used ${PAPER_NAME} on hosts of ${NODE.gpus} H100s: "${say('metaFp8')}" and "${say('metaOneNode')}" (GQA is grouped-query attention, the shared KV heads we met above; TP${NODE.gpus} in the quote is tensor parallel over the node.) Their cards are not ours: "${say('metaHbm')}"</p>`,
      `<p>Our count, ${N.l405} at TP${s.fp8.tp} on one node: with every weight one byte, ${fmtGB(s.bytes.fp8)}, so ${fmtGB(s.fp8.perGpuGB)} per GPU, ${fmtGB(s.fp8.poolGB)} of room, ${tokens(s.fp8)} tokens, floor ${fmtMs(s.fp8.floor)}. The saved ${PREC.fp8} mirror's files add up to ${fmtGB(s.bytes.mirror)}, because its config leaves the attention layers, the output layer and the feed-forward layers of the first and last layers unconverted (our reading of its list of modules not to convert). Then it is ${fmtGB(s.mirror.perGpuGB, 2)} per GPU, ${fmtGB(s.mirror.poolGB, 2)} of room, ${tokens(s.mirror)} tokens, floor ${fmtMs(s.mirror.floor)}. It fits, with less room than the one-byte count says.</p>`,
      `<p>Against ${PREC.bf16} on two nodes at ${name(bf[0])} (floor ${fmtMs(bf[0].floor)} before syncs), one node at ${PREC.fp8} has a lower floor and nothing crosses a node boundary. What ${PREC.fp8} does to the answers is lesson 5.34's question; we did not test it here. Precision comes before more nodes.</p>`,
    ],
    callout: { kind: 'tip', text: 'Before adding a node, ask whether fewer bytes per weight would let the model stay in one.' },
    changes: [['-', 'a node boundary, if the smaller file fits']], metrics: chips('one node', `${fmtInt(s.mirror.tokens)} tokens`, `${fmtMs(s.fp8.floor)} to ${fmtMs(s.mirror.floor)}`),
    scene: () => tableCard(`${N.l405}: room and floor`, [['setup', 14, 'start'], ['GPUs', 210, 'end'], ['tokens', 316, 'end'], ['floor', 406, 'end']], [
      [`${PREC.bf16} ${name(bf[0])}`, String(bf[0].gpus), tokens(bf[0]), fmtMs(bf[0].floor)],
      [`${PREC.fp8}, one byte`, String(s.fp8.gpus), tokens(s.fp8), fmtMs(s.fp8.floor)],
      [`${PREC.fp8}, mirror file`, String(s.mirror.gpus), tokens(s.mirror), fmtMs(s.mirror.floor)],
    ], 'fewer bytes, one node', 1),
  },
  {
    short: 'What changes it', chapter: 'concept', title: 'Things that change the answer',
    body: [
      `<p><b>No fast links, or a GPU count that does not divide.</b> vLLM's docs: "${say('noNvlink')}" In its terms: use pipeline stages inside the node. Layers need not divide evenly; vLLM's rule: "${say('ppSplit')}" With more than two stages there is a second rule: "${say('ppMiddle')}" ${MODEL.l405.layers} layers on four stages leave two over, so the extra layers go to the middle stages: ${list(s.splits.l405x4)}.</p>`,
      `<p><b>Mixture of experts</b> (a model that sends each token to a few expert sub-networks; lesson 5.42 owns it). Moonshot: "${say('kimiUnit')}" (a minimum size for that model, not a comparison with pipeline layouts) and "${say('kimiPp')}" Baseten, GPT-OSS-120B on B200 GPUs: "${say('baseten')}" (EP1 means the experts are not split across GPUs). Baseten chose a plain tensor split with no expert split for the lowest latency on one model; we have no source for the throughput case.</p>`,
      `<p><b>Quantization blocks.</b> SGLang's authors, on long-prompt runs: "${say('sglangBlock')}" A limit specific to those models and that engine at that time, but it shows the layout table is not only arithmetic.</p>`,
      `<p><b>Very long prompts</b> (lesson 5.40a; CP is context parallel). Meta: "${say('metaCp')}" <b>Mixed machines</b>: vLLM's docs say "${say('identical')}" A sync waits for its slowest GPU, so mixing GPU generations lets the oldest set the pace (our reading, not measured).</p>`,
    ],
    callout: { kind: 'tip', text: 'The ladder is for dense models on identical GPUs with fast links; each of these breaks one assumption.' },
    changes: [['~', 'pointers, not new rules']], metrics: chips('—', '—', '—'),
    scene: () => textCard('What can change the layout', [
      'no fast links: pipeline inside a node',
      'mixture of experts: lesson 5.42',
      'quantization blocks can cap TP',
      'very long prompts: lesson 5.40a',
    ], 'conditions, not rules'),
  },
  {
    short: 'Check it', chapter: 'concept', title: 'Check it on a real cluster',
    body: [
      `<p>Start the server and read two lines: "${say('kvLine')}" and "${say('concLine')}" (from vLLM's docs, not our run). Compare them with the room our arithmetic gave; ours are upper bounds, so a real line below ours is expected. If either is below your need: "${say('addMore')}"</p>`,
      `<p>Launch. ${raw(CMD.tp8pp2)} uses ${TWO_NODES} GPUs. Ray (a framework for running Python programs across machines) is the default for several nodes; the other way runs ${raw(say('nnodes'))} on the head node and ${raw(say('headless'))} on the others (the docs' two-node example). The docs' rule for every node: "${say('identical')}"</p>`,
      `<p>Check the network. "${say('fastLinks')}" Run with ${raw(CMD.trace)} and look for ${raw(say('ncclGood'))} (InfiniBand with GPUDirect, where the network card reaches GPU memory directly: efficient) rather than ${raw(say('ncclBad'))} (a raw socket, not efficient for cross-node tensor parallelism). The docs set ${raw(say('ncclHca'))} for InfiniBand.</p>`,
      `<p>The number we lack is one all-reduce across two nodes at your batch's message size: batch times hidden size times two bytes, ${fmtInt(s.ring.msg)} bytes at batch ${SYNC_BATCH} for ${N.l405}. nccl-tests measures it with ${raw('all_reduce_perf')} (the program's name is from the nccl-tests README, which is not one of our saved files). Run it across both nodes and inside one node, and subtract the ring time of the previous steps to get the delay. We did not run it, and nothing in this lesson ran on a cluster.</p>`,
    ],
    callout: { kind: 'tip', text: 'Read the cache lines, check for GPUDirect, and time one cross-node all-reduce before you commit to a wide group.' },
    changes: [['+', 'two log lines, one network check']], metrics: chips('—', 'the KV cache line', 'one all-reduce call', 'the number we lack'),
    scene: () => textCard('Three checks on a real cluster', [
      'the KV cache size line, in tokens',
      'the maximum concurrency line',
      'NCCL trace: GPUDirect, not socket',
      'time one all-reduce across nodes',
    ], 'measure, then decide'),
  },
  {
    short: 'The ladder', chapter: 'result', title: 'The answer, in order',
    body: [
      `<p><b>First, bytes</b> (lesson 5.34): fewer bytes per weight can save a whole node. <b>Then</b> if the model fits one GPU with room, do nothing. If it fits one node, use TP inside the node and take the smallest size whose room covers your chats and whose latency you can live with (${N.q32}: TP${one[s.smallest].tp} covers ${fmtInt(s.needOne.tokens)} tokens). <b>Then</b> if you have more nodes than the weights need, copies are the usual advice, though our numbers do not show them winning (${N.l70}: ${name(l2[0])} holds ${fmtInt(l2[0].total)} tokens at a ${fmtMs(l2[0].floor)} floor). <b>Last</b>, when weights or cache need more than a node: TP across the GPUs of a node, PP across nodes, and a wide TP group only when a measured cross-node delay beats the break-even (${fmtUs(be.us)} by our delay-only arithmetic at Epoch's ${fmtUs(EPOCH_US)}).</p>`,
      `<p>Our numbers are floors and upper bounds. We have no GPU run, no measured cross-node delay and no throughput of copies against groups. The three things that would settle most questions: vLLM's cache-size line, one nccl-tests call across nodes, and a throughput test of your own traffic.</p>`,
      `<p>Next: lesson 5.40a, long-context parallelism, where a third axis splits one very long prompt across nodes.</p>`,
    ],
    callout: { kind: 'tip', text: 'Bytes, then one node, then copies, then PP across nodes. Measure the crossing before using a wide TP group.' },
    changes: [['+', 'bytes, node, copies, nodes']], metrics: chips('by bytes first', 'by the room you need', 'by a measured sync'),
    scene: () => textCard('The ladder', [
      'first: the bytes (precision)',
      'then: one GPU, or TP inside one node',
      'then: copies for spare nodes',
      'last: TP in a node, PP across nodes',
    ], 'bytes, node, copies, nodes'),
  },
];

export const lesson = {
  id: 'layout', number: '5.40', track: 'Track 5: Inference engineering', section: 'G. More than one GPU',
  title: 'Choosing a TP × PP layout',
  summary: `Given the weights, the GPUs per node and the cache you need, which layout across nodes? A ladder from bytes to copies to pipeline stages, with the floors and cache room worked out for Qwen3-32B and Llama models on H100s in vLLM ${VERSION}.`,
  minutes: 18, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '5.40a Long-context parallelism', nextHref: '#/5.40a/1',
  metrics: [{ key: 'fits', label: 'Fits' }, { key: 'room', label: 'Cache room' }, { key: 'speed', label: 'Step floor' }],
  legend: [],
  goals: [
    { text: 'Count the bytes first', step: 2 },
    { text: 'Pick TP by cache room, and see what syncs cost', step: 5 },
    { text: 'Copies against pipeline stages', step: 7 },
    { text: 'The cross-node break-even', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./layout.py', import.meta.url), `Cache room and step floors by layout for ${N.q32} and ${N.l70}, the sync delay table, the ${N.l405} break-even and a toy admit-the-chats run. Change a model, a delay or a layout and run it again.`),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/layout/math.js'),
  },
};
