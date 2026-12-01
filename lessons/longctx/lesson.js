// Lesson 5.40a: long-context parallelism. Every fact comes from ./math.js; no number is typed here
// (tests/check-longctx.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, SGL, LAT_US, LAT_ORDER, NODE, NVL_GBS, NIC_GBS, TP_NODE, TP_TWO, SHARE_LOW, TOYCP, DCPS, PPS, STEP, MILLION, META_PEAK, BW,
  VERSION, SOURCES, CHECKED, WORK, DEEPER, UTIL, UTIL_EXT, CARD, DCP_COLL, fmtInt, fmtGB, fmtPF, sec, ms, times, pct, f1, f2, us,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), l70 = s.l70, q32 = s.q32, ds = s.ds;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const f3 = (x) => x.toFixed(3);
const plural = (n) => (n === 1 ? '' : 's');
const at = (k) => `step ${STEP[k]}`;
const num = (x) => fmtInt(Math.round(x));
const gb = (x, d = 2) => fmtGB(x, d);
const COLS2 = [['item', 14, 'start'], ['value', 406, 'end']];
const ppRow = (r) => [`${r.M} × ${fmtInt(r.C)}`, ...r.idle.map((i) => pct(i.share, 1))];

const steps = [
  {
    short: 'The request', chapter: 'problem', title: `One request of ${fmtInt(s.T)} tokens`,
    body: [
      `<p>A user pastes a whole code base: ${fmtInt(s.T)} tokens in one request. We use ${l70.name}, whose own config allows that many, on H100 cards in ${NODE}-GPU nodes with vLLM ${VERSION}, as in lessons 5.38 to 5.40.</p>`,
      `<p>Two things go wrong. <b>Prefill</b> is the first pass: the model reads the whole prompt before the first word comes out, and the wait is called TTFT (time to first token). <b>Decode</b> is the loop after it: one token per step, and every step reads the <b>KV cache</b>, the keys and values the model kept for every earlier token (lesson 5.7).</p>`,
      `<p>The cache of this one request: ${EXPR.kvLlama}, times ${fmtInt(s.T)} tokens = ${gb(s.kv70)}. Plain tensor parallel (TP: every layer's matrices cut over the GPUs of one node, lesson 5.38) splits it over ${TP_NODE} GPUs, ${gb(s.kv70gpu)} each. Prefill is ${fmtPF(s.pf.lin)} of linear layers plus ${fmtPF(s.pf.attn)} of attention, so ${pct(s.pf.attnShare)} of the work is attention, which grows with the square of the length (${FORMULA.flops}).</p>`,
      `<p>At the H100's dense peak that is ${sec(s.floor1)} on ${NODE} GPUs, and ${sec(s.floor1low, 1)} if the cards reach ${pct(SHARE_LOW)} of peak (our own pick, inside the range of Meta's runs, ${at('nodes')}). Floors by our model: FLOPs divided by peak, nothing else counted. The question for this lesson: how do you split one very long request across GPUs in prefill and in decode, and when does each beat plain TP?</p>`,
    ],
    callout: { kind: 'insight', text: 'One long request makes two problems: a long wait before the first token, and a cache that leaves no room for others.' },
    changes: [['+', 'prefill: a long wait'], ['+', 'decode: a big cache']],
    metrics: chips('one request', `${sec(s.floor1)} prefill floor`, 'two problems to solve'),
    scene: () => tableCard(`One request, ${l70.name}`, COLS2, [
      ['tokens', fmtInt(s.T)],
      ['KV cache', gb(s.kv70)],
      [`per GPU, TP ${TP_NODE}`, gb(s.kv70gpu)],
      ['prefill work', fmtPF(s.pf.total)],
      [`floor, ${NODE} GPUs`, sec(s.floor1)],
    ], `${sec(s.floor1)} just to read it`, 4),
  },
  {
    short: 'Split tokens', chapter: 'concept', title: 'Prefill: give each GPU a slice of the tokens',
    body: [
      `<p><b>Context parallel</b> (CP) cuts the prompt's tokens into slices, one slice per GPU group. Most of a layer needs nothing from other slices: a token's feed-forward work is its own. Attention is the exception. A query token needs the keys and values (K and V) of every token before it, so K and V must reach the GPU that holds the queries.</p>`,
      `<p>Engines do it in two ways. <b>All-gather</b>: every GPU first collects all the K and V pieces (an all-gather gives each GPU everyone's piece; full lesson 4.3, coming), then attends with its own queries. Llama 3's paper did this in training: "${say('l3Gather')}". SGLang's prefill CP says "${say('sgpAllGather')}", and vLLM's docs call it "${say('vllmFull')}".</p>`,
      `<p><b>Ring</b>: pass K and V blocks round a ring of GPUs while computing. Ring attention: "${say('ringSend')}". Its condition for no extra cost: "${say('ringFree')}" A <b>block</b> here is the group of tokens whose K and V move together in one hop. The paper's rule for its size, with F the compute rate and B the link speed: "${say('ringC')}" F ÷ B is a number of FLOP per byte; the paper reads it as a count of tokens, and so do we (our reading). Ours: ${EXPR.ring} = ${fmtInt(s.ring.nvl.full)} FLOP per byte, read as ${fmtInt(s.ring.nvl.full)} tokens over NVLink. A network port is ${EXPR.nic} (full lesson 4.1, coming), which gives ${fmtInt(s.ring.nic.full)} tokens. ${l70.name} shares ${l70.kvHeads} KV heads among ${l70.heads} query heads, so its K and V are ${times(s.ring.ratio, 0)} smaller: ${fmtInt(s.ring.nvl.gqa)} and ${fmtInt(s.ring.nic.gqa)} tokens.</p>`,
      `<p>Our reading: these are rough sizes. The paper's byte count is loose (it counts K and V with no data type), and we round up to a whole token. vLLM's docs name the ring "${say('vllmRing')}"; and Meta's inference paper: "${say('cpRing')}".</p>`,
      `<p><b>Pass-Q</b> is the second of Meta's two variants. When few tokens are new and most are cached from earlier turns, sending the new tokens' queries costs less than sending the cached K and V. Meta's rule, written our way: ${raw(FORMULA.pass)}. For ${l70.name} the right side is ${pct(s.passQ.ours)}; with ${s.l405.name}'s ${s.passQ.metaHeads} query heads and ${s.passQ.metaKv} KV heads it is ${pct(s.passQ.meta, 1)}: "${say('cpTwelve')}" (pass-KV is then always chosen). For decoding: "${say('cpDecode')}" Their test: "${say('cpSwitch')}" This lesson's floors are for full prefill, which uses pass-KV.</p>`,
    ],
    callout: { kind: 'insight', text: 'Splitting tokens is easy; the hard part is getting every slice the K and V it needs.' },
    changes: [['+', 'prompt cut into token slices'], ['~', 'K and V must travel']],
    metrics: chips('attention layers', 'K and V move', 'ring or all-gather'),
    scene: () => tableCard('Block size that hides the ring (tokens)', [['link', 14, 'start'], ['all heads', 270, 'end'], [`${l70.kvHeads} KV heads`, 406, 'end']], [
      [`NVLink ${NVL_GBS} GB/s`, fmtInt(s.ring.nvl.full), fmtInt(s.ring.nvl.gqa)],
      [`one port ${NIC_GBS} GB/s`, fmtInt(s.ring.nic.full), fmtInt(s.ring.nic.gqa)],
    ], 'a ring needs big blocks'),
  },
  {
    short: 'Fair shares', chapter: 'concept', title: 'Causal attention needs a fair split',
    body: [
      `<p>A causal model lets each token look only backwards, so a late token has more to read than an early one. Cut the prompt into equal consecutive slices and the last GPU has far more attention work than the first. Our toy cost: block i of the cut costs i plus one half, in arbitrary units.</p>`,
      `<p>With ${s.bal[1].C} ranks (a <b>rank</b> is one GPU group of the CP group), contiguous slices give the busiest rank ${f1(s.bal[1].busy)} units and the idlest ${f1(s.bal[1].idle)}: ${times(s.bal[1].contX)} the mean. <b>Zigzag</b> cuts the prompt into twice as many blocks as ranks and pairs an early cheap block with a late dear one: ${FORMULA.zigzag}. With ${s.bal[1].C} ranks that is ${s.bal[1].blocks} blocks, and every rank gets ${f1(s.bal[1].zigUnits)} units: ${times(s.bal[1].zigX)}. With ${s.bal[2].C} ranks contiguous is ${times(s.bal[2].contX)}.</p>`,
      `<p>Four sources agree on the pairing. Llama 3: "${say('l3Two')}". SGLang: "${say('sgpZigzag')}" vLLM ${VERSION}'s layout comment: "${say('pcpmEight')}", with the first rank getting the first block and the last. Meta's paper: "${say('cpZig')}" (its chunks are numbered from zero, the first with the last).</p>`,
      `<p>One detail from vLLM's code: "${say('pcpmShort')}" Our reading: a prompt too short to cut into that many chunks is not worth splitting.</p>`,
    ],
    callout: { kind: 'tip', text: 'Pair an early block with a late block: every rank then does the same attention work.' },
    changes: [['+', 'zigzag block pairs']],
    metrics: chips('prompt layout', 'no extra traffic', `${times(s.bal[1].zigX)} imbalance`),
    scene: () => tableCard('Busiest rank over the mean (our toy cost)', [['ranks', 14, 'start'], ['contiguous', 270, 'end'], ['zigzag', 406, 'end']],
      s.bal.map((b) => [`CP ${b.C}`, times(b.contX), times(b.zigX)]), 'zigzag: all equal', 1),
  },
  {
    short: 'Against TP', chapter: 'concept', title: 'Why not plain TP across nodes?',
    body: [
      `<p>Plain TP (full lesson 4.5, coming) cuts every layer's matrices over the GPUs. After each attention block and each feed-forward block the GPUs add their partial results with an <b>all-reduce</b> (full lesson 4.2, coming). Inside a node that rides NVLink: "${say('dgxLink')}", about ${NVL_GBS} GB/s each way by our halving. Between nodes a DGX H100 has ${NODE} network cards ("${say('dgxCards')}"), one per GPU in our reading, each "${say('dgxNic')}", so ${EXPR.nic} (full lesson 4.1, coming).</p>`,
      `<p>Meta's table of one transformer block with ${fmtInt(s.T)} tokens, in message elements: TP's all-reduces add up to ${FORMULA.tpBlock}, ${gb(s.blk.tpBytes)} in BF16 for ${l70.name} (the factor in front counts the all-reduces per block); CP's send is ${FORMULA.cpBlock}, one tensor, ${gb(s.blk.cpBytes, 3)}. In the table's units that is ${times(s.blk.ratio, 0)} less: ${times(s.blk.headRatio, 0)} from the heads (${l70.heads} query heads over ${l70.kvHeads} KV heads) times the table's factor. K and V both travel, so the whole CP message is ${gb(s.blk.kvBytes, 3)}, ${times(s.blk.ratioKV, 0)} less than TP's. Meta's own text gives ${times(s.l405.heads / s.l405.kvHeadsMeta, 0)} for ${s.l405.name}, from its ${s.l405.heads} query heads over ${s.l405.kvHeadsMeta} KV heads: heads alone. The table and the text count differently, and we show both. Meta: K and V give "${say('cpSmall')}". Their table counts message sizes; the real per-GPU traffic of a ring differs by a factor we leave out.</p>`,
      `<p>The price: "${say('cpMemory')}" In ${l70.name}'s case each CP node holds all ${f1(s.node.weightGB)} GB, ${f1(s.node.gpuGB)} GB per GPU at TP ${TP_NODE}. Meta's layout: "${say('cpLayout')}"</p>`,
      `<p>vLLM's docs give the aim for prefill: "${say('vllmWhy')}".</p>`,
    ],
    callout: { kind: 'insight', text: 'CP sends far less than TP, at the price of a full copy of the weights on every node.' },
    changes: [['+', `${times(s.blk.ratio, 0)} smaller (table units)`], ['-', 'weights not shared across nodes']],
    metrics: chips('between nodes', `${f1(s.node.weightGB)} GB weights/node`, `${times(s.blk.ratio, 0)} in table units`),
    scene: () => barsCard(`One block, ${fmtInt(s.T)} tokens`, [
      { label: 'TP all-reduce', v: s.blk.tpBytes, text: gb(s.blk.tpBytes), color: COL.changed },
      { label: 'CP send/recv', v: s.blk.cpBytes, text: gb(s.blk.cpBytes, 3), color: COL.hit },
    ], `${times(s.blk.ratio, 0)} smaller, table units`),
  },
  {
    short: 'More nodes', chapter: 'concept', title: 'What more nodes buy: floors, then Meta\'s run',
    body: [
      `<p>Ideal CP: each of N nodes does one over N of the compute. For ${l70.name} at ${fmtInt(s.T)} tokens: ${s.cp.map((c) => `${c.nodes} node${plural(c.nodes)}, ${sec(c.s)} at peak and ${f1(c.low)} s at ${pct(SHARE_LOW)}`).join('; ')}. Floors by our model: no traffic counted, the ring assumed hidden (${at('tokens')}), weights replicated on every node.</p>`,
      `<p>Meta measured the real thing, on power-limited H100 cards ("${say('peak')}"), with ${s.l405.name} ("${say('cpFp8')}"): "${say('cpAbstract')}". The network did not matter much: "${say('cpRdma')}". Our reading: because CP sends little.</p>`,
      `<p>A rough check of our formula against their numbers (their run has FP8 weights and our floors use the BF16 peak, so it is loose). Their text: "${say('cpOneHost')}"; our floor for ${s.l405.name} at ${pct(SHARE_LOW)} of peak is ${f1(s.meta405.one)} s. On ${s.meta405.gpus} GPUs our peak floor is ${sec(s.meta405.full128)}; their ${s.meta405.took} s is ${pct(s.meta405.shareDense)} of the dense peak by our count, ${pct(s.meta405.shareMeta)} of their ${fmtInt(META_PEAK / 1e12)} TFLOPS. Their longer run: "${say('cpUtil')}", which is ${pct(s.meta405.m1.shareDense)} of the dense peak by our count (${pct(s.meta405.m1.shareMeta)} of ${fmtInt(META_PEAK / 1e12)}). So ${pct(SHARE_LOW)} is our own pick inside the range of Meta's points, not a figure they give.</p>`,
      `<p>One more caveat. The saved ${s.l405.name} config is an FP8 mirror with ${s.l405.kvHeads} KV heads; Meta's table of model settings says "${say('cpTable9')}". We used ${s.l405.kvHeads}. With ${s.l405.kvHeadsMeta} our ${s.meta405.gpus}-GPU floor is ${sec(s.meta405.full128kv8)} against ${sec(s.meta405.full128)} (our arithmetic), so the choice changes little here.</p>`,
    ],
    callout: { kind: 'warn', text: 'These are floors by our model, not speed-ups we measured. Meta\'s run is theirs, on their GPUs.' },
    changes: [['+', 'floor falls with node count'], ['~', 'Meta: near-linear, measured']],
    metrics: chips('prefill', `${s.cp[1].nodes} nodes: ${sec(s.cp[1].s)} floor`, `${s.cp[2].nodes} nodes: ${sec(s.cp[2].s)} floor`),
    scene: () => tableCard(`Prefill floor, ${l70.name} (our arithmetic)`, [['nodes', 14, 'start'], ['at peak', 270, 'end'], [`at ${pct(SHARE_LOW)}`, 406, 'end']],
      s.cp.map((c) => [String(c.nodes), sec(c.s), sec(c.low, 1)]), 'one over N, at best', 0),
  },
  {
    short: 'Chunked PP', chapter: 'concept', title: 'Prefill by pipeline: feed the prompt in chunks',
    body: [
      `<p><b>Pipeline parallel</b> (PP) puts different layers on different GPU groups, called stages (full lesson 4.7, coming; lesson 5.39). Only the values between layers cross from one stage to the next. SGLang: "${say('lmBoundary')}" A prompt fed in one piece would leave later stages idle while the first works: an idle gap called a <b>bubble</b>. So the prompt is cut into <b>chunks</b>: "${say('lmChunks')}"</p>`,
      `<p>With M chunks and P stages: ${raw(FORMULA.idle)} (SGLang gives this formula for its bubble ratio: "${say('lmBubble')}"). The blog's text says "${say('lmSize')}" and its tests use ${fmtInt(s.pp[0].C)} ("${say('lmDck')}"); we read 4K as ${fmtInt(s.pp[1].C)} and 1M as ${fmtInt(MILLION)}, the blog does not say. ${s.pp.map((r) => `${fmtInt(r.T)} tokens in chunks of ${fmtInt(r.C)}: ${r.M} chunks, idle ${r.idle.map((i) => `${pct(i.share, 1)} at ${i.P} stages`).join(', ')}`).join('. ')}.</p>`,
      `<p>More chunks mean less idle; more stages mean more. And the formula is a floor: chunks of the same size cost more later in the prompt, because attention reads a longer prefix: "${say('lmSkew')}". SGLang's fix, dynamic chunking, makes later chunks smaller so each takes the same time. Our arithmetic is the formula only, not their schedule.</p>`,
    ],
    callout: { kind: 'insight', text: 'A pipeline sends little, but idles at the start and the end; many chunks keep the idle share small.' },
    changes: [['+', 'prompt cut into chunks'], ['-', 'idle share at the edges']],
    metrics: chips('stage borders only', `${pct(s.pp[0].idle[1].share, 1)} idle at ${s.pp[0].idle[1].P} stages`, `${pct(s.pp[2].idle[1].share, 1)} with ${s.pp[2].M} chunks`),
    scene: () => tableCard('Idle share, chunks × size (formula only)', [['chunks × size', 14, 'start'], ...PPS.map((P, i) => [`PP ${P}`, [230, 318, 406][i], 'end'])],
      s.pp.map(ppRow), 'more chunks, less idle', 0),
  },
  {
    short: 'PP measured', chapter: 'concept', title: 'What SGLang measured, and where PP stops',
    body: [
      `<p>SGLang measured chunked PP; none of this is ours. Their testbed: "${say('lmBed')}" (H20 is not our GPU), and the model is Qwen3-235B-A22B in FP8, a mixture-of-experts model. ${say('lmTable')}: "${say('lmTtft')}". Their baseline: "${say('lmBase')}". The blog gives no prompt length beside that ${SGL.base} s. A section heading says "${say('lmMillion')}", but the ${SGL.best} s best case matches the table's ${SGL.lens[0]} row (${SGL.ttft[0]} s), so our reading is that these baselines are at ${SGL.lens[0]}, not 1M. We do not use them below.</p>`,
      `<p>Our arithmetic on their table: ${f2(SGL.ttft[3])} s against ${f2(SGL.ttft[0])} s is ${times(s.sgl.x, 1)} the time for ${times(s.sgl.tokX)} the tokens (a rough check: we take ${SGL.lens[0]} as ${fmtInt(s.T)} and 1M as ${fmtInt(MILLION)}, one reading of the labels; with 1M as ${fmtInt(s.sgl.binM)} the token ratio is ${times(s.sgl.binX, 0)}). That sits between linear (${times(s.sgl.tokX)}) and square (${times(s.sgl.sq, 1)}). We did not model their model's mix of linear and quadratic work, so we say no more than that.</p>`,
      `<p>Where PP stops. Same GPU count, two layouts: "${say('lmPp2')}". SGLang reports good scaling up to a point: "${say('lmScale')}". But "${say('lmNotRec')}". The reason is the formula: for a fixed prompt, idle share grows with the stage count. Their advice: "${say('lmIntra')}".</p>`,
    ],
    callout: { kind: 'tip', text: 'Use TP or CP inside a node and a few PP stages across nodes; do not pipeline everything.' },
    changes: [['~', 'measured on H20, not H100']],
    metrics: chips('across nodes', `${times(s.sgl.x, 1)} for ${times(s.sgl.tokX)} tokens`, 'where PP stops'),
    scene: () => barsCard('TTFT in seconds, SGLang on H20 (not ours)', SGL.lens.map((len, i) => ({ label: len, v: SGL.ttft[i], text: `${SGL.ttft[i]} s`, color: COL.mixed })), 'measured by SGLang', 280),
  },
  {
    short: 'Decode cache', chapter: 'concept', title: 'Decode: the cache is the problem',
    body: [
      `<p>In decode each step makes one token but reads the whole cache, and the cache decides how many requests fit. vLLM's docs: "${say('vllmWhyDecode')}". TP already splits the cache by KV head. ${q32.name} has ${q32.heads} query heads sharing ${q32.kvHeads} KV heads (GQA: grouped-query attention). It fits one H100, but its weights leave room for ${fmtInt(Math.round(s.cap32[0].tokens))} tokens at the fixed memory share of ${f2(UTIL)} of the card (${f2(s.cap32[0].poolGB)} GB), fewer than the ${fmtInt(s.q32limit)} its own config allows: at that share one request at its limit does not fit. vLLM ${VERSION} names two shares: "${say('gmu')}" And: "${say('gmuDefault')}". With the extensible cache and the share ${f1(UTIL_EXT)} the room is ${fmtInt(Math.round(s.q1ext.tokens))} tokens, and ${s.q1extFits ? 'one request at its limit does fit' : 'one request at its limit still does not fit'}. We keep ${f2(UTIL)} for the figures below, so read them as the fixed-share case; the other mode leaves more room per GPU. At TP ${s.cap32[1].tp} (fixed share) the room is ${fmtInt(Math.round(s.cap32[1].tokens))} tokens, ${times(s.tp2x, 1)} as much, because the weights shrink as well.</p>`,
      `<p>At TP ${TP_NODE}: ${fmtInt(Math.round(s.cap32[2].tokens))} tokens, one KV head per GPU, no copies. At TP ${TP_TWO} (two nodes): ${fmtInt(Math.round(s.cap32[3].tokens))}, only ${times(s.gain16)} as much for twice the GPUs. vLLM's blog: "${say('vdcpGqa')}" The docs say it this way: "${say('dcpdDup')}". Copies are ${FORMULA.copies}: here ${s.q16.copies}. The ideal split would hold ${fmtInt(Math.round(s.q16.ideal))} tokens. ${l70.name} does not fit one H100 (weights ${f1(s.node.weightGB)} GB) and shows the same two copies at TP ${TP_TWO}: ${fmtInt(Math.round(s.cap70[3].tokens))} tokens against an ideal ${fmtInt(Math.round(s.cap70[3].ideal))}. Our room is ${FORMULA.pool}. We take the card as ${gb(CARD, 0)} counted as ${fmtInt(CARD)} bytes: the NVIDIA page we saved gives no byte count, and vLLM reads the real size from the driver, so the real room can differ (we did not look the size up). No other reserve is taken off, so the figures are upper bounds for those reserves only.</p>`,
      `<p>MLA models (multi-head latent attention, like ${ds.name}) keep one small latent per token instead of K and V per head: ${EXPR.mla}, the same ${fmtInt(s.mlaTok)} as the TensorRT-LLM table's DeepSeek-R1 BF16 row; our formula gives it (${FORMULA.mlaKv}). There is no head to split, so: "${say('vdcpMla')}" One ${fmtInt(s.mla[1].T)}-token request is ${gb(s.mla[1].one)} on every GPU of a TP ${TP_NODE} node. We count the cache only. Our arithmetic from its config: the routed experts alone are ${gb(s.dsExpertBytes)} at one byte per weight (the config says FP8), more than the ${gb(s.nodeBytes, 0)} of one node of ${TP_NODE} H100 GPUs. So the ${ds.name} figures in this lesson are a cache-only toy, not a deployment.</p>`,
    ],
    callout: { kind: 'warn', text: 'Past one KV head per GPU, more TP stops shrinking the cache: it copies it.' },
    changes: [['-', 'room per GPU stops growing'], ['+', 'copies of each KV head']],
    metrics: chips('decode', `${times(s.gain16)} for twice GPUs`, `${s.q16.copies} copies to reuse`),
    scene: () => tableCard(`${q32.name}: KV room, share ${f2(UTIL)}`, [['TP', 14, 'start'], ['copies', 170, 'end'], ['tokens', 406, 'end']],
      s.cap32.map((c) => [String(c.tp), String(c.copies), fmtInt(Math.round(c.tokens))]), `TP ${TP_TWO}: ${s.q16.copies} copies`, 3),
  },
  {
    short: 'Decode CP', chapter: 'concept', title: 'Split the cache by position: decode CP',
    body: [
      `<p><b>Decode context parallel</b> (DCP) uses the copies. Instead of two GPUs holding the same head's cache for the same tokens, each holds different tokens. vLLM: "${say('dcpdNoGpu')}" SGLang's rule, for MLA models: "${say('sgdOwn')}" (${FORMULA.ownerRule}). vLLM: "${say('dcpdInterleave')}"; "${say('dcpdBlock')}".</p>`,
      `<p>One step: ${code('vdcpSteps')}. Gather the query (one token, cheap), let each rank attend to its own slice, then merge. A reduce-scatter adds the pieces from all GPUs and hands each GPU one part of the sum (Track 4 covers it; not built yet). The merge is exact: "${say('sgdMerge')}" The same rescaling is online softmax (lesson 5.10). The ring paper's version: attention over blocks "${say('ringOrder')}". vLLM: "${say('vdcpSoftmax')}".</p>`,
      `<p>Our toy: ${TOYCP.positions} positions over ${TOYCP.ranks} ranks, one query, ${TOYCP.dim} numbers per head, Park-Miller random numbers. The partial log-sum-exp values (a number that says how much softmax weight a slice holds) are ${s.toy.lses.map(f3).join(', ')}. Merging with them gave the one-GPU result (largest difference below one in a billion). A plain average of the partial results was off by up to ${f3(s.toy.naiveDiff)}. Run it below.</p>`,
      `<p>How far to split: the docs say "${say('dcpdRange')}" and the blog "${say('vdcpCap')}". For ${q32.name} that is ${s.capNode} at TP ${TP_NODE} (nothing to do) and ${s.dcpCap} at TP ${TP_TWO}: room ${fmtInt(Math.round(s.q16.tokens))} then ${fmtInt(Math.round(s.q16dcp.tokens))} tokens. For ${ds.name} at TP ${TP_NODE} the cache of ${fmtInt(s.mla[1].T)} tokens falls from ${gb(s.mla[1].per[0].bytes)} to ${gb(s.mla[1].per[3].bytes)} per GPU at DCP ${DCPS[3]}.</p>`,
    ],
    callout: { kind: 'insight', text: 'DCP gives each GPU different tokens where TP gave it the same ones; no GPU is added.' },
    changes: [['+', 'cache striped by position'], ['+', 'exact merge with log-sum-exp']],
    metrics: chips('decode attention', 'extra collectives', `${times(DCPS[3], 0)} less cache at DCP ${DCPS[3]}`),
    scene: () => tableCard(`${ds.name} cache per GPU in GB, TP ${TP_NODE}`, [['tokens', 14, 'start'], ...DCPS.map((d, i) => [`DCP ${d}`, [188, 262, 334, 406][i], 'end'])],
      s.mla.map((m) => [fmtInt(m.T), ...m.per.map((p) => (p.bytes / 1e9).toFixed(2))]), 'cache divided by DCP', 1),
  },
  {
    short: 'DCP cost', chapter: 'concept', title: 'What decode CP costs',
    body: [
      `<p>Plain TP already needs ${EXPR.tpSyncs} collectives per decode step for ${q32.name} (lesson 5.38). DCP adds some per attention layer. For a GQA model our reading of the vLLM blog is three per layer (${say('vdcpSteps')}), so ${EXPR.dcpSyncs} more, ${s.total32} in all. For MLA models SGLang lists three paths: "${say('sgdBackends')}", "${say('sgdA2a')}", "${say('sgdA2aq')}", and vLLM: "${say('pcfgA2a')}" In plain words (our reading): the first path is ${DCP_COLL[0].text}; the second, ${DCP_COLL[1].text}; the third, ${DCP_COLL[2].text}. An <b>all-gather</b> gives every GPU everyone's piece; a <b>reduce-scatter</b> adds the pieces from all GPUs and hands each GPU one part of the sum; an <b>all-to-all</b> has every GPU send a different piece to every other GPU (Track 4 covers them; not built yet). That is ${s.addedDs.map((c) => c.per).join(', ')} per layer, so ${s.addedDs.map((c) => c.added).join(', ')} more for ${ds.name}'s ${ds.layers} layers.</p>`,
      `<p>Each collective has a fixed start-up time. The only figure we hold is Epoch's: "${say('epoch30')}". It sits inside their model; we did not measure it, so we show ${LAT_ORDER.map((l) => us(l)).join(', ')}. For ${q32.name} the extra start-up time is ${s.be32.map((b) => `${ms(b.ms)} at ${us(b.lat)}`).join(', ')} per step. Epoch's figure is for an all-reduce with that protocol inside one DGX H100. We apply it to the other collectives and to two nodes as an assumption (our reading), so the ${us(LAT_US.slow)} row is the likelier cross-node case; none of it is measured.</p>`,
      `<p>What DCP saves is cache reading. At TP ${TP_TWO} a GPU reads ${fmtInt(s.q16.bpt)} bytes per token in flight, ${fmtInt(s.q16dcp.bpt)} with DCP ${s.dcpCap}: ${fmtInt(s.saved32)} saved per token. Our arithmetic: tokens in flight × bytes saved ÷ ${f2(BW / 1e12)} TB/s equals the extra start-up time at ${s.be32.map((b) => `${fmtInt(b.tokens)} tokens (${us(b.lat)})`).join(', ')}. Plain TP at TP ${TP_TWO} holds at most ${fmtInt(Math.round(s.q16.tokens))} tokens in flight, and DCP ${s.dcpCap} doubles that to ${fmtInt(Math.round(s.q16dcp.tokens))}. Against the room with DCP on, the break-even is ${pct(s.be32[0].poolDcp)}, ${pct(s.be32[1].poolDcp)} and ${pct(s.be32[2].poolDcp)} of it. So at ${us(LAT_US.slow)} (Epoch's figure with a slower assumption around it) speed pays only above about ${fmtInt(s.be32[2].tokens)} tokens in flight, which is ${pct(s.be32[2].pool)} of the plain-TP room: it fits only with DCP on. For ${ds.name} (a cache-only toy, ${at('cache')}) at TP ${TP_NODE} and DCP ${DCPS[3]} (${fmtInt(s.savedDs)} bytes saved per token) at ${us(LAT_US.epoch)} (Epoch's figure again) the break-even is ${s.beDsAt30.map((b) => `${fmtInt(b.tokens)} tokens with ${b.per} per layer`).join(', ')}. Cache reads and start-up time only: no overlap, no message sizes.</p>`,
      `<p>So DCP buys room first (more requests at once) and speed only with many long requests in flight. vLLM's own measurement (not ours): "${say('vdcpSetup')}". For plain TP they write: "${say('vdcpWall')}". For DCP: "${say('vdcpResult')}" That is ${times(s.blog.x, 1)} the tokens per second per GPU by our division, on a newer GPU, an MLA model and four-bit weights. It is a room effect, not a faster step: plain TP hit its wall at a concurrency of ${s.blog.wall} while DCP kept ${s.blog.concurrency} requests going. That is throughput from more room, a different kind of "faster" from the step times above.</p>`,
      `<p>A pointer, not taught here: NVIDIA's Helix uses a different split for attention and for the feed-forward layers of the same layer, because "${say('helixSplit')}" (K is the number of KV heads; KVP, KV parallelism, is the number of GPUs that share the cache by position). Its merge is one step: "${say('helixAll')}" And "${say('helixIndep')}". Their claim: "${say('helixClaim')}" (GB300 NVL72, not H100). Interactivity is, in our reading, how fast one user's tokens come back; the page does not define it. Mixture-of-experts layers: lesson 5.42.</p>`,
    ],
    callout: { kind: 'warn', text: 'DCP adds collectives to every step: it pays when the cache is big, not when few requests run.' },
    changes: [['+', 'collectives per attention layer'], ['~', 'room first, speed only at scale']],
    metrics: chips('every decode step', `${s.added32} more collectives`, `${times(s.blog.x, 1)} (vLLM, B200)`),
    scene: () => tableCard(`Break-even tokens in flight, ${q32.name}`, [['start-up', 14, 'start'], ['added per step', 250, 'end'], ['tokens', 406, 'end']], [
      ...s.be32.map((b) => [us(b.lat), ms(b.ms), fmtInt(b.tokens)]),
      ['room at TP ' + TP_TWO, '', fmtInt(Math.round(s.q16.tokens))],
      ['room with DCP', '', fmtInt(Math.round(s.q16dcp.tokens))],
    ], 'it buys room first', 3),
  },
  {
    short: 'In vLLM', chapter: 'concept', title: `What vLLM ${VERSION} ships, and what its docs say`,
    body: [
      `<p>We read the docs and the code files of vLLM ${VERSION} listed under sources, and ran none of it. <b>Decode CP</b>: the docs say "${say('dcpdRange')}" and the blog gives the same cap for GQA (${at('dcp')}). The code has two layers of checks. The parallel config's only test is ${code('pcfgCheck')}, an error unless TP divides evenly by DCP (${raw(CMD.dcpCode)} must hold). The model config adds more, but only for GQA and MQA models, under ${code('mdlMla')}: ${code('mdlTp')} is an error unless TP is above the KV head count; ${code('mdlMax')} is the cap, an error if DCP is above it; and ${code('mdlQ')} is an error unless the query heads per KV head divide evenly by DCP. An MLA model gets only the divisibility test. So for GQA models the code and the docs agree on the cap.</p>`,
      `<p><b>Prefill CP</b>: the docs say "${say('vllmDev')}" Yet the code has ${raw(CMD.pcpField)}: "${say('pcfgPcp')}", the zigzag layout of ${at('fair')}, and, in the config's words, ${code('pcfgOnly')}, so each rank keeps the whole cache. Our reading: the docs lag the code, and prefill CP in vLLM saves compute time, not cache room, unless DCP is added. We did not run it, so we do not know how well it works.</p>`,
      `<p>Prefill CP adds GPUs: the world size is ${code('pcfgWorld')}. DCP does not: "${say('pcfgReuse')}" SGLang carves CP out of the TP group instead: "${say('sgpSub')}" with ${raw(CMD.sglangCp)}, and "${say('sgpIndep')}"</p>`,
      `<p>Not done: a run of prefill CP or DCP on two H100 nodes, or on one node with a GQA model past TP ${TP_NODE}. That needs rented GPUs and we did not rent any.</p>`,
    ],
    callout: { kind: 'tip', text: 'Where docs and code differ, say which one you read, and test before you promise.' },
    changes: [['~', 'docs lag the code for prefill CP']],
    metrics: chips('vLLM and SGLang', 'not run by us', 'docs and code differ'),
    scene: () => textCard('Two engines, one idea', [
      'vLLM: prefill CP adds ranks to the world',
      'vLLM: DCP reuses the TP ranks',
      'SGLang: CP is carved from the TP group',
      'docs and code differ: we say which we read',
    ], 'docs and code differ'),
  },
  {
    short: 'Which one', chapter: 'result', title: 'When each one beats plain TP',
    body: [
      `<p><b>Prefill CP</b> beats TP across nodes when the wait for the first token is the problem: its messages are ${times(s.blk.ratio, 0)} smaller in Meta's table units for ${l70.name}, ${times(s.blk.ratioKV, 0)} counting K and V both (${at('against')}). The ring variant can hide the transfer behind attention for big enough blocks: "${say('cpRingOverlap')}". The all-gather variant, which Llama 3 used and vLLM's docs list first, pays it on the critical path: "${say('l3Exposed')}". The price: every node holds the whole model. <b>Chunked PP</b> beats TP across nodes too: it sends only at stage borders, at the price of an idle share that grows with the stages (${at('chunked')}), so keep TP or CP inside a node.</p>`,
      `<p><b>Decode CP</b> has something to do only when TP has passed the KV heads (copies are ${FORMULA.copies}), or for any MLA model, where every GPU holds the whole cache. It always saves cache room. It speeds a step up only past the break-even of ${at('cost')} (our arithmetic), because its price is one to three collectives per attention layer on every step: it buys room first (steps ${STEP.cache} to ${STEP.cost}). Otherwise plain TP is enough: ${q32.name} at TP ${TP_NODE} has one KV head per GPU and copies nothing.</p>`,
      `<p>What we did not do: no CP, DCP or chunked-PP run of our own; every speed here is a floor by our model or somebody else's measurement, named with its GPU. Checked ${CHECKED} against vLLM ${VERSION}.</p>`,
      `<p>Next: lesson 5.41 splits prefill and decode onto different GPUs.</p>`,
    ],
    callout: { kind: 'tip', text: 'Long wait across nodes: CP or chunked PP. Cache copied by TP: DCP. Neither: plain TP.' },
    changes: [['+', 'match the split to the problem']],
    metrics: chips('all', 'weights, idle, syncs', 'one split per problem'),
    scene: () => tableCard('Which split, for which problem', [['problem', 14, 'start'], ['split', 406, 'end']], [
      ['long wait, many nodes', 'CP or chunked PP'],
      ['cache copied by TP', 'decode CP'],
      ['heads cover one node', 'plain TP'],
    ], 'match split to problem'),
  },
];

export const lesson = {
  id: 'longctx', number: '5.40a', track: 'Track 5: Inference engineering', section: 'G. More than one GPU',
  title: 'Long-context parallelism: prefill CP, decode CP, chunked PP',
  summary: `How to split one very long request across GPUs: tokens in prefill, layers in chunks, the cache by position in decode, and when each beats plain tensor parallel. vLLM ${VERSION}, floors and other people's measurements.`,
  minutes: 20, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '5.41 Splitting prefill and decode', nextHref: '#/5.41/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Prefill CP: ring or all-gather, and zigzag', step: 2 },
    { text: 'Why CP and chunked PP beat TP across nodes', step: 4 },
    { text: 'When TP copies the cache', step: 8 },
    { text: 'What decode CP costs and when it pays', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./longctx.py', import.meta.url), 'One very long request on Llama-3.1-70B: the cache, the prefill floor on one to four nodes, the block messages, zigzag balance, chunked-pipeline idle, the cache room with and without decode CP, the break-even for the extra collectives, and a toy of decode CP with its merge. Change the latency or the context and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/longctx/math.js'),
  },
};
