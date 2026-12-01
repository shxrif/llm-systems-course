// Lesson 5.42: serving MoE. Every fact comes from ./math.js; no number is typed here
// (tests/check-moeserve.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, NODE, BAL, NCCL, DOCS, IB, SG, DS_TP, BIG_PER_EXPERT, DS_DP, CTX, NVL, G, CARD, UTIL,
  VERSION, SOURCES, CHECKED, WORK, DEEPER, fmtInt, fmtMs, us, times, pct, gb, fmtMB, fmtKB, f1, f2, params, tok,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const ep = (n) => `EP${n}`;
const lay = (r) => `TP${r.tp} × DP${r.dp}`;
const bwGB = G.bandwidthTBs;
const last = (a) => a[a.length - 1];
const t30 = s.touch30, tds = s.touchDs, n32 = s.n32, dsb = s.dsb, ibs = s.ibs, best = s.best, tp8 = last(s.lay);
const bw = (x) => fmtMs(x, 3);

const steps = [
  {
    short: 'The question', chapter: 'problem', title: `${s.m235.name} stores ${gb(s.q235.weightBytes / 1e9, 0)}, a token uses ${gb(s.used235GB, 0)}`,
    body: [
      `<p>A <b>mixture-of-experts</b> (MoE) model swaps each layer's one big feed-forward block for many small ones, called <b>experts</b>. A small router picks the best few for every token (full lesson 2.15, coming). ${s.m235.name} has ${s.m235.layers} layers with ${s.m235.experts} experts each and sends every token to ${s.m235.k} of them. From the shapes in its config file we count ${params(s.q235.total)} parameters stored and ${params(s.q235.active)} used by one token (${pct(s.q235.share)}), our arithmetic; the first number equals the Hugging Face count to the unit. In BF16 (two bytes a weight) that is ${gb(s.q235.weightBytes / 1e9)} stored and ${gb(s.used235GB)} used.</p>`,
      `<p>We follow vLLM ${VERSION} on H100s (${gb(CARD / 1e9, 0)} cards, ${bwGB} TB/s) and chats of ${CTX} tokens, as in lessons 5.38 to 5.40. Two more models come in: ${s.m30.name}, small enough for one card (${gb(s.q30.weightBytes / 1e9)}), and ${s.mds.name} (${params(s.ds.total, 0)}, FP8), which DeepSeek serves on many nodes. DeepSeek's own report says: "${say('v3Params')}"</p>`,
      `<p>The question this lesson answers: how do expert parallelism and all-to-all behave in decode? What a decode step reads and moves is our answer. Every time here is a floor by our model, every size an upper bound, and nothing ran on a GPU. What experts and collectives are in general belongs to Track 4 (full lessons 4.3 and 4.8, coming); this lesson covers what is special in decode.</p>`,
    ],
    callout: { kind: 'insight', text: 'A mixture-of-experts model stores far more than one token uses. Decode must still hold all of it.' },
    changes: [['+', 'many experts, few used per token']], metrics: chips('every MoE layer', `${gb(s.q235.weightBytes / 1e9, 0)} to hold`, `${pct(s.q235.share, 0)} used per token`),
    scene: () => barsCard(`${s.m235.name}, GB in BF16`, [
      { label: 'stored', v: s.q235.weightBytes / 1e9, text: gb(s.q235.weightBytes / 1e9, 0), color: COL.changed },
      { label: 'one token', v: s.used235GB, text: gb(s.used235GB, 0), color: COL.hit },
      { label: 'one H100', v: CARD / 1e9, text: gb(CARD / 1e9, 0), color: COL.own },
    ], 'stored far above used'),
  },
  {
    short: 'Experts live', chapter: 'concept', title: 'Expert parallel: whole experts on each GPU',
    body: [
      `<p><b>Expert parallelism</b> (EP) puts different experts on different GPUs: each GPU holds a share of every layer's experts, whole. The EP size is how many GPUs share them. One <b>expert slot</b> in this lesson is one expert's weights across all the MoE layers, what a GPU holds when it holds one expert of each layer. For ${s.m235.name} a slot is ${gb(s.slot235, 2)} in BF16; for ${s.m30.name} ${gb(s.slot30, 2)}; for ${s.mds.name} in FP8 ${gb(s.slotDs, 2)} (our arithmetic from the configs).</p>`,
      `<p>On one node of ${NODE} cards, ${ep(NODE)} gives each GPU ${s.ep235[2].per} experts of every layer, ${gb(s.ep235[2].gb)} of experts. With ${ep(s.ep235[1].ep)} each card would need ${gb(s.ep235[1].gb)}, more than it has. So on H100s ${ep(NODE)} is the smallest split of these that fits, and only just: attention and the cache must share what is left. This is the memory case for EP; the speed case comes next.</p>`,
      `<p>Tokens do not stay where they started: each one must visit its experts on other GPUs and come back. Those two trips are <b>dispatch</b> (token to expert) and <b>combine</b> (result back), done by an <b>all-to-all</b>: every GPU sends a different piece to every other GPU (full lessons 4.3 and 4.8, coming).</p>`,
    ],
    callout: { kind: 'tip', text: 'Count the experts a GPU holds, then count what is left of its memory for the cache.' },
    changes: [['+', `${s.ep235[2].per} experts per GPU at ${ep(NODE)}`]], metrics: chips('GPU memory', `${gb(s.ep235[2].gb)} of experts`, `${s.ep235[2].per} per layer`),
    scene: () => tableCard(`${s.m235.name}, experts per GPU`, [['EP size', 14, 'start'], ['experts', 210, 'end'], ['GB per GPU', 406, 'end']],
      s.ep235.map((r) => [ep(r.ep), String(r.per), gb(r.gb)]), `${ep(NODE)} is the first that fits`, 2),
  },
  {
    short: 'Layout', chapter: 'concept', title: 'Attention and experts are laid out separately',
    body: [
      `<p>Experts are only part of the model. The attention layers, the embedding table and the output layer have no experts, and each is laid out on its own. vLLM's docs give the rule for how the pieces fit: "${say('vepSize')}". The experts spread over all ${NODE} GPUs whatever the split; attention takes either of two shapes. <b>Tensor parallel</b> (TP) cuts each attention layer across GPUs (lesson 5.38). <b>Data parallel</b> (DP) runs whole copies of attention, each on its own requests. The docs' example: "${say('vepAttn')}"</p>`,
      `<p>Our table for ${s.m235.name} on ${NODE} H100s at vLLM's ${UTIL} memory share, experts ${ep(NODE)} in every row, attention, embedding and output layer cut by TP (our model of lesson 5.38). Pure data-parallel attention, ${lay(s.lay[0])}, copies the ${gb(s.lay[0].fixedGB)} of attention and embeddings onto every card and leaves ${gb(s.lay[0].poolGB)} for the cache: about ${fmtInt(s.lay[0].req)} chats of ${CTX}. ${lay(best)} leaves ${gb(best.poolGB)} per card, ${fmtInt(best.req)} chats in all. At ${lay(tp8)} the model's ${s.m235.kvHeads} KV heads are stored ${tp8.copies} times each, so the cache falls to ${fmtInt(tp8.req)} chats. Upper bounds: activations, graphs and all-to-all buffers are not subtracted.</p>`,
      `<p>One node is also a case where EP is not the winner. Baseten, serving gpt-oss (a MoE model) on ${NODE} B200 cards: "${say('baseten')}" That is one sentence in a vendor post, with no numbers, so take it as a reason to test, not as a rule.</p>`,
    ],
    callout: { kind: 'insight', text: 'Experts spread over every GPU; attention can stay whole on each. The mix decides how much cache fits.' },
    changes: [['~', 'cache room depends on the attention split']], metrics: chips('GPU memory', `${gb(best.poolGB)} left at best`, `${fmtInt(best.req)} chats at best`),
    scene: () => tableCard(`${s.m235.name} on ${NODE} H100s`, [['layout', 14, 'start'], ['weights', 190, 'end'], ['cache', 300, 'end'], ['chats', 406, 'end']],
      s.lay.map((r) => [lay(r), gb(r.weightGB), gb(r.poolGB), fmtInt(r.req)]), `${lay(best)} leaves most room`, s.lay.indexOf(best)),
  },
  {
    short: 'What a step reads', chapter: 'concept', title: 'A batch touches nearly every expert',
    body: [
      `<p>One chat in a decode step needs only its ${s.m30.k} experts per layer. A batch needs the union. If tokens pick experts at random (our assumption: uniform routing; real routing is skewed, so fewer experts are touched but some ranks get busier, see the uneven-load step below), the share of experts in a layer that at least one token picks is ${raw(FORMULA.touched)}, with k experts per token, E experts and N tokens in the step (our arithmetic). For ${s.m30.name} (k = ${s.m30.k}, E = ${s.m30.experts}): ${t30.map((r) => `${tok(r.N)}: ${pct(r.f, 0)}`).join(', ')}. For ${s.mds.name} (k = ${s.mds.k}, E = ${s.mds.experts}) the same counts give ${tds.map((r) => pct(r.f, 0)).join(', ')}.</p>`,
      `<p>A decode step is memory-bound: it takes the time to read the weights it needs. So the weight read of a MoE step is not "${s.m30.k} experts' worth". It climbs toward all the experts within a few dozen tokens, and EP helps by splitting that read: each GPU reads only its own slice. DeepSeek's overview says that with only ${s.mds.k} of ${s.mds.experts} experts active per layer, the sparsity "${say('d6Sparse')}" And: "${say('d6Essential')}" Their report on decode: "${say('v3Batch')}"</p>`,
      `<p>Average tokens per expert is ${raw(FORMULA.perExpert)}. For ${s.mds.name}, ${BIG_PER_EXPERT} per expert means ${fmtInt(s.bigN)} tokens across the whole group; spread over the report's ${DS_DP} data-parallel ranks that is ${s.bigPerRank.toFixed(0)} per rank (our arithmetic).</p>`,
    ],
    callout: { kind: 'insight', text: 'Decode on a MoE model reads almost every expert once the batch is a few dozen tokens.' },
    changes: [['+', `${t30[2].N} tokens touch ${pct(t30[2].f, 0)} of ${s.m30.name}'s experts`]], metrics: chips('weight read', `${pct(t30[0].f, 0)} → ${pct(t30[3].f, 0)}`, 'tends to all experts'),
    scene: () => tableCard('Share of experts a step touches', [['tokens', 14, 'start'], [s.m30.name, 190, 'end'], [s.mds.name, 316, 'end'], ['DS per expert', 406, 'end']],
      t30.map((r, i) => [String(r.N), pct(r.f, 0), pct(tds[i].f, 0), f2(tds[i].per)]), 'a batch reads them all', 2),
  },
  {
    short: 'What a step moves', chapter: 'concept', title: 'What each token sends: dispatch and combine',
    body: [
      `<p>Bytes per token per layer: ${raw(FORMULA.bytes)}. In dispatch the token's hidden vector (its working numbers, ${s.m30.hidden} of them in ${s.m30.name}) goes to each of its ${s.m30.k} experts; in combine each expert's result comes back. For ${s.m30.name} in BF16, counting every copy as a trip and none staying local: ${raw(EXPR.q30Bytes)} = ${fmtInt(s.bytes[0].perLayer)} bytes. DeepSeek sends dispatch in FP8 (one byte a value), combine in BF16 (their overview: "${say('d6Bf16')}"), which gives ${fmtInt(s.bytes[2].perLayer)} bytes; FP8 scale factors are not counted.</p>`,
      `<p>Over all the MoE layers that is ${fmtMB(s.bytes[0].perStep)} per token per step for ${s.m30.name}, ${fmtMB(s.bytes[1].perStep)} for ${s.m235.name} and ${fmtMB(s.bytes[2].perStep)} for ${s.mds.name}. The same token adds only ${fmtInt(s.bytes[0].kvTok)}, ${fmtInt(s.bytes[1].kvTok)} and ${fmtInt(s.bytes[2].kvTok)} bytes to the cache (DeepSeek's latent cache is small; we count it in BF16). The all-to-all moves ${s.bytes.map((b) => times(b.ratio, 0)).join(', ')} that much. Upper bounds.</p>`,
      `<p>Data is not everything. Each MoE layer holds two collectives, so a step holds ${s.calls30} for ${s.m30.name} (${raw(EXPR.calls30)}), each with a fixed delay of its own. We come back to that below.</p>`,
    ],
    callout: { kind: 'tip', text: 'Count bytes per token per layer first. Then multiply by layers and by tokens in the step.' },
    changes: [['+', `${fmtMB(s.bytes[1].perStep)} per token for ${s.m235.name}`]], metrics: chips('between GPUs', `${fmtKB(s.bytes[0].perLayer)} per layer`, `${times(s.bytes[0].ratio, 0)} the cache growth`),
    scene: () => tableCard('All-to-all bytes per token', [['model', 14, 'start'], ['per layer', 210, 'end'], ['per step', 316, 'end'], ['× cache', 406, 'end']],
      s.bytes.map((b) => [b.m.name, fmtInt(b.perLayer), fmtMB(b.perStep), times(b.ratio, 0)]), 'far more than the cache', 2),
  },
  {
    short: 'All-gather or all-to-all', chapter: 'concept', title: 'Past top-k ranks, sending only what is needed wins',
    body: [
      `<p>There is a simpler way to get tokens to experts: an <b>all-gather</b>, where every GPU sends its tokens to every other (full lesson 4.3, coming), and each GPU then runs only its own experts. Per token per layer it sends one hidden vector to every GPU in the group, so its cost grows with the EP size. A true all-to-all sends a token only to the ranks that hold one of its experts. TensorRT-LLM's blog puts it so: "${say('trtLess')}"</p>`,
      `<p>With uniform routing the number of different ranks one token reaches is exact (our arithmetic): for ${s.m30.name}, ${s.ag.map((a) => `${ep(a.ep)} ${f2(a.dis)}`).join(', ')}. Sending each token once per rank, not once per expert, is what saves bytes. Against that, all-gather needs ${s.ag.map((a) => a.ag).join(', ')} copies. At small EP the two are close. That is why, in our reading, vLLM's default backend ${raw(CMD.backendDefault)} is the simple one; its docs table says "${say('vepDefault')}"</p>`,
      `<p>At wide EP the gap is large, which is why, in our reading, DeepSeek and SGLang use all-to-all kernels. The mechanics belong to lesson 4.8 (full lesson, coming); the question for decode is what each choice costs a small batch, next.</p>`,
    ],
    callout: { kind: 'insight', text: 'All-gather cost grows with the EP size; all-to-all cost stops near top-k ranks per token.' },
    changes: [['~', 'copies per token, not bytes alone']], metrics: chips('between GPUs', `${f2(s.ag[2].dis)} vs ${s.ag[2].ag} copies`, `at ${ep(s.ag[2].ep)}`),
    scene: () => tableCard(`${s.m30.name}: copies of a token's vector`, [['EP size', 14, 'start'], ['all-gather', 220, 'end'], ['all-to-all', 406, 'end']],
      s.ag.map((a) => [ep(a.ep), String(a.ag), f2(a.dis)]), 'send only what is needed', 2),
  },
  {
    short: 'One node', chapter: 'concept', title: 'On one node the delay costs more than the bytes',
    body: [
      `<p>Our floor for one decode step of ${s.m30.name} on one node: ${ep(NODE)} for the experts, data-parallel attention on all ${NODE} GPUs (${lay(s.lay[0])}). Each GPU reads its attention, embedding and output weights (${gb(s.fixed30GB, 2)}) plus the experts it holds that the step touches (${gb(s.exp30GB, 2)} if all). Then it sends its tokens' bytes over NVLink, counting one copy per other rank a token reaches (the same token on its own GPU uses no link, so this is less than the every-copy count of the bytes step), at ${NVL.perDirGBs} GB/s each way (lesson 5.38's halving of NVIDIA's total; the DGX guide says "${say('dgxSwitch')}"). Our floor counts every stored weight, embedding table included, as lesson 5.12 does.</p>`,
      `<p>At ${s.nodes[1].b} tokens per rank: weights ${fmtMs(s.nodes[1].readS)}, all-to-all bandwidth ${bw(s.nodes[1].a2aS)}, ${pct(s.nodes[1].share)} of the read. At ${s.nodes[2].b} tokens: ${bw(s.nodes[2].a2aS)}. At ${s.nodes[3].b}: ${fmtMs(s.nodes[3].a2aS)} (${pct(s.nodes[3].share, 0)}). The two cross near ${fmtInt(s.crossTok)} tokens per rank (our arithmetic). Below that, bytes are the smaller cost.</p>`,
      `<p>What is not small is the delay. A step holds ${s.calls30} collectives, and each has a fixed start-up cost. The only figure we saved is Epoch AI's, for an all-reduce inside their model: "${say('epochLat')}". We borrow it for the all-to-all, which is an assumption, and show ${s.lat.map((l) => us(l.us)).join(', ')}: ${s.lat.map((l) => fmtMs(l.s)).join(', ')} per step, against a ${fmtMs(n32.readS)} weight read. Floors by our model, delay assumed, no overlap.</p>`,
    ],
    callout: { kind: 'warn', text: 'The delay is assumed from an all-reduce figure. Measure your all-to-all before you trust a total.' },
    changes: [['~', 'delay, not bandwidth, is the cost']], metrics: chips('one node, per step', `${fmtMs(s.lat[1].s)} of delay`, `${fmtMs(n32.readS)} weight read`),
    scene: () => barsCard(`${s.m30.name}, ${n32.b} tokens per rank`, [
      { label: 'weights', v: n32.readS * 1000, text: fmtMs(n32.readS), color: COL.own },
      { label: 'bandwidth', v: n32.a2aS * 1000, text: bw(n32.a2aS), color: COL.hit },
      ...s.lat.map((l) => ({ label: `delay ${us(l.us)}`, v: l.s * 1000, text: fmtMs(l.s), color: COL.changed })),
    ], 'delay is the cost'),
  },
  {
    short: 'DeepSeek units', chapter: 'concept', title: 'DeepSeek-V3: wide EP leaves attention the bigger part',
    body: [
      `<p>DeepSeek's report gives two units. Prefill: "${say('v3PrefillLayout')}" and "${say('v3PrefillEp')}", with "${say('v3Redundant')}" (${EXPR.slots}: our arithmetic, the same count vLLM's glossary uses). Decode: "${say('v3Unit')}" "${say('v3Layout')}" "${say('v3One')}" "${say('v3Shared')}" Their overview, for the day it measured, says otherwise: "${say('d6Decode')}" Both are DeepSeek's own words. We do not average them: the report names a minimum unit, the overview describes what ran on ${EXPR.d6Date}.</p>`,
      `<p>Our arithmetic for what a decode GPU holds (FP8, one byte a weight, cut ${DS_TP} ways by TP as in the report; norms and scales left out): attention ${gb(dsb.attnGB, 2)}, dense layers ${gb(dsb.denseGB, 2)}, embedding and output ${gb(dsb.embGB, 2)}, together ${gb(dsb.fixedGB, 2)}. Its one expert slot is ${gb(dsb.slotGB, 2)}. The report says: "${say('v3Attn')}" Our weights-only count agrees in direction; cache reads would add to attention's side, and the shared expert would add to the expert side. Neither is counted.</p>`,
      `<p>It depends on how wide EP is. At ${ep(s.dsRows[0].ep)} a GPU would hold ${gb(s.dsRows[0].gb)} of experts, far above the fixed ${gb(dsb.fixedGB, 2)} (more than one card holds, so this is a comparison, not a layout). For ${s.m30.name} at ${ep(NODE)} the fixed part is ${gb(s.fixed30GB, 2)} against ${gb(s.exp30GB, 2)} of experts. Only at ${ep(last(s.dsRows).ep)}, with one expert a GPU, does attention win.</p>`,
    ],
    callout: { kind: 'insight', text: 'Spread experts thin and the attention weights become the larger read in decode.' },
    changes: [['~', 'attention matters more as EP widens']], metrics: chips('one decode GPU', `${gb(dsb.fixedGB, 2)} vs ${gb(dsb.slotGB, 2)}`, 'attention wins'),
    scene: () => tableCard(`${s.mds.name} experts per GPU, FP8`, [['EP size', 14, 'start'], ['redundant', 160, 'end'], ['experts', 280, 'end'], ['GB', 406, 'end']],
      s.dsRows.map((r) => [ep(r.ep), String(r.red), String(r.per), gb(r.gb, 2)]), `fixed part ${gb(dsb.fixedGB, 2)}`, s.dsRows.length - 1),
  },
  {
    short: 'Many nodes', chapter: 'concept', title: 'Across nodes: the wire, and hiding it',
    body: [
      `<p>DeepSeek's cluster: "${say('v3Links')}" So its all-to-all is limited: "${say('v3Nodes')}" Decode uses direct transfers: "${say('v3P2p')}" Our arithmetic for bytes that cross InfiniBand per token per layer: ${raw(FORMULA.ib)}, that is ${raw(EXPR.dsIb)} = ${fmtInt(ibs.perLayer)} bytes (one byte for FP8 dispatch, two for BF16 combine), ${fmtMB(ibs.perStep)} per token per step.</p>`,
      `<p>How many tokens does a GPU handle per step? The overview says "${say('d6Node')}" per node, and "${say('d6Speed')}". That is ${fmtInt(ibs.gpuTokS)} tokens per GPU per second, and with a step of ${f1(ibs.stepMs[0])} to ${f1(ibs.stepMs[1])} ms (one over the speed), about ${f1(ibs.b[0])} to ${f1(ibs.b[1])} tokens per GPU per step (our reading: each GPU serving its own requests; the report's TP${DS_TP} and sequence parallel make the real split differ). At our assumed ${IB.gbs} GB/s per GPU (our reading of the report's figure) that is ${f1(ibs.ibAtB[0])} to ${f1(ibs.ibAtB[1])} ms on the wire, ${pct(s.ibShare[0], 0)} of a step. SGLang's measured dispatch alone: "${say('sgDispatch')}", times ${s.ds.moeLayers} layers = ${f1(ibs.sgStepMs)} ms.</p>`,
      `<p>That is why they overlap: split the batch in two, and while one half computes the other communicates. Report: "${say('v3Overlap')}" Overview: "${say('d6Overlap')}". vLLM has it as ${raw(CMD.dbo)}: "${say('vepDbo')}" Mechanics: lesson 4.8a (full lesson, coming). Others measured the wide setup: SGLang on ${SG.nodes} nodes (EP${SG.ep}), "${say('sgDecode')}", "${say('sgSpeedup')}", with the load statistics "${say('sgStats')}" and each phase run "${say('sgUnlimited')}". vLLM's blog: "${say('vbThroughput')}" Those are the authors' numbers on their setups; none is ours.</p>`,
    ],
    callout: { kind: 'insight', text: 'Across nodes the wire sets a floor of its own, and the answer is overlap, not a faster wire alone.' },
    changes: [['+', 'two micro-batches hide the wire']], metrics: chips('InfiniBand', `${f1(ibs.ibAtB[0])} to ${f1(ibs.ibAtB[1])} ms`, `${pct(s.ibShare[0], 0)} of a step`),
    scene: () => barsCard(`${s.mds.name} decode, per step`, [
      { label: 'step', v: ibs.stepMs[0], text: `${f1(ibs.stepMs[0])} ms`, color: COL.own },
      { label: 'wire floor', v: ibs.ibAtB[0], text: `${f1(ibs.ibAtB[0])} ms`, color: COL.mixed },
      { label: 'SGLang sends', v: ibs.sgStepMs, text: `${f1(ibs.sgStepMs)} ms`, color: COL.hit },
    ], `${pct(s.ibShare[0], 0)} of a step on the wire`),
  },
  {
    short: 'Surprises', chapter: 'concept', title: 'Idle ranks still run, and wide groups need batches',
    body: [
      `<p>With data-parallel attention next to EP, the ranks are tied together. vLLM's docs: "${say('vdpLock')}" The engine keeps them in step: "${say('vdpDummy')}" So a GPU with no chat still spins. Whether any mode relaxes this in ${VERSION}, we did not find out.</p>`,
      `<p>The NCCL EP paper ran vLLM 0.10 with ${s.m30.name}, "${say('ncclSetup')}" and "${say('ncclDp')}" DeepEP's column of its Table VII, output tokens/s and mean inter-token delay: ${s.nccl.map((r) => `${r.gpus} GPUs ${f1(r.thr)} and ${f1(r.itl)} ms`).join('; ')}. More GPUs, fewer tokens, longer delay. With ${NCCL.conc} chats, each rank holds ${s.nccl.map((r) => r.perRank).join(', ')} per step; per GPU the rate falls from ${f1(s.nccl[0].perGpu)} to ${f1(s.nccl[2].perGpu)} tokens/s (our arithmetic). Our reading: a wide group needs a batch to match.</p>`,
      `<p>Mixing prefill into that group hurts. vLLM's blog: "${say('vbMixed')}" and its docs: the DeepEP kernels "${say('vepMixed')}" SGLang explains why: normal dispatch "${say('sgNormal')}", while low-latency dispatch "${say('sgLow')}" And "${say('sgPd')}" So, in our reading, decode pools run the low-latency kernel on their own, which is why wide EP pairs with the prefill and decode split (lesson 5.41).</p>`,
    ],
    callout: { kind: 'warn', text: 'Keep every data-parallel rank fed, and keep prefill out of the decode group.' },
    changes: [['+', 'idle ranks still run empty passes'], ['~', 'more GPUs can mean less per GPU']], metrics: chips('every layer', 'empty passes', `${f1(s.nccl[2].perGpu)} tokens/s per GPU`),
    scene: () => tableCard('DeepEP, vLLM 0.10, Qwen3-30B-A3B', [['GPUs', 14, 'start'], ['tokens/s', 150, 'end'], ['delay ms', 280, 'end'], ['per rank', 406, 'end']],
      s.nccl.map((r) => [String(r.gpus), String(r.thr), String(r.itl), String(r.perRank)]), 'wide needs a batch', 2),
  },
  {
    short: 'Uneven load', chapter: 'concept', title: 'Even random routing is uneven in a small batch',
    body: [
      `<p>A MoE layer ends when its busiest rank ends. <b>Balancedness</b> is how even the ranks' loads are: ${raw(FORMULA.balance)}, the ratio vLLM logs ("${say('vepBalance')}") and SGLang plots ("${say('sgBalance')}"); we apply it to ranks. A value of one is perfect. A value of ${f2(s.bal[1].b)} means the busiest rank has ${times(s.bal[1].slow, 1)} the average, and the layer takes that much longer.</p>`,
      `<p>Our toy: ${BAL.E} experts, ${BAL.k} per token, tokens routed uniformly at random with Park-Miller numbers (the same in the Python cell), ${BAL.trials} trials. ${s.bal.map((c) => `${c.R} ranks, ${fmtInt(c.N)} tokens: ${f2(c.b)}`).join('; ')}. No skew at all, only noise, and a small decode batch on many ranks is already uneven. Real data adds skew on top.</p>`,
      `<p>TensorRT-LLM saw it on ${EXPR.trt}: "${say('trtStable')}" but also "${say('trtDiffer')}" DeepSeek's own answer is redundant copies of busy experts, picked from statistics gathered while serving (full treatment in lesson 5.42a). And serving does not drop the tokens that overflow a busy expert: "${say('v3NoDrop')}" TensorRT-LLM sizes for the worst case instead: "${say('trtBuffer')}" Training's capacity factor is lesson 2.16's.</p>`,
    ],
    callout: { kind: 'insight', text: 'The slowest rank sets the layer time. Thin batches over many ranks are uneven even with perfect routing.' },
    changes: [['~', 'busiest rank sets the layer time']], metrics: chips('every MoE layer', `${times(s.bal[1].slow, 1)} slower`, `${f2(s.bal[3].b)} at ${fmtInt(s.bal[3].N)} tokens`),
    scene: () => barsCard(`Balancedness, ${BAL.E} experts, uniform`, s.bal.map((c) => ({ label: `${c.R} ranks, ${c.N}`, v: c.b, text: f2(c.b), color: c.b < 0.7 ? COL.changed : COL.hit })), 'noise alone is uneven'),
  },
  {
    short: 'Docs and code', chapter: 'concept', title: `vLLM ${VERSION}: where the docs and the code differ`,
    body: [
      `<p>What we read: the ${VERSION} docs pages on expert and data parallel deployment (the tables and flag sections), and in the code the parallel config (the EP size and backend list), the EPLB (expert-parallel load balancing) glossary in <code>eplb_state.py</code> and the divisibility check in the fused-MoE layer. We did not trace any kernel; the backends are read by name and import only.</p>`,
      `<p><b>EP size.</b> Docs: "${say('vepSize')}" Code comment, where the config computes it for EPLB: "${say('vcfgEp')}" (PCP is prefill context parallel, lesson 5.40a.) So with prefill context parallel on, it counts too. <b>Backends.</b> The docs table lists ${DOCS.backendRows}; the code's list of names has ${DOCS.literal}, and ${DOCS.removed} old ones are removed and fall back to the default with a warning (${code('vcfgRemoved')}). We teach three: ${raw(CMD.backendDefault)} (default), ${raw(CMD.backendHt)} (prefill: "${say('vepHt')}") and ${raw(CMD.backendLl)} (decode: "${say('vepLl')}").</p>`,
      `<p><b>Redundant experts.</b> The docs table calls ${raw(CMD.redundant)} "${say('vepRed')}" That can be read as per rank. The glossary counts a total: "${say('eplbGlossary')}" "${say('eplbNine')}" (${EXPR.slots}). The code rejects the setting without EPLB, with an error that begins "${say('vcfgRed')}". With EPLB on, the startup check says "${say('layerEven')}" experts across ranks (the path without EPLB we did not read). <b>DeepEP names.</b> DeepEP's README lists for its ${EXPR.deepEpRel} release: "${say('deepEpV1')}" vLLM's DeepEP backends of ${VERSION} still use the older class (${code('vllmDeepEpBuf')}...) and a newer backend uses ${code('vllmDeepEpV2')}... (our reading of the imports and class names). Pin the DeepEP revision your vLLM release pins. Detail: lesson 5.42a.</p>`,
      `<p>The plan names Hugging Face transformers' page, which is a library, not a serving engine. It offers two ways for tokens to meet experts: ${raw(CMD.hfA2a)}: "${say('hfA2a')}" and ${raw(CMD.hfAr)}: "${say('hfAr')}" with the catch "${say('hfArCost')}" Its default: "${say('hfAuto')}" The page moves fast (we read commit ${EXPR.hfCommit}).</p>`,
    ],
    callout: { kind: 'tip', text: 'Read the docs and the config file side by side, and trust the startup log over both.' },
    changes: [['~', 'docs and code differ in three places']], metrics: chips('vLLM flags', `${DOCS.literal} backends named`, `${DOCS.backendRows} in the docs`),
    scene: () => tableCard(`vLLM ${VERSION}: docs against code`, [['item', 14, 'start'], ['docs', 230, 'end'], ['code', 406, 'end']], [
      ['EP size', 'TP × DP', 'TP × PCP × DP'],
      ['backends', `${DOCS.backendRows} listed`, `${DOCS.literal} named`],
      ['redundant', 'per EP rank?', 'a total'],
    ], 'docs and code differ', 1),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What decode does with a MoE model, in order',
    body: [
      `<p>One. Experts spread across GPUs (EP), attention either whole on each (DP) or cut (TP); the mix decides the cache room. Two. A batch of a few dozen tokens touches nearly every expert, so the weight read tends to all of them, split across ranks. Three. The bytes each token sends are small beside the weights on one node; the delay of ${s.calls30} collectives and the busiest rank are not. Four. At many nodes the wire sets a floor of its own and two micro-batches hide it. Five. Idle ranks still run, prefill hurts the group, and wide groups need a batch to match.</p>`,
      `<p>Three questions when the all-to-all looks slow, from the sources, with no threshold of our own: do the experts a token needs sit on the same node? Is the batch big enough to cover the delay? Is overlap on? Then measure: nothing here was run on a GPU, and vLLM, SGLang, DeepEP and NCCL were not run at all.</p>`,
      `<p>Next: balancing the experts and the all-to-all kernels (lesson 5.42a). The prefill and decode split is lesson 5.41; what a token costs is lesson 5.47.</p>`,
    ],
    callout: { kind: 'tip', text: 'Count bytes, then delays, then the busiest rank; test one node with and without EP.' },
    changes: [['+', 'five behaviours of MoE decode']], metrics: chips('all', 'bytes and delays', 'a layout to test'),
    scene: () => textCard('MoE decode, in order', [
      'experts spread, attention whole or cut',
      'a batch touches nearly every expert',
      'bytes small, delay and busiest rank not',
      'idle ranks run; prefill hurts the group',
    ], 'test it on your hardware'),
  },
];

export const lesson = {
  id: 'moeserve', number: '5.42', track: 'Track 5: Inference engineering', section: 'G. More than one GPU',
  title: 'Serving MoE',
  summary: `How expert parallelism and all-to-all behave in decode: what a step reads and moves for Qwen3-235B-A22B, Qwen3-30B-A3B and DeepSeek-V3, where the delay and the busiest rank cost more than the bytes, and where vLLM ${VERSION}'s docs and code differ. Floors by our model and other people's measurements.`,
  minutes: 22, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '5.42a Expert load balancing and all-to-all kernels in serving', nextHref: '#/5.42a/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Where experts and attention live, and the cache room', step: 3 },
    { text: 'Why a batch reads nearly every expert', step: 4 },
    { text: 'Bytes against delay in one decode step', step: 7 },
    { text: 'What changes across nodes', step: 9 },
    { text: 'Idle ranks, thin batches, uneven load', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./moeserve.py', import.meta.url), 'Model sizes, experts per GPU, the layout table, experts touched, all-to-all bytes, the one-node floors with delays of ten, thirty and sixty microseconds, the DeepSeek-V3 numbers and a noise-only load balance run. Change a model, an EP size or a delay and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/moeserve/math.js'),
  },
};
