// Lesson 5.41: splitting prefill and decode. Every fact comes from ./math.js; no number is typed here
// (tests/check-disagg.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, CLAIM, DIST, TOY, LINK, LATS, CTX, TP, DEC, MODELS, INGRESS, SW_MEASURED,
  VERSION, SOURCES, CHECKED, WORK, DEEPER, fmtInt, fmtMs, fmtMB, fmtGB, fmtGBs, times, pct, f1, f2, us, perMFlop,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'who waits'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const K = (n) => fmtInt(n);
const link = (k) => s.links.find((l) => l.k === k);
const slowLong = s.longTime.find((l) => l.k === 'slow');
const ndrLong = s.longTime.find((l) => l.k === 'ndr');
const [tp4, tp8] = s.prefillTp;
const opt = s.flop[3], q32f = s.flop[1], l70f = s.flop[2], q8f = s.flop[0];
const sp2 = s.splits[1];
const ing = s.ingress;
const gp = s.goodput;

const steps = [
  {
    short: 'The stall', chapter: 'problem', title: 'One long prompt makes every other chat wait',
    body: [
      `<p>In a normal engine, reading prompts and writing answers share the same GPUs. Reading a prompt is <b>prefill</b>: one big step that is limited by compute (lesson 5.1). Writing an answer is <b>decode</b>: one token per step, each step mostly reading the weights from memory.</p>`,
      `<p>Take Qwen3-32B on ${K(TP)} H100 GPUs, as in lessons 5.38 to 5.40a (tensor parallel: each layer's weights are split across the GPUs; full lesson 4.5, coming). A decode step takes at least ${fmtMs(s.step)}: ${EXPR.step}. A prompt of ${K(s.hook.n)} tokens takes at least ${fmtMs(s.hook.s, 1)} of compute. If the engine runs it in one shared step with other chats, none of them gets a token for about ${f1(s.hook.steps)} normal steps. These are floors by our model (every GPU at its peak speed, every stored weight counted), not measurements.</p>`,
      `<p>How big is a prompt next to a token? Compute time for the prompt, over the weight-read time of one decode token, is about ${FORMULA.worth} (attention left out, and the model's size cancels). At H100 speeds a prompt of ${K(SW_MEASURED.prompt)} tokens is worth ${f1(s.worth1500)} output tokens (${EXPR.worth}). Splitwise measured ${SW_MEASURED.tokens} for the same prompt length on BLOOM-176B on DGX-H100: "${say('swEqual')}" The figure grows with the prompt: ${K(s.hook.n)} tokens are worth ${f1(s.worth8k)}.</p>`,
      `<p>The question of this lesson: when does it pay to run the two phases on separate GPUs, so that one never waits for the other?</p>`,
    ],
    callout: { kind: 'insight', text: 'In a shared step, a long prompt holds back every chat that is waiting for its next token.' },
    changes: [['+', `a pause of ${f1(s.hook.steps)} steps for every decoding chat`]], metrics: chips('every decoding chat', fmtMs(s.hook.s, 1), `${f1(s.hook.steps)} steps lost`),
    scene: () => barsCard('Floor of one step, eight GPUs', [
      { label: 'decode step', v: s.step, text: fmtMs(s.step), color: COL.hit },
      ...s.stalls.slice(0, 3).map((x) => ({ label: `${K(x.n)} prompt`, v: x.s, text: fmtMs(x.s, 1), color: x.n === s.hook.n ? COL.changed : COL.mixed })),
    ], 'a prompt stalls decoders'),
  },
  {
    short: 'Two clocks', chapter: 'concept', title: 'Two clocks, two targets',
    body: [
      `<p>A chat has two clocks. <b>TTFT</b> (time to first token) is how long the prompt takes. <b>ITL</b> (inter-token latency) is the gap between tokens after that. We use vLLM's names. DistServe calls the second one TPOT: "${say('dsTargets')}" Splitwise and Mooncake call it TBT. Same idea, three names.</p>`,
      `<p>A service sets a target for each, and DistServe counts a request as good only if both are met. Its yardstick is <b>goodput</b>: "${say('dsGoodput')}" Throughput counts everything served; goodput counts only the requests that were on time. That is the right unit for our question, because a throughput number cannot show a win.</p>`,
      `<p>Shared steps break the ITL target in the tail. Our toy: ${K(TOY.steps)} steps of one eight-GPU group with decoders running, where a new prompt of ${TOY.lens.map(K).join(', ')} tokens (picked at random) arrives in about ${pct(s.toy.share, 0)} of the steps, and the step then takes as long as the prompt's floor. Almost every step still takes the plain ${fmtMs(s.toy.step)}, but the slowest one in a hundred takes ${fmtMs(s.toy.p99, 1)} or more, the worst ${fmtMs(s.toy.worst, 1)}, and ${K(s.toy.over)} steps are over a ${fmtMs(TOY.target, 0)} target (a target we picked for the toy). A split pool has none of these tails. This is our simulation on floors, not an engine run. DistServe says the same in words: "${say('dsDelayed')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'Goodput counts only requests that meet both targets; throughput counts everything.' },
    changes: [['+', 'two targets, one yardstick']], metrics: chips('ITL tail', fmtMs(s.toy.p99, 1), `${K(s.toy.over)} steps over target`),
    scene: () => tableCard('Toy: gaps between tokens (floors)', [['item', 14, 'start'], ['mixed engine', 270, 'end'], ['split', 406, 'end']], [
      ['usual step', fmtMs(s.toy.step), fmtMs(s.toy.step)],
      ['slowest in a hundred', fmtMs(s.toy.p99, 1), fmtMs(s.toy.step)],
      ['worst step', fmtMs(s.toy.worst, 1), fmtMs(s.toy.step)],
      ['tokens/s, one chat', f1(s.toy.tokensPerS), f1(s.toy.splitTokensPerS)],
    ], 'the tail is the problem', 1),
  },
  {
    short: 'Goodput', chapter: 'concept', title: 'Goodput: the same GPUs, counted by requests on time',
    body: [
      `<p><b>Goodput</b> is the number of requests per second that meet both targets, counted per GPU. A request whose first token is late does not count. A request that then streams too slowly does not count either.</p>`,
      `<p>Take DistServe's first figure (OPT-13B on an A100, a short-summary workload, ${CLAIM.ds.attain}% of requests inside both targets). One mixed GPU reaches ${DIST.colocated} requests per second. Our arithmetic for ${gp.gpus} mixed GPUs: ${f1(gp.mixed)} requests per second. Now split the same ${gp.gpus} GPUs into ${gp.p} for prefill and ${gp.d} for decode. The prefill pool can take ${f1(gp.prefillPool)} requests per second and the decode pool ${f1(gp.decodePool)}. The ${gp.limit} pool is the smaller one, so it sets the rate: ${f1(gp.split)} requests per second, ${times(gp.split / gp.mixed)} the mixed figure. Their curves only, with no copy cost (our reading).</p>`,
      `<p>That is not more raw work. The vLLM page says it plainly: "${say('vllmNoTput')}" DistServe describes the mixed systems as ones that chase total tokens per second and then, to meet both targets, "${say('dsOver')}" Our reading: the prompts still need the same prefill compute after the split. It now runs on GPUs that hold no decoders, so a long prompt cannot stretch a decode step. What improves is the tail, which is what the vLLM page claims: "${say('vllmTail')}"</p>`,
      `<p>The toy above shows the tail: the usual step is ${fmtMs(s.toy.step)}, the slowest one in a hundred is ${fmtMs(s.toy.p99, 1)}. It follows one chat and leaves out the cost of the second pool.</p>`,
    ],
    callout: { kind: 'insight', text: 'Splitting does not raise raw throughput. It buys more requests on time per GPU, by keeping long prompts out of the decode steps.' },
    changes: [['+', 'goodput: requests on time, per GPU']], metrics: chips('both targets', 'a second pool', `${f1(gp.split)} on time per second`),
    scene: () => tableCard('DistServe curves, same GPUs (their numbers)', [['setup', 14, 'start'], ['requests/s', 330, 'end'], ['GPUs', 406, 'end']], [
      ['all mixed', f1(gp.mixed), String(gp.gpus)],
      [`prefill pool (${gp.p})`, f1(gp.prefillPool), String(gp.p)],
      [`decode pool (${gp.d})`, f1(gp.decodePool), String(gp.d)],
      ['split, smaller pool', f1(gp.split), String(gp.gpus)],
    ], 'goodput, not throughput', 1),
  },
  {
    short: 'Chunking', chapter: 'concept', title: 'Chunked prefill: the one-pool answer, and its limit',
    body: [
      `<p>Lesson 5.12 cut long prompts into <b>chunks</b>, so each step stays short. That is the fix without a second pool. Our floors, for an ${K(s.hook.n)}-token prompt arriving beside ${DEC.B} decoders at context ${K(CTX)}: ${s.chunks.map((c) => `a chunk of ${K(c.chunk)} tokens makes the step ${fmtMs(c.it)}, ${times(c.vsDecode)} a decode-only step, and the prompt needs ${c.iters} steps, first token no sooner than ${fmtMs(c.ttft, 1)}`).join('; ')}. Read alone, the whole prompt needs ${fmtMs(s.wholeAlone, 1)}.</p>`,
      `<p>A step of up to about ${K(Math.round(s.ridge))} tokens, the chunk plus the ${DEC.B} decoders' one token each (the point where compute time equals the weight-read time: peak speed ÷ memory speed), costs the decoders nothing at the floor, but the prompt then waits through many steps. A big chunk finishes the prompt sooner but stretches every decoder's step. DistServe's summary: "${say('dsChunkTrade')}" and "${say('dsChunkSome')}"</p>`,
      `<p>vLLM's own page agrees that the knob is awkward: "${say('vllmChunk')}" That is the case for a second pool, as one answer to tail ITL. It is not the only answer.</p>`,
    ],
    callout: { kind: 'tip', text: 'Chunking trades first-token time for gap time on one pool; it shrinks the stall but does not remove it.' },
    changes: [['~', 'smaller stall, longer first token']], metrics: chips('both clocks', `${fmtMs(s.chunks[1].ttft, 1)}, chunk ${K(s.chunks[1].chunk)}`, 'a trade, not a fix'),
    scene: () => tableCard(`${K(s.n8k)}-token prompt, ${DEC.B} decoders (floors)`, [['chunk', 14, 'start'], ['step', 160, 'end'], ['steps', 270, 'end'], ['first token', 406, 'end']],
      s.chunks.map((c) => [K(c.chunk), fmtMs(c.it), String(c.iters), fmtMs(c.ttft, 1)]), 'small chunk, many steps', 0),
  },
  {
    short: 'The split', chapter: 'concept', title: 'The split: two pools and a copy',
    body: [
      `<p>Disaggregation gives each phase its own GPUs. A <b>prefill pool</b> reads prompts. A <b>decode pool</b> writes answers. Between them the prompt's KV cache (the stored keys and values of every token, lesson 5.7) has to move. Splitwise puts it this way: "${say('swPrompt')}" The decode pool then keeps going from that cache.</p>`,
      `<p>Who moves the bytes? DistServe chose a pull: "${say('dsPull')}" Our reading: the prefill GPU's memory then holds a finished prompt's KV until the decode side fetches it. In vLLM ${VERSION} the same idea is two ordinary server instances, one per role, with a proxy in front ("${say('vllmProxy')}"). The first instance is started with ${raw(CMD.producer)}; the second with the role ${raw(CMD.consumerJson)}. The three roles are ${CMD.roles.split(', ').map(raw).join(', ')}.</p>`,
      `<p>The gain the vLLM page names is that each pool gets its own settings: "${say('vllmTune')}" Our reading: each pool also needs its own copy of the weights, so the second pool is a real cost, which we did not measure.</p>`,
    ],
    callout: { kind: 'insight', text: 'A split pool trades the shared-step stall for a KV copy and a second set of weights.' },
    changes: [['+', 'a KV copy between two pools']], metrics: chips('no stall', 'a copy per request', 'own settings'),
    scene: () => textCard('Two pools', [
      'prefill pool: reads prompts, builds KV',
      'the KV cache is copied over a link',
      'decode pool: writes answers, token by token',
      'a proxy sends each request through both',
    ], 'two pools, one copy'),
  },
  {
    short: 'The copy', chapter: 'concept', title: 'How big is the copy, and how long does it take?',
    body: [
      `<p>The bytes: ${FORMULA.kv}. For Qwen3-32B, ${EXPR.kv}. For a request of ${K(CTX)} tokens: ${fmtMB(s.request)}; of ${K(s.n8k)} tokens: ${fmtGB(s.kv8k)}; of ${K(s.n32k)} tokens: ${fmtGB(s.kv32k)}. Llama-3.1-70B needs ${K(s.kvL)} bytes per token, ${fmtMB(s.requestL)} at ${K(CTX)} tokens.</p>`,
      `<p>Both models keep ${MODELS.q32.kvHeads} KV heads, so with ${K(TP)} GPUs in each pool every GPU holds exactly one head per layer. Our reading: each prefill GPU can then send its own eighth to its partner GPU in the decode pool, over its own link, all at once (${FORMULA.gap}). For ${K(CTX)} tokens that is ${EXPR.oneGpu} per GPU. Links, from our floors (InfiniBand is the fast network between machines; NDR and HDR are two of its speed grades): NVLink (${fmtGBs(LINK.nvlink.bps, 0)} each way; full lesson 4.1, coming) only if both pools share a machine, ${LINK.ndr.label} (one port per GPU, ${fmtGBs(LINK.ndr.bps, 0)}; "${say('dgxNic')}") between machines, ${LINK.hdr.label} (${fmtGBs(LINK.hdr.bps, 0)}), and the ${LINK.slow.label} that DistServe's cluster had ("${say('dsTestbed')}"). Times are floors: no start-up cost, no protocol overhead.</p>`,
      `<p>At ${K(CTX)} tokens the copy takes ${fmtMs(link('nvlink').t)} on NVLink and ${fmtMs(link('ndr').t)} on one NDR port per GPU, ${pct(s.shareNvl)} and ${pct(s.shareNdr)} of the prefill compute floor. Real prefill and a real copy are both slower than their floors, so read these shares as a guide only; a layer-by-layer copy can also overlap the compute (see what has been measured). With one network card (NIC) for the whole request the NDR time is ${fmtMs(s.oneNic)}. On the ${LINK.slow.label} the copy takes ${fmtMs(link('slow').t)}, longer than the prefill floor itself. DistServe relies on NVLink inside a machine ("${say('dsNvlink')}"); our reading: that is what keeps its copy cheap on a slow link. At ${K(s.n32k)} tokens the NDR copy takes ${fmtMs(ndrLong.t, 1)}.</p>`,
    ],
    callout: { kind: 'insight', text: 'For a model with few KV heads the copy takes milliseconds on a fast link, if every GPU sends its own share.' },
    changes: [['+', `${fmtMB(s.request)} per ${K(CTX)}-token request`]], metrics: chips('the decode pool', fmtMB(s.request), `${fmtMs(link('ndr').t)} on NDR`),
    scene: () => tableCard(`${K(CTX)}-token copy, ${MODELS.q32.name} (floors)`, [['link', 14, 'start'], ['time', 270, 'end'], ['of prefill', 406, 'end']],
      s.links.map((l) => [l.label, fmtMs(l.t), pct(l.share)]), 'milliseconds, on a fast link', 1),
  },
  {
    short: 'GQA', chapter: 'concept', title: 'Why the copy is cheap for models with few KV heads',
    body: [
      `<p>Compare the bytes to move with the work done. A link keeps up with prefill if it carries the KV bytes as fast as prefill makes them: bytes of KV per FLOP (a unit of arithmetic work) times the GPU's peak speed. Per million FLOPs of prefill (the weight part, attention left out): ${[q8f, q32f, l70f, opt].map((r) => `${r.name} ${perMFlop(r.ratio)}`).join(', ')}. At a GPU's peak that is ${[q8f, q32f, l70f, opt].map((r) => `${fmtGBs(r.needBps, 1)}`).join(', ')} per GPU, against ${fmtGBs(LINK.ndr.bps, 0)} for an NDR port (our arithmetic). The OPT-66B row uses DistServe's own figure: "${say('dsOpt')}" and the parameter count in its name; OPT has full multi-head attention.</p>`,
      `<p>DistServe chose OPT to put pressure on the copy ("${say('dsMha')}") and says: "${say('dsGqa')}" Models with few KV heads (grouped-query attention, lesson 5.7) are the easy case, and Qwen3-32B and Llama-3.1-70B have them (${MODELS.q32.kvHeads} KV heads in the configs we read).</p>`,
      `<p>The receiving side, with a workload we assume (${K(INGRESS.batch)} decoders, ${K(CTX)}-token prompts, ${K(INGRESS.osl)}-token answers). Beyond the Buzz's rule gives the request rate: requests arrive per second at ${FORMULA.arrive}. At ${fmtMs(ing[1].stepS, 0)} per step: ${f1(ing[1].rate)} requests per second, ${fmtGBs(ing[1].total, 1)} into the pool, ${fmtGBs(ing[1].perGpu)} per decode GPU, ${pct(ing[1].ofNdr)} of an NDR port. At ${fmtMs(ing[0].stepS, 0)} per step: ${fmtGBs(ing[0].perGpu)} per GPU, ${pct(ing[0].ofSlow, 0)} of the ${LINK.slow.label}. Beyond the Buzz's simulation concludes: "${say('btbBw')}" It is a proprietary simulator ("${say('btbSim')}"), so read it as a hint.</p>`,
    ],
    callout: { kind: 'insight', text: 'Few KV heads mean few bytes per FLOP, so a fast link has room to spare.' },
    changes: [['-', `${fmtGBs(opt.needBps, 1)} to ${fmtGBs(q32f.needBps, 1)} needed per GPU`]], metrics: chips('the link', `${fmtGBs(q32f.needBps, 1)} per GPU`, `${pct(q32f.ofNdr)} of an NDR port`),
    scene: () => barsCard('Link needed per GPU, GB/s (floor)', [q8f, q32f, l70f, opt].map((r) => ({ label: r.name, v: r.needBps, text: f1(r.needBps / 1e9), color: r.mha ? COL.changed : COL.hit })), 'few KV heads need little'),
  },
  {
    short: 'Measured', chapter: 'concept', title: 'What has been measured',
    body: [
      `<p>Two papers measured the copy on real machines. Splitwise implemented it on top of vLLM and ran it on Azure virtual machines (DGX-A100 and DGX-H100), the H100 ones with faster InfiniBand ("${say('swIb')}"). Its measurement for the layer-by-layer copy: "${say('swConst')}". The overhead stayed under ${CLAIM.sw.overhead}% of the prompt compute. It sends each layer's KV while the next layer computes. In its coding-trace test on two machines, second-token latency grows by ${CLAIM.sw.second}% that way against ${CLAIM.sw.serial}% with one block at the end: "${say('swSecond')}"</p>`,
      `<p>The layer-by-layer way has a price: "${say('swSmall')}" so, in Splitwise's words: "${say('swSerial')}" That is the nearest sourced fact to the idea that short prompts weaken the gain; DistServe does not say it.</p>`,
      `<p>DistServe, on a ${LINK.slow.label} between its machines but with matching stages kept inside one machine: "${say('dsLess')}" and "${say('dsCdf')}" (OPT-175B, ShareGPT prompts, A100 GPUs).</p>`,
      `<p>What we do not have: a measured copy on H100 and NDR for Qwen3-32B in vLLM. Our floor for ${K(CTX)} tokens (${fmtMs(link('ndr').t)}) is far below Splitwise's measured ${CLAIM.sw.h100Ms} ms (another model, another engine). Our reading: a floor leaves out start-up and synchronisation, which may explain much of the gap; we have not measured it. Treat floors as lower bounds, and measure on your own network before you trust them.</p>`,
    ],
    callout: { kind: 'warn', text: 'The measured copies are on other models and machines; our times for Qwen3-32B are floors.' },
    changes: [['+', 'two measured copies, none on our setup']], metrics: chips('the first token', `${CLAIM.sw.h100Ms} ms (H100, measured)`, `under ${CLAIM.ds.under}% of latency`),
    scene: () => tableCard('Measured KV copies (their setups)', [['setup', 14, 'start'], ['result', 406, 'end']], [
      ['Splitwise, H100', `${CLAIM.sw.h100Ms} ms constant`],
      ['Splitwise, A100', `${CLAIM.sw.a100Ms} ms constant`],
      ['Splitwise, overhead', `under ${CLAIM.sw.overhead}% of prompt`],
      ['DistServe, OPT-175B', `under ${CLAIM.ds.under}% of latency`],
    ], 'milliseconds, in their tests', 0),
  },
  {
    short: 'Two shapes', chapter: 'concept', title: 'Two pools, two shapes',
    body: [
      `<p>A separate pool can be shaped for its job. Prefill sends large messages. In tensor parallel each block ends with an <b>all-reduce</b> (GPUs add their partial results; full lesson 4.2, coming), two per layer: ${EXPR.allReduces}, ${tp8.count} in all. The ring floor is ${FORMULA.ring} (nccl-tests: "${say('ncclLb')}"). Qwen3-32B: a prompt of ${K(tp4.n)} tokens on ${tp4.tp} GPUs has ${fmtMs(tp4.compute, 1)} of compute and ${fmtMs(tp4.bandwidth, 1)} of all-reduce (${pct(tp4.share, 0)}), so ${times(tp4.speedup)} instead of ${tp4.tp}×. A prompt of ${K(tp8.n)} tokens on ${tp8.tp} GPUs: ${fmtMs(tp8.compute, 1)} and ${fmtMs(tp8.bandwidth, 1)} (${pct(tp8.share, 0)}), ${times(tp8.speedup)} instead of ${tp8.tp}×. More GPUs shorten the first token, with less gain each time: our reading: the prefill pool's size is a TTFT choice.</p>`,
      `<p>Latency adds on top. The one figure we hold is Epoch AI's ${LATS[1]} µs per all-reduce: "${say('epochLat')}" It is a figure inside their model, not a measurement. Over ${tp8.count} all-reduces it adds ${LATS.map((u, i) => `${fmtMs(tp8.withLat[i].latency, 2)} at ${us(u)}`).join(', ')}: small against ${fmtMs(tp8.bandwidth, 1)}: our reading, prefill here is limited by bandwidth, not latency.</p>`,
      `<p>Decode is the other way round: small messages (latency matters, lesson 5.38), and a different memory use. With ${DEC.B} decoders reading their KV, the KV bytes equal the ${fmtGB(s.q.weightBytes, 1)} of weights at ${K(Math.round(s.kvEq[1].ctx))} tokens of context, and at ${K(Math.round(s.kvEq[2].ctx))} tokens with ${K(s.kvEq[2].B)} decoders. At ${K(CTX)} tokens the KV read is ${pct(s.kvVs[0].r, 0)} of the weight read, at ${K(s.n8k)} tokens ${pct(s.kvVs[1].r, 0)}, at ${K(s.n32k)} tokens ${pct(s.kvVs[2].r, 0)}. Our reading: a decode pool is sized by KV (lesson 5.7), a prefill pool by compute. DeepSeek separates the phases and uses different parallelism in each: "${say('dsDifferent')}" (details in lesson 5.42).</p>`,
    ],
    callout: { kind: 'tip', text: 'Prefill pools are sized by compute and all-reduce bandwidth; decode pools by KV memory.' },
    changes: [['+', 'a different layout per pool']], metrics: chips('both pools', `${pct(tp8.share, 0)} all-reduce`, 'each tuned alone'),
    scene: () => tableCard('Prefill all-reduce share (floors)', [['prompt, GPUs', 14, 'start'], ['compute', 250, 'end'], ['all-reduce', 330, 'end'], ['share', 406, 'end']],
      [tp4, tp8].map((p) => [`${K(p.n)}, ${p.tp} GPUs`, fmtMs(p.compute, 1), fmtMs(p.bandwidth, 1), pct(p.share, 0)]), 'prefill wants bandwidth', 1),
  },
  {
    short: 'Pool sizes', chapter: 'concept', title: 'How many GPUs for each pool?',
    body: [
      `<p>The pools must match each other: the slower side limits the whole. DistServe's first figure (OPT-13B on an A100, a short-summary workload, ${CLAIM.ds.attain}% of requests inside both targets) reports per-GPU goodput of ${DIST.colocated} requests per second when colocated, ${DIST.prefillOnly} for a prefill-only GPU and ${DIST.decodeOnly} for a decode-only GPU: "${say('dsRates')}" Their pick: "${say('dsTwoOne')}"</p>`,
      `<p>Our arithmetic from their numbers: ${sp2.p} prefill GPUs at ${DIST.prefillOnly} against ${sp2.d} decode GPU at ${DIST.decodeOnly}: min of the two is ${f1(sp2.rate)} requests per second on ${sp2.p + sp2.d} GPUs, ${f2(sp2.per)} per GPU, ${times(sp2.gain)} the colocated figure. The best split balances ${f2(s.bestRatio)} prefill GPUs per decode GPU for ${f2(s.best)} per GPU, ${times(s.bestGain)}. These use their curves with no copy cost and no tuning, so real gains are smaller (our reading).</p>`,
      `<p>The right ratio moves with the traffic. Mooncake (Kimi) tried three prefill plus one decode, and two plus two, against four vLLM instances; the second was worse on first-token time (though better on gap time): "${say('mcImbalance')}" The coupling also adds a risk, which DistServe left to future work: "${say('dsFault')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'Size the pools from per-GPU goodput of each phase, and re-check when the traffic changes.' },
    changes: [['+', `${f2(s.bestRatio)} prefill GPUs per decode GPU at the optimum`]], metrics: chips('the slower pool', `${f2(s.best)} per GPU at best`, times(s.bestGain)),
    scene: () => tableCard('DistServe curves, per GPU (their numbers)', [['split', 14, 'start'], ['requests/s', 200, 'end'], ['per GPU', 310, 'end'], ['vs mixed', 406, 'end']], [
      ...s.splits.map((x) => [`${x.p} prefill : ${x.d} decode`, f1(x.rate), f2(x.per), times(x.gain)]),
      ['best balance', '', f2(s.best), times(s.bestGain)],
    ], 'balance the two pools', 1),
  },
  {
    short: 'In vLLM', chapter: 'concept', title: `In vLLM ${VERSION}: how to try it, and what to distrust`,
    body: [
      `<p>vLLM's page gives two reasons: tune each phase's settings separately ("${say('vllmTune')}") and control the tail ITL, and then a warning that matches this lesson: "${say('vllmNoTput')}" The page also says: "${say('vllmExp')}"</p>`,
      `<p>The shape of a try: one instance with ${raw(CMD.flag)} role producer for prefill, one with role consumer for decode, and a proxy in front. The command in the NIXL guide starts ${raw(`${CMD.serve} <MODEL> ${CMD.producer}`)}. Leases, failure handling and the other connectors are not covered here.</p>`,
      `<p>Distrust the docs a little. The page says "${say('vllmNine')}" and then lists ${CLAIM.doc.listed} bullets. The kv_transfer README in the same release still describes older layers ("${say('vllmPipe')}"), while the connector base class has other hooks (such as "${say('vllmV1')}"). Our reading: trust the usage page and the code for your exact version over the README; we did not read the connector internals.</p>`,
    ],
    callout: { kind: 'warn', text: 'Experimental feature, and its docs disagree with themselves: check the page and code of your exact version.' },
    changes: [['~', 'works, but marked experimental']], metrics: chips('your service', 'two instances', 'tune each phase alone'),
    scene: () => textCard(`vLLM ${VERSION}, experimental`, [
      'prefill instance: role kv_producer',
      'decode instance: role kv_consumer',
      'a proxy routes each request',
      `page: ${CLAIM.doc.claimed} connectors named, ${CLAIM.doc.listed} listed`,
    ], 'try it, check the docs'),
  },
  {
    short: 'Evidence', chapter: 'concept', title: 'What the reports say, and where it does not pay',
    body: [
      `<p>Reported gains, each on its own setup. DistServe (OPT models, "${say('dsModels')}", on A100 GPUs): up to ${CLAIM.ds.more}× more requests or ${CLAIM.ds.tighter}× tighter latency targets. Its Hao AI Lab blog says ${CLAIM.ds.blogMore}× and ${CLAIM.ds.blogTighter}×: the blog and the paper differ. Splitwise: up to ${CLAIM.sw.tput}× the throughput at ${CLAIM.sw.cost}% lower cost, or ${CLAIM.sw.tputSame}× the throughput at the same power and cost; those come from a simulator ("${say('swBuild')}") driven by production traces ("${say('swTraces')}"); the copy, and a two-machine latency test, were measured on real machines. Mooncake, the service behind Kimi (A800 machines, Moonshot's own numbers): ${CLAIM.mc.a}% and ${CLAIM.mc.b}% over four vLLM instances on two public datasets, ${CLAIM.mc.simLow}% to ${CLAIM.mc.up}% on simulated long-context data, ${CLAIM.mc.real}% more requests on real traces (${CLAIM.mc.pd} prefill plus ${CLAIM.mc.pd} decode instances against ${CLAIM.mc.vllmN} vLLM instances), where ${CLAIM.mc.vllmTbt}% of vLLM's requests met the per-token limit. The spread, from ${CLAIM.mc.a}% to ${CLAIM.mc.up}%, is the lesson: the win depends on prompt length and targets.</p>`,
      `<p>Where it does not pay. vLLM: "${say('vllmNoTput')}" DistServe on offline jobs: "${say('dsOffline')}" and on small setups: "${say('dsFew')}" Beyond the Buzz (simulated, normalised, "${say('btbTrends')}") finds: "${say('btbMost')}" and limited benefit "${say('btbLimited')}"</p>`,
      `<p>Other adopters: only what a saved page says. Moonshot (Mooncake) and DeepSeek (lesson 5.42) describe separate prefill and decode stages. We name no other labs and no GPU choices per pool, because no page we saved says them. The one hardware mix we can source is Splitwise's: "${say('swHa')}" Its argument: "${say('swToken')}" That design is simulated.</p>`,
    ],
    callout: { kind: 'warn', text: 'Gains range from tens of percent to several times, on different setups, and mostly in simulation.' },
    changes: [['~', 'gains depend on traffic and targets']], metrics: chips('the service', `${CLAIM.mc.a}% to ${CLAIM.mc.up}% reported`, 'depends on traffic'),
    scene: () => tableCard('Reported gains (their setups)', [['report', 14, 'start'], ['gain', 406, 'end']], [
      ['DistServe, A100 (paper)', `up to ${CLAIM.ds.more}× requests`],
      ['Splitwise (simulated)', `${CLAIM.sw.tput}× at less cost`],
      ['Mooncake, public data', `${CLAIM.mc.a}% to ${CLAIM.mc.b}%`],
      ['Mooncake, real traces', `${CLAIM.mc.real}% more requests`],
      ['vLLM, throughput alone', 'none'],
    ], 'wins vary, setups differ', 4),
  },
  {
    short: 'The answer', chapter: 'result', title: 'When does it pay?',
    body: [
      `<p><b>It pays when both latency targets bind</b> (first token and gap between tokens) and one shared pool cannot meet both without extra GPUs. It does not pay for throughput alone: the vLLM page says so, and DistServe agrees for offline jobs and for small clusters.</p>`,
      `<p>Why it can work for models like Qwen3-32B: the copy is ${fmtMB(s.request)} per ${K(CTX)}-token request, ${fmtMs(link('ndr').t)} on one NDR port per GPU by our floor, ${pct(s.shareNdr)} of the prefill floor (both are floors, not measurements). What it adds: a second copy of the weights, a second queue, pool sizes that must follow the traffic, and coupled failures. Gains in reports were mostly simulated and ranged from tens of percent to several times.</p>`,
      `<p>Next: serving mixture-of-experts models, where each phase also picks its own expert layout (lesson 5.42).</p>`,
    ],
    callout: { kind: 'tip', text: 'Split when both targets bind and prompts are long enough to hurt; stay together for throughput jobs and small clusters.' },
    changes: [['+', 'goodput, not throughput, decides']], metrics: chips('both targets', 'a copy, a second pool', 'goodput when both bind'),
    scene: () => textCard('Split prefill and decode when', [
      'both latency targets bind',
      'prompts are long and traffic prefill-heavy',
      'the model has few KV heads, the link is fast',
      'you can afford a second pool',
    ], 'both targets bind'),
  },
];

export const lesson = {
  id: 'disagg', number: '5.41', track: 'Track 5: Inference engineering', section: 'G. More than one GPU',
  title: 'Splitting prefill and decode',
  summary: `When prefill and decode on separate GPUs pays off: the stall it removes, the size and time of the KV copy for Qwen3-32B, what has been measured, and what vLLM ${VERSION} offers.`,
  minutes: 18, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '5.42 Serving MoE', nextHref: '#/5.42/1',
  metrics: [{ key: 'where', label: 'Who waits' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why a shared step stalls decoders', step: 1 },
    { text: 'Size and time of the KV copy', step: 5 },
    { text: 'What has been measured', step: 7 },
    { text: 'When splitting pays and when it does not', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./disagg.py', import.meta.url), 'The KV copy for Qwen3-32B, the stall of a long prompt, the toy with random prompts, and the DistServe split. Change the prompt length, the link speed or the arrival rate and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/disagg/math.js'),
  },
};
