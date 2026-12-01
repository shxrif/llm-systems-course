// Lesson 5.46: many LoRA adapters on one GPU. Every fact comes from ./math.js; no number is typed here
// (tests/check-lora.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, SETUP, TIERS, FLEET, ADM, CARD, YEAR, BF16, VERSION, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, fmtMs, fmtGB, fmtMB, fmtTB, pct, times,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (what, size, gives) => ({ what: metric(what, 'what it is'), size: metric(size, 'what it costs'), gives: metric(gives, 'what you get') });
const t = s.toy, r16 = s.sizes[1], big = s.big;
const tok = (x) => fmtInt(Math.round(x));
const adm = (kind, i) => s.adm.find((a) => a.kind === kind).rows[i];

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'One hundred customers, one base model',
    body: [
      `<p>A company sells a writing assistant. Each of its ${s.N} customers has their own version of Qwen3-8B, fine-tuned on their own data. Most of them send only a few requests a minute. Does each one need a GPU?</p>`,
      `<p>The plain way gives every variant a full copy of the weights. One Qwen3-8B copy is ${fmtGB(s.w8, 2)} in BF16 (${BF16} bytes per number). ${s.N} copies are ${fmtGB(s.mergedBytes, 0)}. An H100 has ${fmtGB(CARD, 0)}, and we count ${pct(s.util, 0)} of it as usable (the share vLLM uses when its extensible KV cache is off), so only ${s.perGpu} copies fit on one card even with no room left for the KV cache (lesson 5.7). That is at least ${s.gpusMerged} cards (our arithmetic).</p>`,
      `<p>The better way keeps <b>one</b> copy of the base weights and gives each customer a thin add-on, an <b>adapter</b>. ${s.N} adapters with rank ${s.r} (defined next) are ${fmtGB(s.N * s.a8, 1)}. Base plus adapters is ${fmtGB(s.apartBytes, 1)}: one card, with up to ${fmtGB(s.leftGB * 1e9, 1)} left for the KV cache (an upper bound).</p>`,
      `<p>We follow Qwen3-8B on one H100 with vLLM ${VERSION}, as in the lessons before, and Qwen3-32B as the big-base aside. Times are floors by our model. Nothing here was run on a GPU.</p>`,
    ],
    callout: { kind: 'insight', text: 'Keep one copy of the base weights. Give each customer a small add-on, not a copy.' },
    changes: [['-', `${fmtGB(s.mergedBytes, 0)} of copies`], ['+', `${fmtGB(s.apartBytes, 1)}: one base, ${s.N} add-ons`]],
    metrics: chips('one base, many add-ons', `${fmtGB(s.apartBytes, 1)} in all`, 'one card, not many'),
    scene: () => barsCard('Weights for all customers', [
      { label: 'full copies', v: s.mergedGB, text: fmtGB(s.mergedBytes, 0), color: COL.changed },
      { label: 'shared base', v: s.apartGB, text: fmtGB(s.apartBytes, 1), color: COL.hit },
    ], 'one copy, many add-ons'),
  },
  {
    short: 'Recap', chapter: 'concept', title: 'LoRA in three steps (a recap)',
    body: [
      `<p>This is a short recap (full lesson 8.7, coming). A <b>linear layer</b> multiplies its input x by a weight matrix W. <b>LoRA</b> (low-rank adaptation) fine-tunes it in three steps.</p>`,
      `<p><b>First, freeze W.</b> The paper: LoRA "${say('loraFreeze')}." <b>Second, learn two thin matrices</b> B and A beside it. The layer becomes ${raw(FORMULA.layer)}. A has r rows and B has r columns; r is the <b>rank</b>, far smaller than the layer's width. B starts at zero, so training begins from the base model: "${say('loraInit')}" (the paper's words).</p>`,
      `<p><b>Third, serve it.</b> You may merge ${raw(FORMULA.merged)} into W, or keep B and A apart. A scale of ${raw(FORMULA.scale)} goes with them; vLLM computes it as ${code('vScale')} and a code comment says: "${say('vMerge')}"</p>`,
      `<p>Size for one layer: the query layer (q_proj) of Qwen3-8B has ${EXPR.qproj}. At rank ${s.r}, B and A hold ${EXPR.qba}. That is ${pct(s.qproj.share, 2)} of the layer.</p>`,
    ],
    callout: { kind: 'tip', text: 'Freeze W, learn thin B and A, then merge them or keep them apart.' },
    changes: [['+', 'B and A beside a frozen W']],
    metrics: chips('two thin matrices', `${pct(s.qproj.share, 2)} of one layer`, 'a variant that is small'),
    scene: () => tableCard('One layer: q_proj of Qwen3-8B', [['item', 14, 'start'], ['numbers', 406, 'end']], [
      ['W, frozen', fmtInt(s.qproj.w)],
      ['B and A together', fmtInt(s.qproj.ba)],
      ['share of W', pct(s.qproj.share, 2)],
      ['rank', String(s.r)],
    ], 'thin beside wide', 1),
  },
  {
    short: 'Merge or not', chapter: 'concept', title: 'Merge them, or keep them apart',
    body: [
      `<p>Merging gives the same answers with no extra work per request. S-LoRA's summary of the LoRA paper: "${say('sloraMerge')}." The catch for us: a merged variant is a full model again. ${s.N} of them bring back ${fmtGB(s.mergedBytes, 0)}.</p>`,
      `<p>The LoRA paper itself notes the other way: "${say('loraNoMerge')}." Two papers from ${YEAR}, Punica and S-LoRA, built serving systems on it (the next two steps show how). Our reading: kept apart, each request in a batch can name its own adapter.</p>`,
      `<p>Does keeping them apart change the answer? Our toy says no. It uses whole numbers only, so there is no rounding: a layer ${t.d} wide, rank ${t.r}, ${t.A} adapters, ${t.R} requests, each naming one adapter (seeded Park-Miller numbers, the same in the Python cell). Merged answer against kept-apart answer: ${t.same} of ${t.R} equal. Numbers stored: ${fmtInt(t.storedMerged)} for ${t.A} merged copies, ${fmtInt(t.storedApart)} for one base plus ${t.A} adapters.</p>`,
      `<p>The price: ${t.extra} extra multiply-adds per request on top of ${t.base}, ${pct(t.extraShare, 1)}. That is large only because the toy's rank is big for its width. For Qwen3-8B at rank ${s.r} the adapter is ${pct(r16.share, 2)} of the weights.</p>`,
    ],
    callout: { kind: 'insight', text: 'Kept apart gives the same answers as merged. It trades a little extra maths for a lot of memory.' },
    changes: [['~', 'adapters stay separate at serving time']],
    metrics: chips('merge or keep apart', `${pct(t.extraShare, 1)} extra in the toy`, `${t.same} of ${t.R} answers equal`),
    scene: () => tableCard('Toy: merged against kept apart', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['requests', String(t.R)],
      ['answers equal', `${t.same} of ${t.R}`],
      ['stored, merged', fmtInt(t.storedMerged)],
      ['stored, apart', fmtInt(t.storedApart)],
    ], 'same answers, less memory', 1),
  },
  {
    short: 'Adapter size', chapter: 'concept', title: 'How big is one adapter',
    body: [
      `<p>Every block of the model has seven linear layers: the query, key, value and output layers of attention, and gate, up and down in the MLP. Each gets its own B and A. The count: ${raw(FORMULA.params)}. We read the shapes from Qwen3-8B's config.json (${s.q8.layers} blocks, width ${fmtInt(s.q8.hidden)}). In BF16 each number is ${BF16} bytes.</p>`,
      `<p>Rank ${r16.r} on all seven layers is ${fmtInt(r16.params)} numbers, ${fmtMB(r16.bytes)}: ${pct(r16.share, 2)} of the model's numbers. People say LoRA trains a tiny share of the weights, but the share depends on the choices. On only the query and value layers, rank ${r16.r} is ${fmtMB(r16.qvMB * 1e6)} (${pct(r16.qvShare, 2)}). Rank, which layers and the number format each move the size by a factor of two or more. vLLM lets you restrict the layers: its config comment says "${say('vTarget')}" and calls this "${say('vTargetWhy')}."</p>`,
      `<p>The adapter's size is also the cost of loading it: it is a file, not a model. A rank-${r16.r} adapter is about ${times(s.smaller, 0)} smaller than the base.</p>`,
    ],
    callout: { kind: 'tip', text: 'Size = rank × (in + out) per layer, summed over layers. Halve the rank, halve the adapter.' },
    changes: [['+', `${fmtMB(r16.bytes)} at rank ${r16.r}`]],
    metrics: chips('B and A, seven layers', `${fmtMB(r16.bytes)} at rank ${r16.r}`, `${pct(r16.share, 2)} of the base`),
    scene: () => tableCard('Qwen3-8B adapter, all seven layers', [['rank', 14, 'start'], ['MB', 230, 'end'], ['of base', 406, 'end']],
      s.sizes.map((x) => [String(x.r), (x.bytes / 1e6).toFixed(1), pct(x.share, 2)]), 'rank sets the size', 1),
  },
  {
    short: 'One batch', chapter: 'concept', title: 'One batch, many adapters',
    body: [
      `<p>A decode step runs a batch of requests together (lesson 5.3). With adapters, each request names its own. The base layer runs <b>once</b> for the whole batch: W times every request's input. Only the add-on is per request.</p>`,
      `<p>The add-on takes two small steps. First <b>shrink</b>: multiply x by A, which cuts x down to r numbers. Then <b>expand</b>: multiply by B, which goes back up to the layer's width, and add the result to the base output. Requests for the same adapter use the same A and B. Punica's kernel (a kernel is a program on the GPU) "${say('pGroup')}."</p>`,
      `<p>So the cost splits cleanly. The big base multiplication is shared by every customer. Each request pays only for its thin pair.</p>`,
    ],
    callout: { kind: 'insight', text: 'The base layer runs once per batch. Only the thin add-on runs per request.' },
    changes: [['+', 'shrink with A, expand with B']],
    metrics: chips('per layer, per step', 'one base pass', 'a mixed batch'),
    scene: () => textCard('One layer, one batch', [
      'W times every input, once',
      'x times A: shrink to rank r',
      'times B: expand, add to output',
      'each request uses its own A, B',
    ], 'shrink, then expand'),
  },
  {
    short: 'Kernels', chapter: 'concept', title: 'The kernels: Punica\'s idea, vLLM\'s code',
    body: [
      `<p>Punica (a ${YEAR} paper) built the batched kernel and called it "${say('pSgmv')}." Its claims, on ${SETUP.punica} and against the serving systems of ${YEAR}: "${say('pOneCopy')}"; "${say('pNeg')}"; and "${say('pTwelve')}" These are the authors' own measurements, not ours.</p>`,
      `<p>vLLM ${VERSION} has two Triton kernels (Triton is a language for GPU programs): ${raw(CMD.shrink)} and ${raw(CMD.expand)}. The shrink file's header begins "Based on:" and names the paper: "${say('vBased')}" The wrapper file calls ${raw(CMD.shrink)} and then ${raw(CMD.expand)} (we checked the order in the saved file).</p>`,
      `<p>The name SGMV is the paper's. In the saved vLLM files it appears only in code comments, such as a comment reading "${say('vSgmv')}" and going on about other platforms (our search of the saved files). So if you search the code for SGMV you will find almost nothing; look for shrink and expand. Say "based on Punica's idea", not "uses Punica".</p>`,
    ],
    callout: { kind: 'warn', text: 'SGMV is a paper name. In vLLM you look for shrink and expand.' },
    changes: [['~', 'paper idea, different code']],
    metrics: chips('Triton kernels', 'two small multiplies', 'many adapters, one batch'),
    scene: () => textCard('Same idea, two names', [
      'Punica paper: the SGMV kernel',
      'vLLM: lora_shrink, lora_expand',
      'both: mixed adapters in a batch',
      'paper numbers: their setup only',
    ], 'ideas, not products'),
  },
  {
    short: 'Slots', chapter: 'concept', title: 'Slots: memory taken before the first request',
    body: [
      `<p>vLLM does not allocate an adapter's memory when the adapter arrives. Our reading of the allocation code: it reserves <b>slots</b> when the engine starts. For every adapted layer it allocates two zero-filled tensors (grids of numbers) whose first size is <code>max_loras</code>, one for A (${code('vStackA')}) and one for B (${code('vStackB')}). Two settings fix the size: ${raw(CMD.maxLoras)} (the config comment: "${say('vMaxLoras')}") and ${raw(CMD.maxRank)}. The defaults are ${code('vMaxLorasDefault')} and ${code('vRankDefault')}. The bytes: ${raw(FORMULA.slot)}.</p>`,
      `<p>Every slot is as big as a rank-<code>max_lora_rank</code> adapter, whatever it holds. A rank-${FLEET.smallRank} adapter in a rank-${FLEET.bigRank} slot leaves ${pct(s.waste, 1)} of the slot empty. The docs say: "${say('vRankTip')}." Set it to the largest rank you serve.</p>`,
      `<p>The slots come out of the KV cache's room. Qwen3-8B on one H100: weights ${fmtGB(s.w8, 1)}, so at most ${fmtGB(s.pool8, 1)} for the KV cache (an upper bound, ${pct(s.util, 0)} of the card, no reserve taken off). If we let the slots take a tenth of that pool (our choice), it holds ${s.sizes[1].fitTenth} slots of rank ${s.sizes[1].r}, or ${s.sizes[3].fitTenth} of rank ${s.sizes[3].r}.</p>`,
    ],
    callout: { kind: 'warn', text: 'Slots are reserved at the largest rank and come out of KV cache room. Set max_lora_rank no higher than you serve.' },
    changes: [['-', `${tok(s.slots[3].tokens)} KV tokens at ${s.slots[3].ml} × ${s.slots[3].mr}`]],
    metrics: chips('max_loras × rank', `${fmtGB(s.slots[3].bytes, 1)} at ${s.slots[3].ml} × ${s.slots[3].mr}`, 'less room for chats'),
    scene: () => tableCard('Slots beside the KV pool, Qwen3-8B', [['slots × rank', 14, 'start'], ['GB', 230, 'end'], ['of pool', 406, 'end']],
      s.slots.map((x) => [`${x.ml} × ${x.mr}`, x.gb.toFixed(2), pct(x.share, 1)]), 'slots cost cache', 3),
  },
  {
    short: 'Admission', chapter: 'concept', title: 'Admission: the limit counts different adapters',
    body: [
      `<p>${raw(CMD.maxLoras)} is a limit on the batch, not on how many adapters you own. The scheduler checks it for each waiting request: ${code('vRule')}. If the batch already holds that many different adapters and this request's adapter is not one of them, it waits: "${say('vSkip')}" Requests for adapters already in the batch ride along.</p>`,
      `<p>Our toy shows the effect. ${ADM.queue} requests wait; the batch has room for ${ADM.cap}; there are ${ADM.adapters} adapters. In the <b>skewed</b> queue ${ADM.hotPct} percent of requests go to ${ADM.hot} popular adapters; in the <b>spread</b> queue every adapter is equally likely. The toy fills the batch in queue order. With max_loras ${adm('skewed', 1).limit}, the skewed queue admits ${adm('skewed', 1).admitted} of ${ADM.cap} and the spread queue ${adm('spread', 1).admitted}. With max_loras ${adm('skewed', 0).limit}: ${adm('skewed', 0).admitted} and ${adm('spread', 0).admitted}. Seeded random numbers, a toy of the rule only: vLLM's real scheduler also has token and request limits.</p>`,
      `<p>The lesson: one busy adapter is cheap to serve, and a long tail of rare adapters queues behind the limit.</p>`,
    ],
    callout: { kind: 'insight', text: 'max_loras caps different adapters per step. Skewed traffic fills batches; spread-out traffic waits.' },
    changes: [['+', 'a limit on different adapters per step']],
    metrics: chips('scheduler rule', `${adm('spread', 1).admitted} of ${ADM.cap} (spread)`, `${adm('skewed', 1).admitted} of ${ADM.cap} (skewed)`),
    scene: () => barsCard(`Admitted of ${ADM.cap} (our toy)`, [
      { label: `skewed, ${adm('skewed', 0).limit}`, v: adm('skewed', 0).admitted, text: String(adm('skewed', 0).admitted), color: COL.hit },
      { label: `skewed, ${adm('skewed', 1).limit}`, v: adm('skewed', 1).admitted, text: String(adm('skewed', 1).admitted), color: COL.hit },
      { label: `spread, ${adm('spread', 0).limit}`, v: adm('spread', 0).admitted, text: String(adm('spread', 0).admitted), color: COL.changed },
      { label: `spread, ${adm('spread', 1).limit}`, v: adm('spread', 1).admitted, text: String(adm('spread', 1).admitted), color: COL.changed },
    ], 'few adapters fill the batch'),
  },
  {
    short: 'The rest', chapter: 'concept', title: 'Where the other adapters wait',
    body: [
      `<p>You will own far more adapters than slots. Our reading: vLLM keeps three tiers: GPU slots (${raw(CMD.maxLoras)}), host memory (${raw(CMD.maxCpu)}: "${say('vCpu')}") and disk or an object store for the rest. The code: "${say('vLru')}" (LRU: least recently used first).</p>`,
      `<p>How many fit in host memory? One ${SETUP.aws} (AWS's instance table) has ${fmtInt(FLEET.hostGiB)} GiB of host memory and ${FLEET.hostGpus} H100 GPUs, so ${fmtInt(s.hostGiB)} GiB each if the engines share it evenly. A tenth of that, ${fmtGB(s.hostGB * 1e9, 1)}, is our assumption for adapters. The table counts what fits (our arithmetic, one engine per GPU).</p>`,
      `<p>New adapters can arrive while the server runs, with ${raw(CMD.runtime)}, ${raw(CMD.load)} and ${raw(CMD.unload)} (as documented; not run by us).</p>`,
      `<p>S-LoRA (a ${YEAR} paper, tested on ${SETUP.slora}) takes another route: "${say('sUnified')}" In its words, "${say('sPages')}." It also looks ahead: "${say('sPrefetch')}." Our reading of vLLM's slot code: its slots are fixed, not shared with the KV cache like that. S-LoRA's own headline: "${say('sFour')}" Its vLLM baseline was a plain setup: "${say('sBaseline')}" That is not vLLM ${VERSION}.</p>`,
    ],
    callout: { kind: 'tip', text: 'Three tiers: GPU slots for the batch, host memory for recent adapters, disk for the long tail.' },
    changes: [['+', 'host cache of adapters']],
    metrics: chips('GPU, host, disk', `${tok(s.host[0].n)} rank ${s.host[0].r} in host share`, 'a long tail of adapters'),
    scene: () => tableCard('Adapters in a tenth of one GPU\'s host share', [['model, rank', 14, 'start'], ['MB each', 250, 'end'], ['fit', 406, 'end']],
      s.host.map((x) => [`${x.model.replace('Qwen3-', '')}, ${x.r}`, x.mb.toFixed(0), fmtInt(x.n)]), 'the host holds the tail', 0),
  },
  {
    short: 'Cost per step', chapter: 'concept', title: 'What many adapters cost per step',
    body: [
      `<p>A decode step reads all the weights (lesson 5.3). For Qwen3-8B that floor is ${fmtMs(s.base8Ms)}. Each different adapter in the batch is one more thing to read: rank ${s.r} adds ${fmtMs(s.adapter8Ms, 3)}. Floor: ${raw(FORMULA.floor)}. We ignore the KV cache here, so real steps are longer, and we count each adapter once (we assume each adapter's matrices are read once per step). Floors by our model.</p>`,
      `<p>One busy adapter adds ${pct(s.floor8[0].over, 1)}. ${s.floor8[1].n} different adapters add ${pct(s.floor8[1].over, 1)}; ${s.floor8[3].n} add ${pct(s.floor8[3].over, 1)}; ${s.floor8[4].n} add ${pct(s.floor8[4].over, 1)}. That is one reason max_loras is a limit and not infinity.</p>`,
      `<p>Punica measured "negligible performance differences" between one adapter and many in a batch (${SETUP.punica}, authors' kernel). A floor of a few percent for a handful of adapters does not contradict that. Neither number is a measurement of ours, and vLLM's kernels are not Punica's.</p>`,
    ],
    callout: { kind: 'insight', text: 'Each different adapter in a batch adds its bytes to the step. Few different adapters keep it cheap.' },
    changes: [['+', `${pct(s.floor8[1].over, 1)} more at ${s.floor8[1].n} adapters`]],
    metrics: chips('decode floor', `${fmtMs(s.floor8[1].s)} at ${s.floor8[1].n} adapters`, `${fmtMs(s.base8Ms)} base alone`),
    scene: () => barsCard('Decode floor, Qwen3-8B', [
      { label: 'base alone', v: s.base8Ms, text: fmtMs(s.base8Ms), color: COL.own },
      ...[0, 1, 3, 4].map((i) => ({ label: `${s.floor8[i].n} ${s.floor8[i].n === s.floor8[0].n ? 'adapter' : 'adapters'}`, v: s.floor8[i].s, text: fmtMs(s.floor8[i].s), color: i < 2 ? COL.hit : COL.mixed })),
    ], 'few adapters, small cost'),
  },
  {
    short: 'Big base', chapter: 'concept', title: 'A bigger base leaves less room',
    body: [
      `<p>Qwen3-32B has ${fmtGB(s.w32, 1)} of weights (config and index read from the saved files). On one H100 that leaves at most ${fmtGB(big.pool1GB * 1e9, 1)} for the KV cache, ${tok(big.pool1Tokens)} tokens. Its rank-${s.r} adapter is ${fmtMB(s.a32, 0)}. ${big.one.ml} slots of rank ${big.one.mr} take ${fmtGB(big.one.bytes, 2)}: ${pct(big.one.share, 1)} of that pool. One slot of rank ${big.oneBig.mr} takes ${pct(big.oneBig.share, 1)}.</p>`,
      `<p>Two H100 cards with tensor parallelism (lesson 5.38) leave ${fmtGB(big.pool2GB * 1e9, 1)}, ${tok(big.pool2Tokens)} tokens. The same ${big.two.ml} slots of rank ${big.two.mr} then take ${pct(big.two.share, 1)}. We count the slots as a total over both cards: a config comment says "${say('vFull')}" so our reading is that per-card use falls between half and all of it.</p>`,
      `<p>The merged way for this model: ${s.N} copies are ${fmtTB(big.mergedTB * 1e12, 2)}. ${s.N} adapters of rank ${s.r} are ${fmtGB(big.adaptersGB * 1e9, 1)}. All upper bounds, no reserve taken off.</p>`,
    ],
    callout: { kind: 'tip', text: 'On a big base, slots are cheap only if the pool is big. Check the pool before you set max_loras.' },
    changes: [['~', 'one card is tight; two cards leave room']],
    metrics: chips('Qwen3-32B', `${pct(big.one.share, 1)} of one card's pool`, `${pct(big.two.share, 1)} on two cards`),
    scene: () => tableCard('Qwen3-32B: slots against the pool', [['setup', 14, 'start'], ['pool GB', 250, 'end'], ['slots', 406, 'end']], [
      ['one H100', big.pool1GB.toFixed(1), pct(big.one.share, 1)],
      ['two H100', big.pool2GB.toFixed(1), pct(big.two.share, 1)],
    ], 'bigger base, tighter pool', 0),
  },
  {
    short: 'The fleet', chapter: 'concept', title: 'The fleet: which replica has the adapter',
    body: [
      `<p>With many replicas, a request should land where its adapter already is. (Routing in general is lesson 5.43; loading a file onto a new replica is lesson 5.45; the platform objects are lesson 5.45a.)</p>`,
      `<p>The llm-d scheduler's affinity scorer: "${say('affWhat')}" It scores each replica (the README says "endpoint"): ${TIERS.map((x) => `${x.score} means ${x.meaning}`).join('; ')}. Two honest notes from its README: "${say('affIdle')}" and "${say('affTier')}"</p>`,
      `<p>A second scorer, the residency scorer, tracks which adapters sit on the GPU and in host memory. Its README: "${say('resWhen')}." AIBrix takes the loading side: "${say('aibrixWhy')}" It registers each adapter on matching pods through a controller. We read these pages; we ran none of them.</p>`,
    ],
    callout: { kind: 'tip', text: 'Route by adapter where you can, and let a controller put adapters on the replicas that need them.' },
    changes: [['+', 'routing that knows adapters']],
    metrics: chips('router and controller', 'a score per replica', 'fewer adapter loads'),
    scene: () => tableCard('llm-d lora-affinity-scorer', [['score', 14, 'start'], ['replica state', 406, 'end']], TIERS.map((x) => [x.score, x.short]), 'send it where it is', 0),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What to set, in order',
    body: [
      `<p>One: start with ${raw(CMD.enable)} and name each adapter (${raw(CMD.modules)}), or send a ${raw(CMD.request)} from Python. Two: set ${raw(CMD.maxLoras)} to the number of different adapters you expect in one step, ${raw(CMD.maxRank)} to the largest rank you serve, and ${raw(CMD.maxCpu)} above ${raw(CMD.maxLoras)} so recent adapters wait in host memory. Three: keep adapters small, with fewer layers or lower rank if your own quality test allows. Four: route requests to replicas that have their adapter.</p>`,
      `<p>What it buys: ${s.N} variants for ${fmtGB(s.apartBytes, 1)} of weights, not ${fmtGB(s.mergedBytes, 0)}. What it costs: slot memory taken from the KV cache, a limit on different adapters per step, and a little more reading per step. What it does not do: make a bad adapter good. Whether rank ${s.r} is enough for your task is lesson 8.7's question.</p>`,
      `<p>Not shown here, for lack of a saved source: a measured vLLM multi-adapter run on Qwen3, and a measured adapter load time. Next: what a token really costs (lesson 5.47).</p>`,
    ],
    callout: { kind: 'tip', text: 'Enable LoRA, size the slots to the traffic, keep ranks small, route by adapter.' },
    changes: [['+', 'one base, many customers']],
    metrics: chips('one base, many adapters', 'slots, host cache', `${fmtGB(s.apartBytes, 1)} for ${s.N} variants`),
    scene: () => textCard('Many adapters, one base', [
      'one copy of the base weights',
      'slots: max_loras, max_lora_rank',
      'host cache: max_cpu_loras',
      'route by adapter',
    ], 'size slots to traffic'),
  },
];

export const lesson = {
  id: 'lora', number: '5.46', track: 'Track 5: Inference engineering', section: 'H. The fleet',
  title: 'Many LoRA adapters on one GPU',
  summary: `How to serve a hundred fine-tuned variants from one copy of the base weights: adapter size, shrink and expand kernels, slots, the batch limit and where the rest wait, in vLLM ${VERSION}.`,
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '5.47 What a token really costs', nextHref: '#/5.47/1',
  metrics: [{ key: 'what', label: 'What' }, { key: 'size', label: 'Costs' }, { key: 'gives', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What an adapter is and how big', step: 4 },
    { text: 'How one batch mixes adapters', step: 5 },
    { text: 'What slots and max_loras cost', step: 8 },
    { text: 'Where the other adapters wait', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./lora.py', import.meta.url), 'Adapter size for Qwen3-8B, the slot memory, the decode floor, the admission toy and the kept-apart toy. Change the rank, the slot counts or the queue and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/lora/math.js'),
  },
};
