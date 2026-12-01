// Lesson 6.10: Context parallelism. Every fact comes from ./math.js; no number is typed here
// (tests/check-t6-context-parallelism.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, DEMO, N, LINK_GBPS, S, KS, GPU, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, gb, mb, ms, times, pct, f4,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const [r1, r2, r4, r8] = s.rows, d = s.demo, imb = s.imbalance, ring = s.ring;
const metric = (v, sub) => ({ v, tone: '', sub });
const chips = (a, b, c) => ({ splits: metric(a, 'what it splits'), moves: metric(b, 'what it moves'), gives: metric(c, 'what you get') });
const T3 = (a, b, c) => [[a, 14, 'start'], [b, 230, 'end'], [c, 406, 'end']];
const T4 = (a, b, c, e) => [[a, 14, 'start'], [b, 170, 'end'], [c, 290, 'end'], [e, 406, 'end']];
const K = `${KS}K`;

const steps = [
  {
    short: 'The wall', chapter: 'problem', title: `One sequence of ${K} tokens, and activations that grow with it`,
    body: [
      `<p>Some training runs feed the model very long documents: one <b>sequence</b> (one run of tokens the model reads as a whole) of ${EXPR.tokens}. Our example is Qwen3-8B on the ${N} H100 of one node. Lesson 6.5 already shards the model states, so they take ${gb(s.states)} GB per GPU (our arithmetic).</p>`,
      `<p><b>Activations</b> (lesson 3.4) are the numbers the forward pass saves for the backward pass. They grow with length: "${say('upKeep')}". A stored attention score table would grow with the square of the length: ${(s.perLayer.score / 1e12).toFixed(2)} TB per layer at this length (our arithmetic). FlashAttention (lesson 3.6) never stores it, "${say('upFlash')}", so only the straight-line growth is left.</p>`,
      `<p>That straight-line part is still ${gb(r1.keepAll)} GB on one GPU if every layer keeps its activations, against ${GPU.gb} GB of memory (our arithmetic, lesson 3.4's count). Adding data-parallel GPUs (lesson 6.2) does not help: each GPU takes its own sequence, so each still holds a whole one. This lesson asks how to split one sequence over several GPUs.</p>`,
    ],
    callout: { kind: 'insight', text: 'Data parallel gives each GPU its own sequence; a very long sequence needs its tokens shared out instead.' },
    changes: [['+', `${gb(r1.keepAll)} GB of activations`]], metrics: chips('nothing yet', 'nothing yet', `${gb(r1.keepAll)} GB to hold`),
    scene: () => barsCard('Activations, one sequence on one GPU', [
      { label: 'keep all', v: r1.keepAll, text: `${gb(r1.keepAll)} GB`, color: COL.changed },
      { label: 'recompute', v: r1.full, text: `${gb(r1.full)} GB`, color: COL.hit },
      { label: GPU.name, v: s.card, text: `${gb(s.card)} GB`, color: COL.hit },
    ], 'our arithmetic'),
  },
  {
    short: 'The idea', chapter: 'concept', title: 'Cut the sequence into pieces, one piece per GPU',
    body: [
      `<p><b>Context parallelism</b> (CP) cuts the sequence along its length. Llama 3's report: "${say('llamaCp')}" and "${say('llamaSeq')}" Each GPU in the group is a <b>CP rank</b>.</p>`,
      `<p>Most of a layer works on one token at a time: the projections, the norms and the MLP. Our reading of the layer structure: each rank can do those on its own tokens with no help. So its activations fall with its share of the tokens: ${FORMULA.act}.</p>`,
      `<p>For ${N} ranks each GPU holds ${fmtInt(r8.tokens)} tokens instead of ${fmtInt(S)}, and ${gb(r8.keepAll)} GB instead of ${gb(r1.keepAll)} GB with every layer kept. Only attention breaks the pattern, as the next step shows.</p>`,
    ],
    callout: { kind: 'insight', text: 'Per-token work needs no talking between ranks, so activations shrink in step with the number of ranks.' },
    changes: [['+', 'one sequence, several GPUs']], metrics: chips('the tokens', 'see attention', `÷ ${N} activations`),
    scene: () => tableCard('Tokens and activations per GPU', T4('CP', 'tokens', 'keep all', 'recompute'),
      s.rows.map((r) => [String(r.cp), fmtInt(r.tokens), `${gb(r.keepAll)} GB`, `${gb(r.full)} GB`]), 'divide by CP', 3),
  },
  {
    short: 'Attention', chapter: 'concept', title: 'Attention is the catch: every token looks at earlier tokens',
    body: [
      `<p>Each token's <b>query</b> (Q) is compared with the <b>keys</b> (K) of earlier tokens, and the answer mixes their <b>values</b> (V) (lesson 2.4). The Ultra-Scale Playbook: "${say('upAll')}". With the sequence cut up, those keys and values live on other ranks.</p>`,
      `<p>The rule that decides what moves: the queries stay, the keys and values travel. Grouped-query attention (lesson 2.13) helps. Qwen3-8B has few key-value heads, so per token and per layer, K and V together are ${EXPR.kv}, and Q is ${EXPR.q}: Q is ${times(s.tok.ratio, 1)} bigger (our arithmetic from the config).</p>`,
    ],
    callout: { kind: 'tip', text: 'Move the small tensors (keys and values) and leave the large one (queries) where it is.' },
    changes: [['+', 'keys and values move between ranks']], metrics: chips('queries stay', `${s.tok.kv} bytes per token`, 'a small message'),
    scene: () => tableCard('Bytes per token, per layer', T3('tensor', 'bytes', 'vs Q'),
      [['query (Q)', String(s.tok.q), times(1, 1)], ['key + value', String(s.tok.kv), times(s.tok.kv / s.tok.q, 1)]], 'small to move', 1),
  },
  {
    short: 'Gather', chapter: 'concept', title: 'Way one: gather every key and value, then compute',
    body: [
      `<p>The simplest way: every rank collects all keys and values, then attends with its own queries. Llama 3 used this: "${say('llamaGather')}" An <b>all-gather</b> (lesson 4.3) gives every rank everyone's piece.</p>`,
      `<p>Why they chose it: "${say('llamaMask')}" and "${say('llamaGqa')}" The mask part matters because training data is often packed with document masks (lesson 2.7).</p>`,
      `<p>Our arithmetic for one layer, forward only, at ${N} ranks: each rank receives ${mb(s.gather.bytes)} MB, which takes ${ms(s.gather.s)} at our round link figure of ${LINK_GBPS} GB/s (lesson 4.1). Its attention work is ${ms(s.flops.s)} at the dense peak of ${s.peakTF} TFLOP/s (lesson 3.10). So the gather is ${pct(s.gather.share)} of the attention time. It shrinks as the sequence grows, because attention work grows with the square and the data only with the length.</p>`,
    ],
    callout: { kind: 'warn', text: 'The gather waits before attention starts; it is cheap only when the sequence is long enough.' },
    changes: [['+', 'one all-gather of K and V per layer']], metrics: chips('queries stay', `${mb(s.gather.bytes)} MB per layer`, `${pct(s.gather.share)} of attention`),
    scene: () => tableCard('Gather against attention, per layer', T4('tokens', 'gather', 'attention', 'ratio'),
      s.byLen.map((x) => [fmtInt(x.s), `${x.gms.toFixed(2)} ms`, `${x.cms.toFixed(2)} ms`, pct(x.share)]), 'shrinks with length', 2),
  },
  {
    short: 'Ring', chapter: 'concept', title: 'Way two: pass the blocks around a ring',
    body: [
      `<p>The ring never holds everything. Ring Attention: "${say('ringSend')}" So each rank sees every key-value block once, one at a time.</p>`,
      `<p>That works because the order does not matter: "${say('ringOrder')}" Each block's result is merged with the running one using the running softmax of FlashAttention (lesson 3.6); the Playbook says "${say('upOnline')}" A block that lies wholly after the rank's queries is skipped, since the mask hides it.</p>`,
      `<p>The sending hides behind compute when: "${say('ringCond')}" Our arithmetic at ${N} ranks: a block of ${fmtInt(ring.c)} tokens takes ${ms(ring.sendS)} to send and ${ms(ring.calcS)} to compute, ${times(ring.ratio, 1)} longer. Blocks above about ${fmtInt(Math.ceil(ring.breakEven))} tokens hide the send (${FORMULA.breakEven}).</p>`,
    ],
    callout: { kind: 'insight', text: 'Compute per block grows with the square of the block and the transfer only with the block, so long blocks hide the transfer.' },
    changes: [['+', 'send the next block while computing this one']], metrics: chips('queries stay', `${mb(ring.bytes)} MB per step`, `${times(ring.ratio, 1)} slack`),
    scene: () => barsCard(`One ring step at CP ${N}`, [
      { label: 'send', v: ring.sendS, text: ms(ring.sendS), color: COL.hit },
      { label: 'compute', v: ring.calcS, text: ms(ring.calcS), color: COL.changed },
    ], 'compute hides send'),
  },
  {
    short: 'Check', chapter: 'concept', title: 'A small run: both ways give the same answer as plain attention',
    body: [
      `<p>The Python cell runs ${DEMO.s} tokens on ${DEMO.cp} ranks with a head of ${DEMO.d} numbers and fixed random values. It computes plain causal attention, then the ring with running-softmax merging, then the gather with the zig-zag split of the next steps.</p>`,
      `<p>Result: the ring's largest difference from plain is below one trillionth, and so is the gather's. The ring skipped ${d.skipped} of its ${d.steps} block steps because those blocks lie in the future. The first values of the first ${DEMO.show} tokens are ${d.first.join(', ')} (ours, not from any GPU).</p>`,
      `<p>So splitting changes where the work happens, not the result. The next two steps are about whether the work is even.</p>`,
    ],
    callout: { kind: 'tip', text: 'A toy that matches plain attention to many digits is the cheapest check before trusting a split on a cluster.' },
    changes: [['+', 'ring and gather match plain attention']], metrics: chips('queries stay', 'K and V blocks', `${d.skipped} of ${d.steps} skipped`),
    scene: () => textCard('Toy run (ours)', [
      `${DEMO.s} tokens, ${DEMO.cp} ranks`,
      `ring matches plain: ${d.ringOk}`,
      `gather matches plain: ${d.zigOk}`,
      `skipped steps: ${d.skipped} of ${d.steps}`,
    ], 'same answer'),
  },
  {
    short: 'Imbalance', chapter: 'concept', title: 'The causal mask makes neighbours uneven',
    body: [
      `<p>A token sees only earlier tokens: the first sees one key, the second two, and so on. Cut the sequence into plain neighbouring blocks and the last block has far more to do than the first. Meta's inference paper: "${say('metaImbalance')}"</p>`,
      `<p>Count the (query, key) pairs each rank handles. In the toy: ${d.cpairs.join(', ')}. The busiest has ${times(d.cRatio)} the mean. At ${fmtInt(S)} tokens on ${N} ranks the busiest has ${times(imb.contig.ratio)} the mean (our arithmetic). Our reading: every layer ends in a step all ranks must reach together, so the busiest rank sets the pace and the others wait.</p>`,
    ],
    callout: { kind: 'warn', text: 'With a causal mask, equal blocks of neighbours give unequal work; the last rank does the most.' },
    changes: [['-', `${pct(s.idle)} of attention time idle (ours)`]], metrics: chips('neighbouring blocks', 'same data', `${times(imb.contig.ratio)} busiest`),
    scene: () => barsCard('Pairs per rank, toy (ours)', d.cpairs.map((v, i) => ({ label: `rank ${i}`, v, text: String(v), color: i === d.cpairs.length - 1 ? COL.changed : COL.hit })), 'last rank busiest'),
  },
  {
    short: 'Zig-zag', chapter: 'concept', title: 'Zig-zag: give each rank an early piece and a late piece',
    body: [
      `<p>The fix, in Llama 3's words: "${say('llamaChunks')}" Cut the sequence into twice as many chunks as ranks, then pair them from the two ends: ${FORMULA.zig}. Meta's inference paper says the same: "${say('metaPair')}".</p>`,
      `<p>An early chunk is cheap and its partner is dear, so each rank's sum is the same. In the toy every rank handles ${d.zpairs[0]} pairs, a busiest-to-mean ratio of ${times(d.zRatio)}. At ${fmtInt(S)} tokens it is also ${times(imb.zig.ratio)}: the counting works out exactly for any size (our arithmetic).</p>`,
    ],
    callout: { kind: 'insight', text: 'Pairing the first chunk with the last, the second with the one before it, and so on makes the causal work equal on every rank.' },
    changes: [['+', 'two chunks per rank, early and late']], metrics: chips('chunks, paired', 'same data', `${times(imb.zig.ratio)} busiest`),
    scene: () => tableCard('Pairs per rank, toy (ours)', T3('rank', 'neighbours', 'zig-zag'),
      d.cpairs.map((v, i) => [String(i), String(v), String(d.zpairs[i])]), 'every rank equal', 0),
  },
  {
    short: 'Memory', chapter: 'concept', title: 'What it buys in memory',
    body: [
      `<p>Our arithmetic with lesson 3.4's count and the sharded states of lesson 6.5 (${gb(s.states)} GB per GPU). With every layer keeping its activations, ${N} GPUs are not enough for ${K} tokens: it needs at least ${s.minKeep} GPUs' worth of splitting. With full recompute (lesson 3.4, keep each layer's input and redo one layer at a time) one GPU already holds ${gb(r1.full)} GB. That fits in our count, but the count leaves out the logits and buffers, so treat it as tight.</p>`,
      `<p>The longest sequence that fits with full recompute is about ${fmtInt(r1.longest)} tokens on one GPU and ${fmtInt(r8.longest)} with ${N} ranks (our arithmetic, same caveats). The gain is length: eight times as many tokens for the same memory per GPU.</p>`,
    ],
    callout: { kind: 'tip', text: 'Context parallel buys sequence length, in proportion to the ranks.' },
    changes: [['+', `${fmtInt(r8.longest)} tokens fit on ${N} ranks`]], metrics: chips('activations', 'K and V each layer', `${times(r8.longest / r1.longest, 0)} longer`),
    scene: () => barsCard('Longest sequence that fits (ours)', s.rows.map((r) => ({ label: `CP ${r.cp}`, v: r.longest, text: fmtInt(r.longest), color: COL.hit })), 'grows with ranks'),
  },
  {
    short: 'Limits', chapter: 'concept', title: 'What it does not cover, and where it sits',
    body: [
      `<p>Context parallelism cuts activations and attention work. It does not shard the model states: each rank still needs the weights, the gradients and the optimizer state, so lesson 6.5 still applies. Our reading: every rank computes the loss for different tokens, so the weight gradients from the ranks must be added together, as in data parallel (lesson 6.2).</p>`,
      `<p>Where it runs: Llama 3 orders its dimensions "${say('llamaOrder')}", with the dimension that needs the most bandwidth and lowest latency innermost. TP is tensor parallel, CP is context parallel, PP is pipeline parallel and DP is data parallel. Our reading: key-value traffic happens in every layer, so keep the CP group on the fastest links. This lesson counted forward traffic only and did not count the backward pass.</p>`,
      `<p>Do not mix it up with sequence parallelism (lesson 6.8), which splits only the parts that tensor parallelism leaves whole. The Playbook calls the two apart; context parallelism "can be used independently".</p>`,
    ],
    callout: { kind: 'warn', text: 'Model states are not sharded by context parallelism; the traffic counted here is forward only.' },
    changes: [['~', 'model states still need lesson 6.5']], metrics: chips('activations only', 'forward counted only', 'plan the network'),
    scene: () => textCard('Order of parallel dimensions', ['tensor (innermost)', 'context', 'pipeline', 'data (outermost)'], 'Llama 3 order'),
  },
  {
    short: 'Decide', chapter: 'result', title: 'When to use it, and what to read next',
    body: [
      `<p>Reach for context parallelism when the sequence is the problem: shorter sequences train fine, long ones run out of memory even with sharded states and recompute. Pick the number of ranks so each holds a slice that fits, use the zig-zag split for a causal mask, and start with the gather unless your engine offers the ring.</p>`,
      `<p>Check the gain with one measurement: peak memory per GPU at full length should fall roughly in step with the ranks. We ran no GPU here, so every number in this lesson is our arithmetic, a toy or a quote.</p>`,
      `<p>Next: expert parallelism in training (lesson 6.11).</p>`,
    ],
    callout: { kind: 'tip', text: 'Use it for length, balance it with zig-zag, and measure peak memory per GPU to confirm.' },
    changes: [['+', 'sequence length across GPUs']], metrics: chips('the sequence', 'K and V per layer', `${fmtInt(r8.longest)} tokens`),
    scene: () => textCard('Context parallelism in one view', ['cut the tokens, one piece per GPU', 'queries stay, keys and values move', 'gather them, or pass them round a ring', 'zig-zag pairs keep the work equal'], 'length across GPUs'),
  },
];

export const lesson = {
  id: 't6-context-parallelism', number: '6.10', track: 'Track 6: Distributed training', section: 'Lessons',
  title: 'Context parallelism',
  summary: `How to split one ${K}-token sequence over ${N} GPUs: what moves, how the ring and the gather differ, and how zig-zag balances the causal mask.`,
  minutes: 15, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '6.11 Expert parallel in training', nextHref: '#/6.11/1',
  metrics: [{ key: 'splits', label: 'Splits' }, { key: 'moves', label: 'Moves' }, { key: 'gives', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why attention needs keys and values from other ranks', step: 3 },
    { text: 'Gather against ring, and when the ring hides its sending', step: 5 },
    { text: 'Why the causal mask is uneven and how zig-zag fixes it', step: 8 },
    { text: 'What it buys in memory and what it leaves alone', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t6-context-parallelism.py', import.meta.url), 'Activation memory per GPU, the traffic of keys and values, the ring step, and a toy that checks the ring and the zig-zag split give the same answer as plain attention. Change the number of ranks or tokens and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t6-context-parallelism/math.js'),
  },
};
