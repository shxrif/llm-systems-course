// Lesson 6.10, "Context parallelism": the single source of truth for every fact and number.
// Facts: the saved files under sources/t6-context-parallelism/ (README.txt says where each came from), earlier saved files named there, and the Qwen3-8B config.
// tests/check-t6-context-parallelism.mjs finds every quote below, word for word, in its saved file.
import { SHAPE } from '../t3-activations-recompute/math.js';
import { PEAK, DIMS } from '../t3-mfu/math.js';
import { QW, GPU, B, fmtInt } from '../t3-bytes-training/math.js';
import { N, LINK_GBPS, RNG } from '../t4-ring-allreduce/math.js';
import { story as story65 } from '../t6-zero-stages/math.js';

export { fmtInt, N, LINK_GBPS, RNG, QW, GPU, B, SHAPE };
export const CHECKED = '1 Dec 2026';
const MG = 'multigpu/', UP = 't1-batches-noise-accumulatio/ultrascale-playbook.txt';
const LL = MG + 'arxiv-2407.21783.txt', RG = MG + 'arxiv-2310.01889.txt', MP = MG + 'arxiv-2411.01783.txt';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  llamaCp: ['We utilize context parallelism (CP) to improve memory efficiency when scaling the context length of Llama 3 and enable training on extremely long sequences up to 128K in length.', LL],
  llamaSeq: ['In CP, we partition across the sequence dimension', LL],
  llamaChunks: ['so each CP rank receives two chunks for better load balancing.', LL],
  llamaGather: ['our CP implementation adopts an all-gather based method where we first all-gather the key (K) and value (V) tensors, and then compute attention output for the local query (Q) tensor chunk.', LL],
  llamaMask: ['it is easier and more flexible to support different types of attention masks in all-gather based CP attention, such as the document mask', LL],
  llamaGqa: ['the exposed all-gather latency is small as the communicated K and V tensors are much smaller than Q tensor due to the use of GQA', LL],
  llamaOrder: ['we place parallelism dimensions in the order of [TP, CP, PP, DP]', LL],
  ringSend: ['each device sends a copy of its key-value blocks being used for blockwise computation to the next device in the ring, while simultaneously receiving key-value blocks from the previous one.', RG],
  ringCond: ['As long as block computations take longer than block transfers, overlapping these processes results in no added overhead compared to standard transformers.', RG],
  ringOrder: ['the results are invariant to the ordering of these blockwise computations', RG],
  metaImbalance: ['Naively partitioning all tokens evenly over CP ranks in the order of the original sequence results in imbalanced compute over different CP ranks.', MP],
  metaPair: ['and have each CP rank i take two chunks', MP],
  upKeep: ['we still need to hold in memory some activations at the layer boundaries, which scale linearly with sequence length', UP],
  upAll: ['In the attention module, each token needs to access key/value pairs from all other sequence tokens', UP],
  upOnline: ['both techniques rely on online softmax computation to reduce memory usage.', UP],
  upFlash: ['by recomputing attention scores and matrices in the backward pass instead of storing them', UP],
  h100: ['BFLOAT16 Tensor Core * 1,979 teraFLOPS', 't3-bytes-training/nvidia-h100.txt'],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  llama3: { label: 'Dubey et al. (Meta), The Llama 3 Herd of Models (arXiv 2407.21783), the context parallelism paragraph', url: 'https://arxiv.org/abs/2407.21783' },
  ring: { label: 'Liu, Zaharia, Abbeel, Ring Attention with Blockwise Transformers for Near-Infinite Context (arXiv 2310.01889)', url: 'https://arxiv.org/abs/2310.01889' },
  meta: { label: 'Yang et al. (Meta), Context Parallelism for Scalable Million-Token Inference (arXiv 2411.01783)', url: 'https://arxiv.org/abs/2411.01783' },
  ultrascale: { label: 'Hugging Face, The Ultra-Scale Playbook (context parallelism section)', url: 'https://huggingface.co/spaces/nanotron/ultrascale-playbook' },
  h100: { label: 'NVIDIA H100 Tensor Core GPU page (H100 SXM column)', url: 'https://www.nvidia.com/en-us/data-center/h100/' },
  qwenConfig: { label: 'Qwen3-8B config.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
};

// ---- the running example: Qwen3-8B on the eight H100 of one node, one sequence of 128K tokens ----------------------------------
// 128K is read as 128 x 1,024 tokens (our reading of the Llama 3 paper's "128K"). Batch of one sequence.
export const S = 131072, CPS = [1, 2, 4, 8];
export const KS = 128;                                                   // the thousand-step in "128K": S / 1,024
const { h: HID, a: HEADS, L } = SHAPE, KV = DIMS.kvHeads, HD = DIMS.headDim;
export const DIM = { hidden: HID, heads: HEADS, kv: KV, hd: HD, layers: L };
const BASE = 34, KEEP = 2;                                               // lesson 3.4: bytes per layer = 34 x s x b x h (scores left out); a recomputed layer keeps 2 x s x b x h
export const ACT = { base: BASE, keep: KEEP };

// Bytes of activations per GPU for `tokens` tokens on that GPU (paper count of lesson 3.4, no model parallelism; the s-squared score term is
// left out because FlashAttention does not store it, lesson 3.6). keepAll: every layer's activations kept. full: one input per layer + one layer redone.
export const actBytes = (tokens) => ({ keepAll: L * BASE * tokens * HID, full: L * KEEP * tokens * HID + BASE * tokens * HID });
export const scoreBytes = (s) => 5 * HEADS * s * s;                       // the term FlashAttention leaves out, per layer, batch one (lesson 3.4)

// Attention work. Forward, causal, per layer: 4 x s x s x (heads x head size) FLOPs for both matmuls, half of it because of the mask.
const DQ = HEADS * HD;
export const attnFlops = (s) => 2 * s * s * DQ;                           // causal forward, per layer, whole sequence
export const blockFlops = (c) => 4 * c * c * DQ;                          // one query block against one earlier key block, nothing masked
export const KV_TOK = 2 * KV * HD * B.bf16, Q_TOK = DQ * B.bf16;           // bytes per token per layer: K and V, and Q
const BW = LINK_GBPS * 1e9;

// ---- who does how many (query, key) pairs: the causal mask, counted ---------------------------------------------------------
export const pairsContiguous = (s, cp, r) => { const c = s / cp; return c * (r * c) + c * (c + 1) / 2; };
const chunkPairs = (m, j) => m * (j * m) + m * (m + 1) / 2;
export const pairsZigzag = (s, cp, r) => { const m = s / (2 * cp); return chunkPairs(m, r) + chunkPairs(m, 2 * cp - 1 - r); };
export const balance = (f, s, cp) => { const v = Array.from({ length: cp }, (_, r) => f(s, cp, r)), mean = v.reduce((a, b) => a + b, 0) / cp; return { v, mean, max: Math.max(...v), ratio: Math.max(...v) / mean }; };

export function story() {
  const z = story65(), states = z.rows[3].total, card = z.card, cpMax = N;
  const rows = CPS.map((cp) => {
    const t = S / cp, a = actBytes(t);
    return { cp, tokens: t, ...a, keepFits: a.keepAll + states <= card, fullFits: a.full + states <= card,
      longest: Math.floor((card - states) / (HID * (L * KEEP + BASE))) * cp };
  });
  const gather = (s, cp) => ((cp - 1) / cp) * s * KV_TOK;
  const gTime = (s, cp) => gather(s, cp) / BW, cTime = (s, cp) => attnFlops(s) / cp / PEAK.h100;
  const c = S / cpMax, sendBytes = c * KV_TOK;
  const minKeep = Math.ceil(rows[0].keepAll / (card - states));
  const seqs = [S / 4, S / 2, S];
  return {
    states, card, rows, minKeep, perLayer: { base: BASE * S * HID, score: scoreBytes(S) },
    flops: { whole: attnFlops(S), perGpu: attnFlops(S) / cpMax, s: cTime(S, cpMax) },
    tok: { kv: KV_TOK, q: Q_TOK, ratio: Q_TOK / KV_TOK },
    gather: { bytes: gather(S, cpMax), s: gTime(S, cpMax), share: gTime(S, cpMax) / cTime(S, cpMax) },
    byLen: seqs.map((s) => ({ s, share: gTime(s, cpMax) / cTime(s, cpMax), gms: gTime(s, cpMax) * 1000, cms: cTime(s, cpMax) * 1000 })),
    ring: { c, bytes: sendBytes, sendS: sendBytes / BW, calcS: blockFlops(c) / PEAK.h100, ratio: (blockFlops(c) / PEAK.h100) / (sendBytes / BW),
      breakEven: (KV_TOK * PEAK.h100) / (4 * DQ * BW), steps: cpMax, skipped: (cpMax * (cpMax - 1)) / 2 },
    imbalance: { contig: balance(pairsContiguous, S, cpMax), zig: balance(pairsZigzag, S, cpMax), cp: cpMax },
    demo: demo(), idle: 1 - 1 / balance(pairsContiguous, S, cpMax).ratio,
    peakTF: PEAK.h100 / 1e12,
  };
}

// ---- the demo (ours): 16 tokens, 4 ranks, a head of two numbers, Park-Miller values; the same in the Python cell ------------------
// Plain causal attention against (a) a ring of contiguous blocks with the running-softmax merge, (b) zig-zag chunks with an all-gather of K and V.
export const DEMO = { s: 16, cp: 4, d: 2, seed: 7, show: 4 };
function vectors(c = DEMO) {
  let x = c.seed;
  const nxt = () => { x = (x * RNG.mul) % RNG.mod; return ((x % 9) - 4) / 4; };
  const mk = () => Array.from({ length: c.s }, () => Array.from({ length: c.d }, nxt));
  const q = mk(), k = mk(), v = mk();
  return { q, k, v };
}
const dot = (a, b) => a.reduce((s, t, i) => s + t * b[i], 0);
export function demo(c = DEMO) {
  const { q, k, v } = vectors(c), { s, cp, d } = c, bl = s / cp;
  // plain: all scores of the allowed keys, softmax, weighted sum
  const plain = q.map((qi, i) => {
    const sc = Array.from({ length: i + 1 }, (_, j) => dot(qi, k[j])), mx = Math.max(...sc), e = sc.map((a) => Math.exp(a - mx)), z = e.reduce((a, b) => a + b, 0);
    return Array.from({ length: d }, (_, t) => e.reduce((acc, w, j) => acc + (w / z) * v[j][t], 0));
  });
  // ring: rank r owns query block r; at step t it holds key block (r - t) mod cp; blocks wholly in the future are skipped
  const ring = Array.from({ length: s }, () => new Array(d).fill(0));
  let skipped = 0, steps = 0;
  for (let r = 0; r < cp; r++) {
    const m = new Array(bl).fill(-Infinity), l = new Array(bl).fill(0), o = Array.from({ length: bl }, () => new Array(d).fill(0));
    for (let t = 0; t < cp; t++) {
      const j = (r - t + cp) % cp; steps++;
      if (j > r) { skipped++; continue; }
      for (let a = 0; a < bl; a++) {
        const qi = r * bl + a, keys = [];
        for (let b = 0; b < bl; b++) if (j * bl + b <= qi) keys.push(j * bl + b);
        if (!keys.length) continue;
        const sc = keys.map((kk) => dot(q[qi], k[kk])), mNew = Math.max(m[a], ...sc), f = Math.exp(m[a] - mNew), e = sc.map((x) => Math.exp(x - mNew));
        l[a] = l[a] * f + e.reduce((p, w) => p + w, 0);
        o[a] = o[a].map((acc, tt) => acc * f + e.reduce((p, w, n) => p + w * v[keys[n]][tt], 0));
        m[a] = mNew;
      }
    }
    for (let a = 0; a < bl; a++) ring[r * bl + a] = o[a].map((x) => x / l[a]);
  }
  // zig-zag + all-gather: rank r owns chunks r and (two x cp - 1 - r); it has every K and V, and runs plain attention for its own queries
  const m2 = s / (2 * cp), zig = Array.from({ length: s }, () => null), zpairs = new Array(cp).fill(0);
  for (let r = 0; r < cp; r++) {
    for (const ch of [r, 2 * cp - 1 - r]) {
      for (let a = 0; a < m2; a++) {
        const i = ch * m2 + a, sc = Array.from({ length: i + 1 }, (_, j) => dot(q[i], k[j])), mx = Math.max(...sc), e = sc.map((x) => Math.exp(x - mx)), z = e.reduce((p, w) => p + w, 0);
        zig[i] = Array.from({ length: d }, (_, t) => e.reduce((acc, w, j) => acc + (w / z) * v[j][t], 0));
        zpairs[r] += i + 1;
      }
    }
  }
  const cpairs = Array.from({ length: cp }, (_, r) => pairsContiguous(s, cp, r));
  const diff = (x) => Math.max(...x.flatMap((row, i) => row.map((a, t) => Math.abs(a - plain[i][t]))));
  const mean = (x) => x.reduce((a, b) => a + b, 0) / x.length;
  const yn = (x) => (x < 1e-12 ? 'yes' : 'no');
  return { plain, first: plain.slice(0, c.show).map((r) => f4(r[0])), ringOk: yn(diff(ring)), zigOk: yn(diff(zig)), ringDiff: diff(ring), zigDiff: diff(zig), skipped, steps, cpairs, zpairs,
    cRatio: Math.max(...cpairs) / mean(cpairs), zRatio: Math.max(...zpairs) / mean(zpairs), total: cpairs.reduce((a, b) => a + b, 0) };
}

// ---- formatting ---------------------------------------------------------------------------------------------------------------
export const gb = (b) => (b / 1e9).toFixed(1);
export const mb = (b) => (b / 1e6).toFixed(1);
export const tf = (f) => (f / 1e12).toFixed(1);
export const ms = (sec, d = 2) => `${(sec * 1000).toFixed(d)} ms`;
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const f4 = (x) => x.toFixed(4);
export const FORMULA = {
  act: 'activations per GPU = layers × bytes per token per layer × (tokens ÷ CP)',
  gather: '(CP − 1) ÷ CP × tokens × bytes of K and V per token',
  breakEven: 'block tokens = K and V bytes per token × peak FLOP/s ÷ (4 × query width × link bytes/s)',
  zig: 'rank i takes chunk i and chunk (two × CP − 1 − i)',
  pairs: 'pairs = token 1 sees 1 key, token 2 sees 2 keys, ...',
};
export const EXPR = {
  kv: `2 (K and V) × ${KV} heads × ${HD} × ${B.bf16} bytes = ${KV_TOK} bytes`,
  q: `${HEADS} heads × ${HD} × ${B.bf16} bytes = ${Q_TOK} bytes`,
  tokens: `${fmtInt(S)} tokens = ${KS} × ${fmtInt(1024)}`,
  peak: `${PEAK.h100 / 1e12} TFLOP/s = 1,979 ÷ 2`,
};

// The lines the Python cell prints (the test compares them with its output).
export function lines() {
  const s = story(), out = [];
  out.push(`Qwen3-8B, one sequence of ${fmtInt(S)} tokens, ${L} layers, hidden ${HID}, ${HEADS} query heads, ${KV} key-value heads of ${HD}`);
  out.push(`states per GPU with the parameters stage on ${N} GPUs: ${gb(s.states)} GB`);
  for (const r of s.rows) out.push(`CP ${r.cp}: ${fmtInt(r.tokens)} tokens per GPU, keep all ${gb(r.keepAll)} GB, full recompute ${gb(r.full)} GB, fits with full recompute: ${r.fullFits ? 'yes' : 'no'}`);
  out.push(`fewest GPUs for keep-all to fit: ${s.minKeep}`);
  out.push(`attention per layer, forward, causal: ${tf(s.flops.whole)} TFLOP, per GPU at CP ${N}: ${tf(s.flops.perGpu)} TFLOP = ${ms(s.flops.s)} at ${s.peakTF} TFLOP/s`);
  out.push(`K and V per token per layer: ${s.tok.kv} bytes, Q: ${s.tok.q} bytes`);
  out.push(`all-gather per layer at CP ${N}: ${mb(s.gather.bytes)} MB = ${ms(s.gather.s)} at ${LINK_GBPS} GB/s, ${pct(s.gather.share)} of the attention time`);
  for (const x of s.byLen) out.push(`${fmtInt(x.s)} tokens: gather ${x.gms.toFixed(2)} ms, attention ${x.cms.toFixed(2)} ms, ratio ${pct(x.share)}`);
  out.push(`ring step at CP ${N}: block of ${fmtInt(s.ring.c)} tokens, send ${ms(s.ring.sendS)}, compute ${ms(s.ring.calcS)}, compute / send = ${times(s.ring.ratio, 1)}; break-even block ${fmtInt(Math.ceil(s.ring.breakEven))} tokens`);
  const d = s.demo;
  out.push(`demo: ${DEMO.s} tokens, ${DEMO.cp} ranks; plain attention, first value of tokens 0..${DEMO.show - 1}: ${d.plain.slice(0, DEMO.show).map((r) => f4(r[0])).join(' ')}`);
  out.push(`ring matches plain: ${d.ringDiff < 1e-12 ? 'yes' : 'no'}, block steps skipped: ${d.skipped} of ${d.steps}`);
  out.push(`zig-zag with all-gather matches plain: ${d.zigDiff < 1e-12 ? 'yes' : 'no'}`);
  out.push(`pairs per rank, contiguous: ${d.cpairs.join(' ')} (busiest / mean = ${f4(d.cRatio)})`);
  out.push(`pairs per rank, zig-zag: ${d.zpairs.join(' ')} (busiest / mean = ${f4(d.zRatio)})`);
  out.push(`at ${fmtInt(S)} tokens on ${N} ranks: contiguous busiest / mean = ${f4(s.imbalance.contig.ratio)}, zig-zag = ${f4(s.imbalance.zig.ratio)}`);
  return out;
}

export const WORK = {
  lead: 'Use this when one sequence is so long that its activations do not fit on one GPU, even after recompute and sharded model states.',
  rows: [
    { want: 'Check that sequence length is the problem.', do: 'Count activation memory per token for your model and multiply by the tokens one GPU holds. Compare with what is left after the model states.', check: 'If shorter sequences fit and long ones fail with the same model, length is the cause. If even short ones fail, fix the model states first.' },
    { want: 'Pick how many GPUs share one sequence.', do: 'Set the context parallel size so that each GPU holds a sequence slice that fits. It must divide the work evenly, so use a size that splits the sequence into equal chunks.', check: 'Read peak memory per GPU on the first full-length step and confirm it fell in proportion to the size you chose.' },
    { want: 'Choose gather or ring for the key and value tensors.', do: 'The gather is simpler and works with any mask. The ring overlaps the sending with compute. Start with whichever your framework offers by default.', check: 'Profile one layer: if the gather shows up as a gap before attention, try the ring; if the ring leaves the GPU waiting, try the gather.' },
    { want: 'Keep the work balanced.', do: 'With a causal mask, give each GPU an early chunk and a late chunk instead of one block of neighbours.', check: 'Compare the step time of the fastest and slowest context parallel rank; a large gap means the split is uneven.' },
    { want: 'Place it on the network.', do: 'Keep the ranks of one context parallel group close, on the fast links, because every layer sends key and value data.', check: 'Check which links the group uses; move it inside the node first, then across nodes.' },
  ],
};

export const DEEPER = [
  { title: 'Meta Llama paper, parallelism section', url: SOURCES.llama3.url, why: 'Says why Meta chose the gather for training: masks and the small key and value tensors of grouped-query attention.' },
  { title: 'Ring Attention', url: SOURCES.ring.url, why: 'The ring idea in full: blocks passed around while the previous block is computed, and the statement that block order does not change the answer.' },
  { title: 'Context parallelism for million-token inference', url: SOURCES.meta.url, why: 'Names the causal-mask imbalance and the two-chunk split, and builds two ring variants for inference, with benchmarks on real clusters.' },
  { title: 'The Ultra-Scale Playbook', url: SOURCES.ultrascale.url, why: 'A readable walk through context parallelism next to tensor, pipeline and data parallelism, with zig-zag drawings.' },
];

export function quiz() {
  const s = story(), [r1, , , r8] = s.rows, d = s.demo;
  return [
    { q: `One sequence of ${fmtInt(S)} tokens trains Qwen3-8B. Why does adding data-parallel GPUs not help, and what does context parallel change?`,
      a: `Data parallel gives every GPU its own sequence, so each GPU still holds all ${fmtInt(S)} tokens of activations (our arithmetic: ${gb(r1.keepAll)} GB with every layer kept). Context parallel splits that one sequence over the GPUs, so each holds ${fmtInt(r8.tokens)} tokens and ${gb(r8.keepAll)} GB.` },
    { q: 'Which parts of a transformer layer need data from other ranks when the tokens are split, and which do not?',
      a: `Only attention does: "${say('upAll')}". The projections, norms and MLP work on one token at a time, so each rank does them on its own tokens. Our reading of the layer structure.` },
    { q: 'What do the gather method and the ring method each do with the key and value tensors?',
      a: `The gather: "${say('llamaGather')}" The ring: "${say('ringSend')}" Both give the same answer; they differ in when the data moves and what the mask has to allow.` },
    { q: 'Why does a causal mask make an even split of neighbours uneven, and how does the zig-zag split fix it?',
      a: `A later token sees more earlier tokens, so the last block does more work. In our ${DEMO.s}-token demo the busiest rank does ${times(d.cRatio)} the mean. The fix pairs an early chunk with a late one: ${FORMULA.zig}. The demo's busiest rank then does ${times(d.zRatio)} the mean (exactly even).` },
    { q: `When does the ring hide its sending behind compute, in our arithmetic for Qwen3-8B on an H100 SXM?`,
      a: `When one block's compute takes longer than its transfer. Compute grows with the square of the block, the transfer with the block itself. With our link figure of ${LINK_GBPS} GB/s and the dense peak, blocks above about ${fmtInt(Math.ceil(s.ring.breakEven))} tokens hide it (${FORMULA.breakEven}). Our block of ${fmtInt(s.ring.c)} tokens is ${times(s.ring.ratio, 1)} above that line.` },
  ];
}
