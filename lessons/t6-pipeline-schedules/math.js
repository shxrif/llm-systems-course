// Lesson 6.9, "Pipeline schedules": the single source of truth for every fact and number.
// Facts: the saved files under sources/ named in sources/t6-pipeline-schedules/README.txt.
// tests/check-t6-pipeline-schedules.mjs finds every quote below, word for word, in its saved file.
export const CHECKED = '1 Dec 2026';

export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const f1 = (x) => x.toFixed(1);
export const gb = (b) => (b / 1e9).toFixed(1);
export const mb = (b) => `${(b / 1e6).toFixed(0)} MB`;

// ---- the running example: Llama 3.1 70B cut into stages (the cut is ours, to compare schedules) -------------------------
export const LL = { L: 80, h: 8192, heads: 64 };   // Llama 3.1 70B config.json; the test re-reads the file
export const SEQ = 8192;                           // tokens per sequence: the config's original_max_position_embeddings (as in lesson 6.1)
export const P = 8;                                // pipeline stages, one per GPU: our pick
export const LPS = LL.L / P;                       // layers per stage
export const M = 16;                               // micro-batches in one step: our pick, a multiple of P
export const MS = [1, 4, 8, 16, 32, 64];           // micro-batch counts for the bubble table
export const VS = [1, 2, 5];                       // chunks per GPU that divide 80 layers over 8 GPUs evenly
export const GANTT_M = 8;                          // micro-batches in the two drawings
export const SLOTS = 10;                           // our pick: room for this many micro-batches of one stage's activations
export const DTYPE_BYTES = 2;                      // BF16

// The paper's FLOPs per transformer layer for each pass (Zero Bubble Table 1, matmuls only), in units of s*b*h:
// F: 24h + 4s, B: 24h + 8s, W: 24h. Dividing by the common factor gives whole ticks per layer.
const gcd = (a, b) => (b ? gcd(b, a % b) : a);
export const TICKS = (() => {
  const f = 24 * LL.h + 4 * SEQ, b = 24 * LL.h + 8 * SEQ, w = 24 * LL.h, g = gcd(f, gcd(b, w));
  return { F: f / g, B: b / g, W: w / g, unit: g };
})();
const T3 = TICKS.F + TICKS.B + TICKS.W;            // forward + input-gradient + weight-gradient, per layer

// ---- schedules: each device gets an ordered list of operations ------------------------------------------------------------
// An operation is [kind, micro-batch, stage]; stage s sits on device s % P, as chunk floor(s / P).
export function orderGpipe(p, m) {
  return Array.from({ length: p }, (_, d) => [...Array.from({ length: m }, (_, i) => ['F', i, d]), ...Array.from({ length: m }, (_, i) => ['B', i, d])]);
}
export function order1f1b(p, m) {
  return Array.from({ length: p }, (_, d) => {
    const w = Math.min(p - d - 1, m), l = [];
    for (let i = 0; i < w; i++) l.push(['F', i, d]);
    for (let i = 0; i < m - w; i++) { l.push(['F', w + i, d]); l.push(['B', i, d]); }
    for (let i = m - w; i < m; i++) l.push(['B', i, d]);
    return l;
  });
}
// Interleaved 1F1B as Megatron-LM orders it: the k-th forward on a device is micro-batch (k div p*v)*p + k mod p of chunk (k mod p*v) div p.
export function orderInterleaved(p, m, v) {
  if (m % p) throw new Error('interleaving needs the micro-batches to be a multiple of the pipeline size');
  const T = m * v;
  const fwd = (k, d) => ['F', Math.floor(k / (p * v)) * p + (k % p), Math.floor((k % (p * v)) / p) * p + d];
  const bwd = (k, d) => ['B', Math.floor(k / (p * v)) * p + (k % p), (v - 1 - Math.floor((k % (p * v)) / p)) * p + d];
  return Array.from({ length: p }, (_, d) => {
    const w = Math.min((p - d - 1) * 2 + (v - 1) * p, T), l = [];
    for (let k = 0; k < w; k++) l.push(fwd(k, d));
    for (let i = 0; i < T - w; i++) { l.push(fwd(w + i, d)); l.push(bwd(i, d)); }
    for (let i = T - w; i < T; i++) l.push(bwd(i, d));
    return l;
  });
}
// Run the orders with no communication time: an operation starts when its device is free and its inputs are done.
// dur: ticks for 'F' and for the whole backward 'B'. Returns the finish time, busy ticks per device, the most
// micro-batch chunks held at once per device, and every operation with its start and end.
export function run(order, p, v, dur) {
  const stages = p * v, done = new Map(), free = Array(p).fill(0), idx = Array(p).fill(0), busy = Array(p).fill(0);
  const held = Array(p).fill(0), peak = Array(p).fill(0), ops = [];
  const total = order.reduce((a, o) => a + o.length, 0);
  let count = 0;
  const key = (k, m, s) => `${k}${m}.${s}`;
  while (count < total) {
    let moved = false;
    for (let d = 0; d < p; d++) {
      while (idx[d] < order[d].length) {
        const [k, m, s] = order[d][idx[d]];
        const dep = k === 'F' ? (s > 0 ? [key('F', m, s - 1)] : []) : [key('F', m, s), ...(s < stages - 1 ? [key('B', m, s + 1)] : [])];
        if (dep.some((x) => !done.has(x))) break;
        const t0 = Math.max(free[d], ...dep.map((x) => done.get(x))), t1 = t0 + dur[k];
        done.set(key(k, m, s), t1); free[d] = t1; busy[d] += dur[k]; ops.push({ d, k, m, s, t0, t1 });
        if (k === 'F') { held[d]++; peak[d] = Math.max(peak[d], held[d]); } else held[d]--;
        idx[d]++; count++; moved = true;
      }
    }
    if (!moved) throw new Error('deadlock');
  }
  return { end: Math.max(...free), busy, peak, ops };
}
export const durFor = (v) => ({ F: TICKS.F * (LPS / v), B: (TICKS.B + TICKS.W) * (LPS / v) });   // one chunk of LPS/v layers
export function simulate(name, m, v = 1) {
  const order = name === 'gpipe' ? orderGpipe(P, m) : name === '1f1b' ? order1f1b(P, m) : orderInterleaved(P, m, v);
  const r = run(order, P, v, durFor(v)), ideal = m * LPS * T3;
  return { name, v, m, end: r.end, ideal, idle: r.end - r.busy[0], share: (r.end - r.busy[0]) / r.end, peakA: Math.max(...r.peak) / v, peaks: r.peak.map((x) => x / v), ops: r.ops };
}
// Which layers sit on device d when each GPU holds v chunks, counted from one (round robin, as the paper's example).
export function layersOn(d, v) {
  const per = LL.L / (P * v);
  return Array.from({ length: v }, (_, c) => [(c * P + d) * per + 1, (c * P + d + 1) * per]);
}

// ---- the zero-bubble formulas (Zero Bubble paper, Table 2), with our ticks ---------------------------------------------------
export function zb() {
  const h1 = (P - 1) * LPS * (TICKS.F + TICKS.B - TICKS.W), h2 = (P - 1) * LPS * (TICKS.F + TICKS.B - 2 * TICKS.W), ideal = M * LPS * T3;
  return {
    h1: { bubble: h1, end: ideal + h1, share: h1 / (ideal + h1), peakA: P },
    h2: { bubble: h2, end: ideal + h2, share: h2 / (ideal + h2), peakA: 2 * P - 1 },
    ideal, f1b1Bubble: (P - 1) * LPS * T3,
  };
}

const memo = {};
const sim = (n, m, v = 1) => (memo[`${n}${m}${v}`] ||= simulate(n, m, v));
export function story() {
  const ideal = M * LPS * T3, ag = LPS * 34 * SEQ * LL.h;     // 34 s b h bytes per layer (b = one sequence), summed over the stage's layers
  const msg = SEQ * LL.h * DTYPE_BYTES;
  const gp = sim('gpipe', M), fb = sim('1f1b', M), ints = VS.slice(1).map((v) => sim('int', M, v));
  const table = MS.map((m) => ({ m, share: (P - 1) / (m + P - 1), sim: sim('gpipe', m).share, megatron: (P - 1) / m }));
  const z = zb();
  const rows = [
    { id: 'gpipe', ...pick(gp), msgs: P - 1 },
    { id: '1f1b', ...pick(fb), msgs: P - 1 },
    ...ints.map((x) => ({ id: `int${x.v}`, ...pick(x), msgs: P * x.v - 1 })),
    { id: 'zbh1', end: z.h1.end, share: z.h1.share, peakA: z.h1.peakA, v: 1, msgs: P - 1 },
    { id: 'zbh2', end: z.h2.end, share: z.h2.share, peakA: z.h2.peakA, v: 1, msgs: P - 1 },
  ].map((r) => ({ ...r, sendBytes: r.msgs * msg }));
  const g8 = sim('gpipe', GANTT_M), f8 = sim('1f1b', GANTT_M);
  return {
    ticks: TICKS, T3, ideal, gp, fb, ints, table, z, rows, msg, actStage: ag, g8, f8,
    layersStage: LPS, wasteM1: table[0].share, onePerStage: fb.peaks, gpipeSlots: M,
    fit: rows.filter((r) => r.peakA <= SLOTS), dsum: ints.map((x) => P * x.v - 1),
    bubbleGpipeVsFb: Math.abs(gp.end - fb.end),
    zbGain: fb.end / z.h1.end, int5Gain: fb.end / ints[1].end, h2Gain: fb.end / z.h2.end,
    layers0: VS.map((v) => layersOn(0, v)), layers1: layersOn(1, 2),
    gpipeGb: (M * ag), fbGb: (P * ag),
    m4: { gp: sim('gpipe', 4 * P).share }, mMega: (P - 1) / M,
    flushNeeded: P - 1, fourP: 4 * P, backTicks: TICKS.B + TICKS.W, busyM1: 1 - table[0].share,
  };
}
function pick(x) { return { end: x.end, share: x.share, peakA: x.peakA, v: x.v }; }

// The lines the Python cell prints (the test compares them with its output).
export function lines() {
  const s = story(), out = [];
  out.push(`ticks per layer: F ${TICKS.F}, B ${TICKS.B}, W ${TICKS.W}`);
  out.push(`ideal step: ${M} micro-batches x ${LPS} layers x ${T3} ticks = ${fmtInt(s.ideal)} ticks`);
  const name = { gpipe: 'GPipe', '1f1b': '1F1B', int2: 'interleaved, 2 chunks', int5: 'interleaved, 5 chunks', zbh1: 'ZB-H1', zbh2: 'ZB-H2' };
  for (const r of s.rows) out.push(`${name[r.id]}: ${fmtInt(r.end)} ticks, idle ${pct(r.share)}, most activations held ${f1(r.peakA)} micro-batches, ${r.msgs} sends per micro-batch`);
  for (const t of s.table) out.push(`${t.m} micro-batches: bubble ${pct(t.share)}`);
  return out;
}

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
const MG = 'multigpu/', ZBP = 't6-pipeline-schedules/arxiv-2401.10241.txt', MEG = 't3-6nd-counting-training/arxiv-2104.04473.txt', L3 = MG + 'arxiv-2407.21783.txt', GP = MG + 'arxiv-1811.06965.txt';
export const Q = {
  gpipeSplit: ['We first split a mini-batch of training examples into smaller micro-batches, then pipeline the execution of each set of micro-batches over cells.', GP],
  gpipeBubble: ['partitioning introduces some idle time per accelerator, which we refer to as the bubble overhead.', GP],
  gpipeNegligible: ['we found the bubble overhead to be negligible when', GP],
  gpipeFour: ['M\\geq 4\\times K', GP],
  l3Constraint: ['Batch size constraint.', L3],
  zbSemantics: ['yet preserves synchronous training semantics', ZBP],
  gpipeEarlier: ['re-computation during the backward pass can be scheduled earlier', GP],
  megaBubble: ['In this schedule, the pipeline bubble consists of p-1 forward passes at the start of a batch, and p-1 backward passes at the end.', MEG],
  megaMem: ['this approach has a high memory footprint as it requires stashed intermediate activations', MEG],
  megaSteady: ['each worker then enters a steady state, where workers perform one forward pass followed by one backward pass (1F1B for short).', MEG],
  megaFlush: ['The time spent in the bubble is the same for this new schedule', MEG],
  megaStash: ['this schedule requires activations to be stashed for p or fewer microbatches (compared to m microbatches for the GPipe schedule).', MEG],
  megaChunk: ['each device can perform computation for multiple subsets of layers (called a model chunk), instead of a single contiguous set of layers.', MEG],
  megaMultiple: ['requires the number of microbatches in a batch to be an integer multiple of the degree of pipeline parallelism', MEG],
  megaBubbleV: ['the new schedule reduces the bubble time by', MEG],
  megaComm: ['the amount of communication also increases by', MEG],
  megaGap: ['This gap closes as the batch size increases', MEG],
  megaLarge: ['The interleaved schedule with the scatter/gather communication optimization has higher computational performance than the non-interleaved (default) schedule.', MEG],
  megaFigure: ['Throughput per GPU of interleaved and non-interleaved schedules for a GPT model (175 billion parameters) on 96 GPUs.', MEG],
  zbIdea: ['The key idea behind this improvement is to split the backward computation into two parts, one that computes gradient for the input and another that computes for the parameters.', ZBP],
  zbW: ['However, W can be flexibly scheduled anywhere after the corresponding B of the same stage.', ZBP],
  zbH1: ['Our first handcrafted schedule, named ZB-H1, ensures that the maximum peak memory usage', ZBP],
  zbH2: ['a larger memory footprint than 1F1B and have a sufficient number of microbatches', ZBP],
  zbSync: ['the synchronization between the optimizer steps is removed here', ZBP],
  zbGain: ['outperforms the 1F1B schedule up to 23% in throughput under a similar memory limit.', ZBP],
  zbGain2: ['This number can be further pushed to 31% when the memory constraint is relaxed.', ZBP],
  zbSetup: ['Our experiments utilize up to 32 NVIDIA A100 SXM 80G GPUs distributed across 4 nodes interconnected by a RoCE RDMA network.', ZBP],
  zb2p: ['which is the least amount of memory to empirically achieve close to zero bubble', ZBP],
  zbTable1: ['Pass FLOPs Activations Memory Required F sbh(24h+4s) 0 B sbh(24h+8s) sb(34h+5as) W sbh(24h) 32sbh', ZBP],
  zbTable2: ['1F1B (p-1)(T_{F}+T_{B}+T_{W}) pM_{B} ZB-H1 (p-1)(T_{F}+T_{B}-T_{W}) pM_{B} ZB-H2 (p-1)(T_{F}+T_{B}-2T_{W}) (2p-1)M_{B}', ZBP],
  zbMatmul: ['we only consider matmul operations when calculating FLOPs because they contribute most of the computations in a transformer layer', ZBP],
  korth: ['Activations memory per layer = }sbh\\left(34+5\\frac{as}{h}\\right).', 't3-activations-recompute/korthikanti-2205.05198.txt'],
  korthNoMp: ['The above equation is for the case that no form of model parallelism is applied.', 't3-activations-recompute/korthikanti-2205.05198.txt'],
  l3Batch: ['requiring it to be divisible by the number of pipeline stages', L3],
  l3Mem: ['The first stage consumes more memory due to the embedding and the warm-up micro-batches.', L3],
  l3Loss: ['After the last layer of the model, we need to calculate output and loss, making this stage the execution latency bottleneck.', L3],
  l3Balance: ['To balance the pipeline, we reduce one Transformer layer each from the first and the last stages, respectively.', L3],
  l3Inter: ['we use an interleaved schedule (Narayanan et al., 2021) with V pipeline stages on one pipeline rank.', L3],
};
export const say = (k) => Q[k][0];

const HF = 'https://huggingface.co/';
export const SOURCES = {
  gpipe: { label: 'Huang et al., GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism (arXiv 1811.06965)', url: 'https://arxiv.org/abs/1811.06965' },
  megatron: { label: 'Narayanan et al., Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM (arXiv 2104.04473, version 5): Sections 2.2 and 5.3', url: 'https://arxiv.org/abs/2104.04473' },
  zerobubble: { label: 'Qi et al., Zero Bubble Pipeline Parallelism (arXiv 2401.10241, version 1): Sections 2 and 5, Tables 1 and 2', url: 'https://arxiv.org/abs/2401.10241' },
  llama3: { label: 'Llama Team, The Llama 3 Herd of Models (arXiv 2407.21783): Section 3.3.2', url: 'https://arxiv.org/abs/2407.21783' },
  korthikanti: { label: 'Korthikanti et al., Reducing Activation Recomputation in Large Transformer Models (arXiv 2205.05198): activations per layer', url: 'https://arxiv.org/abs/2205.05198' },
  config: { label: 'Llama 3.1 70B config.json (Hugging Face, NousResearch copy)', url: HF + 'NousResearch/Meta-Llama-3.1-70B/blob/main/config.json' },
};

export const WORK = {
  lead: 'Use this when you plan a pipeline-parallel training run and must pick the schedule and the number of micro-batches before you rent the cluster.',
  rows: [
    { want: 'Find the bubble before the run.', do: 'Count the stages and the micro-batches per pipeline, and compute stages minus one over micro-batches plus stages minus one.', check: 'Compare with the idle share your profiler timeline shows for one step.' },
    { want: 'Fit the memory first.', do: 'Count how many micro-batches of one stage\'s activations the card can hold next to the weights and optimizer, then keep the schedule\'s peak under that.', check: 'Read the peak memory of the first stage on a short run, since it holds the most.' },
    { want: 'Use interleaving only if the link allows.', do: 'Give each GPU several smaller chunks, make the micro-batch count a multiple of the stage count unless your framework lifts that rule, and count the extra sends.', check: 'Compare step time with and without interleaving on the real network, not only the bubble.' },
    { want: 'Try the zero-bubble family when the bubble is still large.', do: 'Check that your framework splits the backward pass into input and weight gradients, and read what it does to the optimizer step.', check: 'Test that the loss matches your usual schedule for a few steps.' },
  ],
};

export const DEEPER = [
  { title: 'GPipe', url: SOURCES.gpipe.url, why: 'The first pipeline with micro-batches: how layers become stages and why the idle time shrinks as the batch is cut finer.' },
  { title: 'Megatron-LM on GPU clusters', url: SOURCES.megatron.url, why: 'The one-forward-one-backward schedule and the interleaved schedule, with their bubble and communication costs and the large-scale runs.' },
  { title: 'Zero Bubble Pipeline Parallelism', url: SOURCES.zerobubble.url, why: 'Splitting the backward pass in two and the handcrafted and searched schedules built on it.' },
  { title: 'The Llama 3 Herd of Models', url: SOURCES.llama3.url, why: 'A production pipeline that lifts the micro-batch rule and balances the first and last stages.' },
];

export function quiz() {
  const s = story(), r = Object.fromEntries(s.rows.map((x) => [x.id, x])), t = s.table;
  return [
    { q: `${P} stages and one micro-batch: how much of the time is idle, and why?`,
      a: `${pct(t[0].share)}. Our arithmetic: (stages - 1) ÷ (micro-batches + stages - 1) = ${P - 1} ÷ ${1 + P - 1}. Only one stage works at a time while the batch crosses the pipeline.` },
    { q: `GPipe and 1F1B both take ${fmtInt(s.gp.end)} ticks for ${M} micro-batches in our simulation. What does 1F1B change?`,
      a: `Memory, not time. GPipe holds all ${M} micro-batches' activations on every stage; 1F1B holds at most ${P} (on the first stage), because each backward pass frees one before the next forward starts.` },
    { q: `Interleaving with ${VS[1]} chunks per GPU gives a bubble of ${pct(r.int2.share)}, down from ${pct(r['1f1b'].share)}. Name two prices.`,
      a: `More memory on the first stage (${f1(r.int2.peakA)} against ${f1(r['1f1b'].peakA)} micro-batches in our simulation) and more sends (${r.int2.msgs} against ${r['1f1b'].msgs} per micro-batch, each ${mb(s.msg)}). In Megatron-LM's schedule the micro-batch count must also be a multiple of the stage count.` },
    { q: 'What is the one idea behind zero-bubble schedules?',
      a: 'Split each backward pass into the input gradient (B), which the previous stage waits for, and the weight gradient (W), which nobody waits for. W can then fill the idle gaps.' },
    { q: `Room for ${SLOTS} micro-batches of activations and ${M} micro-batches per step: which schedules in our table fit, and which of them has the smallest idle share?`,
      a: `Those whose peak is at most ${SLOTS}: ${s.fit.map((x) => `${name(x.id)} (${f1(x.peakA)})`).join(', ')}. The smallest idle share among them is ${name(best(s.fit).id)} at ${pct(best(s.fit).share)}; interleaving needs ${best(s.fit).msgs} sends per micro-batch.` },
  ];
}
const NAMES = { gpipe: 'GPipe', '1f1b': '1F1B', int2: 'interleaved with two chunks', int5: 'interleaved with five chunks', zbh1: 'ZB-H1', zbh2: 'ZB-H2' };
export const name = (id) => NAMES[id];
export const best = (rows) => rows.reduce((a, b) => (b.share < a.share ? b : a));

export const FORMULA = {
  act: 'bytes per layer = 34 × s × b × h',
  bubble: 'bubble = (stages − 1) ÷ (micro-batches + stages − 1)',
  megatron: '(stages − 1) ÷ micro-batches',
  interleave: 'bubble time ÷ chunks per GPU',
};
export const EXPR = {
  bubble: `(${P} − 1) ÷ (${M} + ${P} − 1)`,
  ideal: `${M} × ${LPS} × ${T3}`,
  ticks: `${TICKS.F} : ${TICKS.B} : ${TICKS.W}`,
  act: `${LPS} layers × 34 × ${fmtInt(SEQ)} × ${fmtInt(LL.h)} bytes`,
  msg: `${fmtInt(SEQ)} × ${fmtInt(LL.h)} × ${DTYPE_BYTES} bytes`,
};
export const CMD = {
  flops: 'F: 24h + 4s, B: 24h + 8s, W: 24h',
  card: 'A100 SXM 80G',
  zbRuns: 'models of 1.5B to 28.3B parameters, sequence length 1024, on 8 to 32 GPUs (their experiment table)',
};
