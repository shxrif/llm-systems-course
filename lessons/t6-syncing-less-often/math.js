// Lesson 6.13, "Syncing less often": the single source of truth for every fact and number.
// Facts: the saved files under sources/t6-syncing-less-often/ and the files it names (README.txt says how each was saved).
// tests/check-t6-syncing-less-often.mjs finds every quote below, word for word, in its saved file.
import { fmtInt, fmtGB, fmtMs, times, factor, N, SIZE, LINK_GBPS, RATE_TFLOPS, START_US, TOKENS } from '../t6-hiding-communication/math.js';
import { count } from '../t3-6nd-counting-training/math.js';

export { fmtInt, fmtGB, fmtMs, times, N, SIZE, LINK_GBPS, RATE_TFLOPS, START_US, TOKENS };
export const CHECKED = '1 Dec 2026';

// ---- the running example (ours): Qwen3-8B, 8 workers (lesson 6.2), the sum is NOT hidden behind backward (lesson 6.3 hides part of it) --
// A "worker" is one copy of the training job. Our arithmetic gives it the compute speed and tokens per step of lesson 6.3.
export const LINKS = [100, 10, 1, 0.1];       // GB/s between workers: our round numbers; the first is lesson 4.2's in-node number, the others stand for slower links
export const HS = [1, 10, 100, 500];         // steps between syncs; 500 is the value DiLoCo's paper uses
export const RATIOS = [1, 270, 600];          // compression ratios: 1 = none; 270 and 600 are the ends of the range in the DGC paper
export const H_PAPER = 500;
export const FLOPS_PER_PARAM_TOKEN = 6;       // 2 forward + 4 backward, per matmul parameter (PaLM; quoted below)

export const computeStep = () => (FLOPS_PER_PARAM_TOKEN * count().mm * TOKENS) / (RATE_TFLOPS * 1e12);
export const syncTime = (gbps, ratio = 1) => START_US * 1e-6 + (SIZE * factor(N) / ratio) / (gbps * 1e9);
// share of the wall-clock time the GPUs compute: compute / (compute + sync per step)
export const busy = (c, s, h = 1) => c / (c + s / h);

// ---- the toy (ours, NOT a measurement): linear regression on 4 numbers, K workers, one sample per step, Park-Miller random numbers ----
export const RNG = { mul: 48271, mod: 2147483647 };
export const DEMO = { d: 4, K: 4, T: 200, lr: 0.05, noise: 0.3, seed: 11, w: [3, -2, 1, 0.5], hs: [1, 10, 50, 200] };
export function demo() {
  let x = DEMO.seed;
  const rnd = () => { x = (x * RNG.mul) % RNG.mod; return (x / RNG.mod) * 2 - 1; };
  const data = [];
  for (let k = 0; k < DEMO.K; k++) {
    const rows = [];
    for (let t = 0; t < DEMO.T; t++) {
      const f = Array.from({ length: DEMO.d }, rnd);
      let y = 0; for (let j = 0; j < DEMO.d; j++) y += DEMO.w[j] * f[j];
      rows.push({ f, y: y + DEMO.noise * rnd() });
    }
    data.push(rows);
  }
  const dist = (a) => { let s = 0; for (let j = 0; j < DEMO.d; j++) s += (a[j] - DEMO.w[j]) ** 2; return s; };
  const mean = (ws) => Array.from({ length: DEMO.d }, (_, j) => { let s = 0; for (const w of ws) s += w[j]; return s / ws.length; });
  const step = (w, r) => { let p = 0; for (let j = 0; j < DEMO.d; j++) p += w[j] * r.f[j]; const e = p - r.y; for (let j = 0; j < DEMO.d; j++) w[j] -= DEMO.lr * e * r.f[j]; };
  const rows = DEMO.hs.map((h) => {
    const ws = Array.from({ length: DEMO.K }, () => Array(DEMO.d).fill(0));
    let syncs = 0;
    for (let t = 0; t < DEMO.T; t++) {
      ws.forEach((w, k) => step(w, data[k][t]));
      if ((t + 1) % h === 0) {
        const m = mean(ws);
        syncs++;
        ws.forEach((w) => { for (let j = 0; j < DEMO.d; j++) w[j] = m[j]; });
      }
    }
    return { h, syncs, err: dist(ws[0]) };
  });
  return { rows, start: dist(Array(DEMO.d).fill(0)) };
}

// ---- published numbers (DiLoCo paper, Table 2: 150M-parameter model, C4, 8 workers, non-i.i.d. shards) -----------------------------------
export const PAPER = {
  ppl: { base: 16.23, dp8: 15.30, diloco: 15.02, upd8: 14.72 }, ppRef: 'perplexity (lower is better)',
  h1000: { more: 2.9, less: 20, from: 50, to: 1000 },   // H=1000 vs H=50: perplexity +2.9% with 20x fewer syncs
  less: 500, pre: 24000, workers: 8, sizes: [60, 150, 400],
  dgc: { lo: 270, hi: 600, resnet: { from: 97, to: 0.35 } },
};

export function story() {
  const c = computeStep(), d = demo(), f = factor(N);
  const rows = LINKS.map((g) => {
    const s = syncTime(g);
    return { gbps: g, s, base: busy(c, s), byH: HS.map((h) => ({ h, perStep: s / h, busy: busy(c, s, h) })), byR: RATIOS.map((r) => ({ r, s: syncTime(g, r), busy: busy(c, syncTime(g, r)) })) };
  });
  const slow = rows.find((r) => r.gbps === 1), fast = rows[0];
  return {
    N, mm: count().mm, c, f, bytes: SIZE, gb: SIZE / 1e9, sendGB: (SIZE * f) / 1e9,
    rows, slow, fast, demo: d, hPaper: H_PAPER,
    perRound: H_PAPER * c, slowRoundShare: slow.s / (H_PAPER * c + slow.s), slowPerStep: slow.s / H_PAPER,
    gain: slow.byH[3].busy / slow.base, bytesPerStep: (SIZE * f) / H_PAPER / 1e9,
    resnetRatio: PAPER.dgc.resnet.from / PAPER.dgc.resnet.to,
    dpCompare: { baseGap: PAPER.ppl.base - PAPER.ppl.diloco, dpGap: PAPER.ppl.dp8 - PAPER.ppl.diloco, updGap: PAPER.ppl.diloco - PAPER.ppl.upd8 },
    slowC: slow.byR[1], slowC600: slow.byR[2],
    syncRatio: d.rows[0].syncs / d.rows[d.rows.length - 1].syncs,
  };
}

// ---- formatting -----------------------------------------------------------------------------------------------------------------------
export const pct = (x, dd = 1) => `${(x * 100).toFixed(dd)}%`;
export const fmtS = (s) => `${s.toFixed(2)} s`;
export const f2 = (x) => x.toFixed(2);
export const f4 = (x) => x.toFixed(4);
export const fmtGBs = (g) => `${g} GB/s`;
export const FORMULA = {
  perStep: 'sync time per step = one sum ÷ H',
  busy: 'busy share = compute ÷ (compute + sync per step)',
  step: 'compute per step = 6 × matmul parameters × tokens ÷ compute speed',
  outer: 'outer gradient = average over workers of (start-of-round weights − worker weights)',
  dgc: 'compressed bytes = gradient bytes ÷ compression ratio',
};
export const EXPR = {
  c: `6 × ${fmtInt(count().mm)} × ${fmtInt(TOKENS)} ÷ ${RATE_TFLOPS} TFLOP/s = ${fmtS(computeStep())}`,
  one: `${fmtGB(SIZE * factor(N))} ÷ ${LINKS[2]} GB/s`,
};
export const CMD = { diloco: 'outer optimizer: Nesterov momentum; inner optimizer: AdamW' };

// ---- quotes: [text, file under sources/] ---------------------------------------------------------------------------------------------------
const D = 't6-syncing-less-often/arxiv-2311.08105.txt', DA = 't6-syncing-less-often/arxiv-2311.08105-abs.txt';
const L = 't6-syncing-less-often/arxiv-1805.09767.txt', LA = 't6-syncing-less-often/arxiv-1805.09767-abs.txt';
const G = 't6-syncing-less-often/arxiv-1712.01887.txt', GA = 't6-syncing-less-often/arxiv-1712.01887-abs.txt';
export const Q = {
  localSgd: ['runs SGD independently in parallel on different workers and averages the sequences only once in a while.', LA],
  localRate: ['converges at the same rate as mini-batch SGD in terms of number of evaluated gradients', LA],
  convex: ['We prove concise convergence rates for local SGD on convex problems', LA],
  rounds: ['It needs to hold H=O(\\sqrt{T/(Kb)}) to get the linear speedup.', L],
  localDeep: ['Local SGD can also be used for large scale training of deep learning models.', LA],
  yu: ['which is more restrictive than the constraint on H in the convex setting.', L],
  dilocoAbs: ['DiLoCo on 8 workers performs as well as fully synchronous optimization while communicating 500 times less.', DA],
  variant: ['The approach is a variant of federated averaging, where the number of inner steps is large, the inner optimizer is AdamW, and the outer optimizer is Nesterov momentum.', DA],
  twoLoops: ['There are two optimization processes.', D],
  inner: ['each worker (line 3) performs independently and in parallel its own inner optimization (lines 4 to 9) for H steps using an inner optimizer', D],
  outerGrad: ['the delta in parameters space spanning multiple inner steps is computed per worker and averaged in the outer gradient', D],
  onlyComm: ['This is the only time when communication among workers is required, and it happens once every H inner optimization steps.', D],
  nesterov: ['we use Nesterov momentum (Sutskever et al., 2013) because it gave the best convergence empirically', D],
  special: ['if the number of inner optimization steps H is set to 1 and InnerOpt is SGD, DiLoCo is equivalent to large-batch training with data-parallelism.', D],
  fedavg: ['When OuterOpt is SGD, then the outer optimizer is equivalent to classical Federated Averaging', D],
  h1000: ['when H=1000 the perplexity increases by only 2.9\\% relative to H=50 , despite communicating 20\\times less.', D],
  table2: ['Table 2: Trade-offs of various training algorithms: We compare four baselines vs DiLoCo across their communication cost, time spent, and compute & data used.', D],
  table2Note: ['The former communicates gradients at each time step ( N total steps), while DiLoCo communicates H=500 times less (and is amenable to distributed training) while also reaching better generalization performance.', D],
  slower: ['Increasing by 8\\times the number of updates improves perplexity over our method, but at the cost of being 8\\times slower.', D],
  moreOften: ['However, communicating more frequently than H=500 steps leads to diminishing returns.', D],
  proxy: ['which is a good proxy for wall clock time since communication across workers is rather infrequent', D],
  setup: ['We consider a language modeling task on the C4 dataset', D],
  sizes: ['we have presented results at the scale of 60 to 400 million parameters.', D],
  diminish: ['DiLoCo exhibits diminishing returns beyond 8 workers.', D],
  efficiency: ['the distributed nature of the computation reduces the FLOP and data efficiency of the model', D],
  untested: ['this hypothesis should be validated empirically.', D],
  drops: ['even in the extreme non-i.i.d setting where each replica has 50% probability of dropping communication, the degradation of perplexity relative to perfect communication is only 2.1\\% .', D],
  dgcAbs: ['we find 99.9% of the gradient exchange in distributed SGD are redundant', G],
  dgcRatio: ['Deep Gradient Compression achieves a gradient compression ratio from 270 \\times to 600 \\times without losing accuracy, cutting the gradient size of ResNet-50 from 97MB to 0.35MB', G],
  dgcSparse: ['The gradient sparsity is 99.9% (only 0.1% is non-zero).', G],
  accumulate: ['the local gradient accumulation is equivalent to increasing the batch size over time.', G],
  care: ['Without care, the sparse update will greatly harm convergence when sparsity is extremely high', G],
  fourTricks: ['DGC employs four methods: momentum correction, local gradient clipping, momentum factor masking, and warm-up training.', GA],
  stale: ['most of the parameters are updated every 600 to 1000 iterations when gradient sparsity is 99.9%', G],
  stillReduces: ['However, even considering this effect, Deep Gradient Compression still significantly reduces the network communication time', G],
  density: ['the density of sparse data doubles at every aggregation step in the worst case.', G],
  palmSix: ['requires 6N matmul FLOPs per token seen ( 2N for forward and 4N for backward)', 't1-stability-by-design/arxiv-2204.02311-palm.txt'],
  bestTime: ['t = (S/B) * (2*(n-1)/n)', 'multigpu/nccl-tests-PERFORMANCE.md'],
  total: ['"total_size": 16381470720', 'Qwen_Qwen3-8B-safetensors-index.json'],
};
export const say = (k) => Q[k][0].replace(/\\%/g, '%').replace(/\\times/g, '×').replace(/\\sqrt\{T\/\(Kb\)\}/g, 'sqrt(T/(Kb))');

export const SOURCES = {
  diloco: { label: 'Douillard et al., DiLoCo: Distributed Low-Communication Training of Language Models (arXiv 2311.08105, v3)', url: 'https://arxiv.org/abs/2311.08105' },
  localSgd: { label: 'Stich, Local SGD Converges Fast and Communicates Little (arXiv 1805.09767, v3)', url: 'https://arxiv.org/abs/1805.09767' },
  dgc: { label: 'Lin et al., Deep Gradient Compression (arXiv 1712.01887, v3)', url: 'https://arxiv.org/abs/1712.01887' },
  palm: { label: 'Chowdhery et al., PaLM (arXiv 2204.02311), appendix on FLOPs', url: 'https://arxiv.org/abs/2204.02311' },
  ncclTests: { label: 'NVIDIA nccl-tests: how to read the reported performance (PERFORMANCE.md, master on 26 Nov 2026)', url: 'https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md' },
  qwen3Index: { label: 'Qwen3-8B model.safetensors.index.json (total_size)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/model.safetensors.index.json' },
};

export const WORK = {
  lead: 'Use this when a data-parallel run is slow because the link between workers is slow, and you want to know whether syncing less often or compressing would help.',
  rows: [
    { want: 'Find out whether the sum is the problem.', do: 'Time the compute of one step and the sum of the full gradient on your own link, then work out the busy share: compute divided by compute plus sum.', check: 'Compare with a profiler trace of one real step; if the GPUs are mostly busy already, syncing less often buys little.' },
    { want: 'Try syncing less often.', do: 'Pick a sync interval, run a short test next to your normal run on the same data, and plot loss against steps for both.', check: 'The two curves should end close; the DiLoCo authors report a mild loss for a long interval, but only on small models.' },
    { want: 'Keep the extra state in mind.', do: 'List what each worker must hold besides its model: the weights it started the round with, and the state of the outer optimizer.', check: 'Our reading of the algorithm; read the DiLoCo paper before you size memory.' },
    { want: 'Try compression only with its fixes.', do: 'If you compress gradients, read which tricks the paper needed for accuracy and whether your all-reduce can send sparse data at all.', check: 'Final accuracy of the compressed run must match an uncompressed run of the same length.' },
  ],
};

export const DEEPER = [
  { title: 'DiLoCo paper', url: SOURCES.diloco.url, why: 'The algorithm, the table that compares it with synchronous baselines, and the studies of sync interval, worker count and dropped syncs.' },
  { title: 'Local SGD paper', url: SOURCES.localSgd.url, why: 'The first clean proof that averaging once in a while keeps the speed-up of many workers, for convex problems.' },
  { title: 'Deep Gradient Compression paper', url: SOURCES.dgc.url, why: 'How to send only the largest gradient entries and still train to the same accuracy.' },
  { title: 'nccl-tests performance notes', url: SOURCES.ncclTests.url, why: 'The best-possible-time formula we use for one sum of the full gradient.' },
];

export function quiz() {
  const s = story(), r = s.demo.rows, last = r[r.length - 1];
  return [
    { q: 'What does syncing every H steps save, and what does it not save?',
      a: `It saves communication: one sum per H steps instead of one per step. It does not save compute; every worker still does every step. On our ${fmtS(s.slow.s)} sum at ${LINKS[2]} GB/s, H = ${H_PAPER} cuts the sum per step to ${fmtS(s.slowPerStep)} (our arithmetic).` },
    { q: 'What is the outer optimizer in DiLoCo, and what does it work on?',
      a: `The inner optimizer (AdamW) trains each worker for H steps alone. The outer optimizer (Nesterov momentum) then takes the average of the workers' weight changes, the outer gradient, and updates the shared weights. Paper: "${say('outerGrad')}"` },
    { q: 'Why does a longer interval help a slow link more than a fast one?',
      a: `The saving is the sum divided by H. At ${LINKS[0]} GB/s the sum is ${fmtS(s.fast.s)} and the GPUs are already busy ${pct(s.fast.base)} of the time; at ${LINKS[2]} GB/s the sum is ${fmtS(s.slow.s)} and they are busy ${pct(s.slow.base)} (our arithmetic).` },
    { q: 'Compression by 270 times sends fewer bytes. What does it not change?',
      a: `It still syncs every step, so the algorithm stays synchronous, and the paper needed four extra methods to keep accuracy: "${say('fourTricks')}" In the worst case the sparse data also gets denser at every step of the all-reduce: "${say('density')}"` },
    { q: 'What can we not say about Qwen3-8B from these papers?',
      a: `How well it trains with a long interval. DiLoCo's paper: "${say('sizes')}" and "${say('untested')}" Our toy used only ${DEMO.d} numbers and ${DEMO.K} workers: with syncs every ${last.h} steps (once at the end) its error was ${f4(last.err)} against ${f4(r[0].err)} for a sync every step (our arithmetic).` },
  ];
}

// The rows of the DiLoCo paper's Table 2 (150M-parameter model, C4): time in units of one baseline run, perplexity after training.
// The test finds each row in the saved paper text.
export const TABLE2 = [
  { name: 'one worker', time: 1, ppl: PAPER.ppl.base, row: 'Baseline | 0 | 1\\times | 1\\times | 16.23 |' },
  { name: '8x batch', time: 1, ppl: PAPER.ppl.dp8, row: 'Baseline, 8\\times batch size with data parallelism | 8\\times N | 1\\times | 8\\times | 15.30 |' },
  { name: 'DiLoCo', time: 1, ppl: PAPER.ppl.diloco, row: 'DiLoCo | 8\\times\\nicefrac{{N}}{{H}} | 1\\times | 8\\times | 15.02 |' },
  { name: '8x updates', time: 8, ppl: PAPER.ppl.upd8, row: 'Baseline, 8\\times updates | 0 | 8\\times | 8\\times | 14.72 |' },
];
