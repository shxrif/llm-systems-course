// Lesson 6.5, "ZeRO stages": the single source of truth for every fact and number.
// Facts: the saved files under sources/t6-zero-stages/ (README.txt says how each was saved), the H100 page of lesson 3.3 and the Qwen3-8B index.
// tests/check-t6-zero-stages.mjs finds every quote below, word for word, in its saved file.
import { QW, GPU, B, fmtInt } from '../t3-bytes-training/math.js';
import { N, SIZE, LINK_GBPS, RNG } from '../t4-ring-allreduce/math.js';

export { fmtInt, N, SIZE, LINK_GBPS, RNG, QW, GPU, B };
export const CHECKED = '1 Dec 2026';
const D = 't6-zero-stages/';
const ZP = D + 'zero-1910.02054.txt', FP = D + 'pytorch-v2.9.0-fsdp-api.py', DP = D + 'deepspeed-v0.17.0-zero-config.py', HP = 't3-bytes-training/nvidia-h100.txt';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  k12: ['Mixed-precision Adam has K=12', ZP],
  opt: ['an fp32 copy of the parameters, momentum and variance', ZP],
  s1: ['4x memory reduction, same communication volume as DP', ZP],
  s2: ['8x memory reduction, same communication volume as DP', ZP],
  s3: ['Memory reduction is linear with DP degree', ZP],
  s3comm: ['There is a modest 50% increase in communication volume.', ZP],
  groupOpt: ['we group the optimizer states into', ZP],
  s1gather: ['We perform an all-gather across the data parallel process at the end of each training step to get the fully updated parameters across all data parallel process.', ZP],
  rs: ['Effectively this is a Reduce-Scatter operation, where gradients corresponding to different parameters are reduced to different process.', ZP],
  bucket: ['we use a bucketization strategy, where we bucketize all the gradients corresponding to a particular partition, and perform reduction on the entire bucket at once.', ZP],
  bcast: ['they are received from the appropriate data parallel process through broadcast.', ZP],
  discard: ['Once the forward propagation for that partition is done, the parameters can be discarded.', ZP],
  s2volume: ['exactly the same as the baseline DP.', ZP],
  s3volume: ['which is 1.5x compared to the baseline.', ZP],
  tableRow: ['64 31.4 16.6 1.88', ZP],
  residual: ['The remaining memory is consumed by activation, temporary buffers and unusable fragmented memory, which we refer to collectively as residual states.', ZP],
  zeroR: ['ZeRO-R', ZP],
  fsdpFull: ['Parameters, gradients, and optimizer states are sharded. For the parameters, this strategy unshards (via all-gather) before the forward, reshards after the forward, unshards before the backward computation, and reshards after the backward computation.', FP],
  fsdpGradOp: ['Gradients and optimizer states are sharded during computation, and additionally, parameters are sharded outside computation.', FP],
  fsdpNo: ['are not sharded but instead replicated across ranks', FP],
  dsStages: ['Stage 0, 1, 2, and 3 refer to disabled, optimizer state partitioning, and optimizer+gradient state partitioning, and optimizer+gradient+parameter partitioning, respectively.', DP],
  h100: ['GPU Memory 80GB 94GB', HP],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  zero: { label: 'Rajbhandari et al., ZeRO: Memory Optimizations Toward Training Trillion Parameter Models (arXiv 1910.02054, version 3)', url: 'https://arxiv.org/abs/1910.02054' },
  fsdp: { label: 'PyTorch v2.9.0, torch/distributed/fsdp/api.py (ShardingStrategy)', url: 'https://github.com/pytorch/pytorch/blob/v2.9.0/torch/distributed/fsdp/api.py' },
  deepspeed: { label: 'DeepSpeed v0.17.0, deepspeed/runtime/zero/config.py', url: 'https://github.com/deepspeedai/DeepSpeed/blob/v0.17.0/deepspeed/runtime/zero/config.py' },
  h100: { label: 'NVIDIA H100 Tensor Core GPU page (H100 SXM column)', url: 'https://www.nvidia.com/en-us/data-center/h100/' },
  qwenIndex: { label: 'Qwen3-8B model.safetensors.index.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/model.safetensors.index.json' },
};

// ---- the running example (lesson 3.3): Qwen3-8B, mixed-precision Adam, the 8 GPUs of one node ----------------------------------
// Bytes per parameter: BF16 weight 2, BF16 gradient 2, optimizer states K = 12 (FP32 master copy, momentum, variance: 4 + 4 + 4).
export const K = 12;
export const STAGES = [
  { stage: 0, name: 'plain data parallel', short: 'plain', shards: [] },
  { stage: 1, name: 'optimizer states sharded', short: 'optimizer', shards: ['opt'] },
  { stage: 2, name: 'plus gradients sharded', short: '+ gradients', shards: ['opt', 'grad'] },
  { stage: 3, name: 'plus parameters sharded', short: '+ parameters', shards: ['opt', 'grad', 'param'] },
];
export const PAPER = { psi: 7.5e9, n: 64, rows: [120, 31.4, 16.6, 1.88] };       // Figure 1 and Table 1 of the paper
const parts = (st, n) => ({ param: B.bf16 / (st.shards.includes('param') ? n : 1), grad: B.bf16 / (st.shards.includes('grad') ? n : 1), opt: K / (st.shards.includes('opt') ? n : 1) });
export const perParam = (st, n) => { const p = parts(st, n); return p.param + p.grad + p.opt; };
export const COLLECTIVES = [2, 2, 2, 3];       // in units of "one pass over the weights" (paper: 2, 2, 2 and 3 times the parameter count)

export function story(n = N) {
  const psi = QW.bytes / QW.bytesPer, card = GPU.gb * 1e9;
  const rows = STAGES.map((st) => {
    const p = parts(st, n), bpp = p.param + p.grad + p.opt, total = psi * bpp;
    return { ...st, ...p, bpp, total, paramB: psi * p.param, gradB: psi * p.grad, optB: psi * p.opt, fits: total <= card, left: card - total };
  });
  const base = rows[0];
  rows.forEach((r) => { r.over = base.total / r.total; r.saved = base.total - r.total; });
  const minN = rows.map((r) => { let k = 1; while (k < 1e5 && psi * perParam(r, k) > card) k++; return psi * perParam(r, k) <= card ? k : null; });
  const per = SIZE * (n - 1) / n;
  const comm = rows.map((r, i) => ({ stage: r.stage, colls: COLLECTIVES[i], bytes: COLLECTIVES[i] * per, s: (COLLECTIVES[i] * per) / (LINK_GBPS * 1e9), vs: COLLECTIVES[i] / COLLECTIVES[0] }));
  const paper = STAGES.map((st) => PAPER.psi * perParam(st, PAPER.n) / 1e9);
  const paperFmt = paper.slice(1).map((v, i) => (i === STAGES.length - 2 ? v.toFixed(2) : v.toFixed(1)));
  return { paperFmt, paperB: PAPER.psi / 1e9, n, psi, card, rows, base, minN, per, comm, paper, floor: { s1: 4 * psi, s2: 2 * psi }, limits: [1, 4, 8, n].map((x) => x), demo: demo() };
}

// ---- the demo (ours): P = 16 numbers, 4 GPUs, one number of momentum, Park-Miller targets, the same in the Python cell ---------
// Every GPU sees its own data (a target number per weight); the loss per GPU is (w - target)^2 / 2, so its gradient is w - target.
// The update is momentum SGD in numbers that stay exact in binary (m = (m + g) / 2, w = w - m / 4), so every stage must match plain.
export const DEMO = { n: 4, p: 16, steps: 3, seed: 7, show: 4 };
const sliceOf = (v, r, sz) => v.slice(r * sz, (r + 1) * sz);
export function demo(c = DEMO) {
  const { n, p, steps, seed } = c, sz = p / n;
  let x = seed;
  const target = Array.from({ length: n }, () => Array.from({ length: p }, () => { x = (x * RNG.mul) % RNG.mod; return x % 10; }));
  const out = [];
  for (const st of STAGES) {
    const sh = (what) => st.shards.includes(what);
    let sent = 0;
    // weights: one full copy per GPU, or one shard per GPU
    let w = Array.from({ length: n }, () => (sh('param') ? new Array(sz).fill(0) : new Array(p).fill(0)));
    let m = Array.from({ length: n }, () => new Array(sh('opt') ? sz : p).fill(0));
    for (let t = 0; t < steps; t++) {
      let full = w;
      if (sh('param')) {                                           // all-gather before the forward pass, again before the backward pass
        const whole = [].concat(...w); sent += 2 * (n - 1) * sz;
        full = w.map(() => whole);
      }
      const g = full.map((wr, r) => wr.map((v, i) => v - target[r][i]));       // each GPU's own gradient
      const avg = Array.from({ length: p }, (_, i) => g.reduce((a, gr) => a + gr[i], 0) / n);
      sent += (sh('opt') ? 1 : 2) * (n - 1) * sz;                  // plain: all-reduce = reduce-scatter + all-gather; sharded: only the reduce-scatter of the gradients
      if (!sh('opt')) {                                            // every GPU updates everything
        m = m.map((mr) => mr.map((v, i) => (v + avg[i]) / 2));
        w = w.map((wr, r) => wr.map((v, i) => v - m[r][i] / 4));
      } else if (!sh('param')) {                                   // every GPU updates its shard, then the shards are all-gathered
        const nm = m.map((mr, r) => mr.map((v, i) => (v + avg[r * sz + i]) / 2)); m = nm;
        const part = w.map((wr, r) => sliceOf(wr, r, sz).map((v, i) => v - m[r][i] / 4));
        const whole = [].concat(...part); w = w.map(() => whole.slice()); sent += (n - 1) * sz;      // all-gather of the updated weights
      } else {                                                     // parameters stay sharded: update the shard in place
        m = m.map((mr, r) => mr.map((v, i) => (v + avg[r * sz + i]) / 2));
        w = w.map((wr, r) => wr.map((v, i) => v - m[r][i] / 4));
      }
    }
    const final = sh('param') ? [].concat(...w) : w[0];
    out.push({
      stage: st.stage, held: (sh('param') ? sz : p) + (sh('grad') ? sz : p) + (sh('opt') ? sz : p), sent: sent / steps,
      first: final.slice(0, c.show), final,
    });
  }
  out.forEach((o) => { o.same = o.final.every((v, i) => v === out[0].final[i]); });
  return out;
}

// The lines the Python cell prints (the test compares them with its output).
export const f4 = (v) => v.toFixed(4);
export function lines() {
  return demo().map((o) => `stage ${o.stage}: holds ${o.held} numbers per GPU, sends ${o.sent} per step, same weights as plain: ${o.same ? 'yes' : 'no'}, w[0..${DEMO.show - 1}] = ${o.first.map(f4).join(' ')}`);
}

// ---- formatting ---------------------------------------------------------------------------------------------------------------
export const gb = (b) => (b / 1e9).toFixed(1);
export const gb2 = (b) => (b / 1e9).toFixed(2);
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const fmtMs = (s, d = 0) => `${(s * 1000).toFixed(d)} ms`;
export const FORMULA = {
  base: '2Ψ + 2Ψ + KΨ = 16Ψ bytes',
  s1: '4Ψ + 12Ψ ÷ N',
  s2: '2Ψ + 14Ψ ÷ N',
  s3: '16Ψ ÷ N',
  bytes: '(N − 1) ÷ N × size, per collective',
};
export const EXPR = {
  psi: `${fmtInt(QW.bytes)} bytes ÷ ${QW.bytesPer} bytes per parameter = ${fmtInt(QW.bytes / QW.bytesPer)} parameters`,
  s1: `4 × Ψ + 12 × Ψ ÷ ${N}`,
  each: `${gb2(SIZE)} GB × (${N} − 1) ÷ ${N} = ${gb2(SIZE * (N - 1) / N)} GB`,
};
export const CMD = {
  fsdp: 'ShardingStrategy.FULL_SHARD',
  fsdpGradOp: 'ShardingStrategy.SHARD_GRAD_OP',
  fsdpNo: 'ShardingStrategy.NO_SHARD',
  ds: '"zero_optimization": {"stage": 2}',
};

export const WORK = {
  lead: 'Use this when a full copy of the model states does not fit on one GPU and you train with data parallelism across several.',
  rows: [
    { want: 'Find out whether you need sharding at all.', do: 'Count bytes per parameter for your recipe (weights, gradients, optimizer states) and multiply by the parameter count.', check: 'Compare with the GPU memory minus room for activations. If it fits with room to spare, plain data parallel is simpler.' },
    { want: 'Pick the smallest stage that fits.', do: 'Try the optimizer-state stage first, then gradients, then parameters. Each later stage saves more memory and costs more.', check: 'The parameters stage is the only one that adds communication; measure the step time before and after.' },
    { want: 'Choose it in your framework.', do: 'In DeepSpeed set the stage in `zero_optimization`. In PyTorch FSDP use `ShardingStrategy`: `SHARD_GRAD_OP` is the gradients stage, `FULL_SHARD` the parameters stage.', check: 'Read the memory peak after the first steps, not only the first one: optimizer states appear at the first optimizer step.' },
    { want: 'Keep activations in view.', do: 'The three stages shard model states only. Activations, buffers and fragmentation stay per GPU.', check: 'If you run out of memory with a stage that should fit, look at activations (recompute) before changing the stage.' },
  ],
};

export const DEEPER = [
  { title: 'The ZeRO paper', url: SOURCES.zero.url, why: 'The original paper: the memory accounting, the three stages, the communication volumes, and the ZeRO-R part for the memory the stages do not shard.' },
  { title: 'PyTorch FSDP sharding strategies', url: SOURCES.fsdp.url, why: 'What FULL_SHARD, SHARD_GRAD_OP and NO_SHARD each shard and when they gather and reshard.' },
  { title: 'DeepSpeed ZeRO config', url: SOURCES.deepspeed.url, why: 'Where the stage is chosen in DeepSpeed, with the offload and bucket options that sit beside it.' },
];

export function quiz() {
  const s = story(), [a, b, c, d] = s.rows;
  return [
    { q: `With Adam in mixed precision, how many bytes per parameter does plain data parallel hold on every GPU, and where do they go?`,
      a: `${a.bpp} bytes: ${B.bf16} for the weight, ${B.bf16} for its gradient and ${K} for the optimizer states (FP32 master copy, momentum, variance). For Qwen3-8B that is ${gb(a.total)} GB per GPU (our arithmetic), more than the ${GPU.gb} GB of an ${GPU.name}.` },
    { q: `Which stage shards what, and what is each stage's formula for bytes per parameter on ${s.n} GPUs?`,
      a: `The optimizer stage shards the optimizer states: ${FORMULA.s1} = ${b.bpp} bytes. The gradients stage adds the gradients: ${FORMULA.s2} = ${c.bpp} bytes. The parameters stage adds the weights: ${FORMULA.s3} = ${d.bpp} bytes. Cumulative: each stage keeps the one before.` },
    { q: 'Why do the first two stages cost no extra communication?',
      a: `A plain all-reduce is a reduce-scatter followed by an all-gather. The sharded stages do the reduce-scatter on the gradients, update their own shard, and all-gather the updated weights: the same two collectives, so the paper's words: "${say('s2volume')}"` },
    { q: 'Why does the parameters stage cost one more collective?',
      a: `The weights are no longer on every GPU. They are all-gathered before the forward pass and again before the backward pass, then dropped, on top of the gradients' reduce-scatter. That is ${s.comm[3].colls} collectives instead of ${s.comm[0].colls}: ${times(s.comm[3].vs, 1)}, which the paper puts as: "${say('s3comm')}"` },
    { q: `After the optimizer stage alone, can enough GPUs train a model of any size?`,
      a: `No. The weights and gradients stay on every GPU, so the memory cannot fall below ${gb(s.floor.s1)} GB however many GPUs there are (our arithmetic, for Qwen3-8B). Only the parameters stage keeps shrinking as GPUs are added.` },
  ];
}
