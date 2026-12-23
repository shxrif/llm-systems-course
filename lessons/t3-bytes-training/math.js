// Lesson 3.3, "Bytes for training": the single source of truth for every fact and number.
// Facts: the saved files under sources/t3-bytes-training/ (README.txt says how each was saved), earlier saved files named there, and the Qwen3-8B index.
// tests/check-t3-bytes-training.mjs finds every quote below, word for word, in its saved file.
import { MODELS, GPUS, KV_DTYPES, bytesPerToken, SOURCES as SK } from '../kv-cache/math.js';
import { SCENE } from '../chunking/math.js';
import { CTX } from '../specdec/math.js';

export const CHECKED = '1 Dec 2026';
const D = 't3-bytes-training/';
const ZP = D + 'zero-1910.02054.txt', ADP = D + 'pytorch-v2.9.0-adam.py', HP = D + 'nvidia-h100.txt';
const UP = 't1-batches-noise-accumulatio/ultrascale-playbook.txt', AMP = 't1-low-precision-without/pytorch-2.9-amp.txt';
const MP = 't0-number-formats/micikevicius-mixed-precision-1710.03740.txt', AP = 't1-adam-adamw/kingma-ba-2014-adam-1412.6980v8.txt';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  zeroModelStates: ['the majority of the memory is occupied by model states', ZP],
  zeroFp16: ['an fp16 copy of the parameters and the gradients', ZP],
  zeroOpt: ['it needs to hold the optimizer states: an fp32 copy of the parameters, momentum and variance', ZP],
  zeroK: ['Mixed-precision Adam has K=12', ZP],
  zeroGpt: ['this leads to a memory requirement of at least', ZP],
  zeroFit: ['it cannot be trained on a single GPU with 32GB memory using Tensorflow or PyTorch', ZP],
  zeroResidual: ['The remaining memory is consumed by activation, temporary buffers and unusable fragmented memory, which we refer to collectively as residual states.', ZP],
  usNoSave: ["mixed precision training itself doesn't save memory; it just distributes the memory differently across the three components", UP],
  usFp32Grad: ['Some libraries store grads in FP32', UP],
  usTable: ['1B 16 GB 20 GB 7B 112 GB 140 GB', UP],
  pyLazy: ['# Lazy state initialization if len(state) == 0:', ADP],
  pyExpAvg: ['state["exp_avg"] = torch.zeros_like( p, memory_format=torch.preserve_format )', ADP],
  ampNoHalf: ['You should not call half() or bfloat16() on your model(s) or inputs when using autocasting.', AMP],
  ampDefault: ['Creates model and optimizer in default precision', AMP],
  master: ['maintaining a master copy of weights in FP32', MP],
  adamLittle: ['has little memory requirements', AP],
  h100: ['GPU Memory 80GB 94GB', HP],
  oom: ['CUDA out of memory. Tried to allocate', D + 'pytorch-v2.9.0-CUDACachingAllocator.cpp'],
  bit8: ['Our 8-bit non-linear quantization reduces these costs to 1 GB and 2 GB.', 't1-beyond-adamw/arxiv-2110.02861-8bit-optimizers.txt'],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  zero: { label: 'Rajbhandari et al., ZeRO: Memory Optimizations Toward Training Trillion Parameter Models (arXiv 1910.02054, version 3)', url: 'https://arxiv.org/abs/1910.02054' },
  ultrascale: { label: 'Hugging Face, The Ultra-Scale Playbook (memory for weights, gradients and optimizer states)', url: 'https://huggingface.co/spaces/nanotron/ultrascale-playbook' },
  pyAdam: { label: 'PyTorch v2.9.0, torch/optim/adam.py', url: 'https://github.com/pytorch/pytorch/blob/v2.9.0/torch/optim/adam.py' },
  amp: { label: 'PyTorch 2.9 documentation, Automatic Mixed Precision package', url: 'https://docs.pytorch.org/docs/2.9/amp.html' },
  mixed: { label: 'Micikevicius et al., Mixed Precision Training (arXiv 1710.03740)', url: 'https://arxiv.org/abs/1710.03740' },
  adam: { label: 'Kingma and Ba, Adam: A Method for Stochastic Optimization (arXiv 1412.6980, version 8)', url: 'https://arxiv.org/html/1412.6980v8' },
  h100: { label: 'NVIDIA H100 Tensor Core GPU page (H100 SXM column)', url: 'https://www.nvidia.com/en-us/data-center/h100/' },
  h100Smi: SK.h100Smi,
  qwenConfig: { label: 'Qwen3-8B config.json (Hugging Face): layers, KV heads and head size, for the cache', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
  allocator: { label: 'PyTorch v2.9.0, c10/cuda/CUDACachingAllocator.cpp: the out-of-memory message', url: 'https://github.com/pytorch/pytorch/blob/v2.9.0/c10/cuda/CUDACachingAllocator.cpp' },
  bit8: { label: 'Dettmers et al., 8-bit Optimizers via Block-wise Quantization (arXiv 2110.02861): one byte for each Adam state', url: 'https://arxiv.org/abs/2110.02861' },
  qwenIndex: { label: 'Qwen3-8B model.safetensors.index.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/model.safetensors.index.json' },
};

export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const f1 = (x) => x.toFixed(1);
export const f4 = (x) => x.toFixed(4);
export const f6 = (x) => x.toFixed(6);
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const gb = (b) => (b / 1e9).toFixed(1);

// ---- settings --------------------------------------------------------------------------------------------------------------
export const QW = { bytes: 16381470720, bytesPer: 2 };    // Qwen3-8B index total_size, BF16 weights
export const GPU = { name: 'H100 SXM', gb: 80 };           // datasheet; we count a GB as a billion bytes
export const B = { bf16: 2, fp32: 4 };                      // bytes per number
// Each recipe: what is kept per parameter, in bytes. Totals are our arithmetic from these parts.
export const RECIPES = [
  { key: 'sgd32', name: 'FP32, plain SGD', note: 'no optimizer states', parts: [['weight', B.fp32], ['gradient', B.fp32]] },
  { key: 'adam32', name: 'FP32, Adam', note: 'PyTorch autocast path', parts: [['weight', B.fp32], ['gradient', B.fp32], ['m', B.fp32], ['v', B.fp32]] },
  { key: 'zero', name: 'BF16 + FP32 copy, Adam', note: 'the ZeRO accounting', parts: [['weight', B.bf16], ['gradient', B.bf16], ['FP32 copy', B.fp32], ['m', B.fp32], ['v', B.fp32]] },
  { key: 'acc32', name: 'same, FP32 gradient sum', note: 'Ultra-Scale second column', parts: [['weight', B.bf16], ['gradient', B.bf16], ['FP32 gradient', B.fp32], ['FP32 copy', B.fp32], ['m', B.fp32], ['v', B.fp32]] },
  { key: 'bf16all', name: 'all BF16, Adam', note: 'no FP32 copy', parts: [['weight', B.bf16], ['gradient', B.bf16], ['m', B.bf16], ['v', B.bf16]] },
];
export const ZERO = { psi: 1.5, weightsGB: 3, totalGB: 24, k: 12 };   // the paper's GPT-2 example, checked against its text
export const US = { rows: [{ b: 1, plain: 16, acc: 20 }, { b: 7, plain: 112, acc: 140 }] };   // the playbook's table (GB for B billion parameters)
export const DEMO = { seed: 7, steps: 1000, scale: 0.01, start: 1 };    // our toy: BF16 weight against FP32 copy
export const RNG = { mul: 48271, mod: 2147483647 };       // Park-Miller, the same in the Python cell

// The serving bill: the course's busy moment (lesson 5.12), 32 chats, each half-way through its answer; the cache per token is lesson 3.2's.
export const SERVE = { chats: SCENE.R, tokens: CTX, perToken: bytesPerToken(MODELS['qwen3-8b'], KV_DTYPES.bf16.bytes) };
export const SIZES = [1, 3, 5, 7];                         // model sizes in billions of parameters, for the fit table
export const STATE8 = 1;                                   // bytes for m, and for v, stored in eight bits
export function bills() {
  const params = QW.bytes / QW.bytesPer, zero = RECIPES.find((r) => r.key === 'zero').parts;
  const cache = SERVE.chats * SERVE.tokens * SERVE.perToken, serve = QW.bytes + cache;
  const rows = zero.map(([name, b], i) => ({ name, serve: i === 0 ? QW.bytes : 0, train: params * b }));
  return { rows, cache, serve, train: rows.reduce((a, r) => a + r.train, 0) };
}
export function fitTable() {
  const params = QW.bytes / QW.bytesPer, card = GPU.gb * 1e9, bpp = RECIPES.find((r) => r.key === 'zero').parts.reduce((a, [, b]) => a + b, 0);
  const rows = [...SIZES.map((b) => ({ name: `${b} billion`, params: b * 1e9 })), { name: 'Qwen3-8B', params }].map((r) => {
    const state = r.params * bpp; return { ...r, state, verdict: state < card ? 'yes' : state === card ? 'nothing left' : 'no' };
  });
  const parts8 = [B.bf16, B.bf16, B.fp32, STATE8, STATE8], bpp8 = parts8.reduce((a, b) => a + b, 0);
  const sizes = rows.filter((r) => r.name !== 'Qwen3-8B'), list = (a) => `${a.slice(0, -1).join(', ')} and ${a.at(-1)}`;
  return { rows, sizesText: list(SIZES), statesText: list(sizes.map((r) => gb(r.state))), parts8, bpp8, state8: params * bpp8, smi: GPUS['h100-sxm'].bytes, smiLeft: GPUS['h100-sxm'].bytes - params * bpp8 };
}

export const FORMULA = {
  rule: 'bytes per parameter = 2 + 2 + K',
  k: 'K = 4 + 4 + 4',
  total: 'training state = parameters × bytes per parameter',
  fit: 'largest model = card memory ÷ bytes per parameter',
};
export const CMD = { state: 'state["exp_avg"]', zerolike: 'torch.zeros_like(p)', step: 'optimizer.step()', autocast: 'torch.autocast' };

// ---- BF16 rounding (round to nearest even on the top 16 bits of a 32-bit float); the Python cell repeats it ------------------
const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);
export function bf16(x) {
  f32[0] = x; let b = u32[0];
  b = (b + 0x7FFF + ((b >>> 16) & 1)) >>> 0;
  u32[0] = (b & 0xFFFF0000) >>> 0;
  return f32[0];
}
// One steady stream of small positive updates, added to a BF16 weight and to an FP32 copy.
export function demo() {
  let x = DEMO.seed, w16 = bf16(DEMO.start), w32 = Math.fround(DEMO.start), exact = DEMO.start, moved = 0, maxU = 0;
  for (let i = 0; i < DEMO.steps; i++) {
    x = (x * RNG.mul) % RNG.mod;
    const u = DEMO.scale * (x / RNG.mod);
    maxU = Math.max(maxU, u);
    const n16 = bf16(w16 + u);
    if (n16 !== w16) moved++;
    w16 = n16; w32 = Math.fround(w32 + u); exact += u;
  }
  const ulp = 2 ** (Math.floor(Math.log2(w16)) - 7);   // gap between neighbouring BF16 numbers at the end (seven stored fraction bits)
  return { w16, w32, exact, moved, lost: DEMO.steps - moved, maxU, ulp, half: ulp / 2 };
}

export function story() {
  const params = QW.bytes / QW.bytesPer, card = GPU.gb * 1e9;
  const rec = {};
  for (const r of RECIPES) {
    const bpp = r.parts.reduce((a, [, b]) => a + b, 0), total = params * bpp;
    rec[r.key] = { ...r, bpp, total, gb: total / 1e9, share: total / card, over: total / card, left: card - total, fits: total <= card };
  }
  const z = rec.zero, weightsGB = QW.bytes / 1e9;
  const kParts = z.parts.slice(2).reduce((a, [, b]) => a + b, 0);
  const gpt = { weights: ZERO.psi * B.bf16, total: ZERO.psi * z.bpp };
  const us = US.rows.map((r) => ({ ...r, plain2: r.b * z.bpp, acc2: r.b * rec.acc32.bpp }));
  const maxB = card / z.bpp / 1e9, maxBAll = card / rec.bf16all.bpp / 1e9;
  return {
    params, card, rec, weightsGB, kParts, optShare: kParts / z.bpp, trainOverWeights: z.bpp / B.bf16, gpt, us,
    bills: bills(), fit: fitTable(),
    maxB, maxBAll, gpus: Math.ceil(z.total / card), short: z.total - card, demo: demo(),
    adamPart: (rec.adam32.bpp - rec.sgd32.bpp) / rec.adam32.bpp,
  };
}

// The lines the Python cell prints (the test compares them with its output).
export function lines() {
  const s = story(), out = [];
  out.push(`Qwen3-8B: ${fmtInt(s.params)} parameters, ${gb(QW.bytes)} GB of BF16 weights`);
  for (const r of RECIPES) { const x = s.rec[r.key]; out.push(`${r.name}: ${r.parts.map(([, b]) => b).join(' + ')} = ${x.bpp} bytes per parameter = ${gb(x.total)} GB`); }
  out.push(`on one ${GPU.name} with ${GPU.gb} GB: the ${s.rec.zero.bpp}-byte recipe needs ${(s.rec.zero.over).toFixed(2)} times the memory; ${s.gpus} cards for the state alone; leftover with all-BF16: ${gb(s.rec.bf16all.left)} GB`);
  out.push(`largest model that fits: ${s.maxB.toFixed(1)} billion parameters at ${s.rec.zero.bpp} bytes, ${s.maxBAll.toFixed(1)} billion at ${s.rec.bf16all.bpp} bytes`);
  out.push(`ZeRO's GPT-2 example: ${ZERO.psi} billion parameters, weights ${s.gpt.weights.toFixed(1)} GB, training state ${s.gpt.total.toFixed(1)} GB`);
  const w = s.bills, f = s.fit;
  out.push(`serving ${SERVE.chats} chats of ${SERVE.tokens} tokens: weights ${gb(QW.bytes)} GB + cache ${gb(w.cache)} GB = ${gb(w.serve)} GB; training state: ${gb(w.train)} GB`);
  out.push(`state against ${GPU.gb} GB: ${f.rows.map((r) => `${r.name} ${gb(r.state)} GB, ${r.verdict}`).join('; ')}`);
  out.push(`with one-byte m and v: ${f.parts8.join(' + ')} = ${f.bpp8} bytes, Qwen3-8B ${gb(f.state8)} GB`);
  const d = s.demo;
  out.push(`demo: ${DEMO.steps} small updates: FP32 copy ends at ${f4(d.w32)}, BF16 only at ${f4(d.w16)}, exact sum ${f4(d.exact)}; the BF16 weight moved in ${d.moved} of ${DEMO.steps} steps`);
  out.push(`at the end the gap between BF16 neighbours is ${f6(d.ulp)}, half of it ${f6(d.half)}, the biggest update ${f4(d.maxU)}`);
  return out;
}

export const WORK = {
  lead: 'Use this when you plan a training run, size a GPU for it, or read an out-of-memory error.',
  rows: [
    { want: 'Estimate the fixed memory of a run before you start.', do: 'Multiply the parameter count by the bytes per parameter of your recipe: weights, gradients, and the optimizer states with any FP32 copy.', check: 'Compare the result with the card memory; leave room for activations, which this count leaves out.' },
    { want: 'Find out which recipe your script really uses.', do: 'Print the dtype of the parameters, the gradients and the optimizer states after the first step.', check: 'Add up their sizes per parameter and compare with the totals in this lesson.' },
    { want: 'Know when the optimizer memory appears.', do: 'Read the memory in use after the forward pass, after backward and after the first optimizer step.', check: 'The optimizer states should show up at the first step; the jump tells you their size.' },
    { want: 'Decide whether lower precision states are safe for you.', do: 'Run a short test with the FP32 copy and without it, same data and seed, and compare the loss curves.', check: 'A gap that grows as the run goes on is the lost-update effect from the demo.' },
  ],
};

export const DEEPER = [
  { title: 'ZeRO: Memory Optimizations Toward Training Trillion Parameter Models', url: SOURCES.zero.url, why: 'The source of this accounting, with the model states split from the residual states and how to share each across GPUs.' },
  { title: 'The Ultra-Scale Playbook', url: SOURCES.ultrascale.url, why: 'The same accounting with a table for common model sizes, and the variant that keeps gradients in FP32.' },
  { title: 'PyTorch, torch/optim/adam.py', url: SOURCES.pyAdam.url, why: 'Shows where the two Adam states are created and that they copy the shape and type of each parameter.' },
  { title: 'Mixed Precision Training', url: SOURCES.mixed.url, why: 'The paper that introduced the FP32 master copy, with the reason for keeping it.' },
];

export function quiz() {
  const s = story(), z = s.rec.zero, d = s.demo;
  return [
    { q: 'Where does 16 bytes per parameter come from?',
      a: `Weights ${B.bf16}, gradients ${B.bf16}, and ${s.kParts} for the optimizer side: an FP32 copy of the weights, Adam's m and Adam's v at ${B.fp32} each. ${z.parts.map(([, b]) => b).join(' + ')} = ${z.bpp}. The ZeRO paper writes the last part as K and gives K = ${ZERO.k} for mixed-precision Adam.` },
    { q: 'Does mixed precision save memory over plain FP32 training with Adam?',
      a: `Not in this count. FP32 with Adam: ${s.rec.adam32.parts.map(([, b]) => b).join(' + ')} = ${s.rec.adam32.bpp}. BF16 with an FP32 copy: ${z.parts.map(([, b]) => b).join(' + ')} = ${z.bpp}. The Ultra-Scale Playbook says: "${say('usNoSave')}". The gain is speed, and smaller activations (our reading).` },
    { q: `How much memory does the fixed state of Qwen3-8B need, and does it fit on one ${GPU.name}?`,
      a: `${fmtInt(s.params)} parameters × ${z.bpp} bytes = ${gb(z.total)} GB, which is ${times(z.over)} the ${GPU.gb} GB of the card, before activations (our arithmetic). It does not fit. The BF16 weights alone are ${gb(QW.bytes)} GB.` },
    { q: 'Why keep an FP32 copy of the weights at all?',
      a: `A BF16 weight cannot take a very small update: it rounds back to the same value. In our toy, ${fmtInt(DEMO.steps)} small updates moved the FP32 copy to ${f4(d.w32)} but the BF16-only weight to ${f4(d.w16)}, and it moved in only ${d.moved} steps (our arithmetic, a made-up stream).` },
    { q: 'What does the 16-byte count leave out?',
      a: `Activations, temporary buffers and unusable fragmented memory, which the ZeRO paper calls residual states. Activations are lesson 3.4. Even with no activations, ${fmtInt(s.params)} parameters at ${z.bpp} bytes need ${gb(z.total)} GB, ${gb(s.short)} GB more than one card has (our arithmetic).` },
  ];
}
