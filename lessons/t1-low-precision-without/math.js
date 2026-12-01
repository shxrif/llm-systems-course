// Lesson 1.11, "Low precision without losing updates": the single source of truth for every fact and number.
// Facts: the saved files under sources/ (sources/t1-low-precision-without/README.txt says how each was saved).
// tests/check-t1-low-precision-without.mjs finds every quote below, word for word, in its saved file.
import { LR, INIT, data, grads } from '../t1-gradient-bugs/math.js';

export { LR, INIT };
export const CHECKED = '27 Nov 2026';
const D = 't1-low-precision-without/';
const MP = 't0-number-formats/micikevicius-mixed-precision-1710.03740.txt', BF = 't0-number-formats/kalamkar-bfloat16-1905.12322.txt';
const US = 't1-batches-noise-accumulatio/ultrascale-playbook.txt', GS = D + 'pytorch-v2.9.0-grad_scaler.py', AMP = D + 'pytorch-2.9-amp.txt';

// ---- quotes: [text, path under sources/] ---------------------------------------------------------------------------------
export const Q = {
  mpThree: ['maintaining a master copy of weights in FP32, loss-scaling that minimizes gradient values becoming zeros, and FP16 arithmetic with accumulation in FP32', MP],
  mpSmall: ['These small valued gradients would become zero in the optimizer when multiplied with the learning rate and adversely affect the model accuracy.', MP],
  mpRatio: ['This can happen when the magnitude of a normalized weight value is at least 2048 times larger that of the weight update.', MP],
  mpShift: ['Since FP16 has 10 bits of mantissa, the implicit bit must be right-shifted by 11 or more positions to potentially create a zero', MP],
  mpMaster: ['an FP32 master copy of weights is maintained and updated with the weight gradient during the optimizer step', MP],
  mpCopy: ['In each iteration an FP16 copy of the master weights is used in the forward and backward pass', MP],
  mpLoss: ['while updating FP16 weights results in 80% relative accuracy loss', MP],
  mpZeros: ['and 67% of values are zero.', MP],
  mpOccupy: ['to occupy more of the representable range and preserve values that are otherwise lost to zeros', MP],
  mpChain: ['By chain rule back-propagation ensures that all the gradient values are scaled by the same amount.', MP],
  mpUnscale: ['Weight gradients must be unscaled before weight update to maintain the update magnitudes as in FP32 training.', MP],
  mpSsd: ['This particular network diverges when gradients are not scaled, but scaling them by a factor of 8 (increasing the exponents by 3) is sufficient to match the accuracy achieved with FP32 training.', MP],
  mpNoDown: ['There is no downside to choosing a large scaling factor as long as it does not cause overflow during back-propagation', MP],
  mpOver: ['overflows will result in infinities and NaNs in the weight gradients which will irreversibly damage the weights after an update', MP],
  mpMax: ['so that its product with the maximum absolute gradient value is below 65,504 (the maximum value representable in FP16)', MP],
  mpDyn: ['Loss-scaling factor could be dynamically increased or decreased by inspecting the weight gradients for overflow, skipping weight updates when an overflow is detected.', MP],
  ampFlush: ['These values will flush to zero', AMP],
  ampScale: ["multiplies the network's loss(es) by a scale factor and invokes a backward pass on the scaled loss(es)", AMP],
  gsBest: ['the optimal scale factor is the largest factor that can be used without incurring inf or NaN gradient values', GS],
  gsRare: ['After that, step skipping should occur rarely (once every few hundred or thousand iterations).', GS],
  bfRange: ['the range of values it can represent is the same as that of IEEE 754 floating-point format (FP32)', BF],
  bfNoScale: ['The extended dynamic range can now represent smaller gradient values without applying complicated loss scaling methods', BF],
  bfCopy: ['Quantlib is also employed to modify a copy of the FP32 weights to BFLOAT16 for the forward pass.', BF],
  usNoSave: ["Interestingly, mixed precision training itself doesn't save memory; it just distributes the memory differently across the three components", US],
  usAct: ['reduces the activation memory requirements during the forward pass, which as we saw in the graph above is a large part of the memory usage', US],
  usDefault: ['The default nowadays for mixed precision training is to generally use BF16 for most of the computations', US],
  usAcc: ['adds another 4 bytes over full precision training if we accumulate gradients in FP32', US],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  mixed: { label: 'Micikevicius et al., Mixed Precision Training (arXiv 1710.03740)', url: 'https://arxiv.org/abs/1710.03740' },
  bf16: { label: 'Kalamkar et al., A Study of BFLOAT16 for Deep Learning Training (arXiv 1905.12322)', url: 'https://arxiv.org/abs/1905.12322' },
  ultra: { label: 'Hugging Face, The Ultra-Scale Playbook (mixed precision and memory sections)', url: 'https://huggingface.co/spaces/nanotron/ultrascale-playbook' },
  amp: { label: 'PyTorch 2.9 documentation, Automatic Mixed Precision package', url: 'https://docs.pytorch.org/docs/2.9/amp.html' },
  scaler: { label: 'PyTorch v2.9.0 source, torch/amp/grad_scaler.py', url: 'https://github.com/pytorch/pytorch/blob/v2.9.0/torch/amp/grad_scaler.py' },
  qwenIndex: { label: 'Qwen3-8B model.safetensors.index.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/model.safetensors.index.json' },
};

export const p2 = (k) => `2^${k}`;
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const f4 = (x) => x.toFixed(4);
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
// scientific notation as Python prints it (two-digit exponent at least)
export const sci = (x, d = 2) => x.toExponential(d).replace(/e([+-])(\d)$/, 'e$10$2');
export const gb = (b) => (b / 1e9).toFixed(1);
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell
export const pm = (x) => (x * RNG.mul) % RNG.mod;

export const FORMULA = {
  scale: 'scaled loss = loss × S',
  unscale: 'gradient = scaled gradient ÷ S',
  step: 'w = w - lr × g',
  absorb: 'w survives the update only if u > w ÷ 2^(m + 1)',
  ulp: 'gap between neighbours near w = w ÷ 2^m (about)',
  mem: 'bytes = parameters × (weights + gradients + master + two Adam states)',
  fp32: '4 + 4 + 8 = 16 bytes per parameter',
  mixed: '2 + 2 + 4 + 8 = 16 bytes per parameter',
  mixedAcc: '2 + 2 + 4 + 4 + 8 = 20 bytes per parameter',
};
export const CMD = { scaler: 'torch.amp.GradScaler', autocast: 'torch.autocast', dtype: 'torch.bfloat16' };

// ---- number formats (bits: sign 1, exponent e, mantissa m). Max, smallest normal, smallest subnormal are derived. -------------
export const FMT = { fp32: { name: 'FP32', e: 8, m: 23 }, fp16: { name: 'FP16', e: 5, m: 10 }, bf16: { name: 'BF16', e: 8, m: 7 } };
for (const f of Object.values(FMT)) {
  f.bias = 2 ** (f.e - 1) - 1; f.emax = f.bias; f.emin = 1 - f.bias;
  f.max = (2 - 2 ** -f.m) * 2 ** f.emax; f.minN = 2 ** f.emin; f.minS = 2 ** (f.emin - f.m);
}
// what the Kalamkar table prints (their rounding; BF16's maximum is printed 3.38 by the paper)
export const PAPER = { fp16: ['6.55', '4', '6.10', '-5', '5.96', '-8'], fp32: ['3.40', '38', '1.17', '-38', '1.40', '-45'], bf16max: '3.38' };

// round half to even
const rhe = (q) => { const fl = Math.floor(q), d = q - fl; return d < 0.5 ? fl : d > 0.5 ? fl + 1 : (fl % 2 === 0 ? fl : fl + 1); };
// Round x to the nearest number the format can hold (ties to even); too big becomes Infinity; tiny becomes 0.
export function rnd(x, f) {
  if (x === 0 || !isFinite(x)) return x;
  const a = Math.abs(x), sg = x < 0 ? -1 : 1;
  let e = Math.floor(Math.log2(a));
  if (2 ** e > a) e--; else if (2 ** (e + 1) <= a) e++;
  e = Math.max(e, f.emin);
  const ulp = 2 ** (e - f.m), r = rhe(a / ulp) * ulp;
  return r > f.max ? sg * Infinity : sg * r;
}

// ---- settings of our own demos -----------------------------------------------------------------------------------------------
export const GRAD = { n: 20000, lo: -30, hi: 0, ks: [0, 4, 8, 14, 15, 16] };                    // made-up gradients: size 2^e, e from lo to hi
export const UPD = { w0: 1.0, steps: 1000, ups: [0.0003, 0.001] };                          // a weight of one gets the same small update 1000 times
export const DYN = { steps: 20000, seed: 11, init: 65536, grow: 2, back: 0.5, every: 2000, base: [-8, 0], spikeOdds: 4000, spikeUp: 4 };   // GradScaler defaults; the gradients are made up
export const QW = { bytes: 16381470720, bytesPer: 2 };                                      // Qwen3-8B index total_size, BF16
export const MEM = { fp32: 4 + 4 + 8, mixed: 2 + 2 + 4 + 8, mixedAcc: 2 + 2 + 4 + 4 + 8 };

// ---- the maths (the Python cell repeats every line of it) -------------------------------------------------------------------
export function gradients() {
  let x = 7; const span = GRAD.hi - GRAD.lo + 1, gs = [];
  for (let i = 0; i < GRAD.n; i++) { x = pm(x); const e = GRAD.lo + (x % span); x = pm(x); gs.push((1 + (x % 1000) / 1000) * 2 ** e); }
  return gs;
}
export function scaleRows() {
  const gs = gradients();
  return GRAD.ks.map((k) => {
    const S = 2 ** k; let lost = 0, over = 0, lostBf = 0;
    for (const g of gs) { const v = rnd(g * S, FMT.fp16); if (v === 0) lost++; else if (v === Infinity) over++; if (rnd(g * S, FMT.bf16) === 0) lostBf++; }
    return { k, S, lost: lost / gs.length, over: over / gs.length, lostBf: lostBf / gs.length };
  });
}
// the same small update added to a weight many times, kept in different formats. fp32 master: add in FP32, show the FP16 copy.
export function updateRows() {
  return UPD.ups.map((u) => {
    const run = (f) => { let w = UPD.w0; for (let t = 0; t < UPD.steps; t++) w = rnd(w + u, f); return w; };
    const w32 = run(FMT.fp32);
    return { u, ideal: UPD.w0 + UPD.steps * u, fp32: w32, fp16: run(FMT.fp16), bf16: run(FMT.bf16), copy16: rnd(w32, FMT.fp16) };
  });
}
export function dynamic() {
  let x = DYN.seed, scale = DYN.init, good = 0, skipped = 0, fixedSkipped = 0, grew = 0, lo = scale, hi = scale;
  for (let t = 0; t < DYN.steps; t++) {
    x = pm(x); let e = DYN.base[0] + (x % (DYN.base[1] - DYN.base[0] + 1));
    x = pm(x); if (x % DYN.spikeOdds === 0) e += DYN.spikeUp;
    const p = 2 ** e;
    if (rnd(p * DYN.init, FMT.fp16) === Infinity) fixedSkipped++;
    if (rnd(p * scale, FMT.fp16) === Infinity) { skipped++; scale *= DYN.back; good = 0; }
    else { good++; if (good === DYN.every) { scale *= DYN.grow; good = 0; grew++; } }
    lo = Math.min(lo, scale); hi = Math.max(hi, scale);
  }
  return { skipped, fixedSkipped, grew, final: scale, lo, hi };
}

export function story() {
  const params = QW.bytes / QW.bytesPer;
  const g = grads(INIT.w1, INIT.w2, data());
  const toyUpdate = Math.abs(LR * g.g1);
  const ratio = { fp16: 2 ** (FMT.fp16.m + 1), bf16: 2 ** (FMT.bf16.m + 1), fp32: 2 ** (FMT.fp32.m + 1) };
  const sc = scaleRows(), up = updateRows(), dyn = dynamic();
  const mem = { params, fp32: MEM.fp32 * params, mixed: MEM.mixed * params, mixedAcc: MEM.mixedAcc * params,
    weights16: 2 * params, master: 4 * params, adam: 8 * params };
  const relErr = { fp16: 2 ** -(FMT.fp16.m + 1), bf16: 2 ** -(FMT.bf16.m + 1) };
  const initK = Math.log2(DYN.init), weightBytes = params * QW.bytesPer;
  return { weightBytes, initK, bits16: 1 + FMT.fp16.e + FMT.fp16.m, bits32: 1 + FMT.fp32.e + FMT.fp32.m, paperBf: PAPER.bf16max, params, toy: { w1: INIT.w1, g1: g.g1, lr: LR, update: toyUpdate, ratio: INIT.w1 / toyUpdate }, ratio, sc, up, dyn, mem, relErr,
    fmax: FMT.fp16.max, rangeFp16: FMT.fp16.max / FMT.fp16.minS, tooBig: sc.find((r) => r.over > 0) };
}

// The lines the Python cell prints (the test compares them with its output).
export function lines() {
  const s = story(), out = [];
  for (const f of Object.values(FMT)) out.push(`${f.name}: 1 sign, ${f.e} exponent, ${f.m} mantissa bits; largest ${sci(f.max)}, smallest normal ${sci(f.minN)}, smallest nonzero ${sci(f.minS)}`);
  out.push(`FP16 round trips: 65520 -> ${rnd(65520, FMT.fp16)}, 65519 -> ${rnd(65519, FMT.fp16)}, 2^-25 -> ${rnd(2 ** -25, FMT.fp16)}, 1.0001 * 2^-25 -> ${sci(rnd(1.0001 * 2 ** -25, FMT.fp16))}`);
  out.push(`our made-up gradients: ${fmtInt(GRAD.n)} values, sizes 2^${GRAD.lo} to 2^${GRAD.hi}`);
  for (const r of s.sc) out.push(`scale 2^${r.k} = ${fmtInt(r.S)}: FP16 zero ${pct(r.lost)}, FP16 overflow ${pct(r.over, 2)}, BF16 zero ${pct(r.lostBf)}`);
  for (const r of s.up) out.push(`update ${r.u} x ${fmtInt(UPD.steps)} from ${f1(UPD.w0)}: ideal ${r.ideal.toFixed(4)}, FP32 ${r.fp32.toFixed(4)}, FP16 ${r.fp16.toFixed(4)}, BF16 ${r.bf16.toFixed(4)}, FP32 master then FP16 copy ${r.copy16.toFixed(4)}`);
  out.push(`ratios weight over update that can vanish: FP16 ${fmtInt(s.ratio.fp16)}, BF16 ${fmtInt(s.ratio.bf16)}, FP32 ${fmtInt(s.ratio.fp32)}`);
  out.push(`toy of lesson 1.3: weight ${s.toy.w1}, gradient ${f4(s.toy.g1)}, update ${f4(s.toy.update)}, ratio ${f2(s.toy.ratio)}`);
  const d = s.dyn;
  out.push(`dynamic scale over ${fmtInt(DYN.steps)} steps: skipped ${d.skipped}, grew ${d.grew} times, final ${fmtInt(d.final)}, lowest ${fmtInt(d.lo)}, highest ${fmtInt(d.hi)}; fixed 2^16 would skip ${fmtInt(d.fixedSkipped)}`);
  out.push(`Qwen3-8B parameters ${fmtInt(s.params)}; bytes FP32 ${fmtInt(s.mem.fp32)}, BF16 mixed ${fmtInt(s.mem.mixed)}, BF16 mixed with FP32 gradients ${fmtInt(s.mem.mixedAcc)}`);
  return out;
}

export const WORK = {
  lead: 'Use this when a mixed-precision run shows zero gradients, NaN losses or a loss curve that is flat from the start.',
  rows: [
    { want: 'Choose a half-precision format for a new run.', do: 'On hardware that supports BF16, use BF16 with autocast and an FP32 master copy; use FP16 only when you must, and then add a gradient scaler.', check: 'Read the first hundred steps of loss. A scaler that skips many steps early is normal; one that keeps skipping is not.' },
    { want: 'Tell whether gradients are underflowing in FP16.', do: 'Log the fraction of exactly zero gradient entries per layer, before and after scaling.', check: 'The fraction should fall a lot after scaling. If it stays high, check the loss and the model, not the scale.' },
    { want: 'Tell whether updates are vanishing next to large weights.', do: 'Compare the size of a typical update with the size of the weight it changes, once per layer, in the format that stores the weight.', check: 'If the weight is far larger than the update times the format limit, keep that weight in FP32.' },
    { want: 'Budget memory for a mixed-precision run.', do: 'Add the weights, gradients, FP32 master copy and both optimizer states per parameter, then multiply by the parameter count.', check: 'Compare your total with the memory your framework reports after the first optimizer step.' },
  ],
};

export const DEEPER = [
  { title: 'Micikevicius et al., Mixed Precision Training', url: SOURCES.mixed.url, why: 'The three fixes (master copy, loss scaling, FP32 accumulation) and the experiments that justify each.' },
  { title: 'Kalamkar et al., the BF16 training study', url: SOURCES.bf16.url, why: 'Why a format with the range of FP32 needs no loss scaling, and how BF16 training is arranged.' },
  { title: 'PyTorch GradScaler source', url: SOURCES.scaler.url, why: 'The exact rules for skipping a step, shrinking the scale and growing it again.' },
  { title: 'The Ultra-Scale Playbook', url: SOURCES.ultra.url, why: 'How mixed precision changes memory per parameter and why it does not save weights memory.' },
];

export function quiz() {
  const s = story(), r0 = s.sc[0], rBig = s.tooBig;
  return [
    { q: 'Why do gradients turn into exact zeros in FP16, and why is that silent?',
      a: `FP16 cannot hold a nonzero value below about ${sci(FMT.fp16.minS)}. A smaller gradient rounds to zero, with no error. In our made-up gradients, ${pct(r0.lost)} became zero at scale 1 (our arithmetic). PyTorch's docs: "${say('ampFlush')}"` },
    { q: 'What does loss scaling do, and why must you unscale before the optimizer step?',
      a: `It multiplies the loss by S, so the chain rule scales every gradient by S and lifts small ones out of the zero zone. Then you divide by S so the update size is the same as in FP32 training. The paper: "${say('mpUnscale')}"` },
    { q: 'Why not choose a huge scale?',
      a: `Scaled gradients can pass the FP16 maximum, ${fmtInt(s.fmax)}, and become infinity. In our made-up gradients a scale of ${fmtInt(rBig.S)} overflowed ${pct(rBig.over, 2)} of values (our arithmetic). The paper: "${say('mpOver')}"` },
    { q: 'A weight is 1.0 and each update is 0.0003. What happens in FP16, in BF16 and with an FP32 master copy?',
      a: `Both 16-bit formats lose the update: after ${fmtInt(UPD.steps)} steps the weight is still ${s.up[0].fp16.toFixed(1)} in FP16 and ${s.up[0].bf16.toFixed(1)} in BF16, while the FP32 copy reaches ${s.up[0].fp32.toFixed(4)} (our arithmetic). That is why BF16 runs keep an FP32 master copy too.` },
    { q: `Does mixed precision shrink the memory of a Qwen3-8B training run?`,
      a: `Not for the weights and optimizer. Our arithmetic: ${gb(s.mem.fp32)} GB in FP32 and ${gb(s.mem.mixed)} GB with BF16 plus an FP32 master copy, or ${gb(s.mem.mixedAcc)} GB with FP32 gradients. The playbook: "${say('usNoSave')}"` },
  ];
}
