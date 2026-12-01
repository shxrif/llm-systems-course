// Lesson 8.8, "QLoRA": the single source of truth for every fact and number.
// Facts: the saved files under sources/t8-qlora/ (README.txt says how each was saved), plus the Qwen3 configs saved earlier.
// tests/check-t8-qlora.mjs finds every quote below, word for word, in its saved file.
// The memory sums are our arithmetic; the quantization demo is our own small code on made-up weights. Nothing was run on a GPU.
import { GPU, RECIPES } from '../t3-bytes-training/math.js';

export const CHECKED = '1 Dec 2026';
export const PEFT_VERSION = 'v0.22.0', BNB_VERSION = '0.50.2';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const f4 = (x) => x.toFixed(4);
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const gb = (b) => (b / 1e9).toFixed(1);
export const BF16 = 2;                                   // bytes per BF16 number

// ---- two bases: each model's own config.json (shapes) and safetensors index (total_size, BF16 bytes) -------------------------------
export const MODELS = {
  q8: { name: 'Qwen3-8B', layers: 36, hidden: 4096, heads: 32, kvHeads: 8, headDim: 128, inter: 12288, vocab: 151936, bytes: 16381470720 },
  q32: { name: 'Qwen3-32B', layers: 64, hidden: 5120, heads: 64, kvHeads: 8, headDim: 128, inter: 25600, vocab: 151936, bytes: 65524246528 },
};
// the seven linear layers inside one block: [name, inputs, outputs]
export function linears(m) {
  const q = m.heads * m.headDim, kv = m.kvHeads * m.headDim;
  return [['q_proj', m.hidden, q], ['k_proj', m.hidden, kv], ['v_proj', m.hidden, kv], ['o_proj', q, m.hidden],
    ['gate_proj', m.hidden, m.inter], ['up_proj', m.hidden, m.inter], ['down_proj', m.inter, m.hidden]];
}
export function parts(m) {
  const linear = m.layers * linears(m).reduce((a, [, i, o]) => a + i * o, 0);
  const embed = 2 * m.vocab * m.hidden;                              // the input table and the output head (not tied in these configs)
  const norm = m.layers * (2 * m.hidden + 2 * m.headDim) + m.hidden;   // two block norms, the query and key norms, one final norm
  return { linear, embed, norm, total: linear + embed + norm, fileParams: m.bytes / BF16 };
}
export const adapterParams = (m, r) => m.layers * linears(m).reduce((a, [, i, o]) => a + r * (i + o), 0);   // B is out x r, A is r x in

// ---- the 4-bit store (paper section 3 and appendix E) ----------------------------------------------------------------------------
export const NF4 = [-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635, -0.18477343022823334,
  -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224, 0.44070982933044434,
  0.5626170039176941, 0.7229568362236023, 1.0];
export const QB = { bits: 4, block: 64, block2: 256, scaleBits: 32, scale2Bits: 8 };   // block of weights, block of scales, FP32 scale, 8-bit scale
export const SCALE_BITS = { single: QB.scaleBits / QB.block, double: QB.scale2Bits / QB.block + QB.scaleBits / (QB.block * QB.block2) };
export const BITS = { single: QB.bits + SCALE_BITS.single, double: QB.bits + SCALE_BITS.double };
export const PAPER = { rank: 64, alpha: 16, big: 65, bigGB: 48, blogGB: 46, plainGB: 780, small: 24, mid: 33 };   // the paper's own settings and headline numbers
export const RANKS = [8, 16, 32, 64];                          // adapter ranks we compare (the paper used the last)
export const CARD = { small: 24e9, h100: GPU.gb * 1e9 };       // 24 GB: the size the paper names; 80 GB: the H100 datasheet (lesson 3.3)
export const TRAIN_BPP = RECIPES.find((r) => r.key === 'zero').parts.reduce((a, [, b]) => a + b, 0);   // lesson 3.3: 2 + 2 + 4 + 4 + 4

// Memory for one model, before activations. Our assumptions: the seven block linears go to 4 bits; the embedding, the output head and the
// norms stay in BF16; the adapter is trained with the same bytes per number as a full fine-tune (lesson 3.3).
export function memory(key, r = PAPER.rank) {
  const m = MODELS[key], p = parts(m), a = adapterParams(m, r), adapterBytes = a * TRAIN_BPP;
  const rest = (p.embed + p.norm) * BF16, linear4 = (p.linear * BITS.double) / 8, linear4Single = (p.linear * BITS.single) / 8;
  const base4 = linear4 + rest;
  return {
    name: m.name, p, restParams: p.embed + p.norm, adapter: a, adapterShare: a / p.total, adapterBytes, bf16: m.bytes, rest, linear4, linear4Single, base4, base4Single: linear4Single + rest,
    baseRatio: m.bytes / base4, linearRatio: (p.linear * BF16) / linear4,
    full: p.total * TRAIN_BPP, lora: m.bytes + adapterBytes, qlora: base4 + adapterBytes,
  };
}

// ---- the demo: block quantization of made-up weights (Park-Miller, the same in the Python cell) ----------------------------------------
export const RNG = { mul: 48271, mod: 2147483647 };
export const DEMO = { seed: 7, n: 4096, sigma: 0.02, outlier: 0.4, outlierAt: 100, blocks: [4096, 64], uniformSteps: 7, tiny: 8, rank: 2, alpha: 16 };
export function makeRng(seed) {
  let x = seed;
  const u = () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod; };
  const gauss = () => { let s = 0; for (let i = 0; i < 12; i++) s += u(); return s - 6; };      // sum of twelve uniforms: close to a normal curve
  return { u, gauss };
}
const rms = (a) => Math.sqrt(a.reduce((s, v) => s + v * v, 0) / a.length);
export const UNIFORM = Array.from({ length: 2 * DEMO.uniformSteps + 1 }, (_, i) => (i - DEMO.uniformSteps) / DEMO.uniformSteps);   // 15 evenly spaced levels with a zero
const nearest = (levels, u) => { let best = levels[0]; for (const l of levels) if (Math.abs(u - l) < Math.abs(u - best)) best = l; return best; };
// absmax scaling per block, then the nearest level; returns the dequantized weights and the block scales
export function quantize(w, levels, block) {
  const out = new Array(w.length), scales = [];
  for (let s = 0; s < w.length; s += block) {
    let a = 0; for (let i = s; i < Math.min(s + block, w.length); i++) a = Math.max(a, Math.abs(w[i]));
    scales.push(a);
    for (let i = s; i < Math.min(s + block, w.length); i++) out[i] = nearest(levels, w[i] / a) * a;
  }
  return { dq: out, scales };
}
// the second quantization: subtract the mean of the scales, then absmax and a 255-level integer grid (our toy; the paper uses 8-bit floats)
export function quantizeScales(scales) {
  const mean = scales.reduce((a, b) => a + b, 0) / scales.length, c = scales.map((s) => s - mean);
  const a = Math.max(...c.map(Math.abs));
  const dq = c.map((v) => Math.round((v / a) * 127) / 127 * a + mean);
  return { dq, maxRel: Math.max(...scales.map((s, i) => Math.abs(dq[i] - s) / s)) };
}
let demoMemo = null;
export function demo() {
  if (demoMemo) return demoMemo;
  const { gauss } = makeRng(DEMO.seed);
  const w = Array.from({ length: DEMO.n }, () => DEMO.sigma * gauss());
  w[DEMO.outlierAt] = DEMO.outlier;
  const err = (levels, block) => { const dq = quantize(w, levels, block).dq; return rms(w.map((v, i) => v - dq[i])) / rms(w); };
  const grid = {};
  for (const [name, levels] of [['uniform', UNIFORM], ['nf4', NF4]]) { grid[name] = {}; for (const b of DEMO.blocks) grid[name][b] = err(levels, b); }
  const sc = quantize(w, NF4, QB.block).scales, dsc = quantizeScales(sc);
  // a tiny layer: the same weights as one 8 x 8 matrix, quantized in one block; an adapter with B = 0
  const g = makeRng(DEMO.seed + 1).gauss, T = DEMO.tiny, r = DEMO.rank;
  const W = Array.from({ length: T * T }, () => DEMO.sigma * g());
  const A = Array.from({ length: r * T }, () => g()), x = Array.from({ length: T }, () => g()), Bm = new Array(T * r).fill(0);
  const dqW = quantize(W, NF4, T * T).dq;
  const mv = (M, v, rows, cols) => Array.from({ length: rows }, (_, i) => { let s = 0; for (let j = 0; j < cols; j++) s += M[i * cols + j] * v[j]; return s; });
  const yFull = mv(W, x, T, T), yQ = mv(dqW, x, T, T), low = mv(A, x, r, T), up = mv(Bm, low, T, r);
  const yLora = yQ.map((v, i) => v + (DEMO.alpha / r) * up[i]);
  const maxd = (a, b) => Math.max(...a.map((v, i) => Math.abs(v - b[i])));
  return {
    grid, scales: sc.length, scaleMaxRel: dsc.maxRel, outlierShare: DEMO.outlier / DEMO.sigma,
    start: { quant: maxd(yFull, yQ), lora: maxd(yLora, yQ), yScale: rms(yFull) },
    levels: { nf4: NF4.length, uniform: UNIFORM.length },
  };
}

export function story() {
  const m8 = memory('q8'), m32 = memory('q32'), d = demo();
  const sizes = Object.keys(MODELS).map((k) => memory(k));
  return {
    m8, m32, d, sizes,
    singleExtra: BITS.single / BITS.double, saved: SCALE_BITS.single - SCALE_BITS.double,
    full8Over: m8.full / CARD.h100, full8Cards: Math.ceil(m8.full / CARD.h100),
    fits: sizes.map((m) => ({ name: m.name, lora24: m.lora <= CARD.small, qlora24: m.qlora <= CARD.small, lora80: m.lora <= CARD.h100, full80: m.full <= CARD.h100, headroom24: CARD.small - m.qlora })),
    ratio16: BF16 * 8 / BITS.double,        // 16 bits over 4.127 bits
    nf4Gain: d.grid.uniform[DEMO.blocks[1]] / d.grid.nf4[DEMO.blocks[1]],
    blockGain: d.grid.nf4[DEMO.blocks[0]] / d.grid.nf4[DEMO.blocks[1]],
    lin: linears(MODELS.q8).map(([n, i, o]) => ({ n, i, o, a: PAPER.rank * (i + o) })),
    share8: m8.bf16 / m8.lora, share32: m32.bf16 / m32.lora, head8: CARD.small - m8.qlora,
    gapMin: Math.min(...NF4.slice(1).map((v, i) => v - NF4[i])), gapMax: Math.max(...NF4.slice(1).map((v, i) => v - NF4[i])),
    ranks: RANKS.map((r) => ({ r, ...memory('q32', r), fits24: memory('q32', r).qlora <= CARD.small })),
  };
}

// The lines the Python cell prints (the test compares them with its output).
export function lines() {
  const s = story(), out = [], d = s.d;
  for (const k of Object.keys(MODELS)) {
    const m = memory(k);
    out.push(`${m.name}: ${fmtInt(m.p.total)} parameters: ${fmtInt(m.p.linear)} in the block linears, ${fmtInt(m.p.embed)} in embedding and head, ${fmtInt(m.p.norm)} in norms`);
    out.push(`${m.name}: adapter r=${PAPER.rank} on all linears: ${fmtInt(m.adapter)} parameters (${pct(m.adapterShare, 2)} of the base)`);
    out.push(`${m.name}: full ${gb(m.full)} GB, LoRA ${gb(m.lora)} GB, QLoRA ${gb(m.qlora)} GB (base ${gb(m.bf16)} GB in BF16, ${gb(m.base4)} GB with 4-bit linears)`);
  }
  for (const x of s.ranks) out.push(`Qwen3-32B QLoRA with rank ${x.r}: adapter ${gb(x.adapterBytes)} GB, total ${gb(x.qlora)} GB, ${x.fits24 ? 'fits' : 'does not fit'} ${gb(CARD.small)} GB`);
  out.push(`scale cost per weight: ${f4(SCALE_BITS.single)} bits single, ${f4(SCALE_BITS.double)} bits double; ${f4(BITS.single)} and ${f4(BITS.double)} bits per weight in all`);
  for (const name of ['uniform', 'nf4']) out.push(`demo ${name}: relative error ${DEMO.blocks.map((b) => `block ${b}: ${f4(d.grid[name][b])}`).join('; ')}`);
  out.push(`demo second quantization: ${d.scales} scales, largest relative error ${f4(d.scaleMaxRel)}`);
  out.push(`demo tiny layer: output error from 4 bits ${f4(d.start.quant)}, adapter with B = 0 changes the output by ${f4(d.start.lora)}`);
  return out;
}

export const CMD = {
  loadNF4: 'BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)',
  prep: 'prepare_model_for_kbit_training(model)',
  lora: `LoraConfig(r=${PAPER.rank}, lora_alpha=${PAPER.alpha}, target_modules="all-linear")`,
  allLinear: 'target_modules="all-linear"',
  nf4: 'bnb_4bit_quant_type="nf4"',
  dq: 'bnb_4bit_use_double_quant=True',
  compute: 'bnb_4bit_compute_dtype=torch.bfloat16',
};
export const FORMULA = {
  bits: 'bits per weight = 4 + scale bits per weight',
  single: `32 ÷ ${QB.block} = ${f1(SCALE_BITS.single)}`,
  double: `8 ÷ ${QB.block} + 32 ÷ (${QB.block} × ${QB.block2}) = ${f3(SCALE_BITS.double)}`,
  lora: 'adapter parameters = rank × (inputs + outputs), summed over every linear layer',
  full: `full fine-tune: ${TRAIN_BPP} bytes per parameter (lesson 3.3)`,
  qlora: 'QLoRA memory = 4-bit linears + BF16 rest + adapter state',
  y: 'output = input × dequantized weight + input × A × B × (alpha ÷ rank)',
};
export const EXPR = {
  adapter: `${PAPER.rank} × (4096 + 4096) for q_proj, and so on for six more layers, times 36 blocks`,
};

// ---- quotes: [text, file under sources/] ----
const D = 't8-qlora/', QP = D + 'arxiv-2305.14314.txt', PQ = D + 'peft-v0.22.0-docs-source-developer_guides-quantization.md', PC = D + 'peft-v0.22.0-src-peft-tuners-lora-config.py';
const BM = D + 'bnb-0.50.2-bitsandbytes-nn-modules.py', BLOG = D + 'hf-blog-4bit-transformers-bitsandbytes.md', LP = 'lora/arxiv-2106.09685.txt';
export const Q = {
  headline: ['reduces memory usage enough to finetune a 65B parameter model on a single 48GB GPU while preserving full 16-bit finetuning task performance', QP],
  plain780: ['requires more than 780 GB of GPU memory', QP],
  from780: ['from > 780GB of GPU memory to < 48GB', QP],
  dequant: ['whenever a QLoRA weight tensor is used, we dequantize the tensor to BFloat16, and then perform a matrix multiplication in 16-bit.', QP],
  normal: ['pretrained neural network weights usually have a zero-centered normal distribution', QP],
  bins: ['each quantization bin has an equal number of values assigned from the input tensor', QP],
  scaleCost: ['quantization constants add 32/64=0.5 bits per parameter on average', QP],
  dqSaving: ['a reduction of 0.373 bits per parameter', QP],
  paged: ['automatically evicted to CPU RAM when the GPU runs out-of-memory and paged back into GPU memory when the memory is needed in the optimizer update step.', QP],
  pagedRare: ['the paging only occurs when processing mini-batches with long sequence lengths, which is rare', QP],
  rankFlat: ['do not affect performance (see Appendix A)', QP],
  allLayers: ['Using LoRA on all transformer layers is critical to match 16-bit performance.', QP],
  allLinearReq: ['LoRA on all linear transformer block layers are required to match full finetuning performance', QP],
  recovers: ['NF4 with double quantization fully recovers the 16-bit LoRA MMLU performance', QP],
  hyper: ['and add LoRA modules on all linear layers of the base model.', QP],
  fit33: ['the 33B model does not quite fit into a 24 GB and that paged optimizers are needed to train it.', QP],
  figSix: ['Depicted is also batch size 1 with a sequence length of 512 and gradient checkpointning.', QP],
  actGrad: ['the activation gradient might consume a considerable amount of memory.', QP],
  loraFreeze: ['freezes the pre-trained model weights and injects trainable rank decomposition matrices', LP],
  loraInit: ['We use a random Gaussian initialization for A and zero for B', LP],
  peftNf4: ['to use a special 4-bit data type for weights initialized from a normal distribution', PQ],
  peftDq: ['to use a nested quantization scheme to quantize the already quantized weights', PQ],
  peftAll: ['QLoRA adds trainable weights to all the linear layers in the transformer architecture.', PQ],
  peftPrep: ['function to preprocess the quantized model for training.', PQ],
  peftAllLinear: ['then all linear/Conv1D modules are chosen', PC],
  bnbFp4: ['quant_type: str = "fp4",', BM],
  bnbDq: ['compress_statistics: bool = True,', BM],
  bnbBlock: ['if blocksize is None: blocksize = 64', BM],
  blogCompute: ['The matrix multiplication and training will be faster if one uses a 16-bit compute dtype (default torch.float32).', BLOG],
  blog24: ['This method enables 33B model finetuning on a single 24GB GPU and 65B model finetuning on a single 46GB GPU.', BLOG],
};
export const say = (k) => Q[k][0];

const GH = (org, repo, ver, path) => `https://github.com/${org}/${repo}/blob/${ver}/${path}`;
export const SOURCES = {
  qlora: { label: 'Dettmers et al., QLoRA: Efficient Finetuning of Quantized LLMs (arXiv 2305.14314)', url: 'https://arxiv.org/abs/2305.14314' },
  lora: { label: 'Hu et al., LoRA: Low-Rank Adaptation of Large Language Models (arXiv 2106.09685)', url: 'https://arxiv.org/abs/2106.09685' },
  peftQuant: { label: `Hugging Face PEFT ${PEFT_VERSION} docs: quantization (QLoRA setup)`, url: GH('huggingface', 'peft', PEFT_VERSION, 'docs/source/developer_guides/quantization.md') },
  peftConfig: { label: `Hugging Face PEFT ${PEFT_VERSION}: LoraConfig (src/peft/tuners/lora/config.py)`, url: GH('huggingface', 'peft', PEFT_VERSION, 'src/peft/tuners/lora/config.py') },
  bnb: { label: `bitsandbytes ${BNB_VERSION}: the 4-bit layer and its parameter class (bitsandbytes/nn/modules.py)`, url: GH('bitsandbytes-foundation', 'bitsandbytes', BNB_VERSION, 'bitsandbytes/nn/modules.py') },
  blog: { label: 'Hugging Face blog: Making LLMs even more accessible with bitsandbytes, 4-bit quantization and QLoRA', url: 'https://huggingface.co/blog/4bit-transformers-bitsandbytes' },
  qwen8: { label: 'Qwen3-8B config.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
  qwen32: { label: 'Qwen3-32B config.json (Hugging Face)', url: 'https://huggingface.co/Qwen/Qwen3-32B/blob/main/config.json' },
};

export const WORK = {
  lead: 'Use this when you want to fine-tune a model whose BF16 weights do not leave room for training on your GPU, using Hugging Face tools.',
  rows: [
    { want: 'Know if a model fits before you try.', do: 'Add up the four-bit linears, the BF16 embedding, head and norms, and the adapter state (weights, gradients and optimizer states), then leave room for activations.', check: 'Compare the sum with the card memory, then start with a short sequence and a batch of one and watch the peak memory in the first steps.' },
    { want: 'Load the base in four bits the way the paper did.', do: 'Set the four-bit type to NF4, turn on double quantization and set the compute type to BF16 in the quantization config.', check: 'Print the config: the default four-bit type is FP4 and the default compute type is a full-width float, so a missing setting changes the run silently.' },
    { want: 'Prepare the model for training.', do: 'Call the PEFT helper for low-bit training after loading and before adding the adapter.', check: 'Read the helper in the saved PEFT docs for what it does for your version before you rely on it.' },
    { want: 'Put the adapter where the paper did.', do: 'Use `target_modules="all-linear"` so every linear layer in the blocks gets an adapter.', check: 'Print the trainable parameter count and compare it with the sum you made on paper.' },
    { want: 'Survive a memory spike.', do: 'Lower the batch or the sequence length first, then use gradient checkpointing, then a paged optimizer.', check: 'Run the longest batch of your data once at the start, not after hours of training.' },
  ],
};
export const DEEPER = [
  { title: 'QLoRA paper', url: SOURCES.qlora.url, why: 'The method, its NormalFloat type, double quantization and paged optimizers, and the tests against full fine-tuning.' },
  { title: 'PEFT docs: quantization', url: SOURCES.peftQuant.url, why: 'The loading config, the preparation call and the all-linear setting, in code you can copy.' },
  { title: 'Hugging Face blog on four-bit loading and QLoRA', url: SOURCES.blog.url, why: 'How the four-bit layers plug into Transformers, with notes on compute type and memory.' },
  { title: 'bitsandbytes four-bit layer', url: SOURCES.bnb.url, why: 'The code behind the four-bit parameter class, with its defaults for block size and statistics.' },
];

export function quiz() {
  const s = story(), m = s.m8, d = s.d;
  return [
    { q: `What part of QLoRA is stored in 4 bits, and what stays in a higher precision?`,
      a: `The frozen base weights are stored in 4 bits. The adapter, its gradients and its optimizer states stay in higher precision, and the base is dequantized to BF16 whenever a layer runs. The paper: "${say('dequant')}"` },
    { q: `A block of ${QB.block} weights has one FP32 scale. How many bits per weight does the scale add, and what does double quantization make of it?`,
      a: `${FORMULA.single} bits on top of the ${QB.bits}. Double quantization stores the scales in ${QB.scale2Bits} bits with their own scale per ${QB.block2}: ${FORMULA.double} bits. The paper: "${say('scaleCost')}", and double quantization gives "${say('dqSaving')}".` },
    { q: `Why can the 4-bit base of Qwen3-8B not shrink to a quarter of its BF16 size?`,
      a: `Only the block linears are stored in 4 bits in our sum. The embedding, the output head and the norms stay in BF16 (our assumption). So the base goes from ${gb(m.bf16)} GB to ${gb(m.base4)} GB, ${times(m.baseRatio)} smaller, while the linears alone shrink ${times(m.linearRatio)}. Our arithmetic.` },
    { q: `In our toy demo, which block size and which levels gave the smallest error, with one outlier in the data?`,
      a: `NF4 levels with blocks of ${QB.block}: relative error ${f4(d.grid.nf4[DEMO.blocks[1]])}. With one block for all ${fmtInt(DEMO.n)} weights NF4 gives ${f4(d.grid.nf4[DEMO.blocks[0]])}, because the outlier sets the scale for everything. Toy weights, not a real model.` },
    { q: `At the start of training the adapter's B matrix is zero. What does the model output then?`,
      a: `The same as the dequantized 4-bit base: in our tiny layer the adapter changed the output by ${f4(d.start.lora)}. The LoRA paper: "${say('loraInit')}", so the product of the two is zero at the start. Training begins from the quantized model, not from a broken one.` },
  ];
}
