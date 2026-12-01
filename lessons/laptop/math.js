// Lesson 5.37, "A quantized model on a laptop": the single source of truth for every fact and number.
// Facts: review/537-fl-points.md and the saved files under sources/local/ (README.txt there says how each was saved).
// Derived numbers: review/s535.py (sections F, G, H, I), recomputed here and in laptop.py.
// tests/check-laptop.mjs finds every quote below, word for word, in its saved file.
// Nothing here was measured on the Mac. File sizes are the Hub's listing; floors, fractions and room are our arithmetic;
// the one measured M1 Pro row is the llama.cpp discussion's (Llama-2-7B, a 2023 build).
import { story as story534, KV_TOK, CTX, bytesOf, M, G, fmtInt } from '../precision/math.js';
import { embeddingParams } from '../chunking/math.js';
import { DRAFT } from '../specdec/math.js';

export { fmtInt, CTX, M, G, KV_TOK };
export const CHECKED = '26 Nov 2026';
export const VERSION = 'v0.34.0';

// ---- the machine and the model --------------------------------------------------------------------------------------------
export const GIB = 2 ** 30;
export const MAC = { name: 'MacBook Pro 14-inch (2021)', chip: 'M1 Pro', gpuCores: 14, ramGB: 16, bwGBs: 200 };   // Apple's spec page; the 16 GB is read as GiB (assumption)
export const BW_MAC = MAC.bwGBs * 1e9;
export const BW_H100 = parseFloat(G.bandwidthTBs) * 1e12;
export const RAM = MAC.ramGB * GIB;
export const PARAMS = M.weightBytes / 2;                                  // 8,190,735,360: the Hub's count, the same as lesson 5.12's model

// ---- the real Qwen3-8B files (Hub API listing, bytes; no weight was downloaded) ------------------------------------------------
export const FILES = {
  bf16: { name: 'BF16', engine: 'either', repo: 'Qwen/Qwen3-8B', who: 'official', bytes: bytesOf('bf16') },
  q8: { name: 'Q8_0', engine: 'llama.cpp', repo: 'Qwen/Qwen3-8B-GGUF', who: 'official', hub: 'model-Qwen_Qwen3-8B-GGUF.json', picks: ['Qwen3-8B-Q8_0.gguf'], bytes: 8709518112 },
  q6: { name: 'Q6_K', engine: 'llama.cpp', repo: 'Qwen/Qwen3-8B-GGUF', who: 'official', hub: 'model-Qwen_Qwen3-8B-GGUF.json', picks: ['Qwen3-8B-Q6_K.gguf'], bytes: 6725899040 },
  q5: { name: 'Q5_K_M', engine: 'llama.cpp', repo: 'Qwen/Qwen3-8B-GGUF', who: 'official', hub: 'model-Qwen_Qwen3-8B-GGUF.json', picks: ['Qwen3-8B-Q5_K_M.gguf'], bytes: 5851112224 },
  q4: { name: 'Q4_K_M', engine: 'llama.cpp', repo: 'Qwen/Qwen3-8B-GGUF', who: 'official', hub: 'model-Qwen_Qwen3-8B-GGUF.json', picks: ['Qwen3-8B-Q4_K_M.gguf'], bytes: 5027783488 },
  mlx8: { name: 'MLX 8-bit', engine: 'MLX', repo: 'mlx-community/Qwen3-8B-8bit', who: 'community', hub: 'model-mlx-community_Qwen3-8B-8bit.json', picks: ['model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors'], bytes: 5323107764 + 3379941232 },
  mlx4: { name: 'MLX 4-bit', engine: 'MLX', repo: 'mlx-community/Qwen3-8B-4bit', who: 'community', hub: 'model-mlx-community_Qwen3-8B-4bit.json', picks: ['model.safetensors'], bytes: 4607835174 },
};
export const ORDER = ['bf16', 'q8', 'q6', 'q5', 'q4', 'mlx8', 'mlx4'];
// The same Qwen3-8B BF16 weights as a GGUF file (ggml-org's listing): the file the quantize tool would have to load.
export const GGUF_BF16 = { repo: 'ggml-org/Qwen3-8B-GGUF', hub: 'model-ggml-org_Qwen3-8B-GGUF.json', pick: 'Qwen3-8B-BF16.gguf', bytes: 16388044096 };
export const SMALL = { repo: 'Qwen/Qwen3-0.6B', bytes: DRAFT.fileBytes };      // lesson 5.28's drafter file: the model for the by-hand step

// ---- the decode floor, by our model: every stored byte is read once per token (one request) ------------------------------------
export const floorS = (bytes, bw = BW_MAC) => bytes / bw;
export const tokS = (bytes, bw = BW_MAC) => bw / bytes;
export const floorKvS = (bytes, tokens) => (bytes + tokens * KV_TOK) / BW_MAC;     // the same, plus reading BF16 cache for `tokens` tokens

// ---- block layouts (ggml-common.h static_asserts; ggml_half is two bytes) -----------------------------------------------------
export const GGML = { half: 2, QK4_0: 32, QK8_0: 32, QK_K: 256, K_SCALE: 12 };
const g = GGML;
export const BLOCKS = [
  { name: 'Q4_0', n: g.QK4_0, bytes: g.half + g.QK4_0 / 2, assert: 'q4_0' },
  { name: 'Q8_0', n: g.QK8_0, bytes: g.half + g.QK8_0, assert: 'q8_0' },
  { name: 'Q4_K', n: g.QK_K, bytes: 2 * g.half + g.K_SCALE + g.QK_K / 2, assert: 'q4_K' },
  { name: 'Q5_K', n: g.QK_K, bytes: 2 * g.half + g.K_SCALE + g.QK_K / 2 + g.QK_K / 8, assert: 'q5_K' },
  { name: 'Q6_K', n: g.QK_K, bytes: g.half + g.QK_K / 16 + (3 * g.QK_K) / 4, assert: 'q6_K' },
].map((b) => ({ ...b, bits: (b.bytes * 8) / b.n }));
export const SCALE_BITS = g.half * 8;                                      // one 16-bit scale per 32-weight block of the legacy types
export const MLXQ = { group: 64, bits4: 4, bits8: 8, scaleBiasBits: 32, bf16Bits: 16 };    // mlx affine mode defaults; 16-bit scale and 16-bit bias (assumption: fp16/bf16 model)

// ---- what the sources measured (rows copied; the test finds each in its file) ---------------------------------------------------
// llama.cpp quantize README, Llama-3.1-8B, hardware NOT stated: whole-file bits per weight, prompt (pp512) and generation (tg128) speed.
export const README = { model: 'Llama-3.1-8B', f16: { bpw: 16.0005, gib: 14.96, pp: 923.49, tg: 29.17 }, q8: { bpw: 8.5008, gib: 7.95, pp: 865.09, tg: 50.93 },
  q6: { bpw: 6.5633, gib: 6.14, pp: 812.01, tg: 58.67 }, q4: { bpw: 4.8944, gib: 4.58, pp: 821.81, tg: 71.93 } };
// llama.cpp discussion #4167: Llama-2-7B, llama-bench pp512 and tg128, build 8e672ef (21 Nov 2023, kept on purpose). M1 Pro, 14-core GPU.
export const M1 = { model: 'Llama-2-7B', paramsB: 6.74, gpu: 14, rows: [
  { k: 'F16', gib: 12.55, pp: 262.65, tg: 12.75 }, { k: 'Q8_0', gib: 6.67, pp: 235.16, tg: 21.95 }, { k: 'Q4_0', gib: 3.56, pp: 232.55, tg: 35.52 } ] };
// the same build and the same Q4_0 file (3.56 GiB) on other chips: [name, GPU cores, bandwidth GB/s, tg128]
// the 16-core GPU row of the M1 Pro in the same post: [GPU cores, tg128 of Q4_0]
export const M1_16 = { gpu: 16, tg: 36.41 };
export const CHIPS = [{ name: 'M1', gpu: 7, bw: 68, tg: 14.19 }, { name: 'M1 Pro', gpu: 14, bw: 200, tg: 35.52 }, { name: 'M1 Max', gpu: 32, bw: 400, tg: 61.19 }, { name: 'M4 Max', gpu: 40, bw: 546, tg: 83.06 }];
// Setups named in words, so the lesson page never types a digit (the test strips these before it looks for typed numbers).
export const SETUP = { build: 'build 8e672ef of 21 Nov 2023', year: '2023', commit: 'c1d0e7a' };
// mlx-lm BENCHMARKS.md: Qwen3-4B-Instruct-2507 on a 64 GB M4 Max, prompt 2048 and generation 128 tokens.
export const MLXB = { model: 'Qwen3-4B-Instruct-2507', chip: 'M4 Max', setup: '64 GB M4 Max, mlx 0.29.2.dev20251008, mlx-lm 0.28.2, Oct 2025', promptLen: 2048, genLen: 128,
  bf16: { pp: 1780.63, tg: 52.47, gb: 9.02, mmlu: 64.05 }, q8: { pp: 1606.573, tg: 86.907, gb: 5.254, mmlu: 63.85 }, q4: { pp: 1622.27, tg: 134.52, gb: 3.35, mmlu: 60.72 } };

// ---- the cache on the laptop --------------------------------------------------------------------------------------------------
export const CONTEXTS = [CTX, 4096, 8192, 32768];
export const KV_START = 5000;                                               // mlx-lm: --quantized-kv-start default
export const WINDOW = 4096;                                                 // a cache size to try with --max-kv-size: our choice, not a measurement

// ---- commands the lab uses: read from the saved READMEs and the post, none run by us ------------------------------------------
export const CMD = {
  build: 'git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && cmake -B build && cmake --build build --config Release',
  help: './build/bin/llama-bench --help',
  bench4: './build/bin/llama-bench -hf Qwen/Qwen3-8B-GGUF:Q4_K_M -p 512 -n 128 -ngl 99',
  bench8: './build/bin/llama-bench -hf Qwen/Qwen3-8B-GGUF:Q8_0 -p 512 -n 128 -ngl 99',
  depth: './build/bin/llama-bench -hf Qwen/Qwen3-8B-GGUF:Q4_K_M -p 512 -n 128 -ngl 99 -d 8192',
  cacheType: './build/bin/llama-bench -hf Qwen/Qwen3-8B-GGUF:Q4_K_M -p 512 -n 128 -ngl 99 -d 8192 -ctk q8_0 -ctv q8_0',
  pip: 'pip install mlx-lm',
  generate: 'mlx_lm.generate --model mlx-community/Qwen3-8B-4bit --prompt "Explain unified memory in two sentences." --max-tokens 128',
  mlxBench: 'mlx_lm.benchmark --model mlx-community/Qwen3-8B-4bit -p 2048 -g 128',
  convert: 'python convert_hf_to_gguf.py --outfile qwen3-0.6b-bf16.gguf --outtype bf16 --remote Qwen/Qwen3-0.6B',
  dry: './build/bin/llama-quantize --dry-run qwen3-0.6b-bf16.gguf Q4_K_M',
  quantize: './build/bin/llama-quantize qwen3-0.6b-bf16.gguf qwen3-0.6b-Q4_K_M.gguf Q4_K_M',
  kvBits: 'mlx_lm.generate --model mlx-community/Qwen3-8B-4bit --kv-bits 8',
};
export const FORMULA = { floor: 'floor = bytes of weights ÷ memory bandwidth', bits: 'bits per weight = block bytes × 8 ÷ weights per block', frac: 'fraction = measured tokens/s ÷ (bandwidth in bytes/s ÷ file size in bytes)',
  units: `GB = ${fmtInt(1e9)} bytes; GiB = ${fmtInt(GIB)} bytes` };

// ---- the numbers of the story -------------------------------------------------------------------------------------------------
export const p1 = (x) => `${(x * 100).toFixed(1)}%`;   // shares to one decimal, so the shown numbers reproduce the prediction
const frac = (gib, tg, bw = BW_MAC) => tg / (bw / (gib * GIB));
export function story() {
  const s534 = story534();
  const f = Object.fromEntries(ORDER.map((k) => {
    const x = FILES[k], b = x.bytes;
    return [k, { key: k, ...x, gb: b / 1e9, gib: b / GIB, bpw: (b * 8) / PARAMS, s: floorS(b), ms: floorS(b) * 1000, tokS: tokS(b), left: (RAM - b) / GIB }];
  }));
  const m1 = M1.rows.map((r) => ({ ...r, bound: tokS(r.gib * GIB), frac: frac(r.gib, r.tg) }));
  const chips = CHIPS.map((c) => ({ ...c, bound: tokS(M1.rows[2].gib * GIB, c.bw * 1e9), frac: frac(M1.rows[2].gib, c.tg, c.bw * 1e9) }));
  const lo = Math.min(m1[1].frac, m1[2].frac), hi = Math.max(m1[1].frac, m1[2].frac);
  const emb = embeddingParams();
  const e = { params: emb, share: emb / PARAMS, rest: 1 - emb / PARAMS, ifBf16: MLXQ.bits4 + MLXQ.scaleBiasBits / MLXQ.group + (emb / PARAMS) * (16 - (MLXQ.bits4 + MLXQ.scaleBiasBits / MLXQ.group)) };
  const cache = CONTEXTS.map((n) => ({ n, kvGiB: (n * KV_TOK) / GIB, q8GiB: (n * KV_TOK * BLOCKS[1].bits) / 16 / GIB, q4GiB: (n * KV_TOK * BLOCKS[0].bits) / 16 / GIB,
    sumGiB: (f.q4.bytes + n * KV_TOK) / GIB, s: floorKvS(f.q4.bytes, n), ms: floorKvS(f.q4.bytes, n) * 1000, more: floorKvS(f.q4.bytes, n) / floorS(f.q4.bytes) - 1 }));
  const gg = { bytes: GGUF_BF16.bytes, gib: GGUF_BF16.bytes / GIB, left: (RAM - GGUF_BF16.bytes) / GIB };
  const dl = { q4: f.q4.gb, q8: f.q8.gb, mlx4: f.mlx4.gb, total: f.q4.gb + f.q8.gb + f.mlx4.gb };
  return {
    f, files: ORDER.map((k) => f[k]), gg, m1, chips, lo, hi, e, cache, dl, s534,
    h100: { cardGB: G.soldAsGB, tbs: parseFloat(G.bandwidthTBs), s: floorS(FILES.bf16.bytes, BW_H100), ms: floorS(FILES.bf16.bytes, BW_H100) * 1000, tokS: tokS(FILES.bf16.bytes, BW_H100), plain: s534.plain },
    bwRatio: BW_H100 / BW_MAC,
    mixExtra: f.q4.bpw - BLOCKS[2].bits, scaleBits: BLOCKS[0].bits - 4, gap: { gb: (f.q4.bytes - f.mlx4.bytes) / 1e9 },
    mlxAffine: { bits4: MLXQ.bits4 + MLXQ.scaleBiasBits / MLXQ.group, bits8: MLXQ.bits8 + MLXQ.scaleBiasBits / MLXQ.group },
    ratio: {
      m1: { pp: m1[2].pp / m1[0].pp, tg: m1[2].tg / m1[0].tg, size: m1[0].gib / m1[2].gib },
      readme: { pp: README.q4.pp / README.f16.pp, tg: README.q4.tg / README.f16.tg },
      mlx: { pp: MLXB.q4.pp / MLXB.bf16.pp, tg: MLXB.q4.tg / MLXB.bf16.tg },
    },
    pred: {
      q4: { bound: f.q4.tokS, lo: f.q4.tokS * lo, hi: f.q4.tokS * hi },
      q8: { bound: f.q8.tokS, at: f.q8.tokS * m1[1].frac },
      mlx4: { bound: f.mlx4.tokS },
    },
    cross: { tokens: f.q4.bytes / KV_TOK, maxCtx: M.maxContext },
    quality: { d8: MLXB.q8.mmlu - MLXB.bf16.mmlu, d4: MLXB.q4.mmlu - MLXB.bf16.mmlu },
    small: { s: floorS(SMALL.bytes), bytes: SMALL.bytes, gib: SMALL.bytes / GIB, gb: SMALL.bytes / 1e9, ms: floorS(SMALL.bytes) * 1000, tokS: tokS(SMALL.bytes), x: FILES.bf16.bytes / SMALL.bytes },
    window: { kvGiB: (WINDOW * KV_TOK) / GIB },
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const fmtMs = (s, d = 1) => `${(s * 1000).toFixed(d)} ms`;
export const fmtGB = (b, d = 2) => `${(b / 1e9).toFixed(d)} GB`;
export const fmtGiB = (b, d = 2) => `${(b / GIB).toFixed(d)} GiB`;
// Python prints exact ties to the even digit (1.125 -> 1.12) and toFixed rounds them up (1.13); the cache sizes hit one such tie, so round half to even here.
export const fx = (x, d = 2) => { const y = x * 10 ** d, r = Math.round(y); return ((Math.abs(y % 1) === 0.5 && r % 2 ? r - 1 : r) / 10 ** d).toFixed(d); };
export const gib = (x, d = 2) => `${fx(x, d)} GiB`;
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const f3 = (x) => x.toFixed(3);
export const tps = (x) => `${x.toFixed(1)} tokens/s`;

export const EXPR = {
  macFloor: `${fmtInt(FILES.bf16.bytes)} bytes ÷ ${fmtInt(BW_MAC)} bytes/s`,
  h100Floor: `${fmtInt(FILES.bf16.bytes)} bytes ÷ ${fmtInt(BW_H100)} bytes/s`,
  q4Floor: `${fmtInt(FILES.q4.bytes)} bytes ÷ ${fmtInt(BW_MAC)} bytes/s`,
  q4Bits: `${fmtInt(FILES.q4.bytes)} bytes × 8 ÷ ${fmtInt(PARAMS)} parameters`,
  q4Block: `${BLOCKS[0].bytes} bytes × 8 ÷ ${BLOCKS[0].n} weights`,
  scale: `${g.half * 8} bits ÷ ${g.QK4_0} weights`,
  frac: `${M1.rows[2].tg} tokens/s ÷ (${fmtInt(BW_MAC)} bytes/s ÷ (${M1.rows[2].gib} GiB × ${fmtInt(GIB)} bytes/GiB))`,
};

// ---- quotes: [text, file under sources/] ----
const L = 'local/';
const AP = L + 'apple-support-111902.txt', GGUF = L + 'ggml-docs-gguf.md', CMN = L + 'llama.cpp-ggml-src-ggml-common.h', LQ = L + 'llama.cpp-tools-quantize-README.md';
const LD = L + 'llama.cpp-discussion-4167.txt', MLB = L + 'mlx-lm-BENCHMARKS.md', MLG = L + 'mlx-lm-generate.py', LB = L + 'llama.cpp-tools-llama-bench-README.md';
const MLM = L + 'mlx-lm-README.md', MLXR = L + 'mlx-README.md', LBUILD = L + 'llama.cpp-docs-build.md';
export const Q = {
  bw200: ['200GB/s memory bandwidth', AP],
  ram16: ['16GB unified memory', AP],
  ggufFull: ['all information needed to load a model is contained in the model file', GGUF],
  ggufMmap: ['models can be loaded using `mmap` for fast loading and saving.', GGUF],
  ggufType: ['An enumerated value describing the type of the majority of the tensors in the file.', GGUF],
  ggufKv: ['gguf_metadata_kv_t metadata_kv[metadata_kv_count];', GGUF],
  ggufInfo: ['gguf_tensor_info_t tensor_infos[header.tensor_count];', GGUF],
  ggufData: ['uint8_t tensor_data[];', GGUF],
  hfTok: ['The output is a single GGUF file containing the model weights, tokenizer, and metadata.', L + 'hf-transformers-community_integrations-llama_cpp.md'],
  half: ['typedef uint16_t ggml_half;', CMN],
  qk: ['#define QK_K 256', CMN],
  kScale: ['#define K_SCALE_SIZE 12', CMN],
  qk40: ['#define QK4_0 32', CMN],
  qk80: ['#define QK8_0 32', CMN],
  a_q4_0: ['static_assert(sizeof(block_q4_0) == sizeof(ggml_half) + QK4_0 / 2, "wrong q4_0 block size/padding");', CMN],
  a_q8_0: ['static_assert(sizeof(block_q8_0) == sizeof(ggml_half) + QK8_0, "wrong q8_0 block size/padding");', CMN],
  a_q4_K: ['static_assert(sizeof(block_q4_K) == 2*sizeof(ggml_half) + K_SCALE_SIZE + QK_K/2, "wrong q4_K block size/padding");', CMN],
  a_q5_K: ['static_assert(sizeof(block_q5_K) == 2*sizeof(ggml_half) + K_SCALE_SIZE + QK_K/2 + QK_K/8, "wrong q5_K block size/padding");', CMN],
  a_q6_K: ['static_assert(sizeof(block_q6_K) == sizeof(ggml_half) + QK_K / 16 + 3*QK_K/4, "wrong q6_K block size/padding");', CMN],
  q4kBits: ['Effectively 4.5 bits per weight', CMN],
  rdF16: ['F16 | 16.0005 | 14.96 | 923.49 ±0.53 | 29.17 ±0.04', LQ],
  rdQ8: ['Q8_0 | 8.5008 | 7.95 | 865.09 ±8.30 | 50.93 ±0.08', LQ],
  rdQ6: ['Q6_K | 6.5633 | 6.14 | 812.01 ±10.82 | 58.67 ±3.13', LQ],
  rdQ4: ['Q4_K_M | 4.8944 | 4.58 | 821.81 ±21.44 | 71.93 ±1.52', LQ],
  rdCols: ['Quant Type | bits/weight | size (GiB) | prompt processing t/s @ 512 | text generation t/s @ 128', LQ],
  pure: ['disable k-quant mixtures and quantizes all tensors to the same type', LQ],
  accLoss: ['may introduce some accuracy loss which is usually measured in', LQ],
  rdModel: ['### [meta-llama/Llama-3.1-8B]', LQ],
  imatrix: ['This can be minimized by using a suitable imatrix file.', LQ],
  loaded: ['As the models are currently fully loaded into memory, you will need adequate disk space to save them and sufficient RAM to load them. At the moment, memory and disk requirements are the same.', LQ],
  dryRun: ['simulate the quantization process', LQ],
  twoSteps: ['Quantization is done in two phases:', LQ],
  hdr: ['(Chip, BW [GB/s], GPU Cores, F16 PP, F16 TG, Q8_0 PP, Q8_0 TG, Q4_0 PP, Q4_0 TG)', LD],
  rowM1: ['("M1", 68, 7, None, None, 108.21, 7.92, 107.81, 14.19)', LD],
  rowM1Pro16: ['("M1 Pro", 200, 16, 302.14, 12.75, 270.37, 22.34, 266.25, 36.41)', LD],
  rowM1Pro: ['("M1 Pro", 200, 14, 262.65, 12.75, 235.16, 21.95, 232.55, 35.52)', LD],
  rowM1Max: ['("M1 Max", 400, 32, 599.53, 23.03, 537.37, 40.20, 530.06, 61.19)', LD],
  rowM4Max: ['("M4 Max", 546, 40, 922.83, 31.64, 891.94, 54.05, 885.68, 83.06)', LD],
  sizeF16: ['llama 7B mostly F16 12.55 GiB 6.74 B Metal 99 pp 512', LD],
  sizeQ8: ['llama 7B mostly Q8_0 6.67 GiB 6.74 B Metal 99 pp 512', LD],
  sizeQ4: ['llama 7B mostly Q4_0 3.56 GiB 6.74 B Metal 99 pp 512', LD],
  ppTg: ['PP means "prompt processing" (bs = 512), TG means "text-generation" (bs = 1)', LD],
  evenBuild: ['in order to keep all performance factors even', LD],
  newerBuilds: ['there have been multiple improvements resulting in better absolute performance', LD],
  postCommit: ['Make sure to run the benchmark on commit c1d0e7a', LD],
  postCmd: ['-p 512 -n 128 -ngl 99 --delay 30', LD],
  benchPp: ['Prompt processing (pp): processing a prompt in batches', LB],
  benchTg: ['Text generation (tg): generating a sequence of tokens', LB],
  benchHf: ['default to Q4_K_M, or falls back to the first file in the repo if Q4_K_M doesn\'t exist.', LB],
  benchDepth: ['each test can be run at a specified context depth, prefilling the KV cache with', LB],
  benchCtk: ['-ctk, --cache-type-k <t> (default: f16)', LB],
  benchCtv: ['-ctv, --cache-type-v <t> (default: f16)', LB],
  benchNoTok: ['The measurements with `llama-bench` do not include the times for tokenization and for sampling.', LB],
  benchReps: ['-r, --repetitions <n> number of times to repeat each test (default: 5)', LB],
  benchTable: ['| model | size | params | backend | ngl | test | t/s |', LB],
  metal: ['On MacOS, Metal is enabled by default. Using Metal makes the computation run on the GPU.', LBUILD],
  cmake: ['cmake -B build cmake --build build --config Release', LBUILD],
  mlxDesc: ['MLX is an array framework for machine learning on Apple silicon', MLXR],
  mlxUnified: ['Arrays in MLX live in shared memory. Operations on MLX arrays can be performed on any of the supported device types without transferring data.', MLXR],
  hfUnified: ['The CPU and GPU share one pool of unified memory.', L + 'hf-transformers-apple_silicon.md'],
  hfLegacy: ['Architectures other than Qwen3.5 and Qwen3.5 MoE go through the legacy loader, which always dequantizes.', L + 'hf-transformers-quantization-gguf.md'],
  mlxDefaults: ['mode_defaults = { "affine": (64, 4),', L + 'mlx-python-nn-layers-quantized.py'],
  mlmDesc: ['MLX LM is a Python package for generating text and fine-tuning large language models on Apple silicon with MLX.', MLM],
  mlmConvert: ['mlx_lm.convert --model mistralai/Mistral-7B-Instruct-v0.3 -q', MLM],
  mlmPip: ['pip install mlx-lm', MLM],
  mlmGen: ['mlx_lm.generate --prompt "How tall is Mt Everest?"', MLM],
  genPrompt: ['f"{response.prompt_tps:.3f} tokens-per-sec"', MLG],
  genGen: ['f"{response.generation_tps:.3f} tokens-per-sec"', MLG],
  genMem: ['print(f"Peak memory: {response.peak_memory:.3f} GB")', MLG],
  genMax: ['DEFAULT_MAX_TOKENS = 100', MLG],
  kvStart: ['DEFAULT_QUANTIZED_KV_START = 5000', MLG],
  rotating: ['To use the rotating key-value cache pass the argument `--max-kv-size n`', MLM],
  mlbCmd: ['mlx_lm.benchmark --model model/repo -p 2048 -g 128', MLB],
  mlbBf16: ['bf16 | 64.05 | 1780.63 | 52.47 | 9.02 | Qwen/Qwen3-4B-Instruct-2507', MLB],
  mlbQ8: ['q8 | 63.85 | 1606.573| 86.907 | 5.254 | mlx-community/Qwen3-4B-Instruct-2507-8bit', MLB],
  mlbQ4: ['q4 | 60.72 | 1622.27 | 134.52 | 3.35 | mlx-community/Qwen3-4B-Instruct-2507-4bit', MLB],
  mlbSetup: ['Performance benchmark on 64GB M4 Max', MLB],
  mlbCols: ['Precision | MMLU Pro | Prompt (2048) tok/sec | Generation (128) tok/sec | Memory GB | Repo', MLB],
  mlbEval: ['mlx_lm.evaluate --model model/repo --task mmlu_pro', MLB],
};
export const say = (k) => Q[k][0];

const GH = 'https://github.com/';
const LCPP = GH + 'ggml-org/llama.cpp/blob/fa9f928f25a5fc765c7d0d1c7deb64e8f1a762a4/';
const MLXC = GH + 'ml-explore/mlx/blob/b6be86cce8d12448c2b2baa942861438a4391599/';
const MLMC = GH + 'ml-explore/mlx-lm/blob/6fe0ce48c90cec11f2c305830ceba461051c33b2/';
const HFT = GH + 'huggingface/transformers/blob/f7ff58866e48de1c550a22d3b10d38dc3144453c/docs/source/en/';
export const SOURCES = {
  apple: { label: 'Apple: MacBook Pro (14-inch, 2021) technical specifications (200GB/s, 16GB unified memory)', url: 'https://support.apple.com/en-us/111902' },
  quantize: { label: 'llama.cpp (commit fa9f928): the quantize tool README, with the size and speed table for Llama-3.1-8B', url: LCPP + 'tools/quantize/README.md' },
  bench: { label: 'llama.cpp (commit fa9f928): the llama-bench README', url: LCPP + 'tools/llama-bench/README.md' },
  build: { label: 'llama.cpp (commit fa9f928): building llama.cpp, including Metal', url: LCPP + 'docs/build.md' },
  readme: { label: 'llama.cpp (commit fa9f928): README, install options', url: LCPP + 'README.md' },
  common: { label: 'llama.cpp (commit fa9f928): ggml-common.h, the block layouts of every quantization type', url: LCPP + 'ggml/src/ggml-common.h' },
  gguf: { label: 'ggml (commit bb877c0): the GGUF file format specification', url: GH + 'ggml-org/ggml/blob/bb877c0c51f38c52ee2d5e41d58e3d0c20f3fed4/docs/gguf.md' },
  discussion: { label: 'llama.cpp discussion 4167: Performance of llama.cpp on Apple Silicon M-series (table built at build 8e672ef, Nov 2023)', url: GH + 'ggml-org/llama.cpp/discussions/4167' },
  mlx: { label: 'MLX (commit b6be86c): README', url: MLXC + 'README.md' },
  mlxQuant: { label: 'MLX (commit b6be86c): nn/layers/quantized.py, the default group size and bits per mode', url: MLXC + 'python/mlx/nn/layers/quantized.py' },
  mlmReadme: { label: 'mlx-lm (commit 6fe0ce4): README', url: MLMC + 'README.md' },
  mlmBench: { label: 'mlx-lm (commit 6fe0ce4): BENCHMARKS.md (64GB M4 Max, mlx-lm 0.28.2, Oct 2025)', url: MLMC + 'mlx_lm/BENCHMARKS.md' },
  mlmGenerate: { label: 'mlx-lm (commit 6fe0ce4): generate.py, the options and the printed statistics', url: MLMC + 'mlx_lm/generate.py' },
  hfApple: { label: 'Hugging Face transformers (commit f7ff588): Apple Silicon (MPS, unified memory)', url: HFT + 'apple_silicon.md' },
  hfGguf: { label: 'Hugging Face transformers (commit f7ff588): GGUF files', url: HFT + 'quantization/gguf.md' },
  hfLlama: { label: 'Hugging Face transformers (commit f7ff588): llama.cpp integration', url: HFT + 'community_integrations/llama_cpp.md' },
  hubQ: { label: 'Hugging Face Hub: Qwen/Qwen3-8B-GGUF (official; file sizes from the Hub API)', url: 'https://huggingface.co/Qwen/Qwen3-8B-GGUF' },
  hubMlx4: { label: 'Hugging Face Hub: mlx-community/Qwen3-8B-4bit (community conversion; size from the Hub API)', url: 'https://huggingface.co/mlx-community/Qwen3-8B-4bit' },
  hubMlx8: { label: 'Hugging Face Hub: mlx-community/Qwen3-8B-8bit (community conversion; sizes from the Hub API)', url: 'https://huggingface.co/mlx-community/Qwen3-8B-8bit' },
  hubBf16: { label: 'Hugging Face Hub: Qwen/Qwen3-8B (file sizes from the Hub API)', url: 'https://huggingface.co/Qwen/Qwen3-8B' },
  qwen06: { label: 'Hugging Face Hub: Qwen/Qwen3-0.6B (file size from the Hub API)', url: 'https://huggingface.co/Qwen/Qwen3-0.6B' },
};

export const WORK = {
  lead: 'Use this when you want to know what a model will do on a Mac before you download it, and then check it on your own Mac.',
  rows: [
    { want: 'Know, before you download, whether a file will fit and how fast it can go.', do: 'Read the file size on the Hub and divide it by your Mac\'s memory bandwidth from Apple\'s spec page. Leave room for macOS, your apps and the cache.', check: 'Treat the floor as a best case. The one measured row on this page reached about two thirds to four fifths of it, on an older chip, build and model.' },
    { want: 'Install llama.cpp.', do: 'You need git and cmake installed. Clone the repository, then run `cmake -B build` and `cmake --build build --config Release`. The programs appear in `build/bin`. Metal, which runs the maths on the Mac\'s GPU, is on by default.', check: 'Run `./build/bin/llama-bench --help` and read the flags of your own build.' },
    { want: 'Measure prompt speed and generation speed of one GGUF file.', do: `Run \`${CMD.bench4}\`, then \`${CMD.bench8}\`. Each downloads its file first (several GB; the lab step gives the sizes). One model at a time, because the memory is shared.`, check: 'In the table it prints, read the row marked pp (prompt speed) and the row marked tg (generation speed), in tokens per second (t/s). Compare tg with the floor and the prediction on this page.' },
    { want: 'Measure the same with MLX.', do: `Install with \`${CMD.pip}\`, then run \`${CMD.generate}\`. It downloads the model first (several GB; the lab step gives the size).`, check: 'Read the lines it prints at the end: Prompt, Generation (each in tokens-per-sec) and Peak memory. Compare Generation with the floor of the four-bit file.' },
    { want: 'See what a long context does.', do: 'With llama-bench add `-d` and a depth, so each test starts with a filled cache. Then change the cache type with `-ctk` and `-ctv`. In mlx-lm, `--kv-bits` only starts after the number of tokens set by `--quantized-kv-start`.', check: 'Compare tg at a depth with tg at none. If you change the cache type, run a quality check too; this lesson measures none.' },
    { want: 'Make a GGUF yourself.', do: `Use the small Qwen3 model from the lab step, after installing llama.cpp as above (the convert script needs the repository's Python requirements). Convert it to a BF16 file: \`${CMD.convert}\`. Check the plan: \`${CMD.dry}\`. Then quantize: \`${CMD.quantize}\`.`, check: 'Compare the size the dry run reports with the real file. Our reading: quantizing the full Qwen3-8B this way would need its whole BF16 file loaded, which leaves this Mac almost no room.' },
    { want: 'Compare your numbers with published ones.', do: 'Write the setup beside every number: chip, model, engine and build, and prompt and generation lengths.', check: 'A number from another chip, model or build shows a shape, not a prediction for your Mac.' },
  ],
};

export const DEEPER = [
  { title: 'llama.cpp discussion: performance on Apple Silicon', url: SOURCES.discussion.url, why: 'The one table of llama-bench rows across Apple chips, with the build held fixed on purpose. Read the posting rules and the note that newer builds are faster.' },
  { title: 'llama.cpp quantize README', url: SOURCES.quantize.url, why: 'Bits per weight, size and speed for every quantization type on one model, and every option of the quantize tool.' },
  { title: 'The GGUF specification', url: SOURCES.gguf.url, why: 'The layout of the file, the metadata keys, and where the type of each tensor is written.' },
  { title: 'mlx-lm benchmarks', url: SOURCES.mlmBench.url, why: 'Speed, memory and a quality score for each precision of one Qwen3 model on one chip, with the commands used.' },
  { title: 'ggml-common.h', url: SOURCES.common.url, why: 'The exact struct of every block type, so you can count its bytes yourself.' },
];

export function quiz() {
  const s = story(), f = s.f, c = s.cache;
  return [
    { q: `Qwen3-8B in BF16 is ${fmtGB(f.bf16.bytes)}. Why does it not run well on a ${MAC.ramGB} GB ${MAC.chip} Mac, even before speed?`,
      a: `It is ${gib(f.bf16.gib)} of ${MAC.ramGB} GiB, which leaves ${gib(f.bf16.left)} for macOS, your apps and the cache, so it does not fit in practice. If it did, the floor is ${EXPR.macFloor} = ${fmtMs(f.bf16.s)} (${tps(f.bf16.tokS)}), against ${fmtMs(s.h100.s, 2)} on an H100 (${times(s.bwRatio)} more bandwidth). Floors by our model.` },
    { q: `Work out the floor and a prediction for the Q8_0 file on this Mac. Why is it only a prediction?`,
      a: `Floor: ${fmtInt(f.q8.bytes)} bytes ÷ ${fmtInt(BW_MAC)} bytes/s = ${fmtMs(f.q8.s)}, ${tps(f.q8.tokS)}. The ${SETUP.year} ${MAC.chip} row reached ${p1(s.m1[1].frac)} of its floor with Q8_0, so about ${tps(s.pred.q8.at)} (the share and the floor are shown rounded; the prediction uses the unrounded ones). It is a prediction: the row is another model (${M1.model}) and an old build, and nothing here was run on Qwen3-8B.` },
    { q: 'Quantizing a model made generation faster but prompt processing barely changed. Why?',
      a: `Generation reads every weight once for every token, so fewer bytes means less time: ${times(s.ratio.m1.tg)} from F16 to Q4_0 on the M1 Pro row. Prompt processing reuses each weight for many tokens at once (our explanation: it is limited by maths, not by reading), so it stayed near ${times(s.ratio.m1.pp)}. The same shape is in the llama.cpp quantize README (${times(s.ratio.readme.tg)} and ${times(s.ratio.readme.pp)}) and the mlx-lm benchmark (${times(s.ratio.mlx.tg)} and ${times(s.ratio.mlx.pp)}).` },
    { q: 'Is GGUF a quantization method? And how many bits per weight is a Q4_K_M file?',
      a: `No. GGUF is a file format: metadata, tokenizer and tensors in one file, with the type of each tensor written in it. Q4_K_M is a mixture of block types. A pure Q4_K block is ${f2(BLOCKS[2].bits)} bits per weight, but the real Qwen3-8B file is ${EXPR.q4Bits} = ${f3(f.q4.bpw)}.` },
    { q: `At what context does the BF16 cache grow as large as the Q4_K_M file, and what does ${fmtInt(c[2].n)} tokens do to the floor?`,
      a: `One token of cache is ${fmtInt(KV_TOK)} bytes, so the file's ${fmtInt(f.q4.bytes)} bytes equal about ${fmtInt(s.cross.tokens)} tokens, inside the model's ${fmtInt(M.maxContext)}-token limit. At ${fmtInt(c[2].n)} tokens the floor goes from ${fmtMs(f.q4.s)} to ${f1(c[2].ms)} ms (+${pct(c[2].more)}). Floors by our model, BF16 cache, one request.` },
  ];
}
