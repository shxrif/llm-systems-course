// Lesson 3.1a, "Not only NVIDIA": the single source of truth for every fact and number.
// Facts: the saved files under sources/t3-not-only-nvidia/ (README.txt says how each was saved) and the H100 files saved for lesson 5.38.
// tests/check-t3-not-only-nvidia.mjs finds every quote below, word for word, in its saved file.
// Everything here is a floor by our model: bytes to read divided by a vendor's peak speed. Nothing was run on any chip.
import { fmtInt, bytesPerToken, KV_DTYPES, H100_BF16, denseFlops, MODELS, SOURCES as SC } from '../chunking/math.js';
import { M, G, bigStep } from '../specdec/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
export const MODEL = M;                                   // Qwen3-8B, BF16 weights from its safetensors index
export const W = M.weightBytes;
export const BF16B = KV_DTYPES.bf16.bytes;                 // bytes per BF16 number
export const KVTOK = bytesPerToken(M, KV_DTYPES.bf16.bytes);   // cache bytes per token, BF16
export const LLAMA_W = MODELS['llama31-8b'].weightBytes;  // Llama 3.1 8B, the model in Cerebras's speed claim
const GIB = 2 ** 30, MIB = 2 ** 20, TIB = 2 ** 40;

// ---- chips with a memory stack next to the die (HBM) ----------------------------------------------------------------------------
// mem in bytes as the vendor words it (GB or GiB), bw in bytes per second, flops = dense BF16 matrix rate (sparse figures are never used).
export const HBM = {
  h100: { key: 'h100', name: 'H100 SXM', memText: '80 GB', mem: 80e9, bwTBs: parseFloat(G.bandwidthTBs), bw: parseFloat(G.bandwidthTBs) * 1e12, flops: denseFlops(), linkGBs: 900 },
  mi355x: { key: 'mi355x', name: 'MI355X', memText: '288 GB', mem: 288e9, bwTBs: 8, bw: 8e12, flops: 2.5e15, linkGBs: null },
  trn2: { key: 'trn2', name: 'Trainium2', memText: '96 GiB', mem: 96 * GIB, bwTBs: 2.9, bw: 2.9e12, flops: 667e12, linkGBs: 1280 },
};
export const HBM_KEYS = ['h100', 'mi355x', 'trn2'];
export const SPARSE = { h100Bf16TF: H100_BF16.sparseTF, mi355xBf16PF: 5, trn2FP8TF: 2563 };   // vendor "with sparsity" figures, shown only to say we do not use them

// ---- on-chip memory first -------------------------------------------------------------------------------------------------------
export const CEREBRAS = { chip: 'WSE-3', sramGB: 44, sram: 44e9, bwPBs: 21, bw: 21e15, claimTps: 1800, h100x: 7000, blogParams: 70e9, blogBytesEach: 2, tenTps: 10, thousandTps: 1000, systemsFor70: 4, singleChipModelB: 20 };
export const LPU = { name: 'Groq 3 LPU', sramMB: 500, sram: 500e6, bwTBs: 150, bw: 150e12, c2cLinks: 96, c2cGbps: 112, c2cTBs: 2.5, trayChips: 16, trayPBs: 2.4, rackChips: 256, rackGB: 128, rackPBs: 40, rackScaleTBs: 640, trayScaleTBs: 40 };
export const SN40L = { name: 'SN40L', sramMiB: 520, hbmGiB: 64, hbmTBs: 1.8, ddrTiB: 1.5, ddrGBs: 200, bf16TF: 638, hbm: 64 * GIB, hbmBw: 1.8e12, ddr: 1.5 * TIB, ddrBw: 200e9, loadTBs: 1, textTBs: 2, experts: 150 };

// ---- the maths -------------------------------------------------------------------------------------------------------------------
const roomTokens = (mem, wBytes = W) => Math.floor((mem - wBytes) / KVTOK);
export function story() {
  const hbm = HBM_KEYS.map((k) => {
    const c = HBM[k];
    return { ...c, linkTBs: c.linkGBs / 1000, memGB: c.mem / 1e9, floorS: W / c.bw, floorMs: (W / c.bw) * 1000, tps: c.bw / W, ridge: c.flops / c.bw, flopsTF: c.flops / 1e12, room: roomTokens(c.mem), roomK: roomTokens(c.mem) / 1000, fitX: c.mem / W };
  });
  const [h, a, t] = hbm;
  const cer = {
    wGB: W / 1e9, fillPct: (W / CEREBRAS.sram) * 100, tps: CEREBRAS.bw / W, llamaCeiling: CEREBRAS.bw / LLAMA_W, share: CEREBRAS.claimTps / (CEREBRAS.bw / LLAMA_W), sharePct: (CEREBRAS.claimTps / (CEREBRAS.bw / LLAMA_W)) * 100,
    floorUs: (W / CEREBRAS.bw) * 1e6, room: roomTokens(CEREBRAS.sram), roomK: roomTokens(CEREBRAS.sram) / 1000,
    blogBytes: CEREBRAS.blogParams * CEREBRAS.blogBytesEach, blogGB: (CEREBRAS.blogParams * CEREBRAS.blogBytesEach) / 1e9,
    blogTenTBs: (CEREBRAS.blogParams * CEREBRAS.blogBytesEach * CEREBRAS.tenTps) / 1e12, blogThousandTBs: (CEREBRAS.blogParams * CEREBRAS.blogBytesEach * CEREBRAS.thousandTps) / 1e12,
    blogSystems: Math.ceil((CEREBRAS.blogParams * CEREBRAS.blogBytesEach) / CEREBRAS.sram), singleChipBytes: CEREBRAS.singleChipModelB * 1e9 * CEREBRAS.blogBytesEach,
    thousandTBs: (W * CEREBRAS.thousandTps) / 1e12, h100sFor1000: Math.ceil((W * CEREBRAS.thousandTps) / HBM.h100.bw),
    h100Ratio: CEREBRAS.bw / HBM.h100.bw, h100Gap: CEREBRAS.h100x,
  };
  const lpuChips = Math.ceil(W / LPU.sram);
  const lpu = {
    chips: lpuChips, chipsBy: W / LPU.sram, chipsLlama: Math.ceil(LLAMA_W / LPU.sram),
    layerUs: (W / LPU.bw) * 1e6, layerTps: LPU.bw / W, parallelUs: (W / (lpuChips * LPU.bw)) * 1e6, parallelTps: (lpuChips * LPU.bw) / W,
    trayBwTBs: (LPU.trayPBs * 1000) / LPU.trayChips, rackSramGB: (LPU.rackChips * LPU.sram) / 1e9, rackBwTBs: (LPU.rackPBs * 1000) / LPU.rackChips, rackLinkTBs: LPU.rackScaleTBs / LPU.rackChips, trayLinkTBs: LPU.trayScaleTBs / LPU.trayChips,
    linkOneWayTBs: (LPU.c2cLinks * LPU.c2cGbps) / 8 / 1000, rawBothTBs: ((LPU.c2cLinks * LPU.c2cGbps) / 8 / 1000) * 2, rackSumPBs: (LPU.rackChips * LPU.bwTBs) / 1000, linkVsHbm: LPU.c2cTBs / HBM.trn2.linkGBs * 1000, bwVsH100: LPU.bw / HBM.h100.bw,
    sramVsH100: LPU.sram / HBM.h100.mem, sramPct: (LPU.sram / HBM.h100.mem) * 100, fitX: LPU.sram / W,
  };
  const sn = {
    ridge: (SN40L.bf16TF * 1e12) / SN40L.hbmBw, hbmFloorMs: (W / SN40L.hbmBw) * 1000, hbmTps: SN40L.hbmBw / W, ddrFloorMs: (W / SN40L.ddrBw) * 1000, ddrTps: SN40L.ddrBw / W,
    ddrSlower: SN40L.hbmBw / SN40L.ddrBw, copies: Math.floor(SN40L.ddr / W), hbmCopies: Math.floor(SN40L.hbm / W), switchMs: (W / (SN40L.loadTBs * 1e12)) * 1000, ddrToHbm: SN40L.ddr / SN40L.hbm,
    hbmGB: SN40L.hbm / 1e9, ddrTB: SN40L.ddr / 1e12, sramMB: (SN40L.sramMiB * MIB) / 1e6,
  };
  const plain = bigStep(1).s;               // lesson 5.12's floor on one H100: weights plus one chat's cache
  return {
    wGB: W / 1e9, kvKiB: KVTOK / 1024, plainMs: plain * 1000, cacheMs: (plain - W / HBM.h100.bw) * 1000,
    hbm, h, a, t, cer, lpu, sn,
    h100Dense: H100_BF16.sparseTF / H100_BF16.sparsityFactor,
    miVsH: a.tps / h.tps, tVsH: t.tps / h.tps, aMem: a.mem / h.mem, aBw: a.bw / h.bw,
    gibGap: ((96 * GIB) / 1e9), gibGapPct: ((96 * GIB) / 96e9 - 1) * 100, gib: 96,
    nvlinkVsTrn: HBM.h100.linkGBs / HBM.trn2.linkGBs,
    rows: [
      { name: 'H100 SXM', bwText: `${h.bwTBs} TB/s`, tps: h.tps },
      { name: 'MI355X', bwText: `${a.bwTBs} TB/s`, tps: a.tps },
      { name: 'Trainium2', bwText: `${t.bwTBs} TB/s`, tps: t.tps },
      { name: 'SN40L (HBM)', bwText: `${SN40L.hbmTBs} TB/s`, tps: sn.hbmTps },
      { name: 'Groq 3 LPU', bwText: `${LPU.bwTBs} TB/s`, tps: lpu.layerTps },
      { name: 'WSE-3', bwText: `${CEREBRAS.bwPBs} PB/s`, tps: cer.tps },
    ],
  };
}

// ---- formatting ------------------------------------------------------------------------------------------------------------------
export const fmtGB = (x, d = 2) => `${x.toFixed(d)} GB`;
export const fmtMs = (x, d = 2) => `${x.toFixed(d)} ms`;
export const fmtUs = (x, d = 1) => `${x.toFixed(d)} µs`;
export const fmtTps = (x, d = 0) => `${fmtInt(Math.round(x * 10 ** d) / 10 ** d)} tokens/s`;
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);
export const f0 = (x) => x.toFixed(0);
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const pct = (x, d = 1) => `${x.toFixed(d)}%`;
export const CMD = { hbmRule: 'floor per token = weight bytes ÷ memory bandwidth' };
export const FORMULA = {
  floor: 'floor per token = weight bytes ÷ memory bandwidth',
  ridge: 'chats per step where compute time = weight-read time = dense BF16 FLOP/s ÷ bytes/s',
  tokens: 'tokens per second = bandwidth ÷ weight bytes',
  gib: 'GiB × 1,073,741,824 bytes; GB × 1,000,000,000 bytes',
};
export const EXPR = {
  cerDate: '27 Aug 2024',
  h100: `${fmtInt(W)} bytes ÷ ${parseFloat(G.bandwidthTBs)} TB/s`,
};

// ---- quotes: [text, file under sources/] ----
const T = 't3-not-only-nvidia/', H = 'multigpu/';
export const Q = {
  h100Bw: ['GPU Memory 80GB 94GB GPU Memory Bandwidth 3.35TB/s 3.9TB/s', H + 'nvidia-h100-page.txt'],
  h100Bf16: ['BFLOAT16 Tensor Core* 1,979 teraFLOPS 1,671 teraFLOPS', H + 'nvidia-h100-page.txt'],
  h100Sparse: ['* With sparsity', H + 'nvidia-h100-page.txt'],
  h100Nvlink: ['Interconnect NVIDIA NVLink™: 900GB/s', H + 'nvidia-h100-page.txt'],
  sparsityDouble: ['doubling the performance of standard Tensor Core operations', H + 'nvidia-hopper-arch-blog.txt'],
  amdHead: ['enabling high density infrastructures with 288GB HBM3E memory, 8TB/s bandwidth, and expanded MXFP6 and MXFP4 datatype support.', T + 'amd-mi355x.txt'],
  amdBf16: ['Peak bfloat16 (BF16) Matrix Performance 2.5 PFLOPs Peak bfloat16 (BF16) Matrix Performance with Structured Sparsity 5 PFLOPs', T + 'amd-mi355x.txt'],
  amdLlc: ['Last Level Cache (LLC) 256 MB', T + 'amd-mi355x.txt'],
  rocmVllm: ['vLLM provides tools and techniques specifically designed for efficient model inference on AMD Instinct GPUs.', T + 'rocm-workload.txt'],
  trnMem: ['96 GiB of device memory with 2.9 TB/sec of bandwidth.', T + 'neuron-trainium2.txt'],
  trnBf16: ['667 BF16/FP16/TF32 TFLOPS', T + 'neuron-trainium2.txt'],
  trnSparse: ['2,563 FP8/FP16/BF16/TF32 sparse TFLOPS', T + 'neuron-trainium2.txt'],
  trnLink: ['NeuronLink-v3 for chip-to-chip interconnect provides 1.28 TB/sec bandwidth per chip.', T + 'neuron-trainium2.txt'],
  trnPool: ['Memory Pool Size Up to 16 chips Up to 64 chips', T + 'neuron-trainium2.txt'],
  cerMove: ['Generating one token requires moving 140GB once from memory to compute.', T + 'cerebras-inference.txt'],
  cerTen: ['To generate 10 tokens per second would require 10 * 140 = 1.4 TB/s of memory bandwidth.', T + 'cerebras-inference.txt'],
  cerThousand: ['Instantaneous inference would require ~1,000 tokens per second or 140 TB/s', T + 'cerebras-inference.txt'],
  cerGpuSram: ['Since GPUs only have ~200MB of on-chip memory', T + 'cerebras-inference.txt'],
  cerSram: ['we are able to integrate 44GB of SRAM on a single chip', T + 'cerebras-inference.txt'],
  cerBw: ['the WSE-3 has 21 petabytes/s of aggregate memory bandwidth', T + 'cerebras-inference.txt'],
  cerFit: ['20B models fit on a single CS-3 while 70B models fit on as few as four systems.', T + 'cerebras-inference.txt'],
  cerClaim: ['Cerebras inference delivers 1,800 tokens per second for Llama3.1 8B', T + 'cerebras-inference.txt'],
  cer16: ['Cerebras inference runs Llama3.1 8B and 70B models using the original 16-bit weights released by Meta', T + 'cerebras-inference.txt'],
  cerVary: ['Observed inference speed improvements versus GPU-based systems may vary depending on workload, configuration, date and models being tested.', T + 'cerebras-inference.txt'],
  lpuSram: ['Each LPU features 500 MB of compiler-managed SRAM', T + 'nvidia-groq3-lpx.txt'],
  lpuBw: ['the LPX pairs 150 TB/s of on-chip memory bandwidth with high bandwidth scale-up chip-to-chip (C2C) communication per LPU', T + 'nvidia-groq3-lpx.txt'],
  lpuLinks: ['Each LPU connects through 96 C2C links running at 112 Gbps each', T + 'nvidia-groq3-lpx.txt'],
  lpuLinkAgg: ['aggregate I/O bi-directional bandwidth of 2.5 TB/s', T + 'nvidia-groq3-lpx.txt'],
  lpuTray: ['LP30 chips 16 On-chip SRAM 8 GB SRAM bandwidth 2.4 PB/s', T + 'nvidia-groq3-lpx.txt'],
  lpuRack: ['Total SRAM capacity 128 GB On-chip SRAM bandwidth 40 PB/s Scale-up density 256 chips Scale-up bandwidth 640 TB/s', T + 'nvidia-groq3-lpx.txt'],
  lpuTrayScale: ['Scale-up bandwidth 40 TB/s', T + 'nvidia-groq3-lpx.txt'],
  lpuCompiler: ['the compiler explicitly schedules computation, data movement, and synchronization', T + 'nvidia-groq3-lpx.txt'],
  lpuSplit: ['accelerates the latency-sensitive portions of the decode loop, including FFN and MoE expert execution, while Rubin GPUs continue to handle prefill and decode attention.', T + 'nvidia-groq3-lpx.txt'],
  lpuDraft: ['LPX is well-suited to act as the draft-generation engine in this architecture.', T + 'nvidia-groq3-lpx.txt'],
  lpuSmallBatch: ['this determinism helps keep time-to-first-token and per-token latency stable, even at small batch sizes.', T + 'nvidia-groq3-lpx.txt'],
  snTiers: ['The three memory tiers in SN40L are: 520 MiB of on-chip PMU SRAM, 64 GiB of co-packaged HBM, and up to 1.5 TiB of DDR DRAM (using pluggable DIMMs).', T + 'arxiv-2405.07518.txt'],
  snTable: ['Compute Capability 638 BFLOAT16 (BF16) TFLOPs SRAM Capacity 520 MB HBM Capacity 64 GB HBM Bandwidth 1.8 TB/s DDR Capacity 1.5 TB DDR Bandwidth 200 GB/s', T + 'arxiv-2405.07518.txt'],
  snText: ['The HBM tier has 64 GiB of capacity with a peak bandwidth of about 2 TB/s per socket.', T + 'arxiv-2405.07518.txt'],
  snLoad: ['Models are loaded from DDR to HBM at over 1 TB/s in a single SN40L Node.', T + 'arxiv-2405.07518.txt'],
  snCoe: ['Weights for all 150 experts are held in high capacity DDR, while weights for the router are held in HBM.', T + 'arxiv-2405.07518.txt'],
  snWall: ['The disproportionate increase in compute-to-memory ratio of modern AI accelerators have created a memory wall', T + 'arxiv-2405.07518.txt'],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  amd: { label: 'AMD Instinct MI355X official product page (specifications)', url: 'https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html' },
  neuron: { label: 'AWS Neuron docs: Trainium2 Architecture (Neuron 2.34.0 banner)', url: 'https://awsdocs-neuron.readthedocs-hosted.com/en/latest/general/arch/neuron-hardware/trainium2.html' },
  sn40l: { label: 'Prabhakar et al., SambaNova SN40L: Scaling the AI Memory Wall with Dataflow and Composition of Experts (arXiv 2405.07518, v2)', url: 'https://arxiv.org/abs/2405.07518' },
  lpx: { label: 'NVIDIA Technical Blog: Inside NVIDIA Groq 3 LPX, the low-latency inference accelerator for the Vera Rubin platform', url: 'https://developer.nvidia.com/blog/inside-nvidia-groq-3-lpx-the-low-latency-inference-accelerator-for-the-nvidia-vera-rubin-platform' },
  cerebras: { label: 'Cerebras blog, 27 Aug 2024: Introducing Cerebras Inference, AI at Instant Speed', url: 'https://www.cerebras.ai/blog/introducing-cerebras-inference-ai-at-instant-speed' },
  rocm: { label: 'ROCm docs: AMD Instinct MI300 / MI350 workload optimization', url: 'https://rocm.docs.amd.com/en/latest/how-to/rocm-for-ai/inference-optimization/workload.html' },
  h100: { label: 'NVIDIA H100 page (H100 SXM: 80GB, 3.35TB/s; BF16 figure is with sparsity)', url: 'https://www.nvidia.com/en-us/data-center/h100/' },
  qwen3Config: SC.qwen3Config,
};

export const WORK = {
  lead: 'Use this when someone offers you a non-NVIDIA accelerator, or a cloud instance with one, and you must judge it for decode speed.',
  rows: [
    { want: 'Compare two chips for one model.', do: 'Write down memory size, memory bandwidth, dense BF16 compute and the chip-to-chip link from each vendor sheet, and note which are "with sparsity".', check: 'Divide the model file size by the bandwidth. If the result is not close to the vendor claim, find out what else the claim includes.' },
    { want: 'Check that the model fits.', do: 'Add the weight bytes and the cache you need, and compare with the memory on one chip, in the same unit (GB or GiB).', check: 'If it does not fit, count the chips and ask what the link costs.' },
    { want: 'Read a speed claim.', do: 'Copy the model, the weight format, the batch, the chip count and the date next to the number.', check: 'A claim without those five is a hint, not a measurement.' },
    { want: 'Try the chip with your own engine.', do: 'Check that your serving engine lists that chip and that your model format is supported, then benchmark with your own prompts.', check: 'Compare tokens per second at the batch you will really run, not only at one chat.' },
  ],
};

export const DEEPER = [
  { title: 'AMD Instinct MI355X specifications', url: SOURCES.amd.url, why: 'The official table: memory, bandwidth and every number format, with the sparse rows marked.' },
  { title: 'AWS Neuron: Trainium2 architecture', url: SOURCES.neuron.url, why: 'What one Trainium2 chip holds and how its cores, memory and links are counted.' },
  { title: 'SambaNova SN40L paper', url: SOURCES.sn40l.url, why: 'Why a third, larger memory tier sits behind the HBM and what it buys when you host many models.' },
  { title: 'NVIDIA on Groq 3 LPX', url: SOURCES.lpx.url, why: 'How an SRAM-only chip is scheduled by its compiler and paired with GPUs in one serving loop.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'You read one chat at a time on one chip. What sets the floor on time per token?',
      a: `The weight bytes divided by the memory bandwidth: ${fmtInt(W)} bytes for Qwen3-8B in BF16. On an H100 that is ${fmtMs(s.h.floorMs)} (our arithmetic, a floor, not a measurement).` },
    { q: 'A sheet says 96 GiB and another says 96 GB. Are they the same?',
      a: `No. ${FORMULA.gib}. 96 GiB is ${fmtGB(s.gibGap, 1)}, about ${pct(s.gibGapPct, 1)} more than 96 GB.` },
    { q: `Qwen3-8B needs about ${fmtGB(s.wGB, 1)} for weights. Why does a Groq 3 LPU chip not hold it?`,
      a: `One LPU has ${LPU.sramMB} MB of SRAM, so the weights alone need ${s.lpu.chips} chips (${f1(s.lpu.chipsBy)} chips' worth, rounded up). The price of the fast memory is that it is small.` },
    { q: `Cerebras says ${fmtInt(CEREBRAS.claimTps)} tokens per second for Llama3.1 8B. How far is that below the bandwidth floor?`,
      a: `Our arithmetic: ${CEREBRAS.bwPBs} PB/s ÷ ${fmtInt(LLAMA_W)} bytes = ${fmtInt(Math.round(s.cer.llamaCeiling))} tokens/s, so the claim is ${pct(s.cer.sharePct, 2)} of it. Weight reading is not what limits that claim; the page does not say what does.` },
    { q: 'Why do some chips pair a small fast memory with a big slow one, as the SN40L does?',
      a: `Capacity and speed trade off. The SN40L has ${SN40L.hbmGiB} GiB at ${SN40L.hbmTBs} TB/s and up to ${SN40L.ddrTiB} TiB at ${SN40L.ddrGBs} GB/s: the big tier holds about ${s.sn.copies} copies of Qwen3-8B, but reading from it is ${times(s.sn.ddrSlower, 0)} slower per byte.` },
  ];
}
