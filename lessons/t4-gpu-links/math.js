// Lesson 4.1, "GPU links": the single source of truth for every fact and number.
// Facts: the saved files under sources/multigpu/ (see sources/t4-gpu-links/README.txt). Nothing here was run on a GPU.
// tests/check-t4-gpu-links.mjs finds every quote below, word for word, in its saved file.
import { fmtInt, MODELS } from '../kv-cache/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
export const VERSION = 'v0.34.0';
export const M = MODELS['qwen3-8b'];
export const HIDDEN = 4096, BF16_BYTES = 2;            // Qwen3-8B config hidden_size; BF16 = two bytes per value
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell

// ---- the wires, as the vendors quote them (GB/s = 10^9 bytes per second) ------------------------------------------------------
export const SPEC = {
  hbm: 3350,            // H100 SXM memory bandwidth: 3.35 TB/s
  nvlink: 900,          // NVLink, fourth generation: "total" bandwidth per GPU (both directions)
  nvlinkLinks: 18,      // maximum links per GPU
  nvlinkCard: 600,      // the 94 GB PCIe card's NVLink (bridge), total
  pcie: 128,            // PCIe Gen 5, total; 64 each direction is stated by NVIDIA
  pcieEach: 64,
  nicGbit: 400,         // one ConnectX-7 / NDR InfiniBand port, gigabits per second
  nics: 8, gpus: 8,     // DGX H100: eight cards, eight GPUs
  nvSwitchPorts: 64, switchGpus: 256, switchNodes: 32,
  megaIn: 300, megaOut: 100,      // Megatron-LM's cluster (V100 era): GPUs in a server, and between servers
  amdLinks: 7, amdLink: 144,      // AMD MI355X: Infinity Fabric links per GPU, peak GB/s per link (the sheet names no direction)
  oldNicGbit: 100,                // a slower network card, gigabits per second (our example)
  podGpus: 3072, overSub: 7, rackServers: 2, rackGpus: 16,   // Llama 3 cluster: full bandwidth in a pod, 1:7 above the pods
  planes: 8,                      // DeepSeek-V3's network: one plane per GPU of a node
  nvl72: 72, nvl72TB: 130,        // GB200 and GB300 NVL72: GPUs in one NVLink domain, TB/s of NVLink for the rack
  nvlink5: 1800,                  // fifth-generation NVLink per GPU, total
  gb300Gbit: 800,                 // GB300 NVL72: network per GPU, gigabits per second
  twoServers: 16,                 // a group of 16 GPUs: two eight-GPU servers (our example)
};
export const BITS = 8;
export const RATE = {   // GB/s each way, as one pipe
  hbm: SPEC.hbm,
  nvlink: SPEC.nvlink / 2,
  nvlinkCard: SPEC.nvlinkCard / 2,
  pcie: SPEC.pcieEach,
  ib: SPEC.nicGbit / BITS,
  oldIb: SPEC.oldNicGbit / BITS,
  thin: SPEC.nicGbit / BITS / SPEC.overSub,
  nvlink5: SPEC.nvlink5 / 2,
  gb300: SPEC.gb300Gbit / BITS,
};
export const WIRES = [
  { key: 'nvlink', name: 'NVLink', gbs: RATE.nvlink },
  { key: 'pcie', name: 'PCIe', gbs: RATE.pcie },
  { key: 'ib', name: 'InfiniBand', gbs: RATE.ib },
];
export const BATCH = 32, CHUNK = 2048;                // tokens: a decode batch, and a prefill chunk (our picks)
export const DEMO = { seed: 7, steps: 1000, maxTokens: 64 };

const sec = (bytes, gbs) => bytes / (gbs * 1e9);
const s0 = () => M.weightBytes;
export function story() {
  const layers = M.layers, weights = M.weightBytes;
  const msg = (tokens) => tokens * HIDDEN * BF16_BYTES;
  const dec = msg(BATCH), pre = msg(CHUNK);
  const wRead = sec(weights, RATE.hbm);
  const per = (bytes) => WIRES.map((w) => { const t = sec(bytes, w.gbs); return { ...w, t, steps: t * layers, share: (t * layers) / wRead }; });
  // seeded demo: a thousand decode steps with 1 to 64 tokens each
  let x = DEMO.seed, sum = 0;
  for (let i = 0; i < DEMO.steps; i++) { x = (x * RNG.mul) % RNG.mod; sum += (x % DEMO.maxTokens + 1) * HIDDEN * BF16_BYTES; }
  const meanBytes = sum / DEMO.steps;
  return {
    layers, weights, wRead,
    weightTimes: [{ key: 'hbm', name: 'memory', gbs: RATE.hbm, t: wRead }, ...WIRES.map((w) => ({ ...w, t: sec(weights, w.gbs) }))],
    perLink: SPEC.nvlink / SPEC.nvlinkLinks,
    slower: { nvlink: sec(s0(), RATE.nvlink) / wRead, pcie: sec(s0(), RATE.pcie) / wRead, ib: sec(s0(), RATE.ib) / wRead },
    ratio: { total: SPEC.nvlink / SPEC.pcie, ib: RATE.nvlink / RATE.ib, mem: RATE.hbm / RATE.nvlink, mega: SPEC.megaIn / SPEC.megaOut, node: SPEC.nics * RATE.ib },
    dec: { tokens: BATCH, bytes: dec, rows: per(dec) },
    pre: { tokens: CHUNK, bytes: pre, rows: per(pre) },
    demo: { ...DEMO, meanBytes, rows: per(meanBytes) },
    amdTotal: SPEC.amdLinks * SPEC.amdLink,
    oldIbT: sec(weights, RATE.oldIb),
    rack: { perGpuTB: SPEC.nvl72TB / SPEC.nvl72, x450: RATE.nvlink5 / RATE.nvlink, xIb: RATE.nvlink5 / RATE.ib, t: sec(pre, RATE.nvlink5) * layers, ibT: sec(pre, RATE.ib) * layers },
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const fmtUs = (s, d = 2) => `${(s * 1e6).toFixed(d)} µs`;
export const fmtGBs = (x) => `${fmtInt(x)} GB/s`;
export const fmtGB = (b) => `${(b / 1e9).toFixed(2)} GB`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const FORMULA = { time: 'time = bytes ÷ bandwidth', bits: 'gigabits ÷ 8 = gigabytes', each: 'one direction = total ÷ 2' };
export const CMD = {
  tp: '--tensor-parallel-size', pp: '--pipeline-parallel-size',
  topo: 'nvidia-smi topo -m',
};
export const EXPR = {
  ib: `${SPEC.nicGbit} gigabits ÷ ${BITS} = ${SPEC.nicGbit / BITS} GB/s`,
  nvEach: `${SPEC.nvlink} ÷ 2 = ${SPEC.nvlink / 2} GB/s`,
  node: `${SPEC.nics} cards × ${SPEC.nicGbit / BITS} GB/s = ${SPEC.nics * SPEC.nicGbit / BITS} GB/s`,
  perLink: `${SPEC.nvlink} ÷ ${SPEC.nvlinkLinks} = ${SPEC.nvlink / SPEC.nvlinkLinks} GB/s`,
  amd: `${SPEC.amdLinks} × ${SPEC.amdLink} = ${fmtInt(SPEC.amdLinks * SPEC.amdLink)} GB/s`,
  thin: `${RATE.ib} ÷ ${SPEC.overSub} = ${RATE.thin.toFixed(1)} GB/s`,
  rack: `${SPEC.nvl72TB} TB/s ÷ ${SPEC.nvl72} = ${(SPEC.nvl72TB / SPEC.nvl72).toFixed(1)} TB/s`,
  msg: `${BATCH} tokens × ${HIDDEN} values × ${BF16_BYTES} bytes = ${fmtInt(BATCH * HIDDEN * BF16_BYTES)} bytes`,
  chunk: `${CHUNK} tokens × ${HIDDEN} values × ${BF16_BYTES} bytes = ${fmtInt(CHUNK * HIDDEN * BF16_BYTES)} bytes`,
};

// ---- quotes: [text, file under sources/] ----
const MG = 'multigpu/', V = MG + 'vllm-v0.34.0-', LG = 't4-gpu-links/', AMD = 't3-not-only-nvidia/amd-mi355x.txt', L3 = MG + 'arxiv-2407.21783.txt';
export const Q = {
  hbm: ['GPU Memory Bandwidth 3.35TB/s', MG + 'nvidia-h100-page.txt'],
  h100Sxm: ['NVIDIA NVLink™: 900GB/s', MG + 'nvidia-h100-page.txt'],
  h100Card: ['NVIDIA NVLink: 600GB/s PCIe Gen5: 128GB/s', MG + 'nvidia-h100-page.txt'],
  nvlinkTable: ['Fourth Generation Fifth Generation Sixth Generation NVLink Bandwidth per GPU 900 GB/s 1,800 GB/s 3,000 GB/s Maximum Number of Links per GPU 18 18 36', MG + 'nvidia-nvlink-page.txt'],
  nvlinkTotal: ['with 900 GB/sec total bandwidth for multi-GPU IO operating at 7x the bandwidth of PCIe Gen 5.', MG + 'nvidia-hopper-arch-blog.txt'],
  nvswitch: ['Each NVSwitch inside a node provides 64 ports of fourth-generation NVLink links to accelerate multi-GPU connectivity.', MG + 'nvidia-hopper-arch-blog.txt'],
  nvswitchSystem: ['enabling up to 32 nodes or 256 GPUs to be connected over NVLink in a 2:1 tapered, fat tree topology.', MG + 'nvidia-hopper-arch-blog.txt'],
  pcie: ['PCIe Gen 5 provides 128 GB/sec total bandwidth (64 GB/sec in each direction)', MG + 'nvidia-hopper-arch-blog.txt'],
  dgxGpus: ['For H100: 8 x NVIDIA H100 GPUs that provide 640 GB total GPU memory', MG + 'nvidia-dgx-h100-user-guide-intro.txt'],
  dgxNics: ['4 x OSFP ports for 8 x NVIDIA® ConnectX®-7 Single Port InfiniBand Cards Each card provides the following speeds: InfiniBand (default): Up to 400Gbps', MG + 'nvidia-dgx-h100-user-guide-intro.txt'],
  ndr: ['NDR (4 lanes x 100Gb/s per lane) port', MG + 'nvidia-connectx7-specifications.txt'],
  megatron: ['with 300 GB/sec bandwidth between GPUs inside a server via NVSwitch and 100 GB/sec of interconnect bandwidth between servers using 8 InfiniBand adapters per server', MG + 'arxiv-1909.08053.txt'],
  megaOne: ['requires only a single all-reduce operation in the forward pass', MG + 'arxiv-1909.08053.txt'],
  vllmTp: ['Set `tensor_parallel_size` to the number of GPUs per node and `pipeline_parallel_size` to the number of nodes.', V + 'docs-serving-parallelism_scaling.md'],
  customAr: ['for 4 or more non NVLink-capable GPUs, custom allreduce provides', V + 'vllm-distributed-device_communicators-custom_all_reduce.py'],
  stage: ['"hidden_states": hidden_states, "residual": residual,', V + 'vllm-model_executor-models-qwen2.py'],
  amdLinks: ['Infinity Fabric™ Links 7', AMD],
  amdLink: ['Peak Infinity Fabric™ Link Bandwidth 144 GB/s', AMD],
  roceBoth: ['Both RoCE and Infiniband clusters leverage 400 Gbps interconnects between GPUs.', L3],
  roceSame: ['we tune both of them to provide equivalent performance for these large training workloads', L3],
  rack16: ['each rack hosts 16 GPUs split between two servers', L3],
  pod: ['a pod of 3,072 GPUs with full bisection bandwidth', L3],
  overSub: ['an oversubscription ratio of 1:7', L3],
  acrossPods: ['aiming to minimize network communication across pods', L3],
  planes: ['Each GPU and IB NIC pair belongs to one network plane. Cross-plane traffic must use another NIC and PCIe or NVLink for intra-node forwarding.', LG + 'arxiv-2505.09343.txt'],
  nvl72: ['a 72-GPU NVIDIA NVLink™ domain', LG + 'nvidia-gb200-nvl72.txt'],
  nvl72Bw: ['NVLink Bandwidth 130 TB/s', LG + 'nvidia-gb200-nvl72.txt'],
  gb300Bw: ['NVLink Bandwidth 130 TB/s', LG + 'nvidia-gb300-nvl72.txt'],
  gb300Net: ['providing 800 gigabits per second (Gb/s) of network connectivity for each GPU', LG + 'nvidia-gb300-nvl72.txt'],
};
export const say = (k) => Q[k][0];

const GV = `https://github.com/vllm-project/vllm/blob/${VERSION}/`;
export const SOURCES = {
  h100: { label: 'NVIDIA H100 page (spec table, SXM and PCIe columns)', url: 'https://www.nvidia.com/en-us/data-center/h100/' },
  nvlink: { label: 'NVIDIA NVLink and NVLink Switch page', url: 'https://www.nvidia.com/en-us/data-center/nvlink/' },
  hopper: { label: 'NVIDIA, NVIDIA Hopper Architecture In-Depth (developer blog)', url: 'https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/' },
  dgx: { label: 'NVIDIA DGX H100/H200 user guide: hardware overview', url: 'https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html' },
  connectx7: { label: 'NVIDIA ConnectX-7 specifications', url: 'https://docs.nvidia.com/networking/display/connectx7vpi/specifications' },
  megatron: { label: 'Shoeybi et al., Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism (arXiv 1909.08053)', url: 'https://arxiv.org/abs/1909.08053' },
  vllmScaling: { label: `vLLM ${VERSION} docs: parallelism and scaling`, url: GV + 'docs/serving/parallelism_scaling.md' },
  vllmAllReduce: { label: `vLLM ${VERSION}: custom all-reduce`, url: GV + 'vllm/distributed/device_communicators/custom_all_reduce.py' },
  vllmQwen2: { label: `vLLM ${VERSION}: a pipeline stage's hand-over (Qwen2 model file)`, url: GV + 'vllm/model_executor/models/qwen2.py' },
  amd: { label: 'AMD Instinct MI355X product page (specifications)', url: 'https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html' },
  llama3: { label: 'Llama Team, The Llama 3 Herd of Models (arXiv 2407.21783), training infrastructure; read 23 Dec 2026', url: 'https://arxiv.org/abs/2407.21783' },
  dsNet: { label: 'DeepSeek-AI, Insights into DeepSeek-V3: Scaling Challenges and Reflections on Hardware for AI Architectures (arXiv 2505.09343); read 23 Dec 2026', url: 'https://arxiv.org/abs/2505.09343' },
  gb200: { label: 'NVIDIA GB200 NVL72 page; read 23 Dec 2026', url: 'https://www.nvidia.com/en-us/data-center/gb200-nvl72/' },
  gb300: { label: 'NVIDIA GB300 NVL72 page; read 23 Dec 2026', url: 'https://www.nvidia.com/en-us/data-center/gb300-nvl72/' },
  qwen3Config: { label: 'Qwen3-8B config.json (hidden size, layers)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json' },
};

export const WORK = {
  lead: 'Use this when you plan a multi-GPU server and want to know which parallel split each wire can carry.',
  rows: [
    { want: 'Learn how your GPUs are wired.', do: 'Run `nvidia-smi topo -m` on the machine and read the matrix: NVLink entries mean a direct fast link, PCIe entries mean a slower path through the board.', check: 'Compare the matrix with the vendor datasheet for the exact model (SXM or PCIe card).' },
    { want: 'Compare two links fairly.', do: 'Put both in the same unit (gigabytes per second) and the same direction before you divide.', check: 'A vendor total for both directions is twice the one-direction figure; network ports quote gigabits.' },
    { want: 'Place tensor parallel.', do: 'Keep every tensor-parallel group inside one node on NVLink; use pipeline stages across nodes.', check: 'vLLM sets the tensor size to GPUs per node and the pipeline size to nodes.' },
    { want: 'Estimate the cost of a message.', do: 'Divide its bytes by the one-direction bandwidth for a floor, then measure on the real machine.', check: 'A real message also pays a start-up delay (lesson 4.4), so the floor is a lower bound.' },
  ],
};

export const DEEPER = [
  { title: 'NVIDIA Hopper architecture in depth', url: SOURCES.hopper.url, why: 'The vendor text for NVLink, NVSwitch and PCIe on the H100, with the totals used here.' },
  { title: 'DGX H100 user guide', url: SOURCES.dgx.url, why: 'What one eight-GPU box contains: the GPUs, the switch and the network cards.' },
  { title: 'vLLM parallelism and scaling', url: SOURCES.vllmScaling.url, why: 'How the engine maps tensor and pipeline parallel onto GPUs per node and nodes.' },
  { title: 'Megatron-LM (arXiv 1909.08053)', url: SOURCES.megatron.url, why: `The paper behind the tensor-parallel method that vLLM's docs say it implements.` },
];

export function quiz() {
  const s = story();
  const nv = s.weightTimes[1], pc = s.weightTimes[2], ib = s.weightTimes[3];
  return [
    { q: 'NVIDIA quotes NVLink at 900 GB/s and PCIe Gen 5 at 128 GB/s. How much faster is NVLink in one direction?',
      a: `Both are totals for two directions, so the ratio is the same either way: ${SPEC.nvlink} ÷ ${SPEC.pcie} = ${times(s.ratio.total, 2)}, in line with NVIDIA's "7x". Per direction it is ${RATE.nvlink} against ${RATE.pcie} GB/s.` },
    { q: 'An InfiniBand port is sold as 400 Gbit/s. How many gigabytes per second is that?',
      a: `${EXPR.ib}. Eight bits make a byte. Our reading is that the port speed is for one direction.` },
    { q: `How long to push Qwen3-8B's BF16 weights (${fmtGB(s.weights)}) from one GPU to another over each wire, one direction, bandwidth only?`,
      a: `NVLink ${fmtMs(nv.t)}, PCIe ${fmtMs(pc.t)}, InfiniBand ${fmtMs(ib.t)} (our arithmetic: ${FORMULA.time}). Reading the same bytes from the GPU's own memory takes ${fmtMs(s.wRead)}.` },
    { q: `Why does tensor parallel stay inside one node?`,
      a: `It sends a tensor at every layer. For a ${CHUNK}-token chunk (${fmtInt(s.pre.bytes)} bytes), ${s.layers} one-copy messages take ${fmtMs(s.pre.rows[0].steps)} over NVLink but ${fmtMs(s.pre.rows[2].steps)} over InfiniBand, against ${fmtMs(s.wRead)} to read the weights (our arithmetic, lower bound).` },
    { q: 'What does a pipeline stage send to the next stage?',
      a: `Once per stage boundary, the hidden state and the residual (vLLM's file names both), not a tensor at every layer. That is why pipeline stages suit the slower wire between nodes (our reading; lesson 4.7).` },
  ];
}
