// Lesson 4.4, "Latency or bandwidth?": the single source of truth for every fact and number.
// Facts: the saved files under sources/multigpu/ (sources/t4-latency-or-bandwidth/README.txt says where each came from).
// The model (a start-up cost per step plus bytes over bandwidth) is ours; the start-up cost and the tree's efficiency are our assumptions, not measurements.
// tests/check-t4-latency-or-bandwidth.mjs finds every quote below, word for word, in its saved file.
import { fmtInt } from '../chunking/math.js';
import { SIZE, factor } from '../t4-ring-allreduce/math.js';
import { RATE, SPEC, BATCH, CHUNK, HIDDEN, BF16_BYTES, EXPR as GE } from '../t4-gpu-links/math.js';

export { fmtInt, SIZE, factor };
export const CHECKED = '1 Dec 2026';

// ---- our setup: Qwen3-8B's gradient, now on four DGX-style nodes of eight GPUs --------------------------------------------------
export const G = 8, NODES = 4, N = G * NODES;        // GPUs per node, nodes, GPUs in all (our pick for the example)
export const B_IN = RATE.nvlink, B_OUT = RATE.ib;    // GB/s, one direction: NVLink inside a node, one InfiniBand card per GPU between nodes (lesson 4.1)
export const ALPHA_US = 10;                          // microseconds to start one step: our round number for teaching, NOT a hardware figure
export const E_TREE = 0.8;                           // our assumption: the tree reaches this share of the ring's bandwidth
export const E_LIST = [1, E_TREE, 0.5];              // shares we compare in the crossover table (ours)
const A = ALPHA_US * 1e-6, BI = B_IN * 1e9, BO = B_OUT * 1e9;
export const MSG = {                                  // sizes in bytes, borrowed from lesson 4.1 (activations) and 4.2 (gradient)
  small: BATCH * HIDDEN * BF16_BYTES,                 // a decode batch of hidden states
  mid: CHUNK * HIDDEN * BF16_BYTES,                   // a prefill chunk of hidden states
  big: SIZE,                                          // the BF16 gradient
};
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell
export const DEMO = { seed: 7, count: 1000, lo: 10, span: 21 };   // 1000 sizes, 2^10 to 2^30 bytes

// ---- the model: time = steps x alpha + (bytes per GPU) / bandwidth -----------------------------------------------------------
// Each algorithm is {steps, per} with per = seconds per byte of the tensor, so time(S) = steps*A + per*S.
export const treeSteps = (n) => 2 * Math.log2(n);                 // up the tree and down it (our reading); n a power of two
export const ring = (n, bw) => ({ steps: 2 * (n - 1), per: factor(n) / bw });
export const tree = (n, bw, e) => ({ steps: treeSteps(n), per: factor(n) / (e * bw) });
export const twoLevel = (g, m) => ({
  steps: (g - 1) + 2 * (m - 1) + (g - 1),
  per: (g - 1) / g / BI + (2 * (m - 1) / m) / g / BO + (g - 1) / g / BI,   // reduce-scatter in node, all-reduce of one shard between nodes, all-gather in node
});
export const time = (a, bytes) => a.steps * A + a.per * bytes;
export const latPart = (a) => a.steps * A;
export const bwPart = (a, bytes) => a.per * bytes;
export const cross = (a, b) => ((a.steps - b.steps) * A) / (b.per - a.per);   // size where a and b take the same time (a has more steps, b more bytes)
export const half = (a) => (a.steps * A) / a.per;                              // size where the start-up part equals the bytes part

// A switch that adds: each GPU sends its tensor up once and gets the sum back once, so 1 x tensor each way (our reading of NVLink SHARP).
export const SWITCH_FACTOR = 1;
// A plain single tree: the whole tensor crosses each level, one level after another, up and then down.
export const plainTree = (n, bw) => ({ steps: treeSteps(n), per: treeSteps(n) / bw });
// Borrowed measurements, inside one H100 node (AWS P5), NCCL tests, by Hugging Face (Smol Training Playbook). GB/s.
export const SMOL = { allReduce: 480, allToAll: 340, speedup: 1.3 };
// Latency per hop of NCCL's three protocols, Table I of arXiv 2507.04786 (approximate; the table names no machine). Not used in our model.
export const HOP = [{ name: 'Simple', us: 6 }, { name: 'LL', us: 1 }, { name: 'LL128', us: 2 }];
export const PROBE = 8;                                                        // bytes: the tiny size used to read the start-up cost

const ALGOS = (e = E_TREE) => ({ ring: ring(N, BO), tree: tree(N, BO, e), two: twoLevel(G, NODES) });
const sizesAll = () => { let x = DEMO.seed; return Array.from({ length: DEMO.count }, () => { x = (x * RNG.mul) % RNG.mod; return 2 ** (DEMO.lo + (x % DEMO.span)); }); };

export function story() {
  const one = { ring: ring(G, BI), tree: tree(G, BI, E_TREE) };        // one node, NVLink only
  const al = ALGOS();
  const at = (a, bytes) => ({ lat: latPart(a), bw: bwPart(a, bytes), t: time(a, bytes) });
  const rowsOne = Object.values(MSG).map((b) => ({ bytes: b, ring: at(one.ring, b), ratio: latPart(one.ring) / bwPart(one.ring, b) })).map((r) => ({ ...r, which: r.ratio > 1 ? 'steps' : 'bytes', dom: Math.max(r.ratio, 1 / r.ratio) }));
  const rowsAll = Object.values(MSG).map((b) => {
    const t = { ring: time(al.ring, b), tree: time(al.tree, b), two: time(al.two, b) };
    const best = Object.keys(t).reduce((u, v) => (t[v] < t[u] ? v : u));
    return { bytes: b, ...t, best };
  });
  const sizes = sizesAll();
  const wins = { ring: 0, tree: 0, two: 0 }, total = { ring: 0, tree: 0, two: 0, best: 0 };
  for (const b of sizes) {
    const t = { ring: time(al.ring, b), tree: time(al.tree, b), two: time(al.two, b) };
    let w = 'ring'; if (t.tree < t[w]) w = 'tree'; if (t.two < t[w]) w = 'two';
    wins[w]++; total.ring += t.ring; total.tree += t.tree; total.two += t.two; total.best += t[w];
  }
  return {
    n: N, g: G, nodes: NODES, one, al,
    oneNode: { steps: one.ring.steps, half: half(one.ring), lat: latPart(one.ring), rows: rowsOne, treeSteps: one.tree.steps, crossTree: cross(one.ring, one.tree) },
    ringSteps: al.ring.steps, treeSteps: al.tree.steps, twoSteps: al.two.steps,
    steps: [G, N, 1024].map((n) => ({ n, ring: 2 * (n - 1), tree: treeSteps(n), ringT: 2 * (n - 1) * A, treeT: treeSteps(n) * A })),
    perByteRing: al.ring.per * 1e12, perByteTwo: al.two.per * 1e12, bwShare: al.two.per / al.ring.per,
    rowsAll,
    cross: E_LIST.map((e) => ({ e, size: e >= 1 ? null : cross(ring(N, BO), tree(N, BO, e)) })),
    treeVsTwo: cross(al.tree, al.two),
    ringNeverWins: al.two.steps < al.ring.steps && al.two.per < al.ring.per,
    gradient: { bytes: SIZE, ring: time(al.ring, SIZE), tree: time(al.tree, SIZE), two: time(al.two, SIZE) },
    demo: { ...DEMO, wins, total, sizes: sizes.length, minSize: Math.min(...sizes), maxSize: Math.max(...sizes) },
    // several rings side by side, one per network card of the node: the same bytes and steps, the cards' bandwidths added
    rings: { cards: SPEC.nics, links: SPEC.nvlinkLinks, gbs: SPEC.nics * B_OUT, big: time(ring(N, SPEC.nics * BO), SIZE), inNode: bwPart(ring(N, BI), SIZE), onCards: bwPart(ring(N, SPEC.nics * BO), SIZE) },
    // the switch adds, one node, bytes part only
    sw: {
      ringF: factor(G), ringBytes: factor(G) * SIZE, bytes: SWITCH_FACTOR * SIZE, less: factor(G) / SWITCH_FACTOR,
      tRing: (factor(G) * SIZE) / BI, t: (SWITCH_FACTOR * SIZE) / BI, two: factor(2),
      real: SMOL.allReduce / factor(G), ringMost: B_IN / factor(G),
    },
    plain: { levels: treeSteps(G), level: SIZE / BI, t: time(plainTree(G, BI), SIZE), ring: time(one.ring, SIZE) },
    probeBytes: bwPart(one.ring, PROBE),
    factorN: factor(N), stepGap: al.ring.steps - al.tree.steps, saveVsTwo: 1 - total.best / total.two,
  };
}

// ---- formatting ------------------------------------------------------------------------------------------------------------
export const fmtGB = (b) => `${(b / 1e9).toFixed(2)} GB`;
export const fmtMB = (b) => `${(b / 1e6).toFixed(2)} MB`;
export const fmtBytes = (b) => (b >= 1e9 ? fmtGB(b) : b >= 1e6 ? fmtMB(b) : `${fmtInt(b)} bytes`);
export const fmtT = (s) => (s < 1e-3 ? `${(s * 1e6).toFixed(1)} µs` : s < 1 ? `${(s * 1e3).toFixed(2)} ms` : `${s.toFixed(2)} s`);
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const f3 = (x) => x.toFixed(3);
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const FORMULA = {
  time: 'time = steps × start-up + bytes ÷ bandwidth',
  ring: 'ring steps = 2 × (N − 1)',
  tree: 'tree steps = 2 × log2 N',
  half: 'size where the two parts are equal = steps × start-up × bandwidth ÷ factor',
  plain: 'time = 2 × log2 N × (tensor ÷ bandwidth + start-up)',
  switch: '1 × the tensor',
  ringShare: '2 × (N − 1) ÷ N',
  two: 'two-level steps = (g − 1) + 2 × (m − 1) + (g − 1)',
};
export const EXPR = {
  nvEach: GE.nvEach, ib: GE.ib,
  ringSteps: `2 × ${N - 1} = ${2 * (N - 1)}`,
  oneRing: `2 × ${G - 1} = ${2 * (G - 1)}`,
  treeSteps: `2 × log2 ${N} = ${treeSteps(N)}`,
  twoSteps: `${G - 1} + 2 × ${NODES - 1} + ${G - 1} = ${(G - 1) + 2 * (NODES - 1) + (G - 1)}`,
  nodes: `${NODES} nodes × ${G} GPUs = ${N} GPUs`,
  cards: `${SPEC.nics} × ${B_OUT} = ${SPEC.nics * B_OUT} GB/s`,
  busUndo: `${SMOL.allReduce} ÷ ${factor(G)} = ${(SMOL.allReduce / factor(G)).toFixed(0)} GB/s`,
  busRing: `${B_IN} ÷ ${factor(G)} = ${(B_IN / factor(G)).toFixed(0)} GB/s`,
  small: `${BATCH} tokens × ${HIDDEN} values × ${BF16_BYTES} bytes = ${fmtInt(MSG.small)} bytes`,
  mid: `${CHUNK} tokens × ${HIDDEN} values × ${BF16_BYTES} bytes = ${fmtInt(MSG.mid)} bytes`,
};
export const CMD = { algo: 'NCCL_ALGO', tests: 'all_reduce_perf', thr: 'NCCL_TREE_THRESHOLD', nvls: 'NCCL_NVLS_ENABLE', probe: `NCCL_ALGO=Ring ./build/all_reduce_perf -b ${PROBE} -e ${PROBE} -g ${G}` };

// ---- quotes: [text, file under sources/] ----
const MG = 'multigpu/', BL = MG + 'nvidia-blog-nccl-2-4-trees.txt', NT = MG + 'nccl-tests-PERFORMANCE.md', EV = MG + 'nccl-docs-env.txt', HP = MG + 'nvidia-hopper-arch-blog.txt', NP = MG + 'arxiv-2507.04786.txt', SM = 't7-ablation-design/smol-training-playbook.txt', RM = 't4-latency-or-bandwidth/nccl-tests-README.md';
export const Q = {
  smallTime: ['Time is useful with small sizes, to measure the constant overhead (or latency) associated with operations.', NT],
  linear: ['it is roughly equal to overhead + size / bw', NT],
  bestTime: ['t = (S/B) * (2*(n-1)/n)', NT],
  ringLatency: ['The downside of rings is that latency scales linearly with the number of GPUs, preventing scaling above hundreds of GPUs.', BL],
  trees: ['NCCL 2.4 now adds double binary trees, which offer full bandwidth and a logarithmic latency even lower than 2D ring latency.', BL],
  half: ['If we use each of the two trees to process half of the data, each rank will at most receive half of the data twice and send half of the data twice, which is as optimal as rings in terms of data sent/received.', BL],
  summit: ['We tested NCCL 2.4 on various large machines, including the Summit [7] supercomputer, up to 24,576 GPUs.', BL],
  x180: ['The difference from ring increases with the scale, with up to 180x improvement at 24k GPUs.', BL],
  degrade: ['At scale, bandwidth degrades a bit when we cross L3 switches in the InfiniBand fabric', BL],
  switchBack: ['However, NCCL automatically switches back to rings when that pattern results in greater bandwidth.', BL],
  hier: ['The hierarchical ring is a 2D ring (intra-node/inter-node being the 2 dimensions) which performs a reduce-scatter operation inside the node, then multiple all-reduce operations between nodes, then an all-gather operation inside the node again.', BL],
  hierConst: ['While the hierarchical rings perform better than non-hierarchical rings, their advantage at scale remains constant. The tree algorithm, on the other hand, offers an increasing advantage as we scale.', BL],
  treeThr: ['(since 2.4, removed in 2.5) The NCCL_TREE_THRESHOLD variable sets the size limit under which NCCL uses tree algorithms instead of rings.', EV],
  algoDefault: ['The default is unset, which causes NCCL to automatically choose the available algorithms based on the node topology and architecture.', EV],
  nvlink: ['NVIDIA NVLink™: 900GB/s', MG + 'nvidia-h100-page.txt'],
  nics: ['4 x OSFP ports for 8 x NVIDIA® ConnectX®-7 Single Port InfiniBand Cards Each card provides the following speeds: InfiniBand (default): Up to 400Gbps', MG + 'nvidia-dgx-h100-user-guide-intro.txt'],
  eight: ['The DGX H100/H200 systems are built on eight NVIDIA H100 Tensor Core GPUs', MG + 'nvidia-dgx-h100-user-guide-intro.txt'],
  runG: ['Run on single node with 8 GPUs (`-g 8`), scanning from 8 Bytes to 128MiB (Mebibytes), doubling between each test (`-f 2`) :', RM],
  runCmd: ['./build/all_reduce_perf -b 8 -e 128M -f 2 -g 8', RM],
  channels: ['the library partitions the input buffer so that channels operate on disjoint chunks in parallel', NP],
  nics2: ['each channel can independently exit the node through a different NIC', NP],
  hop: ['Latency Per-hop \\sim 6\\mu s \\sim 1\\mu s \\sim 2\\mu s', NP],
  pieces: ['overlapping new chunks with ongoing operations for maximum throughput', NP],
  collnet: ['allowing reductions or other partial collective computations to be offloaded to network switches', NP],
  links: ['H100 includes 18 fourth-generation NVLink links to provide 900 GB/sec total bandwidth.', HP],
  sharp: ['The new third-generation NVSwitch also provides hardware acceleration of collective operations with multicast and NVIDIA SHARP in-network reductions.', HP],
  sharpSmall: ['significantly reducing latency for small block size collectives', HP],
  nvls: ['NVLS and NVLSTree enable NVLink SHARP offload.', EV],
  nvlsOn: ['The default value is 2.', EV],
  nvlsDefault: ['Enable NVLink SHARP. NCCL initialization will not fail if NVLink SHARP is not supported on a given system', EV],
  p2p: ['as long as they use point-to-point operations (send/receive)', NT],
  smol480: ['We’re achieving 480 GB/s, which exceeds the theoretical unidirectional bandwidth of 450 GB/s for NVLink 4.0.', SM],
  smolWhy: ['This provides an approximately 1.3× speedup for all-reduce operations on a single node with H100 GPUs!', SM],
  smolBus: ['achieving 480 GB/s of bus bandwidth', SM],
  smolA2a: ['We achieve 340 GB/s for all-to-all operations', SM],
  smolA2aWhy: ['all-to-all operations don’t benefit from NVLS hardware acceleration', SM],
  smolP5: ['our AWS P5 instance', SM],
  total: ['"total_size": 16381470720', 'Qwen_Qwen3-8B-safetensors-index.json'],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  ncclTrees: { label: 'NVIDIA blog: Massively scale your deep learning training with NCCL 2.4 (4 Feb 2019)', url: 'https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/' },
  ncclTests: { label: 'NVIDIA nccl-tests: how to read the reported performance (PERFORMANCE.md, master on 26 Nov 2026)', url: 'https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md' },
  ncclEnv: { label: 'NVIDIA NCCL user guide: environment variables', url: 'https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html' },
  ncclReadme: { label: 'NVIDIA nccl-tests: README (master on 23 Dec 2026), how to run all_reduce_perf', url: 'https://github.com/NVIDIA/nccl-tests/blob/master/README.md' },
  ncclPaper: { label: 'Demystifying NCCL (arXiv 2507.04786): channels, algorithms and how data is cut into chunks', url: 'https://arxiv.org/abs/2507.04786' },
  hopper: { label: 'NVIDIA blog: NVIDIA Hopper architecture in-depth (NVLink links, NVSwitch, SHARP)', url: 'https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/' },
  smol: { label: 'Hugging Face, The Smol Training Playbook: all-reduce and all-to-all measured in one H100 node', url: 'https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook' },
  h100: { label: 'NVIDIA H100 Tensor Core GPU page', url: 'https://www.nvidia.com/en-us/data-center/h100/' },
  dgx: { label: 'NVIDIA DGX H100/H200 user guide: introduction', url: 'https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html' },
  qwen3Index: { label: 'Qwen3-8B model.safetensors.index.json (total_size)', url: 'https://huggingface.co/Qwen/Qwen3-8B/blob/main/model.safetensors.index.json' },
};

export const WORK = {
  lead: 'Use this when a collective feels slow and you want to know whether the bytes or the number of steps is the cause.',
  rows: [
    { want: 'Tell which kind of slow you have.', do: 'Run the NCCL all-reduce test over a range of sizes. Small sizes show the constant start-up cost; large sizes show the bandwidth.', check: 'NCCL\'s notes say time at small sizes measures the overhead, and at large sizes it grows in line with the size.' },
    { want: 'Find your own crossover.', do: 'Read the time at a tiny size as the start-up part and the slope at large sizes as the bytes part, then divide one by the other.', check: 'Below that size, fewer steps help; above it, fewer bytes help.' },
    { want: 'Compare ring and tree on your machine.', do: 'Set the NCCL_ALGO variable to Ring in one run and Tree in another and compare the same sizes.', check: 'The default is unset, so NCCL picks by itself; only pin an algorithm after a measurement.' },
    { want: 'Use the node layout.', do: 'On several nodes, let the fast links inside a node do the first and last phase and send only one shard between nodes.', check: 'Count the bytes on the slow link: it should be a small share of the tensor.' },
  ],
};

export const DEEPER = [
  { title: 'NCCL trees blog', url: SOURCES.ncclTrees.url, why: 'The double binary tree, the hierarchical ring and the measured results on a very large machine.' },
  { title: 'nccl-tests performance notes', url: SOURCES.ncclTests.url, why: 'What the time and bandwidth columns of the benchmark mean, and why small sizes measure latency.' },
  { title: 'NCCL environment variables', url: SOURCES.ncclEnv.url, why: 'How to choose or exclude an algorithm in a test run.' },
];

export function quiz() {
  const s = story(), o = s.oneNode, r = s.rowsAll;
  return [
    { q: 'What are the two parts of a collective\'s time in our model?',
      a: `${FORMULA.time}. The first part counts steps, the second counts bytes. NCCL's notes say the same shape: "${say('linear')}".` },
    { q: `Ring all-reduce on ${G} GPUs of one node has ${EXPR.oneRing} steps. At what size do the start-up part and the bytes part take equal time?`,
      a: `${FORMULA.half}: ${fmtMB(o.half)} with our start-up of ${ALPHA_US} µs and ${B_IN} GB/s (our arithmetic). Below that the ring is held back by steps, above it by bytes.` },
    { q: `Why does a tree beat a ring on a small tensor over ${N} GPUs?`,
      a: `Fewer steps: ${s.treeSteps} for the tree against ${s.ringSteps} for the ring. At ${fmtBytes(MSG.small)} the ring takes ${fmtT(r[0].ring)} and the tree ${fmtT(r[0].tree)} (our model).` },
    { q: 'Why is the ring still used at all?',
      a: `The tree may not reach the ring's bandwidth. NVIDIA: "${say('switchBack')}" In our model, with the tree at ${E_TREE} of the ring's bandwidth, the ring would win above ${fmtMB(s.cross[1].size)}, but the two-level scheme is better still at our node sizes.` },
    { q: 'What does a two-level all-reduce send over the slow link between nodes?',
      a: `Only one shard: it first reduce-scatters inside each node, so each GPU holds a shard, the tensor split ${G} ways, and then all-reduces that shard across nodes. In our model its bytes part is ${f3(s.bwShare)} of the flat ring's (our arithmetic).` },
    { q: 'A plain single tree also has few steps. Why does NCCL use two trees and cut the data in pieces?',
      a: `In a plain tree the whole tensor crosses one level after another, up and then down: ${FORMULA.plain}. For our gradient on ${G} GPUs at ${B_IN} GB/s that is ${s.plain.levels} crossings of ${fmtT(s.plain.level)}, ${fmtT(s.plain.t)} in all, against ${fmtT(s.plain.ring)} for the ring (our arithmetic). Pieces let the levels work at the same time: NCCL cuts the data into chunks, "${say('pieces')}". Two trees share out the work: each carries half the data, and a GPU in the middle of one tree is at the edge of the other. NVIDIA calls the result "as optimal as rings in terms of data sent/received".` },
  ];
}
