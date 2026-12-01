// Lesson 8.21, "RL infrastructure": the single source of truth for every fact and number.
// Facts: the saved files under sources/t8-rl-infrastructure/ (README.txt says how each was saved), plus files named there from earlier lessons.
// tests/check-t8-rl-infrastructure.mjs finds every quote below, word for word, in its saved file.
// The example is the course story: Qwen3-8B as the policy, one H100 for the engine, the floor model of lesson 5.12.
// The batch of rollouts is a toy: seeded lengths we made up, not measured on any model. All times are FLOORS by our model.
import { MODELS, GPUS, KV_DTYPES, bytesPerToken, stepFloor, layerParams, denseFlops, fmtInt } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
export const VLLM_VERSION = 'v0.34.0', TRL_VERSION = 'v1.19.0';
export const M = MODELS['qwen3-8b'], G = GPUS['h100-sxm'];
export const RNG = { mul: 48271, mod: 2147483647 };            // Park-Miller, the same in the Python cell

// ---- the toy batch of rollouts ----------------------------------------------------------------------------------------------------
// Each iteration: `prompts` prompts, `group` replies each (lesson 8.19). Reply lengths come from five made-up buckets [low, high, percent].
export const TOY = {
  prompts: 16, group: 8, promptTokens: 300, seed: 5, iters: 8, maxLen: 4096,
  buckets: [[64, 256, 40], [256, 768, 30], [768, 1536, 18], [1536, 3072, 8], [3072, 4097, 4]],
};
export const N = TOY.prompts * TOY.group;
export const NVLINK_TOTAL_GBS = 900;           // NVIDIA's H100 page
export const NVLINK_ONE_WAY_GBS = NVLINK_TOTAL_GBS / 2;          // NVLink 900 GB/s per GPU (NVIDIA), halved by us to one direction
export const NETWORK_GBPS = 400;                // one ConnectX-7 card per GPU, up to 400 Gb/s (DGX H100 user guide)
export const SLEEP = { engineShare: 0.3 };      // TRL default vllm_gpu_memory_utilization in colocate mode (GRPOConfig, v1.19.0)
export const TRL = { maxStaleness: 4, weightSyncSteps: 1, maxConcurrentRollouts: 512 };   // AsyncGRPOConfig defaults, v1.19.0
export const TRAIN_FACTOR = 6;                  // matrix FLOPs per parameter per token for forward plus backward (lesson 3.9)
export const SETUP = { async1: 'Online DPO on Llama 3.1 8B, an instruction-following task, on H100 GPUs', async2: 'Rho 1B on GSM8k', pipe: 'long-form reasoning on H100 GPUs' };
export const PAPERS = { asyncChatPct: 40, asyncMathPct: 70, asyncMathBodyPct: 68, pipelineX: 2 };               // as the abstracts state them

const perTok = () => bytesPerToken(M, KV_DTYPES.bf16.bytes);
const bw = () => parseFloat(G.bandwidthTBs) * 1e12;

function makeRng(seed) { let x = seed; return () => { x = (x * RNG.mul) % RNG.mod; return x; }; }
function drawBatch(nxt) {
  const lens = [];
  for (let i = 0; i < N; i++) {
    const pick = nxt() % 100;
    let acc = 0, b = TOY.buckets[TOY.buckets.length - 1];
    for (const bk of TOY.buckets) { acc += bk[2]; if (pick < acc) { b = bk; break; } }
    lens.push(b[0] + (nxt() % (b[1] - b[0])));
  }
  return lens;
}
export function batches() { const nxt = makeRng(TOY.seed); return Array.from({ length: TOY.iters }, () => drawBatch(nxt)); }

// ---- floors ----------------------------------------------------------------------------------------------------------------------
// All replies start together and nothing refills the slots: step t has `active` replies still writing, each reading P + t tokens of KV.
export function genFloor(lens) {
  const P = TOY.promptTokens, n = lens.length, max = Math.max(...lens), cnt = new Array(max + 1).fill(0);
  for (const l of lens) cnt[l]++;
  let active = n, total = 0, peak = 0, peakAt = 0;
  const cum = [];
  for (let t = 0; t < max; t++) {
    active -= cnt[t];
    const kvRead = active * (P + t) * perTok();
    total += stepFloor({ tokens: active, kvReadBytes: kvRead, kvWriteBytes: active * perTok() }, M, G).s;
    cum.push(total);
    if (active * (P + t) > peak) { peak = active * (P + t); peakAt = t; }
  }
  const sum = lens.reduce((a, b) => a + b, 0);
  return { s: total, steps: max, tokens: sum, idle: 1 - sum / (n * max), peakKvTokens: peak, peakAt, cum };
}
// Slots refilled at once (the next prompts are waiting): the engine stays at n replies in flight, so time = tokens / n steps of the full-batch step.
export function refillFloor(lens) {
  const P = TOY.promptTokens, n = lens.length, sum = lens.reduce((a, b) => a + b, 0), meanLen = sum / n;
  const step = stepFloor({ tokens: n, kvReadBytes: n * (P + meanLen / 2) * perTok(), kvWriteBytes: n * perTok() }, M, G).s;
  return { s: (sum / n) * step, step };
}
// One training pass over every token of the batch (prompt and reply): 6 matrix FLOPs per parameter per token (lesson 3.9), at the H100's dense peak.
export const trainFloor = (lens) => (TRAIN_FACTOR * layerParams(M) * lens.reduce((a, l) => a + TOY.promptTokens + l, 0)) / denseFlops();
export const syncFloor = (gbs) => M.weightBytes / (gbs * 1e9);

// ---- the loop, in time ------------------------------------------------------------------------------------------------------------
// Two lanes: the engine (generates batch j) and the trainer (trains batch j, then sends the weights).
// S = how many weight versions old the weights of a batch may be: batch j may start once version j - S has landed (S = 0: fully on-policy).
// A weight send pauses the engine for `sync` seconds if it is generating at that moment ("keep" mode of the pause: its replies continue after).
export function pipeline(genT, trainT, S, sync) {
  const K = genT.length, avail = [0], trainEnd = [], starts = [], ends = [], lag = [], barriers = [];
  let genFree = 0, trainFree = 0, genBusy = 0, trainBusy = 0;
  for (let j = 0; j < K; j++) {
    const need = Math.max(0, j - S), start = Math.max(genFree, avail[need]);
    let used = 0;
    for (let v = 0; v <= j; v++) if (avail[v] <= start) used = v;
    let end = start + genT[j];
    const hit = [];
    for (let again = true; again;) {
      again = false;
      for (let i = 0; i < j; i++) if (!hit.includes(i) && trainEnd[i] > start && trainEnd[i] < end) { end += sync; hit.push(i); again = true; }
    }
    barriers.push(hit.map((i) => trainEnd[i]).sort((a, b) => a - b));
    starts.push(start); ends.push(end); genFree = end; genBusy += genT[j];
    const ts = Math.max(end, trainFree), te = ts + trainT[j];
    trainEnd.push(te); avail.push(te + sync); trainFree = te + sync; trainBusy += trainT[j];
    lag.push(j - used);
  }
  const wall = trainEnd[K - 1];
  return { wall, genBusy, trainBusy, lag, meanLag: lag.reduce((a, b) => a + b, 0) / K, maxLag: Math.max(...lag), starts, ends, barriers, trainEnd };
}
// Which weight version wrote which token of the longest reply of one batch (the engine keeps the reply across a send).
export function spans(cum, start, barriers, sync) {
  const out = [];
  let from = 0, shift = 0;
  for (const b of barriers) {
    let t = from;
    while (t < cum.length && start + cum[t] + shift < b) t++;
    out.push([from, t]); from = t; shift += sync;
  }
  out.push([from, cum.length]);
  return out;
}

export function story() {
  const B = batches(), gens = B.map(genFloor), refills = B.map(refillFloor), trains = B.map(trainFloor);
  const syncNv = syncFloor(NVLINK_ONE_WAY_GBS), syncNet = syncFloor(NETWORK_GBPS / 8);
  const gT = gens.map((g) => g.s), rT = refills.map((r) => r.s);
  const lane = (label, lanes, r) => ({ label, lanes, wall: r.wall, gpuS: lanes * r.wall, genShare: r.genBusy / r.wall, trainShare: r.trainBusy / r.wall, meanLag: r.meanLag, maxLag: r.maxLag });
  const A = pipeline(gT, trains, 0, 0), Bs = pipeline(gT, trains, 0, syncNv), C = pipeline(gT, trains, 1, syncNv);
  const E1 = pipeline(rT, trains, 1, syncNv);
  const E4cap = pipeline(rT, trains, TRL.maxStaleness, syncNv);
  const rows = [
    lane('colocated, in turn', 1, A), lane('two lanes, in turn', 2, Bs), lane('two lanes, one old', 2, C),
    lane('refill, one old', 2, E1), lane(`refill, up to ${TRL.maxStaleness} old`, 2, E4cap),
  ];
  // the longest reply of one batch under the "two lanes, one old" run
  const JB = 3, longest = Math.max(...B[JB]);
  const sp = spans(gens[JB].cum, C.starts[JB], C.barriers[JB], syncNv);
  const bytes = M.weightBytes, engineBytes = SLEEP.engineShare * G.bytes, kvRoom = engineBytes - bytes;
  const g0 = gens[0], r0 = refills[0];
  return {
    perTok: perTok(), bytes, bwTBs: parseFloat(G.bandwidthTBs), denseTF: denseFlops() / 1e12, params: layerParams(M),
    N, prompts: TOY.prompts, group: TOY.group, nvTotal: NVLINK_TOTAL_GBS, P: TOY.promptTokens, iters: TOY.iters, S4: TRL.maxStaleness,
    lens0: { mean: g0.tokens / N, max: Math.max(...B[0]), min: Math.min(...B[0]), tokens: g0.tokens },
    gen0: g0, refill0: r0, train0: trains[0], full0: stepFloor({ tokens: N, kvReadBytes: N * (TOY.promptTokens + 1) * perTok(), kvWriteBytes: N * perTok() }, M, G).s,
    tokPerS0: g0.tokens / g0.s, tokPerSRefill0: g0.tokens / r0.s,
    genOverTrain0: g0.s / trains[0], refillOverTrain0: r0.s / trains[0],
    syncNv, syncNet, syncOverGen: syncNv / g0.s, netOverGen: syncNet / g0.s,
    genAll: gT.reduce((a, b) => a + b, 0), trainAll: trains.reduce((a, b) => a + b, 0),
    rows, A, Bs, C, E1, E4cap,
    spans: { batch: JB, longest, list: sp, barriers: C.barriers[JB].length, start: C.starts[JB] },
    mem: {
      two: 2 * bytes, engineBytes, kvRoom, kvTokens: Math.floor(kvRoom / perTok()), peakKv: g0.peakKvTokens, peakAt: g0.peakAt,
      level1: bytes, share: SLEEP.engineShare, gpuBytes: G.bytes,
    },
    papers: PAPERS, trl: TRL, six: TRAIN_FACTOR,
  };
}

// The lines the Python cell prints (the test compares them).
export function demoLines() {
  const s = story(), L = [], f1 = (x) => x.toFixed(1), f2 = (x) => x.toFixed(2), f3 = (x) => x.toFixed(3);
  L.push(`engine: Qwen3-8B, ${fmtInt(s.bytes)} bytes of BF16 weights, ${fmtInt(s.perTok)} bytes of KV per token, one H100 SXM at ${s.bwTBs} TB/s and ${f1(s.denseTF)} TFLOPS dense`);
  L.push(`batch 0: ${s.N} rollouts (${TOY.prompts} prompts x ${TOY.group}), prompt ${s.P} tokens, replies ${s.lens0.min} to ${s.lens0.max} tokens, mean ${f1(s.lens0.mean)}, ${fmtInt(s.lens0.tokens)} reply tokens`);
  L.push(`generate, all start together: ${fmtInt(s.gen0.steps)} steps, ${f2(s.gen0.s)} s floor, ${f1(s.tokPerS0)} tokens/s, ${f1(s.gen0.idle * 100)}% of reply slots idle`);
  L.push(`generate, slots refilled at once: ${f2(s.refill0.s)} s floor, ${f1(s.tokPerSRefill0)} tokens/s, full-batch step ${f3(s.refill0.step * 1000)} ms`);
  L.push(`train one pass over the batch: ${f2(s.train0)} s floor (6 FLOPs per parameter per token)`);
  L.push(`send ${fmtInt(s.bytes)} bytes: ${f3(s.syncNv)} s at ${NVLINK_ONE_WAY_GBS} GB/s, ${f3(s.syncNet)} s at ${NETWORK_GBPS} Gb/s`);
  L.push(`generate over train: ${f2(s.genOverTrain0)}x without refill, ${f2(s.refillOverTrain0)}x with refill`);
  L.push(`${s.iters} iterations:`);
  s.rows.forEach((r) => L.push(`  ${r.label}: ${r.lanes} lane(s), wall ${f1(r.wall)} s, ${f1(r.gpuS)} GPU-seconds, engine busy ${f1(r.genShare * 100)}%, trainer busy ${f1(r.trainShare * 100)}%, mean lag ${f3(r.meanLag)}, max lag ${r.maxLag}`));
  L.push(`longest reply of batch ${s.spans.batch} (${s.spans.longest} tokens), two lanes one old: ${s.spans.list.map(([a, b]) => `[${a},${b})`).join(' ')}`);
  L.push(`colocated memory, weights only: ${fmtInt(s.mem.two)} bytes for two copies; engine share ${f1(s.mem.share * 100)}% of ${fmtInt(s.mem.gpuBytes)} bytes = ${fmtInt(s.mem.engineBytes)} bytes; room for KV ${fmtInt(s.mem.kvRoom)} bytes = ${fmtInt(s.mem.kvTokens)} tokens`);
  L.push(`batch 0 needs up to ${fmtInt(s.mem.peakKv)} tokens of KV at step ${s.mem.peakAt} if all ${s.N} replies run together`);
  return L;
}

// ---- formatting ---------------------------------------------------------------------------------------------------------------------
export const f1 = (x) => x.toFixed(1), f2 = (x) => x.toFixed(2), f3 = (x) => x.toFixed(3);
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const secs = (x, d = 1) => `${x.toFixed(d)} s`;
export const ms = (x, d = 1) => `${(x * 1000).toFixed(d)} ms`;
export const gb = (b, d = 1) => `${(b / 1e9).toFixed(d)} GB`;
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const FORMULA = {
  sync: 'time to send = bytes of weights ÷ speed of the link',
  train: 'train time = 6 × parameters × tokens ÷ peak FLOPS',
  refill: 'refilled generation time = reply tokens ÷ replies in flight × one full-batch step',
  lag: 'lag = the batch number − the weight version that wrote it',
};
export const CMD = {
  server: 'GRPOConfig(use_vllm=True, vllm_mode="server")',
  colocate: 'GRPOConfig(use_vllm=True, vllm_mode="colocate")',
  sleep: 'GRPOConfig(vllm_enable_sleep_mode=True)',
  pause: 'pause_generation(mode="keep", clear_cache=True)',
  resume: 'resume_generation()',
  stale: 'AsyncGRPOConfig(max_staleness=...)',
  syncSteps: 'AsyncGRPOConfig(weight_sync_steps=...)',
  dev: 'VLLM_SERVER_DEV_MODE=1',
  wt: `--weight-transfer-config '{"backend": "nccl"}'`,
  lp: '--logprobs-mode processed_logprobs',
};
const _s = story();
export const EXPR = {
  sync: `${fmtInt(M.weightBytes)} bytes ÷ ${NVLINK_ONE_WAY_GBS} GB/s = ${f3(_s.syncNv)} s`,
  net: `${fmtInt(M.weightBytes)} bytes ÷ ${NETWORK_GBPS / 8} GB/s = ${f3(_s.syncNet)} s`,
  idle: `1 − ${fmtInt(_s.lens0.tokens)} ÷ (${_s.N} × ${fmtInt(_s.gen0.steps)}) = ${pct(_s.gen0.idle, 1)}`,
  engine: `${f1(SLEEP.engineShare * 100)}% × ${fmtInt(G.bytes)} bytes = ${fmtInt(_s.mem.engineBytes)} bytes`,
};

// ---- quotes: [text, file under sources/] ----
const D = 't8-rl-infrastructure/', TV = D + 'trl-v1.19.0-docs-source-', TC = D + 'trl-v1.19.0-trl-trainer-', VV = D + 'vllm-v0.34.0-docs-';
const AR = D + 'arxiv-2410.18252.txt', PL = D + 'arxiv-2509.19128.txt';
export const Q = {
  bottleneck: ["Online methods generate completions during training, and generating them with the model's own `generate` is the bottleneck.", TV + 'vllm_integration.md'],
  onlyGenerates: ['The server only generates. After each optimizer step the trainer streams the updated weights into it over NCCL', TV + 'vllm_integration.md'],
  separateDevices: ['must run on **separate CUDA devices** to prevent conflicts', TV + 'vllm_integration.md'],
  colocate: ['In **colocate mode**, vLLM runs inside the trainer process and shares GPU memory with the training model.', TV + 'vllm_integration.md'],
  colocateCost: ['but may lead to memory contention on the training GPUs', TV + 'vllm_integration.md'],
  server: ['In **server mode**, vLLM runs as a separate process on dedicated GPUs and communicates with the trainer via HTTP.', TV + 'vllm_integration.md'],
  ipcLink: ['Colocated training and inference on same GPU', VV + 'training-weight_transfer-README.md'],
  ncclLink: ['Separate GPUs for training and inference', VV + 'training-weight_transfer-README.md'],
  ipcNoCopy: ['This avoids any data copying, making it the most efficient option when colocating training and inference.', VV + 'training-weight_transfer-ipc.md'],
  fourPhase: ['Under the hood every round is the same **four-phase protocol**', VV + 'training-weight_transfer-README.md'],
  sleepTrl: ['offload vLLM parameters and cache to CPU RAM during the optimization step and reload them back to GPU VRAM when needed for weight synchronization and generation', TV + 'reducing_memory_usage.md'],
  sleepCost: ['waking the vLLM engine from sleep mode introduces some host–device transfer latency, which may slightly impact training speed.', TV + 'reducing_memory_usage.md'],
  level1: ['Level 1 sleep will offload the model weights and discard the KV cache.', VV + 'features-sleep_mode.md'],
  level2: ["Level 2 sleep is good for sleeping and waking up the engine to update the model's weights, where the previous weights are not needed, e.g. RLHF weight update.", VV + 'features-sleep_mode.md'],
  idle: ['During generation the training accelerators sit idle, and vice versa.', VV + 'training-async_rl.md'],
  oneOff: ['The **one-off pipelining** approach separates the generation and training phases into two parallel coroutines, allowing the model to generate new samples while simultaneously training on previously generated data.', VV + 'training-async_rl.md'],
  midFlight: ['However, this overlap introduces a complication: weights must be updated in the inference engine mid-flight, while requests may still be in progress.', VV + 'training-async_rl.md'],
  keepMode: ['requests paused with `mode="keep"` will produce tokens from the **old** weights before the pause and tokens from the **new** weights after resume', VV + 'training-async_rl.md'],
  abortMode: ['Aborted immediately, returning partial results (default)', VV + 'training-async_rl.md'],
  waitMode: ['Running requests finish before the pause completes; queued ones run after resume', VV + 'training-async_rl.md'],
  staleKv: ['When `clear_cache=False`, existing KV cache entries are retained, meaning some tokens in context may still reflect the old weights (stale KV cache).', VV + 'training-async_rl.md'],
  hashes: ['Block hashes do not cover the weights', VV + 'training-async_rl.md'],
  versions: ['The final output of every sequence then carries `weight_versions`, one span per label over its output-token indexes.', VV + 'training-async_rl.md'],
  asyncTrl: ['A background worker continuously streams completions from a vLLM server while the training loop consumes them, so generation and gradient updates overlap instead of alternating.', TV + 'async_grpo_trainer.md'],
  noColocate: ['Generation always runs on a separate vLLM server, started with `vllm serve`. There is no colocate mode.', TV + 'async_grpo_trainer.md'],
  holdBack: ['Generation waits only when it is `max_staleness` steps ahead of training', TV + 'async_grpo_trainer.md'],
  dropOld: ['a sample more than `max_staleness` weight updates behind when the trainer pulls it is dropped', TV + 'async_grpo_trainer.md'],
  oldPolicy: ["The trainer uses the sampler's log-probabilities as the old policy, so a single importance ratio covers both the mismatch and the staleness", TV + 'async_grpo_trainer.md'],
  genBound: ['queue near empty, `perf/rollout_wait_s` high: **generation-bound**.', TV + 'async_grpo_trainer.md'],
  trainBound: ['**trainer-bound**. Generation is held back, and `sample/staleness_mean` sits near its bound.', TV + 'async_grpo_trainer.md'],
  syncMetric: ['`perf/weight_sync_s`: The time of a weight sync, split into `perf/weight_sync_pause_s` (waiting for vLLM to pause)', TV + 'async_grpo_trainer.md'],
  mismatch: ['In theory these engines are mathematically identical, in practice however they can produce different outputs due to precision effects and hardware specific optimizations.', TV + 'grpo_trainer.md'],
  cfgStale: ['max_staleness (`int`, *optional*, defaults to `4`)', TC + 'async_grpo_config.py'],
  cfgSync: ['weight_sync_steps (`int`, *optional*, defaults to `1`)', TC + 'async_grpo_config.py'],
  cfgConc: ['max_concurrent_rollouts (`int`, *optional*, defaults to `512`)', TC + 'async_grpo_config.py'],
  cfgMode: ['vllm_mode (`str`, *optional*, defaults to `"colocate"`)', TC + 'grpo_config.py'],
  cfgUtil: ['vllm_gpu_memory_utilization (`float`, *optional*, defaults to `0.3`)', TC + 'grpo_config.py'],
  asyncRlhf: ['online but off-policy RLHF: learning on samples from previous iterations of our model which give a worse training signal', AR],
  asyncChat: ['40% faster than a synchronous run while matching final performance', AR],
  asyncMath: ['70% faster while matching synchronous accuracy', AR],
  asyncDpo: ['online DPO is found to be most robust to off-policy data', AR],
  pipeline: ['2x faster learning compared to conventional RL baselines while maintaining highly on-policy training data', PL],
  inFlight: ['In-flight updates eliminate the wasteful waits for the last sequence to finish, ensure high accelerator utilization at a constant generation batch size', PL],
  moreGpus: ['using 2N GPUs to generate 32 samples will not be much faster than using N GPUs to generate 64', PL],
  lagHarm: ['The lagging off-policy data is known to harm', PL],
  nvlink: ['offers 900 gigabytes per second (GB/s) of GPU-to-GPU interconnect', 'multigpu/nvidia-h100-page.txt'],
  card: ['Each card provides the following speeds: InfiniBand (default): Up to 400Gbps', 'multigpu/nvidia-dgx-h100-user-guide-intro.txt'],
  six: ['the factor of 6 accounts for the forward and backward passes', 't3-6nd-counting-training/arxiv-2001.08361.txt'],
  libs: ['The following open-source RL libraries use vLLM for fast rollouts', VV + 'training-rlhf.md'],
};
export const say = (k) => Q[k][0];

const GV = `https://github.com/vllm-project/vllm/blob/${VLLM_VERSION}/`, GT = `https://github.com/huggingface/trl/blob/${TRL_VERSION}/`;
export const SOURCES = {
  vllmAsync: { label: `vLLM ${VLLM_VERSION} docs: Async Reinforcement Learning (pause, resume, weight versions)`, url: GV + 'docs/training/async_rl.md' },
  vllmWeights: { label: `vLLM ${VLLM_VERSION} docs: Weight Transfer (the four-phase protocol, NCCL and IPC)`, url: GV + 'docs/training/weight_transfer/README.md' },
  vllmSleep: { label: `vLLM ${VLLM_VERSION} docs: Sleep Mode`, url: GV + 'docs/features/sleep_mode.md' },
  trlVllm: { label: `Hugging Face TRL ${TRL_VERSION}: vLLM integration (colocate and server modes)`, url: GT + 'docs/source/vllm_integration.md' },
  trlAsync: { label: `Hugging Face TRL ${TRL_VERSION}: Asynchronous GRPO Trainer (staleness, queue, metrics)`, url: GT + 'docs/source/async_grpo_trainer.md' },
  trlMemory: { label: `Hugging Face TRL ${TRL_VERSION}: Reducing memory usage (vLLM sleep mode)`, url: GT + 'docs/source/reducing_memory_usage.md' },
  trlGrpo: { label: `Hugging Face TRL ${TRL_VERSION}: GRPO Trainer (the training-inference mismatch)`, url: GT + 'docs/source/grpo_trainer.md' },
  asyncRlhf: { label: 'Noukhovitch et al., Asynchronous RLHF: Faster and More Efficient Off-Policy RL for Language Models (arXiv 2410.18252)', url: 'https://arxiv.org/abs/2410.18252' },
  pipelinerl: { label: 'Piche et al., PipelineRL: Faster On-policy Reinforcement Learning for Long Sequence Generation (arXiv 2509.19128)', url: 'https://arxiv.org/abs/2509.19128' },
  h100: { label: 'NVIDIA H100 page (NVLink 900 GB/s)', url: 'https://www.nvidia.com/en-us/data-center/h100/' },
  dgx: { label: 'NVIDIA DGX H100 user guide: introduction (network cards)', url: 'https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html' },
  kaplan: { label: 'Kaplan et al., Scaling Laws for Neural Language Models (arXiv 2001.08361)', url: 'https://arxiv.org/abs/2001.08361' },
  qwen: { label: 'Qwen3-8B on Hugging Face: config and weight index (file sizes)', url: 'https://huggingface.co/Qwen/Qwen3-8B' },
};

export const WORK = {
  lead: 'Use this when you set up an RL run that uses an inference engine for rollouts and want to know where the time and the memory go.',
  rows: [
    { want: 'Find which side is the bottleneck.', do: 'Log how long generation takes and how long training takes for the same batch before you change anything.', check: 'The async trainer logs how long training waited for rollouts and how long generation was held back. Read the two together with the queue size.' },
    { want: 'Pick where the engine lives.', do: 'Use colocate mode when you have few GPUs and can live with a small engine share; use server mode when you can give the engine its own GPUs.', check: 'Our reading: colocated, the engine and the trainer fight over memory; on separate GPUs, one of them waits while the other works, unless you run async.' },
    { want: 'Count the weight transfer.', do: 'Compute bytes of weights divided by the link speed, then compare with the logged sync time, split into pause, barrier and transfer.', check: 'If the logged time is far above the transfer part, the pause is waiting for in-flight requests.' },
    { want: 'Set how old a rollout may be.', do: 'Start with the library default for the staleness limit, and watch the mean staleness and the dropped samples.', check: 'Older rollouts raise throughput and lower the quality of the training signal. Change one setting at a time and keep a held-out score.' },
    { want: 'Check the logprobs match.', do: 'Start the server so that it returns the log-probabilities of the distribution it sampled from, and keep the importance correction on.', check: 'The engine and the trainer give slightly different numbers for the same tokens, and an old policy adds to that.' },
  ],
};

export const DEEPER = [
  { title: 'vLLM async RL guide', url: SOURCES.vllmAsync.url, why: 'The pause and resume calls, what happens to requests in flight, and the weight-version labels on every token span.' },
  { title: 'TRL asynchronous GRPO trainer', url: SOURCES.trlAsync.url, why: 'A working async trainer: the queue, the staleness limit, the concurrency limits and the metrics that tell which side is slow.' },
  { title: 'Asynchronous RLHF paper', url: SOURCES.asyncRlhf.url, why: 'How much off-policy data different methods tolerate, and what the speed-up cost in the authors tests.' },
  { title: 'PipelineRL paper', url: SOURCES.pipelinerl.url, why: 'In-flight weight updates: why more GPUs for generation alone stop helping, and how mixed-weight sequences are handled.' },
];

export function quiz() {
  const s = story(), r = s.rows;
  return [
    { q: 'Why does the engine sit inside the RL loop, and what does it hand the trainer?',
      a: `Rollouts are decode, and a training library alone is slow at it. TRL says: "${say('bottleneck')}" The engine hands back reply tokens and log-probabilities, and the trainer sends it new weights after each update. In our toy, generating the first batch takes ${secs(s.gen0.s)} by our floor and one training pass ${secs(s.train0)}.` },
    { q: `Batch zero has ${s.N} replies of different lengths. Why is the engine often idle near the end of the batch?`,
      a: `All replies start together, and the batch is done when the longest one is. Our arithmetic: ${EXPR.idle}, so about ${pct(s.gen0.idle)} of the reply slots sit empty. Refilling the slots at once cuts the floor from ${secs(s.gen0.s)} to ${secs(s.refill0.s)} in our toy.` },
    { q: 'What does it cost to send the weights of Qwen3-8B, and when does it matter?',
      a: `Our arithmetic, floor only: ${EXPR.sync} over NVLink, or ${EXPR.net} over one network card. Both are small next to generation in our toy (${pct(s.syncOverGen, 2)} and ${pct(s.netOverGen, 1)} of the first batch). It matters when the pause waits for requests in flight, because then the pause lasts as long as the longest reply.` },
    { q: `In our toy, did two lanes with the batch one version old beat the colocated loop?`,
      a: `Not on GPU-seconds. Wall time: ${secs(r[0].wall)} colocated against ${secs(r[2].wall)} on two lanes, but the two lanes used ${secs(r[2].gpuS)} of GPU time against ${secs(r[0].gpuS)}. The engine waits on the longest reply. With refill, two lanes needed ${secs(r[3].wall)} of wall time and ${secs(r[3].gpuS)} of GPU time. Our toy, floors, one seed.` },
    { q: 'What does an old rollout cost, and how do TRL and the papers handle it?',
      a: `The sample comes from older weights, so it is a worse signal for the current policy. TRL drops samples that are too old and uses the sampler's log-probabilities as the old policy: "${say('oldPolicy')}" The asynchronous RLHF paper reports: "${say('asyncDpo')}". In our toy the mean lag was ${f3(r[3].meanLag)} with one version allowed and ${f3(r[4].meanLag)} with up to ${s.S4} allowed.` },
  ];
}
