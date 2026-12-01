// Lesson 5.21a, "Hiding the CPU: overlap and async scheduling": the single source of truth for every fact and number.
// Facts: the saved files under sources/t5-hiding-cpu-overlap/ (README.txt says how each was saved) and files reused from other folders.
// tests/check-t5-hiding-cpu-overlap.mjs finds every quote below, word for word, in its saved file.
import { fmtInt } from '../chunking/math.js';
import { story as story528 } from '../drafting2/math.js';
import { draftFloor, CTX, CHAT } from '../specdec/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
export const VERSION = 'v0.34.0';

// ---- published numbers (SGLang v0.4 release post) ---------------------------------------------------------------------------
export const SPEEDUP = 1.1;          // "achieves a 1.1x speedup against its previous version"
export const HALF = 0.5;             // "as much as half of its time on CPU overhead" (an upper bound, not a typical value)
export const BENCH = { model: 'Llama-3.2-3B-Instruct', prompts: 500, input: 4096, output: 2048 };   // the post's own reproduce command
export const CONCURRENT = 2;         // vLLM: "Async scheduling requires 2 concurrent batches to overlap."

// ---- the demo: decode steps with a CPU part and a GPU part (our model, assumed inputs) -------------------------------------------
// Each step the GPU needs g (our floor); the CPU needs c, drawn between half and one and a half times the mean (Park-Miller).
export const SIM = { steps: 2000, seed: 7, syncEvery: 10, ratios: [0.1, 0.5, 1.0, 1.5] };   // ratios: mean CPU time as a share of the GPU step
export const RNG = { mul: 48271, mod: 2147483647 };
export function sim(ratio, gMs) {
  let x = SIM.seed, serial = 0, overlap = 0, mixed = 0;
  for (let i = 0; i < SIM.steps; i++) {
    x = (x * RNG.mul) % RNG.mod;
    const c = ratio * gMs * (0.5 + x / RNG.mod);
    serial += c + gMs;
    overlap += Math.max(c, gMs);
    mixed += i % SIM.syncEvery === 0 ? c + gMs : Math.max(c, gMs);
  }
  return { ratio, serial, overlap, mixed, speedup: serial / overlap, speedupMixed: serial / mixed, serialStep: serial / SIM.steps, overlapStep: overlap / SIM.steps };
}

export function story() {
  const plain = story528().plain, g = plain * 1000;        // ms: our floor for one Qwen3-8B decode step (lesson 5.12's model)
  const c = (SPEEDUP - 1) * g;                              // the CPU time per step that a 1.1x gain would mean if all of it were hidden
  const gs = draftFloor(CTX).s * 1000;                      // ms: floor of one Qwen3-0.6B step
  return {
    g, c, cShare: c / (c + g), gs, cOverGs: c / gs, smallSpeedup: (c + gs) / Math.max(c, gs), smallHidden: Math.min(c, gs), smallIdle: Math.max(0, c - gs),
    halfMax: 1 / (1 - HALF), halfCpu: HALF / (1 - HALF),
    rows: SIM.ratios.map((r) => sim(r, g)),
    answer: CHAT.answer, extra: 1 / CHAT.answer,
  };
}

// ---- formatting ---------------------------------------------------------------------------------------------------------------
export const fmtMs = (ms, d = 2) => `${ms.toFixed(d)} ms`;
export const times = (x, d = 2) => `${x.toFixed(d)}×`;
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const CMD = {
  vllmOff: '--no-async-scheduling',
  sglangOff: '--disable-overlap-schedule',
  miniOff: 'MINISGL_DISABLE_OVERLAP_SCHEDULING=1',
  bench: `python3 -m sglang.bench_serving --backend sglang --dataset-name random --num-prompts ${BENCH.prompts} --random-input ${BENCH.input} --random-output ${BENCH.output}`,
};
export const FORMULA = { step: 'serial: CPU + GPU; overlapped: the longer of the two' };
export const EXPR = {
  implied: `(${SPEEDUP}× − 1) × GPU step`,
  half: `1 ÷ (1 − ${HALF})`,
};

// ---- quotes: [text, file under sources/] ----
const D = 't5-hiding-cpu-overlap/', V = 'vllm-v0.34.0/', MG = 'multigpu/vllm-v0.34.0-vllm-v1-engine-core.py', SCH = 'structured/vllm/vllm-v0.34.0-vllm-v1-core-sched-scheduler.py';
export const Q = {
  cpuWork: ['such as batch scheduling, memory allocation, and prefix matching', D + 'blog.txt'],
  half: ['An unoptimized inference engine can spend as much as half of its time on CPU overhead', D + 'blog.txt'],
  idea: ['we can overlap the CPU scheduling with the GPU computation.', D + 'blog.txt'],
  ahead: ['The scheduler runs one batch ahead and prepares all the metadata required for the next batch.', D + 'blog.txt'],
  events: ['carefully scheduling CUDA events and synchronization', D + 'blog.txt'],
  future: ['resolving dependencies by creating future tokens', D + 'blog.txt'],
  speedup: ['achieves a 1.1x speedup against its previous version', D + 'blog.txt'],
  small: ['The speedup is most significant on small models and large tensor parallelism sizes.', D + 'blog.txt'],
  idle: ['there is no single idle time on the GPU', D + 'blog.txt'],
  onByDefault: ['It is turned on by default', D + 'blog.txt'],
  benchOn: ['python3 -m sglang.launch_server --model meta-llama/Llama-3.2-3B-Instruct --disable-overlap', D + 'blog.txt'],
  benchModel: [`--model meta-llama/${BENCH.model}`, D + 'blog.txt'],
  benchLoad: [CMD.bench, D + 'blog.txt'],
  loopNormal: ['self.process_batch_result(batch, result)', D + 'sglang-scheduler.py'],
  loopOverlap: ['A scheduler loop that overlaps the CPU processing and GPU computation.', D + 'sglang-scheduler.py'],
  lastBatch: ['Process the results of the last batch', D + 'sglang-scheduler.py'],
  prefillOff: ['For two consecutive prefill batches, we disable overlap to improve the TTFT of the first batch.', D + 'sglang-scheduler.py'],
  grammarDep: ['It depends on the result of the last batch (e.g., grammar), so we run it after the last batch is processed.', D + 'sglang-scheduler.py'],
  grammarSync: ["Sync so the FSM advance lands before the next batch's bitmask.", D + 'sglang-scheduler.py'],
  finishing: ['Requests whose queued result commits their last output by length.', D + 'sglang-scheduler.py'],
  sglangFlag: ['Disable the overlap scheduler, which overlaps the CPU scheduler with GPU model worker.', 'engines/sglang-v0.5.23-arg_groups-fields-schedule.py'],
  miniHides: ['Hides CPU scheduling overhead with GPU computation.', D + 'mini-sglang-README.md'],
  miniEnv: [CMD.miniOff, D + 'mini-sglang-README.md'],
  asyncDoc: ['Async scheduling helps to avoid gaps in GPU utilization, leading to better latency and throughput.', V + 'vllm-config-scheduler.py'],
  twoBatches: ['Async scheduling requires 2 concurrent batches to overlap.', V + 'vllm-config-vllm.py'],
  autoOn: ['Enable async scheduling unless there is an incompatible option.', V + 'vllm-config-vllm.py'],
  poolingOff: ['Disabling asynchronous scheduling by default for pooling model.', V + 'vllm-config-vllm.py'],
  noFlag: ['Please use --no-async-scheduling', V + 'vllm-config-vllm.py'],
  queueFirst: ['fulfilling the batch queue has a higher priority than getting model outputs.', MG],
  noBlock: ["Don't block on next worker response unless the queue is full", MG],
  deferSample: ['We need to defer sampling until we have processed the model output', MG],
  placeholder: ['Use the latest num of scheduled draft tokens in next step as placeholder.', V + 'vllm-v1-core-sched-async_scheduler.py'],
  placeholderAdd: ['request.num_output_placeholders += (', V + 'vllm-v1-core-sched-async_scheduler.py'],
  pendingGrammar: ['scheduler_output.pending_structured_output_tokens |= (', V + 'vllm-v1-core-sched-async_scheduler.py'],
  inFlight: ['Async scheduling: a step that samples is still in flight, and it', SCH],
  copyStream: ['as the copy operations are performed on a different CUDA stream', V + 'vllm-v1-worker-gpu-async_utils.py'],
  copyEvent: ['Blocking (sleep) event to avoid busy-polling the CUDA driver lock.', V + 'vllm-v1-worker-gpu-async_utils.py'],
  copyOverlap: ['Start async output copy here so that it can overlap with speculator proposal.', V + 'vllm-v1-worker-gpu-model_runner.py'],
  abortedAsync: ['in pipeline parallelism or in async scheduling', SCH],
};
export const say = (k) => Q[k][0];

const GV = `https://github.com/vllm-project/vllm/blob/${VERSION}/`;
export const SOURCES = {
  blog: { label: 'The SGLang Team, SGLang v0.4: Zero-Overhead Batch Scheduler, Cache-Aware Load Balancer, Faster Structured Outputs (LMSYS blog, 4 Dec 2024)', url: 'https://lmsys.org/blog/2024-12-04-sglang-v0-4/' },
  sglangSched: { label: 'SGLang v0.5.23: the scheduler (event_loop_normal and event_loop_overlap)', url: 'https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/managers/scheduler.py' },
  sglangArgs: { label: 'SGLang v0.5.23: scheduling arguments (disable_overlap_schedule)', url: 'https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/server_args.py' },
  mini: { label: 'sgl-project/mini-sglang README (main, commit 9a91cfaf)', url: 'https://github.com/sgl-project/mini-sglang' },
  vllmAsync: { label: `vLLM ${VERSION}: the async scheduler`, url: GV + 'vllm/v1/core/sched/async_scheduler.py' },
  vllmCore: { label: `vLLM ${VERSION}: the engine core (batch queue)`, url: GV + 'vllm/v1/engine/core.py' },
  vllmConfig: { label: `vLLM ${VERSION}: scheduler config (async_scheduling)`, url: GV + 'vllm/config/scheduler.py' },
  vllmVllmConfig: { label: `vLLM ${VERSION}: when async scheduling is switched on`, url: GV + 'vllm/config/vllm.py' },
  vllmOutput: { label: `vLLM ${VERSION}: the GPU worker's async output copy`, url: GV + 'vllm/v1/worker/gpu/async_utils.py' },
  vllmScheduler: { label: `vLLM ${VERSION}: the scheduler`, url: GV + 'vllm/v1/core/sched/scheduler.py' },
};

export const WORK = {
  lead: 'Use this when decode steps are short (small models, many requests, drafters) and the GPU shows gaps between steps.',
  rows: [
    { want: 'Know whether overlap is on.', do: 'In vLLM it is on by default unless an option blocks it; the server log says when it is switched off. In SGLang it is on by default; `--disable-overlap-schedule` turns it off.', check: 'Read the start-up log of your server version for the async scheduling line.' },
    { want: 'Measure what overlap gives you on your own load.', do: 'Run the same benchmark twice, with and without the switch (`--no-async-scheduling` in vLLM, `--disable-overlap-schedule` in SGLang), same model, same batch, same GPU.', check: 'Compare throughput and the mean time between tokens, not one request.' },
    { want: 'See the GPU gaps directly.', do: 'Record a short profile of a few decode steps and look for idle stretches between GPU kernels.', check: 'With overlap working, back-to-back decode steps should leave little idle time (the SGLang post itself saw a minor gap with one attention backend); a gap that remains is CPU time not hidden.' },
    { want: 'Combine overlap with structured output or drafts.', do: 'Test that combination on its own: some engines wait for the last result before the next step when a grammar needs it.', check: 'Time a run with the grammar and a run without it at your real batch size.' },
  ],
};

export const DEEPER = [
  { title: 'SGLang release post on the zero-overhead scheduler', url: SOURCES.blog.url, why: 'The original description of running the CPU one batch ahead, with the profile of consecutive decode batches and its note on the attention backend.' },
  { title: 'SGLang scheduler: the two event loops', url: SOURCES.sglangSched.url, why: 'The normal loop and the overlap loop side by side, and the cases where overlap is switched off for one batch.' },
  { title: 'vLLM async scheduler', url: SOURCES.vllmAsync.url, why: 'How the scheduler keeps counting tokens it has not seen yet, using placeholders.' },
  { title: 'vLLM engine core: the batch queue', url: SOURCES.vllmCore.url, why: 'How a second batch is scheduled while the first one runs, and when the loop must wait.' },
];

export function quiz() {
  const s = story();
  return [
    { q: 'In a plain loop, what does the GPU do while the CPU prepares the next step?',
      a: `It waits. The step takes CPU time plus GPU time (${FORMULA.step}). At a CPU time of ${pct(SIM.ratios[0], 0)} of the GPU step, ${fmtMs(s.rows[0].serial / SIM.steps)} per step becomes ${fmtMs(s.rows[0].overlap / SIM.steps)}, in our model.` },
    { q: 'What does the CPU need from step N before it can finish preparing step N+1, and how do engines get around it?',
      a: `The tokens step N sampled. Engines schedule N+1 without them: SGLang makes "future tokens" and vLLM counts placeholders. The real tokens are filled in on the worker side.` },
    { q: `SGLang reports a ${SPEEDUP}× speed-up. What CPU time does that suggest at our ${fmtMs(s.g)} step?`,
      a: `${EXPR.implied} = ${fmtMs(s.c)}, if all the CPU time were hidden: ${pct(s.cShare)} of the serial step. Our arithmetic from the blog's number; their GPU and model differ from ours.` },
    { q: 'Why does a small model gain more from overlap?',
      a: `The CPU work depends on the requests, not on the model, so it is a larger share of a shorter GPU step (our reading). Our floor for a Qwen3-0.6B step is ${fmtMs(s.gs)}: the same ${fmtMs(s.c)} of CPU work is then longer than the GPU step, and overlap hides only ${fmtMs(s.smallHidden)} of it.` },
    { q: 'Name two cases where an engine stops overlapping for a batch.',
      a: 'Two prefill batches in a row (SGLang does this to protect the first one\'s time to first token), and a grammar that needs the last result before it can build the next mask. vLLM also leaves it off by default for pooling models.' },
  ];
}
