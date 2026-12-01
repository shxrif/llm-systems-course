// Lesson 5.17, "The engine landscape": the single source of truth for every fact and number in the lesson.
// Facts: review/517-facts.md (sources in sources/engines/, each engine's own README or docs at its latest release tag
// on 25 Nov 2026). tests/check-landscape.mjs finds every quote below in its saved file.
import { VLLM as VLLM_CACHE, PAPER } from '../paged-attention/math.js';
import { ORCA } from '../batching/math.js';

export const CHECKED = '25 Nov 2026';
export const TODAY = '2026-11-25';

// Latest releases (GitHub releases API, 25 Nov 2026) and each engine's description of itself.
export const ENGINES = {
  vllm: {
    name: 'vLLM', tag: 'v0.34.0', date: '2026-11-16', file: 'vllm-v0.34.0-README.md',
    what: 'vLLM is a fast and easy-to-use library for LLM inference and serving.',
    from: 'Originally developed in the [Sky Computing Lab](https://sky.cs.berkeley.edu) at UC Berkeley',
    known: ['Efficient management of attention key and value memory with', 'Continuous batching of incoming requests, chunked prefill, prefix caching'],
  },
  sglang: {
    name: 'SGLang', tag: 'v0.5.23', date: '2026-11-02', file: 'sglang-v0.5.23-README.md',
    what: 'SGLang is an open-source inference framework for large language, vision-language, and diffusion models, optimized for agentic workloads, large-scale serving, and RL rollouts.',
    from: 'SGLang is hosted by [LMSYS](https://lmsys.org/about/), a non-profit open-source organization.',
    known: ['SGLang introduced RadixAttention, which leverages idle GPU memory to cache and reuse prefix KV caches', 'The model output will be guaranteed to follow the given constraints.'],
  },
  trtllm: {
    name: 'TensorRT-LLM', tag: 'v1.3.0', date: '2026-11-20', file: 'trtllm-v1.3.0-README.md',
    what: 'TensorRT LLM is an open-sourced library for optimizing LLM and Visual Gen inference.',
    from: 'NVIDIA',
    known: ['custom kernels for common inference operations (attention, GEMMs, MoE, ...)', 'algorithmic runtime optimizations (Prefill-Decode disaggregation, Wide Expert Parallelism, Speculative Decoding, etc)'],
  },
  llamacpp: {
    name: 'llama.cpp', tag: 'v1.0.0', date: '2026-11-13', file: 'llama.cpp-v1.0.0-README.md',
    what: 'The main goal of `llama.cpp` is to enable LLM (and VLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.',
    from: 'ggml-org',
    known: ['Plain C/C++ implementation without any dependencies', '1.5-bit, 2-bit, 3-bit, 4-bit, 5-bit, 6-bit, and 8-bit integer quantization for faster inference and reduced memory use', 'CPU+GPU hybrid inference to partially accelerate models larger than the total VRAM capacity'],
  },
  mlx: {
    name: 'MLX', tag: 'v0.32.4', date: '2026-10-14', file: 'mlx-v0.32.4-README.md',
    what: 'MLX is an array framework for machine learning on Apple silicon, brought to you by Apple machine learning research.',
    from: 'Apple machine learning research',
    known: ['Arrays in MLX live in shared memory.', 'MLX LM is a Python package for generating text and fine-tuning large language models on Apple silicon with MLX.'],
    lm: { name: 'mlx-lm', tag: 'v0.32.2', date: '2026-10-16', file: 'mlx-lm-v0.32.2-README.md' },
  },
};
export const ORDER = ['vllm', 'sglang', 'trtllm', 'llamacpp', 'mlx'];
// llama.cpp's integer quantization widths, lowest and highest (from its README line in ENGINES.llamacpp.known).
export const LLAMA_BITS = ['1.5', '8'];

// Where each engine runs, as its own docs list it. A cell is [status, quote, file]; no cell = not listed there.
export const HW = { nvidia: 'NVIDIA GPU', amd: 'AMD GPU', intel: 'Intel GPU', apple: 'Apple silicon', cpu: 'CPU', tpu: 'Google TPU', npu: 'NPU' };
const V = ['Support for NVIDIA GPUs, AMD GPUs, Intel GPUs, and x86/ARM/PowerPC CPUs.', 'vllm-v0.34.0-README.md'];
const VP = ['diverse hardware plugins such as Google TPUs, Intel Gaudi, IBM Spyre, Huawei Ascend, Rebellions NPU, Apple Silicon', 'vllm-v0.34.0-README.md'];
const SG = (q) => [q, 'sglang-v0.5.23-README.md'];
const LC = (q) => [q, 'llama.cpp-v1.0.0-README.md'];
export const SUPPORT = {
  vllm: { nvidia: ['yes', ...V], amd: ['yes', ...V], intel: ['yes', ...V], apple: ['plugin', ...VP], cpu: ['yes', ...V], tpu: ['plugin', ...VP], npu: ['plugin', ...VP] },
  sglang: {
    nvidia: ['yes', ...SG('| [NVIDIA](https://docs.sglang.io/docs/hardware-platforms/nvidia-gpus) | B200/B300/GB200/GB300; H100/H200/H800/H20; A100')],
    amd: ['yes', ...SG('Instinct MI300X, MI325X, MI350X, MI355X')], intel: ['yes', ...SG('Arc / Arc Pro B-Series GPUs, Xeon CPUs')],
    apple: ['yes', ...SG('Macs via Metal / MLX')], cpu: ['yes', ...SG('SGLang supports a wide range of GPUs, TPUs, NPUs, CPUs, and Apple Silicon platforms.')],
    tpu: ['yes', ...SG('| [Google TPU](https://docs.sglang.io/docs/hardware-platforms/tpu) | v6e, v7')], npu: ['yes', ...SG('A2, A3, 950PR/DT NPUs')],
  },
  trtllm: { nvidia: ['yes', 'TensorRT LLM supports the full spectrum of NVIDIA GPU architectures:', 'trtllm-v1.3.0-docs-supported-hardware.md'] },
  llamacpp: {
    nvidia: ['yes', ...LC('| [CUDA](docs/build.md#cuda) | Nvidia GPU |')], amd: ['yes', ...LC('| [HIP](docs/build.md#hip) | AMD GPU |')],
    intel: ['yes', ...LC('| [SYCL](docs/backend/SYCL.md) | Intel GPU |')], apple: ['yes', ...LC('Apple silicon is a first-class citizen')],
    cpu: ['yes', ...LC('AVX, AVX2, AVX512 and AMX support for x86 architectures')], npu: ['yes', ...LC('| [CANN](docs/build.md#cann) | Huawei Ascend NPU |')],
  },
  mlx: {
    nvidia: ['yes', 'To install the CUDA backend on Linux, run:', 'mlx-v0.32.4-README.md'],
    apple: ['yes', 'MLX is an array framework for machine learning on Apple silicon', 'mlx-v0.32.4-README.md'],
    cpu: ['yes', '(currently the CPU and the GPU).', 'mlx-v0.32.4-README.md'],
  },
};
// The NVIDIA GPU families TensorRT-LLM lists (docs/source/supported-hardware.md at v1.3.0).
export const TRT_ARCH = ['Blackwell', 'Hopper', 'Ada Lovelace', 'Ampere'];

// A server that speaks the OpenAI API, as each engine's docs say (no cell = the saved docs don't say).
export const SERVER = {
  vllm: ['OpenAI-compatible API server, plus Anthropic Messages API and gRPC support', 'vllm-v0.34.0-README.md', 'vllm serve'],
  trtllm: ['The ``trtllm-serve`` command starts an OpenAI compatible server', 'trtllm-v1.3.0-docs-trtllm-serve.rst', 'trtllm-serve'],
  llamacpp: ['# Launch OpenAI-compatible API server', 'llama.cpp-v1.0.0-README.md', 'llama serve'],
  mlx: ['The HTTP API is intended to be similar to the', 'mlx-lm-v0.32.2-SERVER.md', 'mlx_lm.server'],
};

// What every serving engine shares: continuous batching and a paged KV cache.
export const SHARED = {
  trtBatching: ['TensorRT LLM supports in-flight batching of requests (also known as continuous batching or iteration-level batching) for higher serving throughput.', 'trtllm-v1.3.0-docs-paged-attention-ifb-scheduler.md'],
  trtPaged: ['That cache manager keeps track of the sequences, allocates new blocks from a pool, and recycles those blocks when required.', 'trtllm-v1.3.0-docs-paged-attention-ifb-scheduler.md'],
  trtBlock: ['tokens_per_block: int = Field(default=32, description="The number of tokens per block.")', 'trtllm-v1.3.0-llm_args.py'],
  llamaBatching: ['Continuous batching', 'llama.cpp-v1.0.0-tools-server-README.md'],
  tgiKernels: ['TGI’s PagedAttention implementation leverages the custom cuda kernels developed by the vLLM Project.', 'tgi-docs-paged_attention-2026-11-25.extracted.txt'],
  vllmPaper: ['title={Efficient Memory Management for Large Language Model Serving with PagedAttention}', 'vllm-v0.34.0-README.md'],
  llamaMulti: ['Parallel decoding with multi-user support', 'llama.cpp-v1.0.0-tools-server-README.md'],
};
export const BLOCKS = { paper: PAPER.defaultBlock, vllm: VLLM_CACHE.defaultBlock, trtllm: 32 };
// Where continuous batching began: Orca (OSDI 2022), its abstract (sources/batching/orca-osdi22-abstract.html).
export const ORIGIN = { orcaYear: ORCA.year, orca: 'iteration-level scheduling, a new scheduling mechanism that schedules execution at the granularity of iteration (instead of request)' };

// TGI: in maintenance mode (README), its repository archived (GitHub, 25 Nov 2026).
export const TGI = {
  maintenance: ['text-generation-inference is now in maintenance mode.', 'tgi-main-README-2026-11-25.md'],
  recommends: ['which we contribute to and recommend using going forward: [vllm](https://github.com/vllm-project/vllm), [SGLang](https://github.com/sgl-project/sglang), as well as local engines with inter-compatibility such as llama.cpp or MLX.', 'tgi-main-README-2026-11-25.md'],
  since: '2025-12-11',  // the maintenance-mode change was merged then (PR 3344, merged_at), derived from the PR record
  archived: ['"archived": true', 'tgi-repo-meta-2026-11-25.json'],
};

export const QUOTES = {
  apple: 'Apple silicon is a first-class citizen - optimized via ARM NEON, Accelerate and Metal frameworks',
  metal: 'On MacOS, Metal is enabled by default.',
  mlxServer: 'The MLX LM server is not recommended for production as it only implements basic security checks.',
  mlxDevices: '(currently the CPU and the GPU).',
  tgiWhat: 'Text Generation Inference (TGI) is a toolkit for deploying and serving Large Language Models (LLMs).',
  trtServe: 'endpoints are **prototype** and only apply to the default PyTorch backend',
  sglangAuto: 'SGLang makes a best effort to automatically select the most performant backend based on your hardware and model architecture.',
  vllmBackend: 'vllm serve <model> --attention-backend FLASH_ATTN',
  radix: 'In RadixAttention, each node of the RadixTree corresponds to the KV cache of a consecutive span of tokens in GPU memory.',
};

export const SOURCES = {
  vllm: { label: 'vLLM v0.34.0 README (16 Nov 2026): what it is, features, hardware, API server', url: 'https://github.com/vllm-project/vllm/blob/v0.34.0/README.md' },
  vllmBackends: { label: 'vLLM v0.34.0 docs, attention backends: --attention-backend', url: 'https://github.com/vllm-project/vllm/blob/v0.34.0/docs/design/attention_backends.md' },
  sglang: { label: 'SGLang v0.5.23 README (2 Nov 2026): what it is, hardware table, LMSYS', url: 'https://github.com/sgl-project/sglang/blob/v0.5.23/README.md' },
  sglangDocs: { label: 'SGLang v0.5.23 docs: RadixAttention / HiCache design, structured outputs, attention backend selection', url: 'https://github.com/sgl-project/sglang/tree/v0.5.23/docs' },
  trtllm: { label: 'TensorRT-LLM v1.3.0 README and docs (20 Nov 2026): supported hardware, in-flight batching and paged KV cache, trtllm-serve; llm_args.py tokens_per_block', url: 'https://github.com/NVIDIA/TensorRT-LLM/tree/v1.3.0' },
  llamacpp: { label: 'llama.cpp v1.0.0 README, build docs and server README (13 Nov 2026)', url: 'https://github.com/ggml-org/llama.cpp/blob/v1.0.0/README.md' },
  mlx: { label: 'MLX v0.32.4 README (14 Oct 2026) and mlx-lm v0.32.2 README and SERVER.md (16 Oct 2026)', url: 'https://github.com/ml-explore/mlx/blob/v0.32.4/README.md' },
  tgi: { label: 'Hugging Face TGI README (maintenance mode, recommended engines), docs (PagedAttention with vLLM\'s kernels), GitHub repository record (archived), 25 Nov 2026', url: 'https://github.com/huggingface/text-generation-inference' },
  pagedPaper: { label: 'Kwon et al., PagedAttention (arXiv 2309.06180): default block size 16', url: 'https://arxiv.org/abs/2309.06180' },
  orca: { label: 'Yu et al., Orca (OSDI 2022), abstract: iteration-level scheduling', url: 'https://www.usenix.org/conference/osdi22/presentation/yu' },
  vllmCache: { label: 'vLLM v0.34.0, vllm/config/cache.py: DEFAULT_BLOCK_SIZE = 64', url: 'https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/cache.py' },
};

// ---- small computations -----------------------------------------------------------------------
const DAY = 24 * 60 * 60 * 1000;
export const daysSince = (date, today = TODAY) => Math.round((Date.parse(today) - Date.parse(date)) / DAY);
export const listed = (k) => Object.keys(SUPPORT[k] || {});
export const native = (k) => listed(k).filter((h) => SUPPORT[k][h][0] === 'yes');
export const plugins = (k) => listed(k).filter((h) => SUPPORT[k][h][0] === 'plugin');
export const runsOn = (hw) => ORDER.filter((k) => SUPPORT[k][hw]);
export const fmtDate = (d) => new Date(`${d}T00:00:00Z`).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' });

export function story() {
  const ages = Object.fromEntries(ORDER.map((k) => [k, daysSince(ENGINES[k].date)]));
  return {
    ages, newest: ORDER.reduce((a, b) => (ages[a] <= ages[b] ? a : b)), oldest: ORDER.reduce((a, b) => (ages[a] >= ages[b] ? a : b)),
    lmAge: daysSince(ENGINES.mlx.lm.date), tgiDays: daysSince(TGI.since),
    hwCount: Object.fromEntries(ORDER.map((k) => [k, listed(k).length])), hwTotal: Object.keys(HW).length,
    hwNative: Object.fromEntries(ORDER.map((k) => [k, native(k).length])), hwPlugin: Object.fromEntries(ORDER.map((k) => [k, plugins(k).length])),
    byHw: Object.fromEntries(Object.keys(HW).map((h) => [h, runsOn(h)])),
    servers: ORDER.filter((k) => SERVER[k]),
  };
}

export function quiz() {
  const s = story(), names = (ks) => ks.map((k) => ENGINES[k].name).join(', ');
  return [
    { q: 'Which of the five engines list AMD GPUs in their own docs?', a: `${names(s.byHw.amd)}. TensorRT-LLM's docs list NVIDIA GPU families and no other hardware; MLX lists Apple silicon, the CPU and, on Linux, NVIDIA's CUDA.` },
    { q: 'You have a MacBook. Which engines say they run on Apple silicon?', a: `${names(s.byHw.apple.filter((k) => SUPPORT[k].apple[0] === 'yes'))} directly; vLLM through a hardware plugin. llama.cpp calls Apple silicon "a first-class citizen".` },
    { q: 'A course says TensorRT-LLM is "less dynamic" than vLLM. True?', a: 'Its own docs say it does in-flight batching, "also known as continuous batching or iteration-level batching" (lesson 5.11). So the claim gets no support from its docs.' },
    { q: 'Does vLLM use RadixAttention?', a: 'No. RadixAttention is SGLang\'s design for reusing a shared prompt start: a tree whose nodes hold the cache of runs of tokens. vLLM lists prefix caching too, built differently (lesson 5.23).' },
    { q: 'Why not start a new service on Hugging Face TGI?', a: `Its README says it is in maintenance mode (since ${fmtDate(TGI.since)}), its repository is archived, and it recommends vLLM, SGLang, llama.cpp or MLX instead.` },
    { q: 'A model is bigger than your desktop GPU\'s memory. Which engine\'s docs speak to that?', a: 'llama.cpp: "CPU+GPU hybrid inference to partially accelerate models larger than the total VRAM capacity", plus 1.5-bit to 8-bit quantization to shrink the model.' },
  ];
}

// "Use it at work" and "Go deeper" (drafted from this lesson's own text and SOURCES, checked by a skeptic and by tests/check-boxes.mjs).
export const WORK = {
  "lead": "Use this lesson to pick an engine for your hardware and job, and to check engine claims against the engine's own docs.",
  "rows": [
    {
      "want": "Pick an engine for the GPUs or chips you already have.",
      "do": "Start from the hardware lists in each engine's own README or docs, then match the job. NVIDIA only: vLLM, SGLang, TensorRT-LLM. AMD or Intel GPUs: vLLM, SGLang, llama.cpp. A Mac: MLX with mlx-lm, or llama.cpp.",
      "check": "A blank in the grid means not listed in the saved docs, not impossible. Confirm in the docs of the release you will run."
    },
    {
      "want": "Serve a model that is bigger than the GPU's memory.",
      "do": "Look at llama.cpp: quantization plus its CPU+GPU hybrid inference.",
      "check": "llama.cpp's README names this case: partial acceleration of models larger than the total VRAM. Check the model still runs at a speed you accept."
    },
    {
      "want": "Serve agents or chats that resend a long shared start.",
      "do": "Look at prefix caching: SGLang's RadixAttention, or vLLM's prefix caching (lesson 5.23). Benchmark both on your traffic.",
      "check": "Requests with the same start reuse cache. Do not say vLLM uses RadixAttention: that is SGLang's design."
    },
    {
      "want": "Check a claim such as \"TensorRT-LLM is less dynamic than vLLM\".",
      "do": "Read the engine's own docs at the release you run. TensorRT-LLM's docs say it does in-flight batching, also called continuous batching.",
      "check": "The claim finds no support in the docs. Claims about who invented continuous batching trace back to Orca."
    },
    {
      "want": "Switch the attention backend in vLLM, or understand SGLang's default.",
      "do": "In vLLM run vllm serve with --attention-backend FLASH_ATTN. In SGLang leave it unset and it picks one for your hardware and model.",
      "check": "The server starts with the backend you named. SGLang's docs describe a best-effort automatic choice."
    },
    {
      "want": "Decide whether to build a new service on an engine.",
      "do": "Check the engine's release date, maintenance status and archive state before choosing. Pin the version you run and keep a benchmark.",
      "check": "TGI's README says maintenance mode and its repository is archived, so it fails this check. Read release notes before any upgrade."
    }
  ]
};
export const DEEPER = [
  {
    "title": "Yu et al., Orca (OSDI 2022), abstract: iteration-level scheduling",
    "url": "https://www.usenix.org/conference/osdi22/presentation/yu",
    "why": "Where continuous batching comes from, an idea the lesson finds in the docs of vLLM, TensorRT-LLM and the llama.cpp server."
  },
  {
    "title": "Kwon et al., PagedAttention (arXiv 2309.06180): default block size 16",
    "url": "https://arxiv.org/abs/2309.06180",
    "why": "The paged KV cache idea that the engines' docs reuse or cite, and the source of the block size the lesson compares across engines."
  },
  {
    "title": "vLLM v0.34.0 docs, attention backends: --attention-backend",
    "url": "https://github.com/vllm-project/vllm/blob/v0.34.0/docs/design/attention_backends.md",
    "why": "The design doc for the swappable attention backends the lesson mentions in one line."
  },
  {
    "title": "SGLang v0.5.23 docs",
    "url": "https://github.com/sgl-project/sglang/tree/v0.5.23/docs",
    "why": "The design docs behind RadixAttention, structured output and backend choice, which the lesson only summarises."
  },
  {
    "title": "TensorRT-LLM v1.3.0 README and docs (20 Nov 2026)",
    "url": "https://github.com/NVIDIA/TensorRT-LLM/tree/v1.3.0",
    "why": "The docs and code the lesson uses for its batching, paged cache and block size claims."
  }
];
