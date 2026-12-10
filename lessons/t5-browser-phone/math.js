// Lesson 5.37a, "A model in the browser and on a phone": the single source of truth for every fact and number.
// Facts: the saved files under sources/t5-browser-phone/ (README.txt says how each was saved); the Qwen3 report is reused from sources/t7-distil-prune/.
// Nothing here was run on a browser or a phone. File sizes are the Hub's listings; floors, times, shares and the simulation are our arithmetic.
// tests/check-t5-browser-phone.mjs finds every quote below, word for word, in its saved file.
import { fmtInt, SOURCES as SC } from '../chunking/math.js';
import { story as story528 } from '../drafting2/math.js';
import { FILES as LF, MAC, GIB } from '../laptop/math.js';

export { fmtInt, GIB };
export const CHECKED = '10 Dec 2026';
export const VERSION = 'v0.34.0';

// ---- the small model: Qwen3-0.6B (its own config.json and the Hub's parameter count) ---------------------------------------------
export const QS = { params: 751632384, hidden: 1024, vocab: 151936, layers: 28, kvHeads: 8, headDim: 128 };
export const KV_TOK = 2 * QS.kvHeads * QS.headDim * QS.layers * 2;           // BF16 or FP16 keys and values of one token, bytes

// ---- the real files (Hub API listings, bytes; nothing was downloaded) -------------------------------------------------------------
export const FILES = {
  mlc06: { name: 'WebLLM, 4-bit', repo: 'mlc-ai/Qwen3-0.6B-q4f16_1-MLC', bytes: 351517143, hub: 'hf/model-mlc-ai_Qwen3-0.6B-q4f16_1-MLC.json', all: true },
  mlc17: { name: 'WebLLM, 4-bit, 1.7B', repo: 'mlc-ai/Qwen3-1.7B-q4f16_1-MLC', bytes: 984156278, hub: 'hf/model-mlc-ai_Qwen3-1.7B-q4f16_1-MLC.json', all: true },
  onnxQ4: { name: 'ONNX q4', repo: 'onnx-community/Qwen3-0.6B-ONNX', bytes: 919096585, hub: 'hf/model-onnx-community_Qwen3-0.6B-ONNX.json', picks: ['onnx/model_q4.onnx'] },
  onnxFull: { name: 'ONNX, no suffix', repo: 'onnx-community/Qwen3-0.6B-ONNX', bytes: 315088888 + 2090336256, hub: 'hf/model-onnx-community_Qwen3-0.6B-ONNX.json', picks: ['onnx/model.onnx', 'onnx/model.onnx_data'] },
  gguf8: { name: 'GGUF, 8-bit', repo: 'Qwen/Qwen3-0.6B-GGUF', bytes: 639446688, hub: 'hf/model-Qwen_Qwen3-0.6B-GGUF.json', picks: ['Qwen3-0.6B-Q8_0.gguf'] },
  bf16: { name: 'BF16 weights', repo: 'Qwen/Qwen3-0.6B', bytes: 1503300328, hub: '../Qwen_Qwen3-0.6B-api-blobs.json', picks: ['model.safetensors'] },
  big4: { name: 'Qwen3-8B, 4-bit file', bytes: LF.q4.bytes },
  bigBf16: { name: 'Qwen3-8B, BF16', bytes: LF.bf16.bytes },
};

// ---- what WebLLM's own model list says about memory (src/config.ts, commit df83db6): MB as the file prints it, window in tokens ------
export const WEBLLM_LIST = {
  q06: { id: 'Qwen3-0.6B-q4f16_1-MLC', vramMB: 1403.34, window: 4096, low: true },
  q17: { id: 'Qwen3-1.7B-q4f16_1-MLC', vramMB: 2036.66, window: 4096, low: true },
  q8: { id: 'Qwen3-8B-q4f16_1-MLC', vramMB: 5695.78, window: 4096, low: false },
};
// WebGPU's default limits (W3C draft of 16 Nov 2026), bytes
export const LIMITS = { maxBuffer: 268435456, maxStorageBinding: 134217728 };
export const WASM_INSTANCE_GB = 4;                                          // wllama: one wasm instance has 4 GB

// ---- browser versions (web.dev, 25 Nov 2025) ----------------------------------------------------------------------------------------
export const BROWSERS = { chromeDesktop: 113, chromeAndroid: 121, androidMin: 12, firefoxWin: 141, firefoxMac: 145, appleOs: 26 };

// ---- the one measured browser-versus-native row (WebLLM paper, Table 1) --------------------------------------------------------------
export const WEBLLM_TABLE = [
  { model: 'Llama-3.1-8B', web: 41.1, native: 57.7, kept: 71.2 },
  { model: 'Phi-3.5-mini', web: 71.1, native: 89.3, kept: 79.6 },
];

// ---- storage: the share of the disk one origin may fill (MDN, Storage quotas and eviction criteria) ------------------------------------
export const DISK_GIB = 256;                                                // an example disk, our choice
export const QUOTA = { chromePct: 60, firefoxPct: 10, firefoxCapGiB: 10, safariBrowserPct: 60, safariEmbeddedPct: 15, oldSafariGiB: 1 };

// ---- links for the first-load arithmetic: our choices, not measurements ----------------------------------------------------------------
export const LINKS = [{ key: 'slow', label: 'slow link', mbit: 8 }, { key: 'mid', label: 'ordinary link', mbit: 50 }, { key: 'fast', label: 'fast link', mbit: 300 }];

// ---- the laptop floor: only where a vendor publishes the bandwidth ------------------------------------------------------------------------
export const BW_M1PRO = MAC.bwGBs * 1e9;

// ---- Apple's on-device model, as the report states it (rounded in the report: "approximately 3B") -------------------------------------
export const APPLE = { params: 3e9, bits: 2, embedBits: 4, kvBits: 8 };

// ---- what a smaller model gives up: Qwen3 report, non-thinking tables (Table 20 for 0.6B, Table 18 for 8B). Rows copied as printed. ----
const QR = 't7-distil-prune/2505.09388.txt';
export const QUAL = [
  { key: 'mmlu', label: 'MMLU-Redux', task: 'general knowledge quiz', t20: '33.3 67.9 50.7 64.4 44.6 64.4', t18: '61.7 77.8 75.4 80.0 77.3 79.5' },
  { key: 'ifeval', label: 'IFEval strict prompt', task: 'following instructions', t20: '54.5 68.6 42.5 58.2 54.5 68.2', t18: '75.0 80.2 71.2 81.0 81.2 83.0' },
  { key: 'math', label: 'MATH-500', task: 'school maths', t20: '46.4 67.6 55.0 67.2 55.2 73.0', t18: '54.8 85.6 77.6 83.4 84.8 87.4' },
  { key: 'bfcl', label: 'BFCL v3', task: 'calling tools', t20: '16.3 31.3 47.8 50.4 44.1 52.2', t18: '49.6 50.6 55.8 58.7 57.6 60.2' },
  { key: 'code', label: 'LiveCodeBench v5', task: 'writing code', t20: '1.8 10.4 5.3 9.2 3.6 11.6', t18: '10.8 25.7 14.4 21.9 21.3 22.8' },
].map((r) => ({ ...r, small: +r.t20.split(' ')[4], big: +r.t18.split(' ')[5], text20: `${r.label} ${r.t20}`, text18: `${r.label} ${r.t18}` }));

// ---- the cloud-first fallback, simulated (every parameter is our choice; nothing was measured) -------------------------------------
export const RNG = { mul: 48271, mod: 2147483647 };                         // Park-Miller, the same in the Python cell
export const SIM = { seed: 11, users: 100, perUser: 200, pDown: 20, pUp: 500, scale: 10000, rttMs: 150, reply: 60, localTokS: 20, loadMs: 3000, linkMbit: 50 };
export const BACKOFF = { min: 5, max: 10 };                                  // retries Google's page suggests for the BUSY code

const plainS = () => story528().plain;
export const cloudMs = () => SIM.rttMs + Math.round(SIM.reply * plainS() * 1000);
export const localMs = () => Math.round((SIM.reply * 1000) / SIM.localTokS);
export const downloadMs = (bytes, mbit) => Math.floor((bytes * 8 * 1000) / (mbit * 1e6));
const pct = (k, n) => `${((k / n) * 100).toFixed(1)}%`;
export function simulate(mode) {
  const n = SIM.users * SIM.perUser, cloud = cloudMs(), local = localMs(), dl = downloadMs(FILES.mlc06.bytes, SIM.linkMbit);
  let x = SIM.seed, up = true, failed = 0, viaDevice = 0, downReq = 0, outages = 0;
  const lat = [];
  for (let u = 0; u < SIM.users; u++) {
    let loaded = false;
    for (let r = 0; r < SIM.perUser; r++) {
      x = (x * RNG.mul) % RNG.mod;
      const dice = x % SIM.scale;
      if (up) { if (dice < SIM.pDown) { up = false; outages++; } } else if (dice < SIM.pUp) up = true;
      if (up) { lat.push(cloud); continue; }
      downReq++;
      if (mode === 'cloud') { failed++; continue; }
      let ms = SIM.rttMs + local;
      if (!loaded) { ms += SIM.loadMs + (mode === 'cold' ? dl : 0); loaded = true; }
      lat.push(ms); viaDevice++;
    }
  }
  const sorted = [...lat].sort((a, b) => a - b), sum = lat.reduce((a, b) => a + b, 0);
  return { mode, n, served: lat.length, failed, viaDevice, downReq, outages, mean: Math.floor(sum / lat.length), p99: sorted[Math.floor(((sorted.length - 1) * 99) / 100)], max: sorted[sorted.length - 1],
    failedShare: failed / n, deviceShare: viaDevice / n, line: `${mode}: ${fmtInt(lat.length)} of ${fmtInt(n)} answered, ${fmtInt(failed)} failed (${pct(failed, n)}), ${fmtInt(viaDevice)} by the device (${pct(viaDevice, n)}), mean ${fmtInt(Math.floor(sum / lat.length))} ms, p99 ${fmtInt(sorted[Math.floor(((sorted.length - 1) * 99) / 100)])} ms, slowest ${fmtInt(sorted[sorted.length - 1])} ms` };
}

// ---- the story: every derived number ---------------------------------------------------------------------------------------------------
export function story() {
  const plain = plainS(), f = FILES;
  const file = (k) => ({ bytes: f[k].bytes, mb: f[k].bytes / 1e6, gb: f[k].bytes / 1e9, mib: f[k].bytes / 2 ** 20 });
  const files = Object.fromEntries(Object.keys(f).map((k) => [k, file(k)]));
  const dl = Object.fromEntries(['mlc06', 'mlc17', 'big4'].map((k) => [k, LINKS.map((l) => { const sec = (f[k].bytes * 8) / (l.mbit * 1e6); return { ...l, s: sec, min: sec / 60 }; })]));
  const kvAtWindow = (WEBLLM_LIST.q06.window * KV_TOK);
  const wl = WEBLLM_TABLE.map((r) => ({ ...r, ratio: r.web / r.native }));
  const diskBytes = DISK_GIB * GIB, cap = (pct) => (diskBytes * pct) / 100;
  const ffCap = Math.min(cap(QUOTA.firefoxPct), QUOTA.firefoxCapGiB * GIB);
  const quota = { diskGiB: DISK_GIB, chromeGiB: cap(QUOTA.chromePct) / GIB, firefoxGiB: ffCap / GIB, firefoxTenPctGiB: cap(QUOTA.firefoxPct) / GIB, safariGiB: cap(QUOTA.safariBrowserPct) / GIB, embeddedGiB: cap(QUOTA.safariEmbeddedPct) / GIB,
    copies06: Math.floor(ffCap / f.mlc06.bytes), copies8: Math.floor(ffCap / f.big4.bytes) };
  const floorS = f.mlc06.bytes / BW_M1PRO, floorBig = f.big4.bytes / BW_M1PRO;
  const apple = { b: APPLE.params / 1e9, bytes: (APPLE.params * APPLE.bits) / 8, gb: (APPLE.params * APPLE.bits) / 8 / 1e9 };
  const qual = QUAL.map((r) => ({ ...r, ratio: r.small / r.big }));
  const sims = { cloud: simulate('cloud'), warm: simulate('warm'), cold: simulate('cold') };
  const down = sims.cloud.downReq / sims.cloud.n;
  return {
    plain, cloud: cloudMs(), cloudGpu: cloudMs() - SIM.rttMs, local: localMs(), files, bf16Over: f.bf16.bytes / f.mlc06.bytes,
    onnxX: files.onnxFull.bytes / files.onnxQ4.bytes, dl, kvAtWindow, kvMB: kvAtWindow / 1e6, kvMiB: kvAtWindow / 2 ** 20, kvTokKB: KV_TOK / 1000,
    weightShare: f.mlc06.bytes / (WEBLLM_LIST.q06.vramMB * 1e6), wl,
    bufferMiB: LIMITS.maxBuffer / 2 ** 20, bindMiB: LIMITS.maxStorageBinding / 2 ** 20, embedBf16: QS.vocab * QS.hidden * 2, embedBf16MiB: (QS.vocab * QS.hidden * 2) / 2 ** 20,
    quota, floorMs: floorS * 1000, floorTokS: 1 / floorS, floorBigMs: floorBig * 1000, floorBigTokS: 1 / floorBig, bwGBs: MAC.bwGBs,
    apple, qual, sims, down, meanOutage: SIM.scale / SIM.pUp, stationary: SIM.pDown / (SIM.pDown + SIM.pUp),
    dlMs: downloadMs(f.mlc06.bytes, SIM.linkMbit), dlS: downloadMs(f.mlc06.bytes, SIM.linkMbit) / 1000, localS: localMs() / 1000,
    requests: SIM.users * SIM.perUser,
  };
}

// ---- formatting ---------------------------------------------------------------------------------------------------------------------------
export const fmtMs = (s, d = 2) => `${(s * 1000).toFixed(d)} ms`;
export const fmtMB = (b, d = 1) => `${(b / 1e6).toFixed(d)} MB`;
export const fmtGB = (b, d = 2) => `${(b / 1e9).toFixed(d)} GB`;
export const fmtGiB = (g, d = 1) => `${g.toFixed(d)} GiB`;
export const fmtS = (s) => (s >= 100 ? `${(s / 60).toFixed(1)} min` : `${s.toFixed(0)} s`);
export const times = (x, d = 1) => `${x.toFixed(d)}×`;
export const pc = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);

export const CMD = {
  tjs: `device: 'webgpu'`,
  dtype: `dtype: 'q4'`,
  persist: 'navigator.storage.persist()',
  estimate: 'navigator.storage.estimate()',
  gpu: 'navigator.gpu',
  adapter: 'await navigator.gpu.requestAdapter()',
  fallback: 'if cloud returns 503 or the browser is offline: run the local model',
};
export const FORMULA = {
  floor: 'floor = bytes of weights ÷ memory bandwidth',
  load: 'download time = bytes × 8 ÷ link speed in bits per second',
  kv: 'cache per token = 2 × KV heads × head size × layers × 2 bytes',
  apple: 'bytes = parameters × bits per weight ÷ 8',
};
export const EXPR = {
  kv: `2 × ${QS.kvHeads} × ${QS.headDim} × ${QS.layers} × 2 = ${fmtInt(KV_TOK)} bytes`,
  embed: `${fmtInt(QS.vocab)} × ${fmtInt(QS.hidden)} × 2 bytes`,
  quotaFf: `min(${QUOTA.firefoxPct}% of ${DISK_GIB} GiB, ${QUOTA.firefoxCapGiB} GiB)`,
  webdevDate: '25 Nov 2025',
  markov: `${SIM.pDown} in ${fmtInt(SIM.scale)} to go down, ${SIM.pUp} in ${fmtInt(SIM.scale)} to come back`,
};

// ---- quotes: [text, file under sources/] ----
const TB = 't5-browser-phone/';
const W3 = TB + 'w3c-webgpu.txt', WD = TB + 'webdev-webgpu-browsers.txt', WP = TB + 'arxiv-2412.15803.txt', WR = TB + 'webllm-README.md', WC = TB + 'webllm-src-config.ts';
const MQ = TB + 'mdn-storage-quotas.txt', TJ = TB + 'transformersjs-README.md', WL = TB + 'wllama-README.md', AP = TB + 'arxiv-2507.13575.txt', AN = TB + 'apple-newsroom-foundation-models.txt';
const GN = TB + 'android-gemini-nano.txt', MK = TB + 'android-mlkit-genai.txt', LL = TB + 'litert-lm-README.md', ML = TB + 'mlc-llm-README.md', AS = 'local/apple-support-111902.txt';
export const Q = {
  gpuApi: ['WebGPU is an API that exposes the capabilities of GPU hardware for the Web.', W3],
  crd: ['W3C Candidate Recommendation Draft, 16 November 2026', W3],
  limBuffer: ['maxBufferSize | GPUSize64 | maximum | 268435456 bytes (256 MiB)', W3],
  limBinding: ['maxStorageBufferBindingSize | GPUSize64 | maximum | 134217728 bytes (128 MiB)', W3],
  shipped: ['is officially supported across Chrome, Edge, Firefox, and Safari.', WD],
  chrome: ['WebGPU is available on Windows (with Direct3D 12), macOS, and ChromeOS starting with Chrome and Edge version 113.', WD],
  chromeAndroid: ['Support for Android was added in Chrome version 121 for devices running at least Android 12, and with Qualcomm/ARM GPUs.', WD],
  firefox: ['WebGPU is available on Windows as of Firefox 141.', WD],
  firefoxMac: ['WebGPU is available in macOS Tahoe 26 on ARM64 machines, as of Firefox 145.', WD],
  firefoxTodo: ['Support for Linux, Android, and Intel-based Macs is in progress.', WD],
  safari: ['WebGPU is available in macOS Tahoe 26, iOS 26, iPadOS 26, and visionOS 26.', WD],
  mdnLimited: ['This feature is not Baseline because it does not work in some of the most widely-used browsers.', TB + 'mdn-webgpu-api.txt'],
  noLibs: ['unlike native backends such as CUDA, WebGPU does not have accelerated GPU libraries for common kernels.', WP],
  twoArtifacts: ['MLC-LLM converts open-source models into two artifacts: converted weights and a WASM library.', WP],
  wasmLib: ['The WASM library contains both WebGPU kernels and non-kernel functions in WebAssembly.', WP],
  aheadOfTime: ['the models that WebLLM loads in are compiled ahead-of-time and hosted online.', WP],
  workers: ['LLM workloads are computationally heavy and can block the UI if run on the main thread.', WP],
  endpoint: ['The engine loads an LLM when specified, consumes an OpenAI-style request at any time, and streams back output in an OpenAI-style response', WP],
  wlClaim: ['WebLLM can retain up to 80% native performance on the same device', WP],
  wlRows: ['Llama-3.1-8B | 41.1 | 57.7 | 71.2% | Phi-3.5-mini (3.8B) | 71.1 | 89.3 | 79.6%', WP],
  wlSetup: ['We evaluate WebLLM by comparing it against MLC-LLM on the same Apple MacBook Pro M3 Max.', WP],
  wlCaption: ['Decoding throughput comparison between WebLLM (v0.2.75) and MLC-LLM (commit d23d6f5). WebLLM is evaluated in Chrome Canary 133.0.6870.0 (arm64).', WP],
  wlBits: ['Table 1 reports decoding throughput in tokens/s for 4-bit quantized models.', WP],
  wlCache: ['WebLLM supports four cache backends through `AppConfig.cacheBackend`:', WR],
  wlCacheDefault: ['browser [Cache API](https://developer.mozilla.org/en-US/docs/Web/API/Cache) (default).', WR],
  wlKilled: ["Service Worker's life cycle is managed by the browser and can be killed any time without notifying the webapp.", WR],
  wlLow: ['@param low_resource_required: whether the model can run on limited devices (e.g. Android phone).', WC],
  wlBuffer: ['@param buffer_size_required_bytes: required `maxStorageBufferBindingSize`, different for each device.', WC],
  wlQ06: ['model_id: "Qwen3-0.6B-q4f16_1-MLC", model_lib: modelLibURLPrefix + modelVersion + "/Qwen3-0.6B-q4f16_1_cs1k-webgpu.wasm", vram_required_MB: 1403.34, low_resource_required: true, overrides: { context_window_size: 4096,', WC],
  wlQ17: ['model_id: "Qwen3-1.7B-q4f16_1-MLC", model_lib: modelLibURLPrefix + modelVersion + "/Qwen3-1.7B-q4f16_1_cs1k-webgpu.wasm", vram_required_MB: 2036.66, low_resource_required: true, overrides: { context_window_size: 4096,', WC],
  wlQ8: ['model_id: "Qwen3-8B-q4f16_1-MLC", model_lib: modelLibURLPrefix + modelVersion + "/Qwen3-8B-q4f16_1_cs1k-webgpu.wasm", vram_required_MB: 5695.78, low_resource_required: false, overrides: { context_window_size: 4096,', WC],
  tjsOnnx: ['Transformers.js uses [ONNX Runtime](https://onnxruntime.ai/) to run models in the browser.', TJ],
  tjsCpu: ['By default, when running in the browser, the model will be run on your CPU (via WASM).', TJ],
  tjsDtype: ['typical choices include `"fp32"` (default for WebGPU), `"fp16"`, `"q8"` (default for WASM), and `"q4"`.', TJ],
  wllamaWhat: ['WebAssembly binding for [llama.cpp](https://github.com/ggerganov/llama.cpp)', WL],
  wllamaGpu: ['WebGPU support, with CPU + WebGPU for models that do not fit in the GPU', WL],
  wllamaOpfs: ['Models are cached in OPFS: fast loading, downloads over multiple connections that resume when interrupted', WL],
  wllamaWasm: ['One wasm instance has 4GB of memory.', WL],
  mlcPlatforms: ['MLCEngine provides OpenAI-compatible API available through REST server, python, javascript, iOS, Android, all backed by the same engine and compiler that we keep improving', ML],
  mlcIos: ['Metal on Apple A-series GPU', ML],
  mlcAndroid: ['OpenCL on Adreno GPU', ML],
  chromeQuota: ['an origin can store up to 60% of the total disk size in both persistent and best-effort modes.', MQ],
  ffQuota1: ['10% of the total disk size where the profile of the user is stored.', MQ],
  ffQuota2: ['Or 10 GiB, which is the group limit that Firefox applies to all origins that are part of the same site.', MQ],
  safariQuota: ['For WebKit-based browser apps, each origin can store up to around 60% of total disk.', MQ],
  safariEmbedded: ['For other WebKit-based apps that embed web content, each origin can store up to around 15% of total disk.', MQ],
  safariOld: ['In earlier versions of Safari, an origin is given an initial 1 GiB quota.', MQ],
  bestEffort: ['Best-effort data persists as long as the origin is below its quota, the device has enough storage space', MQ],
  evict: ['When the device is running low on storage space, also known as storage pressure.', MQ],
  quotaErr: ['fails with a QuotaExceededError exception.', MQ],
  persist: ['they can do so by using the navigator.storage.persist() method of the Storage API.', MQ],
  estimate: ['with the navigator.storage.estimate() method of the Storage API.', MQ],
  appleSpec: ['200GB/s memory bandwidth', AS],
  appleModel: ['with the approximately 3B parameter on-device language model.', AP],
  appleQuant: ['we compressed the on-device model to 2 bits-per-weight using Quantization-Aware-Training (QAT)', AP],
  appleEmbed: ['we quantized the embedding table to 4 bits per weight', AP],
  appleKv: ['We also quantized the KV-cache to 8 bits per weight', AP],
  appleNotChat: ['it is not designed to be a chatbot for general world knowledge.', AP],
  appleGuided: ['implementations of constrained decoding and speculative decoding to boost inference speed', AP],
  appleSession: ['Filling the KV cache can introduce latency, so the framework is built to prevent developers from unintentionally invalidating it.', AP],
  appleOffline: ['are available offline, all while using AI inference that is free of cost.', AN],
  gnano: ['Gemini Nano lets you deliver rich generative AI experiences without needing a network connection or sending data to the cloud.', GN],
  gnanoSpeed: ['While this removes network latency, inference speed depends on device hardware.', GN],
  gnanoLimits: ['it has on-device constraints such as token limits, device hardware limitations, and model capability boundaries.', GN],
  gnanoManaged: ['AICore manages the distribution of Gemini Nano and handles future updates.', GN],
  gnanoHybrid: ['Automatically route requests to Gemini Flash or Gemini Pro models in the cloud when Gemini Nano is unavailable or unsupported', GN],
  gnanoVersions: ['Different versions of Gemini Nano may return different output from the same prompt.', MK],
  mlkitDevices: ['RAM configuration, OS version, and AICore update status.', MK],
  mlkitQuota: ['AICore enforces a per-app inference quota to protect battery life and device health.', MK],
  mlkitBusy: ['ErrorCode.BUSY: Your app sent too many requests in a short period or concurrent requests are contending for AICore.', MK],
  mlkitBackoff: ['use exponential backoff (for example, doubling the duration each time) and retry up to 5-10 times.', MK],
  mlkitBattery: ['Pause non-essential requests until e.retryDelay elapses, or for one hour if e.retryDelay is Duration.ZERO, and fall back to alternative behavior.', MK],
  mlkitForeground: ['limit those calls to active foreground user interactions or fall back to processing outside AICore.', MK],
  gpuNull: ['requestAdapter may resolve with null if no suitable adapters are found.', W3],
  ffPersist: ['Origins for which persistent storage has been granted can store up to 50% of the total disk size, capped at 8 TiB, and are not subject to the group limit.', MQ],
  ffPrompt: ['In Firefox, when a site chooses to use persistent storage, the user is notified with a UI popup that their permission is requested.', MQ],
  appleEfficiency: ['increasing inference efficiency and reducing power consumption of our on-device and Private Cloud Compute (PCC) server models', AP],
  mlkitBackground: ['may be blocked by AICore and throw GenAiException with ErrorCode.BACKGROUND_USE_BLOCKED.', MK],
  litertPlatforms: ['Android, iOS, Web, Desktop, and IoT (e.g. Raspberry Pi).', LL],
  ...Object.fromEntries(QUAL.flatMap((r) => [[`q20_${r.key}`, [r.text20, QR]], [`q18_${r.key}`, [r.text18, QR]]])),
  qwenHeader20: ['Table 20: Comparison among Qwen3-1.7B / Qwen3-0.6B (Non-thinking)', QR],
  qwenHeader18: ['Table 18: Comparison among Qwen3-8B / Qwen3-4B (Non-thinking)', QR],
};
export const say = (k) => Q[k][0];
// a quote as the reader sees it: markdown link syntax and backticks dropped (the saved source keeps them)
export const shown = (k) => say(k).replace(/\[([^\]]+)\]\([^)]*\)/g, (_m, t) => t).replace(/`/g, '');

const GH = (o, r, sha, p) => `https://github.com/${o}/${r}/blob/${sha}/${p}`;
export const SOURCES = {
  webgpuSpec: { label: 'W3C, WebGPU, Candidate Recommendation Draft of 16 November 2026', url: 'https://www.w3.org/TR/webgpu/' },
  webdev: { label: 'web.dev, WebGPU is now supported in major browsers (25 Nov 2025)', url: 'https://web.dev/blog/webgpu-supported-major-browsers' },
  mdnWebgpu: { label: 'MDN, WebGPU API', url: 'https://developer.mozilla.org/en-US/docs/Web/API/WebGPU_API' },
  webllmPaper: { label: 'Ruan et al., WebLLM: A High-Performance In-Browser LLM Inference Engine (arXiv 2412.15803, v2 of 13 Apr 2026), Table 1', url: 'https://arxiv.org/abs/2412.15803' },
  webllmConfig: { label: 'WebLLM source at commit df83db6: src/config.ts (the prebuilt model list)', url: GH('mlc-ai', 'web-llm', 'df83db6cb05bd78daf0cb1afd8c5da550c4a7c6e', 'src/config.ts') },
  webllmReadme: { label: 'WebLLM README at commit df83db6 (cache backends, service worker)', url: GH('mlc-ai', 'web-llm', 'df83db6cb05bd78daf0cb1afd8c5da550c4a7c6e', 'README.md') },
  tjs: { label: 'Transformers.js README at commit 4b82933 (ONNX Runtime, WebGPU device, dtype)', url: GH('huggingface', 'transformers.js', '4b8293375878a1032e2fc7ee30739925eca3eca1', 'README.md') },
  wllama: { label: 'wllama README at commit 2a188bc (llama.cpp in WebAssembly)', url: GH('ngxson', 'wllama', '2a188bcb40e115973c119605589a3f97c6048220', 'README.md') },
  mlcllm: { label: 'MLC LLM README at commit ca62748 (web, iOS, Android)', url: GH('mlc-ai', 'mlc-llm', 'ca6274826acda36fc87c9f40218a8819318ff6bb', 'README.md') },
  mdnStorage: { label: 'MDN, Storage quotas and eviction criteria', url: 'https://developer.mozilla.org/en-US/docs/Web/API/Storage_API/Storage_quotas_and_eviction_criteria' },
  appleReport: { label: 'Apple, Apple Intelligence Foundation Language Models Tech Report 2025 (arXiv 2507.13575)', url: 'https://arxiv.org/abs/2507.13575' },
  appleNews: { label: 'Apple Newsroom, Apple’s Foundation Models framework unlocks new intelligent app experiences (Sep 2025)', url: 'https://www.apple.com/newsroom/2025/09/apples-foundation-models-framework-unlocks-new-intelligent-app-experiences/' },
  appleSpec: SC.apple || { label: 'Apple: MacBook Pro (14-inch, 2021) technical specifications', url: 'https://support.apple.com/en-us/111902' },
  geminiNano: { label: 'Android Developers, Gemini Nano', url: 'https://developer.android.com/ai/gemini-nano' },
  mlkitGenai: { label: 'Google, ML Kit GenAI APIs (device support, quota, background use)', url: 'https://developers.google.com/ml-kit/genai' },
  litert: { label: 'Google, LiteRT and LiteRT-LM (README at commit cf8833f)', url: 'https://ai.google.dev/edge/litert' },
  qwen3: { label: 'Qwen Team, Qwen3 Technical Report (arXiv 2505.09388), Tables 18 and 20', url: 'https://arxiv.org/abs/2505.09388' },
  qwen3Config: { label: 'Hugging Face: Qwen/Qwen3-0.6B, config.json (layers, KV heads, head size, hidden size, vocabulary)', url: 'https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json' },
  hubMlc: { label: 'Hugging Face Hub: mlc-ai/Qwen3-0.6B-q4f16_1-MLC (file listing)', url: 'https://huggingface.co/mlc-ai/Qwen3-0.6B-q4f16_1-MLC' },
};

export const WORK = {
  lead: 'Use this when your app calls a hosted model and you want it to keep working, with a smaller answer, when the call fails.',
  rows: [
    { want: 'Know whether a visitor can run a model at all.', do: 'Test for the WebGPU object, then ask it for an adapter (the handle to the GPU), before you offer the local model. Ask the adapter for its limits before you load.', check: 'Open your page in each browser you support and log the result. Treat a missing object, or an adapter request that returns nothing, as "cloud only", not as an error.' },
    { want: 'Pick a model file that fits a phone.', do: 'Start from the engine\'s own list of small models and read the memory it states for each.', check: 'Compare that memory with what your lowest-end test phone can give one tab; leave the model out for devices below it.' },
    { want: 'Avoid the long first wait.', do: 'Answer the first visit from the cloud, download the model in the background when the page is idle, ask the browser to keep it (Firefox asks the user), and check how much room is left before you start.', check: 'Clear the site data, load the page on a slow link, and time how long until the local model can answer.' },
    { want: 'Switch to the local model at the right moment.', do: 'Send to the cloud first. On a server error, a timeout or no connection, answer from the local model, and say in the interface that the answer comes from a smaller one. Do not retry the cloud call in a loop. On the Android system model, back off and retry only on its busy error; on its long-quota error, fall back at once.', check: 'Block the API address in your browser tools and send one request. A reply must arrive from the local model.' },
    { want: 'Know what quality you lose.', do: 'Run your own prompts through both models and compare the answers by hand.', check: 'Keep tasks that need tools, maths or code on the cloud, and let the local model answer the short, simple ones.' },
  ],
};

export const DEEPER = [
  { title: 'The WebLLM paper', url: SOURCES.webllmPaper.url, why: 'The design of an in-browser engine: workers, WebAssembly, compiled WebGPU kernels, and the one table that compares it with a native run.' },
  { title: 'MDN: storage quotas and eviction', url: SOURCES.mdnStorage.url, why: 'How much each browser lets a site store, when it may delete it, and how to ask for the data to be kept.' },
  { title: 'Apple\'s foundation model report', url: SOURCES.appleReport.url, why: 'How Apple made a model of about three billion parameters small enough for a phone, and what the framework around it does.' },
  { title: 'Android: Gemini Nano', url: SOURCES.geminiNano.url, why: 'How the system service runs the model, what the app does not control, and the hybrid route back to the cloud.' },
];

export function quiz() {
  const s = story(), a = s.sims;
  return [
    { q: 'You want to run Qwen3-0.6B in a web page. What must exist on the visitor\'s side, and which part is slowest to fix?',
      a: `A browser that offers WebGPU (or a slower CPU path), room to store the file (${fmtMB(FILES.mlc06.bytes)} in WebLLM's four-bit form), and the file itself. The download is the slow one: ${fmtS(s.dl.mlc06[1].s)} on an ordinary ${LINKS[1].mbit} Mbit/s link (our arithmetic).` },
    { q: `The WebLLM paper reports ${WEBLLM_TABLE[0].kept}% for Llama-3.1-8B. Of what?`,
      a: `Of the decoding speed of MLC-LLM running natively on the same MacBook Pro M3 Max: ${WEBLLM_TABLE[0].web} against ${WEBLLM_TABLE[0].native} tokens per second, four-bit weights, Chrome Canary. It is one chip, two models, and says nothing about phones.` },
    { q: 'Why is the size of the model file not the memory the tab needs?',
      a: `The file is stored once; our reading is that the tab needs the weights plus the cache for the conversation plus the engine's own buffers. WebLLM's list gives ${WEBLLM_LIST.q06.vramMB} MB for Qwen3-0.6B with a separate ${fmtInt(WEBLLM_LIST.q06.window)}-token window setting, against a ${fmtMB(FILES.mlc06.bytes)} file. Our reading: the rest is the engine's own buffers; the file does not say so, and does not say the figure was computed at that window.` },
    { q: 'The pages we saved give no memory bandwidth for any phone. What does that do to our floor formula?',
      a: `We cannot fill in the bandwidth, so we do not print a phone floor. The formula (${FORMULA.floor}) needs a published bandwidth; we only used the laptop's ${MAC.bwGBs} GB/s from Apple's own spec page.` },
    { q: `In our simulation the cloud is down for about ${pc(s.down, 1)} of requests. What does the fallback change, and what does it cost?`,
      a: `With no fallback, ${fmtInt(a.cloud.failed)} of ${fmtInt(a.cloud.n)} requests fail. With a cached local model all of them are answered, ${fmtInt(a.warm.viaDevice)} by the device, but those answers are slower (${fmtInt(s.local)} ms for the reply alone, against ${fmtInt(s.cloud)} ms from the cloud in our setup) and come from a smaller model.` },
  ];
}
