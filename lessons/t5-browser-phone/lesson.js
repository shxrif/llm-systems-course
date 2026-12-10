// Lesson 5.37a: a model in the browser and on a phone. Every fact comes from ./math.js; no number is typed here
// (tests/check-t5-browser-phone.mjs fails if one is).
import {
  story, quiz, say, shown, EXPR, FORMULA, CMD, QS, KV_TOK, FILES, WEBLLM_LIST, LIMITS, WASM_INSTANCE_GB, BROWSERS, WEBLLM_TABLE, DISK_GIB, QUOTA, LINKS, SIM, BACKOFF, APPLE, QUAL,
  VERSION, SOURCES, CHECKED, WORK, DEEPER, fmtInt, fmtMs, fmtMB, fmtGB, fmtGiB, fmtS, times, pc, f1, f2,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const qt = (k) => esc(shown(k));
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it runs'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const mid = s.dl.mlc06[1], big = s.dl.big4[1];
const LB = LINKS.map((l) => `${l.mbit} Mbit/s`);
const sims = s.sims;

const steps = [
  {
    short: 'The 503', chapter: 'problem', title: 'The cloud call fails. What can the app still do?',
    body: [
      `<p>The course's service is Qwen3-8B on one H100 with vLLM ${VERSION}. By our floor model (lesson 5.12) one token takes ${fmtMs(s.plain)}, so a reply of ${SIM.reply} tokens takes ${fmtInt(s.cloudGpu)} ms on the GPU. Add a ${SIM.rttMs} ms round trip over the network (our choice) and the user waits about ${fmtInt(s.cloud)} ms.</p>`,
      `<p>Sometimes the call fails. The server answers with status 503 (service unavailable), or the phone has no signal. The last line of defence is a small model that already sits on the user's device: it answers worse and slower, but it answers. The device's reply time in the table below is a placeholder; the simulation step says why.</p>`,
      `<p>Three questions for this lesson. How does a model run inside a web page or on a phone? What limits it there (download, storage, memory, speed)? What does the app give up when it falls back? Everything below is a file size from a model hub, a statement from a vendor's page, or our arithmetic. We ran nothing in a browser or on a phone.</p>`,
    ],
    callout: { kind: 'insight', text: 'A fallback is a smaller model on the user\'s device, used only when the main path fails.' },
    changes: [['+', 'a second place to run the model']], metrics: chips('cloud, then device', `${fmtInt(s.cloud)} ms cloud reply`, 'an answer, not an error'),
    scene: () => tableCard('The two paths (our setup)', [['', 14, 'start'], ['cloud', 240, 'end'], ['device', 406, 'end']], [
      ['model', 'Qwen3-8B', 'Qwen3-0.6B'],
      ['runs on', 'one H100', 'phone or laptop'],
      [`reply, ${SIM.reply} tokens`, `${fmtInt(s.cloud)} ms`, `${fmtInt(s.local)} ms, assumed`],
    ], 'cloud first, device second'),
  },
  {
    short: 'WebGPU', chapter: 'concept', title: 'WebGPU: how a page reaches the GPU',
    body: [
      `<p>A GPU is the chip that does most of a model's arithmetic. <b>WebGPU</b> is the web's way for a page to use it. The W3C specification opens with: "${qt('gpuApi')}" The copy we saved is the ${qt('crd')}, so it is still a draft, not a final standard.</p>`,
      `<p>Who ships it? The Chrome team's post (dated ${EXPR.webdevDate}; support may have moved since) says WebGPU "${qt('shipped')}" The details differ by system. Chrome and Edge: "${qt('chrome')}" On Android: "${qt('chromeAndroid')}" Firefox: "${qt('firefox')}" and "${qt('firefoxMac')}" with more systems in progress. Safari: "${qt('safari')}"</p>`,
      `<p>MDN's page on the same API says: "${qt('mdnLimited')}" Our reading: both pages can be right, because support depends on the browser version, the operating system and the GPU. A page has to ask at run time instead of guessing from the browser's name: test ${raw(CMD.gpu)}, then call ${raw(CMD.adapter)}. MDN's own example does both, and the W3C text says: "${qt('gpuNull')}" So the object can exist and still give no GPU.</p>`,
    ],
    callout: { kind: 'warn', text: 'Test navigator.gpu, then await requestAdapter(). If either is missing or null, serve the cloud path only.' },
    changes: [['+', 'a GPU path in the page']], metrics: chips('browser', `Chrome from ${BROWSERS.chromeDesktop}`, 'GPU speed in a page'),
    scene: () => tableCard('WebGPU, first version (web.dev)', [['system', 14, 'start'], ['version', 406, 'end']], [
      ['Chrome, Edge, desktop', String(BROWSERS.chromeDesktop)],
      ['Chrome, Android', String(BROWSERS.chromeAndroid)],
      ['Firefox, Windows', String(BROWSERS.firefoxWin)],
      ['Firefox, Mac (ARM)', String(BROWSERS.firefoxMac)],
      ['Safari, Apple systems', String(BROWSERS.appleOs)],
    ], 'ask at run time'),
  },
  {
    short: 'Engines', chapter: 'concept', title: 'Three ways to run a model in a page',
    body: [
      `<p>A page runs JavaScript. For heavy work it also runs <b>WebAssembly</b> (WASM): a compact code format, compiled ahead of time, that the browser runs at close to native speed. Three open projects use these two pieces in different ways.</p>`,
      `<p><b>WebLLM</b> compiles each model ahead of time. Its paper says: "${qt('twoArtifacts')}" and "${qt('wasmLib')}" The reason is stated plainly: "${qt('noLibs')}" A <b>kernel</b> is a small GPU program that does one piece of the arithmetic. Our reading: the kernels are generated for each model before the page ever loads, so a model needs its own compiled library. The engine takes the same kind of request as a cloud API (OpenAI-style means the same JSON shape that OpenAI's chat API uses): "${qt('endpoint')}" Our reading: one client function can send to either target. The paper's authors say the engine runs in a worker (a background thread of the page; the main thread is the one that draws the screen and handles clicks) because "${qt('workers')}"</p>`,
      `<p><b>Transformers.js</b> sits on ONNX Runtime (ONNX is a portable model file format; ONNX Runtime is the program that runs such files): "${qt('tjsOnnx')}" On the CPU it is slower: "${qt('tjsCpu')}" To use the GPU you pass ${raw(CMD.tjs)}. Watch the precision (the number format of the weights; q4 means four bits per weight): "${qt('tjsDtype')}" Our arithmetic from the Hub's file sizes: for Qwen3-0.6B the files model.onnx plus model.onnx_data (no suffix in the name, so we cannot tell which precision they hold; we did not open them) are ${fmtGB(FILES.onnxFull.bytes)}, and the file named q4 is ${fmtGB(FILES.onnxQ4.bytes)}, ${times(s.onnxX)} smaller than that largest listing. Our reading: the file names in that repo follow the dtype names, so ${raw(CMD.dtype)} fetches the smaller file. Set it on purpose.</p>`,
      `<p><b>wllama</b> is "${qt('wllamaWhat')}" It loads a GGUF file (the llama.cpp format, lesson 5.37). It has "${qt('wllamaGpu')}" and caches files: "${qt('wllamaOpfs')}" (OPFS is the site's private file folder; the storage step explains it). The official GGUF repo for Qwen3-0.6B lists one file, 8-bit, ${fmtMB(FILES.gguf8.bytes)}.</p>`,
    ],
    callout: { kind: 'tip', text: 'Pick the route by file format and by whether the engine can use the GPU: compiled kernels, ONNX, or llama.cpp.' },
    changes: [['+', 'three engines, three file formats']], metrics: chips('page, worker', 'a compiled library', 'one request shape'),
    scene: () => tableCard('Three routes (their READMEs)', [['engine', 14, 'start'], ['built on', 406, 'end']], [
      ['WebLLM', 'MLC compiler, WebGPU'],
      ['Transformers.js', 'ONNX Runtime'],
      ['wllama', 'llama.cpp in WASM'],
    ], 'three routes into the page'),
  },
  {
    short: 'Native share', chapter: 'concept', title: 'How much of native speed? One measurement',
    body: [
      `<p>The WebLLM paper compares its engine with the same compiler running natively. Setup: "${qt('wlSetup')}" The caption adds: "${qt('wlCaption')}" and "${qt('wlBits')}" The rows: ${WEBLLM_TABLE[0].model}, ${WEBLLM_TABLE[0].web} tokens per second in the browser against ${WEBLLM_TABLE[0].native} native, ${WEBLLM_TABLE[0].kept}%; ${WEBLLM_TABLE[1].model}, ${WEBLLM_TABLE[1].web} against ${WEBLLM_TABLE[1].native}, ${WEBLLM_TABLE[1].kept}%. Our arithmetic gives the same shares (${pc(s.wl[0].ratio, 1)} and ${pc(s.wl[1].ratio, 1)}). The abstract rounds this to "${qt('wlClaim')}"</p>`,
      `<p>What this does not show: one chip, one browser build (Chrome Canary, Google's early test build of Chrome), two models of three to eight billion parameters, no phone. The paper does not say which memory configuration of the M3 Max it used, so we cannot compute a floor for that row.</p>`,
      `<p>Where we can compute one is the laptop of lesson 5.37. The floor is ${FORMULA.floor}. It is the least time one token can take; seen from the other side, it is a ceiling on tokens per second. Apple's page gives ${say('appleSpec')} for the M1 Pro. Our arithmetic: the ${fmtMB(FILES.mlc06.bytes)} WebLLM file for Qwen3-0.6B gives ${f2(s.floorMs)} ms per token, a ceiling of ${f1(s.floorTokS)} tokens per second; the 8B four-bit file of lesson 5.37 gives ${f2(s.floorBigMs)} ms, ${f1(s.floorBigTokS)} tokens per second. These are ceilings, not predictions. No source we found measures Qwen3-0.6B in a browser, so we print no speed for it.</p>`,
    ],
    callout: { kind: 'insight', text: `In the one published test a browser kept between ${pc(s.wl[0].ratio, 1)} and ${pc(s.wl[1].ratio, 1)} of native decode speed; that is one laptop chip, not a promise.` },
    changes: [['+', `${pc(s.wl[0].ratio, 1)} of native, one setup`]], metrics: chips('M3 Max, Chrome Canary', `${WEBLLM_TABLE[0].kept}% of native`, `${pc(s.wl[1].ratio, 1)} for Phi`),
    scene: () => barsCard('Decode speed, tokens/s (paper)', [
      { label: 'Llama native', v: WEBLLM_TABLE[0].native, text: String(WEBLLM_TABLE[0].native), color: COL.own },
      { label: 'Llama browser', v: WEBLLM_TABLE[0].web, text: String(WEBLLM_TABLE[0].web), color: COL.mixed },
      { label: 'Phi native', v: WEBLLM_TABLE[1].native, text: String(WEBLLM_TABLE[1].native), color: COL.own },
      { label: 'Phi browser', v: WEBLLM_TABLE[1].web, text: String(WEBLLM_TABLE[1].web), color: COL.mixed },
    ], `${WEBLLM_TABLE[0].kept}% and ${WEBLLM_TABLE[1].kept}% of native`),
  },
  {
    short: 'First load', chapter: 'concept', title: 'The first load: file size and waiting time',
    body: [
      `<p>The user has none of the weights yet, so the model must be downloaded once. Sizes are the Hub's file listings: the WebLLM four-bit files for Qwen3-0.6B (${fmtMB(FILES.mlc06.bytes)}) and Qwen3-1.7B (${fmtMB(FILES.mlc17.bytes)}), against ${fmtGB(FILES.bf16.bytes)} for the BF16 weights of the small model and ${fmtMB(FILES.big4.bytes)} for the 8B four-bit file of lesson 5.37. These are the weight files only: the compiled WASM library (see the engines step) is a separate download, and we did not record its size, so the real first visit is a little larger.</p>`,
      `<p>Our arithmetic: ${FORMULA.load}. We picked three link speeds, ${LB[0]}, ${LB[1]} and ${LB[2]}; they are examples, not measurements. The small file takes ${fmtS(s.dl.mlc06[0].s)}, ${fmtS(mid.s)} and ${fmtS(s.dl.mlc06[2].s)}. The 8B file takes ${fmtS(s.dl.big4[0].s)}, ${fmtS(big.s)} and ${fmtS(s.dl.big4[2].s)}.</p>`,
      `<p>The WebLLM file is ${times(s.bf16Over)} smaller than the BF16 weights of the same model (our arithmetic from the two listings). Our reading: on the first visit, answer from the cloud and fetch the files in the background, when the page is idle (no request is running), so nobody waits on them. The next visits skip the download, since the browser keeps the files (next step). They still have to be moved into GPU memory. We found no source with that time, so we print none.</p>`,
    ],
    callout: { kind: 'tip', text: 'Answer the first visit from the cloud and download the model in the background, when the page is idle. If it downloads only after the cloud fails, the user waits (see the simulation step).' },
    changes: [['+', 'a one-time download']], metrics: chips('network, once', `${fmtMB(FILES.mlc06.bytes)} file`, `${fmtS(mid.s)} at ${LB[1]}`),
    scene: () => tableCard('Download time (our arithmetic)', [['file', 14, 'start'], [LB[0], 220, 'end'], [LB[1], 314, 'end'], [LB[2], 406, 'end']], [
      ['Qwen3-0.6B', fmtS(s.dl.mlc06[0].s), fmtS(s.dl.mlc06[1].s), fmtS(s.dl.mlc06[2].s)],
      ['Qwen3-1.7B', fmtS(s.dl.mlc17[0].s), fmtS(s.dl.mlc17[1].s), fmtS(s.dl.mlc17[2].s)],
      ['Qwen3-8B', fmtS(s.dl.big4[0].s), fmtS(s.dl.big4[1].s), fmtS(s.dl.big4[2].s)],
    ], 'minutes for big files', 0),
  },
  {
    short: 'Storage', chapter: 'concept', title: 'Where the file stays, and who may delete it',
    body: [
      `<p>A page has three places for big files, per MDN: the <b>Cache API</b> (stored web responses), <b>IndexedDB</b> (a database in the browser) and the <b>origin private file system</b>, OPFS (a private folder for the site). An <b>origin</b> is scheme, host and port, for example https://example.com. WebLLM lets the app choose the backend (the setting is ${raw('AppConfig.cacheBackend')}); in its README's words the default is "${qt('wlCacheDefault')}"</p>`,
      `<p>Data is stored in one of two modes: best-effort (the default; the browser may delete it) or persistent (kept unless the user deletes it); the last paragraph of this step gives the details. How much may one origin store? Per MDN, Chrome and Edge: "${qt('chromeQuota')}" In best-effort mode Firefox takes the smaller of two numbers: "${qt('ffQuota1')}" and "${qt('ffQuota2')}" Once persistent storage is granted: "${qt('ffPersist')}" And in Firefox "${qt('ffPrompt')}" Safari: "${qt('safariQuota')}" and "${qt('safariEmbedded')}" That second line matters for phones: a web view inside another app gets the smaller share. Earlier Safari versions behave differently: "${qt('safariOld')}"</p>`,
      `<p>Our arithmetic for a ${DISK_GIB} GiB disk (an example): Chromium ${fmtGiB(s.quota.chromeGiB)}, the Safari app ${fmtGiB(s.quota.safariGiB)}, an embedded web view ${fmtGiB(s.quota.embeddedGiB)}, Firefox in best-effort mode ${EXPR.quotaFf} = ${fmtGiB(s.quota.firefoxGiB)}. Even that cap holds ${s.quota.copies06} copies of the small file or ${s.quota.copies8} of the 8B four-bit file. Our reading: space is rarely the limit. Deletion is still possible, so the page must check.</p>`,
      `<p>By default the data is "best effort": "${qt('bestEffort')}" It can go when "${qt('evict')}" To ask the browser to keep it: "${qt('persist')}" To see how much room is left: "${qt('estimate')}" A full origin fails with an error: "${qt('quotaErr')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'Do not assume the model is still there. Check for it before you rely on it, and be ready to download it again.' },
    changes: [['+', 'a stored copy that can be evicted']], metrics: chips('browser storage', `${fmtMB(FILES.mlc06.bytes)} kept`, 'no repeat download'),
    scene: () => barsCard(`One site, ${DISK_GIB} GiB disk (GiB)`, [
      { label: 'Chromium', v: s.quota.chromeGiB, text: f1(s.quota.chromeGiB), color: COL.hit },
      { label: 'Safari app', v: s.quota.safariGiB, text: f1(s.quota.safariGiB), color: COL.hit },
      { label: 'Embedded view', v: s.quota.embeddedGiB, text: f1(s.quota.embeddedGiB), color: COL.mixed },
      { label: 'Firefox', v: s.quota.firefoxGiB, text: f1(s.quota.firefoxGiB), color: COL.changed },
    ], 'room is rarely the limit'),
  },
  {
    short: 'Tab memory', chapter: 'concept', title: 'Memory in the tab',
    body: [
      `<p>The file size is not the memory the tab needs. WebLLM's own model list states a number for each model. For Qwen3-0.6B the entry lists ${WEBLLM_LIST.q06.vramMB} MB and, as a separate field, a context window setting of ${fmtInt(WEBLLM_LIST.q06.window)} tokens; the file does not say the MB figure was computed at that window. For Qwen3-1.7B ${WEBLLM_LIST.q17.vramMB} MB; for Qwen3-8B ${WEBLLM_LIST.q8.vramMB} MB. The source says what the flag means: "${qt('wlLow')}" It is set for the first two and not for the 8B model.</p>`,
      `<p>Our reading, taking MB as ${fmtInt(1e6)} bytes (the file does not say): the whole WebLLM file is ${pc(s.weightShare)} of the small model's figure. The conversation's cache is another part. Our arithmetic: ${FORMULA.kv}, which for this model is ${EXPR.kv}; for ${fmtInt(WEBLLM_LIST.q06.window)} tokens that is ${fmtMB(s.kvAtWindow)} (assuming 16-bit values). The listing does not itemise the rest; we assume it is the engine's working buffers.</p>`,
      `<p>The browser also caps single GPU buffers. A storage buffer is the block of GPU memory that holds data such as weights. The W3C draft's defaults: "${qt('limBuffer')}" and "${qt('limBinding')}" A page can ask the adapter for more, and WebLLM's config has a field for it: "${qt('wlBuffer')}" Our arithmetic shows why it matters: the 16-bit output matrix of Qwen3-0.6B (its BF16 form; WebLLM's four-bit file stores it smaller) is ${EXPR.embed} = ${f1(s.embedBf16MiB)} MiB, above both defaults (${s.bufferMiB} MiB per buffer, ${s.bindMiB} MiB per storage binding). How an engine gets around it (smaller storage, or a request for higher limits) is its own choice; the point is that every large matrix is checked against these numbers.</p>`,
      `<p>For the CPU path, wllama states: "${qt('wllamaWasm')}" Larger models are split across several instances (its README, with conditions). We found no browser page that states how much GPU memory one tab may take; the page can only ask the adapter and handle the refusal.</p>`,
    ],
    callout: { kind: 'warn', text: 'Plan for the memory the engine lists, not for the file size, and handle a refusal from the adapter.' },
    changes: [['+', 'weights, cache and buffers in one tab']], metrics: chips('GPU memory of the tab', `${WEBLLM_LIST.q06.vramMB} MB listed`, `${fmtMB(s.kvAtWindow)} of cache`),
    scene: () => barsCard('Memory WebLLM lists (MB)', [
      { label: 'Qwen3-0.6B', v: WEBLLM_LIST.q06.vramMB, text: String(WEBLLM_LIST.q06.vramMB), color: COL.hit },
      { label: 'Qwen3-1.7B', v: WEBLLM_LIST.q17.vramMB, text: String(WEBLLM_LIST.q17.vramMB), color: COL.hit },
      { label: 'Qwen3-8B', v: WEBLLM_LIST.q8.vramMB, text: String(WEBLLM_LIST.q8.vramMB), color: COL.changed },
    ], 'only small ones are low-resource'),
  },
  {
    short: 'Apple', chapter: 'concept', title: 'Phones: what Apple states',
    body: [
      `<p>Apple's framework gives apps the model inside the device: "${qt('appleModel')}" Apple's newsroom says features built on it "${qt('appleOffline')}" The tech report says Apple worked on "${qt('appleEfficiency')}" and that "${qt('appleQuant')}" Also "${qt('appleEmbed')}" and "${qt('appleKv')}" Our reading: that is how it was made small enough for a phone; the report does not say so in those words. Quantization-aware training (QAT) means the model is trained while the low precision is simulated, to recover quality.</p>`,
      `<p>Our arithmetic, ${FORMULA.apple}: ${fmtInt(s.apple.b)} billion parameters at ${APPLE.bits} bits is ${f2(s.apple.gb)} GB. This covers the weights only and is approximate: the report rounds the size ("approximately"), keeps the embedding table at ${APPLE.embedBits} bits, and adapters and the cache come on top. It gives no memory use for a phone.</p>`,
      `<p>Two lines connect to earlier lessons. The report says an operating-system process uses "${qt('appleGuided')}" (lessons 5.29 and 5.28). And the session is tied to the cache: "${qt('appleSession')}" On limits, Apple is direct: "${qt('appleNotChat')}"</p>`,
      `<p>What the pages we saved do not state: the memory bandwidth of any phone, tokens per second on a phone, or the list of devices that can run the model (Apple's developer page is built by script and did not save as text). So we print no phone floor. A phone's number must come from the vendor's own page.</p>`,
    ],
    callout: { kind: 'insight', text: `Apple's model is small (about ${fmtInt(s.apple.b)} billion parameters, ${APPLE.bits} bits per weight) and, in the report's words, not designed as a general chatbot.` },
    changes: [['+', 'a system model, no download by the app']], metrics: chips('phone, Apple chip', `about ${f2(s.apple.gb)} GB, weights`, 'offline, no API cost'),
    scene: () => tableCard('Apple on-device model (tech report)', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['parameters', `about ${fmtInt(s.apple.b)} billion`],
      ['weights', `${APPLE.bits} bits each`],
      ['embedding table', `${APPLE.embedBits} bits each`],
      ['KV cache', `${APPLE.kvBits} bits each`],
      ['weights, about', `${f2(s.apple.gb)} GB`],
    ], `${APPLE.bits} bits per weight`, 4),
  },
  {
    short: 'Google, MLC', chapter: 'concept', title: 'Phones: Gemini Nano, LiteRT and MLC',
    body: [
      `<p>On Android, Google's route is a system service. The Android Gemini Nano page says: "${qt('gnano')}" The model lives in <b>AICore</b>, Android's system service for on-device models: "${qt('gnanoManaged')}" That helps the app and also takes control away. Google's ML Kit page says: "${qt('gnanoVersions')}" and the availability varies with "${qt('mlkitDevices')}" Our reading: the app cannot choose the model, and the same prompt can behave differently across phones.</p>`,
      `<p>The service also protects the battery: "${qt('mlkitQuota')}" The ML Kit page lists error codes. One is for bursts: "${qt('mlkitBusy')}" Its advice is "${qt('mlkitBackoff')}" Another, PER_APP_BATTERY_USE_QUOTA_EXCEEDED, is for a long quota such as a daily limit: "${qt('mlkitBattery')}" A third case is background use: requests "${qt('mlkitBackground')}" and the page's advice is to "${qt('mlkitForeground')}" So: on the busy error, back off and retry a few times; on the long quota, do not retry, fall back; in the background, call only in the foreground or fall back.</p>`,
      `<p>The Gemini Nano page also describes your pattern in reverse: local first, and "${qt('gnanoHybrid')}" Their reason: "${qt('gnanoLimits')}" and "${qt('gnanoSpeed')}" We run cloud first because our cloud model is the stronger one (our choice; either order is a design decision).</p>`,
      `<p>Two open runtimes run on phones as well. LiteRT-LM lists "${qt('litertPlatforms')}" MLC LLM, the compiler behind WebLLM: "${qt('mlcPlatforms')}" with "${qt('mlcIos')}" on iOS and "${qt('mlcAndroid')}" on Android. Neither page gives a phone speed or memory figure that we could use.</p>`,
    ],
    callout: { kind: 'tip', text: `On Android: busy means back off and retry (Google says up to ${BACKOFF.min}-${BACKOFF.max} times); over the long quota or blocked in the background means fall back, with no retry loop.` },
    changes: [['+', 'quota and busy errors to handle']], metrics: chips('phone, system service', `${BACKOFF.min}-${BACKOFF.max} retries on busy`, 'not your model'),
    scene: () => tableCard('What each vendor page states', [['route', 14, 'start'], ['key fact', 406, 'end']], [
      ['Gemini Nano', 'system service, per-app quota'],
      ['LiteRT-LM', 'Android, iOS, web, desktop'],
      ['MLC LLM', 'web, iOS Metal, Android OpenCL'],
      ['Apple', 'in the OS, offline'],
    ], 'phones differ by vendor'),
  },
  {
    short: 'Quality', chapter: 'concept', title: 'What a small model gives up',
    body: [
      `<p>The fallback is not the same model. The Qwen team's report tests both sizes on the same benchmarks. Setup: ${qt('qwenHeader20')} and ${qt('qwenHeader18')}, answers without the thinking mode, scores as printed by the authors.</p>`,
      `<p>${QUAL.map((r) => `${r.task} (${r.label}): ${r.small.toFixed(1)} for Qwen3-0.6B, ${r.big.toFixed(1)} for Qwen3-8B`).join('; ')}.</p>`,
      `<p>Our arithmetic, small score ÷ big score: ${s.qual.map((r) => `${pc(r.ratio)} on ${r.task}`).join(', ')}. Our reading: the gap is smallest on calling tools and following instructions, and by far the largest on code. A fallback that must write code or do long maths will fail more often than one that answers a short question. These are the authors' own results, not ours, and a benchmark is not your traffic: run your own prompts on both models.</p>`,
    ],
    callout: { kind: 'warn', text: 'Tell the user when an answer comes from the smaller model, and keep code and long reasoning on the cloud path.' },
    changes: [['~', 'a weaker model answers']], metrics: chips('device model', `${pc(s.qual[4].ratio)} on code`, `${pc(s.qual[0].ratio)} on knowledge`),
    scene: () => barsCard('Small score as a share of big', s.qual.map((r) => ({ label: { mmlu: 'knowledge', ifeval: 'instructions', math: 'maths', bfcl: 'tools', code: 'code' }[r.key], v: r.ratio, text: pc(r.ratio), color: r.ratio < 0.4 ? COL.changed : COL.mixed })), 'code falls furthest'),
  },
  {
    short: 'The pattern', chapter: 'concept', title: 'Cloud first, device second: a simulation',
    body: [
      `<p>The rule: send to the cloud. If it answers 503, times out, or the device is offline, answer from the local model and label the answer. Do not retry the cloud call in a tight loop (retry limits come in lesson 5.44a; for Android's system model, the Android step gives Google's rule: a bounded retry with backoff on the busy error only), and keep the model downloaded before you need it. One more detail, from the WebLLM README on its service worker: "${qt('wlKilled')}" So the page must be able to start the engine again.</p>`,
      `<p>The simulation (random numbers from the Park-Miller formula, a simple seeded recipe, so the run repeats exactly; standard library only; every setting is our choice). ${fmtInt(SIM.users)} users, ${fmtInt(SIM.perUser)} requests each. The cloud has two states, up and down, with chances ${EXPR.markov}, so a down spell lasts ${fmtInt(s.meanOutage)} requests on average and the cloud is down about ${pc(s.stationary, 1)} of the time. A cloud reply costs ${fmtInt(s.cloud)} ms. A request that finds the cloud down first pays the ${SIM.rttMs} ms round trip of the failed try (we assume the error comes back at once; a timeout would cost more). A local reply of ${SIM.reply} tokens at ${SIM.localTokS} tokens per second costs ${fmtInt(s.local)} ms on top: a placeholder, since no source we found measures this model on a phone or in a browser. The first local reply in a session also loads the model (${fmtInt(SIM.loadMs)} ms, our choice).</p>`,
      `<p>Result, out of ${fmtInt(sims.cloud.n)} requests. Cloud only: ${fmtInt(sims.cloud.failed)} fail (${pc(sims.cloud.failedShare, 1)}). With the model already stored: none fail, ${fmtInt(sims.warm.viaDevice)} are answered by the device, and the mean rises from ${fmtInt(sims.cloud.mean)} ms to ${fmtInt(sims.warm.mean)} ms. The slowest request takes ${fmtInt(sims.warm.max)} ms: the first fallback of a session, which also loads the model. With a cold start (the model downloads at ${SIM.linkMbit} Mbit/s during the outage, ${fmtS(s.dlS)}): the mean is ${fmtInt(sims.cold.mean)} ms and the slowest request takes ${fmtInt(sims.cold.max)} ms. A real outage that also cut the network would make that download impossible, which is why the model must be stored first.</p>`,
    ],
    callout: { kind: 'insight', text: 'The fallback turns errors into slower answers; it only works well if the model was stored before the outage.' },
    changes: [['-', `${fmtInt(sims.cloud.failed)} failed requests`], ['+', `${fmtInt(sims.warm.viaDevice)} slower, smaller answers`]], metrics: chips('client, both targets', `mean ${fmtInt(sims.cloud.mean)} to ${fmtInt(sims.warm.mean)} ms`, `${pc(sims.cloud.failedShare, 1)} errors to none`),
    scene: () => barsCard('Mean latency, ms (our simulation)', [
      { label: 'cloud only', v: sims.cloud.mean, text: fmtInt(sims.cloud.mean), color: COL.own },
      { label: 'cached model', v: sims.warm.mean, text: fmtInt(sims.warm.mean), color: COL.mixed },
      { label: 'cold start', v: sims.cold.mean, text: fmtInt(sims.cold.mean), color: COL.changed },
    ], 'fewer errors, slower answers'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What to ship, in order',
    body: [
      `<p>One: test for WebGPU at load (the object, then the adapter) and serve cloud only where either is missing. Two: pick a small model whose listed memory fits your lowest phone. Three: answer the first visit from the cloud, download the model in the background when the page is idle, and ask for persistent storage (Firefox asks the user). Four: send to the cloud first, fall back on 503, timeout or no network, and do not retry the cloud call in a loop. Five: label the answer, and keep code and long reasoning on the cloud.</p>`,
      `<p>Items two and three apply to a model you ship yourself (a browser engine, LiteRT, MLC). With Apple's framework or Gemini Nano the operating system holds the model, so there is no download or storage step; there, handle the refusals described in the Android step.</p>`,
      `<p>What we did not establish: any speed of any model in a browser or on a phone other than the paper's one row, the memory a phone gives one app, and how long the first load into GPU memory takes. Measure those on the devices you support.</p>`,
      `<p>Next: tensor parallel for serving (lesson 5.38).</p>`,
    ],
    callout: { kind: 'tip', text: 'Store the model before the outage, fall back when the cloud call fails, and say which model answered.' },
    changes: [['+', 'a client that survives a 503']], metrics: chips('browser, phone', 'one download', 'answers during outages'),
    scene: () => textCard('Fallback checklist', [
      'test WebGPU and the adapter',
      'small model, listed memory',
      'download early, keep it',
      'cloud first, then device',
      'label the answer',
    ], 'store it before the outage'),
  },
];

export const lesson = {
  id: 't5-browser-phone', number: '5.37a', track: 'Track 5: Inference engineering', section: 'F. Smaller numbers',
  title: 'A model in the browser and on a phone',
  summary: 'How a small model runs inside a web page (WebGPU) or on a phone, what limits it there (download, storage, memory, speed, quality), and how an app falls back to it when the cloud API fails.',
  minutes: 18, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '5.38 Tensor parallel for serving', nextHref: '#/5.38/1',
  metrics: [{ key: 'where', label: 'Runs' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'How a page reaches the GPU, and three ways to run a model', step: 3 },
    { text: 'What the download, storage and memory limits are', step: 7 },
    { text: 'What phone vendors state, and what they do not', step: 9 },
    { text: 'The cloud-first fallback and what quality it costs', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t5-browser-phone.py', import.meta.url), 'File sizes, download times, the tab\'s cache, storage room, the laptop floor, and the seeded cloud-first simulation. Change the outage chances, the link speed or the local speed and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t5-browser-phone/math.js'),
  },
};
