// Lesson 5.17: The engine landscape. Every fact comes from ./math.js; no number is typed here
// (tests/check-landscape.mjs fails if one is).
import { story, quiz, ENGINES, ORDER, HW, SUPPORT, SERVER, SHARED, BLOCKS, ORIGIN, TGI, TRT_ARCH, LLAMA_BITS, QUOTES, SOURCES, CHECKED, fmtDate, runsOn } from './math.js';
import { pill, labelScaleNow } from '../../js/iso.js';
import { asCard } from '../../js/cards.js';
import { WORK, DEEPER } from './math.js';
import { workBox, deeperBox } from '../../js/extras.js';
import { paint } from '../../js/player.js';
import { quizBox, sourcesBox, codeCell } from '../../js/extras.js';
import { t2, card } from '../paged-attention/lesson.js';

const s = story();
const E = ENGINES, metric = (v, tone, sub) => ({ v, tone, sub });
const clean = (q) => q.replace(/\[([^\]]+)\]\([^)]+\)/g, '$1').replace(/\u0060/g, '');   // markdown links and code marks out
const name = (k) => E[k].name, names = (ks) => ks.map(name).join(', ');
const rel = (k) => `${E[k].tag}, ${fmtDate(E[k].date)}`;
const hwList = (k) => Object.keys(SUPPORT[k]).map((h) => `${HW[h]}${SUPPORT[k][h][0] === 'plugin' ? ' (plugin)' : ''}`).join(', ');

// ---------- cards ----------------------------------------------------------------

function place(W, H, inner, hero) {
  const k = labelScaleNow();
  return card(450 - (W * k) / 2, 280 - (H * k) / 2, W, H, inner) + pill(450, 280 - (H * k) / 2 - 36, hero, { hero: true });
}
function textCard(title, lines, hero) {
  const W = 420, H = 44 + lines.length * 26 + 8;
  let inner = t2(14, 26, title, { size: 14, weight: 700 });
  lines.forEach(([txt, bold, cls], i) => { inner += t2(14, 56 + i * 26, txt, { size: 14, weight: bold ? 700 : 400, cls: cls || '' }); });
  return asCard({ kind: 'text', title, lines, hero }, place(W, H, inner, hero));
}
function tableCard(title, cols, rows, hero) {
  const W = 420, H = 44 + (rows.length + 1) * 26 + 6;
  let inner = t2(14, 26, title, { size: 14, weight: 700 });
  cols.forEach(([label, x, anchor]) => { inner += t2(x, 56, label, { size: 14, weight: 700, anchor, cls: 'muted' }); });
  rows.forEach((r, i) => r.forEach((v, j) => { inner += t2(cols[j][1], 82 + i * 26, v, { size: 14, anchor: cols[j][2], weight: j === 0 ? 700 : 400 }); }));
  return asCard({ kind: 'table', title, cols, rows, hero }, place(W, H, inner, hero));
}
// Engines × hardware: a dot where the engine's own docs list it, a ring for a plugin.
const SHORT = { nvidia: 'NVIDIA', amd: 'AMD', intel: 'Intel', apple: 'Apple', cpu: 'CPU', tpu: 'TPU', npu: 'NPU' };
function gridCard(hero) {
  const W = 420, cols = Object.keys(HW), x0 = 136, dx = 43, dy = 26, H = 76 + ORDER.length * dy + 8;
  let inner = t2(14, 26, 'Hardware each engine lists', { size: 14, weight: 700 });
  cols.forEach((h, j) => { inner += t2(x0 + j * dx, 52, SHORT[h], { size: 14, anchor: 'middle', cls: 'muted' }); });
  ORDER.forEach((k, i) => {
    const y = 78 + i * dy;
    inner += t2(14, y, name(k), { size: 14, weight: 700 });
    cols.forEach((h, j) => {
      const c = SUPPORT[k][h], x = x0 + j * dx;
      if (c) inner += `<circle class="dot" cx="${x}" cy="${y - 5}" r="7" fill="${c[0] === 'yes' ? 'var(--c-a)' : 'none'}"/>`;
    });
  });
  inner += t2(14, H - 10, 'filled: listed; ring: plugin; blank: not listed', { size: 14, cls: 'muted' });
  return place(W, H, inner, hero);
}
const releaseTable = () => tableCard(`Latest releases (${CHECKED})`, [['engine', 14, 'start'], ['release', 250, 'end'], ['days ago', 400, 'end']],
  ORDER.map((k) => [name(k), E[k].tag, String(s.ages[k])]), 'five engines, one model file');

// ---------- steps -----------------------------------------------------------------

const card5 = (k, lines, hero) => () => textCard(`${name(k)} ${E[k].tag}`, lines, hero);
const hwText = (k) => `${s.hwNative[k]}${s.hwPlugin[k] ? ` + ${s.hwPlugin[k]} via plugins` : ''} of ${s.hwTotal}`;
const chips = (k, tone = '') => ({ rel: metric(E[k].tag, tone, `${name(k)}, ${fmtDate(E[k].date)}`), age: metric(String(s.ages[k]), tone, 'days since that release'), hw: metric(hwText(k), tone, 'kinds of hardware its docs list') });
const all = { rel: metric(E[s.newest].tag, '', `${name(s.newest)}, the newest release`), age: metric(String(s.ages[s.newest]), '', 'days since the newest release'), hw: metric(String(s.hwTotal), '', 'kinds of hardware compared') };
const tgiChips = { rel: metric('maintenance', 'bad', `TGI, since ${fmtDate(TGI.since)}`), age: metric(String(s.tgiDays), 'bad', 'days in maintenance mode'), hw: metric('—', '', 'not compared') };

const steps = [
  {
    short: 'Many engines', chapter: 'problem', title: 'One model file, many engines',
    body: [
      `<p>Lessons 5.7-5.16 used vLLM. But the same open model can be served by several programs, called inference engines. They share ideas from this track, and differ in where they run and what they are built for.</p>`,
      `<p>This lesson maps five, each described by its own README or docs at its latest release on ${CHECKED}: ${ORDER.map((k) => `${name(k)} (${rel(k)})`).join('; ')}.</p>`,
      `<p>A sixth, Hugging Face's TGI, "${QUOTES.tgiWhat.replace('Text Generation Inference (TGI) is ', '').replace('.', '')}", is now in maintenance mode (step nine).</p>`,
    ],
    callout: { kind: 'insight', text: 'Almost every fact here comes from the engine\'s own pages at a named release; the exceptions (the Orca and PagedAttention papers, GitHub records for TGI) are named where used. Engines change fast: check the release you run.' },
    changes: [['+', `${ORDER.length} engines, newest release ${s.ages[s.newest]} days ago`]], metrics: all, scene: releaseTable,
  },
  {
    short: 'Shared core', chapter: 'concept', title: 'What the serving engines share',
    body: [
      `<p>Two ideas from this track show up across the engines. <b>Continuous batching</b>: new requests join the running batch every step (lesson 5.11). It began with Orca (${ORIGIN.orcaYear}): "${ORIGIN.orca}". vLLM lists "${E.vllm.known[1]}"; TensorRT-LLM's docs: "${SHARED.trtBatching[0]}" llama.cpp's server README lists "${SHARED.llamaMulti[0]}" and "${SHARED.llamaBatching[0]}".</p>`,
      `<p><b>A paged KV cache</b>: memory handed out in blocks (lesson 5.8), the idea of vLLM's paper, which its README cites as "${SHARED.vllmPaper[0].replace('title={', '').replace('}', '')}". TensorRT-LLM's cache manager "${SHARED.trtPaged[0].replace('That cache manager ', '')}" TGI: "${SHARED.tgiKernels[0]}" The saved docs of SGLang, llama.cpp and MLX don't say how they lay out the cache, so this lesson doesn't claim it.</p>`,
      `<p>Block sizes differ: the PagedAttention paper used ${BLOCKS.paper} tokens per block, vLLM's cache config defaults to ${BLOCKS.vllm} (lesson 5.8), TensorRT-LLM's code to ${BLOCKS.trtllm}.</p>`,
    ],
    callout: { kind: 'warn', text: 'Claims you may meet: "TensorRT-LLM is less dynamic than vLLM" (its docs say it batches continuously, so the claim gets no support there); "continuous batching was vLLM\'s idea" (it came from Orca); "vLLM uses RadixAttention" (that is SGLang\'s design, step four).' },
    changes: [['+', 'continuous batching; paged KV cache']], metrics: all,
    scene: () => textCard('Shared ideas, where the docs say so', [
      ['continuous batching', true], ['vLLM, TensorRT-LLM, llama.cpp server', false, 'muted'],
      ['paged KV cache', true], ['vLLM, TensorRT-LLM, TGI', false, 'muted'],
      [`blocks of ${BLOCKS.paper}, ${BLOCKS.trtllm} or ${BLOCKS.vllm} tokens`, false, 'muted'],
    ], 'same ideas, different engines'),
  },
  {
    short: 'vLLM', chapter: 'technique', title: 'vLLM: the general-purpose server',
    body: [
      `<p>"${E.vllm.what}" It was ${clean(E.vllm.from).replace(/^Originally/, 'originally')}. It lists "${E.vllm.known[0]} PagedAttention" and "${E.vllm.known[1]}". Prefix caching means requests that start with the same tokens reuse the cache already computed for that start (lesson 5.23).</p>`,
      `<p>Hardware: "${SUPPORT.vllm.nvidia[1]}" More, including Apple silicon, Google TPUs and NPUs, come as hardware plugins (add-on packages). Its server is an "${SERVER.vllm[0]}". OpenAI-compatible means it accepts requests in the format of OpenAI's API, so client code written for that API can be pointed at it.</p>`,
      `<p>Attention runs through swappable backends (pieces of code that do one job, here the attention maths), chosen automatically or by hand: <code>${QUOTES.vllmBackend.replace('<', '&lt;').replace('>', '&gt;')}</code>.</p>`,
    ],
    callout: { kind: 'tip', text: 'This course uses vLLM because its source is open and the next lessons read it directly: lesson 5.18 starts an engine, lesson 5.19 follows a request through vLLM.' },
    changes: [['+', 'vLLM: many kinds of hardware, OpenAI API']], metrics: chips('vllm'),
    scene: card5('vllm', [['general-purpose LLM serving', true], ['PagedAttention, continuous batching', false], ['prefix caching, chunked prefill', false], [`hardware: ${hwText('vllm')}`, false, 'muted']], 'the general-purpose server'),
  },
  {
    short: 'SGLang', chapter: 'technique', title: 'SGLang: shared prefixes and agents',
    body: [
      `<p>"${E.sglang.what}" ${clean(E.sglang.from)}</p>`,
      `<p>Its signature is RadixAttention: "${E.sglang.known[0]}". "${QUOTES.radix}" So a chat or agent that resends a long shared start reuses its cache. vLLM lists prefix caching too, built a different way (lesson 5.23).</p>`,
      `<p>It also offers structured output, answers forced into a format such as JSON (lesson 5.29): "${E.sglang.known[1]}" It picks an attention backend by itself if you don't: "${QUOTES.sglangAuto}" Its README lists NVIDIA, AMD and Intel GPUs, Google TPUs, Huawei Ascend NPUs, Apple silicon and CPUs: "${SUPPORT.sglang.cpu[1]}"</p>`,
    ],
    callout: { kind: 'warn', text: 'Speedup numbers between engines often come from the engines\' own benchmarks, on their chosen setups. Measure on your model, hardware and traffic (lesson 5.48).' },
    changes: [['+', 'SGLang: RadixAttention, structured output']], metrics: chips('sglang'),
    scene: card5('sglang', [['agentic workloads, large-scale serving', true], ['RadixAttention: prefix reuse', false], ['structured output (lesson 5.29)', false], [`hardware: ${hwText('sglang')}`, false, 'muted']], 'built for shared prefixes'),
  },
  {
    short: 'TensorRT-LLM', chapter: 'technique', title: 'TensorRT-LLM: NVIDIA, tuned to the metal',
    body: [
      `<p>"${E.trtllm.what}" From NVIDIA, it offers custom kernels (small GPU programs hand-tuned for one operation) for common operations such as attention and matrix multiplication, and runtime optimizations such as splitting prefill and decode (lesson 5.41) and speculative decoding (lesson 5.25).</p>`,
      `<p>Its docs list NVIDIA GPU families: ${TRT_ARCH.join(', ')}, and no other hardware. It batches continuously and pages its cache, like vLLM (step two).</p>`,
      `<p>Its server, <code>${SERVER.trtllm[2]}</code>: "${SERVER.trtllm[0].replace(/``/g, '')}". It can run on more than one runtime backend (the code that runs the model); the default is built on PyTorch, and the docs note that the server's profiling ${QUOTES.trtServe.replace('**', '').replace('**', '')}.</p>`,
    ],
    callout: { kind: 'tip', text: 'If every GPU you run is NVIDIA, TensorRT-LLM is worth a benchmark against vLLM and SGLang on your own traffic.' },
    changes: [['+', 'TensorRT-LLM: NVIDIA GPUs, custom kernels']], metrics: chips('trtllm'),
    scene: card5('trtllm', [['NVIDIA GPUs', true], [TRT_ARCH.join(', '), false], ['custom kernels; split prefill/decode', false], [`hardware: ${hwText('trtllm')}`, false, 'muted']], 'NVIDIA, tuned to the metal'),
  },
  {
    short: 'llama.cpp', chapter: 'technique', title: 'llama.cpp: a wide range of hardware, even small',
    body: [
      `<p>"${clean(E.llamacpp.what)}" It is "${E.llamacpp.known[0]}".</p>`,
      `<p>"${QUOTES.apple}"; "${QUOTES.metal}" Its backends, the code for each kind of chip, cover NVIDIA (CUDA), AMD (HIP), Intel (SYCL), Huawei Ascend (CANN) and Apple (Metal); the table in llama.cpp's README pairs each with its devices. On x86 CPUs it uses the AVX instruction sets.</p>`,
      `<p>Two features target small machines: "${E.llamacpp.known[1]}" (quantization: fewer bits per weight, lessons 5.30 to 5.34), and "${E.llamacpp.known[2]}" (VRAM is the GPU's own memory). It launches a server with <code>${SERVER.llamacpp[2]}</code>, which its README labels "${SERVER.llamacpp[0].replace('# ', '')}"; the server's own README, which calls the program llama-server, lists "${SHARED.llamaMulti[0]}" and "${SHARED.llamaBatching[0]}".</p>`,
    ],
    callout: { kind: 'tip', text: 'Lesson 5.37 runs a quantized model on a laptop with llama.cpp and MLX.' },
    changes: [['+', 'llama.cpp: plain C/C++, quantized, CPU+GPU']], metrics: chips('llamacpp'),
    scene: card5('llamacpp', [['minimal setup, wide hardware', true], [`quantized: ${LLAMA_BITS[0]}-bit to ${LLAMA_BITS[1]}-bit`, false], ['CPU+GPU split for big models', false], [`hardware: ${hwText('llamacpp')}`, false, 'muted']], 'a wide range of hardware'),
  },
  {
    short: 'MLX', chapter: 'technique', title: 'MLX: built for Apple silicon',
    body: [
      `<p>"${E.mlx.what}" It is an array library, the layer models are built on; its operations run on the CPU or the GPU "${QUOTES.mlxDevices}" Its key design: "${E.mlx.known[0]} Operations on MLX arrays can be performed on any of the supported device types without transferring data." MLX also has a CUDA backend on Linux.</p>`,
      `<p>For language models there is ${E.mlx.lm.name} (${E.mlx.lm.tag}, ${fmtDate(E.mlx.lm.date)}), built on MLX: "${E.mlx.known[1]}" It can quantize models and upload them to the Hugging Face Hub.</p>`,
      `<p>Its server, <code>${SERVER.mlx[2]}</code>: its API "is intended to be similar to the OpenAI chat API", and "${QUOTES.mlxServer}"</p>`,
    ],
    callout: { kind: 'warn', text: 'Running and fine-tuning models on a Mac is what MLX and mlx-lm are built for. For serving, mlx-lm\'s own server docs say it is not recommended for production, because it only implements basic security checks.' },
    changes: [['+', 'MLX: Apple silicon, shared memory']], metrics: chips('mlx'),
    scene: card5('mlx', [['Apple silicon', true], ['arrays live in shared memory', false], [`${E.mlx.lm.name}: run and fine-tune LLMs`, false], ['its server: not for production', false, 'muted']], 'built for Apple silicon'),
  },
  {
    short: 'Hardware', chapter: 'insight', title: 'Where each one runs',
    body: [
      `<p>Hardware decides first. NVIDIA GPUs: all five (${names(s.byHw.nvidia)}). AMD GPUs: ${names(s.byHw.amd)}. Apple silicon: ${names(s.byHw.apple)} (vLLM through a plugin). Google TPUs: ${names(s.byHw.tpu)} (vLLM through a plugin). NPUs: ${names(s.byHw.npu)} (vLLM through a plugin).</p>`,
      `<p>Then the API: ${names(s.servers.filter((k) => k !== 'mlx'))} start a server that speaks the OpenAI API; mlx-lm's is "intended to be similar" and not for production. SGLang's saved README and docs don't say it, so this lesson doesn't claim it.</p>`,
      `<p>A blank in the grid means "not listed in the saved docs", not "impossible": engines add hardware between releases.</p>`,
    ],
    callout: { kind: 'insight', text: `SGLang lists all ${s.hwTotal} kinds; vLLM lists ${s.hwNative.vllm} directly and ${s.hwPlugin.vllm} more through plugins; llama.cpp ${s.hwNative.llamacpp}; MLX ${s.hwNative.mlx}; TensorRT-LLM's docs list ${s.hwNative.trtllm}, NVIDIA GPUs.` },
    changes: [['+', 'hardware first, then the API']], metrics: all, scene: () => gridCard('hardware decides first'),
  },
  {
    short: 'Change', chapter: 'tradeoff', title: 'Engines come and go',
    body: [
      `<p>"${QUOTES.tgiWhat}" Its README now says "${TGI.maintenance[0]}" The change was merged on ${fmtDate(TGI.since)}, ${s.tgiDays} days before this lesson's sources were checked, and its GitHub repository is now archived.</p>`,
      `<p>It recommends successors itself: "${clean(TGI.recommends[0])}"</p>`,
      `<p>The rest move fast: ${ORDER.map((k) => `${name(k)} ${s.ages[k]}`).join(', ')} days since their latest releases. Pin the version you run, read its release notes before upgrading, and keep a benchmark (lesson 5.48) that tells you when a change helps.</p>`,
    ],
    callout: { kind: 'warn', text: 'Tutorials and comparisons go stale with the engines. Check the release a claim is about before you trust it.' },
    changes: [['+', `TGI: maintenance mode since ${fmtDate(TGI.since)}`]], metrics: tgiChips,
    scene: () => textCard('Hugging Face TGI', [
      ['now in maintenance mode', true], [`since ${fmtDate(TGI.since)}`, false], ['GitHub repository archived', false],
      ['recommends: vLLM, SGLang,', false, 'muted'], ['llama.cpp or MLX', false, 'muted'],
    ], 'pin versions; engines change'),
  },
  {
    short: 'Choose', chapter: 'solution', title: 'Choosing an engine',
    body: [
      `<p>A starting point, built from the hardware lists and each engine's own description (not a ranking): first the hardware (step eight), then the job. Serving many users on NVIDIA GPUs: vLLM, SGLang and TensorRT-LLM all describe serving; benchmark them on your traffic. AMD or Intel GPUs: vLLM, SGLang or llama.cpp. TPUs: SGLang, or vLLM's plugin. NPUs: SGLang, vLLM's plugin or llama.cpp.</p>`,
      `<p>Lots of shared prompt starts (agents, long system prompts): look at prefix caching, SGLang's RadixAttention or vLLM's version (lesson 5.23). A model bigger than your GPU: in the docs saved here, llama.cpp names that case, with quantization and the CPU+GPU split. No GPU at all: llama.cpp, SGLang, vLLM and MLX list CPUs. A Mac on your desk: MLX with ${E.mlx.lm.name}, or llama.cpp; vLLM (plugin) and SGLang also list Apple silicon.</p>`,
      `<p>Whatever you pick, the ideas of this track (batching, the KV cache and its limits, scheduling, queueing) are the vocabulary these engines' docs use; check each engine's own docs for how it applies them.</p>`,
    ],
    callout: { kind: 'next', text: 'Lesson 5.18 starts an engine, sends it requests and reads its metrics.' },
    changes: [['+', 'hardware → job → benchmark']], metrics: all,
    scene: () => textCard('A starting point, not a ranking', [
      ['many users, NVIDIA: vLLM, SGLang, TensorRT-LLM', false], ['AMD, Intel: vLLM, SGLang, llama.cpp', false],
      ['shared prompt starts: prefix caching', false], ['too big for the GPU: llama.cpp', false], ['a Mac on your desk: MLX, llama.cpp', false],
    ], 'hardware, then job, then benchmark'),
  },
  {
    short: 'Recap', chapter: 'recap', title: 'Recap',
    body: [`<ul class="takeaways">
      <li>Continuous batching (from Orca) and a paged KV cache (from vLLM's paper) appear across the serving engines; the docs name them for vLLM, TensorRT-LLM and, for batching, llama.cpp's server.</li>
      <li>vLLM: general-purpose, many kinds of hardware (some via plugins). SGLang: agents and shared prefixes (RadixAttention). TensorRT-LLM: NVIDIA GPUs, custom kernels.</li>
      <li>llama.cpp: minimal setup on a wide range of hardware, quantized, CPU+GPU split. MLX: Apple silicon, shared memory; mlx-lm's server is not for production.</li>
      <li>TGI is in maintenance mode: engines come and go, so pin versions and benchmark.</li>
    </ul>`],
    callout: { kind: 'next', text: 'Next: 5.18 Launch, query and read an engine.' },
    changes: [], metrics: all, scene: () => gridCard('choose by hardware, then by job'),
  },
];

// ---------- extras: engine finder, code, quiz, sources -------------------------

function tryIt(el) {
  el.innerHTML = `
    <h2>Try it: which engines run on your hardware?</h2>
    <p class="lead">From each engine's own docs at its latest release (${CHECKED}). Not listed means not in the saved docs, not impossible; "unstated" means its saved docs don't say.</p>
    <div class="calc">
      <div>
        <label for="e-hw">Your hardware</label>
        <select id="e-hw">${Object.entries(HW).map(([k, v]) => `<option value="${k}">${v}</option>`).join('')}</select>
        <label><input type="checkbox" id="e-api" /> I need an OpenAI-style server</label>
        <div class="out" id="e-out" aria-live="polite"></div>
        <div class="note" id="e-note" aria-live="polite"></div>
      </div>
      <div><svg viewBox="0 0 900 560" id="e-svg" class="stage" role="img" aria-label="Engines that list this hardware"></svg></div>
    </div>`;
  const $ = (id) => el.querySelector('#' + id);
  const update = () => {
    const hw = $('e-hw').value, api = $('e-api').checked;
    const hits = runsOn(hw).filter((k) => !api || SERVER[k]), unknown = api ? runsOn(hw).filter((k) => !SERVER[k]) : [];
    const box = (k, v) => `<div class="metric set"><div class="k">${name(k)} ${E[k].tag}${api ? ': OpenAI-style server' : ''}${SUPPORT[k][hw][0] === 'plugin' ? ' (hardware via plugin)' : ''}</div><div class="v">${v}</div></div>`;
    $('e-out').innerHTML = hits.map((k) => box(k, api ? (k === 'mlx' ? 'not prod.' : 'yes') : SUPPORT[k][hw][0] === 'plugin' ? 'plugin' : 'listed')).join('')
      + unknown.map((k) => box(k, 'unstated')).join('');
    $('e-note').className = hits.length ? 'note' : 'note bad';
    $('e-note').textContent = hits.length ? hits.map((k) => `${name(k)}: ${clean(E[k].what)}`).join(' ') : 'No engine in this lesson lists that combination in its saved docs.';
    paint($('e-svg'), () => textCard(`${HW[hw]}${api ? ', OpenAI-style server' : ''}`, (hits.length ? hits : ['none']).map((k) => [k === 'none' ? 'none listed' : `${name(k)} ${E[k].tag}${SUPPORT[k] && SUPPORT[k][hw] && SUPPORT[k][hw][0] === 'plugin' ? ' (plugin)' : ''}`, k !== 'none']), `${hits.length} of ${ORDER.length} engines`));
  };
  el.addEventListener('input', update);
  el.addEventListener('change', update);
  let timer;
  window.addEventListener('resize', () => { clearTimeout(timer); timer = setTimeout(update, 200); });
  update();
}

export const lesson = {
  id: 'landscape', number: '5.17', track: 'Track 5: Inference engineering', section: 'D. Inside an engine',
  title: 'The engine landscape',
  summary: 'vLLM, SGLang, TensorRT-LLM, llama.cpp and MLX: what each is for, where it runs, and what they all share.',
  minutes: 10, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '5.18 Launch, query and read an engine', nextHref: '#/5.18/1',
  metrics: [{ key: 'rel', label: 'Release' }, { key: 'age', label: 'Days ago' }, { key: 'hw', label: 'Hardware' }],
  legend: [],
  goals: [
    { text: 'What the serving engines share', step: 2 },
    { text: 'What vLLM, SGLang and TensorRT-LLM are each for', step: 3 },
    { text: 'llama.cpp and MLX for small machines and Macs', step: 6 },
    { text: 'Choosing by hardware, then job; why engines come and go', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    tryit: tryIt,
    code: (el) => codeCell(el, new URL('./kv_landscape.py', import.meta.url), 'The hardware table as data: which engines list each kind of hardware, and how old each release is. Change TODAY and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/landscape/math.js'),
  },
};
