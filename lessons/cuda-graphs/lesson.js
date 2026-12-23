// Lesson 5.21: CUDA graphs and compile. Every fact comes from ./math.js; no number is typed here
// (tests/check-graphs.mjs fails if one is).
import {
  story, quiz, dispatch, say, VERSION, GPU_CLASSES, BIG_GPU, GRAY, MASKRCNN, BERT, HF, PAD_EXAMPLE, PROMPT_EXAMPLE, TRY,
  SMALL_STEP, BIG_STEP, SWITCH, FIRST_SIZES, DEFAULT_CEILING, SOURCES, CHECKED, fmtInt, fmtMs, pct, f1,
} from './math.js';
import { pill, labelScaleNow } from '../../js/iso.js';
import { asCard } from '../../js/cards.js';
import { WORK, DEEPER } from './math.js';
import { workBox, deeperBox } from '../../js/extras.js';
import { paint } from '../../js/player.js';
import { codeCell, quizBox, sourcesBox } from '../../js/extras.js';
import { t2, card } from '../paged-attention/lesson.js';

const s = story(), h100 = GPU_CLASSES.h100, other = GPU_CLASSES.other;
const metric = (v, tone, sub) => ({ v, tone, sub });
const esc = (x) => x.replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const us = (x) => `${f1(x)} µs`;
const biggest = s.sizes[s.sizes.length - 1];
const [d1, d3, d50, d257, d513] = s.decodes;          // the decode examples, in math.js order
const m520 = s.mixed520, busy = s.busy, pw = s.pw520, pr = s.prompt;

// ---------- cards ----------------------------------------------------------------

function place(W, H, inner, hero) {
  const k = labelScaleNow();
  return card(450 - (W * k) / 2, 280 - (H * k) / 2, W, H, inner) + pill(450, 280 - (H * k) / 2 - 36, hero, { hero: true });
}
function textCard(title, lines, hero) {
  const W = 420, H = 44 + lines.length * 26 + 8;
  let inner = t2(14, 26, title, { size: 14, weight: 700 });
  lines.forEach((txt, i) => { inner += t2(14, 56 + i * 26, txt, { size: 14, cls: i ? 'muted' : '' }); });
  return asCard({ kind: 'text', title, lines, hero }, place(W, H, inner, hero));
}
function tableCard(title, cols, rows, hero) {
  const W = 420, H = 44 + (rows.length + 1) * 26 + 6;
  let inner = t2(14, 26, title, { size: 14, weight: 700 });
  cols.forEach(([label, x, anchor]) => { inner += t2(x, 56, label, { size: 14, weight: 700, anchor, cls: 'muted' }); });
  rows.forEach((r, i) => r.forEach((v, j) => { inner += t2(cols[j][1], 82 + i * 26, v, { size: 14, anchor: cols[j][2], weight: j === 0 ? 700 : 400 }); }));
  return asCard({ kind: 'table', title, cols, rows, hero }, place(W, H, inner, hero));
}
function barsCard(title, items, hero, x1 = 330) {
  const W = 420, H = 44 + items.length * 40 + 6, x0 = 150, most = Math.max(...items.map((x) => x.v));
  let inner = t2(14, 26, title, { size: 14, weight: 700 });
  items.forEach((x, i) => {
    const y = 48 + i * 40, w = Math.max(2, ((x1 - x0) * x.v) / most);
    inner += t2(14, y + 18, x.label, { size: 14 });
    inner += `<rect class="bar" x="${x0}" y="${y + 4}" width="${w.toFixed(1)}" height="18" rx="3" fill="${x.color}"/>` + t2(x0 + w + 8, y + 18, x.text, { size: 14, weight: 700 });
  });
  return asCard({ kind: 'bars', title, items, hero }, place(W, H, inner, hero));
}
// Gray's test, to scale: kernels launched one by one (the GPU waits for each launch), and one graph.
function timelineCard(hero) {
  const W = 420, H = 172, x0 = 92, span = 300, n = GRAY.kernels / 5, scale = span / (n * GRAY.streamUs);
  let inner = t2(14, 26, `${GRAY.gpu}, kernels of ${us(GRAY.kernelUs)}, to scale`, { size: 14, weight: 700 });
  const row = (y, label, slot) => {
    inner += t2(14, y + 14, label, { size: 14, cls: 'muted' });
    for (let i = 0; i < n; i++) inner += `<rect x="${(x0 + i * slot * scale).toFixed(1)}" y="${y}" width="${(GRAY.kernelUs * scale).toFixed(1)}" height="18" rx="2" fill="var(--c-a)" class="bar"/>`;
  };
  row(48, 'launches', GRAY.streamUs); row(86, 'graph', GRAY.graphUs);
  inner += t2(14, 134, `launches: a kernel every ${us(GRAY.streamUs)}`, { size: 14 });
  inner += t2(14, 158, `graph: a kernel every ${us(GRAY.graphUs)}`, { size: 14 });
  return place(W, H, inner, hero);
}
// The captured sizes as ticks from the first to the largest.
function stripCard(hero) {
  const W = 420, H = 150, x0 = 20, x1 = 400, y = 70, at = (n) => x0 + ((x1 - x0) * n) / biggest;
  let inner = t2(14, 26, `${s.count} sizes (tokens or requests), ${h100.label}`, { size: 14, weight: 700 });
  inner += `<line x1="${x0}" y1="${y}" x2="${x1}" y2="${y}" class="bar"/>`;
  s.sizes.forEach((n) => { inner += `<rect x="${(at(n) - 1).toFixed(1)}" y="${y - 12}" width="2" height="24" fill="var(--c-a)"/>`; });
  inner += t2(x0, y + 38, String(FIRST_SIZES[0]), { size: 14, cls: 'muted' }) + t2(at(SWITCH), y + 38, fmtInt(SWITCH), { size: 14, anchor: 'middle', cls: 'muted' }) + t2(x1, y + 38, fmtInt(biggest), { size: 14, anchor: 'end', cls: 'muted' });
  inner += t2(x0, H - 10, `every ${SMALL_STEP} below ${SWITCH}, every ${BIG_STEP} above`, { size: 14 });
  return place(W, H, inner, hero);
}
// A piecewise graph: compiled pieces replayed as graphs, attention run eagerly between them.
function piecesCard(hero) {
  const W = 420, H = 150, parts = ['graph', 'attn', 'graph', 'attn', 'graph'], bw = 70, gap = 8;
  const x0 = 14 + (W - 28 - parts.length * bw - (parts.length - 1) * gap) / 2;
  let inner = t2(14, 26, 'One forward pass, piecewise', { size: 14, weight: 700 });
  parts.forEach((part, i) => {
    const x = x0 + i * (bw + gap), on = part === 'graph';
    inner += `<rect x="${x.toFixed(1)}" y="44" width="${bw}" height="44" rx="6" class="bar" fill="${on ? 'var(--c-a)' : 'none'}"/>`;
    inner += t2(x + bw / 2, 72, part, { size: 14, anchor: 'middle', weight: 700, cls: on ? 'num' : '' });
  });
  inner += t2(14, 116, 'graph: a compiled piece, replayed', { size: 14 }) + t2(14, 140, 'attn: attention, run eagerly', { size: 14, cls: 'muted' });
  return place(W, H, inner, hero);
}

// ---------- steps -----------------------------------------------------------------

const chips = (graph, size, pad) => ({
  graph: metric(graph, '', 'how the step runs'),
  size: metric(size, '', 'graph size used'),
  pad: metric(pad, '', 'padding tokens'),
});
const none = chips('—', '—', '—');
const decodeRows = s.decodes.map((x) => [fmtInt(x.n), x.mode, x.size ? fmtInt(x.size) : '—', x.size ? `${x.pad} (${pct(x.share)})` : '—']);

const steps = [
  {
    short: 'The gaps', chapter: 'problem', title: 'The GPU waits for the CPU',
    body: [
      `<p>Every step of a model is many small GPU programs, called kernels, and the CPU launches each one (lesson 5.20 ended on this). A launch does not wait for the kernel to run: "${say('asyncGpu')}" (PyTorch's docs). The queue of GPU work is called a stream, and the GPU runs it in order.</p>`,
      `<p>Each launch still costs the CPU time. NVIDIA's CUDA guide, where the host means the CPU: "${say('hostSetup')}" For a long kernel that cost hides behind the work. For a short one it does not: "${say('shortKernel')}"</p>`,
      `<p>When the CPU cannot launch kernels as fast as the GPU finishes them, the queue runs dry. PyTorch's blog: "${say('idle')}" Small batches suffer most, because the CPU's work per launch stays the same while the GPU's work shrinks with the batch: "${say('fixedCost')}" Decode steps are the small-batch case (lesson 5.3).</p>`,
      `<p>The diagram is a measurement from the next step: the same kernels launched one by one, then run as one CUDA graph (a recording of GPU work, explained two steps later). This lesson shows how CUDA graphs and compilation cut launch cost in vLLM ${VERSION}, and what they cost in return.</p>`,
    ],
    callout: { kind: 'insight', text: 'Speed is lost in the gaps between kernels, not in the maths.' },
    changes: [['+', 'a launch cost per kernel']], metrics: none,
    scene: () => timelineCard('the GPU idles between launches'),
  },
  {
    short: 'Cost', chapter: 'concept', title: 'What a launch costs',
    body: [
      `<p>The clearest measurement we found is Alan Gray's (NVIDIA, ${GRAY.year}): a test that launches ${GRAY.kernels} small kernels in a row, each taking ${us(GRAY.kernelUs)} on the GPU ("${say('grayKernel')}"). His time per kernel, launch included:</p>`
        + `<ul class="takeaways"><li>the CPU waits for each kernel to finish before launching the next: ${us(GRAY.syncUs)}</li><li>launched back to back, without waiting: ${us(GRAY.streamUs)}</li><li>all ${GRAY.kernels} as one CUDA graph: ${us(GRAY.graphUs)}</li></ul>`,
      `<p>So even back to back, the GPU sat idle for ${us(s.grayOverheadStream)} of every ${us(GRAY.streamUs)}: ${pct(s.grayIdle)} of the time (worked out).</p>`,
      `<p>These numbers hold for that GPU and that kernel. No source we found gives a general cost per launch, and we could not measure one: our machine has no NVIDIA GPU.</p>`,
      `<p>Whole models vary a lot. PyTorch's blog reports NVIDIA's MLPerf training v1.0 runs (training, not serving), picking "${say('mostGains')}"</p>`
        + `<ul class="takeaways"><li>Mask R-CNN, a model that detects objects in images, on ${MASKRCNN.gpus} GPUs: about ${MASKRCNN.whole}× faster overall. Only part of it was graphed; at a batch of ${MASKRCNN.batch} per GPU, that part went from ${MASKRCNN.eagerMs} ms to ${MASKRCNN.graphMs} ms.</li><li>BERT, a language representation model, on ${fmtInt(BERT.gpus)} GPUs: ${BERT.speedup}× faster.</li></ul>`
        + `<p>Both needed code changes first, to remove points where the CPU stops and waits for the GPU (CPU-GPU synchronizations). For Mask R-CNN, "${say('softwareStack')}"; for BERT, "${say('bertScript')}".</p>`,
    ],
    callout: { kind: 'insight', text: 'A graph removes launch time, so what it saves depends on how much of the time was launches.' },
    changes: [['+', `${us(GRAY.streamUs)} → ${us(GRAY.graphUs)} per kernel`]], metrics: none,
    scene: () => barsCard(`Time per ${us(GRAY.kernelUs)} kernel`, [
      { label: 'wait for each', v: GRAY.syncUs, text: us(GRAY.syncUs), color: 'var(--c-d)' },
      { label: 'back to back', v: GRAY.streamUs, text: us(GRAY.streamUs), color: 'var(--c-b)' },
      { label: 'one graph', v: GRAY.graphUs, text: us(GRAY.graphUs), color: 'var(--c-a)' },
      { label: 'kernel alone', v: GRAY.kernelUs, text: us(GRAY.kernelUs), color: 'var(--c-c)' },
    ], `${GRAY.gpu}, ${GRAY.kernels} kernels in a row`),
  },
  {
    short: 'Record', chapter: 'concept', title: 'Record once, replay many times',
    body: [
      `<p>A CUDA graph is a recording of GPU work. While a stream is capturing (recording), the work sent to it is saved instead of run. In PyTorch's words: "${say('record')}" A replay then runs that recording: "${say('sameArgs')}"</p>`,
      `<p>That is why it is cheap: "${say('skipLayers')}"; "${say('oneCall')}" Before its first launch, a graph is instantiated: a one-time step that "${say('instDef')}" In NVIDIA's words, "${say('paidOnce')}" overhead. Making the graph is not free: in Gray's test, "${say('grayCreate')}", and "${say('grayReuse')}".</p>`,
      `<p>The GPU side gains a little too, but that is not the point: "${say('mainBenefit')}" vLLM's config gives the same reason for graphs: "${say('avoidPython')}"</p>`,
    ],
    callout: { kind: 'tip', text: `New data does not need a new recording: "${say('refill')}"` },
    changes: [['+', 'capture once, replay']], metrics: none,
    scene: () => textCard('Capture, then replay', ['capture: kernels recorded, not run', 'replay: one call, cudaGraphLaunch', 'same kernels, same arguments', 'skips Python, C++ and driver work'], 'one call per replay'),
  },
  {
    short: 'Rules', chapter: 'technique', title: 'The price: fixed shapes, fixed memory',
    body: [
      `<p>A replay cannot adapt. PyTorch's rules: "${say('noDynamic')}" "${say('sameAddr')}" "${say('cpuElided')}" Break them, and "${say('silent')}".</p>`,
      `<p>So an engine keeps fixed buffers and copies each new batch into them before a replay. vLLM's own graph code keeps no input buffers and copies nothing, so the model runner does it: lesson 5.20's inputs are slices of buffers made once. (An optional copy step exists, but it is off by default: ${code('copyFlag')}.)</p>`,
      `<p>And a graph exists only for the shape it was captured with. A batch of another size needs another graph, or padding up to one.</p>`,
    ],
    callout: { kind: 'warn', text: 'A graph replays exactly what was recorded: the same sizes and the same memory. Any other size is a different graph.' },
    changes: [['+', 'fixed shapes, fixed addresses']], metrics: none,
    scene: () => textCard('What a replay needs', ['the same shapes every time', 'the same memory addresses', 'new data copied in first', 'CPU work inside is skipped'], 'no surprises allowed'),
  },
  {
    short: 'Sizes', chapter: 'technique', title: 'Capture a list of sizes',
    body: [
      `<p>vLLM captures graphs for a list of batch sizes at startup: ${FIRST_SIZES.join(', ')}, then every ${SMALL_STEP} up to ${SWITCH}, then every ${BIG_STEP} (the code: ${code('capRule')}). The list stops at ${DEFAULT_CEILING}, or at twice the request limit if that is smaller.</p>`,
      `<p>On an ${h100.label} the API server allows ${fmtInt(h100.maxNumSeqs)} requests and ${fmtInt(h100.maxTokens)} tokens per step by default, so the list stops at ${fmtInt(biggest)}: ${s.count} sizes. On ${other.label} (the code spots an A100 by its name), the limit is ${other.maxNumSeqs} requests. The list is the same, but a decode batch never holds more than ${other.maxNumSeqs} requests, so there decode graphs stop at ${other.maxNumSeqs}. These counts are worked out from the code, not run; the decode cap comes from reading three functions together.</p>`,
      `<p>All of this is for GPUs below ${BIG_GPU.memGiB} GiB that are not data-center Blackwell. Bigger GPUs get bigger defaults, ${fmtInt(BIG_GPU.maxTokens)} tokens and ${fmtInt(BIG_GPU.maxNumSeqs)} requests per step (the code's comment: "${say('bigComment')}"), and data-center Blackwell builds its own, wider lists of sizes. It also assumes no speculative decoding, where extra draft tokens are guessed and checked in each step: "${say('draftTokens')}", which makes each decode request wider.</p>`,
      `<p>Why so many sizes: a batch runs on the next size up, padded with empty rows (next step), so closer sizes mean less padding. Why not more: "${say('memFromKV')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'One list serves two kinds of graph: sizes in tokens for most steps, sizes in requests for steps where every request is decoding.' },
    changes: [['+', `${s.count} sizes, up to ${fmtInt(biggest)}`]],
    metrics: { graph: metric('—', '', 'how the step runs'), size: metric(fmtInt(biggest), '', 'largest captured size'), pad: metric('—', '', 'padding tokens') },
    scene: () => stripCard(`${s.count} sizes, captured at startup`),
  },
  {
    short: 'Padding', chapter: 'technique', title: 'Pad up to the next size',
    body: [
      `<p>"${esc(say('padRule'))}" "${say('noGraph')}" So the runner pads the batch up to the graph's size: ${code('padTokens')}. A batch with no graph runs eager: every kernel launched one by one, as in the first step.</p>`,
      `<p>In a batch of ${d50.n} padded to ${d50.size}, the last ${d50.pad} token rows are padding, and they belong to no real request. Their cache slots get a dummy value (${code('padSlot')}), the padding requests' lengths are zero (${code('padSeq')}), and each padding request starts where the real tokens end, so it holds no tokens (${code('qslFill')}). Our reading, not checked in kernel code: a padding row has no cache to read and no slot to write, so it adds maths but no memory traffic.</p>`,
      `<p>Decode batches on an ${h100.label} (worked out from the code, not run; each share is of the graph's size): ${d1.n} request uses the graph for ${d1.size}; ${d3.n} pad to ${d3.size}; ${d50.n} to ${d50.size} (${d50.pad} padding rows of one token each, ${pct(d50.share)}); ${d257.n} to ${d257.size} (${d257.pad} rows, ${pct(d257.share)}); ${d513.n} get no graph and run eager. Below ${SWITCH}, at most ${SMALL_STEP - 1} rows are padding; above it, at most ${BIG_STEP - 1}.</p>`,
    ],
    callout: { kind: 'tip', text: `Padding is spent just above a captured size: ${d257.n} requests waste ${d257.pad} rows, while ${SWITCH} waste none.` },
    changes: [['+', `${d50.n} → ${d50.size}`]], metrics: chips(d50.mode, fmtInt(d50.size), String(d50.pad)),
    scene: () => tableCard(`Decode batches, ${h100.label}`, [['requests', 14, 'start'], ['graph', 150, 'start'], ['size', 290, 'end'], ['padding', 406, 'end']], decodeRows, 'pad up to the next size'),
  },
  {
    short: 'Its price', chapter: 'insight', title: 'What padding costs',
    body: [
      `<p>Take ${PAD_EXAMPLE} chats like lesson 5.16's, each holding about ${fmtInt(Math.round(s.holds))} tokens on average. Padded to ${s.padTo}, the step's maths grows from ${fmtMs(s.real.computeS)} to ${fmtMs(s.padded.computeS)}. But the step is limited by reading the weights and the ${PAD_EXAMPLE} caches, ${fmtMs(s.real.memoryS)} either way, so at the floor it stays ${fmtMs(s.real.s)} (worked out, as in lesson 5.20).</p>`,
      `<p>Lesson 5.20's step is the same: padded from ${pw.n} to ${pw.size} tokens, its maths grows from ${fmtMs(pw.real.computeS)} to ${fmtMs(pw.padded.computeS)}, still under its ${fmtMs(pw.real.memoryS)} of reading.</p>`,
      `<p>Padding costs time only when the maths is the limit. Take a ${PROMPT_EXAMPLE}-token prompt read alone: padded to ${pr.size}, its maths grows from ${fmtMs(pr.real.computeS)} to ${fmtMs(pr.padded.computeS)}, more than its ${fmtMs(pr.real.memoryS)} of reading, so the floor grows by ${fmtMs(pr.grows)}, or ${pct(pr.growsShare)} (worked out).</p>`,
      `<p>So at the floor, padding costs decode steps almost nothing. The real costs of graphs are memory and startup time, later in this lesson (What graphs cost).</p>`,
    ],
    callout: { kind: 'insight', text: 'Padding costs time only where the maths, not the reading, limits a step (lesson 5.3).' },
    changes: [['+', `decodes: floor ${fmtMs(s.real.s)} either way`], ['+', `${PROMPT_EXAMPLE}-token prompt: +${fmtMs(pr.grows)}`]],
    metrics: chips(d50.mode, fmtInt(d50.size), String(d50.pad)),
    scene: () => tableCard('Padded steps, worked out', [['step', 14, 'start'], ['maths', 235, 'end'], ['reading', 320, 'end'], ['floor', 406, 'end']], [
      [`${PAD_EXAMPLE} → ${s.padTo} decodes`, fmtMs(s.padded.computeS), fmtMs(s.real.memoryS), 'same'],
      [`${pw.n} → ${pw.size} tokens`, fmtMs(pw.padded.computeS), fmtMs(pw.real.memoryS), 'same'],
      [`${PROMPT_EXAMPLE} → ${pr.size} prompt`, fmtMs(pr.padded.computeS), fmtMs(pr.real.memoryS), `+${fmtMs(pr.grows)}`],
    ], 'costly only when maths limits'),
  },
  {
    short: 'Modes', chapter: 'concept', title: 'FULL, PIECEWISE or eager',
    body: [
      `<p>vLLM's default graph mode is FULL_AND_PIECEWISE: "${say('modeMeaning')}" A FULL graph records the whole forward pass, attention included. A PIECEWISE graph leaves attention out: "${say('attnOutside')}". Why? Each attention backend states what it can record, from "${say('cgAlways')}" down to "${say('cgNever')}". Recording a batch that mixes prompts and decodes needs the top level; a decode-only batch needs less, so more backends can do it.</p>`,
      `<p>How a batch picks, in plain words. A decode-only batch, where every request adds one token, takes the smallest FULL graph that holds its requests. Any other batch takes the smallest PIECEWISE graph that holds its tokens; the code calls these token-keyed graphs: "${say('dispatchRest')}" A batch bigger than every graph runs eager.</p>`,
      `<p>So on an ${h100.label} (worked out from the code, not run): ${d50.n} chats decoding take a FULL graph of ${d50.size}; lesson 5.20's step, ${m520.n} tokens mixing a prompt with decodes, takes a PIECEWISE graph of ${m520.size} tokens (${m520.pad} padding tokens); ${d513.n} chats decoding run eager, and so does the average step of lesson 5.16's busy chat server, ${fmtInt(busy.n)} tokens, above ${fmtInt(biggest)}.</p>`,
      `<p>A FULL graph needs an attention backend that can be recorded; PIECEWISE does not, since attention runs outside it. If the backend cannot, the config code's rule applies: "${say('downgrade')}" Lesson 5.20's runner calls the three ways: run_fullgraph for FULL (${code('replay')}), run_pw_graph for PIECEWISE, and the plain model when eager.</p>`,
    ],
    callout: { kind: 'tip', text: 'Decode-only batches get FULL graphs, sized in requests; anything with a prompt gets PIECEWISE graphs, sized in tokens; anything too big runs eager.' },
    changes: [['+', `${m520.n} tokens → PIECEWISE ${m520.size}`]], metrics: chips(m520.mode, fmtInt(m520.size), String(m520.pad)),
    scene: () => tableCard(`Which graph, ${h100.label}`, [['batch', 14, 'start'], ['graph', 290, 'end'], ['size', 406, 'end']], [
      [`decode, ${d50.n} requests`, d50.mode, fmtInt(d50.size)], [`lesson 5.20, ${m520.n} tokens`, m520.mode, fmtInt(m520.size)],
      [`decode, ${d513.n} requests`, d513.mode, '—'], [`busy, ${fmtInt(busy.n)} tokens`, busy.mode, '—'],
    ], 'three ways to run a step'),
  },
  {
    short: 'Compile', chapter: 'technique', title: 'Compile: fewer, fused kernels',
    body: [
      `<p>Before it captures graphs, vLLM compiles the model, for models like Qwen3-8B. torch.compile "${say('compileWhat')}" (PyTorch's docs). In plain words: Dynamo reads the Python code and turns it into a graph of operations, called an FX graph (not a CUDA graph); a backend then turns that graph into kernels. The default backend is Inductor: "${say('inductor')}".</p>`,
      `<p>vLLM sets all this with one level. O0 turns everything off and starts at once; O1 compiles and uses PIECEWISE graphs only; O2, the default, adds FULL graphs; O3 is currently the same as O2. In the code's words, O1 is "${say('levelQuick')}" and O2 "${say('levelFull')}"</p>`,
      `<p>vLLM ships hand-written kernels of its own, called custom ops. With Inductor they are off by default: "${say('customDefault')}". Instead, "${say('fused')}" Triton, in its own docs' words, "${say('tritonWhat')}" A fused kernel does the work of several, so there are fewer kernels to launch.</p>`,
      `<p>vLLM's own compile mode, VLLM_COMPILE, builds on Inductor and adds caching and piecewise compilation, the cutting into pieces in the next step. PyTorch has its own way to pair compiling with graphs, a mode called reduce-overhead: "${say('reduceOverhead')}" vLLM captures its own graphs instead. Hugging Face's docs note the catch of compiling: "${say('hfSlow')}"</p>`,
      `<p>Not every model takes this path. A list of newer model architectures in vLLM ${VERSION} uses another graph method ("breakable" CUDA graphs, not covered here) and turns compiling off: ${code('breakableNone')}. Qwen3-8B is not on that list.</p>`,
    ],
    callout: { kind: 'warn', text: 'Compiled code is built for the inputs it saw, and a call that does not fit makes PyTorch compile again. vLLM compiles for a general batch size (next step), so a new size does not mean a new compile.' },
    changes: [['+', 'torch.compile, Inductor, fusion']], metrics: none,
    scene: () => textCard('vLLM by default (level O2)', ['torch.compile: Dynamo + Inductor', 'fused Triton kernels from Inductor', 'FULL graphs for decode batches', 'PIECEWISE graphs for the rest'], 'compile, then capture'),
  },
  {
    short: 'Pieces', chapter: 'technique', title: 'Piecewise: cut the model at attention',
    body: [
      `<p>To build PIECEWISE graphs, vLLM cuts the FX graph at chosen operations, called splitting ops: "${say('splitAt')}" By default they are the attention operations: ${code('splitDefault')}</p>`,
      `<p>Each piece between two attention calls is compiled and wrapped in its own graph wrapper (${code('wrap')}…); attention runs eagerly between them. In the default split the KV cache write is cut out too. The code's reason: "${say('cacheWhy')} ${say('cacheWhyEnd')}" This "${say('cacheSide')}", but "${say('cachePerf')}". A FULL graph records everything, the cache write included.</p>`,
      `<p>Compiling and capturing count differently. Compiling: "${say('compileOnce')}" On one GPU there is a single compile range, up to the step's token limit (${code('rangeEnd')}), and that extra list is unset (${code('compileSizes')}), so the model is compiled once. With several GPUs sharing a model, an extra fusion can add a few more ranges.</p>`,
      `<p>Capturing is per size. Each piece's wrapper keeps one CUDA graph per size: it "${say('wrapperKey')}" FULL graphs are captured on their own, one per decode size (${code('graphsByDesc')} … ${code('graphStore')}). So each of the ${s.count} sizes gets a FULL graph for decode, and a CUDA graph for every piece for the rest (worked out from the code).</p>`,
    ],
    callout: { kind: 'insight', text: 'PIECEWISE keeps most kernels in graphs and runs attention between them, so one set of graphs per size serves any mix of prompts and decodes.' },
    changes: [['+', 'graphs between attention calls']], metrics: none,
    scene: () => piecesCard('attention stays outside'),
  },
  {
    short: 'Costs', chapter: 'tradeoff', title: 'What graphs cost',
    body: [
      `<p>Startup. Unless graphs are off (${code('captureIf')}…), vLLM captures every size while the server starts, PIECEWISE first (${code('capOrder')}). Before each capture it runs that size once without a graph, a warm-up (${code('warmupRun')}), as PyTorch advises: "${say('warmup')}" How long capture takes, per the code's comment: ${code('captureTime')}</p>`,
      `<p>Memory. A graph's work uses fixed memory addresses (the rules a replay needs, earlier), so graphs need memory of their own, and it comes out of the KV cache. In ${VERSION} on NVIDIA GPUs, vLLM first reserves the cache's addresses and backs them with real memory only after the graphs are captured, so the graphs take what they really use and the cache gets the rest: "${say('extensibleDoc')}" This is on by default ("${say('extensibleOn')}"). Where it is off, vLLM estimates the graphs' memory first (${code('estimateMem')}) and gives the cache that much less (${code('memSubtract')}).</p>`,
      `<p>All graphs share one memory pool (${code('pool')}…), and the capture order lets most of it be reused: "${say('fullFitsA')} ${say('fullFitsB')} ${say('fullFitsC')}"</p>`,
      `<p>Flexibility. Only captured sizes run as graphs. The off switch, --enforce-eager, turns off more than graphs; vLLM logs "${say('eagerWarn')} ${say('eagerWarnEnd')}" So eager steps also lose Inductor's fused kernels.</p>`,
      `<p>Hugging Face pads differently, to fixed intervals of query and KV length: "${say('hfPad')}" Its docs' example uses ${HF.qInterval} and ${fmtInt(HF.kvInterval)}, and warn: "${say('hfPadTrade')}" Its async batching "${say('hfAsync').replace('Async batching ', '')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'When steps run eager, too big for every graph or with graphs turned off, every kernel launch costs CPU time again.' },
    changes: [['+', 'startup, memory, fixed sizes']], metrics: none,
    scene: () => textCard('The bill for graphs', ['startup: capture every size', 'memory: taken from the KV cache', 'fixed sizes: padding or eager', 'off switch: --enforce-eager'], 'paid once, at startup'),
  },
  {
    short: 'When', chapter: 'insight', title: 'When graphs matter',
    body: [
      `<p>Graphs matter when launches are a large share of the step: small steps. One chat decoding alone runs a FULL graph of ${d1.size}; lesson 5.20's ${m520.n}-token step runs a PIECEWISE graph of ${m520.size}.</p>`,
      `<p>The average step of lesson 5.16's busy chat server holds ${fmtInt(busy.n)} tokens, ${fmtInt(busy.decoding)} chats decoding plus ${fmtInt(busy.prompt)} prompt tokens: above ${fmtInt(biggest)}, so it runs eager. It takes at least ${fmtMs(busy.step.s)} of GPU work (worked out, a floor), and PyTorch's blog says: "${say('largeBatch')}". Real steps vary, and the smaller ones get graphs.</p>`,
      `<p>Lesson 5.20's async scheduling helps in a different place: the CPU prepares the next step while the GPU runs this one, so there is less of a gap between steps. Graphs cut the CPU's launch work inside a step. vLLM uses both by default.</p>`,
      `<p>To spot the problem in a profile, look for gaps between kernels on the GPU timeline ("${say('nsight')}", PyTorch's blog says of its Mask R-CNN case). Lesson 5.22 turns this into knobs.</p>`,
    ],
    callout: { kind: 'insight', text: 'Graphs remove launch cost; the kernels themselves run only slightly faster. Small, decode-heavy steps gain; big busy steps barely notice.' },
    changes: [['+', 'small steps gain most']], metrics: chips(busy.mode, '—', '—'),
    scene: () => tableCard('Three steps', [['step', 14, 'start'], ['tokens', 290, 'end'], ['graph', 406, 'end']], [
      ['one chat decoding', fmtInt(d1.n), d1.mode], ['lesson 5.20', fmtInt(m520.n), m520.mode], ['busy, lesson 5.16', fmtInt(busy.n), busy.mode],
    ], 'small steps gain most'),
  },
];

// ---------- extras: calculator, code, quiz, sources -------------------------

function tryIt(el) {
  el.innerHTML = `
    <h2>Try it: which graph does a batch get?</h2>
    <p class="lead">vLLM ${VERSION} with the API server's defaults and no speculative decoding. Decode batches are counted in requests, others in tokens; the slider stops at the GPU's own limit. GPUs with ${BIG_GPU.memGiB} GiB or more and data-center Blackwell have other defaults and are not shown.</p>
    <div class="calc">
      <div>
        <label for="g-gpu">GPU</label>
        <select id="g-gpu">${Object.entries(GPU_CLASSES).map(([k, g]) => `<option value="${k}">${g.label} (${fmtInt(g.maxNumSeqs)} requests)</option>`).join('')}</select>
        <label for="g-kind">Batch</label>
        <select id="g-kind"><option value="decode">decode only (requests)</option><option value="mixed">with a prompt (tokens)</option></select>
        <label for="g-n">Size: <span class="val" id="g-n-v"></span></label>
        <input type="range" id="g-n" min="${TRY.min}" max="${h100.maxNumSeqs}" step="1" value="${TRY.start}" />
        <div class="out" id="g-out" aria-live="polite"></div>
        <div class="note" id="g-note" aria-live="polite"></div>
      </div>
      <div><svg viewBox="0 0 900 560" id="g-svg" class="stage" role="img" aria-label="The graph a batch gets"></svg></div>
    </div>`;
  const $ = (id) => el.querySelector('#' + id);
  const update = () => {
    const gpu = GPU_CLASSES[$('g-gpu').value], kind = $('g-kind').value, slider = $('g-n');
    const top = kind === 'decode' ? gpu.maxNumSeqs : gpu.maxTokens;   // a step never holds more than this
    if (+slider.max !== top) { slider.max = String(top); if (+slider.value > top) slider.value = String(top); }
    const n = +slider.value, x = dispatch(kind, n, gpu);
    $('g-n-v').textContent = `${fmtInt(n)} of ${fmtInt(top)}`;
    $('g-out').innerHTML = [['Runs as', x.mode], ['Graph size', x.size ? fmtInt(x.size) : '—'], ['Padding', x.size ? fmtInt(x.pad) : '—'], ['Padding share', x.size ? pct(x.share) : '—']]
      .map(([k, v]) => `<div class="metric set"><div class="k">${k}</div><div class="v">${v}</div></div>`).join('');
    $('g-note').textContent = x.mode === 'eager' ? 'Bigger than every captured graph: each kernel is launched one by one.' : '';
    paint($('g-svg'), () => textCard('Your batch', [`${fmtInt(n)} ${kind === 'decode' ? 'requests, decode only' : 'tokens, with a prompt'}`, `runs as ${x.mode}`, x.size ? `padded to ${fmtInt(x.size)}` : 'no padding: no graph'], x.mode));
  };
  el.addEventListener('input', update);
  let timer;
  window.addEventListener('resize', () => { clearTimeout(timer); timer = setTimeout(update, 200); });
  update();
}

export const lesson = {
  id: 'cuda-graphs', number: '5.21', track: 'Track 5: Inference engineering', section: 'D. Inside an engine',
  title: 'CUDA graphs and compile',
  summary: 'Why launching kernels one by one stalls small steps, how CUDA graphs and torch.compile cut it in vLLM, and what padding, memory and startup cost.',
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '5.22 Five symptoms, five knobs', nextHref: '#/5.22/1',
  metrics: [{ key: 'graph', label: 'Runs as' }, { key: 'size', label: 'Graph size' }, { key: 'pad', label: 'Padding' }],
  legend: [],
  goals: [
    { text: 'Why launches stall small steps', step: 1 },
    { text: 'Capture, replay, and the rules a replay needs', step: 3 },
    { text: 'Sizes, padding, and what padding costs', step: 5 },
    { text: 'FULL, PIECEWISE, eager, and torch.compile', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    tryit: tryIt,
    code: (el) => codeCell(el, new URL('./kv_graphs.py', import.meta.url), 'vLLM\'s default graph sizes and the graph a batch gets. Change the GPU defaults or the batches and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/cuda-graphs/math.js'),
  },
};
