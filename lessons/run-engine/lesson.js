// Lesson 5.18: Launch, query and read an engine. Every fact comes from ./math.js; no number is typed here
// (tests/check-run-engine.mjs fails if one is).
import {
  story, quiz, say, CMD, ASK, ENGINE, MACHINE, MODEL, ATTN_LAYERS, KV_BYTES, KV_PAIR, KV_PER_TOKEN, PORT, SLOTS, RUNS, CKPT_MIB, CKPT_BEFORE_END, FIRST, AGAIN,
  THINK, STREAM, PREFIX, SWEEP, WATCH, LOOP, BUSY, HELD, METRICS, TRY, RUN_DATE, VLLM_VERSION, VLLM_PORT, LOG_DETAIL, FIT_MARGIN, SOURCES, CHECKED, kvMiB, fmtInt, fmtMiB, fmtMs, f1, pct, pctAuto,
} from './math.js';
import { pill, labelScaleNow } from '../../js/iso.js';
import { asCard } from '../../js/cards.js';
import { WORK, DEEPER } from './math.js';
import { workBox, deeperBox } from '../../js/extras.js';
import { paint } from '../../js/player.js';
import { codeCell, quizBox, sourcesBox } from '../../js/extras.js';
import { t2, card } from '../paged-attention/lesson.js';

const s = story(), big = RUNS.defaults, small = RUNS.small;
const metric = (v, tone, sub) => ({ v, tone, sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const cmd = (k) => `<code>${esc(CMD[k])}</code>`;
const eight = s.sweep[s.sweep.length - 1];

// ---------- cards ----------------------------------------------------------------

function place(W, H, inner, hero) {
  const k = labelScaleNow();
  return card(450 - (W * k) / 2, 280 - (H * k) / 2, W, H, inner) + pill(450, 280 - (H * k) / 2 - 36, hero, { hero: true });
}
// A terminal: a title, then lines; a line that starts with "$ " is a command (bold).
function termCard(title, lines, hero) {
  const W = 420, H = 44 + lines.length * 26 + 8;
  let inner = t2(14, 26, title, { size: 14, weight: 700 });
  lines.forEach((txt, i) => { inner += t2(14, 56 + i * 26, txt, { size: 14, weight: txt.startsWith('$ ') ? 700 : 400, cls: txt.startsWith('$ ') ? '' : 'muted' }); });
  return place(W, H, inner, hero);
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
function tableCard(title, cols, rows, hero) {
  const W = 420, H = 44 + (rows.length + 1) * 26 + 6;
  let inner = t2(14, 26, title, { size: 14, weight: 700 });
  cols.forEach(([label, x, anchor]) => { inner += t2(x, 56, label, { size: 14, weight: 700, anchor, cls: 'muted' }); });
  rows.forEach((r, i) => r.forEach((v, j) => { inner += t2(cols[j][1], 82 + i * 26, v, { size: 14, anchor: cols[j][2], weight: j === 0 ? 700 : 400 }); }));
  return asCard({ kind: 'table', title, cols, rows, hero }, place(W, H, inner, hero));
}
// The streamed answer: one tick per piece of text, on a line from sending to [DONE].
function streamCard(hero) {
  const W = 420, H = 150, x0 = 20, x1 = 400, y = 76, at = (ms) => x0 + ((x1 - x0) * ms) / STREAM.doneMs;
  let inner = t2(14, 26, `${STREAM.pieces} pieces of text, as they arrived`, { size: 14, weight: 700 });
  inner += `<line x1="${x0}" y1="${y}" x2="${x1}" y2="${y}" class="bar"/>`;
  STREAM.times.forEach((ms) => { inner += `<rect x="${(at(ms) - 1.5).toFixed(1)}" y="${y - 14}" width="3" height="28" rx="1" fill="var(--c-a)" class="bar"/>`; });
  inner += t2(x0, y + 40, 'sent', { size: 14, cls: 'muted' }) + t2(x1, y + 40, `[DONE] ${fmtMs(STREAM.doneMs)}`, { size: 14, anchor: 'end', cls: 'muted' });
  inner += t2(x0, H - 10, `first text ${fmtMs(STREAM.firstMs)}, median gap ${fmtMs(STREAM.gapMs)}`, { size: 14 });
  return place(W, H, inner, hero);
}
// How many of the cells held tokens at the busiest moment, for both pool sizes.
function useCard(hero) {
  const W = 420, H = 172, x0 = 14, x1 = 406, rows = [[small, s.useSmall], [big, s.useBig]];
  let inner = t2(14, 26, `Cells holding tokens: at most ${fmtInt(s.peak)}`, { size: 14, weight: 700 });
  rows.forEach(([run, share], i) => {
    const y = 44 + i * 62, w = Math.max(3, (x1 - x0) * share);
    inner += t2(x0, y + 12, `${fmtInt(run.ctx)} cells: ${pctAuto(share)}`, { size: 14 });
    inner += `<rect x="${x0}" y="${y + 22}" width="${x1 - x0}" height="18" rx="3" fill="none" class="bar"/><rect x="${x0}" y="${y + 22}" width="${w.toFixed(1)}" height="18" rx="3" fill="var(--c-a)" class="bar"/>`;
  });
  inner += t2(x0, H - 10, `${SLOTS} slots × ${HELD} tokens (from the log)`, { size: 14, cls: 'muted' });
  return place(W, H, inner, hero);
}

// ---------- steps -----------------------------------------------------------------

const chips = (run, mem, running, waiting) => ({
  run: metric(run, '', 'which server is running'),
  mem: metric(mem, '', 'GPU memory the engine planned'),
  req: metric(`${running} / ${waiting}`, running ? 'set' : '', 'requests running / waiting'),
});
const A = 'no -c', C = `-c ${fmtInt(small.ctx)}`;
const startLines = [`$ ./llama-${ENGINE.build}/${ENGINE.binary} \\`, `    -m ${MODEL.file} ${big.flags}`, say('slotsBig').replace('initializing, ', '').replace(", kv_unified = 'true'", ''), "kv_unified = 'true'", say('listen')];

const steps = [
  {
    short: 'Run one', chapter: 'problem', title: 'Run a real engine',
    body: [
      `<p>Every number so far came from formulas and from engines' source code. Here you run an engine yourself: llama.cpp's server (lesson 5.17), ${ENGINE.version}, on an ${MACHINE.chip} laptop with ${MACHINE.ramGB} GB of memory, serving ${MODEL.name}, a small model: ${fmtMiB(big.plan.model)} of weights (a MiB is 2<sup>20</sup> bytes, about a million).</p>`,
      `<p>You start the server, send it requests and read what it reports: its log, its answers and its counters. Every output on these pages is copied from our run on ${RUN_DATE}.</p>`,
      `<p>Your numbers will differ: another machine, other apps running, another build. What they mean will not: where the memory goes, how batching trades each request's speed for total speed, and what the counters say.</p>`,
    ],
    callout: { kind: 'insight', text: 'Each step shows a command and what came back, then explains it. Where a number is worked out from the outputs rather than read off them, the text says so.' },
    changes: [['+', `${MACHINE.chip}, ${MODEL.name}`]], metrics: chips('not started', '—', 0, 0),
    scene: () => termCard(`This laptop, ${RUN_DATE}`, [startLines[0], startLines[1], say('listen'), `${MACHINE.chip}, ${MACHINE.ramGB} GB`], 'one engine, one small model'),
  },
  {
    short: 'Start it', chapter: 'technique', title: 'Get it and start it',
    body: [
      `<p>We used build ${ENGINE.build}, the build the ${ENGINE.version} release points to (its nightly-tag.txt reads ${code('nightly')}), made for Apple-chip Macs. Download it, check its SHA-256 checksum against the one GitHub lists for the file (a checksum is a fingerprint: change one byte of the file and it changes), and unpack it: ${cmd('download')}, then ${cmd('check')}, then ${cmd('unpack')}. It unpacks into a folder named ${code('tarDir')}. We ran these with full paths and curl's -s flag; here they are written as run from one folder. The README also offers an install script and Docker; we did not use them.</p>`,
      `<p>The model is one file, ${MODEL.file} (${fmtInt(MODEL.bytes)} bytes), from ${MODEL.repo} on Hugging Face, the repository the README's quick start uses: ${cmd('model')}. Q4_0 marks a quantized file (llama.cpp's quantize README: "${say('quant')}"); started with -lv ${LOG_DETAIL} (next step), the log counts ${MODEL.tensors.q4_0} tensors in q4_0, ${MODEL.tensors.f32} in f32 and ${MODEL.tensors.q8_0} in q8_0, ${MODEL.bpw} bits per weight on average. The file also holds the tokenizer (${fmtInt(MODEL.vocabTokens)} tokens) and the chat template, so it is a little bigger than the weights. Lessons 5.30 to 5.34 explain quantization; lesson 5.37 runs such files on a laptop.</p>`,
      `<p>From the folder holding both, start it: ${cmd('start')}. -m names the model file; --metrics turns on the counters page. The log says what the engine chose, ${code('slotsBig')}, and then ${code('listen')}.</p>`,
      `<p>A slot is one request in progress: n_slots = ${SLOTS} means up to ${SLOTS} at once while the rest wait (the slot count was left on auto). kv_unified = true means the slots share one pool of cells (a cell holds one token's K and V; next step), so each may use all of it: n_ctx_slot = ${fmtInt(big.ctx)}. ${cmd('health')} answers ${code('health')} once the model is loaded, and an error while it is still loading.</p>`,
    ],
    callout: { kind: 'tip', text: 'Keep the server in its own terminal window: its log is where the engine says what it decided for you.' },
    changes: [['+', `${SLOTS} slots on port ${PORT}`]], metrics: chips(A, fmtMiB(big.plan.total), 0, 0),
    scene: () => termCard('No settings changed', startLines, `${SLOTS} slots, port ${PORT}`),
  },
  {
    short: 'Memory', chapter: 'concept', title: 'Where the memory went',
    body: [
      `<p>Before serving anything, the engine plans its GPU memory. To see the plan, stop the first server (Ctrl-C in its window; both use port ${PORT}) and start it again with -lv ${LOG_DETAIL}, more detail in the log: ${cmd('detail')}, and look for the line ${code('breakdown')}. Ours: ${fmtMiB(big.plan.total)} = ${fmtMiB(big.plan.model)} of weights + ${fmtMiB(big.plan.context)} of context + ${fmtMiB(big.plan.compute)} of compute. The log rounds each part down, so they add up to a little less.</p>`,
      `<p>On Apple chips the GPU shares the computer's memory (${code('unified')}); the same log lists the GPU as ${fmtMiB(MACHINE.gpuMiB)} with ${fmtMiB(big.free)} free (${code('device')}), less than the machine's ${MACHINE.ramGB} GB.</p>`,
      `<p>The context is mostly the KV cache: ${code('kvBigShort')}…. A cell holds one token's K and V. Only ${ATTN_LAYERS} of the model's ${MODEL.layers} layers keep K and V (every ${MODEL.attnEvery}th layer is full attention); the other ${MODEL.layers - ATTN_LAYERS} keep a fixed-size state per request instead (lesson 2.14), ${big.stateMiB} MiB for ${SLOTS} slots.</p>`,
      `<p>Per token that is ${fmtInt(KV_PER_TOKEN)} bytes: ${KV_PAIR} (K and V) × ${MODEL.kvHeads} heads × ${MODEL.headDim} numbers × ${KV_BYTES} bytes × ${ATTN_LAYERS} layers, lesson 5.7's formula. Times ${fmtInt(big.ctx)} cells it gives ${fmtMiB(kvMiB(big.ctx))}, exactly the log's number.</p>`,
      `<p>Compute is working memory for the intermediate results of a step.</p>`,
    ],
    callout: { kind: 'insight', text: `The weights are ${pct(big.plan.model / big.plan.total, 0)} of the plan (worked out: ${fmtInt(big.plan.model)} ÷ ${fmtInt(big.plan.total)}). The cache and the working memory are the rest.` },
    changes: [['+', `${fmtMiB(big.plan.total)} planned`]], metrics: chips(A, fmtMiB(big.plan.total), 0, 0),
    scene: () => barsCard('GPU memory plan, no -c', [
      { label: 'KV cache', v: big.kvMiB, text: fmtMiB(big.kvMiB), color: 'var(--c-a)' },
      { label: 'compute', v: big.plan.compute, text: fmtMiB(big.plan.compute), color: 'var(--c-b)' },
      { label: 'weights', v: big.plan.model, text: fmtMiB(big.plan.model), color: 'var(--c-c)' },
      { label: 'state', v: big.stateMiB, text: fmtMiB(big.stateMiB), color: 'var(--c-d)' },
    ], `${fmtMiB(big.plan.total)} planned`),
  },
  {
    short: 'Ask for less', chapter: 'insight', title: 'Memory follows the context you ask for',
    body: [
      `<p>Why ${fmtInt(big.ctx)} cells? Without -c, the context is the model's own length (the README: ${code('ctxFlag')}), and this model's is ${fmtInt(MODEL.ctxTrain)} tokens. A check called --fit, on by default, adjusts settings you did not give so that the plan fits in GPU memory. Here it fit: ${fmtMiB(big.plan.total)} of ${fmtMiB(big.free)} free, leaving ${fmtMiB(s.leave)}, more than the ${fmtMiB(FIT_MARGIN)} it keeps spare, so it changed nothing.</p>`,
      `<p>So ask for less. Stop that server too and start ${cmd('small')}; keep this one running, since every later step used it. It gives ${code('kvSmallShort')}…. The plan becomes ${fmtMiB(small.plan.total)} instead of ${fmtMiB(big.plan.total)}. Worked out from the logged sizes: the KV cache shrank ${fmtInt(s.cellShrink)}×, exactly like the cells; the working memory shrank ${f1(s.computeShrink)}×; the weights and the ${big.stateMiB} MiB state did not change. So the whole plan shrank ${f1(s.shrink)}×.</p>`,
      `<p>High memory use is not bad in itself. llama.cpp reserves what -c asks for (with no -c, the model's whole length, because it fit); vLLM goes further and sizes its cache to fill a share of the GPU (last step), so a full memory graph there is on purpose. What matters is how much of the cache holds tokens, which we measure near the end.</p>`,
    ],
    callout: { kind: 'tip', text: 'With one shared pool, -c is the number of tokens all requests together can hold at once. Size it from the lengths you expect, not from the model\'s maximum.' },
    changes: [['-', `${fmtMiB(big.plan.total)} → ${fmtMiB(small.plan.total)}`]], metrics: chips(C, fmtMiB(small.plan.total), 0, 0),
    scene: () => tableCard('Plan in MiB, as logged', [['part', 14, 'start'], ['no -c', 290, 'end'], [`-c ${fmtInt(small.ctx)}`, 406, 'end']], [
      ['weights', fmtInt(big.plan.model), fmtInt(small.plan.model)],
      ['context', fmtInt(big.plan.context), fmtInt(small.plan.context)],
      ['compute', fmtInt(big.plan.compute), fmtInt(small.plan.compute)],
      ['total', fmtInt(big.plan.total), fmtInt(small.plan.total)],
    ], `${f1(s.shrink)}× less memory`),
  },
  {
    short: 'One request', chapter: 'technique', title: 'Send one request',
    body: [
      `<p>The server speaks the OpenAI chat API (lesson 5.6): ${cmd('chat')}. Temperature ${ASK.temperature} picks the most likely token every time; in our run every rerun gave exactly the same text. enable_thinking false asks this model's chat template to skip thinking (the README's own example for chat_template_kwargs; the next step shows why).</p>`,
      `<p>The answer: "${FIRST.text}", with finish_reason "${FIRST.finish}" (the model ended it itself) and usage of ${FIRST.prompt} prompt tokens and ${FIRST.answer} completion tokens.</p>`,
      `<p>llama.cpp adds timings. The prompt took ${fmtMs(FIRST.promptMs)}; the answer took ${fmtMs(FIRST.answerMs)}, which the engine counts as ${fmtMs(FIRST.perTokenMs)} per token, ${f1(FIRST.tps)} tokens per second. It divides by ${FIRST.answer - 1}, not ${FIRST.answer} (worked out: ${fmtMs(FIRST.answerMs)} ÷ ${FIRST.answer - 1}), which fits the first answer token coming out of the prompt step (our reading; lesson 5.4 defines these clocks).</p>`,
    ],
    callout: { kind: 'insight', text: `Sent again, the same request reused ${AGAIN.cached} of its ${AGAIN.prompt} prompt tokens (timings.cache_n) and read the prompt in ${fmtMs(AGAIN.promptMs)}. The step on shared starts explains why not all ${AGAIN.prompt}.` },
    changes: [['+', `${FIRST.prompt} in, ${FIRST.answer} out`]], metrics: chips(C, fmtMiB(small.plan.total), 1, 0),
    scene: () => termCard('POST /v1/chat/completions', [
      `"finish_reason": "${FIRST.finish}"`, `"prompt_tokens": ${FIRST.prompt}`, `"completion_tokens": ${FIRST.answer}`,
      `"prompt_ms": ${FIRST.promptMs}`, `"predicted_ms": ${FIRST.answerMs}`,
    ], `${FIRST.answer} tokens in ${fmtMs(FIRST.answerMs)}`),
  },
  {
    short: 'Thinking', chapter: 'insight', title: 'A thinking model fills the limit',
    body: [
      `<p>Leave enable_thinking out and send the same question with max_tokens ${THINK.maxTokens}. This model thinks first by default: the reply's reasoning_content starts "${THINK.starts}" and goes on from there.</p>`,
      `<p>It never reached the answer: content is empty, finish_reason is "${THINK.finish}" and completion_tokens is ${THINK.answer}. The limit counts thinking tokens too, the long-output shape of lesson 5.16.</p>`,
    ],
    callout: { kind: 'warn', text: 'With a thinking model, a small max_tokens can return nothing at all. Leave room for the thinking, or turn it off for short answers.' },
    changes: [['+', `${THINK.answer} tokens, empty answer`]], metrics: chips(C, fmtMiB(small.plan.total), 1, 0),
    scene: () => termCard('The same question, thinking on', ['"content": ""', `"reasoning_content": "${THINK.starts}…"`, `"finish_reason": "${THINK.finish}"`, `"completion_tokens": ${THINK.answer}`], `${THINK.answer} tokens, no answer`),
  },
  {
    short: 'Stream', chapter: 'technique', title: 'Stream it',
    body: [
      `<p>Add "stream":true and the answer comes as server-sent events (lesson 5.6): ${cmd('stream')}. Each event is a line that starts with data: and holds one JSON chunk, followed by a blank line.</p>`,
      `<p>Measured by our client: the first chunk, with the role, and the first text arrived at ${fmtMs(STREAM.firstMs)} (${STREAM.cached} of the ${FIRST.prompt} prompt tokens were in the cache from the requests before). Then came a new piece about every ${fmtMs(STREAM.gapMs)} (the middle gap), and the last text at ${fmtMs(STREAM.lastMs)}. A few gaps were much longer, and the engine's own timing for this answer agrees: ${fmtMs(STREAM.engineMsPerToken)} per token (${f1(STREAM.engineTps)} per second), against ${fmtMs(FIRST.perTokenMs)} for the first request.</p>`,
      `<p>${STREAM.pieces} pieces of text for ${STREAM.tokens} completion tokens: the last token was a stop token, which is not sent as text; its chunk only carries finish_reason "stop" (this model's end-of-sequence token is ${code('eos')}). Because we asked for include_usage, one more chunk carries usage and timings, then ${code('done')}.</p>`,
    ],
    callout: { kind: 'tip', text: 'Time to first token is the wait a user feels; the gap between pieces is the reading speed (lesson 5.4).' },
    changes: [['+', `first text at ${fmtMs(STREAM.firstMs)}`]], metrics: chips(C, fmtMiB(small.plan.total), 1, 0),
    scene: () => streamCard(`first text at ${fmtMs(STREAM.firstMs)}`),
  },
  {
    short: 'Shared start', chapter: 'insight', title: 'A shared start is read once',
    body: [
      `<p>Send a long prompt: a system message with ${PREFIX.facts} short facts (lines like "${say('factLine')}"; any long text will do) plus a question, ${fmtInt(PREFIX.prompt)} tokens. Reading it took ${fmtMs(PREFIX.coldMs)}. Then send the same facts with another question: ${fmtInt(PREFIX.cached)} tokens came from the cache and only ${PREFIX.computed} were read, in ${fmtMs(PREFIX.warmMs)}: ${f1(s.prefixSpeedup)}× faster (worked out from the two times).</p>`,
      `<p>The server gives a new request to the slot whose saved tokens best match its start (the log: ${code('lcpShort')}, LCP meaning longest common prefix). Reusing a shared start is prefix caching (lesson 5.23).</p>`,
      `<p>Why ${PREFIX.computed} and not fewer? This model's ${MODEL.layers - ATTN_LAYERS} state layers cannot be wound back to an earlier token (${code('partial')}). So the engine saves copies of the state at points in the prompt, ${CKPT_MIB} MiB each; the log calls them context checkpoints. Here they were at tokens ${PREFIX.checkpoints.map(fmtInt).join(', ')}. The two prompts share their first ${fmtInt(PREFIX.shared)} tokens (${code('sim')}), so the newest copy inside that, at ${fmtInt(PREFIX.cached)}, was restored, and the ${PREFIX.computed} tokens after it were read.</p>`,
      `<p>The log also shows a copy kept ${CKPT_BEFORE_END} tokens before the end of each prompt read from scratch (at ${fmtInt(PREFIX.checkpoints.at(-1))} of ${fmtInt(PREFIX.prompt)} here; at ${AGAIN.cached} of ${AGAIN.prompt} for the short question). So even an exact repeat goes back to that copy and reads its last ${CKPT_BEFORE_END} tokens again: that is why the repeat in the step on one request reused ${AGAIN.cached} of ${AGAIN.prompt}.</p>`,
    ],
    callout: { kind: 'insight', text: 'With K and V alone, an engine can keep any number of shared tokens. This model can only go back to a saved state, so reuse depends on the model too.' },
    changes: [['+', `${fmtInt(PREFIX.cached)} tokens reused`]], metrics: chips(C, fmtMiB(small.plan.total), 1, 0),
    scene: () => barsCard(`Reading a ${fmtInt(PREFIX.prompt)}-token prompt`, [
      { label: 'first time', v: PREFIX.coldMs, text: fmtMs(PREFIX.coldMs), color: 'var(--c-b)' },
      { label: 'same start', v: PREFIX.warmMs, text: fmtMs(PREFIX.warmMs), color: 'var(--c-a)' },
    ], `${f1(s.prefixSpeedup)}× faster`),
  },
  {
    short: 'Many', chapter: 'tradeoff', title: 'Many requests at once',
    body: [
      `<p>Now send several requests at the same moment. A shell loop does it: ${cmd('many')}. The flag ignore_eos keeps the model going past its stop token (the README: ${code('ignoreEos')}), so each answer is exactly ${SWEEP.answer} tokens. Our run of this loop: ${LOOP.requests} answers, then /metrics read n_decode_total ${LOOP.decodes} and n_busy_slots_per_decode ${LOOP.busy}: every step served all ${LOOP.requests}. We read /metrics on a freshly started server, so the counters began at zero. On a server that has already answered requests, subtract the n_decode_total you read before the loop (it is a running total); n_busy_slots_per_decode is an average since the start, so it reads ${LOOP.busy} only on a fresh server (next step).</p>`,
      `<p>For the numbers below we sent ${SWEEP.n.join(', ')} requests at once from a small Python script, with the same kind of counting prompt, ${SWEEP.rounds} rounds each. Single rounds varied a lot on this laptop (other apps were open), so total speed is the middle (median) round, and each request's speed is the median over all requests of all rounds.</p>`,
      `<p>Total speed is all answer tokens divided by the time from the first send to the last reply; each request's speed is the engine's own timings. ${s.four.n} requests together made ${f1(s.four.total)} tokens per second, ${f1(s.batchGain)}× (worked out) the ${f1(s.one.total)} of one request alone, while each of them got ${f1(s.four.each)} instead of ${f1(s.one.each)}.</p>`,
      `<p>The engine took about ${s.one.steps} steps (llama_decode calls; single rounds ${SWEEP.stepsLo[0]} to ${s.stepsHiInSlots}) for ${s.below.join(', ')} or ${SLOTS} requests: every step served all of them at once: batched decoding (lesson 5.3). It is more than ${SWEEP.answer}, which fits the prompt itself taking a step or two (our reading of the numbers).</p>`,
      `<p>${eight.n} is past the ${SLOTS} slots: ${WATCH.running} ran while ${WATCH.waiting} waited (/metrics showed requests_deferred ${WATCH.waiting}), so it took ${eight.steps} to ${SWEEP.stepsHi[SWEEP.stepsHi.length - 1]} steps, two rounds, and the total stayed at ${f1(eight.total)}.</p>`,
    ],
    callout: { kind: 'warn', text: 'Batching buys total speed with each request\'s speed. Past the slot count, more requests only wait (lesson 5.15).' },
    changes: [['+', `${s.four.n} at once: ${f1(s.batchGain)}× the total`]], metrics: chips(C, fmtMiB(small.plan.total), WATCH.running, WATCH.waiting),
    scene: () => barsCard('Tokens/s, all requests together', s.sweep.map((x) => ({
      label: `${x.n} at once`, v: x.total, text: `${f1(x.total)} (${f1(x.each)} each)`, color: x.n > SLOTS ? 'var(--c-d)' : 'var(--c-a)',
    })), `${SLOTS} slots: the rest wait`, 250),
  },
  {
    short: 'Counters', chapter: 'technique', title: 'Read the counters',
    body: [
      `<p>${cmd('metrics')} returns plain text in the format of Prometheus, a common monitoring tool: a # HELP line explaining each counter, then its value. Totals only grow; for a rate, read twice and divide the difference by the seconds between the reads.</p>`,
      `<p>Ours after all the runs: prompt_tokens_total ${fmtInt(METRICS.prompt)} ("${say('helpPromptText')}"), prompt_tokens_cached_total ${fmtInt(METRICS.cached)}, n_decode_total ${fmtInt(METRICS.decodes)} (llama_decode calls, one per step), n_busy_slots_per_decode ${METRICS.busyPerDecode} and n_tokens_max ${fmtInt(METRICS.tokensMax)} ("${say('helpMaxText')}").</p>`,
      `<p>So ${fmtInt(METRICS.cached)} ÷ (${fmtInt(METRICS.prompt)} + ${fmtInt(METRICS.cached)}) = ${pct(s.cachedShare)} of all prompt tokens came from the cache (the first counter leaves cached tokens out). A busy slot made ${f1(s.perSlotTps)} tokens per second on average: ${fmtInt(METRICS.predicted)} tokens in ${f1(METRICS.predictedSeconds)} seconds of slot time (tokens_predicted_total ÷ tokens_predicted_seconds_total). And a step served ${METRICS.busyPerDecode.toFixed(2)} slots on average.</p>`,
      `<p>${cmd('slots')} shows each slot. In the ${eight.n}-request run, a little after the start, all ${SLOTS} were processing, about ${BUSY.decoded} tokens into their answers, each with n_ctx ${fmtInt(BUSY.ctxSlot)}: in one shared pool, every slot may use all the cells.</p>`,
    ],
    callout: { kind: 'tip', text: 'requests_deferred above zero means requests are waiting for a slot. Under load, it is the first counter to watch.' },
    changes: [['+', 'counters since the start']], metrics: chips(C, fmtMiB(small.plan.total), 0, 0),
    scene: () => termCard(`$ curl -s …:${PORT}/metrics`, [
      `llamacpp:prompt_tokens_total ${METRICS.prompt}`, `llamacpp:prompt_tokens_cached_total ${METRICS.cached}`, `llamacpp:n_decode_total ${METRICS.decodes}`,
      `llamacpp:n_busy_slots_per_decode ${METRICS.busyPerDecode}`, `llamacpp:n_tokens_max ${METRICS.tokensMax}`,
    ], 'counters since the start'),
  },
  {
    short: 'How full', chapter: 'insight', title: 'How full is the cache, really?',
    body: [
      `<p>The plan reserved ${fmtInt(small.ctx)} cells. How many held tokens? When a counting request finished, the log said ${code('held')}: ${SWEEP.prompt} prompt tokens plus ${SWEEP.answer} answer tokens, minus the last one. (The loop's prompt, counting from one, is ${LOOP.prompt} tokens, so its requests ended at ${LOOP.held}.) The last token is sampled but never fed back, so it has no K and V (the same as in vLLM, lesson 5.19).</p>`,
      `<p>In the four-at-once counting run, the ${SLOTS} slots together held at most ${SLOTS} × ${HELD} = ${fmtInt(s.peak)} tokens (worked out from the log, not read at one moment): ${pct(s.useSmall)} of the cells. With no -c it would have been ${pctAuto(s.useBig)} of ${fmtInt(big.ctx)}. The longest single sequence the server saw (n_tokens_max) was ${fmtInt(METRICS.tokensMax)} tokens: alone, ${pct(s.longestShare)} of the ${fmtInt(small.ctx)} cells.</p>`,
      `<p>So the measure that tells you how full the cache is: tokens held ÷ cells reserved. And size the context from the lengths you really see, not from the model's maximum.</p>`,
    ],
    callout: { kind: 'warn', text: 'A GPU memory graph near full says nothing about load: the engine reserved that memory when it started.' },
    changes: [['+', `at most ${pct(s.useSmall)} of the cells used`]], metrics: chips(C, fmtMiB(small.plan.total), WATCH.running, WATCH.waiting),
    scene: () => useCard(`at most ${pct(s.useSmall)} in use`),
  },
  {
    short: 'vLLM', chapter: 'technique', title: 'The same on vLLM (not run here)',
    body: [
      `<p>We did not run vLLM on this laptop. Its docs start a server with ${cmd('vllm')}, on port ${VLLM_PORT} by default, and read the counters with ${cmd('vllmMetrics')}.</p>`,
      `<p>At start it logs what it planned, in a line of the form <code>GPU KV cache size: … tokens, Maximum concurrency for … tokens per request: …x</code>: the KV cache in tokens, and how many requests of the longest allowed length fit at once. Like --fit, it sizes the cache from the memory it finds. For gpu_memory_utilization, the share of GPU memory it may use, its code says: "${say('vllmUtil')}"; and the extensible cache is the default on NVIDIA and AMD GPUs (${code('vllmExt')}…).</p>`,
      `<p>The counters to watch: vllm:num_requests_running and vllm:num_requests_waiting, vllm:kv_cache_usage_perc ("${say('vllmUsageText')}"), and the time-to-first-token and inter-token histograms (lesson 5.4). Counters show up with _total added, as the docs list them: ${code('vllmTotal')}</p>`,
    ],
    callout: { kind: 'insight', text: 'Ask any engine the same four things: what it reserved, how full its cache is, how many requests wait, and how fast each one goes. Lesson 5.19 follows one request through vLLM\'s code.' },
    changes: [['+', 'vLLM: the same questions']], metrics: chips('—', '—', 0, 0),
    scene: () => termCard(`vLLM ${VLLM_VERSION}, from its docs and code`, [`$ ${CMD.vllm}`, 'vllm:num_requests_running', 'vllm:num_requests_waiting', 'vllm:kv_cache_usage_perc', 'vllm:time_to_first_token_seconds'], 'not run here'),
  },
];

// ---------- extras: calculator, code, quiz, sources -------------------------

function tryIt(el) {
  el.innerHTML = `
    <h2>Try it: reserve a cache</h2>
    <p class="lead">${MODEL.name}: ${fmtInt(KV_PER_TOKEN)} bytes of K and V per token. ${SLOTS} slots, one shared pool of cells. Working memory and weights come on top.</p>
    <div class="calc">
      <div>
        <label for="c-ctx">Context, -c (cells)</label>
        <select id="c-ctx">${TRY.ctx.map((c) => `<option value="${c}"${c === small.ctx ? ' selected' : ''}>${fmtInt(c)}</option>`).join('')}</select>
        <label for="c-n">Requests at once: <span class="val" id="c-n-v"></span></label>
        <input type="range" id="c-n" min="${TRY.requests.min}" max="${TRY.requests.max}" step="1" value="${SLOTS}" />
        <label for="c-t">Tokens per request: <span class="val" id="c-t-v"></span></label>
        <input type="range" id="c-t" min="${TRY.tokens.min}" max="${TRY.tokens.max}" step="${TRY.tokens.step}" value="${TRY.tokens.start}" />
        <div class="out" id="c-out" aria-live="polite"></div>
        <div class="note" id="c-note" aria-live="polite"></div>
      </div>
      <div><svg viewBox="0 0 900 560" id="c-svg" class="stage" role="img" aria-label="Cells reserved and cells in use"></svg></div>
    </div>`;
  const $ = (id) => el.querySelector('#' + id);
  const update = () => {
    const ctx = +$('c-ctx').value, n = +$('c-n').value, t = +$('c-t').value;
    const running = Math.min(n, SLOTS), held = running * t, share = held / ctx;
    $('c-n-v').textContent = fmtInt(n); $('c-t-v').textContent = fmtInt(t);
    $('c-out').innerHTML = [
      ['K and V reserved', fmtMiB(kvMiB(ctx))], ['Running / waiting', `${running} / ${n - running}`], ['Tokens held', fmtInt(held)], ['Share of the cells', pctAuto(share)],
    ].map(([k, v]) => `<div class="metric set"><div class="k">${k}</div><div class="v">${v}</div></div>`).join('');
    $('c-note').textContent = held > ctx ? `More tokens than the pool's ${fmtInt(ctx)} cells: these requests cannot all be held at once.` : `${fmtInt(ctx - held)} cells free.`;
    $('c-note').className = held > ctx ? 'note bad' : 'note';
    paint($('c-svg'), () => barsCard('Cells', [
      { label: 'reserved', v: ctx, text: fmtInt(ctx), color: 'var(--c-b)' },
      { label: 'holding', v: Math.min(held, ctx), text: fmtInt(held), color: held > ctx ? 'var(--c-d)' : 'var(--c-a)' },
    ], `${pctAuto(Math.min(share, 1))} in use`));
  };
  el.addEventListener('input', update);
  let timer;
  window.addEventListener('resize', () => { clearTimeout(timer); timer = setTimeout(update, 200); });
  update();
}

export const lesson = {
  id: 'run-engine', number: '5.18', track: 'Track 5: Inference engineering', section: 'D. Inside an engine',
  title: 'Launch, query and read an engine',
  summary: 'llama.cpp\'s server on a laptop: start it, send plain, thinking, streamed and parallel requests, and read its log and counters.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '5.19 One request through an engine', nextHref: '#/5.19/1',
  metrics: [{ key: 'run', label: 'Server' }, { key: 'mem', label: 'GPU plan' }, { key: 'req', label: 'Running / waiting' }],
  legend: [],
  goals: [
    { text: 'Start a server and read what its log decided', step: 2 },
    { text: 'Where the memory goes, and how -c changes it', step: 3 },
    { text: 'Plain, thinking, streamed and repeated requests', step: 5 },
    { text: 'Batching, waiting and how full the cache is', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    tryit: tryIt,
    code: (el) => codeCell(el, new URL('./kv_run_engine.py', import.meta.url), 'Read a saved /metrics page the way a monitor would. Set LIVE = True to read your own server instead (on your computer, not in this page).'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/run-engine/math.js'),
  },
};
