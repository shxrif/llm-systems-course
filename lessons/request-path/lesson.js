// Lesson 5.19: One request through an engine. Every fact comes from ./math.js; no number is typed here
// (tests/check-request.mjs fails if one is).
import { story, quiz, requestPlan, REQ, BLOCK, BUDGET, VERSION, ID_RANDOM, TRY, M, G, say, SOURCES, CHECKED, fmtInt, fmtMs, fmtMB } from './math.js';
import { pill, labelScaleNow } from '../../js/iso.js';
import { asCard } from '../../js/cards.js';
import { WORK, DEEPER } from './math.js';
import { workBox, deeperBox } from '../../js/extras.js';
import { paint } from '../../js/player.js';
import { codeCell, quizBox, sourcesBox } from '../../js/extras.js';
import { t2, card } from '../paged-attention/lesson.js';

const s = story(), p = s.plan, total = REQ.P + REQ.O;
const metric = (v, tone, sub) => ({ v, tone, sub });
const code = (k) => `<code>${say(k).replace(/</g, '&lt;')}</code>`;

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
// The three places a request visits; the one it is in now is filled.
const BOXES = [['api', 'API server', 'HTTP, tokens'], ['core', 'engine core', 'scheduler, KV'], ['worker', 'worker (GPU)', 'model, sampler']];
function mapCard(active, line, hero) {
  const W = 420, H = 206, bw = 120, gap = 16, y0 = 40, bh = 80;
  let inner = t2(14, 26, `vLLM ${VERSION}: where the request is`, { size: 14, weight: 700 });
  BOXES.forEach(([key, name, sub], i) => {
    const x = 14 + i * (bw + gap), on = key === active;
    inner += `<rect x="${x}" y="${y0}" width="${bw}" height="${bh}" rx="8" class="bar" fill="${on ? 'var(--c-a)' : 'none'}"/>`;
    inner += t2(x + bw / 2, y0 + 32, name, { size: 14, weight: 700, anchor: 'middle', cls: on ? 'num' : '' }) + t2(x + bw / 2, y0 + 58, sub, { size: 14, anchor: 'middle', cls: on ? 'num' : 'muted' });
  });
  inner += t2(14 + bw + gap / 2, y0 + bh + 24, 'ZMQ', { size: 14, anchor: 'middle', cls: 'muted' }) + t2(14 + 2 * bw + gap * 1.5, y0 + bh + 24, 'call or queue', { size: 14, anchor: 'middle', cls: 'muted' });
  inner += t2(14, H - 14, line, { size: 14 });
  return place(W, H, inner, hero);
}

// ---------- steps -----------------------------------------------------------------

const chips = (where, tokens, blocks, tone = '') => ({ where: metric(where, tone, 'where the request is'), tok: metric(`${fmtInt(tokens)} / ${fmtInt(total)}`, tone, 'tokens so far (with any newly sampled one) of prompt + answer'), blk: metric(String(blocks), tone, `cache blocks of ${BLOCK} tokens`) });
const ex = s.example, pl = s.place;

const steps = [
  {
    short: 'Press send', chapter: 'problem', title: 'What happens after you press send?',
    body: [
      `<p>A chat app sends vLLM ${VERSION} a request: a ${fmtInt(REQ.P)}-token prompt that will get a ${fmtInt(REQ.O)}-token answer (lesson 5.16's conversation medians), streamed back token by token. The server runs ${M.name} on one ${G.name}.</p>`,
      `<p>Alone on the GPU, the first token could come back after about <b>${fmtMs(p.ttft)}</b> of GPU work and the whole answer after about <b>${fmtMs(p.total)}</b> (floors, as in lesson 5.16). On a server busy with chat, each step takes about ${fmtMs(s.busy.step.s)}, so the answer takes about ${fmtMs(s.busyAnswer)}.</p>`,
      `<p>In between, the request crosses processes, waits in a queue, gets cache blocks, joins ${p.steps} engine steps and is streamed back. This lesson follows it through vLLM's own code, naming the classes it passes.</p>`,
    ],
    callout: { kind: 'insight', text: `Every class and function name here is quoted from the vLLM ${VERSION} source files. Older tutorials use names from vLLM's old engine; they don't match this code.` },
    changes: [['+', `one request: ${fmtInt(REQ.P)} in, ${fmtInt(REQ.O)} out`]], metrics: chips('client', 0, 0),
    scene: () => mapCard('', 'three places, one request', `${p.steps} steps from send to done`),
  },
  {
    short: 'Processes', chapter: 'concept', title: 'Up to three processes',
    body: [
      `<p>vLLM serves from separate operating-system processes (a process is a running program with its own memory; a thread is a worker inside one process, sharing its memory). The <b>API server</b> takes HTTP requests on an asyncio event loop, started by ${code('uvloop')}: one loop that serves many waiting connections and must never be held up by slow work. Its engine client, AsyncLLM, does not run the model: "${say('separate')}"</p>`,
      `<p>The <b>engine core</b> runs the scheduler and the KV cache manager in a loop. It talks to the API server over ZMQ, a messaging library: "${say('zmq')}". Inside the engine core, "${say('threads').replace('# ', '')}": one thread receives, one sends, and the busy loop in between runs the engine.</p>`,
      `<p>The <b>workers</b> run the model on the GPUs. With one GPU, as in our example, the worker runs inside the engine core process and is called directly, so our request touches two processes. With several GPUs, the workers get their own processes (${code('workerName')}), as many as the ways the model is split across the GPUs (lesson 5.38).</p>`,
    ],
    callout: { kind: 'tip', text: 'Why separate processes? While the GPU runs a step, the API server can keep accepting and streaming, and the engine core\'s threads can receive the next requests.' },
    changes: [['+', 'API server · engine core · workers']], metrics: chips('client', 0, 0),
    scene: () => mapCard('', 'one GPU: the worker runs in the engine core', 'up to three processes'),
  },
  {
    short: 'Text to tokens', chapter: 'technique', title: 'In the API server: from text to token ids',
    body: [
      `<p>The POST to ${code('route')} reaches ${code('handler')}. A wrapper races the handler against a listener for the client hanging up (${code('cancel')}); for a streamed answer, "${say('streamListen')}"</p>`,
      `<p>A renderer turns the chat messages into one prompt with the model's chat template, then into token ids. The code is ${code('template')} for the template and ${code('tokenize')} for the token ids. Both run on a thread pool, a set of helper threads for slow jobs (${code('tokenizeAsync')}), so the event loop stays free for other requests. Tokenizing happens here, before the engine's queue (lesson 5.6 covers templates and streaming).</p>`,
      `<p>The request gets an id, ${code('reqId')}, and its options become sampling parameters. Because it streams, it asks for each new piece as it comes: ${code('kind')}.</p>`,
    ],
    callout: { kind: 'warn', text: 'Some diagrams put tokenization after the queue. In vLLM it runs in the API server, before the request reaches the engine core.' },
    changes: [['+', `${fmtInt(REQ.P)} token ids`]], metrics: chips('API server', 0, 0),
    scene: () => mapCard('api', `chat template, then ${fmtInt(REQ.P)} token ids`, 'text becomes token ids'),
  },
  {
    short: 'Into the engine', chapter: 'technique', title: 'Into the engine core',
    body: [
      `<p>AsyncLLM's add_request builds an EngineCoreRequest and gives it an internal id with ${ID_RANDOM} random characters added (${code('internalId')}). It also makes a queue where this request's outputs will land (${code('queue')}).</p>`,
      `<p>Then it sends an ADD message over ZMQ: ${code('add')}. The engine core runs in its own process (${code('proc')}).</p>`,
      `<p>There, the input thread decodes the message and builds the scheduler's Request object: "${say('parallelInit')}". It drops the request into a queue for the busy loop, whose first job each turn is: ${code('busy')}.</p>`,
    ],
    callout: { kind: 'insight', text: 'One message carries the whole request into the engine core. The answer will come back over a second ZMQ connection, a little after every step.' },
    changes: [['+', 'ADD message → engine core']], metrics: chips('engine core', 0, 0),
    scene: () => mapCard('core', 'input thread → queue → busy loop', 'one message in'),
  },
  {
    short: 'Admitted', chapter: 'technique', title: 'Waiting, then admitted',
    body: [
      `<p>The busy loop hands the request to the scheduler, which puts it in its waiting queue. Each step, the scheduler fills a token budget (lesson 5.11): ${code('runningFirst')}, then ${code('waitingNext')}, but only if nothing was paused for memory (lesson 5.13). It doesn't sort requests into prefill and decode: ${code('noPhase')}.</p>`,
      `<p>The block pool itself was set up at startup: the KV cache gets what is left of the GPU memory the server may use, after the weights and working memory (lesson 5.7). The setting's own comment reads: ${code('utilDefault')}… Before admitting a new request, the scheduler asks the KV cache manager which prompt blocks are already cached (prefix caching, on by default: ${code('prefixDefault')}; lesson 5.23). Then it asks for blocks; if there aren't enough free ones, the answer is no (${code('noBlocks')}) and the request keeps waiting.</p>`,
      `<p>Our request is new and its ${fmtInt(REQ.P)} prompt tokens fit in the ${fmtInt(BUDGET)}-token budget, so it is scheduled whole: <b>${p.blocksAtFirst} blocks</b> of ${BLOCK} tokens (${code('blockDefault')}; vLLM may adjust the size to suit the attention backend: ${code('blockBackend')}), the last one ${fmtInt(p.blocksAtFirst * BLOCK - REQ.P)} tokens short of full.</p>`,
    ],
    callout: { kind: 'tip', text: 'A longer prompt than the budget is read in parts over several steps (lesson 5.12); the request stays in the running batch between them.' },
    changes: [['+', `${p.blocksAtFirst} blocks; ${fmtInt(REQ.P)} tokens scheduled`]], metrics: chips('engine core', 0, p.blocksAtFirst),
    scene: () => mapCard('core', `scheduled: ${fmtInt(REQ.P)} tokens, ${p.blocksAtFirst} blocks`, 'admitted: blocks granted'),
  },
  {
    short: 'One step', chapter: 'insight', title: 'One step for everyone',
    body: [
      `<p>The scheduler's decision goes out as a SchedulerOutput: new requests with their block ids, and for requests the workers already know only the difference, newly added blocks (${code('appendBlocks')}) and token counts: "${say('workerCache').replace('# ', '')} need to re-send it every scheduling step."</p>`,
      `<p>The engine core hands it to the executor, its part that sends work to the workers. With one GPU, that is a direct call in the same process (${code('uni')}). With several GPUs, the work is broadcast to every worker process, and one of them sends the result back for all.</p>`,
      `<p>Our request is one row of that step; every running request shares it (lesson 5.11). By default vLLM even schedules the next step while the GPU runs this one (${code('async')}), and applies this step's tokens afterwards (lesson 5.20).</p>`,
    ],
    callout: { kind: 'insight', text: 'With several GPUs, the engine core only sends work to the worker processes and later receives the sampled tokens. With one GPU, as here, the worker lives inside the engine core process and runs the model there.' },
    changes: [['+', 'SchedulerOutput → executor → workers']], metrics: chips('worker', 0, p.blocksAtFirst),
    scene: () => mapCard('worker', 'SchedulerOutput → worker', 'one step, shared by the batch'),
  },
  {
    short: 'In the worker', chapter: 'technique', title: 'In the worker (a map)',
    body: [
      `<p>The worker's model runner, the code that prepares inputs and calls the model, updates its copy of each request, including the block ids, then builds the step's inputs: token ids, positions, and where each token's K and V go.</p>`,
      `<p>That last part is the slot mapping: ${code('slot')}. The ${fmtInt(ex)}th token of our prompt is at position ${fmtInt(ex - 1)} = ${pl.index} × ${BLOCK} + ${pl.offset}, counting from zero: offset ${pl.offset} of the request's block number ${pl.index}. If that block's id in the pool is B, its K and V go to slot B × ${BLOCK} + ${pl.offset}.</p>`,
      `<p>Then the forward pass runs over all ${fmtInt(REQ.P)} prompt tokens, and a separate call samples the next token from the last position's scores. Lesson 5.20 opens this step; lesson 5.21 shows how CUDA graphs speed it up.</p>`,
    ],
    callout: { kind: 'tip', text: 'This first step reads the whole prompt and also produces the first answer token: it is the step that sets the time to first token.' },
    changes: [['+', `first token sampled; ${fmtInt(REQ.P + 1)} tokens`]], metrics: chips('worker', REQ.P + 1, p.blocksAtFirst),
    scene: () => mapCard('worker', `forward pass over ${fmtInt(REQ.P)} tokens, sample`, 'the model runs here'),
  },
  {
    short: 'Back in the core', chapter: 'technique', title: 'Back in the engine core',
    body: [
      `<p>The sampled token goes back to the scheduler's update_from_output, which appends it to the request and checks whether to stop: ${code('checkStop')}.</p>`,
      `<p>Stop means an end-of-sequence token (${code('eos')}), one of the request's stop tokens, or reaching its length limit; if the request asks for it, also repeated text. Not yet, for us.</p>`,
      `<p>The step's outputs go into the output queue, and the output thread sends them back over ZMQ (${code('push')}): one message per step, carrying every request's new tokens.</p>`,
    ],
    callout: { kind: 'insight', text: 'Stop strings (text, not token ids) are checked back in the API server, after decoding the tokens to text; the request is then aborted in the engine core.' },
    changes: [['+', 'token appended; outputs sent']], metrics: chips('engine core', REQ.P + 1, p.blocksAtFirst),
    scene: () => mapCard('core', 'append token, check stop, send outputs', 'outputs go back'),
  },
  {
    short: 'To the user', chapter: 'technique', title: 'Back to the user',
    body: [
      `<p>In the API server, a background task reads the engine core's messages and hands them to the output processor: "${say('detok').replace('# 2) ', '')}". For fast tokenizers: ${code('decodeStream')}.</p>`,
      `<p>The new text lands in the request's own queue. The chat handler turns each piece into a server-sent event: the server keeps one HTTP reply open and writes small text messages into it, each a data: line followed by a blank line (${code('sse')}). The stream ends with ${code('done')}. Lesson 5.6 covers streaming.</p>`,
      `<p>Token counts come back too, but only when the client asks (or the server is set to force them): "${say('usage').replace('# ', '')}" adds a last chunk with prompt, completion and total tokens.</p>`,
    ],
    callout: { kind: 'tip', text: 'The first chunk the user sees is the end of the first step: prompt reading and the first token. That is the time to first token (lesson 5.15 measures it under load).' },
    changes: [['+', 'first token streamed']], metrics: chips('API server', REQ.P + 1, p.blocksAtFirst),
    scene: () => mapCard('api', 'decode to text, stream data: lines', 'first token to the user'),
  },
  {
    short: 'Again', chapter: 'insight', title: `And again, ${REQ.O - 1} more times`,
    body: [
      `<p>Every later step repeats the trip, scheduler to worker to scheduler to API server, with one new token for our request (in plain decoding; with speculative decoding a step can accept several, lesson 5.25): ${p.steps} steps in all, since the prompt step also wrote the first token.</p>`,
      `<p>The cache grows one token per step. A new block opens at tokens ${p.newBlockAt.map(fmtInt).join(' and ')}, so the request ends with <b>${p.blocksAtEnd} blocks</b>, room for ${fmtInt(p.blocksAtEnd * BLOCK)} tokens. Our answer stops at its length limit, so its last token is sampled but never fed back through the model: the cache ends with K and V for ${fmtInt(p.stored)} of the ${fmtInt(total)} tokens, ${fmtMB(p.kvEnd)} at ${fmtInt(p.perToken)} bytes per token (lesson 5.7).</p>`,
      `<p>Alone, each later step takes about ${fmtMs(p.decode / (REQ.O - 1))} at the floor, mostly reading the weights; on a busy chat server, about ${fmtMs(s.busy.step.s)}, because every step also reads new prompts for other requests (lesson 5.16).</p>`,
    ],
    callout: { kind: 'insight', text: 'Most of the request\'s life is this loop: one token, one message back, one chunk to the user, per step.' },
    changes: [['+', `${p.steps} steps; ${p.blocksAtFirst} → ${p.blocksAtEnd} blocks`]], metrics: chips('loop', total, p.blocksAtEnd),
    scene: () => mapCard('core', `${p.steps} steps; ${p.blocksAtEnd} blocks at the end`, 'one token per step'),
  },
  {
    short: 'The end', chapter: 'case', title: 'Finished, paused or cancelled',
    body: [
      `<p><b>Finished.</b> The scheduler frees the request's blocks and tells the workers to drop their copy. "${say('tailFirst')}" The full prompt blocks stay findable: a later request with the same ${fmtInt(s.hit)} first tokens (${p.fullPromptBlocks} full blocks) reuses them and computes only the remaining ${fmtInt(s.hitRest)}. Even a full hit leaves work: "${say('lastToken').replace('# NOTE: ', '')}", and "${say('wholeBlock').replace('# ', '')}" the last token: up to a whole block of ${BLOCK} tokens.</p>`,
      `<p><b>Paused.</b> If memory runs short, the scheduler pauses a running request, with the default first-come-first-served policy the most recently admitted one: its blocks are freed and it goes back to waiting, to be recomputed later (lesson 5.13).</p>`,
      `<p><b>Cancelled.</b> If the client hangs up mid-stream, the streaming response notices and cancels the generator; AsyncLLM.generate catches that (${code('cancelGen')}) and aborts the request, which the engine core finishes as aborted (${code('abort')}), freeing its blocks. Lesson 5.6 covers cancelling.</p>`,
    ],
    callout: { kind: 'warn', text: 'Old tutorials describe a "swapped" queue and a BlockSpaceManager. Those belong to vLLM\'s old engine; in this code a paused request is recomputed, and blocks come from the KV cache manager.' },
    changes: [['+', `blocks freed; ${p.fullPromptBlocks} prompt blocks reusable`]], metrics: chips('done', total, 0),
    scene: () => textCard('Three ways out', [
      ['finished: blocks freed, tail first', true], [`prefix cache keeps ${p.fullPromptBlocks} full prompt blocks`, false, 'muted'],
      ['paused: freed, recomputed later', true], ['cancelled: aborted, freed', true],
    ], 'every path frees the blocks'),
  },
  {
    short: 'Recap', chapter: 'recap', title: 'Recap',
    body: [`<ul class="takeaways">
      <li>The API server turns the chat into token ids, then sends one ADD message over ZMQ to the engine core.</li>
      <li>The engine core's scheduler queues it, finds cached prompt blocks, grants blocks within the token budget, and sends one SchedulerOutput per step to the workers.</li>
      <li>The worker's model runner maps tokens to cache slots, runs the model and samples; the engine core appends the token and checks stop.</li>
      <li>Every step's tokens go back over ZMQ, are decoded to text in the API server and streamed as server-sent events.</li>
      <li>Our request: ${p.steps} steps, ${p.blocksAtFirst} → ${p.blocksAtEnd} blocks; finished, paused or cancelled, its blocks are freed.</li>
    </ul>`],
    callout: { kind: 'next', text: 'Next: 5.20 One engine step.' },
    changes: [], metrics: chips('done', total, 0),
    scene: () => mapCard('', `${p.steps} steps, ${p.blocksAtEnd} blocks, freed at the end`, 'send, schedule, run, stream, free'),
  },
];

// ---------- extras: calculator, code, quiz, sources -------------------------

function tryIt(el) {
  el.innerHTML = `
    <h2>Try it: follow your own request</h2>
    <p class="lead">${M.name} on one ${G.name}, vLLM ${VERSION} defaults: ${BLOCK}-token blocks, ${fmtInt(BUDGET)}-token budget. Times are floors with the GPU to itself.</p>
    <div class="calc">
      <div>
        <label for="r-p">Prompt tokens: <span class="val" id="r-p-v"></span></label>
        <input type="range" id="r-p" min="${TRY.min}" max="${TRY.max}" step="${TRY.step}" value="${REQ.P}" />
        <label for="r-o">Answer tokens: <span class="val" id="r-o-v"></span></label>
        <input type="range" id="r-o" min="${TRY.min}" max="${TRY.max}" step="${TRY.step}" value="${REQ.O}" />
        <div class="out" id="r-out" aria-live="polite"></div>
        <div class="note" id="r-note" aria-live="polite"></div>
      </div>
      <div><svg viewBox="0 0 900 560" id="r-svg" class="stage" role="img" aria-label="Your request's steps and blocks"></svg></div>
    </div>`;
  const $ = (id) => el.querySelector('#' + id);
  const update = () => {
    const P = +$('r-p').value, O = +$('r-o').value, x = requestPlan({ P, O });
    $('r-p-v').textContent = fmtInt(P); $('r-o-v').textContent = fmtInt(O);
    $('r-out').innerHTML = [
      ['Steps to read the prompt', fmtInt(x.chunks)], ['Engine steps in all', fmtInt(x.steps)], ['Blocks after the first token', fmtInt(x.blocksAtFirst)],
      ['Blocks at the end', fmtInt(x.blocksAtEnd)], ['First token, alone', fmtMs(x.ttft)], ['Whole answer, alone', fmtMs(x.total)],
    ].map(([k, v]) => `<div class="metric set"><div class="k">${k}</div><div class="v">${v}</div></div>`).join('');
    $('r-note').textContent = `${fmtMB(x.kvEnd)} of cache at the end; a repeat of this prompt could reuse ${fmtInt(x.fullPromptBlocks)} full blocks (${fmtInt(x.fullPromptBlocks * BLOCK)} tokens).`;
    paint($('r-svg'), () => mapCard('', `${fmtInt(x.steps)} steps, ${fmtInt(x.blocksAtFirst)} → ${fmtInt(x.blocksAtEnd)} blocks`, `${fmtInt(x.steps)} steps from send to done`));
  };
  el.addEventListener('input', update);
  let timer;
  window.addEventListener('resize', () => { clearTimeout(timer); timer = setTimeout(update, 200); });
  update();
}

export const lesson = {
  id: 'request-path', number: '5.19', track: 'Track 5: Inference engineering', section: 'D. Inside an engine',
  title: 'One request through an engine',
  summary: 'A chat request\'s trip through vLLM: API server, engine core, workers and back, named from the source.',
  minutes: 12, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '5.20 One engine step', nextHref: '#/5.20/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'tok', label: 'Tokens' }, { key: 'blk', label: 'Blocks' }],
  legend: [],
  goals: [
    { text: 'The three processes and how they talk', step: 2 },
    { text: 'From text to token ids to an engine request', step: 3 },
    { text: 'Scheduling, blocks and one shared step', step: 5 },
    { text: 'Tokens back to the user, and how a request ends', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    tryit: tryIt,
    code: (el) => codeCell(el, new URL('./kv_request.py', import.meta.url), 'Your request\'s steps, blocks and best-case times. Change the lengths and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/request-path/math.js'),
  },
};
