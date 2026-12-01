// Lesson 5.6: from HTTP to tokens. Every fact comes from ./math.js; no number is typed here
// (tests/check-t5-http-tokens.mjs fails if one is).
import {
  story, quiz, say, CHAT, SPECIAL, STOP, INTERVALS, EXPR, FORMULA, CMD, jsonLine, VERSION, SOURCES, CHECKED, WORK, DEEPER, REQ, BLOCK,
  fmtInt, fmtMs, fmtMB, fmtKiB, times,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const c1 = s.cancel[0], c2 = s.cancel[1], c3 = s.cancel[2];

const steps = [
  {
    short: 'The path', chapter: 'problem', title: 'Between the HTTP request and the GPU',
    body: [
      `<p>A chat app sends a list of messages over HTTP and wants words back, one after another, and a stop button that works. The GPU only knows token ids. The API server, the front part of vLLM ${VERSION}, closes that gap with three jobs.</p>`,
      `<p>First, it turns the messages into token ids with the model's <b>chat template</b> (a small text recipe that comes with the model). Second, it turns each new token id back into text and sends it on as a <b>stream</b>. Third, when the client leaves, it tells the engine to drop the request and free its memory.</p>`,
      `<p>We follow one chat on one H100 with Qwen3-8B, the chat of lesson 5.19: ${fmtInt(REQ.P)} prompt tokens and ${fmtInt(REQ.O)} answer tokens, at the ${fmtMs(s.plain)} decode floor of our model (lesson 5.28). That floor is arithmetic, not a measured step.</p>`,
    ],
    callout: { kind: 'insight', text: 'The GPU works in token ids; the API layer owns the words, the stream and the stop button.' },
    changes: [['+', 'template in, pieces out, abort on exit']], metrics: chips('API server', 'CPU work', 'text, not ids'),
    scene: () => textCard('Between HTTP and the engine', [
      'in: messages become token ids',
      'out: token ids become text pieces',
      'and: a closed tab frees memory',
    ], 'three jobs'),
  },
  {
    short: 'Template', chapter: 'concept', title: 'The chat template: messages to one string',
    body: [
      `<p>A model reads one long text, not a list of messages. The template, a short program stored in the model's <code>tokenizer_config.json</code>, writes the list out as one string with role markers. For a system message, Qwen3's template has: ${code('tplSystem')} For every other message: ${code('tplUser')}</p>`,
      `<p>Our two messages, the pair used in TGI's streaming example, come out as: ${raw(jsonLine(s.text))}</p>`,
      `<p>That string is then split into token ids. The shown text is our own reading of the template's simple path (system message, user message, generation prompt); the real template also handles tools and earlier assistant turns. The point to keep: the model never sees your messages, only this string, so a wrong template means a wrong prompt.</p>`,
    ],
    callout: { kind: 'warn', text: 'The prompt the model sees is the template\'s output. Use the model\'s own template.' },
    changes: [['+', 'role markers around every message']], metrics: chips('API server, CPU', 'one text render', 'one string'),
    scene: () => textCard('The rendered prompt (our subset)', s.text.trimEnd().split('\n'), 'one string'),
  },
  {
    short: 'Markers', chapter: 'concept', title: 'Special markers, and how a reply ends',
    body: [
      `<p>The markers ${raw(CMD.startTok)} and ${raw(CMD.endTok)} are <b>special tokens</b>: each is one entry in the vocabulary, with its own id (${fmtInt(SPECIAL.imStart)} and ${fmtInt(SPECIAL.imEnd)} in Qwen3-8B's tokenizer config), not a string of letters. Our prompt has ${s.starts} starts and ${s.ends} ends, ${s.markers} markers in all, plus ordinary tokens for the role words, the text and the line breaks (we have no tokenizer saved, so we do not count those).</p>`,
      `<p>The end marker also stops the reply. The same config says: ${code('eos')} The template writes it after every finished message, so the model learned to write it after its own. The scheduler checks each new token against it with ${code('eosCheck')} and then runs ${code('checkStop')}</p>`,
      `<p>So one marker plays two roles: it closes a turn in the prompt, and it is the signal that the answer is done.</p>`,
    ],
    callout: { kind: 'insight', text: 'The end-of-turn token closes each message in the prompt and ends the reply.' },
    changes: [['+', `${s.markers} special tokens in the prompt`]], metrics: chips('prompt and stop check', `${s.markers} special markers`, 'a reply that ends'),
    scene: () => tableCard('Qwen3-8B markers', [['marker', 14, 'start'], ['token id', 406, 'end']], [
      [CMD.startTok, fmtInt(SPECIAL.imStart)],
      [CMD.endTok, fmtInt(SPECIAL.imEnd)],
      ['in our prompt', String(s.markers)],
    ], `${s.markers} markers`, 2),
  },
  {
    short: 'Switches', chapter: 'concept', title: 'What a request can change in the template',
    body: [
      `<p>The template takes inputs besides the messages. The first is a request field, in vLLM's own words: "${say('addGen')}" It is on by default, and it is what adds the open assistant turn at the end: ${code('tplGen')}</p>`,
      `<p>The second is open-ended, again in vLLM's words: "${say('kwargs')}" For Qwen3 the useful one is <code>enable_thinking</code>. The template checks ${code('tplThink')} and then writes ${code('tplEmpty')} The model is handed an empty thinking block, so it skips straight to the answer. In our example that is ${s.offExtra} more characters at the end of the prompt, and fewer tokens generated for thinking.</p>`,
      `<p>A third switch lets you start the model's reply for it: "${say('prefill')}" It cannot be combined with the generation prompt.</p>`,
    ],
    callout: { kind: 'tip', text: `Send ${CMD.kwargs} on each request, or set it as a server default (vLLM's --default-chat-template-kwargs option), when you want no thinking.` },
    changes: [['~', 'template inputs change the prompt text']], metrics: chips('API server, CPU', `${s.offExtra} extra characters`, 'thinking off'),
    scene: () => tableCard('The end of the prompt', [['setting', 14, 'start'], ['it ends with', 406, 'end']], [
      ['default', 'assistant turn open'],
      ['thinking off', '+ empty think block'],
      ['extra characters', String(s.offExtra)],
    ], 'the template decides', 1),
  },
  {
    short: 'Streaming', chapter: 'concept', title: 'Streaming: one data line per piece',
    body: [
      `<p>TGI's docs define it: "${say('tgiStream')}" Their reason: "${say('tgiStop')}" And their example: "${say('tgiWait')}" Decoding is no faster; the user just starts reading sooner.</p>`,
      `<p>On the wire it is Server-Sent Events (SSE), a plain HTTP response that stays open while the server writes one text event after another. "${say('tgiSse')}" vLLM does the same on its chat route: each piece is one text event, ${code('sse')} and the stream ends with ${code('done')} The first event is different: the loop handles it separately (${code('first')}), and that is where the reply's role goes (our reading of the code).</p>`,
      `<p>Our arithmetic for the ${REQ.O}-token reply at the ${fmtMs(s.plain)} floor: once the prompt has been read (lesson 5.2), a reader without streaming waits ${fmtMs(s.whole, 0)} for the first word; with streaming, ${fmtMs(s.plain)}. The last word arrives at the same time either way. Ask for a usage line with ${raw(CMD.usage)} and vLLM sends it after the last piece (${code('usage')}).</p>`,
    ],
    callout: { kind: 'insight', text: 'Streaming moves the first word earlier; the last word stays where it was.' },
    changes: [['+', 'one data line per piece'], ['-', 'the wait for the first word']], metrics: chips('HTTP response', `${fmtMs(s.plain)} per piece`, 'text sooner'),
    scene: () => barsCard('Wait for the first words, decode floor', [
      { label: 'no streaming', v: s.whole, text: fmtMs(s.whole, 0), color: COL.changed },
      { label: 'streaming', v: s.plain, text: fmtMs(s.plain), color: COL.hit },
    ], 'text sooner'),
  },
  {
    short: 'Pieces', chapter: 'concept', title: 'From token ids back to text',
    body: [
      `<p>The engine returns ids. A piece of text is made by an <b>incremental detokenizer</b>, which decodes one new id at a time while remembering what came before. In vLLM: ${code('decodeStream')} It is set up with the prompt first: ${code('prime')}</p>`,
      `<p>Why not decode each id alone? A token does not always end where a character ends. vLLM's own code mentions the case where a tokenizer yields "${say('badUtf8')}" and resets its stream. A piece of text can only be sent when it is whole, so the detokenizer returns what is complete so far.</p>`,
      `<p>Whether the engine sends the whole text so far or only the new part depends on the output kind. For streaming requests: ${code('kind')} Streaming sends only the new part each time; otherwise the engine waits and returns one finished reply.</p>`,
    ],
    callout: { kind: 'tip', text: 'Text pieces are made on the CPU, per request, after every step.' },
    changes: [['+', 'incremental detokenizer per request']], metrics: chips('API process, CPU', 'one decode per token', 'whole characters'),
    scene: () => textCard('One new token id', [
      'detokenizer adds the id to its state',
      'it returns the new, complete text',
      'the front end wraps it as a data line',
    ], 'ids to text'),
  },
  {
    short: 'Stop strings', chapter: 'concept', title: 'Stop strings: the text lags on purpose',
    body: [
      `<p>The end token is checked by the scheduler, but a <b>stop string</b> (text you ask the server to stop at, such as a marker line) is a property of the text, so it is found in the API process: ${code('stopAbort')} The engine is then told to abort the request.</p>`,
      `<p>A stop string can arrive in pieces: ${raw(STOP.parts.map((t) => jsonLine(t)).join(', '))}. The text so far may be the start of it, and a client cannot take text back. So the front end holds characters back: "${say('hold')}" The size: ${code('bufLen')}, that is ${FORMULA.buffer}. Here ${s.held} characters for ${raw(CMD.stop)}.</p>`,
      `<p>Our toy replays this (same code in the page's Python cell): after the match, the stop string is cut and what was held back is sent, so the client never sees it. The price is that text trails by up to ${s.held} characters while stop strings are on.</p>`,
    ],
    callout: { kind: 'warn', text: 'With stop strings, the stream lags by the longest stop string minus one character.' },
    changes: [['+', `${s.held} characters held back`]], metrics: chips('API process, CPU', `${s.held} characters late`, 'marker never sent'),
    scene: () => tableCard('Stop string toy (our simulation)', [['step', 14, 'start'], ['token', 70, 'start'], ['sent', 406, 'end']],
      s.stop.rows.map((r) => [String(r.step), jsonLine(r.token), jsonLine(r.delta)]), `hold back ${s.held}`, s.stop.rows.length - 1),
  },
  {
    short: 'Cancel', chapter: 'concept', title: 'The user leaves: from disconnect to abort',
    body: [
      `<p>A closed tab does not tell the GPU anything; the API server has to notice. The chat route is wrapped for this (${code('route')}). The wrapper starts two tasks, one doing the work and one waiting for the disconnect: "${say('race')}" For streaming, the response object takes over the listening: "${say('streamListen')}"</p>`,
      `<p>The cancel reaches the engine's front: "${say('genCancel')}" The abort is logged as ${code('abortLog')} and sent to the core: ${code('coreAbort')} The scheduler's own note: "${say('schedAbort')}"</p>`,
      `<p>Our reading: without that chain, the server would keep decoding words nobody reads, and hold their KV cache while it did.</p>`,
    ],
    callout: { kind: 'insight', text: 'Closing the connection is the cancel button: the server cancels the handler and aborts the request.' },
    changes: [['+', 'disconnect listener per request']], metrics: chips('API server and core', 'a task per request', 'work stops'),
    scene: () => textCard('A closed connection', [
      'the disconnect message arrives',
      'the handler task is cancelled',
      'the engine aborts the request',
      'the scheduler frees its blocks',
    ], 'cancel chain'),
  },
  {
    short: 'What it frees', chapter: 'concept', title: 'What a cancel gives back',
    body: [
      `<p>The scheduler frees the request's cache: "${say('freeDoc')}" The cache holds a key and a value for every token read so far: ${EXPR.per} = ${fmtInt(s.per)} bytes, ${fmtKiB(s.per)} per token (Qwen3-8B config; lesson 5.7).</p>`,
      `<p>Blocks hold ${BLOCK} tokens each (lesson 5.8). Block count: ${FORMULA.blocks}. If the user leaves after ${c2.n} tokens: ${EXPR.blocks} = ${c2.blocks} blocks, up to ${fmtMB(c2.bytes)} (our arithmetic; the exact count can differ by a token). Leaving after the first token: ${c1.blocks} blocks. After the whole reply: ${c3.blocks}. The prompt fills almost all of these blocks, so even a cancel after the first token frees nearly everything the request will ever hold.</p>`,
      `<p>It also saves the steps that would have run: ${c2.restSteps} of them at ${fmtMs(s.plain)} is ${fmtMs(s.waste, 0)} of one batch slot. The blocks go back in reverse order: "${say('tailFirst')}" Our reading: the prompt's blocks can stay in the prefix cache (lesson 5.23), so a retry can start from them.</p>`,
    ],
    callout: { kind: 'tip', text: 'A cancel frees the whole cache of that request; the prompt is most of it.' },
    changes: [['-', `${fmtMB(c2.bytes)} of KV cache`]], metrics: chips('GPU memory', `${c2.blocks} blocks after ${c2.n} out`, `${c2.restSteps} steps saved`),
    scene: () => tableCard('Leaving early (our arithmetic)', [['leaves after', 14, 'start'], ['blocks', 250, 'end'], ['KV cache', 406, 'end']],
      s.cancel.map((c) => [`${c.n} out`, String(c.blocks), fmtMB(c.bytes)]), 'blocks come back', 1),
  },
  {
    short: 'Chunk size', chapter: 'concept', title: 'How often to send a piece',
    body: [
      `<p>One data line per token means many small writes and many small reads for the client. vLLM lets a request batch tokens: "${say('interval')}" The rule in the output processor: ${code('sendRule')}</p>`,
      `<p>Our count for the ${REQ.O}-token reply under that rule: ${s.pieces.map((p) => `${p.n} pieces at interval ${p.k}`).join('; ')}. The first piece goes at once, so the wait for the first word does not change; the text just arrives in bigger steps.</p>`,
      `<p>Leave it at the default for a chat window. Consider a larger value when many clients stream at once and the front end or a proxy is the limit; check it by counting pieces and by reading the result as a user would.</p>`,
    ],
    callout: { kind: 'tip', text: 'A larger stream interval means fewer pieces and a choppier read; the first piece is never delayed.' },
    changes: [['~', 'fewer, bigger pieces']], metrics: chips('API process', `${s.pieces[1].n} pieces at ${s.pieces[1].k}`, 'first piece on time'),
    scene: () => barsCard('Pieces for one reply (our count)', s.pieces.map((p) => ({ label: `every ${p.k}`, v: p.n, text: String(p.n), color: COL.mixed })), 'fewer, bigger'),
  },
  {
    short: 'Recap', chapter: 'result', title: 'The three jobs, in order',
    body: [
      `<p>Before the GPU: the template writes the messages as one string with markers, and the tokenizer turns it into ids. Switches such as thinking off change that string.</p>`,
      `<p>After each step: a detokenizer turns new ids into whole text; stop strings are found there and cost a few characters of delay; each piece becomes one data line. A closed connection becomes an abort that frees the request's blocks (${c2.blocks} of them for our chat at ${c2.n} tokens).</p>`,
      `<p>Next: how many bytes a token costs and how many chats fit in memory (lesson 5.7).</p>`,
    ],
    callout: { kind: 'tip', text: 'Template in, pieces out, abort on exit: all three live in the API layer, on the CPU.' },
    changes: [['+', 'template, stream, abort']], metrics: chips('API layer', 'CPU, per request', 'clean finish'),
    scene: () => textCard('From HTTP to tokens and back', [
      'template: messages to one string',
      'stream: ids to text, one line each',
      'stop: strings held back, ends found',
      'cancel: disconnect frees the blocks',
    ], 'in, out, abort'),
  },
];

export const lesson = {
  id: 't5-http-tokens', number: '5.6', track: 'Track 5: Inference engineering', section: 'A. One request',
  title: 'From HTTP to tokens',
  summary: `How a chat request becomes token ids through the template, how tokens come back as a stream, and how a closed connection frees the GPU's memory in vLLM ${VERSION}.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '5.7 Sizing the KV cache', nextHref: '#/5.7/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What the chat template writes', step: 2 },
    { text: 'How a reply streams and stops', step: 5 },
    { text: 'Why stop strings lag', step: 7 },
    { text: 'What a cancel frees', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t5-http-tokens.py', import.meta.url), 'The rendered prompt, the stop-string toy, the pieces per stream interval and the blocks a cancel frees. Change the stop string, the interval or the cancel point and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t5-http-tokens/math.js'),
  },
};
