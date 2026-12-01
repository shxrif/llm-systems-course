// Lesson 5.2: napkin maths for one request. Every fact comes from ./math.js; no number is typed here
// (tests/check-t5-napkin-maths-request.mjs fails if one is).
import {
  story, quiz, say, demo, DEMO, EXPR, FORMULA, VERSION, SOURCES, CHECKED, WORK, DEEPER, CHAT, CTX, CONTEXTS, HYPO,
  fmtInt, fmtMs, fmtUs, fmtGB, fmtSec, times, pct, f1, tps,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), d = demo();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const KV = [['item', 14, 'start'], ['value', 406, 'end']];

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'How fast could one request possibly go?',
    body: [
      `<p>You have a model, a GPU and a chat. Before you start an engine, you can already say how fast the chat could go at best. This is <b>napkin maths</b>: a few multiplications and divisions that give a limit. No real run is needed, and none was made for this lesson.</p>`,
      `<p>We follow one chat in the course story: Qwen3-8B on one H100, vLLM ${VERSION}, a prompt of ${fmtInt(CHAT.prompt)} tokens and an answer of ${fmtInt(CHAT.answer)} tokens. Two numbers matter: how soon the first token can come out (the <b>prefill</b> time, the one pass that reads the prompt) and how fast the rest follow (the <b>decode</b> speed, one pass per new token). Lesson 5.1 explains the two phases; here we put numbers on them.</p>`,
      `<p>Our answer, with every step shown: the first token cannot come sooner than ${fmtMs(s.req.pre)}, and the whole answer cannot take less than ${fmtSec(s.req.total)}, of which ${pct(s.req.decShare)} is the ${fmtInt(s.req.steps)} decode steps. These are <b>floors by our model</b> (lesson 5.12): the fewest milliseconds a step can take at the H100's peak speeds. A real engine is slower.</p>`,
    ],
    callout: { kind: 'insight', text: 'A floor is a limit you can compute before any run: the real time can only be longer.' },
    changes: [['+', 'two floors: prompt pass and answer steps']], metrics: chips('before any run', 'a calculator', `${fmtSec(s.req.total)} floor`),
    scene: () => barsCard('One chat, floors by our model', [
      { label: 'prompt pass', v: s.req.pre, text: fmtMs(s.req.pre), color: COL.mixed },
      { label: 'answer steps', v: s.req.dec, text: fmtSec(s.req.dec), color: COL.own },
    ], 'the answer takes the time'),
  },
  {
    short: 'Two clocks', chapter: 'concept', title: 'Every pass has two clocks',
    body: [
      `<p>One pass through the model has to do two things. It must <b>read</b> every weight from the GPU's memory, and it must <b>multiply</b>. Each takes time, and the pass cannot end before both are done.</p>`,
      `<p>We take the longer one as the floor: ${FORMULA.floor}. That is our simplification: it assumes reading and maths overlap perfectly. The Sarathi-Serve paper states the result for the two phases: "${say('phases')}" Compute-bound means the maths is the slow clock; memory-bound means the reading is.</p>`,
      `<p>So the plan has three parts. Count the bytes to read. Count the multiplications. Divide each by what the GPU can do per second (its peak speed for maths, its <b>bandwidth</b>, the bytes per second its memory can deliver, for reading), and keep the larger time. The next steps do that for Qwen3-8B.</p>`,
    ],
    callout: { kind: 'insight', text: 'Floor of a pass = the longer of its reading time and its maths time.' },
    changes: [['+', 'reading time and maths time']], metrics: chips('inside one pass', 'two times', 'keep the larger'),
    scene: () => textCard('One pass, two clocks', [
      'reading: bytes ÷ bandwidth',
      'maths: operations ÷ peak speed',
      'floor = the longer of the two',
      'prefill: maths wins; decode: reading wins',
    ], 'keep the larger'),
  },
  {
    short: 'Bytes', chapter: 'concept', title: 'Count the bytes',
    body: [
      `<p>Qwen3-8B's weights are stored in BF16 (a number format that takes two bytes), two bytes per number. Its safetensors index says: ${raw(say('total'))}. That is ${fmtGB(s.m.weightBytes)}, so the model has ${fmtInt(s.params)} stored numbers, its <b>parameters</b> (our arithmetic: bytes ÷ two).</p>`,
      `<p>Not all of them are used in the maths. The config lists ${raw(say('untied'))}, so the model keeps two big tables of vocabulary × hidden size: the input embedding (a lookup, no multiplication) and the output layer. Our floor counts maths only for the parameters outside both tables: ${fmtInt(s.lp)} (lesson 5.12's count). The output layer does multiply once per token, so the maths floor is a little low (our reading); the reading floor still counts every byte.</p>`,
      `<p>One more byte count: each token's keys and values (the K and V in the KV cache, lesson 5.7) take ${fmtInt(s.perTok)} bytes. A decode step reads all of the chat's K and V as well as the weights.</p>`,
    ],
    callout: { kind: 'tip', text: 'Bytes per step = the whole weight file, plus K and V for the context so far.' },
    changes: [['+', `${fmtGB(s.m.weightBytes)} of weights to read`]], metrics: chips('GPU memory', fmtGB(s.m.weightBytes), `${fmtInt(s.perTok)} B per token`),
    scene: () => tableCard('Qwen3-8B in BF16', KV, [
      ['weight files', fmtGB(s.m.weightBytes)],
      ['parameters', fmtInt(s.params)],
      ['used in the maths', fmtInt(s.lp)],
      ['K and V per token', `${fmtInt(s.perTok)} bytes`],
    ], fmtGB(s.m.weightBytes), 0),
  },
  {
    short: 'Maths', chapter: 'concept', title: 'Count the maths: two operations per parameter',
    body: [
      `<p>Hugging Face's Ultra-Scale Playbook gives the rule: "${say('fwd')}" The full line reads two times tokens times parameters. Our reading of the rule: each parameter is multiplied once and added once, so one token costs ${EXPR.flops} = ${f1(s.gflopsTok)} billion operations (our arithmetic).</p>`,
      `<p>The speed to divide by comes from NVIDIA's H100 page, which lists "${say('bf16')}" and marks it "${say('withSparsity')}". Sparse means a trick that skips zeros in a special pattern; ordinary dense maths gets half. The Hopper blog says sparsity is "${say('sparsity')}". So the dense peak is ${f1(s.tflops)} teraFLOPS (a teraFLOP is a million million operations per second).</p>`,
      `<p>One token's maths therefore takes at least ${fmtUs(s.computeTok)}. Using the sparse figure by mistake would make every prefill floor look twice as fast as it can be (our arithmetic).</p>`,
    ],
    callout: { kind: 'warn', text: 'Use the dense row of the vendor table. The sparse figure is twice too high for ordinary models.' },
    changes: [['+', `${fmtUs(s.computeTok)} of maths per token`]], metrics: chips('multiply units', `${f1(s.tflops)} teraFLOPS`, `${fmtUs(s.computeTok)} per token`),
    scene: () => tableCard('The maths clock', KV, [
      ['peak, sparse (page)', `${fmtInt(s.peakSparse)} teraFLOPS`],
      ['peak, dense', `${f1(s.tflops)} teraFLOPS`],
      ['per token', `${f1(s.gflopsTok)} billion ops`],
      ['time per token', fmtUs(s.computeTok)],
    ], fmtUs(s.computeTok), 3),
  },
  {
    short: 'The ridge', chapter: 'concept', title: 'The ridge: where maths and reading meet',
    body: [
      `<p>Both clocks together give one number. The H100 can do ${EXPR.ridge} = ${f1(s.ridge)} operations for every byte it reads (the <b>ridge</b>, ${FORMULA.ridge}). Below that ratio, reading is the slow clock; above it, maths is.</p>`,
      `<p>Now ask what one decode step does. It reads ${fmtGB(s.m.weightBytes)} and does ${f1(s.gflopsTok)} billion operations: ${s.intensity.toFixed(2)} operations per byte (our arithmetic). That is ${times(s.ridge / s.intensity)} below the ridge.</p>`,
      `<p>The reason is simple: one pass over the weights costs the same whether it serves one token or many. A prompt feeds many tokens through that single pass, so its ratio is higher, and past the ridge the maths takes over. Lesson 5.3 asks how many chats can share a decode pass; first we price one.</p>`,
    ],
    callout: { kind: 'insight', text: 'Decode alone sits far under the ridge; a long prompt can climb over it.' },
    changes: [['+', `ridge at ${f1(s.ridge)} operations per byte`]], metrics: chips('maths per byte', `${s.intensity.toFixed(2)} at decode`, `ridge ${f1(s.ridge)}`),
    scene: () => barsCard('Operations per byte read', [
      { label: 'decode step', v: s.intensity, text: s.intensity.toFixed(2), color: COL.own },
      { label: 'H100 ridge', v: s.ridge, text: f1(s.ridge), color: COL.mixed },
    ], 'far below the ridge'),
  },
  {
    short: 'Decode', chapter: 'concept', title: 'Decode: reading sets the speed',
    body: [
      `<p>For one chat the decode floor is ${FORMULA.decode}. With no context at all it is ${EXPR.read} = ${fmtMs(s.readOnly)}. At the course story's half-way context of ${fmtInt(CTX)} tokens the step also reads ${fmtGB(s.ctxRows[0].kvBytes)} of K and V, and the floor is ${fmtMs(s.dc.s)}.</p>`,
      `<p>One step gives one token, so the speed limit is ${tps(s.tokS)} (our arithmetic: one divided by the step time). The maths takes only ${fmtUs(s.dc.computeS)} of that step: ${pct(s.idle, 2)} of it. The multiply units wait for data almost the whole time.</p>`,
      `<p>That is the quiet fact behind most serving tricks: a decode step is paid for in bytes, not in operations. Making the maths faster does nothing here; reading fewer bytes does.</p>`,
    ],
    callout: { kind: 'insight', text: 'Decode speed limit = bandwidth ÷ bytes read per token. The maths barely shows.' },
    changes: [['+', `${tps(s.tokS)} speed limit for one chat`]], metrics: chips('GPU memory bus', fmtMs(s.dc.s), tps(s.tokS)),
    scene: () => tableCard('One decode step, one chat', KV, [
      ['weights read', fmtMs(s.readOnly)],
      ['K and V, context', fmtGB(s.ctxRows[0].kvBytes)],
      ['step floor', fmtMs(s.dc.s)],
      ['speed limit', tps(s.tokS)],
    ], tps(s.tokS), 3),
  },
  {
    short: 'Context', chapter: 'concept', title: 'A longer context slows every step',
    body: [
      `<p>The weights are read once per step whatever the context. The K and V are read for every token already in the chat, so they grow with the context. The floor of a step rises with them (our arithmetic, same formula):</p>`,
      `<p>${s.ctxRows.map((r) => `${fmtInt(r.ctx)} tokens: ${fmtMs(r.s)}, ${tps(r.tokS)}`).join('; ')}.</p>`,
      `<p>At the longest context here the K and V are ${fmtGB(s.ctxRows[2].kvBytes)}, about ${pct(s.ctxRows[2].kvBytes / s.m.weightBytes, 0)} of the size of the weights. The steps are about ${pct(s.ctxRows[2].s / s.ctxRows[0].s - 1, 0)} slower than at the short context. Long chats are slower for every token they make, not only for the prompt.</p>`,
    ],
    callout: { kind: 'tip', text: 'Decode floor = (weights + K and V for the context) ÷ bandwidth. Context only changes the second part.' },
    changes: [['~', `${fmtMs(s.ctxRows[0].s)} to ${fmtMs(s.ctxRows[2].s)} as context grows`]], metrics: chips('K and V reads', `${fmtGB(s.ctxRows[2].kvBytes)} K and V`, tps(s.ctxRows[2].tokS)),
    scene: () => barsCard('Decode floor by context', s.ctxRows.map((r) => ({ label: `${fmtInt(r.ctx)} tokens`, v: r.s, text: fmtMs(r.s), color: COL.own })), 'context adds reading'),
  },
  {
    short: 'Prefill', chapter: 'concept', title: 'Prefill: maths sets the speed',
    body: [
      `<p>A prompt of ${fmtInt(s.preRows[1].p)} tokens goes through the model in one pass. The maths is ${FORMULA.prefill}: ${fmtUs(s.computeTok)} × ${fmtInt(s.preRows[1].p)} = ${fmtMs(s.preRows[1].computeS)}. The reading is still about ${fmtMs(s.preRows[1].memoryS)}, because the weights are read once however many tokens ride along. The maths is longer, so the floor is ${fmtMs(s.ttft.s)}.</p>`,
      `<p>Short prompts are the exception. A prompt of ${fmtInt(s.preRows[0].p)} tokens has ${fmtMs(s.preRows[0].computeS)} of maths against ${fmtMs(s.preRows[0].memoryS)} of reading, so it is still reading-bound. The two clocks meet at about ${fmtInt(s.cross)} prompt tokens (our arithmetic). Past that, doubling the prompt doubles the floor.</p>`,
      `<p>The floor leaves out attention maths, which grows faster than the prompt does (our reading), so real long prompts take longer than a straight line (the last step lists what else is missing).</p>`,
    ],
    callout: { kind: 'insight', text: 'Prefill floor grows in a straight line with prompt length once the prompt is past the crossover.' },
    changes: [['+', `crossover near ${fmtInt(s.cross)} prompt tokens`]], metrics: chips('multiply units', fmtMs(s.ttft.s), `${fmtInt(s.cross)} tokens to cross`),
    scene: () => tableCard('Prefill floor by prompt', [['prompt', 14, 'start'], ['floor', 250, 'end'], ['limit', 406, 'end']],
      s.preRows.map((r) => [`${fmtInt(r.p)} tokens`, fmtMs(r.s), r.bound === 'compute' ? 'maths' : 'reading']), fmtMs(s.ttft.s), 1),
  },
  {
    short: 'One request', chapter: 'concept', title: 'Put it together: one whole request',
    body: [
      `<p>The prompt pass already produces the first answer token, so an answer of ${fmtInt(CHAT.answer)} tokens needs the prompt pass plus ${fmtInt(s.req.steps)} decode steps. Each step reads a slightly longer context, so we add up the floors one by one rather than multiplying (our arithmetic).</p>`,
      `<p>Prompt pass: ${fmtMs(s.req.pre)}. Decode steps: ${fmtSec(s.req.dec)}. Whole request: ${fmtSec(s.req.total)}. The decode steps are ${pct(s.req.decShare)} of the total.</p>`,
      `<p>For this chat the decode steps take ${times(s.req.dec / s.req.pre)} as long as the prompt pass, so the savings that matter are on the decode side. Making the prompt pass twice as fast would barely move ${fmtSec(s.req.total)}.</p>`,
    ],
    callout: { kind: 'insight', text: 'For a chat with a short prompt and a long answer, the answer steps are nearly all of the time.' },
    changes: [['+', `${fmtSec(s.req.total)} floor for the whole chat`]], metrics: chips('start to finish', fmtSec(s.req.total), `${pct(s.req.decShare)} is decode`),
    scene: () => tableCard('The course story chat', KV, [
      ['prompt pass', fmtMs(s.req.pre)],
      ['decode steps', fmtInt(s.req.steps)],
      ['all decode', fmtSec(s.req.dec)],
      ['whole request', fmtSec(s.req.total)],
    ], fmtSec(s.req.total), 3),
  },
  {
    short: 'Six requests', chapter: 'concept', title: 'Try it on six made-up requests',
    body: [
      `<p>The Python cell below picks six requests with a seeded random generator (Park and Miller's, the same in the page's code and in the cell): prompts from ${fmtInt(DEMO.promptLo)} tokens up and answers from ${fmtInt(DEMO.answerLo)} tokens up. For each it adds the prompt floor and the decode floors.</p>`,
      `<p>Totals run from ${fmtSec(Math.min(...d.rows.map((r) => r.total)))} to ${fmtSec(Math.max(...d.rows.map((r) => r.total)))}. The prompt pass is ${pct(d.preShare)} of all the time, even though the prompts here reach thousands of tokens. These are made-up requests on a floor model: they show the shape, not what a server does.</p>`,
      `<p>Edit the cell: give every answer only a few tokens and watch the prompt share jump.</p>`,
    ],
    callout: { kind: 'tip', text: 'Answer length matters more than prompt length unless the answers are very short.' },
    changes: [['+', `prefill is ${pct(d.preShare)} of the time`]], metrics: chips('six requests', fmtSec(d.total), `prefill ${pct(d.preShare)}`),
    scene: () => tableCard('Six requests, floors', [['prompt', 14, 'start'], ['answer', 210, 'end'], ['floor', 406, 'end']],
      d.rows.map((r) => [fmtInt(r.prompt), fmtInt(r.answer), fmtSec(r.total)]), fmtSec(d.total), 0),
  },
  {
    short: 'Levers', chapter: 'concept', title: 'Which number does a change move?',
    body: [
      `<p>The two floors depend on different things. Prefill depends on the maths: parameters, prompt length, peak speed. Decode depends on the bytes: weights, context, bandwidth.</p>`,
      `<p>Try one change. If every weight took one byte (FP8 instead of BF16) the weights would take ${fmtGB(s.halfBytes)} and the decode floor at the same context would fall from ${fmtMs(s.dc.s)} to ${fmtMs(s.fp8.s)}: ${tps(s.fp8.tokS)}, ${times(s.fp8.gain, 2)} faster. This is the best case of our arithmetic: it ignores scale values and keeps K and V in BF16. Whether the prefill maths gets faster depends on the FP8 speed of the GPU; we did not check that here.</p>`,
      `<p>Another change: a longer context raises the decode floor (the longer-context step); a longer prompt raises the prefill floor in a straight line. A faster memory chip lowers the decode floor and, for a prompt past the crossover, leaves the prefill one alone; a faster maths unit does the reverse.</p>`,
    ],
    callout: { kind: 'tip', text: 'Before you try an optimisation, ask which of the two floors it moves.' },
    changes: [['~', `decode ${fmtMs(s.dc.s)} to ${fmtMs(s.fp8.s)} if every weight took one byte`]], metrics: chips('decode side', 'fewer bytes', times(s.fp8.gain, 2)),
    scene: () => barsCard('Decode floor, weights in two sizes', [
      { label: 'BF16 weights', v: s.dc.s, text: fmtMs(s.dc.s), color: COL.own },
      { label: 'one byte each', v: s.fp8.s, text: fmtMs(s.fp8.s), color: COL.hit },
    ], 'bytes buy speed'),
  },
  {
    short: 'Use it', chapter: 'result', title: 'What the floor leaves out, and how to use it',
    body: [
      `<p>The floor leaves out the attention maths, the kernels' start-up gaps, sampling, the scheduler's own work, and the fact that no GPU reaches its peak. So a real step is slower, never faster. We did not run anything, so we cannot say by how much; that is for a profile of your own engine.</p>`,
      `<p>Use the floor as a ruler. Measure the time between tokens for one chat on a known engine, model and GPU; divide the floor by it. Suppose a run showed ${HYPO.itlMs} ms: that is ${pct(s.hypoShare, 0)} of the floor, and the rest is for a profile to explain. If a measurement ever comes in under the floor, a number you used is wrong.</p>`,
      `<p>Next: why decode batching is almost free (lesson 5.3): one pass over the weights can serve many chats at once.</p>`,
    ],
    callout: { kind: 'tip', text: 'Napkin first, measure second: the ratio of the two tells you how much is left to win.' },
    changes: [['+', 'floor ÷ measured = share of the limit']], metrics: chips('your engine', 'one chat, one run', 'a ratio to the floor'),
    scene: () => textCard('Napkin maths for one request', [
      'bytes ÷ bandwidth: decode floor',
      'two × parameters ÷ peak: prefill floor',
      'keep the larger of maths and reading',
      'floor ÷ measured: your share of the limit',
    ], 'floor, then measure'),
  },
];

export const lesson = {
  id: 't5-napkin-maths-request', number: '5.2', track: 'Track 5: Inference engineering', section: 'A. One request',
  title: 'Napkin maths for one request',
  summary: `Given Qwen3-8B and one H100, how soon can the first token come and how fast can the rest follow? The two floors, from bytes and operations, worked out by hand.`,
  minutes: 12, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '5.3 Why decode batching is almost free', nextHref: '#/5.3/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Count the bytes and the maths of Qwen3-8B', step: 3 },
    { text: 'Why decode is limited by reading', step: 6 },
    { text: 'Why a long prompt is limited by maths', step: 8 },
    { text: 'Add up the floor of a whole request', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t5-napkin-maths-request.py', import.meta.url), 'The floors for Qwen3-8B on one H100: weights, ridge, decode by context, prefill by prompt, one whole request and six seeded made-up ones. Change the prompt, the answer or the bandwidth and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t5-napkin-maths-request/math.js'),
  },
};
