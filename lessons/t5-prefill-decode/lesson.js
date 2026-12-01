// Lesson 5.1: prefill and decode. Every fact comes from ./math.js; no number is typed here
// (tests/check-t5-prefill-decode.mjs fails if one is).
import {
  story, quiz, say, SIM, EXPR, FORMULA, CMD, M, CHAT, CTX, VERSION, SOURCES, CHECKED, WORK, DEEPER, SWEEP,
  fmtInt, fmtMs, fmtUs, fmtGB, fmtSec, times, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${x}</code>`;
const chips = (work, limit, floor) => ({ work: metric(work, 'what it does'), limit: metric(limit, 'what slows it'), floor: metric(floor, 'floor, our model') });
const tbs = `${s.tbs.toFixed(2)} TB/s`;

const steps = [
  {
    short: 'Two kinds of work', chapter: 'problem', title: 'One chat, two kinds of work',
    body: [
      `<p>A user sends a prompt of ${fmtInt(CHAT.prompt)} tokens and the model writes an answer of ${fmtInt(CHAT.answer)} tokens. (A <b>token</b> is a piece of text, a word or part of one, that the model reads and writes.) The engine does this in two stages. <b>Prefill</b> reads the whole prompt. <b>Decode</b> writes the answer, one token at a time.</p>`,
      `<p>The same model does both, with the same weights. Yet one stage is limited by the GPU's maths and the other by its memory. We ask why, using Qwen3-8B on one H100 with vLLM ${VERSION}, the setup of lessons 5.7 to 5.28.</p>`,
      `<p>All step times here are <b>floors by our model</b> (lesson 5.12): the fewest milliseconds a step can take at the H100's peak speeds. Real steps are slower. We ran no GPU for this lesson.</p>`,
    ],
    callout: { kind: 'insight', text: 'Prefill and decode run the same model; what differs is how many tokens each step carries.' },
    changes: [['+', 'two stages: prefill, then decode']], metrics: chips('read, then write', 'maths or memory', 'two kinds of step'),
    scene: () => barsCard('One chat, floor time (our model)', [
      { label: 'prompt step', v: s.prompt.s, text: fmtMs(s.prompt.s), color: COL.own },
      { label: 'reply steps', v: s.replyS, text: fmtSec(s.replyS), color: COL.mixed },
    ], 'two stages'),
  },
  {
    short: 'Prefill', chapter: 'concept', title: 'Prefill: the whole prompt at once',
    body: [
      `<p>Every token of the prompt is already known, so the model can process them all together, as one block of ${fmtInt(CHAT.prompt)} rows. The Sarathi-Serve paper states the consequence: "${say('split')}"</p>`,
      `<p>At the end of this one step the model has the scores for the next token, so the first answer token comes out of the prefill step (our reading). The step also stores each prompt token's K and V (the keys and values attention saves) in the cache (lesson 5.7), which the answer will read.</p>`,
      `<p>On our floors, this ${fmtInt(CHAT.prompt)}-token step takes ${fmtMs(s.prompt.s)}.</p>`,
    ],
    callout: { kind: 'insight', text: 'Prefill is one big step: many tokens share one pass over the weights.' },
    changes: [['+', `${fmtInt(CHAT.prompt)} tokens in one step`]], metrics: chips('whole prompt, one step', 'the maths', fmtMs(s.prompt.s)),
    scene: () => textCard('Prefill', [
      'all prompt tokens go in together',
      'one pass over the weights',
      'K and V are stored for each token',
      'the first answer token comes out',
    ], 'all at once'),
  },
  {
    short: 'Decode', chapter: 'concept', title: 'Decode: one token per step',
    body: [
      `<p>A new answer token depends on the one before it, so the model cannot write them side by side. Each step carries one new token. The vLLM paper says of decode: "${say('vllmPaper')}".</p>`,
      `<p>Our chat needs ${fmtInt(s.decodeSteps)} decode steps after the prefill (the first token came out of the prefill). At the floor of ${fmtMs(s.plain.s)} for a step with ${fmtInt(CTX)} tokens cached (the story's context half-way through the answer), that is ${fmtSec(s.replyS)}. Our arithmetic.</p>`,
      `<p>On our floors, one reply step takes ${fmtMs(s.plain.s)} and the whole ${fmtInt(CHAT.prompt)}-token prefill ${fmtMs(s.prompt.s)}, only ${times(s.ratio, 1)} as long for ${fmtInt(CHAT.prompt)} times the tokens (our arithmetic). The next steps show why.</p>`,
    ],
    callout: { kind: 'insight', text: 'Decode is many small steps; each token waits for the one before.' },
    changes: [['+', `${fmtInt(s.decodeSteps)} steps of one token`]], metrics: chips('one token per step', 'memory', fmtMs(s.plain.s)),
    scene: () => tableCard('Decode, one chat', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['tokens per step', fmtInt(SWEEP[0])],
      ['steps', fmtInt(s.decodeSteps)],
      ['floor per step', fmtMs(s.plain.s)],
      ['floor, whole reply', fmtSec(s.replyS)],
    ], 'one token each', 3),
  },
  {
    short: 'Weights', chapter: 'concept', title: 'Every step reads every weight',
    body: [
      `<p>To compute anything, the GPU must bring the weights from its memory to its maths units. Qwen3-8B's weights are ${fmtGB(M.weightBytes)} in BF16, a number format that stores each weight in two bytes. NVIDIA lists the H100 SXM's memory speed as "${say('bandwidth')}" (the row's other column is the PCIe card, which we do not use). The floor for reading them once: ${EXPR.weights}.</p>`,
      `<p>That cost is the same whether the step carries one token or ${fmtInt(CHAT.prompt)}. Sarathi-Serve puts it this way: "${say('amortize')}"</p>`,
      `<p>So a prompt pays the reading once and shares it among many tokens. A decode step pays it for one token. With few tokens, the reading takes longer than the maths. The next step counts the maths.</p>`,
    ],
    callout: { kind: 'tip', text: `Rule of thumb: a step costs at least the weights divided by the memory speed, whatever its size.` },
    changes: [['+', `${fmtMs(s.weightS)} to read the weights once`]], metrics: chips('read the weights', tbs, fmtMs(s.weightS)),
    scene: () => tableCard('Reading the weights once', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['weights, BF16', fmtGB(M.weightBytes)],
      ['H100 SXM memory', tbs],
      ['floor to read once', fmtMs(s.weightS)],
      ['K and V, one chat', fmtGB(s.kvAtCtx)],
    ], 'one read per step', 2),
  },
  {
    short: 'Maths', chapter: 'concept', title: 'The maths: two operations per token per parameter',
    body: [
      `<p>The Hugging Face Ultra-Scale Playbook gives the rule of thumb for a forward pass: about two operations for each token and each parameter (${FORMULA.flops}); a forward pass is one run of the model over its input. We count only the parameters the layers multiply by (${fmtInt(s.params)}); the two vocabulary matrices are left out, as in lesson 5.12.</p>`,
      `<p>NVIDIA's H100 page lists ${raw(say('sparse'))}, and the footnote on that row says "With sparsity". The Hopper architecture blog says sparsity is ${raw(say('sparsity'))}, so the dense speed is half: ${EXPR.dense}. Our floors use that dense figure.</p>`,
      `<p>The maths for one token: ${fmtUs(s.plain.computeS)}. For the whole prompt (${EXPR.flops}): ${fmtMs(s.prompt.computeS)}. Set beside the ${fmtMs(s.weightS)} to read the weights, one token's maths is only ${pct(s.useOne, 2)} of the step time (the reading dominates); the prompt's maths takes longer than the reading.</p>`,
    ],
    callout: { kind: 'insight', text: 'One token needs microseconds of maths but the same milliseconds of reading as a whole prompt.' },
    changes: [['~', `${fmtUs(s.plain.computeS)} of maths per token`]], metrics: chips('multiply and add', `${fmtUs(s.plain.computeS)} for one token`, `${fmtMs(s.prompt.computeS)} for the prompt`),
    scene: () => barsCard('Maths time, floor', [
      { label: 'one token', v: s.plain.computeS, text: fmtUs(s.plain.computeS), color: COL.hit },
      { label: 'the prompt', v: s.prompt.computeS, text: fmtMs(s.prompt.computeS), color: COL.changed },
      { label: 'read weights', v: s.weightS, text: fmtMs(s.weightS), color: COL.own },
    ], 'maths versus reading'),
  },
  {
    short: 'Tipping point', chapter: 'concept', title: 'The tipping point: operations per byte',
    body: [
      `<p><b>Arithmetic intensity</b> is the operations a step does for each byte it reads (${FORMULA.intensity}). Sarathi-Serve: "${say('optimal')}" For the H100 that ratio is ${FORMULA.ridge}: ${s.tflops.toFixed(1)} teraFLOPS (trillions of operations per second) ÷ ${tbs} = ${s.ridge.toFixed(0)} operations per byte (our arithmetic).</p>`,
      `<p>For our model, counting weights only: one token gives ${s.intensityOne.toFixed(2)} operations per byte, the ${fmtInt(CHAT.prompt)}-token prompt ${s.intensityPrompt.toFixed(0)}. Below ${s.ridge.toFixed(0)} the step waits for memory (<b>memory-bound</b>); above it, for maths (<b>compute-bound</b>).</p>`,
      `<p>Counting the K and V a step also reads, our floor model turns compute-bound at ${fmtInt(s.nStar)} tokens. Real steps cross later. Sarathi-Serve tested this on real GPUs. Its figure caption reads: "${say('fig6')}" The paper then writes: "${say('theory')}" (Tensor parallel means one model split across several GPUs.)</p>`,
    ],
    callout: { kind: 'warn', text: 'The tipping point from the spec sheet is a floor; measure your own engine before trusting it.' },
    changes: [['+', `memory-bound below about ${fmtInt(s.nStar)} tokens`]], metrics: chips('maths per byte read', `${s.ridge.toFixed(0)} per byte on H100`, `${fmtInt(s.nStar)} tokens`),
    scene: () => barsCard('Operations per byte', [
      { label: 'one token', v: s.intensityOne, text: s.intensityOne.toFixed(2), color: COL.changed },
      { label: 'H100 ridge', v: s.ridge, text: s.ridge.toFixed(0), color: COL.own },
      { label: 'the prompt', v: s.intensityPrompt, text: s.intensityPrompt.toFixed(0), color: COL.hit },
    ], 'the ridge'),
  },
  {
    short: 'Sweep', chapter: 'concept', title: 'Flat, then linear',
    body: [
      `<p>Put the floors side by side for a step of ${SWEEP.map((n) => fmtInt(n)).join(', ')} new tokens, with ${fmtInt(CTX)} tokens cached. Up to the tipping point the floor barely moves: the step is the reading, and extra tokens ride along. After it, the floor grows in step with the tokens.</p>`,
      `<p>Sarathi-Serve measured the same shape on real hardware. Its figure caption reads: "${say('fig4')}" The paper found that "${say('one128')}". That is a different model and GPU, so we do not compare the numbers, only the shape. Our floor model keeps ${fmtInt(SWEEP[2])} tokens at ${times(s.sweep[2].s / s.sweep[0].s)} the one-token floor.</p>`,
      `<p>Look at the last column: the share of the GPU's maths the step could use. A decode step uses ${pct(s.sweep[0].use, 2)}; a prompt step ${pct(s.sweep[5].use, 0)}. The idle maths is the room that batching (lesson 5.3) and mixed steps (lesson 5.12) fill.</p>`,
    ],
    callout: { kind: 'insight', text: 'Below the tipping point extra tokens are almost free; above it they cost their maths.' },
    changes: [['+', 'extra tokens ride free until the ridge']], metrics: chips('more tokens per step', 'reading, then maths', `${fmtMs(s.sweep[0].s)} to ${fmtMs(s.sweep[5].s, 0)}`),
    scene: () => tableCard('Floor by step size, Qwen3-8B on H100', [['tokens', 14, 'start'], ['floor', 160, 'end'], ['bound', 270, 'end'], ['maths', 406, 'end']],
      s.sweep.map((x) => [fmtInt(x.n), fmtMs(x.s, 1), x.bound === 'memory' ? 'memory' : 'compute', pct(x.use, 0)]), 'flat, then linear', 4),
  },
  {
    short: 'Long chats', chapter: 'concept', title: 'A long chat adds reading, not maths',
    body: [
      `<p>A decode step reads the weights and also the K and V of every token already in the chat. For Qwen3-8B that is ${fmtInt(s.perTok)} bytes per token: ${EXPR.perTok} (lesson 5.7). At ${fmtInt(CTX)} tokens that is ${fmtGB(s.kvAtCtx)}, next to ${fmtGB(M.weightBytes)} of weights.</p>`,
      `<p>At the model's maximum of ${fmtInt(s.ctxMax)} tokens the cache is ${fmtGB(s.kvAtMax)} (${pct(s.kvShareMax, 0)} of the bytes the step reads), and the floor rises from ${fmtMs(s.plain.s)} to ${fmtMs(s.maxStep.s)}. The cache would match the weights only at ${fmtInt(Math.round(s.equalCtx))} tokens, beyond this model's limit.</p>`,
      `<p>The attention maths grows too: by our count of ${FORMULA.attn}, ${fmtUs(s.attnMaxS)} at that context, still tiny beside the reading. So a long reply step stays memory-bound; it just gets slower.</p>`,
    ],
    callout: { kind: 'tip', text: 'Decode speed falls as chats grow because the cache must be read each step.' },
    changes: [['~', 'decode reads weights plus cache']], metrics: chips('read the cache too', 'memory', `${fmtMs(s.maxStep.s)} at full length`),
    scene: () => barsCard('Reply step floor by cache size', [
      { label: 'story chat', v: s.plain.s, text: fmtMs(s.plain.s), color: COL.hit },
      { label: 'full length', v: s.maxStep.s, text: fmtMs(s.maxStep.s), color: COL.mixed },
    ], 'longer, not compute-bound'),
  },
  {
    short: 'Where time goes', chapter: 'concept', title: 'Short in time, dense in maths',
    body: [
      `<p>In our one chat the prompt step is ${pct(s.one.preShare)} of the floor time and the reply steps the rest. Prefill is short, and during it the GPU's maths is fully used. Decode is long, and its maths is almost idle.</p>`,
      `<p>A toy shows the pattern on more traffic: ${fmtInt(s.sim.n)} requests, one at a time, with prompts of ${fmtInt(SIM.promptMin)} to ${fmtInt(s.sim.promptMax)} tokens and answers of ${fmtInt(SIM.answerMin)} to ${fmtInt(s.sim.answerMax)} (our assumed traffic, seeded, floors). Prompt steps add up to ${fmtSec(s.sim.preS)}, reply steps to ${fmtSec(s.sim.decS)}: prompts are ${pct(s.sim.preShare, 2)} of the time. Yet prompt steps use ${pct(s.sim.preUse, 0)} of the maths, and reply steps ${pct(s.sim.decUse, 2)}.</p>`,
      `<p>Some prompts in the toy are below the tipping point, which is why prompt steps do not reach the full share. Run the code cell to change the traffic.</p>`,
    ],
    callout: { kind: 'insight', text: 'Prefill is where the GPU works hard; decode is where it waits, and most of the time goes.' },
    changes: [['+', `${pct(s.sim.preShare, 2)} of time in prompt steps`]], metrics: chips(`${fmtInt(s.sim.n)} toy requests`, `${pct(s.sim.decUse, 2)} maths in decode`, `${pct(s.sim.preUse, 0)} maths in prefill`),
    scene: () => barsCard('Toy traffic: share of floor time', [
      { label: 'prompt steps', v: s.sim.preS, text: pct(s.sim.preShare, 2), color: COL.own },
      { label: 'reply steps', v: s.sim.decS, text: pct(1 - s.sim.preShare, 2), color: COL.mixed },
    ], 'time versus maths'),
  },
  {
    short: 'In vLLM', chapter: 'concept', title: 'What the engine does about it',
    body: [
      `<p>vLLM ${VERSION} does not keep the two stages apart. A comment in its scheduler says: "${say('noPhase')}" Each step has a budget of tokens (${raw(CMD.batched)}); decodes go first, and prompt pieces fill the rest.</p>`,
      `<p>The vLLM docs give the reason: "${say('mixed')}" A decode token adds almost no reading and uses maths that were idle; a prompt piece uses that maths. Together, in our reading, the step lands closer to the ridge than either kind alone.</p>`,
      `<p>We cover this in lessons 5.3 (why decode batching is almost free) and 5.12 (long prompts without stalls). The idea starts here: the two stages need different things from the GPU, so mix them.</p>`,
    ],
    callout: { kind: 'tip', text: 'A larger token budget favours prompts; a smaller one favours steady replies.' },
    changes: [['+', 'one step holds both kinds of work']], metrics: chips('mix both in a step', 'the token budget', 'closer to the ridge'),
    scene: () => textCard('vLLM step, in short', [
      'decodes first: one token each',
      'then prompt pieces up to the budget',
      'one pass over the weights',
      'maths and memory both busy',
    ], 'mix them'),
  },
  {
    short: 'Result', chapter: 'result', title: 'Two stages, one rule',
    body: [
      `<p>Every step reads all the weights, whatever it carries. A step with few tokens does little maths for that reading, so it waits on memory: decode. A step with many tokens does enough maths to wait on the GPU's speed: prefill. The tipping point is the GPU's maths-to-memory ratio, ${s.ridge.toFixed(0)} operations per byte on the H100, which turns into about ${fmtInt(s.nStar)} tokens for Qwen3-8B on our floors.</p>`,
      `<p>For our chat, the prompt step takes ${fmtMs(s.prompt.s)} and each of ${fmtInt(s.decodeSteps)} reply steps ${fmtMs(s.plain.s)}. Floors, not measurements.</p>`,
      `<p>Next: napkin maths for one request, the best possible prefill time and decode speed for any model and GPU (lesson 5.2).</p>`,
    ],
    callout: { kind: 'tip', text: 'Prompt time follows the GPU\'s maths speed; reply speed follows its memory speed.' },
    changes: [['+', 'prefill: maths; decode: memory']], metrics: chips('two stages', 'maths, then memory', `${fmtMs(s.prompt.s)} then ${fmtMs(s.plain.s)}`),
    scene: () => textCard('Prefill and decode', [
      'prefill: many tokens, compute-bound',
      'decode: one token, memory-bound',
      'tipping point: the GPU ratio',
      'engines mix the two in one step',
    ], 'maths, then memory'),
  },
];

export const lesson = {
  id: 't5-prefill-decode', number: '5.1', track: 'Track 5: Inference engineering', section: 'A. One request',
  title: 'Prefill and decode',
  summary: `Why reading a prompt is limited by the GPU's maths and writing the answer by its memory, worked out for Qwen3-8B on one H100 with vLLM ${VERSION}.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '5.2 Napkin maths for one request', nextHref: '#/5.2/1',
  metrics: [{ key: 'work', label: 'Work' }, { key: 'limit', label: 'Limit' }, { key: 'floor', label: 'Floor' }],
  legend: [],
  goals: [
    { text: 'What prefill and decode are', step: 2 },
    { text: 'Why every step reads every weight', step: 4 },
    { text: 'Where the tipping point is', step: 6 },
    { text: 'How an engine mixes the two', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t5-prefill-decode.py', import.meta.url), `The weight-reading floor, the one-token and prompt steps, the tipping point and a seeded toy of ${fmtInt(SIM.requests)} requests, for Qwen3-8B on one H100. Change the prompt length, the GPU numbers or the traffic and run it again.`),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t5-prefill-decode/math.js'),
  },
};
