// Lesson 5.21a: hiding the CPU. Every fact comes from ./math.js; no number is typed here
// (tests/check-t5-hiding-cpu-overlap.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, SPEEDUP, HALF, BENCH, SIM, CONCURRENT,
  VERSION, SOURCES, CHECKED, WORK, DEEPER, fmtInt, fmtMs, times, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const r0 = s.rows[0], r2 = s.rows[2], r3 = s.rows[3];

const steps = [
  {
    short: 'The wait', chapter: 'problem', title: 'The GPU waits while the CPU thinks',
    body: [
      `<p>One decode step has two parts. The GPU part is the forward pass; for Qwen3-8B on one H100 our floor model gives ${fmtMs(s.g)} (lesson 5.12, a floor and not a measurement). The CPU part is the engine's own bookkeeping: what to run next, where to put new KV blocks, which results to send back.</p>`,
      `<p>In a plain loop the two take turns. SGLang's plain loop launches a batch and then handles its result in the same pass: ${code('loopNormal')}. While the CPU works, the GPU sits idle. The SGLang team says: "${say('half')}".</p>`,
      `<p>That is an upper figure, not a typical one. Our question: while the GPU runs step N, what can the CPU already prepare for the next step, and how much time does that save?</p>`,
    ],
    callout: { kind: 'insight', text: 'Every millisecond the GPU waits for the CPU is a millisecond of paid-for hardware doing nothing.' },
    changes: [['+', 'two parts per step: CPU, then GPU']], metrics: chips('between steps', 'GPU idle time', `up to ${pct(HALF, 0)} of time`),
    scene: () => barsCard('One step, plain loop (our model)', [
      { label: 'GPU step', v: s.g, text: fmtMs(s.g), color: COL.own },
      { label: 'CPU part', v: s.c, text: fmtMs(s.c), color: COL.changed },
    ], 'the GPU waits'),
  },
  {
    short: 'CPU work', chapter: 'concept', title: 'What the CPU does between steps',
    body: [
      `<p>The SGLang post lists it: "${say('cpuWork')}". Batch scheduling picks which requests run next (lesson 5.11). Memory allocation hands out KV blocks (lesson 5.8). Prefix matching looks for a shared start in the cache (lesson 5.23). After the step, the engine also reads the sampled tokens and decides who has finished.</p>`,
      `<p>Our reading: this work grows with the number of requests and cache blocks, not with the size of the model. Keep that in mind for the small models later in this lesson.</p>`,
      `<p>CUDA graphs (lesson 5.21) remove the cost of launching many small GPU kernels. They do not remove this scheduling work, so it is a separate fix (our reading).</p>`,
    ],
    callout: { kind: 'tip', text: 'Scheduling, block allocation and result handling are CPU work that repeats every step.' },
    changes: [['+', 'CPU work every step']], metrics: chips('CPU, Python', 'scales with requests', 'a fixed cost per step'),
    scene: () => textCard('CPU work between GPU steps', [
      'pick the next batch of requests',
      'give out KV blocks',
      'look up shared prefixes',
      'read the last results',
    ], 'repeats every step'),
  },
  {
    short: 'One ahead', chapter: 'concept', title: 'Run one batch ahead',
    body: [
      `<p>The fix is old and simple. The post: "${say('idea')}" In its words, "${say('ahead')}"</p>`,
      `<p>SGLang's overlap loop shows the order: it gets the next batch, launches it on the GPU, and only then handles the previous result (${code('lastBatch')}). Its docstring: "${say('loopOverlap')}"</p>`,
      `<p>vLLM does the same with a queue of batches. A comment in its config says ${code('twoBatches')}, so the batch queue holds ${fmtInt(CONCURRENT)} batches without pipeline parallelism. Its engine-core code says "${say('queueFirst')}"</p>`,
      `<p>Per step, with the CPU part at ${pct(s.cShare)} of the serial step (the size that a ${SPEEDUP}× gain implies, see the next steps), our arithmetic: serial ${fmtMs(r0.serialStep)}, overlapped ${fmtMs(r0.overlapStep)}. The CPU part still takes the same time; it just no longer sits between two GPU steps. ${FORMULA.step}.</p>`,
    ],
    callout: { kind: 'insight', text: 'Overlap does not make the CPU faster. It moves the CPU work to a time when the GPU is busy anyway.' },
    changes: [['+', 'launch the next step before this one is handled']], metrics: chips('scheduler loop', 'one extra batch in flight', `${fmtMs(r0.serialStep)} to ${fmtMs(r0.overlapStep)}`),
    scene: () => tableCard('Per step, plain and overlapped', [['loop', 14, 'start'], ['time', 406, 'end']], [
      ['plain: CPU + GPU', fmtMs(r0.serialStep)],
      ['overlapped: longer one', fmtMs(r0.overlapStep)],
    ], 'CPU hides behind GPU', 1),
  },
  {
    short: 'The catch', chapter: 'concept', title: 'The catch: the next step needs this step\'s token',
    body: [
      `<p>The next step needs the token the last step just sampled. The CPU cannot wait for it, or nothing is hidden. So the engine schedules the next step with a stand-in. The SGLang post: "${say('future')}". In vLLM's async scheduler each running request keeps a count of tokens that are scheduled but not yet seen. The code adds to that count with ${code('placeholderAdd')} and, for draft tokens, a comment reads ${code('placeholder')}. The real token ids are filled in on the worker side.</p>`,
      `<p>The price is that the scheduler is one step behind about who has finished. Our reading: a request that ends on a stop token in step N may already be in the batch for the next step, and that one row is wasted. For a ${fmtInt(s.answer)}-token answer (lesson 5.25's chat) one extra token is ${pct(s.extra)} of its tokens. Where the end is known in advance, SGLang skips the extra step. Its code comment reads: ${code('finishing')}</p>`,
      `<p>vLLM's scheduler also has to cope with a request that finished or was aborted while a step was still running. A code comment says this can happen "${say('abortedAsync')}".</p>`,
    ],
    callout: { kind: 'warn', text: 'The scheduler plans from counts, not from tokens, so it learns about a stop one step late.' },
    changes: [['~', 'next step planned before the token exists']], metrics: chips('scheduler', 'one wasted row per stop', `${pct(s.extra)} of a long answer`),
    scene: () => textCard('Planning the next step early', [
      'step N runs on the GPU',
      'plan the next step with stand-ins',
      'the real token ids arrive on the GPU',
      'a stop is noticed one step late',
    ], 'plan with stand-ins'),
  },
  {
    short: 'Copy back', chapter: 'concept', title: 'Getting results back without a stall',
    body: [
      `<p>Overlap also needs the result of step N to reach the CPU without freezing the GPU. A <b>stream</b> is a queue of GPU work that runs in order; two streams can run at the same time. vLLM's worker copies the sampled tokens on a separate copy stream. Its code comment says it keeps references to the GPU tensors ${code('copyStream')} than the one that created them.</p>`,
      `<p>It then waits on an event instead of polling. The comment reads: ${code('copyEvent')} In the model runner, the copy starts early: "${say('copyOverlap')}"</p>`,
      `<p>The CPU thread therefore sleeps until the tokens are on the host, and the GPU already works on the next step. SGLang's post says the same machinery is "${say('events')}".</p>`,
    ],
    callout: { kind: 'tip', text: 'A copy on its own stream, plus a sleeping wait, keeps the result path off the GPU\'s critical path.' },
    changes: [['+', 'copy stream and event']], metrics: chips('GPU worker', 'one extra stream', 'no polling'),
    scene: () => textCard('Result path in vLLM', [
      'main stream: forward pass and sampling',
      'copy stream: tokens to the host',
      'event: tells the CPU the copy is done',
      'the CPU sleeps until then',
    ], 'copy on its own stream'),
  },
  {
    short: 'The saving', chapter: 'concept', title: 'How much does it save?',
    body: [
      `<p>Per step, the saving is the shorter of the two parts: the CPU time that fits behind the GPU. Our small demo: ${fmtInt(SIM.steps)} decode steps on our floor (${fmtMs(s.g)} of GPU each); the CPU time of each step is drawn at random between half and one and a half times a mean (seeded, same numbers in the Python cell). The mean is our assumption, shown as a share of the GPU step.</p>`,
      `<p>At ${pct(r0.ratio, 0)}: ${times(r0.speedup)}. We chose that share because a ${SPEEDUP}× gain implies it (${EXPR.implied} = ${fmtMs(s.c)}), so it matches the post by construction and is no independent check. At ${pct(s.rows[1].ratio, 0)}: ${times(s.rows[1].speedup)}. At ${pct(r2.ratio, 0)}: ${times(r2.speedup)}, a little below the ceiling of ${times(s.halfMax, 1)} that follows from "half of the time is CPU" (${EXPR.half}), because random CPU times sometimes run longer than the GPU step.</p>`,
      `<p>At ${pct(r3.ratio, 0)} the CPU is the longer part: overlap still hides all of the GPU time, the step now lasts as long as the CPU part, and the gain falls to ${times(r3.speedup)}. The GPU is idle again. Past that point only a cheaper CPU path helps.</p>`,
    ],
    callout: { kind: 'insight', text: 'Overlap saves the shorter of the two parts, so the gain peaks when CPU and GPU take equally long.' },
    changes: [['+', `${times(r0.speedup)} at ${pct(r0.ratio, 0)} CPU`]], metrics: chips('decode loop', 'none extra', `${times(r0.speedup)} to ${times(r2.speedup)}`),
    scene: () => barsCard('Gain by CPU share (our demo)', s.rows.map((r) => ({ label: `${pct(r.ratio, 0)} of GPU`, v: r.speedup, text: times(r.speedup), color: r.ratio > 1 ? COL.changed : COL.hit })), 'the gain peaks at a match'),
  },
  {
    short: 'Small models', chapter: 'concept', title: 'Why small models gain more',
    body: [
      `<p>The SGLang post: "${say('small')}" Our arithmetic shows why. Take the CPU time implied above, ${fmtMs(s.c)} per step, and keep it the same (our reading: it does not depend on the model). Against Qwen3-8B's ${fmtMs(s.g)} step it is ${pct(s.c / s.g, 0)}. Against our floor for one Qwen3-0.6B step, ${fmtMs(s.gs)}, it is ${times(s.cOverGs)} the GPU time.</p>`,
      `<p>Overlap then hides all of the GPU step (${fmtMs(s.smallHidden)}) and the step takes as long as the CPU part: ${times(s.smallSpeedup)} over the plain loop. The GPU still idles for ${fmtMs(s.smallIdle)} each step, so a small model needs a cheap scheduler, not only an overlapped one.</p>`,
      `<p>Large tensor parallelism makes the GPU part shorter too, since each GPU reads only a slice of the weights (our reading; the post gives no number for it). These figures use floors, and a real step is longer, so the real shares are smaller.</p>`,
    ],
    callout: { kind: 'insight', text: 'The CPU cost per step stays about the same, so the shorter the GPU step, the larger its share.' },
    changes: [['~', 'small model: CPU longer than GPU']], metrics: chips('small-model decode', `${fmtMs(s.c)} CPU vs ${fmtMs(s.gs)} GPU`, `${times(s.smallSpeedup)} at most`),
    scene: () => barsCard('GPU step floor and CPU part', [
      { label: 'Qwen3-8B GPU', v: s.g, text: fmtMs(s.g), color: COL.own },
      { label: 'Qwen3-0.6B GPU', v: s.gs, text: fmtMs(s.gs), color: COL.own },
      { label: 'CPU part', v: s.c, text: fmtMs(s.c), color: COL.changed },
    ], 'the small step is shorter'),
  },
  {
    short: 'Pauses', chapter: 'concept', title: 'When the engine stops overlapping',
    body: [
      `<p>Overlap needs the CPU to plan without the last result. Sometimes it cannot. SGLang turns overlap off for one batch in two cases. After two prefill batches in a row: "${say('prefillOff')}" And when a grammar needs the last token: "${say('grammarDep')}" (structured output, lesson 5.29). A second comment there reads: "${say('grammarSync')}"</p>`,
      `<p>vLLM does the same for grammars: when a request's last token is still pending, it holds the sampling step back: "${say('deferSample')}" The async scheduler flags such steps in code with ${code('pendingGrammar')}. By default vLLM also switches the feature off for pooling models: "${say('poolingOff')}"</p>`,
      `<p>Our demo can show what a pause costs. Make every ${fmtInt(SIM.syncEvery)}th step fully serial (our assumption, not a measured rate). At ${pct(r0.ratio, 0)} CPU the gain goes from ${times(r0.speedup)} to ${times(r0.speedupMixed)}; at ${pct(r2.ratio, 0)} from ${times(r2.speedup)} to ${times(r2.speedupMixed)}. The more CPU work, the more a pause costs.</p>`,
    ],
    callout: { kind: 'warn', text: 'A feature that needs the last token (a grammar, for example) can pause overlap: measure them together.' },
    changes: [['~', 'some steps run plain']], metrics: chips('scheduler', 'a plain step now and then', `${times(r2.speedup)} to ${times(r2.speedupMixed)}`),
    scene: () => tableCard('Gain with pauses (our demo)', [['CPU share', 14, 'start'], ['overlap', 250, 'end'], ['with pauses', 406, 'end']],
      s.rows.map((r) => [pct(r.ratio, 0), times(r.speedup), times(r.speedupMixed)]), 'pauses cost the gain', 2),
  },
  {
    short: 'Switches', chapter: 'concept', title: 'Where the switches are',
    body: [
      `<p>In vLLM ${VERSION}, the docs say: ${code('asyncDoc')} Its config turns it on for you: "${say('autoOn')}" The off switch is ${raw(CMD.vllmOff)}, named in its error message: "${say('noFlag')}".</p>`,
      `<p>SGLang: "${say('onByDefault')}", said the v0.4 post, and the flag now reads: "${say('sglangFlag')}" That is ${raw(CMD.sglangOff)}. The small teaching engine mini-sglang lists the same idea ("${say('miniHides')}") and has an off switch for tests: ${raw(CMD.miniOff)}.</p>`,
      `<p>The post's own comparison used one load for both runs: ${raw(CMD.bench)}, model ${BENCH.model}, once with ${raw('--disable-overlap')}. It names no GPU for that run, and it gives only the ${SPEEDUP}× result, so we do not know the spread. Take it as one published case.</p>`,
    ],
    callout: { kind: 'tip', text: 'Both engines have overlap on by default. Your job is to know the switch and to test with it on and off.' },
    changes: [['+', 'one off switch per engine']], metrics: chips('server flags', 'one flag to compare', 'on by default'),
    scene: () => tableCard('Overlap on and off', [['engine', 14, 'start'], ['off switch', 406, 'end']], [
      ['vLLM', CMD.vllmOff],
      ['SGLang', CMD.sglangOff],
      ['mini-sglang', 'env variable'],
    ], 'one switch to test', 0),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What overlap gives you, in order',
    body: [
      `<p>What it does: the CPU plans the next step while the GPU runs step N, so the CPU time drops out of the step as long as it is shorter than the GPU time. Published case: ${SPEEDUP}× (SGLang, ${BENCH.model}). Our model at our floor: the same CPU time is ${pct(s.cShare)} of a serial step.</p>`,
      `<p>What it costs: a scheduler that works from counts, one late stop per request, and pauses where the next step needs the last token. What it does not fix: a CPU part longer than the GPU part.</p>`,
      `<p>Next: five symptoms an engine dashboard shows and the knob for each (lesson 5.22).</p>`,
    ],
    callout: { kind: 'tip', text: 'Check the switch, run on and off at your real batch size, and watch the pauses when you add a grammar.' },
    changes: [['+', 'CPU hidden when shorter than GPU']], metrics: chips('decode loop', 'a late stop, pauses', `${times(r0.speedup)} at ${pct(r0.ratio, 0)} CPU`),
    scene: () => textCard('Hiding the CPU, in short', [
      'plan the next step during this one',
      'saves the shorter of the two parts',
      'small models gain more',
      'some steps still run plain',
    ], 'the shorter part is hidden'),
  },
];

export const lesson = {
  id: 't5-hiding-cpu-overlap', number: '5.21a', track: 'Track 5: Inference engineering', section: 'D. Inside an engine',
  title: 'Hiding the CPU: overlap and async scheduling',
  summary: `How an engine plans the next step on the CPU while the GPU runs the current one, what that costs, and how much time it saves, in SGLang and vLLM ${VERSION}.`,
  minutes: 12, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '5.22 Five symptoms, five knobs', nextHref: '#/5.22/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What the GPU waits for in a plain loop', step: 1 },
    { text: 'How the CPU runs one batch ahead', step: 3 },
    { text: 'What it costs and how much it saves', step: 6 },
    { text: 'When overlap pauses, and where the switches are', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t5-hiding-cpu-overlap.py', import.meta.url), 'The CPU time a gain implies, a small-model case, and a seeded run of decode steps with and without overlap. Change the CPU share or how often a step pauses and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t5-hiding-cpu-overlap/math.js'),
  },
};
