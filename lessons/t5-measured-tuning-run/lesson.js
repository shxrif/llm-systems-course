// Lesson 5.52: a measured tuning run. Every fact comes from ./math.js; no number is typed here
// (tests/check-t5-measured-tuning-run.mjs fails if one is).
import {
  RUN_DATE, story, quiz, say, EXPR, FORMULA, CMD, FILES, C, N, REQ, SIM, NOISE, ENGINE, MODEL, MACHINE, SLOTS, H100_CHATS, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, f1, f2, ms1, ms2, tps, times, pct, range,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (change, seen, verdict) => ({ change: metric(change, 'what we changed'), seen: metric(seen, 'what we measured'), verdict: metric(verdict, 'what we can say') });
const ORD = ['first', 'second', 'third', 'fourth', 'fifth'];
const SETUP = `${MACHINE.chip}, ${MACHINE.ramGB} GB, llama.cpp ${ENGINE.build}, ${MODEL.name} (${MODEL.file})`;

const steps = [
  {
    short: 'The question', chapter: 'problem', title: 'Did the change help? Start from a run you can repeat',
    body: [
      `<p>A tuning run answers one question: did this change make my number better, and by how much? A guess or a calculated best case cannot answer it. We have to measure, change one thing, and measure again.</p>`,
      `<p>The run in this lesson is ours, made on ${RUN_DATE} for lesson 5.18 and saved in the course folder. Setup: ${SETUP}; script ${raw(CMD.script)}. It is not the H100 of the earlier lessons: we have no GPU run, and none is claimed here. Where the H100 appears, it is a floor from our model (lesson 5.12).</p>`,
      `<p>Five moves, one per step below: take a baseline and keep its spread; look for the bottleneck; change one knob; check that your model of the step predicts a new point; say what you could not tell.</p>`,
    ],
    callout: { kind: 'insight', text: 'A result is a number, its spread, the setup, and what you did not test.' },
    changes: [['+', 'a repeatable run']], metrics: chips('nothing yet', 'one question', 'start from a baseline'),
    scene: () => textCard('A tuning run', [
      'baseline, with its spread',
      'find the bottleneck',
      'change one knob',
      'does the model predict?',
      'say what you could not tell',
    ], 'five moves'),
  },
  {
    short: 'Baseline', chapter: 'concept', title: 'The baseline: several rounds, and keep the spread',
    body: [
      `<p>The server: ${raw(say('runC'))}. Each request asks for the same ${REQ.tokens} tokens, and the request tells the engine to ignore its end token so every round has the same length: ${code('ask')}</p>`,
      `<p>The script does one warm-up pass (${code('warm')}) and then ${REQ.rounds} timed rounds (${code('rounds')}). The number we track is total tokens per second for all requests together. With one request, the ${REQ.rounds} rounds gave ${C.total[1].map(f1).join(', ')}. The median is ${tps(s.one.med)}; the lowest round is ${f1(s.one.lo)} and the highest ${f1(s.one.hi)}.</p>`,
      `<p>Why keep all of them? One round could have told us ${f1(s.one.lo)} or ${f1(s.one.hi)}, and both are real. Some of the spread is ours. Our run note says: "${say('otherApps')}" llama.cpp's own benchmark tool also repeats each test, five times by default: "${say('reps')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'Report the median and the lowest and highest round, not one run.' },
    changes: [['+', `median ${tps(s.one.med)}`]], metrics: chips('nothing', `${f1(s.one.lo)} to ${f1(s.one.hi)} tok/s`, `baseline ${tps(s.one.med)}`),
    scene: () => barsCard('One request, tokens per second', C.total[1].map((v, i) => ({ label: ORD[i], v, text: f1(v), color: v === s.one.med ? COL.own : COL.mixed })), `median ${f1(s.one.med)}`),
  },
  {
    short: 'Bottleneck', chapter: 'concept', title: 'Find the bottleneck: the step against its floor',
    body: [
      `<p>A decode <b>step</b> is one pass of the engine that gives each running request one token. The server counts them: "${say('decode')}" With one request, the median round took ${f2(s.one.wall)} s for ${fmtInt(s.one.calls)} steps, so a step took ${ms1(s.one.stepMs)} (our arithmetic: ${EXPR.step}, which includes the short prompt read).</p>`,
      `<p>The floor for a memory-bound step (one limited by how fast the chip reads memory) is ${FORMULA.floor}: ${EXPR.floor} = ${ms2(s.floorMs)} (our arithmetic). The file size is from the download notes ("${say('weights')}"), and Apple says: "${say('apple')}" That is a peak a program may not reach, so the real floor is higher.</p>`,
      `<p>The measured step is ${times(s.overFloor, 1)} the floor. Our reading: reading the weights is not what fills this step. We did not profile, so we do not know what does. Two guesses to test, not findings: many small pieces of GPU work per step, and the CPU preparing each step. A profiler trace is the next measurement.</p>`,
    ],
    callout: { kind: 'warn', text: 'A step far above its floor means a knob that only saves weight reads will not help much.' },
    changes: [['~', `step ${ms1(s.one.stepMs)} against floor ${ms2(s.floorMs)}`]], metrics: chips('nothing', `${ms1(s.one.stepMs)} per step`, `${times(s.overFloor, 1)} the floor`),
    scene: () => barsCard('One request, one step', [
      { label: 'floor', v: s.floorMs, text: ms2(s.floorMs), color: COL.hit },
      { label: 'measured', v: s.one.stepMs, text: ms1(s.one.stepMs), color: COL.changed },
    ], 'five times the floor'),
  },
  {
    short: 'One knob', chapter: 'concept', title: `Change one knob: ${SLOTS} requests at once instead of one`,
    body: [
      `<p>The knob: how many requests are in flight together. The server has ${SLOTS} slots (${code('slots')}), so up to ${SLOTS} requests share each step (a slot is one place in the server where a request can run). Nothing else changes: same server, same prompt, same ${REQ.tokens} tokens, same ${REQ.rounds} rounds.</p>`,
      `<p>Guess first, so the result can surprise us. If a step cost the same for any number of requests, ${SLOTS} requests would give ${times(SLOTS, 0)}. If a step cost in proportion to the requests, we would get no gain. The truth is between.</p>`,
      `<p>Measured, total tokens per second: one request ${tps(s.one.med)} (${range(s.one)}); two ${tps(s.two.med)}; ${SLOTS} requests ${tps(s.four.med)} (${range(s.four)}). The gain is ${times(s.gain4)}, ${pct(s.linearShare)} of the ${times(SLOTS, 0)} ceiling. The ranges do not touch: the lowest ${SLOTS}-request round (${f1(s.four.lo)}) is above the highest one-request round (${f1(s.one.hi)}), so even the worst pairing is a gain of ${times(s.worstGain)}. Same server, same prompt, same rounds, and the ranges do not touch, so we believe the gain.</p>`,
    ],
    callout: { kind: 'insight', text: 'Believe a change when the lowest round after beats the highest round before.' },
    changes: [['+', `${times(s.gain4)} total tokens per second`]], metrics: chips(`${SLOTS} requests`, `${tps(s.four.med)} total`, `${times(s.gain4)}, ranges apart`),
    scene: () => tableCard('Total tokens per second (median)', [['requests', 14, 'start'], ['median', 210, 'end'], ['lowest to highest', 406, 'end']], [s.one, s.two, s.four].map((r) => [String(r.n), f1(r.med), range(r)]), `${times(s.gain4)} more`, 2),
  },
  {
    short: 'The model', chapter: 'concept', title: 'A model of the step, and a test of it',
    body: [
      `<p>Why ${times(s.gain4)} and not ${times(SLOTS, 0)}? Try a simple model: ${FORMULA.step}. Two points fix it: one request took ${ms1(s.one.stepMs)} a step and ${SLOTS} took ${ms1(s.four.stepMs)}. That gives a fixed part of ${ms1(s.fixed)} and ${ms2(s.per)} for each request (our arithmetic).</p>`,
      `<p>Two points always fit a line, so the test is a third point we did not use. The model predicts ${ms1(s.predTwo)} for two requests; the measured step was ${ms1(s.two.stepMs)}. It fits. Our reading: most of a step is a fixed cost, and each extra request adds a little, so more requests per step is cheap. This matches the step being far above its floor. It is a fit to one small model on one laptop, not a law.</p>`,
    ],
    callout: { kind: 'tip', text: 'Fit on two points and test on a third; a model that was never tested is a guess.' },
    changes: [['+', `fixed ${ms1(s.fixed)}, ${ms2(s.per)} per request`]], metrics: chips('nothing', `${ms1(s.predTwo)} against ${ms1(s.two.stepMs)}`, 'the model holds'),
    scene: () => barsCard('Step time at two requests', [
      { label: 'predicted', v: s.predTwo, text: ms1(s.predTwo), color: COL.mixed },
      { label: 'measured', v: s.two.stepMs, text: ms1(s.two.stepMs), color: COL.own },
    ], 'predicted, then measured'),
  },
  {
    short: 'The limit', chapter: 'concept', title: 'When the knob stops: eight requests, four slots',
    body: [
      `<p>Next point: eight requests at once. The server still has ${SLOTS} slots, and the engine took ${fmtInt(s.eight.calls)} steps for the round instead of ${fmtInt(s.four.calls)}: two rounds of ${SLOTS}, the second waiting for the first. The flag for slots is ${raw(CMD.parallel)}: "${say('npFlag')}"</p>`,
      `<p>The model predicts it: two rounds, each at the ${SLOTS}-request step, give ${tps(s.predEight)}. Measured: median ${tps(s.eight.med)}, range ${range(s.eight)}. No gain over ${SLOTS} (${times(s.gain8)}), and the ranges overlap.</p>`,
      `<p>So the next knob is the slot count. We did not run it, so we do not say what it would give. Our reading is that it could lift this ceiling, but memory per slot and the per-request part of the step would decide, and only a run can tell.</p>`,
    ],
    callout: { kind: 'insight', text: 'When more load stops adding, read the counters before you blame the engine.' },
    changes: [['~', `${tps(s.eight.med)} total at eight requests, no gain`]], metrics: chips('more requests', `${tps(s.eight.med)} total`, `no gain, ${fmtInt(s.eight.calls)} steps`),
    scene: () => tableCard('Requests, steps and total speed', [['requests', 14, 'start'], ['steps', 210, 'end'], ['median', 406, 'end']], [s.one, s.two, s.four, s.eight].map((r) => [String(r.n), fmtInt(r.calls), f1(r.med)]), 'slots set the ceiling', 3),
  },
  {
    short: 'No change seen', chapter: 'concept', title: 'A change that showed nothing: the context size',
    body: [
      `<p>Lesson 5.18 also ran a server with defaults (${raw(CMD.defaults)}) and one started with ${raw(CMD.ctx)} set smaller (${raw(say('runC'))}). The flag: "${say('ctxFlag')}" The planned memory fell from ${fmtInt(s.memBig)} MiB to ${fmtInt(s.memSmall)} MiB, ${times(s.memCut, 1)} less.</p>`,
      `<p>Did speed change? One request: defaults median ${tps(s.A1.med)} (${range(s.A1)}), smaller context ${tps(s.one.med)} (${range(s.one)}). ${SLOTS} requests: ${tps(s.A4.med)} (${range(s.A4)}) against ${tps(s.four.med)} (${range(s.four)}). The ranges overlap, so we saw no difference.</p>`,
      `<p>That is not a clean test, and we do not claim it is. Two flags differed (${raw(CMD.ctx)} and the extra logging, ${raw('-lv')}), the defaults run had fewer rounds, and the runs were made at different times with other apps open. One knob at a time is the rule; this pair broke it. The verdict is: no difference seen, no claim about ${raw(CMD.ctx)}.</p>`,
    ],
    callout: { kind: 'warn', text: 'If two things changed, credit neither one. Rerun with one change.' },
    changes: [['~', 'memory plan down, speed unchanged within the spread']], metrics: chips('context size and logging', 'ranges overlap', 'no claim'),
    scene: () => tableCard('Defaults against smaller context', [['requests', 14, 'start'], ['defaults', 210, 'end'], ['smaller -c', 406, 'end']], [
      ['one', `${range(s.A1)}`, `${range(s.one)}`],
      [String(SLOTS), `${range(s.A4)}`, `${range(s.four)}`],
    ], 'ranges overlap', 1),
  },
  {
    short: 'How many rounds', chapter: 'concept', title: 'How big must a change be to show?',
    body: [
      `<p>No difference seen is not no difference. With the spread we saw (about plus or minus ${pct(NOISE)} around the middle at one request) we can ask how often two sets of ${SIM.rounds} rounds look apart (the lowest round of one set above the highest of the other) when we know the truth.</p>`,
      `<p>Our simulation (a computer test with fixed pseudo-random numbers, Park-Miller, ${fmtInt(SIM.trials)} repeats each, noise ${pct(NOISE)} assumed from the spread, not measured): when nothing changed, the sets looked apart ${pct(s.sim[0].share, 1)} of the time. When the true gain was ${times(s.sim[1].ratio, 1)}, ${pct(s.sim[1].share, 0)}. When it was our ${times(s.sim[2].ratio)}, ${pct(s.sim[2].share, 0)}.</p>`,
      `<p>So ${SIM.rounds} rounds can only show a big gain; a small one hides in the noise. In the context-size test a small real effect of the context size could hide. More rounds, or a quieter machine, would narrow the spread. Lesson 5.48 has the benchmarking rules for a serving test.</p>`,
    ],
    callout: { kind: 'insight', text: 'A small gain needs many rounds or a quiet machine; five noisy rounds only show big ones.' },
    changes: [['+', `a ${times(s.sim[1].ratio, 1)} gain shows ${pct(s.sim[1].share, 0)} of the time`]], metrics: chips('rounds and noise', `simulated: ${pct(s.sim[1].share, 0)} at ${times(s.sim[1].ratio, 1)}`, 'big gains only'),
    scene: () => barsCard('Sets of rounds that look apart', s.sim.map((x) => ({ label: `true ${times(x.ratio, 1)}`, v: x.share, text: pct(x.share, 1), color: x.share > 0.5 ? COL.hit : COL.changed })), 'small gains hide'),
  },
  {
    short: 'On the H100', chapter: 'concept', title: 'The same moves on the H100 floor model',
    body: [
      `<p>The course story is Qwen3-8B on one H100 with vLLM. We have no run of it, so everything here is a floor by our model (lesson 5.12), the fewest milliseconds a step can take. For ${H100_CHATS} chats at once the floor is ${ms2(s.h100.stepB)} a step against ${ms2(s.h100.step)} for one chat: a gain of ${times(s.h100.gain, 1)}, ${pct(s.h100.share)} of the ${times(H100_CHATS, 0)} ceiling (our arithmetic).</p>`,
      `<p>On the laptop, ${SLOTS} requests gave ${pct(s.linearShare)} of their ceiling, measured. A floor says the most you can hope for; a measurement says what you got. Different machine, model and engine, so we compare the shape, not the numbers.</p>`,
      `<p>An H100 run would use the same five moves: a baseline with its spread, the step against its floor, one knob, a model checked on a third point, and a list of what was not tested.</p>`,
    ],
    callout: { kind: 'tip', text: 'Use the floor to know what to expect, and the run to know what you got.' },
    changes: [['+', `floor gain ${times(s.h100.gain, 1)} against measured ${times(s.gain4)}`]], metrics: chips('nothing', 'floors, no GPU run', `${pct(s.h100.share)} of linear (floor)`),
    scene: () => barsCard('Share of the ceiling reached', [
      { label: 'floor, H100', v: s.h100.share, text: pct(s.h100.share), color: COL.mixed },
      { label: 'measured, M1', v: s.linearShare, text: pct(s.linearShare), color: COL.own },
    ], 'floor against run'),
  },
  {
    short: 'The write-up', chapter: 'result', title: 'The write-up: result, setup and what you did not test',
    body: [
      `<p>A finished tuning run fits in a short note. Result: with ${SLOTS} requests in flight, total speed rose from ${tps(s.one.med)} to ${tps(s.four.med)} (${times(s.gain4)}), and the ranges do not touch. Setup: ${SETUP}; script ${raw(CMD.script)}; flags ${raw(say('runC'))}; ${REQ.rounds} rounds after a warm-up; ${REQ.tokens} tokens per request.</p>`,
      `<p>Limits: more requests than slots gave no gain; the context-size comparison was not clean, so no claim; other apps were open; the cause of the fixed part of the step was not profiled; the slot count and an H100 were not run.</p>`,
      `<p>Next: vectors, dot products and embeddings, the maths that the rest of the course uses (lesson 0.1).</p>`,
    ],
    callout: { kind: 'tip', text: 'Write the number, its spread, the setup, the one change, and what you did not test.' },
    changes: [['+', 'result, setup, limits']], metrics: chips(`${SLOTS} requests at once`, `${tps(s.four.med)} total`, `${times(s.gain4)} gain, ranges apart`),
    scene: () => textCard('Our run, in one place', [
      `baseline ${f1(s.one.med)}, ${SLOTS} requests ${f1(s.four.med)}`,
      'ranges apart: believed',
      'more than the slots: no gain',
      'context size: no claim',
      'not run: slots, profiler, H100',
    ], `${times(s.gain4)} with one knob`),
  },
];

export const lesson = {
  id: 't5-measured-tuning-run', number: '5.52', track: 'Track 5: Inference engineering', section: 'J. Capstones',
  title: 'A measured tuning run',
  summary: `One real tuning run on a small model and a laptop: find the bottleneck, change one knob, measure again with the spread, and write down what you could not tell. Setup: ${SETUP}.`,
  minutes: 15, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '0.1 Vectors, dot products and embeddings', nextHref: '#/0.1/1',
  metrics: [{ key: 'change', label: 'Changed' }, { key: 'seen', label: 'Measured' }, { key: 'verdict', label: 'Verdict' }],
  legend: [],
  goals: [
    { text: 'A baseline with its spread', step: 2 },
    { text: 'The step against its floor', step: 3 },
    { text: 'One knob, measured again', step: 4 },
    { text: 'Writing down what you could not tell', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t5-measured-tuning-run.py', import.meta.url), 'Recompute the medians, the step times, the step model and its test from the saved rounds, then run the small noise simulation. Change the noise or the number of rounds and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t5-measured-tuning-run/math.js'),
  },
};
