// Lesson 5.51: hold the peak, plan for 10x. Every fact comes from ./math.js; no number is typed here
// (tests/check-t5-hold-peak-plan.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, TRAFFIC, PLAN, SIM, VERSION, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, fmtMs, fmtS, f1, pct, times, rps,
} from './math.js';
import { CHAT } from '../specdec/math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (limit, rate, gpus) => ({ limit: metric(limit, 'slots per GPU'), rate: metric(rate, 'what it holds'), gpus: metric(gpus, 'GPUs') });
const cols = [['item', 14, 'start'], ['value', 406, 'end']];
const grow = times(TRAFFIC.growth, 0);

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: `The traffic grows ${grow}: ${grow} the GPUs?`,
    body: [
      `<p>A chat service runs Qwen3-8B on one H100 with vLLM ${VERSION}. Each chat is a ${fmtInt(CHAT.prompt)}-token prompt and a ${fmtInt(CHAT.answer)}-token answer, the chat of lessons 5.25 to 5.28. On average ${TRAFFIC.avg} requests arrive a second. At the busiest moment it is ${TRAFFIC.peakFactor} times that: ${EXPR.today}. That factor is our assumption; yours comes from your own logs. Then the traffic grows ${grow}: ${EXPR.grow}.</p>`,
      `<p>Two questions. How many <b>slots</b> (chats running in the batch at once) does a request rate need? And when the rate grows, do you add GPUs, or make each GPU hold more?</p>`,
      `<p>Every time below is a <b>floor by our model</b> (lesson 5.12): the fewest milliseconds a step can take at the H100's peak speeds. Real steps are slower and we ran nothing on a GPU. This lesson is the plan on paper; lesson 5.52 measures.</p>`,
    ],
    callout: { kind: 'insight', text: 'Size for the busiest moment, not the average, and say which limit you hit first.' },
    changes: [['+', 'a rate to hold and a rate to plan for']], metrics: chips('—', '—', '—'),
    scene: () => tableCard('The service (our assumptions)', cols, [
      ['average', rps(TRAFFIC.avg, 0)],
      ['busiest moment', rps(s.peak, 0)],
      ['after the growth', rps(s.big, 0)],
      ['one chat', `${fmtInt(CHAT.prompt)} + ${fmtInt(CHAT.answer)} tokens`],
    ], `plan for ${rps(s.big, 0)}`, 2),
  },
  {
    short: 'Little', chapter: 'concept', title: 'Slots = rate × time in a slot',
    body: [
      `<p>Little's law is named for J. D. C. Little, who wrote it up again in a paper on its anniversary (Operations Research). He says that "${say('littleL')}" (call it L) "${say('littleRate')}" (the rate) "${say('littleW')}" (the time). He adds that it "${say('littleAny')}", so the order you serve in does not change it. In words: ${FORMULA.little}.</p>`,
      `<p>In vLLM the count is one you can read. A slot is one request in the running batch, capped by ${raw(CMD.seqs)} ("${say('seqsDoc')}"). The gauge ${raw(CMD.running)} is described as "${say('running')}", and ${raw(CMD.waiting)} as "${say('waiting')}". If nothing waits, the running gauge is L, the number the law predicts.</p>`,
      `<p>The law needs no model of the traffic and no model of the server. It only needs the averages to be steady over the time you look at. That is why it is the first tool for sizing.</p>`,
    ],
    callout: { kind: 'tip', text: 'Check the law on your own gauges: rate times time in a slot should match the running count.' },
    changes: [['+', 'slots = rate × time in a slot']], metrics: chips('L = rate × W', 'running gauge', '—'),
    scene: () => textCard('Little\'s law for one GPU', [
      'L: chats running now (the gauge)',
      'rate: chats arriving a second',
      'W: seconds a chat holds its slot',
      'it holds in any service order',
    ], 'slots = rate × time'),
  },
  {
    short: 'Time in a slot', chapter: 'concept', title: 'A chat stays longer when the GPU is busier',
    body: [
      `<p>How long is W? A chat holds its slot for its prefill (reading the prompt) and then one decode step for each further token, as in lesson 5.4. Alone on our floor: prefill ${fmtMs(s.one.prefill)}, steps of ${fmtMs(s.one.plain)}, so ${fmtS(s.aloneW)} in all.</p>`,
      `<p>With more chats the step is longer. Each step reads the weights once and every running chat's K and V (lesson 5.7): ${fmtInt(s.per)} bytes a token at BF16, about ${fmtInt(s.ctx)} tokens in a chat half-way through its answer. So each extra slot adds about ${fmtMs(s.shBf.b)} to W (our arithmetic: ${fmtInt(CHAT.answer - 1)} steps, each a little longer).</p>`,
      `<p>The table shows it. The chat does the same work in every row; only the number of neighbours changes. This is why the slots a rate needs grow faster than the rate: more load makes W longer, and a longer W needs more slots again.</p>`,
    ],
    callout: { kind: 'insight', text: 'W is not a constant: it grows with the slots in use, so solve for both together.' },
    changes: [['+', 'W grows with the slots in use']], metrics: chips('—', `${fmtMs(s.shBf.b)} per slot`, '—'),
    scene: () => tableCard('One chat\'s time in its slot (floor)', [['slots in use', 14, 'start'], ['step', 250, 'end'], ['W', 406, 'end']],
      s.ladder.map((r) => [fmtInt(r.n), fmtMs(r.step), fmtS(r.W)]), 'W grows with load', 3),
  },
  {
    short: 'Today', chapter: 'concept', title: 'How many slots does today\'s peak need?',
    body: [
      `<p>Solve slots = rate × W(slots) for the busiest moment (our arithmetic; the answer is where the two sides meet). At ${rps(s.peak, 0)}: ${f1(s.nowPeak)} slots, W = ${fmtS(s.wPeak)}, and the step at that load is ${fmtMs(s.stepAtPeak)}.</p>`,
      `<p>Using the lone chat's ${fmtS(s.aloneW)} would give ${f1(s.naiveSlots)} slots: too few, because it forgets that neighbours slow every step. At the average rate of ${rps(s.avg, 0)} the answer is ${f1(s.nowAvg)} slots.</p>`,
      `<p>One GPU is plenty for today. The next steps ask how many slots one GPU can hold, because that decides what ${rps(s.big, 0)} needs.</p>`,
    ],
    callout: { kind: 'warn', text: 'Do not size from the lone-chat time: the answer comes out too small.' },
    changes: [['+', `${f1(s.nowPeak)} slots at the peak`]], metrics: chips(f1(s.nowPeak), fmtS(s.wPeak), `${s.todayGpus} is enough`),
    scene: () => barsCard('Slots needed (our arithmetic)', [
      { label: 'average', v: s.nowAvg, text: f1(s.nowAvg), color: COL.hit },
      { label: 'peak, lone W', v: s.naiveSlots, text: f1(s.naiveSlots), color: COL.mixed },
      { label: 'peak', v: s.nowPeak, text: f1(s.nowPeak), color: COL.own },
    ], 'solve for both'),
  },
  {
    short: 'One GPU', chapter: 'concept', title: 'What one GPU can hold: three limits',
    body: [
      `<p>${FORMULA.limit}. KV room: a chat reserves its whole length, ${EXPR.chat}, which is ${fmtInt(s.bf.perChat)} blocks of ${fmtInt(s.bf.blockTokens)} tokens (lesson 5.8), out of ${fmtInt(s.bf.pool)} blocks in the pool, so ${fmtInt(s.bf.kv)} chats. Step time: the most slots whose step stays under the ${PLAN.itlMs} ms between tokens we chose to promise, ${fmtInt(s.bf.itl)}. And ${raw(CMD.seqs)}: vLLM's default on a GPU of this size is ${fmtInt(s.bf.seqs)} (its code, in ${raw('arg_utils.py')}).</p>`,
      `<p>The smallest wins: ${s.bf.binding}, at ${fmtInt(s.bf.limit)}. Raising ${raw(CMD.seqs)} would change nothing here, because the cache is full first. Today's peak uses ${pct(s.peakShare)} of it.</p>`,
      `<p>The ${PLAN.itlMs} ms is our choice for the example; pick the one your users feel. A tighter promise lowers the step-time limit and may make it the one that binds.</p>`,
    ],
    callout: { kind: 'insight', text: 'Name the limit that binds: it tells you what to change.' },
    changes: [['+', `${fmtInt(s.bf.limit)} slots, ${s.bf.binding} binds`]], metrics: chips(fmtInt(s.bf.limit), s.bf.binding, '—'),
    scene: () => barsCard('Slots one GPU holds (BF16 cache)', [
      { label: 'KV room', v: s.bf.kv, text: fmtInt(s.bf.kv), color: COL.changed },
      { label: 'step time', v: s.bf.itl, text: fmtInt(s.bf.itl), color: COL.mixed },
      { label: 'max_num_seqs', v: s.bf.seqs, text: fmtInt(s.bf.seqs), color: COL.hit },
    ], `${s.bf.binding} binds`),
  },
  {
    short: 'Headroom', chapter: 'concept', title: `Plan at ${pct(PLAN.headroom)} of the limit`,
    body: [
      `<p>Arrivals are random, so the number of chats in slots wobbles around its mean. Our demo (seeded, stdlib Python, in the code box): random arrivals at ${rps(s.peak, 0)} for ${fmtInt(s.simMinutes)} minutes, each chat holding a slot for ${fmtS(s.wPeak)}, counted once a second. Mean ${f1(s.jit.mean)} slots in use; in the busiest ${pct(s.tail)} of seconds ${fmtInt(s.jit.p99)} (${times(s.jitterRatio)}); the most ${fmtInt(s.jit.max)} (${times(s.jitterMaxRatio)}).</p>`,
      `<p>That is only random timing; real traffic has bursts too. Nearer the limit a queue also builds fast: in lesson 5.15's one-server model the wait is ${FORMULA.wait} service times, ${f1(s.queue[0])} at ${pct(s.queueRho[0])} load and ${f1(s.queue[1])} at ${pct(s.queueRho[1])}. Our reading: plan to use ${pct(PLAN.headroom)} of the limit, which is ${times(s.headroomInv)} of room, enough for the demo's most extreme second. That share is our choice, not a rule; tune it with your own tail numbers.</p>`,
      `<p>For Qwen3-8B on this GPU that is ${fmtInt(s.pBf.n)} slots, where a chat holds its slot ${fmtS(s.pBf.W)} and the step is ${fmtMs(s.pBf.step)}.</p>`,
    ],
    callout: { kind: 'tip', text: 'Plan the average load at a share of the limit; the peak seconds eat the rest.' },
    changes: [['~', `plan at ${pct(PLAN.headroom)}: ${fmtInt(s.pBf.n)} slots`]], metrics: chips(fmtInt(s.pBf.n), `${times(s.jitterMaxRatio)} jitter`, '—'),
    scene: () => barsCard('Slots in use, random arrivals (demo)', [
      { label: 'mean', v: s.jit.mean, text: f1(s.jit.mean), color: COL.hit },
      { label: `busiest ${pct(s.tail)}`, v: s.jit.p99, text: fmtInt(s.jit.p99), color: COL.mixed },
      { label: 'most', v: s.jit.max, text: fmtInt(s.jit.max), color: COL.changed },
    ], 'the count wobbles'),
  },
  {
    short: 'More GPUs', chapter: 'concept', title: 'Option one: add GPUs',
    body: [
      `<p>Little's law the other way round: a GPU running ${fmtInt(s.pBf.n)} slots with each chat holding ${fmtS(s.pBf.W)} serves ${fmtInt(s.pBf.n)} ÷ ${fmtS(s.pBf.W)} = ${rps(s.pBf.rate)} (our arithmetic). For ${rps(s.big, 0)}: ${FORMULA.gpus}, so ${s.pBf.gpus} GPUs, and with ${PLAN.spare} spare ${s.pBf.withSpare}. Today it is ${s.todayGpus} with ${PLAN.spare} spare, ${s.todayWithSpare}.</p>`,
      `<p>For a model that fits one GPU, adding GPUs means replicas: vLLM's data parallel mode keeps "${say('dp')}" and "${say('dpLb')}". The spare is for a GPU that fails; without it, one failure takes the peak down with it (our reading). The same docs page says ${raw(CMD.seqs)} applies per replica, but the queue cap ${raw(CMD.queued)} applies to the whole server, so size the cap with that in mind.</p>`,
      `<p>To protect a full replica, vLLM can cap the queue: ${raw(CMD.queued)} means "${say('reject')}" The client then tries another replica instead of waiting behind a long queue.</p>`,
    ],
    callout: { kind: 'insight', text: 'Our reading: replicas serve independent chats, so the rate scales about one for one with GPUs; the cost is the GPUs.' },
    changes: [['+', `${s.pBf.withSpare} GPUs for ${rps(s.big, 0)}`]], metrics: chips(fmtInt(s.pBf.n), rps(s.pBf.rate), `${s.pBf.withSpare} with spare`),
    scene: () => tableCard('Add GPUs (BF16 cache, floors)', cols, [
      ['slots at plan', fmtInt(s.pBf.n)],
      ['rate per GPU', rps(s.pBf.rate)],
      ['GPUs for the peak', String(s.pBf.gpus)],
      ['with a spare', String(s.pBf.withSpare)],
    ], `${s.pBf.withSpare} GPUs`, 3),
  },
  {
    short: 'Hold more', chapter: 'concept', title: 'Option two: make each GPU hold more',
    body: [
      `<p>KV room binds, so make the cache cheaper. ${raw(CMD.kv)} stores K and V in one byte each: the vLLM blog says "${say('fp8Flag')}". It adds: "${say('fp8Gain')}"</p>`,
      `<p>On our floor model a token's cache drops from ${fmtInt(s.per)} to ${fmtInt(s.perF8)} bytes. KV room doubles to ${fmtInt(s.f8.kv)}, and the step-time room grows to ${fmtInt(s.f8.itl)}, so KV room still binds. At ${pct(PLAN.headroom)} that is ${fmtInt(s.pF8.n)} slots and ${rps(s.pF8.rate)} a GPU, ${times(s.fp8Gain)} the BF16 figure: ${s.pF8.gpus} GPUs, ${s.pF8.withSpare} with a spare.</p>`,
      `<p>Two cautions. Our floor halves the cache bytes exactly; the blog's own best case is that "${say('fp8Best')}" so expect less. And it holds only "provided accuracy holds up": run your own quality checks before you rely on it (lesson 5.30 covers where quantization error comes from).</p>`,
    ],
    callout: { kind: 'warn', text: 'A cheaper cache doubles room on paper; measure speed and quality on your own traffic before you plan on it.' },
    changes: [['~', `${s.pF8.gpus} GPUs plus a spare, not ${s.pBf.gpus}`]], metrics: chips(fmtInt(s.pF8.n), rps(s.pF8.rate), `${s.pF8.withSpare} with spare`),
    scene: () => barsCard('GPUs for the peak (spare included)', [
      { label: 'BF16 cache', v: s.pBf.withSpare, text: String(s.pBf.withSpare), color: COL.changed },
      { label: 'FP8 cache', v: s.pF8.withSpare, text: String(s.pF8.withSpare), color: COL.hit },
    ], 'fewer GPUs, if it holds'),
  },
  {
    short: 'The ceiling', chapter: 'concept', title: 'More slots stop paying',
    body: [
      `<p>Slots are not free to add. W = a + b × slots, with a = ${fmtS(s.shBf.a)} (the weights, read in every step) and b = ${fmtMs(s.shBf.b)} per slot (our arithmetic, memory-bound). A GPU's rate is slots ÷ W. As slots grow it flattens toward one divided by b, ${rps(s.shBf.cap)} however many you allow.</p>`,
      `<p>Our ${rps(s.pBf.rate)} is already ${pct(s.capShare)} of that ceiling, so doubling the slots would add little. The ceiling is set by the bytes each slot reads every step, so it moves only if the cache bytes fall (${rps(s.shF8.cap)} with an eight-bit cache) or you add GPUs.</p>`,
      `<p>Our reading: raising ${raw(CMD.seqs)} is rarely the answer, because it only helps while the weights' share of a step is still large.</p>`,
    ],
    callout: { kind: 'insight', text: 'Each slot costs a share of every step; past a point only fewer bytes per slot or more GPUs help.' },
    changes: [['-', 'more slots, less gain per slot']], metrics: chips(fmtInt(s.pBf.n), `${pct(s.capShare)} of ceiling`, '—'),
    scene: () => barsCard('Rate per GPU against its ceiling', [
      { label: 'at plan', v: s.pBf.rate, text: rps(s.pBf.rate), color: COL.own },
      { label: 'ceiling', v: s.shBf.cap, text: rps(s.shBf.cap), color: COL.mixed },
    ], `${pct(s.capShare)} of the ceiling`),
  },
  {
    short: 'No stacking', chapter: 'concept', title: 'Speed-ups do not simply stack',
    body: [
      `<p>Speculative decoding (lessons 5.25 and 5.28) shortens a chat's time in its slot, which should cut the slots needed. But its gain shrinks as the batch grows. The SGLang team measured EAGLE-3 "${say('e3Env')}": ${times(s.e3.g0)} the throughput at batch ${fmtInt(s.e3.b0)}, falling to ${times(s.e3.g1)} at batch ${fmtInt(s.e3.b1)} ("${say('e3Batch')}").</p>`,
      `<p>Our plan runs ${fmtInt(s.pBf.n)} slots a GPU, ${times(s.e3.beyond, 1)} the largest batch in that table, and that test was Llama 3.1 8B in SGLang, not Qwen3-8B in vLLM. We found no source at our batch size, so we count no speculative-decoding gain.</p>`,
      `<p>Gains also do not multiply by default. Each lever moves a different limit: a cheaper cache moves KV room, a faster step moves step time. Our reading: multiplying their headline figures can count the same gain twice. Measure the pair together.</p>`,
    ],
    callout: { kind: 'warn', text: 'Do not multiply headline speed-ups; each one was measured alone at a batch that may be far from yours.' },
    changes: [['-', 'no speculative gain counted at this batch']], metrics: chips('—', `${times(s.e3.g1)} at batch ${fmtInt(s.e3.b1)}`, '—'),
    scene: () => barsCard('EAGLE-3 gain (SGLang, H100)', [
      { label: `batch ${fmtInt(s.e3.b0)}`, v: s.e3.g0, text: times(s.e3.g0), color: COL.hit },
      { label: `batch ${fmtInt(s.e3.b1)}`, v: s.e3.g1, text: times(s.e3.g1), color: COL.mixed },
    ], 'shrinks with the batch'),
  },
  {
    short: 'Choose', chapter: 'concept', title: 'More GPUs or more per GPU?',
    body: [
      `<p>Read the limit that binds and the ceiling (our reading, from the steps above).</p>`,
      `<p><b>KV room binds</b> (our case): make the cache cheaper, cap the chat length you reserve for, or add GPUs. <b>Step time binds</b>: only a shorter step helps (fewer bytes read per step) or more GPUs, because more slots make it worse. <b>${raw(CMD.seqs)} binds</b>: raise it, but only if KV room and step time still have room. <b>Near the ceiling</b>: more GPUs, or fewer bytes per slot.</p>`,
      `<p>Add GPUs when the rate outgrows what the best single-GPU setup holds, and for the spare. Squeeze each GPU first when it is cheap to test and does not touch quality. Either way, watch ${raw(CMD.running)} and ${raw(CMD.waiting)} at the busiest moment: running near the limit while requests wait means you are out of room.</p>`,
    ],
    callout: { kind: 'tip', text: 'Squeeze first what is cheap and safe; add GPUs for the rest and for the spare.' },
    changes: [['+', 'a rule by the limit that binds']], metrics: chips(s.bf.binding, 'by the binding limit', '—'),
    scene: () => textCard('If this limit binds, then', [
      'KV room: cheaper cache, or GPUs',
      'step time: shorter step, or GPUs',
      'max_num_seqs: raise it, if room',
      'near the ceiling: GPUs',
    ], 'change what binds'),
  },
  {
    short: 'The plan', chapter: 'result', title: 'The plan on one page',
    body: [
      `<p>Today: ${rps(s.peak, 0)} at the peak needs ${f1(s.nowPeak)} slots, so ${s.todayGpus} GPU with ${PLAN.spare} spare. At ${rps(s.big, 0)}: ${s.pBf.withSpare} GPUs with a BF16 cache, or ${s.pF8.withSpare} if an eight-bit cache passes your tests. All are floors by our model with ${pct(PLAN.headroom)} planned use, and nothing here was run on a GPU.</p>`,
      `<p>Before you buy: measure your real W and step time at the planned slot count, read the gauges at your busiest moment, test the cache change on your own prompts, and switch a replica off to see the peak survive.</p>`,
      `<p>Next: a real measured run on a small model (lesson 5.52).</p>`,
    ],
    callout: { kind: 'tip', text: 'Sizing on paper tells you where to look; only a measured run tells you the number.' },
    changes: [['+', `${s.pBf.withSpare} or ${s.pF8.withSpare} GPUs at ${rps(s.big, 0)}`]], metrics: chips(fmtInt(s.pBf.n), rps(s.pBf.rate), `${s.pBf.withSpare} or ${s.pF8.withSpare}`),
    scene: () => tableCard('GPUs, spare included (floors)', [['setup', 14, 'start'], ['peak', 300, 'end'], ['GPUs', 406, 'end']], [
      ['today', rps(s.peak, 0), String(s.todayWithSpare)],
      ['grown, BF16 cache', rps(s.big, 0), String(s.pBf.withSpare)],
      ['grown, FP8 cache', rps(s.big, 0), String(s.pF8.withSpare)],
    ], 'paper first, then measure', 2),
  },
];

export const lesson = {
  id: 't5-hold-peak-plan', number: '5.51', track: 'Track 5: Inference engineering', section: 'J. Capstones',
  title: `Hold the peak, plan for ${grow}`,
  summary: `How many slots a request rate needs (Little's law), what one H100 can hold with Qwen3-8B in vLLM ${VERSION}, and when to add GPUs or make each hold more. Floors by our model.`,
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '5.52 A measured tuning run', nextHref: '#/5.52/1',
  metrics: [{ key: 'limit', label: 'Limit' }, { key: 'rate', label: 'Rate' }, { key: 'gpus', label: 'GPUs' }],
  legend: [],
  goals: [
    { text: 'Turn a rate into slots with Little\'s law', step: 2 },
    { text: 'Find what one GPU can hold', step: 5 },
    { text: 'Plan headroom and the GPUs for the growth', step: 7 },
    { text: 'Choose more GPUs or more per GPU', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t5-hold-peak-plan.py', import.meta.url), 'Slots for the peak, the three limits and the GPU count for FP8 and BF16 caches, and the random-arrival demo. Change the rate, the headroom or the step-time promise and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t5-hold-peak-plan/math.js'),
  },
};
