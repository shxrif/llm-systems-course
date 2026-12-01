// Lesson 8.21: RL infrastructure. Every fact comes from ./math.js; no number is typed here
// (tests/check-t8-rl-infrastructure.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, SETUP,
  SOURCES, CHECKED, WORK, DEEPER, f1, f2, f3, pct, secs, ms, gb, fmtInt,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
// quotes are shown without their markdown marks (bold, code ticks, stars)
const TICK = String.fromCharCode(96), TICKS = new RegExp(TICK + '([^' + TICK + ']+)' + TICK, 'g');
const clean = (x) => esc(x).replace(/\*\*/g, '').replace(/\*/g, '').replace(TICKS, (m, g) => '<code>' + g + '</code>');
const qt = (k) => `"${clean(say(k))}"`;
const qs = (k) => clean(say(k));
const code = (x) => `<code>${esc(x)}</code>`;
const chips = (term, number, watch) => ({ term: metric(term, 'the idea'), number: metric(number, 'the number'), watch: metric(watch, 'what to watch') });
const [colo, turn, tail, refill1, refill4] = s.rows;
const pc = s.papers, sp = s.spans.list;
const row = (r) => [r.label, f1(r.wall), f1(r.gpuS), f2(r.meanLag)];

const steps = [
  {
    short: 'The loop', chapter: 'problem', title: 'The engine inside the training loop',
    body: [
      `<p>Lesson 8.19 trained a policy from groups of replies. This lesson asks where those replies come from, and how the new weights get back to where they are written. One turn of an RL run has four jobs. The policy writes <b>rollouts</b>, which are replies to prompts. A rule or a reward model scores them. The trainer updates the weights. The new weights go back to whoever writes the next rollouts.</p>`,
      `<p>Writing a rollout is <b>decode</b>: one token at a time, which is the job of an inference engine (lessons 5.11 and 5.18). Hugging Face TRL, a post-training library, puts it this way: ${qt('bottleneck')} The vLLM docs list the open-source RL libraries that take rollouts from vLLM, among them TRL, verl and OpenRLHF.</p>`,
      `<p>Our setup for the whole lesson is the course story: Qwen3-8B as the policy, served by vLLM on one H100, with the floor model of lesson 5.12. A <b>floor</b> is the fewest seconds a step can take at the GPU's peak speeds; real runs are slower. We never ran this on a GPU. The question: how do rollouts, weight sync and async training fit together, and what does each cost?</p>`,
    ],
    callout: { kind: 'insight', text: 'The engine writes the rollouts. The trainer learns from them. The weights travel back after every update.' },
    changes: [['+', 'an inference engine inside the loop'], ['+', 'a weight send after each update']], metrics: chips('rollout', `${s.N} per batch`, 'where time goes'),
    scene: () => textCard('One turn of an RL run', [
      'the engine writes rollouts',
      'a checker scores them (lesson 8.19)',
      'the trainer updates the weights',
      'the new weights go to the engine',
    ], 'rollouts, then weights'),
  },
  {
    short: 'Floors', chapter: 'concept', title: 'Where the time goes: our toy batch',
    body: [
      `<p>Our toy batch has ${s.N} rollouts: ${s.prompts} prompts and a group of ${s.group} replies for each (lesson 8.19). Every prompt is ${s.P} tokens. The reply lengths are made up and seeded, in five buckets from short to long; they are not measured on any model. In batch zero the replies run from ${s.lens0.min} to ${s.lens0.max} tokens, ${f1(s.lens0.mean)} on average.</p>`,
      `<p>Our arithmetic, all floors. <b>Generate:</b> every reply starts together, and each step the engine reads the weights (${gb(s.bytes)}) and the KV of the replies still writing (lesson 5.12). That takes ${secs(s.gen0.s, 2)}, or ${f1(s.tokPerS0)} tokens a second. <b>Train:</b> one pass over every token of the batch costs about ${s.six} matrix operations per parameter per token, a rule from lesson 3.9 (Kaplan et al.: ${qt('six')}). At the H100's dense peak that is ${secs(s.train0, 2)}. Formula: ${FORMULA.train}.</p>`,
      `<p>So generation takes ${f2(s.genOverTrain0)} times as long as training in this toy. Our reading: when replies are long, the engine, not the trainer, sets the pace. Two cautions. Real training does not reach peak FLOPS (lesson 3.10), so the real training time is longer than its floor. Real generation is slower than its floor too, so measure both. And we ignore the memory that full training needs, which one GPU would not hold (lesson 3.3).</p>`,
    ],
    callout: { kind: 'insight', text: 'In our toy, generating takes several times as long as training. Real runs differ; measure both on your own batch.' },
    changes: [['+', 'floor for generating a batch'], ['+', 'floor for training on it']], metrics: chips('floors', `${f1(s.gen0.s)} s vs ${f1(s.train0)} s`, 'generate over train'),
    scene: () => barsCard('Floor time, batch zero', [
      { label: 'generate', v: s.gen0.s, text: secs(s.gen0.s), color: COL.changed },
      { label: 'train', v: s.train0, text: secs(s.train0), color: COL.hit },
      { label: 'send weights', v: s.syncNv, text: secs(s.syncNv, 2), color: COL.mixed },
    ], 'generate is the long bar'),
  },
  {
    short: 'Long tail', chapter: 'concept', title: 'The long tail of replies',
    body: [
      `<p>Why is generating so slow here? Because the batch ends when the <b>longest</b> reply ends. In batch zero the longest reply has ${s.lens0.max} tokens and the mean is ${f1(s.lens0.mean)}. After the short replies finish, their slots sit empty while the long ones write on. Our arithmetic: ${EXPR.idle} of the reply slots are idle over the run. The engine runs ${s.gen0.steps} steps, and most of them have few replies left.</p>`,
      `<p>The engine need not wait. With continuous batching (lesson 5.11), a freed slot can take the next waiting prompt at once. If we let the engine keep ${s.N} replies in flight, the time is the reply tokens divided by the replies in flight, times one full-batch step (${FORMULA.refill}). One full-batch step is ${ms(s.refill0.step)} in our floor. That gives ${secs(s.refill0.s, 2)} for batch zero, against ${secs(s.gen0.s, 2)} when all start together.</p>`,
      `<p>The PipelineRL paper makes the same point about more GPUs: ${qt('moreGpus')} It also names the fix: ${qt('inFlight')}. Refilling like this means the next prompts start before the update that trains on this batch has landed (steps eight and nine).</p>`,
    ],
    callout: { kind: 'tip', text: 'Do not let a batch wait for its longest reply. Keep the slots full, and live with older rollouts.' },
    changes: [['~', 'refilling slots turns idle slots into tokens'], ['~', 'the next prompts start under older weights']], metrics: chips('long tail', `${pct(s.gen0.idle, 1)} idle`, `${secs(s.refill0.s)} refilled`),
    scene: () => barsCard('Generation floor, batch zero', [
      { label: 'in lockstep', v: s.gen0.s, text: secs(s.gen0.s), color: COL.changed },
      { label: 'refilled', v: s.refill0.s, text: secs(s.refill0.s), color: COL.hit },
    ], 'keep the slots full'),
  },
  {
    short: 'Two homes', chapter: 'concept', title: 'Where the engine lives',
    body: [
      `<p>The engine can share the trainer's GPUs or have its own. TRL has two modes. <b>Colocate</b>: ${qt('colocate')} The cost: ${qt('colocateCost')}. <b>Server</b>: ${qt('server')} In server mode the rule is strict: the trainer and the server ${qs('separateDevices')}.</p>`,
      `<p>TRL's config says: ${qt('cfgMode')} In code, colocate is ${code(CMD.colocate)} and server mode is ${code(CMD.server)}. The weights travel differently. NCCL is NVIDIA's library for fast GPU-to-GPU sends; CUDA IPC lets two processes on one GPU share memory directly. vLLM's weight-transfer docs list the transports. For the engine on separate GPUs: ${qt('ncclLink')}. For the engine on the same GPU: ${qt('ipcLink')}. The IPC page says why: ${qt('ipcNoCopy')}</p>`,
      `<p>In server mode, the TRL docs describe the split of work: ${qt('onlyGenerates')}. TRL's asynchronous trainer, which we come back to, goes further: ${qt('noColocate')}</p>`,
    ],
    callout: { kind: 'insight', text: 'Colocated: one set of GPUs, shared memory, no copy of weights. Separate: no memory fight, one copy over a link.' },
    changes: [['+', 'colocate: engine in the trainer process'], ['+', 'server: engine on its own GPUs']], metrics: chips('two homes', 'same GPU or not', 'memory, then link'),
    scene: () => tableCard('Where the engine lives (TRL, vLLM)', [['mode', 14, 'start'], ['GPUs', 190, 'start'], ['weights move by', 406, 'end']], [
      ['colocate', 'the trainer\'s', 'CUDA IPC'],
      ['server', 'its own', 'NCCL'],
    ], 'one GPU set or two'),
  },
  {
    short: 'Memory', chapter: 'concept', title: 'Sharing a GPU: the memory arithmetic',
    body: [
      `<p>Colocated, both the trainer and the engine hold the weights. Our arithmetic, weights only: two copies of Qwen3-8B in BF16 are ${gb(s.mem.two)}. This leaves out the trainer's gradients and optimizer state (lesson 3.3). The engine also needs room for KV (lesson 5.7).</p>`,
      `<p>TRL gives the colocated engine a share of the GPU's memory. The config says: ${qt('cfgUtil')} At that share the engine gets ${EXPR.engine}, which is ${gb(s.mem.engineBytes)}. Take off the weights (${gb(s.bytes)}) and ${gb(s.mem.kvRoom)} is left for KV: at ${fmtInt(s.perTok)} bytes a token, ${fmtInt(s.mem.kvTokens)} tokens. If all ${s.N} replies of batch zero run together, the most KV they need at one moment is ${fmtInt(s.mem.peakKv)} tokens. It just fits in this count. Our reading: the real room is smaller, because the engine also sets memory aside for activations and graphs, which we did not count. When KV runs out the engine preempts (lesson 5.13).</p>`,
      `<p>If memory is short, <b>sleep mode</b> helps. TRL: ${qt('sleepTrl')} The price: ${qt('sleepCost')} vLLM has two levels. ${qt('level1')} And for the weight update: ${qt('level2')} Switch it on with ${code(CMD.sleep)}.</p>`,
    ],
    callout: { kind: 'warn', text: 'Colocated memory is tight, and KV is what gives. Check the KV room against your longest batch.' },
    changes: [['~', 'the engine gets a share of the trainer GPU'], ['+', 'sleep mode frees the engine during training']], metrics: chips('colocate', `${gb(s.mem.kvRoom)} for KV`, `peak ${fmtInt(s.mem.peakKv)} tokens`),
    scene: () => tableCard('Colocated memory, our arithmetic', [['what', 14, 'start'], ['amount', 406, 'end']], [
      ['two copies of weights', gb(s.mem.two)],
      ['engine share of the GPU', gb(s.mem.engineBytes)],
      ['room left for KV', gb(s.mem.kvRoom)],
      ['that room in tokens', fmtInt(s.mem.kvTokens)],
      ['batch zero needs, peak', fmtInt(s.mem.peakKv)],
    ], 'KV room is the limit'),
  },
  {
    short: 'Weight sync', chapter: 'concept', title: 'Sending the new weights',
    body: [
      `<p>After each update the trainer must put its new weights into the engine. vLLM's weight-transfer system does this in rounds. ${qt('fourPhase')}: set up the channel once, then for each round start the update, send the weights, and finish. Cached KV from the old weights would still match new prompts by hash, so it has to be cleared: ${qt('hashes')}. TRL's code resets the engine's prefix cache after every sync (lesson 5.23).</p>`,
      `<p>What does the send cost? Our arithmetic, a floor, for the ${gb(s.bytes)} of Qwen3-8B weights. Formula: ${FORMULA.sync}. Inside one node, NVIDIA lists the H100's NVLink at ${s.nvTotal} GB/s per GPU (${qt('nvlink')}); we halve it to one direction. ${EXPR.sync}. Across nodes, one network card per GPU in a DGX H100 (${qt('card')}) gives: ${EXPR.net}.</p>`,
      `<p>Next to generation these are small: ${pct(s.syncOverGen, 2)} and ${pct(s.netOverGen, 1)} of the batch-zero floor. We have no measured sync time for any real run, and real sends are slower than a floor: the docs describe start and finish phases, chunked transfers and post-processing on top of the wire time. TRL's async trainer logs the real time and splits it in parts: ${qt('syncMetric')} Read those on your own run.</p>`,
    ],
    callout: { kind: 'tip', text: 'The wire time of a weight send is small by arithmetic. The pause before it may not be. Log the parts.' },
    changes: [['+', 'start, send, finish: one round per update'], ['~', 'the engine\'s prefix cache is reset after a send']], metrics: chips('weight send', `${secs(s.syncNv, 3)} on NVLink`, `${secs(s.syncNet, 2)} by network`),
    scene: () => barsCard('Sending Qwen3-8B, floor', [
      { label: 'NVLink', v: s.syncNv, text: secs(s.syncNv, 3), color: COL.hit },
      { label: 'network card', v: s.syncNet, text: secs(s.syncNet, 3), color: COL.mixed },
    ], 'small next to generating'),
  },
  {
    short: 'In turn', chapter: 'concept', title: 'The loop in turn: who waits',
    body: [
      `<p>The plain loop alternates: generate a batch, train on it, send the weights, repeat. The vLLM docs say what that does: ${qt('idle')} We simulate ${s.iters} turns of this loop with our floors, using seeded batches (the model is in the Python cell). The engine and the trainer are two lanes; the weights of each batch are the freshest ones, so the <b>lag</b> is zero (${FORMULA.lag}).</p>`,
      `<p>Colocated, one set of GPUs does both jobs in turn: ${secs(colo.wall)} of wall time, ${secs(colo.gpuS)} of GPU time, and the engine busy ${pct(colo.genShare, 0)} of the wall time. Two lanes in turn take ${secs(turn.wall)}, which is the colocated time plus the weight sends. But two lanes use ${secs(turn.gpuS)} of GPU time, and the trainer is busy only ${pct(turn.trainShare, 0)} of the wall time.</p>`,
      `<p>Our reading: giving the engine its own GPUs buys nothing while the loop runs in turn. Each lane waits for the other. It pays only if the lanes work at the same time, which is the next step. Floors, one seed, a toy.</p>`,
    ],
    callout: { kind: 'warn', text: 'Two lanes in turn cost twice the GPU time for the same wall time.' },
    changes: [['~', 'in turn: each lane waits for the other'], ['+', 'zero lag: every batch uses fresh weights']], metrics: chips('in turn', `${secs(turn.wall)} wall`, `${secs(turn.gpuS)} GPU time`),
    scene: () => tableCard(`${s.iters} turns of the loop, our toy`, [['loop', 14, 'start'], ['wall s', 230, 'end'], ['GPU s', 320, 'end'], ['lag', 406, 'end']], [row(colo), row(turn)], 'in turn: no overlap'),
  },
  {
    short: 'Async', chapter: 'concept', title: 'Overlap: async rollouts and the age of a sample',
    body: [
      `<p>The fix is to let the lanes run at once. The vLLM docs: ${qt('oneOff')} TRL's asynchronous trainer does it with a queue: ${qt('asyncTrl')} The price is age. ${qt('midFlight')} A rollout may come from weights a few updates old. Our <b>lag</b> counts how many updates old.</p>`,
      `<p>TRL limits the age. ${qt('holdBack')}, and ${qt('dropOld')}. The defaults in the config: ${qt('cfgStale')}, and ${qt('cfgSync')}, which is one weight send per training step. Our toy allows a batch to start once the weights from the update before last have landed, so the lag can be one. (TRL counts the limit in tokens, so this is a simplification.)</p>`,
      `<p>Our toy, ${s.iters} turns. Overlap alone: ${secs(tail.wall)} of wall time and ${secs(tail.gpuS)} of GPU time, the mean lag ${f3(tail.meanLag)}. That beat two lanes in turn (${secs(turn.wall)}) but not the colocated loop on GPU time (${secs(colo.gpuS)}), because the engine still waits for the longest reply. Add refilling (step three): ${secs(refill1.wall)} and ${secs(refill1.gpuS)} of GPU time, mean lag ${f3(refill1.meanLag)}. Allowing up to ${s.S4} updates old: ${secs(refill4.wall)}, ${secs(refill4.gpuS)}, mean lag ${f3(refill4.meanLag)}. Our reading: here the trainer keeps up, so a looser limit changed little. Floors, one seed.</p>`,
    ],
    callout: { kind: 'insight', text: 'Overlap needs full slots to pay. In our toy, the tail ate the gain until we refilled.' },
    changes: [['+', 'a queue between the engine and the trainer'], ['~', 'rollouts get older: lag above zero'], ['+', 'a limit on how old']], metrics: chips('async', `${secs(refill1.gpuS)} GPU time`, `lag ${f3(refill1.meanLag)}`),
    scene: () => tableCard(`${s.iters} turns of the loop, our toy`, [['loop', 14, 'start'], ['wall s', 250, 'end'], ['GPU s', 330, 'end'], ['lag', 406, 'end']], [row(colo), row(tail), row(refill1), row(refill4)], 'overlap plus full slots', 2),
  },
  {
    short: 'In flight', chapter: 'concept', title: 'Changing weights while replies are writing',
    body: [
      `<p>A long reply can last the whole time the trainer takes for one update. So the engine must take new weights <b>mid-flight</b>. vLLM gives the trainer ${code(CMD.pause)} and ${code(CMD.resume)} for this. The mode decides what happens to replies in flight. The docs say of <b>abort</b>: ${qs('abortMode')}. Of <b>wait</b>: ${qs('waitMode')}. With <b>keep</b>, the engine freezes them and carries on after the update: ${qt('keepMode')}</p>`,
      `<p>The mode changes the cost. In wait mode the pause lasts until the longest reply is done. Our arithmetic: that is up to ${secs(s.gen0.s)} for batch zero, against ${secs(s.syncNv, 3)} for the send itself. In keep mode only the send stops the engine. The cache needs care: ${qt('staleKv')} So the trainer chooses whether to clear it.</p>`,
      `<p>Each finished reply says which weights wrote which tokens: ${qt('versions')} Our toy, the longest reply of batch ${s.spans.batch} (${s.spans.longest} tokens), overlap only: ${sp.length} spans, tokens ${sp.map(([a, b]) => `${a} to ${b}`).join(' and ')}. The first part is from old weights, the rest from new ones. A trainer must score such a reply knowing that no single policy wrote it (step ten).</p>`,
    ],
    callout: { kind: 'tip', text: 'Use keep mode when you want the engine to stay busy. The tokens then carry two weight versions.' },
    changes: [['+', 'pause and resume around a weight send'], ['~', 'one reply can mix two weight versions']], metrics: chips('pause modes', `${sp.length} spans in a reply`, 'wait drains the engine'),
    scene: () => tableCard('What a pause does to replies in flight', [['mode', 14, 'start'], ['replies in flight', 406, 'end']], [
      ['abort', 'cut, partial results'],
      ['wait', 'finish first'],
      ['keep', 'frozen, then go on'],
    ], 'pause: three ways'),
  },
  {
    short: 'Old data', chapter: 'concept', title: 'What old and mismatched samples cost',
    body: [
      `<p>Old rollouts are a worse signal: the policy that wrote them is not the one being trained. The asynchronous RLHF paper (Noukhovitch et al.) frames it as ${qt('asyncRlhf')} They report that ${qs('asyncDpo')}. PipelineRL, which updates in flight, says the lag is known to hurt the usual algorithms: ${qt('lagHarm')} PPO, REINFORCE and GRPO.</p>`,
      `<p>Two published speed-ups, each in its own setup and neither measured by us. Asynchronous RLHF, ${SETUP.async1}: ${qt('asyncChat')}. And ${SETUP.async2}, about ${pc.asyncMathPct} percent faster in the abstract (the body gives ${pc.asyncMathBodyPct} percent for the same run; we do not know its hardware). PipelineRL, ${SETUP.pipe}: ${qt('pipeline')}. The PipelineRL abstract and introduction give different GPU counts, so we give none. Do not compare the two papers: different tasks, models and baselines.</p>`,
      `<p>There is a second gap, even with no lag. ${qt('mismatch')} TRL's answer in the async trainer: ${qt('oldPolicy')} An importance ratio is the new policy's probability of a token divided by the old policy's, which corrects for the gap. The server must return the log-probabilities of the distribution it sampled from (${code(CMD.lp)}), or the ratios are wrong. In vLLM, ${code(CMD.dev)} and ${code(CMD.wt)} switch on the weight endpoints.</p>`,
    ],
    callout: { kind: 'warn', text: 'Age and engine mismatch both bend the training signal. Use the sampler log-probabilities, and cap the age.' },
    changes: [['~', 'old samples are a worse signal'], ['+', 'importance ratio against the sampler'], ['+', 'a cap on the age']], metrics: chips('old data', `${pc.asyncChatPct} percent faster`, 'their setup, not ours'),
    scene: () => tableCard('Published speed-ups, as the abstracts say', [['paper', 14, 'start'], ['faster', 406, 'end']], [
      ['async RLHF, chat', `${pc.asyncChatPct} percent`],
      ['async RLHF, math', `${pc.asyncMathPct} percent`],
      ['PipelineRL', `${pc.pipelineX} times`],
    ], 'their runs, not ours'),
  },
  {
    short: 'Watch', chapter: 'result', title: 'What to watch in an RL infrastructure run',
    body: [
      `<p>Our reading, from the sources and the toy: the first question is which side is the bottleneck. TRL's async trainer gives you the test. ${qt('genBound')} And the other side: ${qt('trainBound')} Both near zero means balanced; both high means the staleness limit is too tight. If the engine is the limit, look at the slot fill: the tail of long replies is the usual cause.</p>`,
      `<p>Log, per step: how long training waited for rollouts; how long generation was held back; the weight sync time, split into pause, barrier and transfer; the mean age of the samples and the share dropped; the share of groups with no signal (lesson 8.19); and a held-out score, because a policy fed old and mismatched data can drift. Change one setting at a time: the staleness limit, the sync interval, the engine share.</p>`,
      `<p>What we could not show: a real run. The reply lengths are made up, every time is a floor by our model, the sync times are arithmetic and no real sync was measured, and the speed-ups are the papers' own. Next: test-time compute, where the same engine is used to think longer instead of to train (lesson 8.22).</p>`,
    ],
    callout: { kind: 'tip', text: 'Find the slow side first. Log wait and hold-back, the sync parts, the age and a held-out score.' },
    changes: [['+', 'six things to log']], metrics: chips('six logs', 'wait, hold-back, sync', 'held-out score'),
    scene: () => textCard('During an RL run, log', [
      'training wait for rollouts',
      'generation held back',
      'weight sync: pause, barrier, send',
      'age of the samples, share dropped',
      'share of groups with no signal',
      'a held-out score',
    ], 'find the slow side'),
  },
];

export const lesson = {
  id: 't8-rl-infrastructure', number: '8.21', track: 'Track 8: Post-training', section: 'Lessons',
  title: 'RL infrastructure',
  summary: 'How an inference engine sits inside an RL loop: rollouts as decode, where the engine lives, what a weight send costs, why async needs full slots, and what old samples cost. Our floors for Qwen3-8B on one H100, a seeded toy loop, and the vLLM and TRL docs.',
  minutes: 18, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '8.22 Test-time compute', nextHref: '#/8.22/1',
  metrics: [{ key: 'term', label: 'Term' }, { key: 'number', label: 'Number' }, { key: 'watch', label: 'Watch' }],
  legend: [],
  goals: [
    { text: 'Where the time goes in a rollout, and why the long tail hurts', step: 3 },
    { text: 'Where the engine can live, and the memory and weight-send cost of each', step: 6 },
    { text: 'How overlap changes the age of a rollout, and when it pays', step: 8 },
    { text: 'What to log to find the slow side', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t8-rl-infrastructure.py', import.meta.url), 'Draws a seeded batch of reply lengths, computes the floor for generating it (all together and with refilled slots), the floor for training on it and for sending the weights, then runs the loop in turn and with overlap. Change the seed, the prompt length or the allowed lag and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t8-rl-infrastructure/math.js'),
  },
};
