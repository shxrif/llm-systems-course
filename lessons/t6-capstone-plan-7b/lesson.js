// Lesson 6.17: Capstone, plan a 7B run. Every fact comes from ./math.js; no number is typed here
// (tests/check-t6-capstone-plan-7b.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, DEMO, GPU, N, MI, T, STEP_TOKENS, RATIO, MARGIN, MFUS, PLAN_MFU, CKPT_EVERY, LATE_DAYS, LINK_GBPS, LLAMA3,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, gb, gb2, pct, fmtMs, days, secs, f4, per1000,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), d = s.demo, b = s.base, [r0, r1, r2, r3] = s.rows, [m1, m2, m3] = s.ladder;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (a, bb, c) => ({ a: metric(a, 'the question'), b: metric(bb, 'the number'), c: metric(c, 'the answer') });
const m0 = (x) => pct(x, 0);
const T2 = [['item', 14, 'start'], ['value', 406, 'end']];
const T3 = (a, bb, c) => [[a, 14, 'start'], [bb, 230, 'end'], [c, 406, 'end']];
const T4 = (a, bb, c, e) => [[a, 14, 'start'], [bb, 190, 'end'], [c, 300, 'end'], [e, 406, 'end']];

const steps = [
  {
    short: 'The brief', chapter: 'problem', title: 'Eight GPUs, one 7B model, three questions',
    body: [
      `<p>You have one node of ${N} ${GPU.name} cards, ${GPU.gb} GB of memory each, and a model with seven billion parameters: Mistral-7B-v0.1. Its paper: "${say('mistral')}" From its saved index: ${EXPR.psi}. You want to train it from scratch.</p>`,
      `<p>Three questions decide whether the run works. Which sharding fits the model in memory? How long will it take? Which mistakes cost you a week? This lesson answers them in that order, using what Track 6 taught (lessons 6.2 to 6.7) and the maths of Track 3.</p>`,
      `<p>Every number is our arithmetic on public facts. Our picks (the token budget, the MFU, the memory margin, the link speed) are labelled as ours. No GPU was run for this lesson. Earlier lessons of this track used Qwen3-8B; here we use a true 7B model.</p>`,
    ],
    callout: { kind: 'insight', text: 'A plan is three numbers you can defend: bytes per GPU, days, and the cost of your likeliest mistake.' },
    changes: [['+', `${N} ${GPU.name} cards`], ['+', 'three questions to answer']], metrics: chips('7B on eight GPUs', `${fmtInt(s.psi)} params`, 'three answers'),
    scene: () => textCard('The brief', [`${N} cards, ${GPU.gb} GB each`, 'which sharding fits', 'how long it takes', 'which bugs cost a week'], 'three questions'),
  },
  {
    short: 'The job', chapter: 'concept', title: 'The job: how many tokens, in how many steps',
    body: [
      `<p>A <b>token</b> is the unit the model reads. The Chinchilla paper trained a model for its compute: "${say('chinRun')}" Its rule: "${say('chinEqual')}". Our arithmetic: that run is one point four trillion tokens for seventy billion parameters, which is ${RATIO} tokens per parameter.</p>`,
      `<p>We take the same ratio as our pick. ${EXPR.tokens} = ${fmtInt(s.tokens)} tokens. (Our reading: a run with more tokens per parameter would give a better small model but cost more days; the ratio is a place to start, not a law.)</p>`,
      `<p>An <b>optimizer step</b> is one update of the weights after one batch. We pick ${fmtInt(STEP_TOKENS)} tokens per step, the size lesson 3.10's toy log used. With sequences of ${fmtInt(T)} tokens that is ${EXPR.seqs} = ${fmtInt(s.seqs)} sequences per step, so ${fmtInt(s.perGpu)} per GPU. The run is ${fmtInt(s.steps)} steps.</p>`,
    ],
    callout: { kind: 'tip', text: 'Fix the token budget first. Everything else, memory aside, is a division by it.' },
    changes: [['+', `${fmtInt(s.tokens)} tokens`], ['+', `${fmtInt(s.steps)} steps`]], metrics: chips('how big is the job', `${fmtInt(s.steps)} steps`, `${RATIO} tokens per param`),
    scene: () => tableCard('The job', T2, [['tokens per parameter', String(RATIO)], ['tokens in all', fmtInt(s.tokens)], ['tokens per step', fmtInt(STEP_TOKENS)], ['steps', fmtInt(s.steps)]], 'the token budget', 1),
  },
  {
    short: 'Memory', chapter: 'concept', title: 'Memory: plain data parallel does not fit',
    body: [
      `<p>Lesson 3.3 counted the model states of mixed-precision Adam: two bytes for the weight, two for its gradient, and the optimizer states. The ZeRO paper: "${say('k12')}", twelve bytes. That is sixteen bytes per parameter, and plain data parallel keeps all of it on every GPU: ${gb(r0.states)} GB for Mistral-7B (our arithmetic). More than the ${GPU.gb} GB of the card.</p>`,
      `<p>Add the activations (lesson 3.4): ${gb(s.per.sel)} GB for one sequence of ${fmtInt(T)} tokens with selective recompute, using lesson 3.4's count at this model's width, depth and heads. That count is a lower bound: the source says "${say('ignore')}". So we allow only ${pct(MARGIN, 0)} of the card, ${gb(s.budget)} GB. That margin is our pick.</p>`,
      `<p>The three ZeRO stages (lesson 6.5) shard more and more of the states over the ${N} GPUs: stage one the optimizer states, stage two also the gradients, stage three also the weights. All three fit.</p>`,
    ],
    callout: { kind: 'warn', text: `Plain data parallel needs ${gb(r0.total)} GB per GPU. It cannot work, whatever the batch size.` },
    changes: [['-', `${gb(r0.total)} GB, plain`], ['+', `${gb(r1.total)} GB, stage one`]], metrics: chips('does it fit', `${gb(r0.total)} GB, plain`, `${gb(r1.total)} GB or less`),
    scene: () => tableCard(`GB per GPU, ${N} GPUs`, T4('plan', 'states', 'total', 'fits'), s.rows.map((r) => [r.stage === 0 ? 'plain' : `stage ${r.stage}`, gb(r.states), gb(r.total), r.fits ? 'yes' : 'no']), 'what fits', 0),
  },
  {
    short: 'Pick a stage', chapter: 'concept', title: 'Pick the stage and the micro-batch',
    body: [
      `<p>A <b>micro-batch</b> is the slice of sequences one GPU runs through forward and backward at once. Each GPU needs ${fmtInt(s.perGpu)} sequences per step, so it runs several micro-batches and adds up their gradients (<b>gradient accumulation</b>): ${FORMULA.accum}.</p>`,
      `<p>With the margin, stage one fits ${r1.maxMicro} sequence per micro-batch, stage two ${r2.maxMicro}, stage three ${r3.maxMicro} (our arithmetic). Stage three costs more traffic: "${say('s3comm')}" The FSDP authors: "${say('fullShard')}". Stage two moves the traffic of plain data parallel: the ZeRO paper says "${say('s2volume')}"</p>`,
      `<p>Our reading, following lesson 6.7's rule: take stage two. It costs no extra traffic, and it frees ${gb(r1.total - r2.total)} GB more than stage one. The plan: stage two, micro-batch of ${s.micro} sequences, ${fmtInt(s.accum)} micro-batches per step. In PyTorch FSDP that is ${raw(CMD.fsdp)}.</p>`,
    ],
    callout: { kind: 'tip', text: 'Take the smallest sharding that fits with room to spare. Stage three is for models that do not fit otherwise.' },
    changes: [['+', 'stage two'], ['+', `${fmtInt(s.accum)} micro-batches per step`]], metrics: chips('which sharding', 'stage two', `${s.micro} sequences each`),
    scene: () => tableCard('Most sequences per micro-batch', T3('plan', 'total GB', 'sequences'), [r1, r2, r3].map((r) => [`stage ${r.stage}`, gb(r.total), String(r.maxMicro)]), 'the pick', 1),
  },
  {
    short: 'FLOPs per token', chapter: 'concept', title: 'The work: FLOPs per token',
    body: [
      `<p>A <b>FLOP</b> is one multiply or add. PaLM's appendix counts the matrix maths of training: "${say('sixN')}" It adds the attention term: "${say('attn')}" In symbols, ${FORMULA.six}, with L layers, H heads, Q the head size and T the sequence length.</p>`,
      `<p>For Mistral-7B, N is the weights that do matrix multiplies, ${fmtInt(s.p.mm)} (our arithmetic from its config). The first term is ${fmtInt(s.f.six)} FLOPs per token. The attention term at ${fmtInt(T)} tokens adds ${fmtInt(s.f.attn)}, ${pct(s.f.share, 1)} of the total ${fmtInt(s.f.total)}.</p>`,
      `<p>One check: Mistral's attention looks back over a window of tokens, and the paper says "${say('window')}". Our sequence is as long as the window, so every token sees the whole sequence and the dense count is right. With longer sequences it would count too much.</p>`,
    ],
    callout: { kind: 'insight', text: 'Every token costs about the same number of FLOPs. The run is that count times the token budget.' },
    changes: [['+', `${fmtInt(s.f.total)} FLOPs per token`]], metrics: chips('work per token', `${pct(s.f.share, 1)} is attention`, `${fmtInt(s.f.total)} FLOPs`),
    scene: () => tableCard('FLOPs per token', T2, [['matrix maths', fmtInt(s.f.six)], ['attention', fmtInt(s.f.attn)], ['total', fmtInt(s.f.total)]], 'the work', 2),
  },
  {
    short: 'How long', chapter: 'concept', title: 'How long: days at three honest MFU values',
    body: [
      `<p>The MFU (model FLOPs utilization, lesson 3.10) is the share of the card's peak speed that goes into the model's own maths. The H100 SXM peak for BF16 is ${EXPR.peak}: the datasheet lists "${say('h100')}" and marks the star as "${say('h100Star')}", so we take half, the dense rate.</p>`,
      `<p>${FORMULA.time}. For ${fmtInt(s.tokens)} tokens: at ${m0(MFUS[0])} MFU ${days(m1.days)}, at ${m0(MFUS[1])} ${days(m2.days)}, at ${m0(MFUS[2])} ${days(m3.days)} (our arithmetic). The node makes ${fmtInt(m2.tokS)} tokens per second at ${m0(PLAN_MFU)}, a step takes ${secs(b.stepS)}, and the run uses ${fmtInt(b.gpuHours)} GPU-hours.</p>`,
      `<p>Why plan on the middle value? Llama 3 405B reported: "${say('l3Mfu')}". That was a very different run on up to ${fmtInt(LLAMA3.gpus)} GPUs, so it is a hint, not a promise. Our reading: show all three values and plan so the slowest still meets your deadline.</p>`,
    ],
    callout: { kind: 'warn', text: 'An MFU you have not measured is a guess. Measure it in the first hundred steps and redo this sum.' },
    changes: [['+', `${days(m2.days)} at ${m0(PLAN_MFU)}`], ['~', `${days(m3.days)} to ${days(m1.days)} across the ladder`]], metrics: chips('how long', `${days(m2.days)} at ${m0(PLAN_MFU)}`, `${fmtInt(b.gpuHours)} GPU-hours`),
    scene: () => tableCard('The run, three MFU values', T4('MFU', 'step', 'days', 'GPU-hours'), s.ladder.map((x) => [m0(x.m), secs(x.stepS), x.days.toFixed(1), fmtInt(x.gpuHours)]), 'days of training', 1),
  },
  {
    short: 'Traffic', chapter: 'concept', title: 'Traffic: on one node it is not the problem',
    body: [
      `<p>Stage two does two collectives per optimizer step on BF16 values (lesson 6.5): ${gb2(s.comm.each)} GB each per GPU. On our teaching link of ${LINK_GBPS} GB/s (a round number, not a hardware figure; lesson 4.1) that is ${fmtMs(s.comm.s, 0)}.</p>`,
      `<p>Against a step of ${secs(b.stepS)}, ${pct(s.comm.share, 1)} of the time, even if none of it hid behind compute (lesson 6.3 shows how it hides). So the sharding costs almost nothing in speed here, and the MFU assumption matters far more than the traffic.</p>`,
      `<p>That only holds if the sync happens once per step, not once per micro-batch. That is the first bug.</p>`,
    ],
    callout: { kind: 'insight', text: 'On one node, the plan is limited by compute. Traffic is the small term, as long as it happens once per step.' },
    changes: [['+', `${fmtMs(s.comm.s, 0)} of traffic per step`]], metrics: chips('is traffic a limit', `${pct(s.comm.share, 1)} of the step`, `${fmtMs(s.comm.s, 0)} per step`),
    scene: () => tableCard('One step, stage two', T2, [['compute', secs(b.stepS)], ['traffic, no hiding', fmtMs(s.comm.s, 0)], ['share of the step', pct(s.comm.share, 1)]], 'traffic is small', 2),
  },
  {
    short: 'Bug: sync', chapter: 'concept', title: 'Bug one: syncing after every micro-batch',
    body: [
      `<p>With gradient accumulation you want to sync once per step. The DDP paper explains why the library cannot know that: "${say('noSyncWhy')}" So you tell it, with ${raw(CMD.noSync)} (lesson 6.4). And: "${say('noSyncWarn')}"</p>`,
      `<p>Forget it, and the ${fmtMs(s.comm.s, 0)} of traffic happens ${fmtInt(s.accum)} times per step instead of once. Our arithmetic: up to ${secs(s.sync.extra)} more on a ${secs(b.stepS)} step, ${pct(s.sync.slow, 0)} slower, ${days(s.sync.days)} more over the run if nothing hides. That is a ceiling; some of it overlaps with compute. Nothing fails, and the loss looks normal.</p>`,
      `<p>How you would notice: a tokens-per-second figure that is lower than your MFU sum predicted (lesson 3.10). Compare it at the first step.</p>`,
      `<p>One caution on memory (our reading): the FSDP docs say, for this stage two setting, that inside ${raw(CMD.noSync)} "${say('fsdpNoSync')}". So skipping the sync probably keeps more on each GPU than the memory table above counted. Leave room, and measure the memory in the first steps.</p>`,
    ],
    callout: { kind: 'warn', text: `This one bug can add ${days(s.sync.days)} to the plan, with no error message.` },
    changes: [['-', `${pct(s.sync.slow, 0)} slower per step`], ['-', `${days(s.sync.days)} longer run, at most`]], metrics: chips('sync every micro-batch', `+${secs(s.sync.extra)} per step`, `+${days(s.sync.days)}`),
    scene: () => barsCard('Days, plan and bug', [{ label: 'planned', v: b.days, color: COL.hit, text: days(b.days) }, { label: 'with the bug', v: s.sync.total, color: COL.changed, text: days(s.sync.total) }], 'a ceiling'),
  },
  {
    short: 'Bug: divide', chapter: 'concept', title: 'Bug two: forgetting to divide by the micro-batches',
    body: [
      `<p>When you add up the gradients of ${DEMO.k} micro-batches, the result is ${DEMO.k} times too large unless each loss was divided by ${DEMO.k}. The weights then step ${DEMO.k} times too far. The DDP paper notes that accumulation changes what the learning rate means: "${say('bigBatch')}"</p>`,
      `<p>Our toy has one weight and the data y = three times x plus a little seeded noise, in ${DEMO.steps} steps of ${DEMO.k} micro-batches of ${DEMO.m} points, learning rate ${DEMO.lr}. With the divide, the weight ends at ${f4(d.good)}, error ${f4(d.goodErr)}. Without it the weight ends at ${f4(d.bad)}, error ${f4(d.badErr)}, and ${d.badGrows ? 'it is still growing' : 'it has stopped growing'}. The Python cell below prints both.</p>`,
      `<p>In a real run the same slip may not blow up so loudly. It can run a lower or noisier loss for days. Our reading: the only reliable check is a comparison with a small run on one GPU, step by step, before the long run starts.</p>`,
    ],
    callout: { kind: 'tip', text: 'Test accumulation against one big batch on a tiny model. The two gradients must match.' },
    changes: [['-', `error ${f4(d.badErr)} without the divide`], ['+', `error ${f4(d.goodErr)} with it`]], metrics: chips('no divide', `${DEMO.k} times too far`, `error ${d.badErr.toFixed(1)}`),
    scene: () => tableCard('Toy, after the last step', T3('run', 'weight', 'error'), [['with the divide', f4(d.good), f4(d.goodErr)], ['no divide', f4(d.bad), f4(d.badErr)]], 'same data, different run', 1),
  },
  {
    short: 'Failures', chapter: 'concept', title: 'Failures, checkpoints and the bug found late',
    body: [
      `<p>A <b>checkpoint</b> is a saved copy of what you need to resume. Our reading: the weights and the optimizer states, fourteen bytes per parameter, since gradients are rebuilt every step. That is ${gb(s.ckpt.bytes)} GB. Saving every ${fmtInt(CKPT_EVERY)} steps (our pick) is every ${s.ckpt.hours.toFixed(1)} hours; a crash just before a save loses ${s.ckpt.gpuHours.toFixed(1)} GPU-hours. (Lesson 6.14 covers the rest.)</p>`,
      `<p>How often will hardware stop you? Llama 3 reported: "${say('l3Interrupts')}" and "${say('l3Unexpected')}" They also say: "${say('l3Restart')}". Our arithmetic: ${EXPR.rate} gives about ${per1000(s.fail.rate)} per thousand GPU-days. The paper says "up to" that many GPUs, so the true rate per GPU is at least this. On ${N} GPUs over ${days(b.days)}: about ${s.fail.expected.toFixed(2)} interruptions, so probably none. A big cluster is a different problem; this is our reading, not a measurement.</p>`,
      `<p>The costly one is the silent kind. The sampler needs ${raw(CMD.setEpoch)} called once per epoch (a full pass over the data). The PyTorch sampler docs say it "${say('samplerEpoch')}" A bug found ${LATE_DAYS} days late costs ${pct(s.late.share, 0)} of the run: ${fmtInt(s.late.steps)} steps, ${fmtInt(s.late.gpuHours)} GPU-hours. A hang is bounded. The PyTorch docs state the timeout: "${say('timeout')}" (lesson 6.15 finds the rank that hung).</p>`,
    ],
    callout: { kind: 'insight', text: 'On eight GPUs the hardware will likely behave. Your own mistakes are the main risk, so test before the long run.' },
    changes: [['+', `${gb(s.ckpt.bytes)} GB per checkpoint`], ['~', `${s.fail.expected.toFixed(2)} interruptions expected`]], metrics: chips('what stops the run', `${s.fail.expected.toFixed(2)} interruptions`, `${pct(s.late.share, 0)} lost to late bug`),
    scene: () => tableCard('Risks, our arithmetic', T3('risk', 'size', 'cost'), [['a checkpoint', `${gb(s.ckpt.bytes)} GB`, `${s.ckpt.gpuHours.toFixed(1)} GPU-h`], ['interruptions', s.fail.expected.toFixed(2), 'likely none'], ['bug found late', days(s.late.days), pct(s.late.share, 0)]], 'bugs, not hardware', 2),
  },
  {
    short: 'The plan', chapter: 'result', title: 'The plan on one page',
    body: [
      `<p><b>Sharding.</b> Plain data parallel needs ${gb(r0.total)} GB per GPU and fails. Stage two needs ${gb(r2.total)} GB with ${s.micro} sequences per micro-batch, moves the traffic of plain data parallel, and leaves room. Stage three is not needed.</p>`,
      `<p><b>Time.</b> ${fmtInt(s.tokens)} tokens, ${fmtInt(s.steps)} steps of ${fmtInt(STEP_TOKENS)} tokens: ${days(m2.days)} at ${m0(PLAN_MFU)} MFU, between ${days(m3.days)} and ${days(m1.days)} across the ladder, ${fmtInt(b.gpuHours)} GPU-hours.</p>`,
      `<p><b>Before day one.</b> Check that the sync happens once per step, that the gradients are divided, that the sampler changes its order each epoch, and that a restart from a checkpoint gives the same loss. Check the real tokens per second against ${fmtInt(m2.tokS)}. All of these numbers come from our model and our picks: only a short real run can confirm them.</p>`,
      `<p>Next: Track 7, scaling laws and research method, starting with predicting a run before you pay for it (lesson 7.1).</p>`,
    ],
    callout: { kind: 'tip', text: 'Plan on paper, then run a hundred steps and compare every number in this plan with what you measure.' },
    changes: [['+', `stage two, ${days(m2.days)}`], ['+', 'four checks before day one']], metrics: chips('your plan', 'stage two', `${days(m2.days)} at ${m0(PLAN_MFU)}`),
    scene: () => textCard('The plan', [`stage two, ${s.micro} sequences each`, `${fmtInt(s.steps)} steps, ${days(m2.days)}`, 'sync once, divide, shuffle', 'test a restart'], 'plan, then measure'),
  },
];

export const lesson = {
  id: 't6-capstone-plan-7b', number: '6.17', track: 'Track 6: Distributed training', section: 'Lessons',
  title: 'Capstone: plan a 7B run',
  summary: `Which sharding fits Mistral-7B on eight H100 cards, how long the run takes, and which bugs waste a week.`,
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '7.1 Predict before you pay', nextHref: '#/7.1/1',
  metrics: [{ key: 'a', label: 'Question' }, { key: 'b', label: 'Number' }, { key: 'c', label: 'Answer' }],
  legend: [],
  goals: [
    { text: 'Choose the sharding that fits', step: 4 },
    { text: 'Estimate the days at three MFU values', step: 6 },
    { text: 'Name the bugs that cost a week', step: 8 },
    { text: 'Price a failure and a late bug', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t6-capstone-plan-7b.py', import.meta.url), 'The memory per stage, the days at three MFU values, the cost of two bugs and the accumulation toy for Mistral-7B. Change the token ratio or the MFU and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t6-capstone-plan-7b/math.js'),
  },
};
