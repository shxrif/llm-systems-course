// Lesson 3.10: MFU. Every fact comes from ./math.js; no number is typed here
// (tests/check-t3-mfu.mjs fails if one is).
import {
  story, quiz, say, ASSUME, DIMS, PUB, LOG, TRAIN, FWD, BWD, SMOL, CHAT, FORMULA, EXPR, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, pct, times, f1, gbn,
} from './math.js';
import { H100 as DS } from '../t3-reading-gpu-datasheet/math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (count, peak, mfu) => ({ count: metric(count, 'counted'), peak: metric(peak, 'divided by'), mfu: metric(mfu, 'MFU') });
const NAME = ['item', 14, 'start'], VAL = ['value', 406, 'end'];
const care = s.rules[0].mfu, b = s.mbu;

const steps = [
  {
    short: 'The number', chapter: 'problem', title: 'The run says forty percent. Of what?',
    body: [
      `<p>Training reports end with one number: <b>MFU</b>, model FLOPs utilization. It is the share of the GPU's peak maths speed that went into useful training work. (A <b>FLOP</b> is one add or multiply on a number; peak speed is FLOP per second.) PaLM's paper lists it for four large runs, its own among them: "${say('palmTable3')}"</p>`,
      `<p>Llama 3's paper reports it too: "${say('l3Mfu')}" These figures are for different cards, formats and models, so they are not a league table. Worse, the same run can be given quite different MFU numbers by different ways of counting.</p>`,
      `<p>This lesson builds the count by hand for Qwen3-8B on H100 SXM cards (the example of lessons 3.1 to 3.5), replays two published numbers to check the method, and ends with five ways to get the count wrong. Nothing here was run on a GPU: it is arithmetic on published numbers, plus one toy log of our own.</p>`,
    ],
    callout: { kind: 'insight', text: 'An MFU number means nothing until you know what was counted and what it was divided by.' },
    changes: [['+', 'a number that needs its recipe']], metrics: chips('?', '?', `${pct(PUB.palm.paperAttn)} for PaLM`),
    scene: () => barsCard('MFU printed in PaLM\'s Table 3', PUB.table3.map(([label, v]) => ({ label, v, text: pct(v), color: label === 'PaLM' ? COL.hit : COL.own })), 'same word, many setups'),
  },
  {
    short: 'Definition', chapter: 'concept', title: 'MFU is a ratio of two speeds',
    body: [
      `<p>PaLM's appendix defines it: "${say('mfuDef')}" It also says what is left out: the maximum "${say('noRemat')}"</p>`,
      `<p>So you need four things: the tokens per second you measured, the FLOPs one token needs (counted from the model, not read off a profiler), the number of GPUs and the peak of one GPU. In symbols: ${raw(FORMULA.mfu)}.</p>`,
      `<p>The top is the useful work done each second. The bottom is the most the cards could do. Everything that is not matrix maths for the model (waiting for data, saving, talking to other GPUs, idle gaps) lowers the ratio.</p>`,
    ],
    callout: { kind: 'tip', text: 'Measure the speed, count the work, look up the peak: three separate steps, three places to go wrong.' },
    changes: [['+', 'MFU = useful FLOP/s ÷ peak FLOP/s']], metrics: chips('model FLOPs', 'peak of the cards', 'a share'),
    scene: () => textCard('MFU, four inputs', [
      'tokens per second you measured',
      'FLOPs one token needs, counted',
      'GPUs times the peak of one',
      'MFU = first times second over third',
    ], 'measure, count, divide'),
  },
  {
    short: 'The peak', chapter: 'concept', title: 'Divide by the dense peak',
    body: [
      `<p>The H100 page lists the BF16 Tensor Core row as: "${say('h100Bf16')}" and its footnote reads "${say('h100Star')}" (lesson 3.1). The first column is the H100 SXM. The star means the figure is for sparse work (the page's own footnote); an ordinary dense model gets half, ${raw(FORMULA.dense)}: ${EXPR.peak}.</p>`,
      `<p>The same rule on the A100 page: "${say('a100Bf16')}" PaLM's appendix uses the dense ${f1(s.a100)} TFLOP/s for the A100 in its Megatron-Turing example.</p>`,
      `<p>The peak is for one number format. A run in FP8 has a different peak, and the number you divide by must match the format the matrix maths really ran in (lesson 3.11). If you divide a BF16 run by the starred number you halve your MFU for no reason; the size of that slip is in step eleven.</p>`,
    ],
    callout: { kind: 'warn', text: 'Write the card, the format and "dense" next to the peak you used.' },
    changes: [['~', FORMULA.dense]], metrics: chips('—', `${f1(s.peak)} TFLOP/s`, 'dense BF16, H100 SXM'),
    scene: () => tableCard('BF16 peak, TFLOP/s', [['card', 14, 'start'], ['page', 250, 'end'], ['dense', 406, 'end']], [
      ['H100 SXM', `${fmtInt(DS.bf16s)}*`, f1(s.peak)],
      ['A100', `${fmtInt(s.a100Sparse)}*`, f1(s.a100)],
    ], 'divide by the dense one'),
  },
  {
    short: 'Count', chapter: 'concept', title: 'Count the work: six per parameter',
    body: [
      `<p>One token through one weight costs one multiply and one add, two FLOPs, on the way forward. Going back costs two matrix multiplies for each forward one. PaLM writes it as: "${say('sixN')}" and "${say('twoMatmuls')}" So one training token costs ${raw(FORMULA.six)} FLOPs, from ${FWD} forward plus ${BWD} backward per parameter (the derivation is lesson 3.9).</p>`,
      `<p>Which N? Qwen3-8B's index file holds ${fmtInt(s.p.all)} parameters. But the input table only looks rows up; it does no multiply. The output matrix does. Our reading of "matmul FLOPs": count the layers' matrices and the output matrix, ${fmtInt(s.p.mm)} parameters. Counting every parameter would add the lookup table and a small amount of norm weights.</p>`,
      `<p>For this N: ${raw(FORMULA.six)} = ${fmtInt(s.f.six)} FLOPs per token (our arithmetic from the Qwen3-8B config).</p>`,
    ],
    callout: { kind: 'warn', text: 'A table lookup is not a matrix multiply. Say which parameters you counted.' },
    changes: [['+', `${raw(FORMULA.six)} per token`]], metrics: chips(`${gbn(s.f.six)} FLOPs`, '—', 'per token (matrices)'),
    scene: () => tableCard('Qwen3-8B, which N', [NAME, VAL], [
      ['every parameter', gbn(s.p.all)],
      ['matrix multiplies', gbn(s.p.mm)],
      ['layers only', gbn(s.p.core)],
      [`${FORMULA.six} for the middle one`, gbn(s.f.six)],
    ], 'count the multipliers', 1),
  },
  {
    short: 'Attention', chapter: 'concept', title: 'Add the attention maths',
    body: [
      `<p>Attention multiplies queries by keys and scores by values. Those matrices have no weights, so ${raw(FORMULA.six)} does not see them. PaLM adds them: "${say('attn')}" which is ${raw(FORMULA.attn)} per token. L is the number of layers, H the heads, Q the head size, T the sequence length.</p>`,
      `<p>Qwen3-8B has ${DIMS.layers} layers, ${DIMS.heads} heads and head size ${DIMS.headDim}. At a training length of ${fmtInt(ASSUME.seqLen)} tokens (our choice for the example): ${EXPR.attn} = ${fmtInt(s.f.attn)} FLOPs per token, ${pct(s.f.attnOverSix)} on top of ${raw(FORMULA.six)}. The total is ${fmtInt(s.f.total)} FLOPs per token.</p>`,
      `<p>The term grows with T. For PaLM 540B at its own length the same formula adds only ${pct(s.r.palmAttnShare)} to ${raw(FORMULA.six)}, which is why its two MFU numbers are so close. For a small model with a long context it is not small.</p>`,
    ],
    callout: { kind: 'insight', text: 'Attention adds a few percent for a big model at short length and more as the sequence grows. Leave it out only if you say so.' },
    changes: [['+', `${raw(FORMULA.attn)} per token`]], metrics: chips(`${gbn(s.f.total)} FLOPs`, '—', `attention ${pct(s.f.attnShare)}`),
    scene: () => barsCard('FLOPs per token, Qwen3-8B', [
      { label: 'matrices', v: s.f.six, text: gbn(s.f.six), color: COL.own },
      { label: 'attention', v: s.f.attn, text: gbn(s.f.attn), color: COL.changed },
    ], 'plus the attention maths'),
  },
  {
    short: 'Replay', chapter: 'concept', title: 'Replay published numbers before you trust yours',
    body: [
      `<p>Check the method on runs whose inputs are printed. Megatron-Turing: "${say('mtnlg')}" The paper then states "${say('mtnlgMfu')}". Our arithmetic: ${EXPR.mtnlg} = ${pct(s.r.mtnlg, 2)}. The paper's input is rounded, so the last digit can differ.</p>`,
      `<p>PaLM: "${say('palmTput')}" and "${say('palmMfu')}". Ours: ${EXPR.palm} = ${pct(s.r.palmNo, 2)}. With the attention term (the paper: "${say('palmHead')}" and "${say('palmSeq')}") we get ${pct(s.r.palmAttn, 2)}, and the paper prints ${pct(PUB.palm.paperAttn)}.</p>`,
      `<p>Llama 3's Table 4 gives TFLOP/s per GPU next to the MFU. Dividing by the H100 dense peak gives ${s.r.llama.map((x) => `${pct(x.ours)}`).join(', ')} against the printed ${PUB.llama3.map((x) => pct(x.mfu, 0)).join(', ')}. Our reading: the table's figures are rounded, and the text we saved does not state the peak it used; the second row is the furthest off, by about half a point.</p>`,
    ],
    callout: { kind: 'tip', text: 'If you cannot reproduce a paper\'s MFU from its own inputs, you are not counting the same thing.' },
    changes: [['+', 'two replays and one table check']], metrics: chips(`${FORMULA.six} plus attention`, 'their dense peak', 'close to the paper'),
    scene: () => tableCard('Replays (our arithmetic)', [['run', 14, 'start'], ['ours', 280, 'end'], ['paper', 406, 'end']], [
      ['MT-NLG', pct(s.r.mtnlg, 2), pct(PUB.mtnlg.paperNoAttn)],
      ['PaLM, no attention', pct(s.r.palmNo, 2), pct(PUB.palm.paperNoAttn)],
      ['PaLM, with it', pct(s.r.palmAttn, 2), pct(PUB.palm.paperAttn)],
      ['Llama 3, first row', pct(s.r.llama[0].ours), pct(PUB.llama3[0].mfu, 0)],
    ], 'replay before you trust'),
  },
  {
    short: 'MFU or HFU', chapter: 'concept', title: 'Recompute is work, but not progress',
    body: [
      `<p>Activation recompute (lesson 3.4) throws activations away and recomputes them in the backward pass. The chip then does extra FLOPs. The Playbook defines hardware utilization: "${say('upHfu')}" and argues "${say('upReward')}"</p>`,
      `<p>PaLM made the same choice: "${say('hfuBad')}" For its largest run PaLM says: "${say('palmRemat')}" It reports ${pct(PUB.palm.paperAttn)} MFU against ${pct(PUB.palm.hfu)} hardware, a ratio of ${times(s.r.hfuOverMfu)}. Its Table 22 gives FLOPs per token of ${PUB.palm.tFlopsModel} without recompute and ${PUB.palm.tFlopsRemat} with it (trillion FLOPs; ratio ${times(s.r.rematRatio)}), because "${say('palmFrac')}".</p>`,
      `<p>Full recompute runs the whole forward pass again: ${EXPR.hw} = ${times(s.hardware)} the FLOPs in our arithmetic. The Playbook puts the cost of full recompute like this: "${say('upFullCost')}" A run that turns it on looks ${times(s.hardware)} better by hardware utilization and trains slower.</p>`,
    ],
    callout: { kind: 'warn', text: 'More recompute raises hardware utilization and lowers tokens per second. Report model FLOPs.' },
    changes: [['~', 'numerator = model FLOPs, no recompute']], metrics: chips('no recompute', '—', `hardware looks ${times(s.hardware)}`),
    scene: () => barsCard('PaLM 540B, one run', [
      { label: 'model (MFU)', v: PUB.palm.paperAttn, text: pct(PUB.palm.paperAttn), color: COL.hit },
      { label: 'hardware', v: PUB.palm.hfu, text: pct(PUB.palm.hfu), color: COL.changed },
    ], 'recompute is not progress'),
  },
  {
    short: 'Ladder', chapter: 'concept', title: 'What each point of MFU costs',
    body: [
      `<p>Turn the formula around: tokens per second per GPU = MFU × peak ÷ FLOPs per token. At full peak a Qwen3-8B token costs ${fmtInt(s.f.total)} FLOPs, so one H100 SXM could do ${fmtInt(s.top)} tokens per second. No run gets there.</p>`,
      `<p>For a budget of ${ASSUME.tokens / 1e12} trillion tokens (our assumption, not Qwen's own budget): ${raw(FORMULA.time)}. The table shows what each rung costs.</p>`,
      `<p>One caution. Lesson 3.3 put the Qwen3-8B training state at about ${f1(s.stateGB)} GB for the ${TRAIN.bytesPer}-byte recipe, more than one ${TRAIN.cardGB} GB card holds. A real run spreads over several GPUs, and the formula's GPU count and peak then multiply. The table is per GPU, for the same maths at the same MFU.</p>`,
      `<p>A second caution: do not plan a mixture-of-experts run (lesson 2.15) at a dense model's MFU. The Smol Training Playbook writes: "${say('smolRuns')}". SmolLM3 is its own dense model, so a dense run can land that low too. These are the playbook's figures: Llama 3's own paper gives a slightly wider range (step one), and DeepSeek-V3's own report gives no MFU to check the other figure against.</p>`,
    ],
    callout: { kind: 'tip', text: 'Plan with an MFU from a similar published run, then measure your own on a short pilot.' },
    changes: [['+', 'tokens per second and GPU-hours per rung']], metrics: chips(`${gbn(s.f.total)} FLOPs`, `${f1(s.peak)} TFLOP/s`, `${fmtInt(s.ladder[2].tokS)} tokens/s at ${pct(s.ladder[2].m, 0)}`),
    scene: () => tableCard('Qwen3-8B per H100 SXM (our arithmetic)', [['MFU', 14, 'start'], ['tokens/s', 230, 'end'], ['GPU-hours', 406, 'end']],
      s.ladder.map((x) => [pct(x.m, 0), fmtInt(x.tokS), fmtInt(x.hours)]), 'every point costs hours', 2),
  },
  {
    short: 'Raise it', chapter: 'concept', title: 'Where the rest of the peak goes, and what to try',
    body: [
      `<p>First the ceiling. The Smol Training Playbook timed plain matrix multiplies on an H100: "${say('smolKernel')}" A whole run also does slower work, so its MFU sits below that. Against that ceiling, a ${pct(care, 0)} run uses ${pct(s.ceil.usedLeast, 0)} to ${pct(s.ceil.usedMost, 0)} of what a kernel reached (our arithmetic).</p>`,
      `<p>Then look for five leaks (our list). <b>Too few tokens per GPU</b>: small kernels weigh more, so raise the micro-batch, the tokens one GPU takes at a time (lesson 3.5). <b>Split kernels</b>: one job done by several kernels, each reading memory again; use a fused one (lessons 3.6 and 3.7). <b>Too much recompute</b>: full where selective would fit (lesson 3.4). <b>Waiting for other GPUs</b>: summing gradients across GPUs while no maths runs (lesson 6.3). <b>Gaps</b>: the GPU is idle while Python, the data loader or a save runs (lessons 3.8 and 6.16).</p>`,
      `<p>Open one trace of a steady step, find the leak that costs the most milliseconds, fix it, and measure again. We give no expected gain per fix: we found no source that measures them one by one.</p>`,
    ],
    callout: { kind: 'tip', text: 'MFU still divides by the full peak. To see how much room is left, compare it with what a plain matrix multiply reaches.' },
    changes: [['+', 'a measured ceiling and five leaks']], metrics: chips('BF16 multiplies', `${f1(s.peak)} TFLOP/s`, `ceiling ${pct(SMOL.loPct, 0)} to ${pct(SMOL.hiPct, 0)}`),
    scene: () => tableCard('Five leaks (our list)', [['leak', 14, 'start'], ['first thing to try', 406, 'end']], [
      ['few tokens per GPU', 'bigger micro-batch'],
      ['split kernels', 'fused kernels'],
      ['too much recompute', 'recompute less'],
      ['waiting for GPUs', 'overlap with compute'],
      ['gaps', 'loader, saves, Python'],
    ], 'fix the biggest first'),
  },
  {
    short: 'The log', chapter: 'concept', title: 'Time it honestly',
    body: [
      `<p>Tokens per second comes from a log of step times, and the choice of steps matters. We made a toy log of our own, not from a real run: ${LOG.steps} steps on ${LOG.gpus} GPUs, built so the true speed is ${pct(ASSUME.careful, 0)} MFU. The first ${LOG.warm} steps are ${times(LOG.warmSlow, 1)} slower (start-up work), step times jitter, and every ${LOG.saveEvery} steps a save adds ${LOG.saveS} seconds. Random numbers are seeded, so the cell below prints the same log.</p>`,
      `<p>Three honest readings of that one log: all steps, wall-clock, ${pct(s.l.all)}; after the warm-up, ${pct(s.l.afterWarm)}; the median step, ${pct(s.l.median)}. They answer different questions. The first is what your GPU-hours bill pays for. The last is how fast a good step runs, the number to tune kernels against.</p>`,
      `<p>None is wrong. Reporting one without a name is. PaLM's appendix notes that "${say('palmNoDev')}". That note sits beside its compute-usage table. Our reading: a published figure likely leaves out lost time of this kind, so compare it with your steady-state figure, not your all-steps one.</p>`,
    ],
    callout: { kind: 'insight', text: 'Give the median step for tuning and the all-steps figure for budgets, and name which is which.' },
    changes: [['+', 'three windows over one log']], metrics: chips('steps in the window', '—', `${pct(s.l.all)} to ${pct(s.l.median)}`),
    scene: () => barsCard('One toy log, three windows', [
      { label: 'all steps', v: s.l.all, text: pct(s.l.all), color: COL.changed },
      { label: 'after warm-up', v: s.l.afterWarm, text: pct(s.l.afterWarm), color: COL.mixed },
      { label: 'median step', v: s.l.median, text: pct(s.l.median), color: COL.hit },
    ], 'name the window'),
  },
  {
    short: 'Five slips', chapter: 'concept', title: 'Five ways to fool yourself',
    body: [
      `<p>Take one fixed speed that is ${pct(care, 0)} MFU by the careful count (matrix parameters, attention in, dense peak, no recompute). Now change one rule at a time (our arithmetic):</p>`,
      `<p><b>Sparse peak.</b> Dividing by the starred number halves it: ${pct(s.rules[1].mfu)}. <b>Recompute counted.</b> Using hardware FLOPs with full recompute gives ${pct(s.rules[2].mfu)}, a better-looking number for a slower run. <b>All parameters.</b> Counting the lookup table raises the ${raw(FORMULA.six)} term by ${pct(s.embGap - 1)} and gives ${pct(s.rules[3].mfu)}. <b>No attention.</b> Leaving it out gives ${pct(s.rules[4].mfu)} here.</p>`,
      `<p>The fifth slip is the time window (step ten): ${pct(s.l.all)} to ${pct(s.l.median)} for one log. Each slip moves the number, and the first two move it by many points, a gap as large as the one between some published runs (our reading).</p>`,
    ],
    callout: { kind: 'warn', text: 'A difference of a few points between two reports may be a counting rule, not a better run.' },
    changes: [['+', 'five counting rules, one speed']], metrics: chips('rule by rule', 'dense peak', `${pct(s.rules[1].mfu, 0)} to ${pct(s.rules[2].mfu, 0)}`),
    scene: () => tableCard('One speed, five rules', [NAME, VAL], s.rules.map((x) => [x.name, pct(x.mfu)]), 'one speed, many answers', 0),
  },
  {
    short: 'MBU', chapter: 'concept', title: 'For serving a few chats, count bytes: MBU',
    body: [
      `<p>MFU suits work that is limited by maths. A server writing tokens for one chat is limited by reading memory (lesson 3.5), so its MFU is always tiny. Databricks defined the matching number, model bandwidth utilization: "${say('mbuDef')}" TPOT is the time per output token.</p>`,
      `<p>Take Qwen3-8B with one chat of ${CHAT.ctx} tokens (our arithmetic). Each new token reads ${b.weightsGB.toFixed(2)} GB of weights and ${b.cacheGB.toFixed(2)} GB of cache. Suppose you measure ${CHAT.ms} ms per token (made up). That is ${b.tbs.toFixed(2)} TB/s out of ${b.bwTBs}, an MBU of ${pct(b.now.mbu, 0)}: room for about ${times(b.room, 1)}. The MFU of the same run (forward pass only) is ${pct(b.now.mfu, 2)}, and only ${pct(b.best.mfu, 2)} at lesson 5.12's floor, the least time a step can take.</p>`,
      `<p>Databricks measured this with ${CHAT.dbTokens}-token prompts: "${say('mbuRead')}". With many chats, use MFU again: "${say('mbuWhen')}".</p>`,
    ],
    callout: { kind: 'insight', text: 'Use the number that matches the limit: MBU when memory is the limit, MFU when the maths is.' },
    changes: [['+', 'MBU = achieved ÷ peak memory bandwidth']], metrics: chips('bytes, not FLOPs', `${b.bwTBs} TB/s`, `${pct(b.now.mfu, 2)}; MBU ${pct(b.now.mbu, 0)}`),
    scene: () => tableCard('One chat on one H100 (our arithmetic)', [['time per token', 14, 'start'], ['MBU', 270, 'end'], ['MFU', 406, 'end']], [
      [`${CHAT.ms} ms (made up)`, pct(b.now.mbu, 0), pct(b.now.mfu, 2)],
      [`${b.floorMs.toFixed(2)} ms (floor)`, pct(b.best.mbu, 0), pct(b.best.mfu, 2)],
    ], 'match the limit'),
  },
  {
    short: 'The line', chapter: 'result', title: 'What to write next to the number',
    body: [
      `<p>A reader should be able to redo your MFU with a calculator. Write the recipe next to it: ${raw(FORMULA.mfu)}, with the tokens per second and which steps they come from, the matrix parameters N and the sequence length T, the card and format of the peak with "dense", and whether recompute was counted.</p>`,
      `<p>Then replay one published example with the same calculator, as we did for PaLM, before you compare anything. The test is simple: same inputs, same percentage, within rounding.</p>`,
      `<p>Next: FP8 and FP4 training, where the peak and the scales change (lesson 3.11).</p>`,
    ],
    callout: { kind: 'tip', text: 'No MFU without its recipe: tokens per second, FLOPs per token, peak, window.' },
    changes: [['+', 'a one-line recipe for every MFU you report']], metrics: chips('model FLOPs', 'dense, named', 'with its recipe'),
    scene: () => textCard('A report line for MFU', [
      'tokens per second, which steps',
      'FLOPs per token: N, T, attention',
      'peak: card, format, dense',
      'recompute: counted or not',
    ], 'say what you counted'),
  },
];

export const lesson = {
  id: 't3-mfu', number: '3.10', track: 'Track 3: One GPU', section: 'Lessons',
  title: 'MFU',
  summary: 'How much of a GPU\'s real peak a training run used, and how to count it honestly: which FLOPs, which peak, which steps. Worked for Qwen3-8B on H100 SXM and checked against PaLM and Llama 3.',
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '3.11 FP8 and FP4 training', nextHref: '#/3.11/1',
  metrics: [{ key: 'count', label: 'Counted' }, { key: 'peak', label: 'Divided by' }, { key: 'mfu', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What MFU divides by what', step: 2 },
    { text: 'Which FLOPs and which peak to use', step: 3 },
    { text: 'Replay a published MFU', step: 6 },
    { text: 'Time and report it honestly', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t3-mfu.py', import.meta.url), 'The FLOPs per Qwen3-8B token, the MFU ladder, the PaLM and Megatron-Turing replays, and the toy log timed three ways. Change the sequence length, the peak or the log\'s save time and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t3-mfu/math.js'),
  },
};
