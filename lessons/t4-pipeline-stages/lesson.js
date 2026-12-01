// Lesson 4.7: Pipeline stages. Every fact comes from ./math.js; no number is typed here
// (tests/check-t4-pipeline-stages.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, K, KS, MS, TOKENS, LINK_GBPS, CFG, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, fmtGB, fmtMB, fmtMs, list, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const odd = s.splits[2], eight = s.splits[3];
const one = s.tl[0], four = s.tl.find((t) => t.m === K), last = s.tl[s.tl.length - 1];
const rowText = (r) => r.join(' ');

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'One model, several GPUs, cut by layers',
    body: [
      `<p>A model can be too big for one GPU. <b>Pipeline parallelism</b> is one answer: cut the model by layers and give each GPU a run of them. GPipe's authors say their library allows "${say('beyond')}".</p>`,
      `<p>Our example is Qwen3-8B (${raw(say('layers'))} in its config), cut over ${K} GPUs. It is small for this job; the same ${s.L} layers show every rule. (Lesson 4.2 sums gradients with a ring; here no sum is needed, only a hand-over.)</p>`,
      `<p>The lesson's question: how do you cut the layers into stages, and what travels between them?</p>`,
    ],
    callout: { kind: 'insight', text: 'Pipeline parallelism cuts the model along its depth: each GPU owns some layers, not part of every layer.' },
    changes: [['+', `${s.L} layers on ${K} GPUs`]], metrics: chips('along the depth', 'a hand-over per cut', 'a model that fits'),
    scene: () => textCard('The job', [
      `Qwen3-8B: ${s.L} layers`,
      `${K} GPUs in a row`,
      'each owns a run of layers',
      'what moves between them?',
    ], 'cut by depth'),
  },
  {
    short: 'Stages', chapter: 'concept', title: 'A stage is a run of consecutive layers',
    body: [
      `<p>GPipe: "${say('cells')}" Our word for a cell is <b>stage</b>. Tokens enter the first stage, pass through every stage in order and leave the last.</p>`,
      `<p>If ${s.L} layers are cut evenly over ${K} stages, ${EXPR.even}. The table shows which layers each stage holds (numbered from zero).</p>`,
      `<p>Between two stages the paper adds a transfer: "${say('commInsert')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'Stage i holds layers a to b; its output is the next stage input.' },
    changes: [['+', `${K} stages of ${s.layersPer} layers`]], metrics: chips('each GPU', `${s.layersPer} layers`, 'a slice of depth'),
    scene: () => tableCard('Qwen3-8B on four stages', [['stage', 14, 'start'], ['layers', 200, 'start'], ['count', 406, 'end']],
      s.parts.map((r, i) => [`stage ${i}`, `${r.start} to ${r.end}`, String(r.n)]), 'consecutive runs', 0),
  },
  {
    short: 'The ends', chapter: 'concept', title: 'The first and last stage carry more than layers',
    body: [
      `<p>A model is not only layers. Qwen3-8B also has an <b>embedding table</b> (it turns a token id into a vector of ${raw(say('hidden'))} numbers) and an <b>output matrix</b> (it turns the last vector into a score for every word; <code>lm_head</code>). Its config has ${raw(say('untied'))}, so these are two separate tables of ${fmtInt(s.p.embed)} numbers each.</p>`,
      `<p>Our arithmetic from the config: one layer has ${fmtInt(s.p.layer)} numbers; ${s.L} layers, the two tables and the final norm add up to ${fmtInt(s.p.total)} numbers. At two bytes each (${raw(say('dtype'))}) that is ${fmtInt(s.weightBytes)} bytes, exactly the ${raw(say('total'))} in the safetensors index.</p>`,
      `<p>In vLLM the embedding lives on the first stage and the output matrix on the last. With ${EXPR.even}, the first and last stage hold ${fmtGB(s.stageBytes[0])}, the middle ones ${fmtGB(s.stageBytes[1])} (our arithmetic): a spread of ${s.stageSpread.toFixed(2)} times.</p>`,
    ],
    callout: { kind: 'warn', text: 'Equal layers is not equal memory: the ends also hold the embedding and the output matrix.' },
    changes: [['~', `${fmtGB(s.stageBytes[0])} at the ends`], ['~', `${fmtGB(s.stageBytes[1])} in the middle`]], metrics: chips('first and last stage', `${s.embedLayers.toFixed(1)} layers extra`, 'uneven memory'),
    scene: () => tableCard('Weights per stage (BF16)', [['stage', 14, 'start'], ['layers', 200, 'start'], ['weights', 406, 'end']],
      s.parts.map((r, i) => [`stage ${i}`, `${r.n} layers${s.roles[i]}`, fmtGB(s.stageBytes[i])]), 'the ends are heavier', 0),
  },
  {
    short: 'Uneven', chapter: 'concept', title: 'When the layers do not divide evenly',
    body: [
      `<p>${s.L} layers over ${KS[2]} stages leaves one layer over. vLLM's function says: "${say('evenly')}" and "${say('remaining')}" A second comment, for the case where only a few layers are left over (at most the stages minus two), explains the ends: "${say('firstLast')}", so those spare layers go to the middle stages. With more left over, the first stage can get one too.</p>`,
      `<p>We ported the function and ran it (our arithmetic): ${KS[2]} stages give ${list(odd.parts)}; ${KS[3]} stages give ${list(eight.parts)}. The log line says the split can be replaced by hand with the ${raw(say('override'))}.</p>`,
      `<p>The docs add a use for this: when the GPU count does not divide the model, pipeline stages are the answer, and the docs say they "${say('uneven')}".</p>`,
    ],
    callout: { kind: 'tip', text: 'The spare layers go to the middle stages; the first and last already hold the embedding and the output matrix.' },
    changes: [['~', `${KS[2]} stages: ${list(odd.parts)}`]], metrics: chips('at start-up', 'one stage gets more', 'a log line'),
    scene: () => tableCard(`vLLM split of ${s.L} layers`, [['stages', 14, 'start'], ['layers per stage', 130, 'start'], ['biggest', 406, 'end']],
      s.splits.map((x) => [String(x.k), x.parts.join(' '), String(x.max)]), 'spare layers to the middle', 2),
  },
  {
    short: 'Pace', chapter: 'concept', title: 'The slowest stage sets the pace',
    body: [
      `<p>Stages work one after another on a token, and in steady flow every stage works on a different batch at once. Then each batch leaves at the speed of the slowest stage. ${FORMULA.pace}. GPipe says why balance matters: "${say('balance')}" and admits: "${say('imbalance')}"</p>`,
      `<p>Our model: every layer costs the same, the embedding and output cost nothing. With ${KS[2]} stages the biggest has ${odd.max} layers but an even share is ${odd.ideal.toFixed(1)}, so at best ${pct(odd.eff)} of the time is useful. With ${KS[3]} stages: ${eight.max} against ${eight.ideal.toFixed(1)}, ${pct(eight.eff)}.</p>`,
      `<p>Real stages differ more than this model says: the first and last carry extra work. Time each stage on your hardware; we ran nothing.</p>`,
    ],
    callout: { kind: 'warn', text: 'One heavy stage slows every other GPU, which waits for it.' },
    changes: [['-', `${pct(odd.eff)} at best with ${KS[2]} stages`]], metrics: chips('every stage', 'waits for the slowest', `${pct(odd.eff)} at best`),
    scene: () => barsCard(`Layers: even share against slowest (${KS[2]} stages)`, [
      { label: 'even share', v: odd.ideal, text: odd.ideal.toFixed(1), color: COL.hit },
      { label: 'slowest', v: odd.max, text: String(odd.max), color: COL.changed },
    ], 'the biggest stage sets the pace'),
  },
  {
    short: 'What moves', chapter: 'concept', title: 'What travels between stages',
    body: [
      `<p>Only the activations cross a cut: the vector each token has after the last layer of one stage. GPipe: "${say('boundary')}" No weights move.</p>`,
      `<p>In vLLM a stage that is not the last returns a bundle of two tensors. The code names them like this: ${raw(say('hsRes'))} Our reading: the first is the vector after the newest layer, and the second keeps the running sum (the residual) apart from it. The next stage needs both.</p>`,
      `<p>Each tensor holds one vector of ${CFG.hidden} numbers per token, two bytes each. ${FORMULA.bytes}: ${EXPR.token} (our arithmetic; we assume the residual is also BF16). A batch of ${fmtInt(TOKENS)} tokens (our round number) is ${fmtMB(s.batchBytes)}, ${fmtMs(s.tSend)} at ${LINK_GBPS} GB/s, our round number from lesson 4.2, not a hardware figure; a real send also has a start-up cost.</p>`,
    ],
    callout: { kind: 'insight', text: 'Between stages go activations only: a small, fixed number of bytes per token.' },
    changes: [['+', `${fmtInt(s.perToken)} bytes per token`]], metrics: chips('each cut', `${fmtMB(s.batchBytes)} a batch`, 'hidden state + residual'),
    scene: () => textCard('What crosses a cut', [
      'the hidden state of each token',
      'the residual of each token',
      `${EXPR.token}`,
      'no weights, no KV cache',
    ], 'activations only'),
  },
  {
    short: 'Send', chapter: 'concept', title: 'A hand-over, not a collective',
    body: [
      `<p>Lesson 4.2 sums with every GPU talking to its neighbours. A pipeline is simpler: each stage sends to the next one. vLLM's worker does this with a non-blocking send; its comment: "${say('sendNb')}" and every stage but the first receives before it computes.</p>`,
      `<p>Count the hand-overs per batch: ${K} stages have ${s.sends} cuts, so ${s.sends} sends. Tensor parallelism, which splits every layer, needs more: Megatron-LM's authors do all the matrix products of a simple transformer layer "${say('tpTwo')}", so ${s.L} layers need ${s.tpReduces} all-reduces in one forward pass (our arithmetic; lesson 4.6 shows why).</p>`,
      `<p>That is why the vLLM docs point at pipeline stages for GPUs without a fast link: "${say('noNvlink')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'Few, small, point-to-point sends: pipeline stages suit slow links better than tensor parallelism does.' },
    changes: [['+', `${s.sends} sends per batch`], ['-', `tensor parallel: ${s.tpReduces} all-reduces`]], metrics: chips('each cut', `${s.sends} sends a batch`, 'fits slow links'),
    scene: () => barsCard('Hand-overs in one forward pass', [
      { label: 'stage sends', v: s.sends, text: String(s.sends), color: COL.hit },
      { label: 'TP reduces', v: s.tpReduces, text: String(s.tpReduces), color: COL.changed },
    ], 'few cuts, few sends'),
  },
  {
    short: 'Bubble', chapter: 'concept', title: 'One batch keeps one GPU busy',
    body: [
      `<p>The price. A batch must pass the first stage, then the second, and so on. With one batch only one stage works at a time. GPipe: "${say('mOne')}" This idle time is the <b>bubble</b>: "${say('bubble')}"</p>`,
      `<p>Our timetable (forward passes only, one time slot per stage per batch): ${K} stages, one batch, ${one.slots} slots, ${one.busy} of ${K * one.slots} slot-cells busy. Idle share ${pct(one.idleFrac)}, the same as ${FORMULA.bubble} with one micro-batch, meaning the whole batch unsplit (our arithmetic). The next step splits it.</p>`,
      `<p>Our reading: a single request still sees every stage in turn, so its own time does not drop with more stages. Pipeline stages buy capacity, not speed per request.</p>`,
    ],
    callout: { kind: 'warn', text: 'With one batch in flight, all stages but one are idle at any moment.' },
    changes: [['-', `${pct(one.idleFrac)} idle`]], metrics: chips('all stages but one', `${pct(one.idleFrac)} idle`, 'a bubble'),
    scene: () => tableCard('One batch, four stages', [['stage', 14, 'start'], ['time slots', 406, 'end']],
      one.rows.map((r, i) => [`stage ${i}`, rowText(r)]), `${pct(one.idleFrac)} idle`, 0),
  },
  {
    short: 'Micro-batches', chapter: 'concept', title: 'Split the batch to fill the gaps',
    body: [
      `<p>GPipe's fix: "${say('microsplit')}" (M is their number of micro-batches, K their number of stages.) While the second stage works on the first micro-batch, the first stage starts the next one.</p>`,
      `<p>The timetable for ${four.m} micro-batches on ${K} stages needs ${four.slots} slots (${FORMULA.slots}). Each stage does ${four.m} jobs, so ${four.busy} of ${K * four.slots} cells are busy and ${four.idle} idle: ${pct(four.idleFrac)}. The idle cells are always the same ${four.idle}, the corners at the start and end; more micro-batches only make the total bigger, so their share falls.</p>`,
      `<p>Our code counts the idle cells in the timetable and agrees with ${FORMULA.bubble}.</p>`,
    ],
    callout: { kind: 'insight', text: 'The idle corners stay the same size; more micro-batches add busy work around them.' },
    changes: [['+', `${four.m} micro-batches`], ['-', `${pct(one.idleFrac)} → ${pct(four.idleFrac)} idle`]], metrics: chips('start and end corners', `${four.idle} idle cells`, `${pct(four.idleFrac)} idle`),
    scene: () => tableCard('Four micro-batches, four stages', [['stage', 14, 'start'], ['time slots', 406, 'end']],
      four.rows.map((r, i) => [`stage ${i}`, rowText(r)]), `${pct(four.idleFrac)} idle`, 0),
  },
  {
    short: 'How many', chapter: 'concept', title: 'How many batches to keep in flight',
    body: [
      `<p>The idle share for ${K} stages as the number of micro-batches grows: ${s.tl.map((t) => `${t.m}: ${pct(t.idleFrac)}`).join('; ')} (our arithmetic). In GPipe's training experiments (AmoebaNet-D and a Transformer, with re-computation in the backward pass) the bubble was almost negligible once the micro-batches were at least four times the stages, here ${s.fillM}; ours is ${pct(last.idleFrac)} at ${last.m}, so "negligible" is their word for their setup.</p>`,
      `<p>An inference engine has a limit of its own. vLLM's config says: "${say('fill')}" The code behind that comment returns the stage count as the number of concurrent batches (one more with async scheduling). Our reading: with ${K} stages that is ${K} batches in flight, enough to start filling the pipeline but short of the many micro-batches that shrink the idle share most.</p>`,
      `<p>Training adds a backward pass and schedules for it; GPipe covers that case. This lesson is about the forward pass only.</p>`,
    ],
    callout: { kind: 'tip', text: 'More batches in flight, less idle time; memory per batch is the limit.' },
    changes: [['-', `${pct(one.idleFrac)} → ${pct(last.idleFrac)} idle`]], metrics: chips('the pipeline', `${last.m} batches in flight`, `${pct(last.idleFrac)} idle`),
    scene: () => barsCard('Idle share, four stages', s.tl.map((t, i) => ({ label: `${t.m} batches`, v: t.idleFrac, text: pct(t.idleFrac), color: [COL.changed, COL.changed, COL.mixed, COL.hit, COL.hit][i] })), 'more batches, less idle'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What to remember',
    body: [
      `<p>A pipeline stage is a run of consecutive layers on one GPU. vLLM splits evenly, hands spare layers to the middle stages, and the ends also hold the embedding and the output matrix. The slowest stage sets the pace.</p>`,
      `<p>Between stages go the hidden state and the residual: ${EXPR.token} per token for Qwen3-8B (our arithmetic). Few small sends, so slow links are enough. The price is the bubble, ${FORMULA.bubble}, which falls as more batches are in flight.</p>`,
      `<p>Nothing here was run on a GPU. The next lesson splits a different part of a model, the experts of a mixture-of-experts layer (lesson 4.8).</p>`,
    ],
    callout: { kind: 'tip', text: 'Cut by layers, balance the stages, send activations, keep several batches in flight.' },
    changes: [['+', 'activations only between stages']], metrics: chips('each stage', 'a run of layers', 'less to hold'),
    scene: () => textCard('Pipeline stages', [
      'a stage is a run of layers',
      'the slowest stage sets the pace',
      'only activations cross a cut',
      'keep several batches in flight',
    ], 'cut, balance, hand over'),
  },
];

export const lesson = {
  id: 't4-pipeline-stages', number: '4.7', track: 'Track 4: Many GPUs', section: 'Lessons',
  title: 'Pipeline stages',
  summary: 'How to cut a model into stages of consecutive layers, what each GPU holds, what travels between stages and how much time a pipeline wastes, with Qwen3-8B cut by the vLLM rule as the example.',
  minutes: 12, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '4.8 Expert parallel', nextHref: '#/4.8/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What a stage is and how layers are split', step: 4 },
    { text: 'What travels between stages', step: 6 },
    { text: 'Why a pipeline has idle time', step: 8 },
    { text: 'How micro-batches fill it', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t4-pipeline-stages.py', import.meta.url), 'The weights counted from the config, the layer split for several stage counts, the bytes per boundary and the idle share of a pipeline. Change the stage count, the batch size or the micro-batches and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t4-pipeline-stages/math.js'),
  },
};
