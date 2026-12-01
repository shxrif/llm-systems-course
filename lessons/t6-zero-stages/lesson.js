// Lesson 6.5: ZeRO stages. Every fact comes from ./math.js; no number is typed here
// (tests/check-t6-zero-stages.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, DEMO, K, B, GPU, N, LINK_GBPS, SIZE, PAPER, SOURCES, CHECKED, WORK, DEEPER, STAGES,
  fmtInt, gb, gb2, times, pct, fmtMs,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const [r0, r1, r2, r3] = s.rows, [c0, , , c3] = s.comm, d = s.demo;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'what it shards'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const T2 = [['item', 14, 'start'], ['value', 406, 'end']];
const T3 = (a, b, c) => [[a, 14, 'start'], [b, 230, 'end'], [c, 406, 'end']];
const T4 = (a, b, c, e) => [[a, 14, 'start'], [b, 190, 'end'], [c, 300, 'end'], [e, 406, 'end']];
const bppText = (r) => `${r.bpp} bytes`;

const steps = [
  {
    short: 'The wall', chapter: 'problem', title: 'Eight GPUs, and the model states still do not fit',
    body: [
      `<p><b>Data parallel</b> (lesson 6.2) puts a full copy of the model on every GPU. Each GPU reads different data, and the GPUs average their gradients so all copies stay equal. The copies include the <b>model states</b>: the weights, their gradients and the optimizer's own numbers.</p>`,
      `<p>Take Qwen3-8B: ${fmtInt(s.psi)} parameters (the file size in its saved index, divided by ${B.bf16} bytes per BF16 number). Training it with Adam in mixed precision (lesson 3.3) needs ${bppText(r0)} per parameter for the states, so ${gb(r0.total)} GB on each GPU (our arithmetic). An H100 SXM has ${GPU.gb} GB; NVIDIA's page lists "${say('h100')}" for its two H100 versions.</p>`,
      `<p>Adding GPUs does not help: the same ${gb(r0.total)} GB sit on every one of the ${s.n}. <b>ZeRO</b> (Zero Redundancy Optimizer) removes that repetition in three steps. This lesson asks what each step shards and how many bytes per GPU it saves. Activations, which also need memory, come in the step on limits.</p>`,
    ],
    callout: { kind: 'insight', text: 'Data parallel copies the whole training state onto every GPU, so more GPUs add speed but no room.' },
    changes: [['+', `${gb(r0.total)} GB per GPU, plain`]], metrics: chips('nothing yet', `${gb(r0.total)} GB per GPU`, `${GPU.gb} GB available`),
    scene: () => barsCard('Qwen3-8B states per GPU (our arithmetic)', [
      { label: 'plain', v: r0.total, text: `${gb(r0.total)} GB`, color: COL.changed },
      { label: 'H100 SXM', v: s.card, text: `${gb(s.card)} GB`, color: COL.hit },
    ], 'does not fit'),
  },
  {
    short: 'The bytes', chapter: 'concept', title: 'Where the sixteen bytes go',
    body: [
      `<p>The paper counts the memory of one parameter in mixed precision with Adam. The weight and its gradient are ${B.bf16} bytes each (BF16 here; the paper says fp16). The optimizer's part is <b>K</b>, the extra bytes per parameter: "${say('k12')}" It holds "${say('opt')}", ${B.fp32} bytes each (our arithmetic: three numbers of ${B.fp32} bytes make K). In total: ${FORMULA.base}.</p>`,
      `<p>For Qwen3-8B (${EXPR.psi}) the table shows the split. The optimizer's ${K} bytes are ${pct(K / r0.bpp)} of the total.</p>`,
    ],
    callout: { kind: 'tip', text: `Rule: ${FORMULA.base}, with K standing for the optimizer's bytes per parameter.` },
    changes: [['+', `${bppText(r0)} per parameter`]], metrics: chips('nothing yet', `${K} of ${r0.bpp} bytes`, `${gb(r0.total)} GB`),
    scene: () => tableCard('Bytes per parameter, plain', T3('part', 'bytes', 'GB'), [
      ['weight', String(B.bf16), gb(r0.paramB)], ['gradient', String(B.bf16), gb(r0.gradB)], ['optimizer', String(K), gb(r0.optB)], ['total', String(r0.bpp), gb(r0.total)],
    ], 'sixteen bytes', 3),
  },
  {
    short: 'The idea', chapter: 'concept', title: 'Share the copies instead of repeating them',
    body: [
      `<p>Every GPU holds the same optimizer states and the same gradients, but each only needs a slice of them to do its part of the update. ZeRO splits ("shards") them: with <b>N</b> GPUs, each keeps one N-th of a piece and the rest is fetched when needed.</p>`,
      `<p>There are three stages, and they add up. The paper enables them one on top of the other, and the DeepSpeed config says so in code: "${say('dsStages')}"</p>`,
      `<p>Each stage shards one more piece. The first two move the same amount of data as plain data parallel. The third moves a little more. The next three steps take the pieces one at a time.</p>`,
    ],
    callout: { kind: 'insight', text: 'Stage one shards the optimizer states, stage two adds the gradients, stage three adds the weights.' },
    changes: [['+', 'three cumulative stages']], metrics: chips('three pieces', 'see the traffic step', `up to ${s.n} times less`),
    scene: () => textCard('ZeRO stages (cumulative)', STAGES.map((st) => `stage ${st.stage}: ${st.name}`), 'one piece at a time'),
  },
  {
    short: 'Stage one', chapter: 'concept', title: 'Stage one: shard the optimizer states',
    body: [
      `<p>The paper's words: "${say('groupOpt')}" one equal part per GPU. Each GPU updates only its own N-th of the weights. Afterwards, the updated slices must reach every GPU: "${say('s1gather')}"</p>`,
      `<p>Memory per parameter: ${FORMULA.s1}. For ${s.n} GPUs: ${EXPR.s1} = ${r1.bpp} bytes, ${gb(r1.total)} GB for Qwen3-8B (our arithmetic), ${times(r1.over)} less than plain. It fits in ${GPU.gb} GB with ${gb(r1.left)} GB to spare.</p>`,
      `<p>The paper's headline for this stage: "${say('s1')}" The ${times(s.limits[1], 0)} is the limit as N grows, because the weights and gradients (${B.bf16} + ${B.bf16} bytes) stay whole on every GPU.</p>`,
    ],
    callout: { kind: 'tip', text: `Stage one at ${s.n} GPUs: ${bppText(r1)} per parameter, ${gb(r1.saved)} GB saved per GPU.` },
    changes: [['-', `${gb(r0.total)} → ${gb(r1.total)} GB per GPU`]], metrics: chips('optimizer states', 'none extra', `${gb(r1.total)} GB per GPU`),
    scene: () => tableCard(`Stage one, ${s.n} GPUs`, T3('part', 'plain', 'sharded'), [
      ['weight', gb(r0.paramB), gb(r1.paramB)], ['gradient', gb(r0.gradB), gb(r1.gradB)], ['optimizer', gb(r0.optB), gb(r1.optB)], ['total GB', gb(r0.total), gb(r1.total)],
    ], `${gb(r1.saved)} GB saved`, 3),
  },
  {
    short: 'Stage two', chapter: 'concept', title: 'Stage two: shard the gradients too',
    body: [
      `<p>A GPU that updates only its own slice needs only that slice of the averaged gradients. So the gradients do not have to be averaged onto every GPU: "${say('rs')}" A <b>reduce-scatter</b> (lesson 4.3) sums each slice across the GPUs and leaves it on the one GPU that owns it. Gradient memory can be freed as soon as its slice is sent.</p>`,
      `<p>In practice the paper groups gradients into buckets: "${say('bucket')}" Memory per parameter: ${FORMULA.s2}. For ${s.n} GPUs: ${bppText(r2)}, ${gb(r2.total)} GB for Qwen3-8B (our arithmetic), ${times(r2.over)} less than plain.</p>`,
      `<p>The paper's headline: "${say('s2')}" The weights are still whole on every GPU, so the limit as N grows is ${times(s.limits[2], 0)}.</p>`,
    ],
    callout: { kind: 'tip', text: `Stage two at ${s.n} GPUs: ${bppText(r2)} per parameter, ${gb(r2.saved)} GB saved per GPU.` },
    changes: [['-', `${gb(r1.total)} → ${gb(r2.total)} GB per GPU`]], metrics: chips('+ gradients', 'none extra', `${gb(r2.total)} GB per GPU`),
    scene: () => tableCard(`Stage two, ${s.n} GPUs`, T3('part', 'stage one', 'stage two'), [
      ['weight', gb(r1.paramB), gb(r2.paramB)], ['gradient', gb(r1.gradB), gb(r2.gradB)], ['optimizer', gb(r1.optB), gb(r2.optB)], ['total GB', gb(r1.total), gb(r2.total)],
    ], `${gb(r2.saved)} GB saved`, 3),
  },
  {
    short: 'Stage three', chapter: 'concept', title: 'Stage three: shard the weights too',
    body: [
      `<p>Now no GPU holds a whole copy of the weights. Each part of the weights is owned by one GPU; before any other GPU can compute with that part, it must arrive: "${say('bcast')}" Afterwards they are dropped: "${say('discard')}"</p>`,
      `<p>Memory per parameter: ${FORMULA.s3}. For ${s.n} GPUs: ${bppText(r3)}, ${gb(r3.total)} GB for Qwen3-8B (our arithmetic), ${times(r3.over, 0)} less than plain. The paper: "${say('s3')}"</p>`,
      `<p>This is the stage that lets a model larger than one GPU train with data parallel alone. It also changes what moves, as the step on traffic shows.</p>`,
    ],
    callout: { kind: 'insight', text: 'Stage three keeps only an N-th of everything, so memory falls as you add GPUs.' },
    changes: [['-', `${gb(r2.total)} → ${gb(r3.total)} GB per GPU`]], metrics: chips('+ weights', 'weights move each pass', `${gb(r3.total)} GB per GPU`),
    scene: () => tableCard(`Stage three, ${s.n} GPUs`, T3('part', 'stage two', 'stage three'), [
      ['weight', gb(r2.paramB), gb(r3.paramB)], ['gradient', gb(r2.gradB), gb(r3.gradB)], ['optimizer', gb(r2.optB), gb(r3.optB)], ['total GB', gb(r2.total), gb(r3.total)],
    ], `${gb(r3.saved)} GB saved`, 3),
  },
  {
    short: 'All stages', chapter: 'concept', title: 'All four rows, and a check against the paper',
    body: [
      `<p>Per GPU, for Qwen3-8B on ${s.n} GPUs: ${s.rows.map((r) => `stage ${r.stage} ${gb(r.total)} GB`).join(', ')}. All but the plain row fit in ${GPU.gb} GB (our arithmetic), before activations.</p>`,
      `<p>Check of the formulas against the paper: its example figure and its table of memory per GPU use a ${s.paperB} billion parameter model, ${PAPER.n} GPUs and K equal to ${K}. The table row for ${PAPER.n} GPUs reads "${say('tableRow')}" (the three stages, in GB; plain is ${PAPER.rows[0]}). Our formulas on the same model give ${s.paperFmt.join(', ')}.</p>`,
      `<p>The paper says plain data parallel at this size needs ${PAPER.rows[0]} GB and that a stage reduces it by up to ${times(s.limits[1], 0)}, ${times(s.limits[2], 0)} and N times (its words are in the three steps above).</p>`,
    ],
    callout: { kind: 'tip', text: 'Bytes per GPU: sixteen, then four plus twelve over N, then two plus fourteen over N, then sixteen over N.' },
    changes: [['~', `${times(r1.over)}, ${times(r2.over)}, ${times(r3.over)} at ${s.n} GPUs`]], metrics: chips('all three pieces', 'see next step', `${gb(r3.total)} to ${gb(r0.total)} GB`),
    scene: () => barsCard(`GB per GPU, ${s.n} GPUs (our arithmetic)`, s.rows.map((r) => ({ label: r.short, v: r.total, text: gb(r.total), color: r.fits ? COL.hit : COL.changed })), 'what each stage saves'),
  },
  {
    short: 'Traffic', chapter: 'concept', title: 'What the stages cost in traffic',
    body: [
      `<p>The paper counts data moved in units of the parameter count Ψ. Plain data parallel moves ${c0.colls} × Ψ: a gradient all-reduce, which is a reduce-scatter followed by an all-gather (lesson 4.3). Stages one and two move the same, in the paper's words "${say('s2volume')}" Each GPU reduce-scatters the gradients, updates its slice, and all-gathers the updated weights.</p>`,
      `<p>Stage three no longer keeps the weights whole, so it all-gathers them twice, before the forward pass and again before the backward pass, and it still reduce-scatters the gradients: ${c3.colls} × Ψ: "${say('s3volume')}" The paper's summary: "${say('s3comm')}"</p>`,
      `<p>In bytes (our arithmetic, BF16 gradients and weights): one ring collective over the whole ${gb2(SIZE)} GB tensor sends ${EXPR.each} per GPU. Plain and stages one and two: ${c0.colls} collectives, ${gb2(c0.bytes)} GB. Stage three: ${c3.colls}, ${gb2(c3.bytes)} GB, ${times(c3.vs, 1)}. On a ${LINK_GBPS} GB/s link (our teaching number, lesson 4.1) with nothing hidden behind compute, that is ${fmtMs(c0.s)} against ${fmtMs(c3.s)} per step (floor by our model; lesson 6.6 shows how much hides).</p>`,
    ],
    callout: { kind: 'warn', text: 'Stages one and two are free in traffic; stage three pays one more all-gather per step.' },
    changes: [['+', `${c3.colls} collectives instead of ${c0.colls}, in stage three`]], metrics: chips('+ weights', `${times(c3.vs, 1)} the traffic`, `${gb2(c3.bytes)} GB per GPU`),
    scene: () => barsCard('Sent per GPU per step, GB (our arithmetic)', s.comm.map((c, i) => ({ label: s.rows[i].short, v: c.bytes, text: gb2(c.bytes), color: i === 3 ? COL.mixed : COL.hit })), 'one more all-gather'),
  },
  {
    short: 'The toy', chapter: 'concept', title: 'Same weights, less memory: a toy to run',
    body: [
      `<p>Our toy has ${DEMO.n} GPUs and ${DEMO.p} weights. Each GPU has its own data (a target number per weight, from seeded random numbers), computes its own gradient, and all use momentum SGD (simpler than Adam: one extra number per weight). It runs ${DEMO.steps} steps in each of the four ways, and the code really moves the slices: reduce-scatter, update the owned slice, all-gather.</p>`,
      `<p>Result: all four end with exactly the same weights (the toy uses numbers that stay exact in binary, so "same" means equal, not close). GPU memory, counted in numbers held: ${d.map((o) => `stage ${o.stage} ${o.held}`).join(', ')}. Numbers sent per GPU per step: ${d.map((o) => `${o.sent}`).join(', ')}. The Python cell below prints this table.</p>`,
      `<p>The toy has one state per weight, so its ratios differ from the ${bppText(r0)} count. It shows the shape: sharding changes where numbers live and which GPU updates them, not what the update is.</p>`,
    ],
    callout: { kind: 'insight', text: 'Sharding changes where the numbers live, not the training result.' },
    changes: [['+', 'every stage matches plain, exactly']], metrics: chips('a toy run', `${d[3].sent} sent in stage three`, `${d[3].held} held, from ${d[0].held}`),
    scene: () => tableCard('Toy run per GPU (ours)', T4('stage', 'held', 'sent', 'same'), d.map((o) => [String(o.stage), String(o.held), String(o.sent), o.same ? 'yes' : 'no']), 'same weights', 3),
  },
  {
    short: 'Limits', chapter: 'concept', title: 'What the stages do not shard, and how many GPUs you need',
    body: [
      `<p>The stages shard model states only. The paper: "${say('residual')}" Its answer for those is a separate set of methods it calls ${raw(say('zeroR'))}. Activations are lesson 3.4.</p>`,
      `<p>How many GPUs make the states fit in ${GPU.gb} GB? Our arithmetic with the formulas: plain never fits, however many GPUs. Stage one needs ${s.minN[1]} (it cannot go below the weights and gradients, ${gb(s.floor.s1)} GB). Stage two needs ${s.minN[2]}, stage three ${s.minN[3]}. These are the bare minimum for states alone; real runs need room for activations.</p>`,
      `<p>Stage three has no floor: its memory keeps falling as you add GPUs. Stage one stops near ${gb(s.floor.s1)} GB (weights and gradients, whole) and stage two near ${gb(s.floor.s2)} GB (the weights, whole), however many GPUs you add.</p>`,
    ],
    callout: { kind: 'warn', text: 'A stage that fits the model states may still run out of memory on activations.' },
    changes: [['~', 'model states only; activations stay']], metrics: chips('model states only', 'activations stay', `${s.minN[3]} GPUs, stage three`),
    scene: () => tableCard(`Fewest GPUs for ${GPU.gb} GB`, T2, s.rows.map((r, i) => [`stage ${r.stage}`, s.minN[i] === null ? 'never' : String(s.minN[i])]), 'states only', 0),
  },
  {
    short: 'Names', chapter: 'result', title: 'The same three stages in PyTorch and DeepSpeed',
    body: [
      `<p>DeepSpeed picks the stage by number: ${raw(CMD.ds)}. PyTorch's FSDP (fully sharded data parallel, lesson 6.6) names them. ${raw(CMD.fsdpNo)}: the states "${say('fsdpNo')}", like plain data parallel. ${raw(CMD.fsdpGradOp)}: "${say('fsdpGradOp')}" Our reading: that matches the gradients stage while computing. ${raw(CMD.fsdp)}: "${say('fsdpFull')}" That is the parameters stage, as in the step on stage three.</p>`,
      `<p>Pick the smallest stage that fits with room for activations. Stages one and two cost nothing extra in traffic, so try them first. Move to stage three only when the weights no longer fit, and then watch the step time.</p>`,
      `<p>Next: FSDP step by step (lesson 6.6).</p>`,
    ],
    callout: { kind: 'tip', text: 'Pick the smallest stage that fits; measure step time and memory before moving up.' },
    changes: [['+', 'three stages, three names']], metrics: chips('your choice', 'traffic: stage three', `${gb(r3.total)} to ${gb(r1.total)} GB`),
    scene: () => textCard('Stage, DeepSpeed, PyTorch FSDP', [
      'plain: stage zero, NO_SHARD',
      'gradients: stage two, SHARD_GRAD_OP',
      'parameters: stage three, FULL_SHARD',
      'smallest stage that fits',
    ], 'same idea, new names'),
  },
];

export const lesson = {
  id: 't6-zero-stages', number: '6.5', track: 'Track 6: Distributed training', section: 'Lessons',
  title: 'ZeRO stages',
  summary: `What each ZeRO stage shards, how many bytes per GPU it saves for Qwen3-8B on ${N} GPUs, and what it costs in traffic.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '6.6 FSDP step by step', nextHref: '#/6.6/1',
  metrics: [{ key: 'where', label: 'Shards' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Where the sixteen bytes per parameter go', step: 2 },
    { text: 'What each stage shards and saves', step: 4 },
    { text: 'What the stages cost in traffic', step: 8 },
    { text: 'What stays unsharded', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t6-zero-stages.py', import.meta.url), 'The bytes per GPU at each stage for Qwen3-8B, the paper check, the traffic, and the toy that trains the same way in all four stages. Change the GPU count or the number of steps and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t6-zero-stages/math.js'),
  },
};
