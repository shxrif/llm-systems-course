// Lesson 3.3: Bytes for training. Every fact comes from ./math.js; no number is typed here
// (tests/check-t3-bytes-training.mjs fails if one is).
import {
  story, quiz, say, FORMULA, CMD, QW, GPU, B, ZERO, US, DEMO, SERVE, RECIPES, SOURCES, CHECKED, WORK, DEEPER, fmtInt, f4, f6, times, pct, gb,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (what, number, gives) => ({ what: metric(what, 'the idea'), number: metric(number, 'the number'), gives: metric(gives, 'what you get') });
const T2 = [['item', 14, 'start'], ['value', 406, 'end']];
const T3 = (a, b, c) => [[a, 14, 'start'], [b, 230, 'end'], [c, 406, 'end']];
const R = s.rec, z = R.zero, a32 = R.adam32, d = s.demo;
const sum = (r) => r.parts.map(([, b]) => b).join(' + ');
const w = s.bills, fit = s.fit;
const gbOf = (b) => gb(s.params * b);

const steps = [
  {
    short: 'The gap', chapter: 'problem', title: 'Serving needs the weights. Training needs far more.',
    body: [
      `<p>A <b>parameter</b> is one learned number in the model. Qwen3-8B has ${fmtInt(s.params)} of them. Stored in BF16 (two bytes each) they take ${gb(QW.bytes)} GB, which is what you load to serve the model (lesson 3.2). The datasheet lists the ${GPU.name} with "${say('h100')}": the first figure is the SXM card, so ${GPU.gb} GB.</p>`,
      `<p>Training the same model keeps much more per parameter. The usual rule says ${z.bpp} bytes, which for Qwen3-8B is ${gb(z.total)} GB (our arithmetic), ${times(z.over)} the memory of one ${GPU.name}.</p>`,
      `<p>This lesson derives it, checks it against two published tables, and shows which choices change it. All numbers are arithmetic on saved sources; no GPU run was made. The model's activations are not in the count (lesson 3.4).</p>`,
    ],
    callout: { kind: 'insight', text: 'The weights are a small part of what training holds in GPU memory.' },
    changes: [['+', `${z.bpp} bytes per parameter, to be derived`]], metrics: chips('serve vs train', `${gb(QW.bytes)} to ${gb(z.total)} GB`, 'Qwen3-8B'),
    scene: () => barsCard('Qwen3-8B, GB (our arithmetic)', [
      { label: 'weights BF16', v: s.weightsGB, text: gb(QW.bytes), color: COL.hit },
      { label: 'one card', v: GPU.gb, text: String(GPU.gb), color: COL.own },
      { label: 'training state', v: z.gb, text: gb(z.total), color: COL.changed },
    ], 'training holds more'),
  },
  {
    short: 'Four kinds', chapter: 'concept', title: 'What training keeps for every parameter',
    body: [
      `<p>Four kinds of numbers, each one per parameter. The <b>weight</b> itself. Its <b>gradient</b>, the slope of the loss for that weight (lesson 1.2). The two <b>optimizer states</b> of Adam, m and v, running averages that decide the step (lesson 1.6). And, in mixed precision, an extra FP32 copy of the weight, explained below.</p>`,
      `<p>The ZeRO paper calls these the <b>model states</b> and says "${say('zeroModelStates')}" for large models. What it calls <b>residual states</b> (activations, temporary buffers, fragmented memory) comes later, in the step on what the rule leaves out.</p>`,
      `<p>The ${z.bpp}-byte rule is the sum of the model states. We add them in two different recipes, which land on the same total.</p>`,
    ],
    callout: { kind: 'tip', text: 'Memory for training = weights + gradients + optimizer side. Activations come on top.' },
    changes: [['+', 'weight, gradient, m, v']], metrics: chips('per parameter', 'four kinds', 'plus a copy'),
    scene: () => textCard('Model states, per parameter', [
      'weight: what the model is',
      'gradient: its slope from backward',
      'm: average of gradients',
      'v: average of squared gradients',
    ], 'four per parameter'),
  },
  {
    short: 'Plain FP32', chapter: 'concept', title: 'Recipe one: everything in FP32',
    body: [
      `<p>Take PyTorch's default: every number is FP32 (four bytes). Weight ${B.fp32}, gradient ${B.fp32}, m ${B.fp32}, v ${B.fp32}: ${sum(a32)} = ${a32.bpp} bytes per parameter (our arithmetic).</p>`,
      `<p>The two states have the weight's size. In PyTorch's Adam, the code is ${raw(CMD.state)} = ${raw(CMD.zerolike)} (the saved source reads "${say('pyExpAvg')}"), and the second state is made the same way. They copy the shape and type of each parameter (our reading).</p>`,
      `<p>The common PyTorch route to BF16 speed, <code>${CMD.autocast}</code>, does not change this. Its docs say: "${say('ampDefault')}" and "${say('ampNoHalf')}" So the weights stay FP32 and autocast makes temporary BF16 copies for the maths (our reading of the docs).</p>`,
    ],
    callout: { kind: 'insight', text: 'Plain FP32 with Adam is already the full rule: four numbers of four bytes.' },
    changes: [['+', `${a32.bpp} bytes per parameter`]], metrics: chips('FP32, Adam', `${a32.bpp} bytes`, `${gb(a32.total)} GB`),
    scene: () => tableCard('FP32 with Adam, Qwen3-8B', T3('part', 'bytes', 'GB'), [
      ...a32.parts.map(([n, b]) => [n, String(b), gbOf(b)]), ['total', String(a32.bpp), gb(a32.total)],
    ], `${a32.bpp} bytes`, a32.parts.length),
  },
  {
    short: 'The ZeRO split', chapter: 'concept', title: 'Recipe two: half-size weights and an FP32 copy',
    body: [
      `<p>The ZeRO paper counts it this way. The model keeps "${say('zeroFp16')}" (the paper uses the older half-precision format; BF16 is also ${B.bf16} bytes, so the count is the same). That is ${B.bf16} bytes for the weight and ${B.bf16} for the gradient. The paper continues: "In addition, ${say('zeroOpt')}". That is ${B.fp32} bytes for each of the three.</p>`,
      `<p>It names the optimizer side K: ${raw(FORMULA.k)}. "${say('zeroK')}", and the whole count is ${raw(FORMULA.rule)}, which is ${sum(z)} = ${z.bpp} (the paper's accounting, our sum).</p>`,
      `<p>For Qwen3-8B: ${fmtInt(s.params)} × ${z.bpp} = ${fmtInt(z.total)} bytes, ${gb(z.total)} GB (our arithmetic). The optimizer side is ${s.kParts} of the ${z.bpp} bytes: ${pct(s.optShare)}.</p>`,
    ],
    callout: { kind: 'insight', text: 'Three of the five numbers are optimizer side. They are the biggest part of the bill.' },
    changes: [['+', `K = ${s.kParts} bytes of optimizer side`]], metrics: chips('weights, grads, K', `${z.bpp} bytes`, `${pct(s.optShare)} optimizer`),
    scene: () => tableCard('BF16 and an FP32 copy, Qwen3-8B', T3('part', 'bytes', 'GB'), [
      ...z.parts.map(([n, b]) => [n, String(b), gbOf(b)]), ['total', String(z.bpp), gb(z.total)],
    ], `${z.bpp} bytes`, z.parts.length),
  },
  {
    short: 'Same total', chapter: 'concept', title: 'Mixed precision moves the bytes; it does not remove them',
    body: [
      `<p>Compare the two recipes: ${sum(a32)} = ${a32.bpp}, and ${sum(z)} = ${z.bpp}. The Ultra-Scale Playbook says it plainly: "${say('usNoSave')}." The three components are the weights, the gradients and the optimizer states.</p>`,
      `<p>So why use half-size numbers? The Playbook gives two reasons: the maths on half-size numbers runs faster on the GPU, and the activations kept during the forward pass get smaller. Those are speed and activation gains, not savings in the fixed state (our reading).</p>`,
      `<p>Our reading: switching from FP32 to BF16 training leaves the ${z.bpp}-byte bill as it was.</p>`,
    ],
    callout: { kind: 'warn', text: 'Do not expect BF16 training to halve the weights-plus-optimizer memory.' },
    changes: [['~', 'same total, different parts']], metrics: chips('two recipes', `${a32.bpp} and ${z.bpp} bytes`, 'equal'),
    scene: () => barsCard('Bytes per parameter', [
      { label: 'FP32, Adam', v: a32.bpp, text: String(a32.bpp), color: COL.hit },
      { label: 'BF16 + copy', v: z.bpp, text: String(z.bpp), color: COL.hit },
    ], 'same total'),
  },
  {
    short: 'Why the copy', chapter: 'concept', title: 'Why keep an FP32 copy at all?',
    body: [
      `<p>Mixed-precision training does the maths in half-size numbers but keeps updates in FP32. The paper that introduced it lists the first technique: "${say('master')}." Lesson 1.11 shows why. Here is a small version of ours.</p>`,
      `<p>A steady stream of ${fmtInt(DEMO.steps)} small positive updates (seeded, each between zero and ${DEMO.scale}), added to a weight that starts at ${DEMO.start}. The FP32 copy ends at ${f4(d.w32)}, the exact sum (our arithmetic). The BF16-only weight ends at ${f4(d.w16)}, and it moved in only ${d.moved} of the ${fmtInt(DEMO.steps)} steps.</p>`,
      `<p>The reason: BF16 stores few digits. Near ${f4(d.w16)} the gap between neighbouring BF16 numbers is ${f6(d.ulp)}, and an update smaller than half of it, ${f6(d.half)}, rounds away. The biggest update here is ${f4(d.maxU)}, below that, so the weight stays stuck. The ${B.fp32} bytes of the copy are what let small updates add up.</p>`,
    ],
    callout: { kind: 'insight', text: 'The FP32 copy is not waste: it holds the updates that BF16 would round away.' },
    changes: [['+', 'FP32 copy keeps small updates']], metrics: chips('BF16 only', f4(d.w16), `copy: ${f4(d.w32)}`),
    scene: () => barsCard(`${fmtInt(DEMO.steps)} small updates (our toy)`, [
      { label: 'exact sum', v: d.exact, text: f4(d.exact), color: COL.own },
      { label: 'FP32 copy', v: d.w32, text: f4(d.w32), color: COL.hit },
      { label: 'BF16 only', v: d.w16, text: f4(d.w16), color: COL.changed },
    ], 'updates get lost'),
  },
  {
    short: 'Check it', chapter: 'concept', title: 'Checking the rule against published numbers',
    body: [
      `<p>The ZeRO paper works one case. For a GPT-2 model with ${ZERO.psi} billion parameters, "${say('zeroGpt')}" ${s.gpt.total.toFixed(0)} GB, well above the ${s.gpt.weights.toFixed(0)} GB for its half-size weights. Our sum agrees: ${ZERO.psi} × ${z.bpp} = ${s.gpt.total.toFixed(1)}. The paper adds, of this model: "${say('zeroFit')}" (frameworks of its time).</p>`,
      `<p>The Playbook has a table for model sizes: "${say('usTable')}". Read as a billion parameters, the plain column is ${US.rows[0].plain} and ${US.rows[1].plain} GB, which is ${z.bpp} × ${US.rows[0].b} and ${z.bpp} × ${US.rows[1].b}. The second column is the recipe that also keeps FP32 gradients (it says "${say('usFp32Grad')}"): ${R.acc32.bpp} bytes, giving ${US.rows[0].acc} and ${US.rows[1].acc}.</p>`,
      `<p>Our Qwen3-8B number follows the same rule: ${gb(z.total)} GB for ${(s.params / 1e9).toFixed(1)} billion parameters. That is a little above the Playbook's plain figure of ${US.rows[1].plain} GB for ${US.rows[1].b} billion, as it has more parameters (our reading).</p>`,
    ],
    callout: { kind: 'tip', text: 'Two independent sources give the same rule. Check any other quoted figure the same way.' },
    changes: [['+', 'agrees with ZeRO and the Playbook']], metrics: chips('checked against', 'ZeRO, Playbook', 'matches'),
    scene: () => tableCard(`Training state at ${z.bpp} bytes`, T3('model', 'billions', 'GB'), [
      ['GPT-2 (ZeRO)', String(ZERO.psi), s.gpt.total.toFixed(1)],
      ['Playbook row', String(US.rows[0].b), String(US.rows[0].plain)],
      ['Playbook row', String(US.rows[1].b), String(US.rows[1].plain)],
      ['Qwen3-8B', (s.params / 1e9).toFixed(1), gb(z.total)],
    ], 'rule checks out', 3),
  },
  {
    short: 'Variants', chapter: 'concept', title: 'Five recipes, five different totals',
    body: [
      `<p>Always ask which recipe a quoted number uses. Our arithmetic for Qwen3-8B: ${RECIPES.map((r) => `${r.name}: ${sum(R[r.key])} = ${R[r.key].bpp} bytes, ${gb(R[r.key].total)} GB`).join('; ')}.</p>`,
      `<p>Plain SGD (no momentum) keeps no per-parameter states, so it costs ${R.sgd32.bpp} (our reading). The all-BF16 row costs ${R.bf16all.bpp} too: if the weights are BF16, the two Adam states are BF16 as well, because they copy the type of the parameters (our reading of the Adam source). Our reading is that this is the setting where the lost-update toy bites: small updates can round away in the weights and in m and v. It is a cheaper bill, not a free one.</p>`,
      `<p>The ${R.acc32.bpp}-byte row is the Playbook's second column, where "${say('usFp32Grad')}", adding ${B.fp32} bytes.</p>`,
    ],
    callout: { kind: 'warn', text: 'A byte count with no recipe attached is not a number you can plan with.' },
    changes: [['~', `from ${R.sgd32.bpp} to ${R.acc32.bpp} bytes by recipe`]], metrics: chips('recipes', `${R.sgd32.bpp} to ${R.acc32.bpp} bytes`, 'by setup'),
    scene: () => tableCard('Qwen3-8B by recipe', T3('recipe', 'bytes', 'GB'), RECIPES.map((r) => [r.name.replace('BF16 + FP32 copy, Adam', 'BF16 + copy').replace('same, FP32 gradient sum', 'FP32 grad sum').replace('FP32, plain SGD', 'FP32, SGD').replace('all BF16, Adam', 'all BF16'), String(R[r.key].bpp), gb(R[r.key].total)]), 'check the recipe', 2),
  },
  {
    short: 'Optimizer share', chapter: 'concept', title: 'The optimizer side is the biggest part',
    body: [
      `<p>Per parameter, of the ${z.bpp} bytes: weight ${B.bf16}, gradient ${B.bf16}, FP32 copy ${B.fp32}, m ${B.fp32}, v ${B.fp32}. The optimizer side, the last three, is ${s.kParts}: ${pct(s.optShare)} (our arithmetic). In the FP32 recipe, Adam's two states are ${pct(s.adamPart)} of the ${R.adam32.bpp} bytes.</p>`,
      `<p>The Adam paper says the method "${say('adamLittle')}". Our reading: little is relative. m and v together are ${s.kParts - B.fp32} bytes per parameter, four times the ${B.bf16} bytes of a BF16 weight (lesson 1.6).</p>`,
      `<p>When do they appear? In the PyTorch source, they are created under the comment "${say('pyLazy')}" So the states are built when the first step runs, not at start-up. Our reading: a run can pass forward and backward and still run out of memory at its first optimizer step. We did not run one to see it.</p>`,
    ],
    callout: { kind: 'insight', text: 'Optimizer states are created at the first step, so memory use jumps then.' },
    changes: [['+', 'm and v built at first step']], metrics: chips('optimizer side', `${pct(s.optShare)}`, `${s.kParts} of ${z.bpp} bytes`),
    scene: () => barsCard('Bytes per parameter, by part', z.parts.map(([n, b], i) => ({ label: n, v: b, text: String(b), color: i < 2 ? COL.hit : COL.changed })), 'optimizer side'),
  },
  {
    short: 'What is left out', chapter: 'concept', title: 'What the rule leaves out, and what it means for one card',
    body: [
      `<p>The rule counts model states only. The ZeRO paper: "${say('zeroResidual')}" Activations are lesson 3.4.</p>`,
      `<p>Even with zero activations, one ${GPU.name} cannot hold Qwen3-8B's state: ${gb(z.total)} GB needed against ${GPU.gb} GB, short by ${gb(s.short)} GB, so at least ${s.gpus} cards for the state alone (our arithmetic). With ${FORMULA.fit}, the largest model whose state fits on the card is ${s.maxB.toFixed(1)} billion parameters at ${z.bpp} bytes (our arithmetic).</p>`,
      `<p>With the all-BF16 recipe the state would be ${gb(R.bf16all.total)} GB, leaving ${gb(R.bf16all.left)} GB for activations, buffers and the GPU's own working memory (the CUDA context). That is a tight fit, and it is the recipe with the lost-update risk.</p>`,
    ],
    callout: { kind: 'warn', text: 'Fitting the state is the entry ticket. Activations decide whether the run fits.' },
    changes: [['+', `${gb(s.short)} GB short on one card`]], metrics: chips('one H100, full recipe', `${gb(s.short)} GB short`, `${s.gpus} cards at least`),
    scene: () => barsCard('Fixed state against the card, GB', [
      { label: 'one card', v: GPU.gb, text: String(GPU.gb), color: COL.own },
      { label: 'all BF16', v: R.bf16all.gb, text: gb(R.bf16all.total), color: COL.mixed },
      { label: 'ZeRO count', v: z.gb, text: gb(z.total), color: COL.changed },
    ], 'state alone is too big'),
  },
  {
    short: 'Two bills', chapter: 'concept', title: 'The same model: a serving bill and a training bill',
    body: [
      `<p>Put the two jobs side by side for Qwen3-8B. Serving: ${SERVE.chats} chats, each holding ${SERVE.tokens} tokens so far. The weights take ${gb(QW.bytes)} GB. The KV cache (the keys and values saved for every token, lesson 3.2) takes ${SERVE.chats} × ${SERVE.tokens} × ${fmtInt(SERVE.perToken)} bytes = ${gb(w.cache)} GB. Together ${gb(w.serve)} GB. That fits an ${GPU.gb} GB card with plenty left for the engine's own working memory.</p>`,
      `<p>Training: ${w.rows.map((r) => `${r.name} ${gb(r.train)}`).join(', ')}. Together ${gb(w.train)} GB, and activations come on top. That does not fit, with or without them.</p>`,
      `<p>Five rows exist only in training: the gradients, the FP32 copy, m, v, and the activations saved for the backward pass. One row exists only in serving: the cache. So "it runs on my GPU" tells you about serving, not about training. The training state alone is ${times(s.trainOverWeights, 0)} the weights. Our arithmetic; no GPU run.</p>`,
    ],
    callout: { kind: 'insight', text: 'Serving adds a cache to the weights. Training adds gradients, a copy, two states and activations.' },
    changes: [['~', `${gb(w.serve)} GB to serve, ${gb(w.train)} GB to train`]], metrics: chips('two jobs', `${gb(w.serve)} vs ${gb(w.train)} GB`, 'one fits, one does not'),
    scene: () => tableCard('Qwen3-8B, GB (our arithmetic)', T3('row', 'serving', 'training'), [
      ...w.rows.map((r) => [r.name, r.serve ? gb(r.serve) : 'none', gb(r.train)]),
      ['KV cache', gb(w.cache), 'none'], ['activations', 'not saved', 'extra'], ['total', gb(w.serve), `${gb(w.train)} + extra`],
    ], 'different rows', w.rows.length + 2),
  },
  {
    short: 'Out of memory', chapter: 'concept', title: 'Out of memory? First ask if the state fits',
    body: [
      `<p>Training stops, and PyTorch prints "${say('oom')}" and a size. The usual reflex is a smaller batch. But the batch changes the activations, not the state: the ZeRO paper gives activation memory as proportional to layers, hidden size, sequence length and batch size, while the state is a fixed count per parameter. If the state alone is bigger than the card, a batch of one fails too.</p>`,
      `<p>So multiply first. At ${z.bpp} bytes, models of ${fit.sizesText} billion parameters need ${fit.statesText} GB. Against the datasheet's ${GPU.gb} GB, the first two fit. The third leaves nothing for activations. The fourth does not fit.</p>`,
      `<p>If the state does not fit, use fewer bytes per parameter, share it over more GPUs (lesson 6.5), or train a smaller model. Eight-bit Adam stores m and v in one byte each (lesson 1.7). With the FP32 copy kept: ${fit.parts8.join(' + ')} = ${fit.bpp8} bytes. For Qwen3-8B that is ${gb(fit.state8)} GB, still over ${GPU.gb}. The driver counts a little more memory on this card, ${(fit.smi / 1e9).toFixed(2)} GB (lesson 3.2), but that leaves only ${gb(fit.smiLeft)} GB for everything else.</p>`,
      `<p>If the state does fit, what is left is for activations. Then batch size, length and recompute are the right knobs (lesson 3.4). Our arithmetic.</p>`,
    ],
    callout: { kind: 'tip', text: 'Parameters times bytes per parameter, against the card. Do that before you touch the batch size.' },
    changes: [['+', 'one multiplication before any other fix']], metrics: chips('state first', `${z.bpp} bytes × parameters`, 'which fix can work'),
    scene: () => tableCard(`State at ${z.bpp} bytes, ${GPU.gb} GB card`, T3('parameters', 'state, GB', 'fits?'), fit.rows.map((r) => [r.name, gb(r.state), r.verdict]), 'batch size is not in it', fit.rows.length - 1),
  },
  {
    short: 'Ways out', chapter: 'result', title: 'Where the byte rule comes from, and what you can change',
    body: [
      `<p>The rule: ${raw(FORMULA.rule)}, with K = ${raw(FORMULA.k.replace('K = ', ''))} for mixed-precision Adam. Weights and gradients ${B.bf16} each, then an FP32 copy, m and v at ${B.fp32} each. For Qwen3-8B it is ${gb(z.total)} GB, ${times(s.trainOverWeights, 0)} the BF16 weights, ${times(z.over)} one ${GPU.name}.</p>`,
      `<p>What you can change: keep the optimizer states smaller (lesson 1.7), spread the states over several GPUs (the ZeRO stages, lesson 6.5), shrink the model, or move to FP8 and FP4 training (lesson 3.11). Each changes the byte count in a known way; we have measured none of them here.</p>`,
      `<p>Next: activations, the part that grows with batch and length, and what recompute buys back (lesson 3.4).</p>`,
    ],
    callout: { kind: 'tip', text: 'Write the recipe next to the number: weights, gradients, copy, states, in bytes.' },
    changes: [['+', FORMULA.rule]], metrics: chips('the rule', `${z.bpp} bytes`, `${gb(z.total)} GB`),
    scene: () => textCard('Bytes for training', [
      'weight and gradient: two each',
      'FP32 copy, m and v: four each',
      'sum: the ' + z.bpp + '-byte rule',
      'activations are extra',
    ], 'weights are a small part'),
  },
];

export const lesson = {
  id: 't3-bytes-training', number: '3.3', track: 'Track 3: One GPU', section: 'Lessons',
  title: 'Bytes for training',
  summary: `Where the ${z.bpp}-bytes-per-parameter rule comes from: weights, gradients, an FP32 copy and Adam states, checked against the ZeRO paper and the Ultra-Scale Playbook, and what it means for Qwen3-8B on one H100.`,
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '3.4 Activations and recompute', nextHref: '#/3.4/1',
  metrics: [{ key: 'what', label: 'Idea' }, { key: 'number', label: 'Number' }, { key: 'gives', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Add up the four kinds of numbers training keeps', step: 3 },
    { text: `Read the accounting: ${FORMULA.rule}`, step: 4 },
    { text: 'Why an FP32 copy is kept', step: 6 },
    { text: 'What the rule leaves out and what it means for one card', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t3-bytes-training.py', import.meta.url), 'Bytes per parameter for five recipes, what they cost for Qwen3-8B on one H100, the serving bill beside the training bill, and the BF16 toy with and without an FP32 copy. Change the update size or the number of steps and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t3-bytes-training/math.js'),
  },
};
