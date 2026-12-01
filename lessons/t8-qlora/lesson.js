// Lesson 8.8: QLoRA. Every fact comes from ./math.js; no number is typed here
// (tests/check-t8-qlora.mjs fails if one is).
import {
  story, quiz, say, CMD, FORMULA, QB, PAPER, DEMO, CARD, NF4, SCALE_BITS, BITS, TRAIN_BPP, PEFT_VERSION,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, gb, f1, f3, f4, times, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), m8 = s.m8, m32 = s.m32, d = s.d, nb = DEMO.blocks[1], big = DEMO.blocks[0];
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const qt = (k) => `"${esc(say(k))}"`;
const raw = (x) => `<code>${esc(x)}</code>`;
const b4 = `${QB.bits}-bit`;
const chips = (what, number, gives) => ({ what: metric(what, 'the idea'), number: metric(number, 'the number'), gives: metric(gives, 'what you get') });
const G = (b) => `${gb(b)} GB`;

const steps = [
  {
    short: 'The wall', chapter: 'problem', title: 'One big model, one card',
    body: [
      `<p>Fine-tuning means training an already trained model a little more on your own data (SFT, lesson 8.3). Full fine-tuning updates every weight. Lesson 3.3 counted what that keeps in memory: ${TRAIN_BPP} bytes per parameter (a BF16 weight and gradient, an FP32 copy, and two FP32 Adam states).</p>`,
      `<p>Qwen3-8B has ${fmtInt(m8.p.total)} parameters. ${FORMULA.full} gives ${G(m8.full)}. One H100 has ${G(CARD.h100)} (lesson 3.3). That is ${times(s.full8Over)} the card, before a single activation (lesson 3.4). Our arithmetic.</p>`,
      `<p>The question of this lesson: how do you fine-tune a big model on one card, say one with ${G(CARD.small)}, the size the QLoRA paper names? Two ideas, one after the other. LoRA trains very little. QLoRA also stores what it does not train in ${b4} numbers.</p>`,
    ],
    callout: { kind: 'insight', text: 'Full fine-tuning keeps a gradient, an FP32 copy and two optimizer states for every weight. That is why it does not fit.' },
    changes: [['+', 'a memory target: one card']], metrics: chips('full fine-tune', G(m8.full), `${times(s.full8Over)} an H100`),
    scene: () => barsCard('Qwen3-8B, full fine-tune', [
      { label: 'Needs', v: m8.full, text: G(m8.full), color: COL.changed },
      { label: 'H100', v: CARD.h100, text: G(CARD.h100), color: COL.hit },
      { label: 'Small card', v: CARD.small, text: G(CARD.small), color: COL.hit },
    ], `${times(s.full8Over)} an H100`),
  },
  {
    short: 'LoRA', chapter: 'concept', title: 'Freeze the model, train a thin adapter',
    body: [
      `<p>LoRA (lesson 8.7) trains almost nothing. Its paper: "${say('loraFreeze')}". For each linear layer (a layer that multiplies its input by a weight matrix) the base weight stays as it is. We add a path through two thin matrices: A has rank rows and one column per input, B has one row per output and rank columns. Rank is the thin width you choose; alpha is a fixed scale you choose. The output is ${raw(FORMULA.y)}.</p>`,
      `<p>Count them. An adapter of rank ${PAPER.rank} on all seven linear layers of every block of Qwen3-8B holds ${fmtInt(m8.adapter)} numbers, ${pct(m8.adapterShare, 2)} of the model (${FORMULA.lora}). If the adapter keeps the same ${TRAIN_BPP} bytes per number as a full fine-tune (our assumption), its state is ${G(m8.adapterBytes)}.</p>`,
      `<p>The base needs no gradient and no optimizer state, only its weights. Total: ${G(m8.bf16)} for the BF16 base plus ${G(m8.adapterBytes)} for the adapter is ${G(m8.lora)}. Our arithmetic, before activations.</p>`,
    ],
    callout: { kind: 'insight', text: 'LoRA keeps the base as it is and trains a small side path. Only the side path pays for gradients and optimizer states.' },
    changes: [['-', 'gradients and states for the base'], ['+', 'a small trained adapter']], metrics: chips('LoRA', G(m8.lora), `${pct(m8.adapterShare, 2)} trained`),
    scene: () => tableCard(`Adapter of rank ${PAPER.rank}, one block`, [['layer', 14, 'start'], ['trained numbers', 406, 'end']],
      s.lin.map((x) => [x.n, fmtInt(x.a)]), `${fmtInt(m8.adapter)} in all blocks`),
  },
  {
    short: 'The base', chapter: 'problem', title: 'What is left is the frozen base',
    body: [
      `<p>Look at where LoRA's memory went. For Qwen3-8B, ${G(m8.bf16)} of the ${G(m8.lora)} is the frozen base: ${pct(s.share8, 0)}. Its weights sit in memory in BF16 and are never changed.</p>`,
      `<p>For a bigger model it gets worse. Qwen3-32B in BF16 is ${G(m32.bf16)}. With the same adapter, LoRA needs ${G(m32.lora)}: it fits an H100, but not a card with ${G(CARD.small)}. The base is ${pct(s.share32, 0)} of that total (our arithmetic).</p>`,
      `<p>So the next saving has to come from the base. The base is never updated, so it does not have to be stored precisely.</p>`,
    ],
    callout: { kind: 'insight', text: 'After LoRA, the frozen base is most of the memory. It is the part worth shrinking.' },
    changes: [['~', 'the target moves to the base']], metrics: chips(`LoRA, ${m32.name}`, G(m32.lora), `base is ${pct(s.share32, 0)}`),
    scene: () => barsCard('LoRA memory, rank ' + PAPER.rank, [
      { label: 'Qwen3-8B', v: m8.lora, text: G(m8.lora), color: COL.hit },
      { label: 'Qwen3-32B', v: m32.lora, text: G(m32.lora), color: COL.changed },
      { label: 'Small card', v: CARD.small, text: G(CARD.small), color: COL.own },
    ], 'the base is the bulk'),
  },
  {
    short: `${b4} store`, chapter: 'concept', title: `Store the base in ${b4} blocks`,
    body: [
      `<p>Quantization means storing a number with fewer bits and some rounding. Here each base weight becomes one of ${NF4.length} levels (a ${b4} code). The weights are cut into blocks of ${QB.block}. Each block is divided by its largest absolute value, so its numbers lie between minus one and one, and each is rounded to the nearest level. The block keeps that largest value as its <b>scale</b>. The paper's own sum assumes blocks of ${QB.block} (our reading of its scale cost, step six), and bitsandbytes' default agrees; its code reads: ${raw(say('bnbBlock'))}</p>`,
      `<p>When a layer runs, the stored codes are turned back into numbers (dequantized) and the multiply happens in BF16: "${say('dequant')}" Our reading: the ${b4} form is only a storage format. Gradients still pass through the dequantized weights to reach the adapters, but nothing updates the base.</p>`,
      `<p>One setting to check: the Hugging Face blog says ${qt('blogCompute')} so set the compute type to BF16 (${raw(CMD.compute)}). (Lessons 5.30 to 5.32 quantize for serving; here the aim is training.)</p>`,
    ],
    callout: { kind: 'warn', text: 'Four-bit is how the base is stored. The multiply is still done in BF16, so set the compute type.' },
    changes: [['+', `base in ${b4} codes and block scales`], ['~', 'dequantize before each multiply']], metrics: chips('storage', b4, 'compute in BF16'),
    scene: () => textCard('One layer, one step', [
      `stored: ${b4} codes and a scale per block`,
      'run: dequantize to BF16',
      'multiply the input in BF16',
      'adapter path: kept in more bits',
    ], `stored small, used in BF16`),
  },
  {
    short: 'NF4', chapter: 'concept', title: 'Put the levels where the weights are',
    body: [
      `<p>Which ${NF4.length} levels? An evenly spaced grid wastes levels: trained weights are bell-shaped, so most sit near zero. The paper: "${say('normal')}" It calls its answer ${b4} NormalFloat (NF4). The levels sit at the quantiles of a normal curve, so ${qt('bins')}</p>`,
      `<p>The result: levels are close together near zero (the smallest gap between neighbours is ${f3(s.gapMin)}) and far apart near the ends (the largest is ${f3(s.gapMax)}). Our reading of the paper's list of NF4 values.</p>`,
      `<p>Does it help? On our made-up bell-shaped weights, in blocks of ${nb}, an evenly spaced grid of ${d.levels.uniform} levels (ours, not the paper's integer type) has a relative error of ${f4(d.grid.uniform[nb])} and the NF4 levels ${f4(d.grid.nf4[nb])}: ${times(s.nf4Gain)} less (our toy). On real tasks the paper reports that ${qt('recovers')} (MMLU, a multiple-choice test, on LLaMA models; not measured by us).</p>`,
      `<p>Settings: bitsandbytes' own default type is FP4: ${raw(say('bnbFp4'))} PEFT's docs: set ${raw(CMD.nf4)} ${qt('peftNf4')}.</p>`,
    ],
    callout: { kind: 'tip', text: `Ask for NF4 by name. The default ${b4} type in bitsandbytes is FP4.` },
    changes: [['+', 'levels at normal quantiles']], metrics: chips('level layout', 'NF4', `${times(s.nf4Gain)} less error`),
    scene: () => barsCard(`Toy error, blocks of ${nb}`, [
      { label: 'Even grid', v: d.grid.uniform[nb], text: f4(d.grid.uniform[nb]), color: COL.changed },
      { label: 'NF4', v: d.grid.nf4[nb], text: f4(d.grid.nf4[nb]), color: COL.hit },
    ], `${times(s.nf4Gain)} less error`),
  },
  {
    short: 'Block size', chapter: 'concept', title: 'Small blocks keep an outlier local',
    body: [
      `<p>Why blocks of ${QB.block} and not one scale for everything? One large weight sets the scale for its whole block, and all the others get squeezed onto a few levels near zero. In our toy we put one weight ${s.d.outlierShare.toFixed(0)} times larger than typical among ${fmtInt(DEMO.n)}. NF4 with a single scale for all of them: relative error ${f4(d.grid.nf4[big])}. With blocks of ${nb}: ${f4(d.grid.nf4[nb])}, ${times(s.blockGain)} less. The outlier now spoils only its own block.</p>`,
      `<p>The price is the scale. Each block stores one FP32 scale, and ${qt('scaleCost')} That is ${FORMULA.single} bits per weight on top of the ${QB.bits} bits for the code.</p>`,
    ],
    callout: { kind: 'insight', text: 'Smaller blocks mean less damage from outliers and more scales to store.' },
    changes: [['+', 'one scale per block'], ['~', 'outliers hurt only their block']], metrics: chips('block of weights', `${QB.block} weights`, `${f1(SCALE_BITS.single)} bit scale cost`),
    scene: () => tableCard('Toy NF4 error by block size', [['one scale per', 14, 'start'], ['relative error', 406, 'end']], [
      [`${fmtInt(big)} weights`, f4(d.grid.nf4[big])],
      [`${fmtInt(nb)} weights`, f4(d.grid.nf4[nb])],
    ], 'small blocks, small error', 1),
  },
  {
    short: 'Double quant', chapter: 'concept', title: 'Quantize the scales too',
    body: [
      `<p>Half a bit per weight is a lot when the code itself is only ${QB.bits}. Double quantization stores the scales in ${QB.scale2Bits} bits, with their own scale for every ${QB.block2} of them: ${FORMULA.double} bits per weight. The paper: ${qt('dqSaving')}</p>`,
      `<p>So a weight costs ${f1(BITS.single)} bits with single scales and ${f3(BITS.double)} with double ones: ${FORMULA.bits}. In PEFT it is one flag: ${raw(CMD.dq)}, which the docs describe as ${qt('peftDq')}. In bitsandbytes it is on by default in the parameter class: ${raw(say('bnbDq'))}</p>`,
      `<p>Does rounding the scales hurt? In our toy, rounding the ${d.scales} block scales to an ${QB.scale2Bits}-bit integer grid (the paper uses ${QB.scale2Bits}-bit floats) moves the worst-hit scale by at most ${pct(d.scaleMaxRel, 1)}. The paper reports the quality effect of double quantization on benchmarks; we did not.</p>`,
    ],
    callout: { kind: 'tip', text: 'Double quantization saves about a third of a bit per weight. It is one flag.' },
    changes: [['-', 'scale cost: from half a bit to about an eighth']], metrics: chips('scales', `${f3(SCALE_BITS.double)} bits`, `${f3(BITS.double)} bits per weight`),
    scene: () => tableCard('Bits per weight', [['part', 14, 'start'], ['bits', 406, 'end']], [
      [`${b4} code`, String(QB.bits)],
      ['scale, single', f3(SCALE_BITS.single)],
      ['scale, double', f3(SCALE_BITS.double)],
      ['total, single', f3(BITS.single)],
      ['total, double', f3(BITS.double)],
    ], `${f3(BITS.double)} bits per weight`, 4),
  },
  {
    short: 'Memory', chapter: 'concept', title: 'Add it up for Qwen3-8B',
    body: [
      `<p>Our arithmetic for Qwen3-8B, with three assumptions. First, only the seven linear layers in each block are stored in ${b4}. The embedding table, the output head and the norms stay in BF16 (our assumption: an adapter is not put on them, and they are not block linear layers). Second, the adapter keeps its ${TRAIN_BPP} bytes per number. Third, activations are left out.</p>`,
      `<p>The linears hold ${fmtInt(m8.p.linear)} numbers. At ${f3(BITS.double)} bits each they take ${G(m8.linear4)}, ${times(m8.linearRatio)} less than in BF16. The BF16 rest (${fmtInt(m8.restParams)} numbers) takes ${G(m8.rest)}. The whole base: ${G(m8.base4)} instead of ${G(m8.bf16)}, only ${times(m8.baseRatio)} smaller, because the embedding and head are big.</p>`,
      `<p>Add the adapter's ${G(m8.adapterBytes)} and QLoRA needs ${G(m8.qlora)}. On a card with ${G(CARD.small)} that leaves ${G(s.head8)} for activations (${FORMULA.qlora}).</p>`,
    ],
    callout: { kind: 'warn', text: 'The base shrinks less than four times, because the embedding and head stay in BF16 in our sum.' },
    changes: [['-', 'base from BF16 to ' + b4 + ' linears']], metrics: chips(`QLoRA, ${m8.name}`, G(m8.qlora), `base ${times(m8.baseRatio)} smaller`),
    scene: () => tableCard('Qwen3-8B, QLoRA memory', [['part', 14, 'start'], ['size', 406, 'end']], [
      [`linears, ${b4}`, G(m8.linear4)],
      ['embedding, head, norms', G(m8.rest)],
      ['adapter state', G(m8.adapterBytes)],
      ['total', G(m8.qlora)],
    ], G(m8.qlora), 3),
  },
  {
    short: 'Paging', chapter: 'concept', title: 'Spikes go to CPU memory',
    body: [
      `<p>Activations are the values each layer produces on the way forward; backward needs them. Our sums leave them out, and the paper warns: ${qt('actGrad')} Its memory chart is for ${qt('figSix')}</p>`,
      `<p>Gradient checkpointing (lesson 3.4: drop activations and recompute them) cuts the peak, but long batches still make spikes. The paper's answer is the paged optimizer, which uses NVIDIA unified memory: the optimizer states are ${qt('paged')}</p>`,
      `<p>Is it often needed? The paper: ${qt('pagedRare')} It still matters at the edge: ${qt('fit33')} So paging is a safety net for the rare long batch, not a way to train with less memory all the time (our reading).</p>`,
    ],
    callout: { kind: 'insight', text: 'A paged optimizer lets a rare spike spill into CPU memory instead of stopping the run.' },
    changes: [['+', 'optimizer states can move to CPU memory']], metrics: chips('spike', 'long batch', 'moves to CPU RAM'),
    scene: () => textCard('A memory spike', [
      'long batch: peak memory rises',
      'GPU full: optimizer pages go to CPU',
      'update step: pages come back',
      'run continues, a little slower',
    ], 'spikes spill to CPU memory'),
  },
  {
    short: 'Where and how big', chapter: 'concept', title: 'Adapters on every linear layer; rank is a memory dial',
    body: [
      `<p>Where do the adapters go? The QLoRA paper: ${qt('allLayers')} And ${qt('allLinearReq')} Its settings: rank ${PAPER.rank}, alpha ${PAPER.alpha}, and ${qt('hyper')} PEFT's QLoRA guide says the same: ${qt('peftAll')} In code: ${raw(CMD.allLinear)}. Its docs for that value: ${qt('peftAllLinear')} (the output layer is left out).</p>`,
      `<p>How big? On the paper's tests (LLaMA 7B on Alpaca) the number of adapters matters most, and other settings, such as the rank, ${qt('rankFlat')} That makes the rank mostly a memory dial. Qwen3-32B in QLoRA, our arithmetic, before activations:</p>`,
      `<p>${s.ranks.map((x) => `rank ${x.r}: adapter ${G(x.adapterBytes)}, total ${G(x.qlora)}, ${x.fits24 ? 'fits' : 'does not fit'}`).join('; ')} on a ${G(CARD.small)} card. The paper tested rank ${PAPER.rank}; we did not test any rank.</p>`,
    ],
    callout: { kind: 'tip', text: 'Put adapters on all linear layers first. Then choose the rank by the memory you have.' },
    changes: [['+', 'adapters on all linear layers'], ['~', 'rank trades memory']], metrics: chips('where', 'all linear', 'rank = memory'),
    scene: () => barsCard('Qwen3-32B QLoRA by rank', s.ranks.map((x) => ({ label: `rank ${x.r}`, v: x.qlora, text: G(x.qlora), color: x.fits24 ? COL.hit : COL.changed })), `${G(CARD.small)} card: rank is a dial`),
  },
  {
    short: 'Start', chapter: 'concept', title: 'Training starts from the rounded base',
    body: [
      `<p>The adapter starts as a no-op. The LoRA paper: "${say('loraInit')}", so the product of the two is zero at the start. Training therefore begins from the model as it is stored, with its rounding.</p>`,
      `<p>Our tiny layer (an ${DEMO.tiny} by ${DEMO.tiny} weight, one block, NF4 levels, rank ${DEMO.rank}): ${b4} rounding alone changes the output by up to ${f4(d.start.quant)}, and the adapter with B at zero changes it by ${f4(d.start.lora)}. Made-up numbers. The idea carries over: at step one the model is the dequantized base.</p>`,
      `<p>Our reading: the adapter learns against the rounded weights, so the rounding is already part of the loss it sees. How much is lost in the end is an empirical question; the paper answers it on its benchmarks, not our toy.</p>`,
    ],
    callout: { kind: 'insight', text: 'With B at zero, step one gives the quantized model unchanged. Training begins from a model that works.' },
    changes: [['+', 'start = dequantized base']], metrics: chips('adapter B', 'zero', `change ${f4(d.start.lora)}`),
    scene: () => tableCard('Tiny layer, largest output change', [['what', 14, 'start'], ['value', 406, 'end']], [
      [`${b4} rounding`, f4(d.start.quant)],
      ['adapter at start', f4(d.start.lora)],
    ], 'step one: nothing added', 1),
  },
  {
    short: 'Result', chapter: 'result', title: 'What it buys, and what we did not show',
    body: [
      `<p>Our arithmetic, per model, before activations. ${s.sizes.map((m) => `${m.name}: full ${G(m.full)}, LoRA ${G(m.lora)}, QLoRA ${G(m.qlora)}`).join('. ')}. On one ${G(CARD.small)} card only Qwen3-8B fits at rank ${PAPER.rank}; Qwen3-32B needs a lower rank (step ten).</p>`,
      `<p>The paper's own headline, on LLaMA 65B and not on our models: it ${qt('headline')}. And: ${qt('from780')}. The blog's summary is similar: ${qt('blog24')} (the blog says ${PAPER.blogGB}GB where the paper says ${PAPER.bigGB}GB; we did not resolve that.)</p>`,
      `<p>The setup in the PEFT ${PEFT_VERSION} docs: ${raw(CMD.loadNF4)}, then ${raw(CMD.prep)} (the docs: ${qt('peftPrep')}), then ${raw(CMD.lora)}. We did not run it. The quantization config and the helper call come from the docs; the rank and alpha are the paper's settings.</p>`,
      `<p>What we could not show: any GPU run, any measured memory or speed, and any quality result on Qwen3. Our adapter-state recipe and BF16 embedding are assumptions. The paper's quality results are on LLaMA models. Next: from pairs of votes to a score (lesson 8.9).</p>`,
    ],
    callout: { kind: 'tip', text: `Add it up on paper first: ${b4} linears, BF16 rest, adapter state, then room for activations.` },
    changes: [['+', 'a fine-tune that fits one card, on paper']], metrics: chips('QLoRA vs full', `${G(m8.qlora)} v ${G(m8.full)}`, 'our arithmetic'),
    scene: () => tableCard('Memory, before activations', [['model', 14, 'start'], ['full', 190, 'end'], ['LoRA', 300, 'end'], ['QLoRA', 406, 'end']],
      s.sizes.map((m) => [m.name, G(m.full), G(m.lora), G(m.qlora)]), 'QLoRA is the smallest', -1),
  },
];

export const lesson = {
  id: 't8-qlora', number: '8.8', track: 'Track 8: Post-training', section: 'Lessons',
  title: 'QLoRA',
  summary: `How a ${b4} frozen base, NormalFloat levels, double quantization and paged optimizers let a LoRA adapter train on one card, with the memory added up for Qwen3-8B and Qwen3-32B.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '8.9 From votes to a score', nextHref: '#/8.9/1',
  metrics: [{ key: 'what', label: 'Idea' }, { key: 'number', label: 'Number' }, { key: 'gives', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Where full fine-tuning and LoRA spend memory', step: 2 },
    { text: 'How a base is stored in four bits', step: 4 },
    { text: 'What NF4, double quantization and paging each do', step: 5 },
    { text: 'How to add up QLoRA memory for a model', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t8-qlora.py', import.meta.url), 'Counts the memory of full fine-tuning, LoRA and QLoRA for two Qwen3 models, and block-quantizes made-up weights with NF4 levels and an even grid. Change the rank, the block size or the outlier and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t8-qlora/math.js'),
  },
};
