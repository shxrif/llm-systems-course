// Lesson 3.9: 6ND, counting training FLOPs. Every fact comes from ./math.js; no number is typed here
// (tests/check-t3-6nd-counting-training.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, QW, CTX, RUN, CHIN, TOY, PALM, MIXTRAL,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, times, pct, bn, gf, f1, f2,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), t = s.toy;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (idea, number, gives) => ({ idea: metric(idea, 'the idea'), number: metric(number, 'the number'), gives: metric(gives, 'what you get') });
const two = [['item', 14, 'start'], ['value', 406, 'end']];
const three = [['context', 14, 'start'], ['attention share', 250, 'end'], ['rule ÷ exact', 406, 'end']];
const tflops = (x) => `${x.toFixed(1)} teraFLOPs`;

const steps = [
  {
    short: 'The rule', chapter: 'problem', title: 'One line to price a training run',
    body: [
      `<p>Before you train, you want one number: how much arithmetic the run needs. A <b>FLOP</b> is one floating-point operation, one add or one multiply. Labs use a one-line rule: ${raw(FORMULA.rule)}, shortened to <b>${FORMULA.nd}</b>. N is the number of parameters (the learned numbers in the model) and D is the number of training tokens.</p>`,
      `<p>Kaplan et al. give the six a reason: "${say('kaplanFactor')}". We ask where it comes from, and when it is wrong.</p>`,
      `<p>We follow Qwen3-8B, the model of the earlier lessons, and price a small run on one H100. No GPU runs here: every number is our arithmetic on the model's config file and on published papers.</p>`,
    ],
    callout: { kind: 'insight', text: 'The rule counts matmul work: six FLOPs per weight per token, forward and backward together.' },
    changes: [['+', 'one line: six × N × D']], metrics: chips(FORMULA.nd, `${bn(s.c.total)} parameters`, `${f1(s.run.ruleExa)} exaFLOPs`),
    scene: () => tableCard('The rule on Qwen3-8B (our arithmetic)', two, [
      ['parameters N', fmtInt(s.c.total)],
      ['tokens D (our pick)', fmtInt(RUN.tokens)],
      ['six × N × D', `${f1(s.run.ruleExa)} exaFLOPs`],
    ], 'one line prices a run', 2),
  },
  {
    short: 'Two per weight', chapter: 'concept', title: 'A matmul costs two FLOPs per weight',
    body: [
      `<p>A <b>matmul</b> (matrix multiply) is what a layer does to a token: each weight is multiplied by a number from the token, and the products are added up. That is ${FORMULA.perWeight}. Kaplan et al.: "${say('kaplanTwo')}".</p>`,
      `<p>So the forward pass over one token costs ${FORMULA.fwd}, and with the backward pass the total is more. PaLM's paper writes "${say('palmSix')}".</p>`,
      `<p>We checked this by counting. Our tiny net (${t.n} weights, ${TOY.tokens} tokens, fixed random whole numbers) runs its two matmuls in plain Python and JavaScript and adds two FLOPs per multiply-add. The counted forward pass is ${fmtInt(t.forward)} FLOPs, and ${fmtInt(t.n)} weights × ${TOY.tokens} tokens × two gives ${fmtInt(t.twoNB)}.</p>`,
    ],
    callout: { kind: 'tip', text: 'Forward pass: two FLOPs per weight per token.' },
    changes: [['+', `forward = ${FORMULA.fwd} per token`]], metrics: chips('multiply + add', `${fmtInt(t.forward)} FLOPs counted`, 'two per weight'),
    scene: () => tableCard('Counted forward pass, tiny net', two, [
      ['weights', fmtInt(t.n)],
      ['tokens', fmtInt(TOY.tokens)],
      ['counted FLOPs', fmtInt(t.forward)],
      ['weights × tokens × two', fmtInt(t.twoNB)],
    ], 'two per weight', 2),
  },
  {
    short: 'Backward', chapter: 'concept', title: 'The backward pass costs twice the forward pass',
    body: [
      `<p>Training also needs gradients (how the loss changes when a number changes). For one matmul that is two more matmuls, each as big as the forward one: one for the gradient of the layer's input, so it can flow to the layer before, and one for the gradient of its weights. PaLM: "${say('palmTwoMatmuls')}".</p>`,
      `<p>Megatron-LM's paper says the same: "${say('megaBack')}" The Chinchilla authors write: "${say('chinBack')}".</p>`,
      `<p>In our tiny net the backward pass, with the input gradient, counts ${fmtInt(t.backwardWithInput)} FLOPs: exactly twice the forward ${fmtInt(t.forward)}.</p>`,
    ],
    callout: { kind: 'insight', text: 'Backward = input gradient + weight gradient: two matmuls for every forward one.' },
    changes: [['+', `backward = ${FORMULA.bwd} per token`]], metrics: chips('two matmuls', `${fmtInt(t.backwardWithInput)} FLOPs counted`, 'twice the forward'),
    scene: () => barsCard('Counted FLOPs, tiny net', [
      { label: 'forward', v: t.forward, text: fmtInt(t.forward), color: COL.hit },
      { label: 'backward', v: t.backwardWithInput, text: fmtInt(t.backwardWithInput), color: COL.changed },
    ], 'backward is twice'),
  },
  {
    short: 'Six', chapter: 'concept', title: 'Forward plus backward is six',
    body: [
      `<p>Add them: ${FORMULA.fwd} forward and ${FORMULA.bwd} backward make ${FORMULA.six} per token. Multiply by the D tokens of the run and you have ${FORMULA.nd}. In the tiny net: forward ${fmtInt(t.forward)} plus backward ${fmtInt(t.backwardWithInput)} is ${fmtInt(t.totalWithInput)}, and six × ${fmtInt(t.n)} × ${TOY.tokens} is ${fmtInt(t.six)}. The same.</p>`,
      `<p>There is one small catch in the tiny net. Its data (the input) needs no gradient, so the first layer skips its input-gradient matmul and the count is ${fmtInt(t.total)}, not ${fmtInt(t.six)}. Our reading: in a real transformer the first matmul sits after the embedding lookup, whose output does need a gradient (it flows into the embedding table), so every layer pays the full six.</p>`,
      `<p>The count includes only matmuls. Adds, activations, norms and softmax are not counted: they cost far less arithmetic, though they can take real time (lesson 3.5).</p>`,
    ],
    callout: { kind: 'warn', text: 'Six is exact only for weights whose input gradient is also computed; skipped matmuls lower it.' },
    changes: [['+', `${FORMULA.fwd} + ${FORMULA.bwd} = ${FORMULA.six}`]], metrics: chips('forward + backward', `${fmtInt(t.six)} FLOPs`, 'the rule, counted'),
    scene: () => tableCard('Counted FLOPs, tiny net', two, [
      ['forward', fmtInt(t.forward)],
      ['backward, no input gradient', fmtInt(t.backward)],
      ['backward, with it', fmtInt(t.backwardWithInput)],
      ['six × weights × tokens', fmtInt(t.six)],
    ], 'counted, not assumed', 3),
  },
  {
    short: 'Which N', chapter: 'concept', title: 'Which N? Count Qwen3-8B from its config',
    body: [
      `<p>N is not always "the number in the model's name". Kaplan et al. count N "${say('kaplanNonEmbed')}". What matters is which weights are multiplied by every token.</p>`,
      `<p>From Qwen3-8B's config file: one layer has ${EXPR.layer} matrix weights (the query, key, value and output matrices, then three in the feed-forward block), over ${QW.L} layers. The input embedding table (${EXPR.embed} numbers) is looked up, not multiplied. The output matrix, same size here, is multiplied: Megatron-LM's paper: "${say('megaLogit')}".</p>`,
      `<p>Our arithmetic: all parameters are ${bn(s.c.total)} (the model's index file gives the same count from its byte total ÷ ${QW.bytesPer}). The matmul weights are ${bn(s.c.mm)}. Six × all overshoots by ${pct(s.overPct)}. Six × layers only undershoots by ${pct(s.underPct)}.</p>`,
    ],
    callout: { kind: 'tip', text: 'Say which N you used: all parameters, layers only, or the matmul weights.' },
    changes: [['~', 'N = the weights every token multiplies']], metrics: chips('three counts of N', `${bn(s.c.mm)} matmul weights`, `${pct(s.overPct)} over, ${pct(s.underPct)} under`),
    scene: () => tableCard('Qwen3-8B parameters (our arithmetic)', two, [
      ['all parameters', bn(s.c.total)],
      ['input table (looked up)', bn(s.c.embed)],
      ['output matrix (multiplied)', bn(s.c.head)],
      ['matmul weights', bn(s.c.mm)],
    ], 'N is a choice', 3),
  },
  {
    short: 'Attention', chapter: 'concept', title: 'The part the rule leaves out: attention',
    body: [
      `<p>Attention compares each token with the tokens before it. That costs arithmetic that grows with the context length, not with the weights. PaLM: "${say('palmAttn')}". Per token, forward and backward: ${raw(FORMULA.attn)}, with L layers, H heads, Q the size of one head and T the length of the sequence.</p>`,
      `<p>For Qwen3-8B, H × Q is ${fmtInt(QW.heads * QW.hd)}. At ${fmtInt(RUN.T)} tokens the attention part is ${gf(s.run.attnFlops)} on top of ${gf(s.six.mm)} for the weights. It equals the weight part at ${fmtInt(s.cross)} tokens: ${raw(EXPR.cross)}.</p>`,
      `<p>Our reading: PaLM counts every token against the full length T. A causal mask lets a token see only earlier ones, so this is a simple full count, not the minimum work. Even so, past a few thousand tokens the plain rule drifts: at ${fmtInt(CTX[1])} tokens it is ${pct(s.rows[1].low, 0)} too low, at ${fmtInt(CTX[2])} (the config's longest) ${pct(s.rows[2].low, 0)} too low.</p>`,
      `<p>Doubling the length does not double the cost of a token. From ${fmtInt(RUN.T)} to ${fmtInt(CTX[1])} tokens only the attention part doubles, to ${gf(s.rows[1].attn)}. A token goes from ${gf(s.run.f)} to ${gf(s.rows[1].exact)}, ${pct(s.longer.more, 0)} more (our arithmetic).</p>`,
    ],
    callout: { kind: 'warn', text: 'For long sequences, add the attention term; six × N alone undercounts.' },
    changes: [['+', 'attention term: grows with context']], metrics: chips('attention', `${fmtInt(s.cross)} tokens: equal`, 'drifts at long context'),
    scene: () => tableCard('Qwen3-8B per token (our arithmetic)', three, s.rows.map((r) => [`${fmtInt(r.T)} tokens`, pct(r.share, 0), times(r.ratioAll)]), 'attention grows with context', 2),
  },
  {
    short: 'How close', chapter: 'concept', title: 'How close is the rule? Chinchilla checked',
    body: [
      `<p>The Chinchilla authors counted FLOPs layer by layer for six model sizes (their count has a final logits term too) and compared it with the rule, per training sequence. The ratio of their count to six × N × D runs from ${f2(s.chin.min)} to ${f2(s.chin.max)}. Their words: "${say('chinSmall')}"</p>`,
      `<p>Our reading: for their six models the rule is good to about ${pct(s.chin.maxOver, 0)}. The over- and undercount of N can also cancel: for Qwen3-8B at ${fmtInt(CTX[0])} tokens, six × all parameters is within ${pct(s.rows[0].dev, 1)} of the full count, by luck, not by design.</p>`,
      `<p>Megatron-LM's paper calls its own count "${say('megaLower')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'For a dense model and a short context, the rule is good for a first price; check it before you quote it.' },
    changes: [['+', `Chinchilla's check: ${f2(s.chin.min)} to ${f2(s.chin.max)}`]], metrics: chips('a published check', `${f2(s.chin.min)} to ${f2(s.chin.max)}`, 'within about a tenth'),
    scene: () => barsCard('Their count ÷ six × N × D', CHIN.map((x) => ({ label: `${x.n}${x.u}`, v: x.ratio, text: f2(x.ratio), color: COL.hit })), 'close for short contexts', 330),
  },
  {
    short: 'Model vs hardware', chapter: 'concept', title: 'Model FLOPs and hardware FLOPs',
    body: [
      `<p>The rule counts the work the maths needs: <b>model FLOPs</b>. The chip may do more. With <b>activation recompute</b> (throwing activations away in the forward pass and recomputing them in the backward pass to save memory, lesson 3.4) each layer's forward pass runs again. Megatron-LM: "${say('megaRecompute')}".</p>`,
      `<p>Those extra FLOPs are <b>hardware FLOPs</b>. PaLM: "${say('palmTradeoff')}", and its efficiency measure, MFU (lesson 3.10), counts against a maximum that "${say('palmRemat')}". For the same PaLM 540B run it reports "${say('palmUtil')}". Our arithmetic: ${PALM.hfu} ÷ ${PALM.mfu}, a ratio of ${times(s.palm.ratio)}.</p>`,
      `<p>Our arithmetic for Qwen3-8B at ${fmtInt(RUN.T)} tokens with full recompute: each layer's forward pass runs four times in all, the output matrix is not recomputed. That is ${gf(s.hw.hardware)} per token of hardware FLOPs against ${gf(s.hw.model)} of model FLOPs, ${times(s.hw.ratio)}. The rule ${FORMULA.nd} stays the model count; lesson 3.10 divides by it.</p>`,
    ],
    callout: { kind: 'warn', text: `Recompute adds hardware FLOPs; it does not change the model count, and it does not make ${FORMULA.nd} an overcount.` },
    changes: [['+', 'model FLOPs vs hardware FLOPs']], metrics: chips('recompute', `${times(s.hw.ratio)} the model FLOPs`, 'two counts, one run'),
    scene: () => barsCard('Per token, full recompute (our count)', [
      { label: 'model', v: s.hw.model, text: gf(s.hw.model), color: COL.hit },
      { label: 'hardware', v: s.hw.hardware, text: gf(s.hw.hardware), color: COL.changed },
    ], 'two counts, same run', 330),
  },
  {
    short: 'Other cases', chapter: 'concept', title: 'When N is not "all the weights"',
    body: [
      `<p>The rule counts weights that do work for the token. Our reading of the matmul rule, not measured here, gives four more cases.</p>`,
      `<p><b>Mixture of experts</b> (lesson 2.15): a token meets only the experts the router picks, so N is the active parameters, not the total. <b>Frozen weights</b>, as in LoRA fine-tuning: no weight-gradient matmul for them, which saves a third of the six; the input-gradient matmul still runs, so a frozen weight costs four (two forward, two backward), not six.</p>`,
      `<p><b>Tied embeddings</b> (the same table is looked up and multiplied): count it once, as the output matrix. <b>Inference</b>: the forward pass only, ${FORMULA.fwd} per token (lesson 3.2 counts the bytes). In every case, write down which matmuls you counted.</p>`,
      `<p>How wrong can the total be? Take Mixtral 8x7B, a mixture of ${MIXTRAL.experts} experts per layer where the router picks ${MIXTRAL.picked} for each token. Its paper: "${say('mixActive')}". From its config we count ${bn(s.mix.stored)} stored and ${bn(s.mix.active)} active. For ${s.mix.trillions} trillion training tokens (our assumption; the paper gives no number), six × active × tokens is ${fmtInt(s.mix.right)} thousand exaFLOPs. With the stored count it would read ${fmtInt(s.mix.wrong)} thousand, ${times(s.mix.over, 1)} the right figure. (Both counts still include the input table, which is looked up; step five's rule takes it out, and the active count drops by ${pct(s.mix.tableShare, 0)}.) The routers themselves hold ${f1(s.mix.routersM)} million weights, ${pct(s.mix.routerShare, 3)} of the active ones, so you can ignore them.</p>`,
    ],
    callout: { kind: 'tip', text: 'Count the weights that do work for each token, matmul by matmul.' },
    changes: [['~', 'N = active or trained weights']], metrics: chips('who works', 'active, not total', 'count by matmul'),
    scene: () => textCard('When to change N', [
      'mixture of experts: active experts only',
      'frozen weights: no weight-gradient matmul',
      'tied embeddings: count the table once',
      'inference: forward pass only',
    ], 'count the work, not the name'),
  },
  {
    short: 'One H100', chapter: 'concept', title: 'From FLOPs to time on one H100',
    body: [
      `<p>The H100 SXM page lists "${say('bf16Row')}" in its BF16 row, with the footnote "${say('star')}". NVIDIA's Hopper article: "${say('sparsityDouble')}". Our reading: the dense rate is half the starred number: ${EXPR.peak} = ${tflops(s.run.peakT)}.</p>`,
      `<p>One token of Qwen3-8B at ${fmtInt(RUN.T)} tokens of context costs ${gf(s.run.f)} (weights plus attention). At peak the card could do at most ${fmtInt(s.run.tps)} tokens a second. Our small run of ${fmtInt(RUN.tokens)} tokens is ${f1(s.run.exa)} exaFLOPs, ${f1(s.run.hours)} hours at peak.</p>`,
      `<p>That is a <b>floor</b> by our model: no real run is faster, and real runs reach a fraction of peak (lesson 3.10). Also, training Qwen3-8B with Adam would not fit in one card's memory (lesson 3.3), so this is arithmetic, not a plan.</p>`,
    ],
    callout: { kind: 'tip', text: 'Time at peak is a floor; divide by your real utilisation to get a forecast.' },
    changes: [['+', `floor: ${f1(s.run.hours)} hours`]], metrics: chips('FLOPs ÷ peak', `${f1(s.run.hours)} hours`, 'a floor by our model'),
    scene: () => tableCard('One H100, dense BF16 (a floor)', two, [
      ['per token', gf(s.run.f)],
      ['peak rate', tflops(s.run.peakT)],
      ['tokens per second, at most', fmtInt(s.run.tps)],
      [`time for ${fmtInt(RUN.tokens)} tokens`, `${f1(s.run.hours)} hours`],
    ], 'a floor by our model', 3),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'When to trust six × N × D',
    body: [
      `<p>The six is two for the forward pass plus four for the backward pass, per weight per token, from two extra matmuls. Trust it for a first price of a dense model on a short context. Check it when N is unclear (embeddings, mixture of experts, frozen weights), when the sequence is long, and when someone quotes hardware FLOPs.</p>`,
      `<p>For Qwen3-8B we got: ${bn(s.c.total)} parameters, ${bn(s.c.mm)} matmul weights, ${gf(s.run.f)} per token at ${fmtInt(RUN.T)} tokens, and ${f1(s.run.hours)} hours per ${fmtInt(RUN.tokens)} tokens at the datasheet's peak.</p>`,
      `<p>Next: how much of that peak a real run reaches, and how to count it honestly (lesson 3.10).</p>`,
    ],
    callout: { kind: 'tip', text: 'Name N, add attention for long contexts, keep model and hardware FLOPs apart, and call peak time a floor.' },
    changes: [['+', 'rule, N, attention, recompute, floor']], metrics: chips('all of it', 'six per weight', 'a first price'),
    scene: () => textCard('Counting training FLOPs', [
      'two forward, four backward: six per weight',
      'N = the weights each token multiplies',
      'long context: add the attention term',
      'recompute: hardware FLOPs, not model FLOPs',
    ], 'six per weight per token'),
  },
];

export const lesson = {
  id: 't3-6nd-counting-training', number: '3.9', track: 'Track 3: One GPU', section: 'Lessons',
  title: '6ND: counting training FLOPs',
  summary: `Where six FLOPs per parameter per token come from, counted in a tiny net, checked against papers, and what it misses for Qwen3-8B: embeddings, attention at long context, recompute.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '3.10 MFU', nextHref: '#/3.10/1',
  metrics: [{ key: 'idea', label: 'Idea' }, { key: 'number', label: 'Number' }, { key: 'gives', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Where two, four and six come from', step: 4 },
    { text: 'Which N to use for Qwen3-8B', step: 5 },
    { text: 'What the rule misses: attention and recompute', step: 6 },
    { text: 'Turn FLOPs into time on one H100', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t3-6nd-counting-training.py', import.meta.url), 'Qwen3-8B parameters from its config, the cost of one token with attention, the time on one H100 at peak, and a tiny net whose FLOPs are counted matmul by matmul. Change the context, the token count or the net\'s size and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t3-6nd-counting-training/math.js'),
  },
};
