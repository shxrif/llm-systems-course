// Lesson 7.7: setting the learning rate at scale. Every fact comes from ./math.js; no number is typed here
// (tests/check-t7-setting-learning-rate.mjs fails if one is).
import {
  story, quiz, say, COST, EXPR, FORMULA, CMD, SOURCES, CHECKED, WORK, DEEPER, fmtInt, pct, pc, times, f1, f6, lr,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const [d7, d67] = s.ds;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (rule, needs, gives) => ({ rule: metric(rule, 'the rule'), needs: metric(needs, 'what it needs'), gives: metric(gives, 'what you get') });
const [w1, w2, w3] = s.widths;

const steps = [
  {
    short: 'Sweep', chapter: 'problem', title: 'A learning rate you cannot sweep',
    body: [
      `<p>The <b>learning rate</b> is the size of each step the optimizer takes when it changes the weights. Too high and the loss blows up. Too low and training crawls. The usual cure is a <b>sweep</b>: train the same model with several values and keep the best.</p>`,
      `<p>A sweep is fine for a small model. For the big one it is not: "${say('smolSweeps')}" (Smol playbook). The same playbook warns that the "${say('smolDuration')}", so a short test does not settle a long run.</p>`,
      `<p>So the question of this lesson: how do you carry a setting from a small model to a big one? Our running example is a small <b>proxy</b> (${s.proxy}) and a big <b>target</b> (${s.target}). We borrow only their shapes from their config files. Nothing here says they were trained with the rules below, and nothing is a GPU run.</p>`,
    ],
    callout: { kind: 'insight', text: 'Tune where it is cheap, set where it is expensive. The whole lesson is about when that is allowed.' },
    changes: [['+', 'a proxy and a target']], metrics: chips('—', 'a small model', 'a rate for the big one'),
    scene: () => textCard('The problem', [
      `proxy: ${s.proxy}`,
      `target: ${s.target}`,
      'sweep on the proxy: cheap',
      'sweep on the target: too dear',
    ], 'carry a rate across'),
  },
  {
    short: 'Width', chapter: 'concept', title: 'In the usual setup the best rate moves with width',
    body: [
      `<p><b>Width</b> is the length of the vector each token carries through the model (the <code>hidden_size</code> in a config file). ${s.proxy} has width ${s.proxyW}; ${s.target} has width ${s.targetW}, ${s.ratio} times as much. The feed-forward layer is ${s.ffnRatio} times as wide too (${s.ffnProxy} against ${s.ffnTarget}).</p>`,
      `<p>The <b>standard parametrization</b> (SP) is the default way frameworks set initial weights and per-layer learning rates. Yang et al. trained Transformers of several widths and show in ${s.refs.figure} (Transformers trained with Adam) that, in SP, "${say('yangWidths')}". Their account of why: "${say('yangSP')}".</p>`,
      `<p>So a rate that was best at the narrow width is not best at the wide one, and nothing in SP says by how much (our reading of the paper).</p>`,
    ],
    callout: { kind: 'warn', text: 'In the default setup, a learning rate does not carry across widths.' },
    changes: [['-', 'copying the rate unchanged']], metrics: chips('SP: no rule', 'a sweep per width', 'a drifting optimum'),
    scene: () => tableCard('Shapes from the config files', [['', 14, 'start'], ['width', 250, 'end'], ['feed-forward', 406, 'end']], [
      [s.proxy, String(s.proxyW), String(s.ffnProxy)],
      [s.target, String(s.targetW), String(s.ffnTarget)],
      ['ratio', times(s.ratio, 0), times(s.ffnRatio, 0)],
    ], 'both grow together', 2),
  },
  {
    short: 'muP idea', chapter: 'concept', title: 'The maximal update idea',
    body: [
      `<p>Yang et al. propose a different setup, the <b>maximal update parametrization</b> (μP). Its aim, in the authors' words: "${say('yangMup')}". The initial weights and per-layer learning rates are set by width so that no layer lags behind or races ahead as the model gets wider.</p>`,
      `<p>That gives a recipe they call <b>μTransfer</b>: build the target in μP, then "${say('yangTransfer')}". A <b>hyperparameter</b> (HP) is any setting you choose before training, the learning rate included.</p>`,
      `<p>Two parts of the claim are worth keeping apart. The rule is derived on theory, and the transfer is tested on real runs. Both are in the paper, and the next steps use the rule first and the tests after.</p>`,
    ],
    callout: { kind: 'insight', text: 'μP does not pick the best rate. It makes the best rate the same at every width, so you can find it once.' },
    changes: [['+', 'μP: one best rate for all widths']], metrics: chips('μP per layer', 'building in μP', 'transfer by width'),
    scene: () => textCard('μTransfer in three steps', [
      'build the target in μP',
      'sweep a narrow proxy',
      'copy the best settings across',
    ], 'tune once, copy'),
  },
  {
    short: 'Adam rule', chapter: 'concept', title: 'The rule for Adam: hidden matrices go as one over width',
    body: [
      `<p>Adam is a common optimizer for language models, and the paper has a rules table for it. The Adam row is written out in ${s.refs.rulesTable}, an equivalent form of the main rules table (${s.refs.mainTable}), and it sorts weights into three kinds. <b>Input weights</b> and <b>biases</b>, and <b>output weights</b>, have only one side that grows with width. The paper calls these "vector-like" and groups them; its sentence, cut from the middle, reads "${say('yangVector')}". <b>Hidden weights</b> are matrices where both sides grow with width.</p>`,
      `<p>For Adam, the rules table gives the hidden weights a learning rate that goes as one over <b>fan-in</b> (the number of inputs the layer sums over, which is the width for the matrices that read the hidden vector). The other rows keep a constant rate. In words: ${raw(EXPR.hidden)} (our reading of ${s.refs.rulesTable}).</p>`,
      `<p>Transformers need one more change in μP: attention logits are scaled by one over the head size d, where the usual rule uses one over the square root of d. The paper lists this as part of its Transformer setup.</p>`,
    ],
    callout: { kind: 'tip', text: 'Do not type the factor into a config before you know which weights it applies to: hidden matrices only.' },
    changes: [['~', 'hidden matrices scale; the rest stay']], metrics: chips('hidden: ÷ width', 'know the weight kinds', 'one base rate'),
    scene: () => tableCard('Adam learning rate, μP', [['weight kind', 14, 'start'], [s.proxy, 250, 'end'], [s.target, 406, 'end']], [
      ['hidden matrices', lr(w1.hidden), lr(w3.hidden)],
      ['input weights', lr(w1.other), lr(w3.other)],
      ['output weights', lr(w1.other), lr(w3.other)],
    ], 'hidden ones shrink', 0),
  },
  {
    short: 'Our example', chapter: 'concept', title: 'Our example: from the proxy to the target',
    body: [
      `<p>Say a sweep on the proxy found the best hidden-matrix rate ${lr(s.base)} (a made-up number). Width goes from ${s.proxyW} to ${s.targetW}, so under μP with Adam the hidden-matrix rate becomes ${lr(s.base)} ÷ ${s.ratio} = ${lr(s.hiddenLR)}. The input and output rates stay at ${lr(s.base)} (our arithmetic). The Python cell prints this for three widths.</p>`,
      `<p>Two cautions. First, we borrow ${s.proxy} and ${s.target} only for their shapes; the config files do not say they were trained in μP, and we do not claim it. The factor ${s.ratio} applies only to a model built the μP way.</p>`,
      `<p>Second, a study note we checked says a rate of ${lr(s.note.base)} at width ${s.note.from} becomes ${lr(s.note.lr)} at width ${s.note.to} (factor ${s.note.factor}), and that in the standard setup the larger model "diverges". The factor is the same rule, for hidden matrices in μP. We found no source for the divergence claim; the paper shows the best rate drifting with width in SP, not a failure at a particular size.</p>`,
    ],
    callout: { kind: 'warn', text: 'A width factor is the rule for a model built in μP. It is not a patch for a model trained the default way.' },
    changes: [['+', 'hidden rate: base ÷ width ratio']], metrics: chips(`÷ ${s.ratio}`, 'a proxy base rate', lr(s.hiddenLR)),
    scene: () => barsCard('Hidden-matrix rate by width', s.widths.map((w, i) => ({ label: `width ${w.width}`, v: w.hidden, text: lr(w.hidden), color: i === 2 ? COL.hit : COL.changed })), 'shrinks with width'),
  },
  {
    short: 'What moves', chapter: 'concept', title: 'What transfers, and what does not',
    body: [
      `<p>The paper's summary (${s.refs.oneTable}) lists what carries over. Optimizer settings such as the learning rate, the initial weight size and per-layer multipliers do. The settings that mainly control regularization, such as dropout and weight decay, do not. It also lists what you can transfer <i>across</i>: width, and with a star depth, batch size, training time and sequence length. The star means: "${say('yangStar')}".</p>`,
      `<p>There are conditions. The authors write: "${say('yangMin')}". Our reading: below those sizes the claim is not tested, so our proxy should not be smaller.</p>`,
      `<p>And caveats remain. In their ${s.refs.section}: "${say('yangInit')}". Their advice in practice is to leave that one fixed and tune the others.</p>`,
    ],
    callout: { kind: 'insight', text: 'Transfer holds for a list of settings, across a list of sizes, above a minimum size. Outside the list, sweep.' },
    changes: [['+', 'learning rate, init and multipliers transfer'], ['-', 'regularization does not']], metrics: chips('a list, not all', 'a minimum proxy size', 'width first'),
    scene: () => textCard('What μTransfer covers', [
      'transfers: learning rate, init, multipliers',
      'does not: dropout, weight decay',
      'across: width (theory and tests)',
      'starred: depth, batch, steps, length',
    ], 'a list, not everything'),
  },
  {
    short: 'Cost', chapter: 'concept', title: 'What the search cost them',
    body: [
      `<p>The authors report one large case: ${s.names.gpt} with ${s.names.gptSize} parameters, tuned on a ${s.names.proxySize}-parameter proxy. They write that this was done "${say('yangCost')}".</p>`,
      `<p>The paper's terms, in plain words: the proxy has ${fmtInt(COST.proxyParams / 1e6)} million parameters and the target ${f1(COST.targetParams / 1e9)} billion. A short search trains each trial on ${fmtInt(COST.shortTokens / 1e9)} billion tokens, with ${fmtInt(COST.shortTrials)} random trials. A longer search uses ${fmtInt(COST.longTokens / 1e9)} billion tokens and ${fmtInt(COST.longTrials)} trials. The target trains on ${fmtInt(COST.targetTokens / 1e9)} billion tokens. Putting those into ${raw(EXPR.cost)} gives ${pc(s.cost.pct, 1)} (our arithmetic, over ${fmtInt(s.cost.tuneRuns)} random-search runs). The paper rounds it to about ${s.cost.paper}. This is the authors' report of their own experiment, in their setup (Transformers, random search); we did not rerun it.</p>`,
      `<p>The reason it is cheap: every search run costs only the proxy's size, a small fraction of the target's, and the target is trained once.</p>`,
    ],
    callout: { kind: 'tip', text: 'Cost the search before you start: it is one line of arithmetic.' },
    changes: [['+', 'a cost line for the search']], metrics: chips('proxy sweeps', 'many cheap runs', pc(s.cost.pct, 1)),
    scene: () => barsCard('Tuning against pretraining', [
      { label: 'tuning', v: s.cost.ratio, text: pc(s.cost.pct, 1), color: COL.hit },
      { label: 'pretraining', v: s.cost.whole, text: pct(s.cost.whole, 0), color: COL.changed },
    ], 'a small share'),
  },
  {
    short: 'Batch', chapter: 'concept', title: 'The batch size moves the best rate too',
    body: [
      `<p>The <b>batch size</b> is how many examples (or tokens) feed one update. Two rules of thumb say how to rescale the learning rate when you multiply the batch size by k. The linear rule, from Goyal et al.: "${say('goyalRule')}". They used it for ResNet-50 on images with SGD: their system "${say('goyalSetup')}".</p>`,
      `<p>For Adam-style optimizers the Smol playbook says: "${say('smolSqrt')}". Starting from ${lr(s.base)} with the batch multiplied by ${s.batch.k}: linear gives ${lr(s.batch.linear)}, square root gives ${lr(s.batch.sqrt)} (our arithmetic with ${raw(FORMULA.lin)} and ${raw(FORMULA.sqrt)}).</p>`,
      `<p>Our reading: these rules do not sit easily with the μP paper, which lists batch size among the things the rate transfers across (starred: tested on Transformers only). We cannot say which holds for your run. The Smol playbook's own advice is to branch and compare loss curves.</p>`,
    ],
    callout: { kind: 'warn', text: 'Two rules, two answers. Check by a short branch run, not by trusting a rule.' },
    changes: [['~', 'rescale the rate with the batch, then check']], metrics: chips('linear or root', 'a base rate', `${lr(s.batch.sqrt)} to ${lr(s.batch.linear)}`),
    scene: () => barsCard(`Rate after batch × ${s.batch.k}`, [
      { label: 'unchanged', v: s.base, text: lr(s.base), color: COL.mixed },
      { label: 'square root', v: s.batch.sqrt, text: lr(s.batch.sqrt), color: COL.hit },
      { label: 'linear', v: s.batch.linear, text: lr(s.batch.linear), color: COL.changed },
    ], 'two rules, two rates'),
  },
  {
    short: 'A law', chapter: 'concept', title: 'A fitted law for learning rate against compute',
    body: [
      `<p>A second route skips width and fits the learning rate against the compute budget. The DeepSeek LLM team write: "${say('dsModel')}". Compute here is ${raw(EXPR.flops)}. M counts the FLOPs per token outside the embedding layer, and they call this form "${say('dsC')}". The fitted laws are ${raw(FORMULA.lr)} and ${raw(FORMULA.batch)}. They also note that, as observed, "${say('dsFixed')}", so they re-examined only batch size and learning rate.</p>`,
      `<p>We checked it on the two models in their table. We took the layer count, width and context length of ${d7.name} and ${d67.name} from their table, and the same token count for both. Then the law gives ${f6(d7.lrPred)} against the published ${f6(d7.lrPub)}, and ${f6(d67.lrPred)} against ${f6(d67.lrPub)} (our arithmetic). For the batch size we read the fit as tokens (our reading), since only that unit lands near the table: ${f1(d7.bPredM)} million against ${f1(d7.bPubM)} million, and ${f1(d67.bPredM)} million against ${f1(d67.bPubM)} million.</p>`,
      `<p>A tenfold rise in compute shrinks the fitted learning rate to ${s.tenfold.lrFactor.toFixed(3)} of its value and grows the batch ${s.tenfold.bFactor.toFixed(2)} times.</p>`,
    ],
    callout: { kind: 'insight', text: 'Bigger runs want a smaller learning rate and a bigger batch. The law says how much, for their data and setup.' },
    changes: [['+', 'learning rate and batch from compute']], metrics: chips('a power law in compute', 'a compute budget', `${f6(d7.lrPred)} fitted`),
    scene: () => tableCard('Fitted against published (rate)', [['model', 14, 'start'], ['fitted', 270, 'end'], ['published', 406, 'end']], [
      [d7.name, f6(d7.lrPred), f6(d7.lrPub)],
      [d67.name, f6(d67.lrPred), f6(d67.lrPub)],
    ], `${pc(d7.lrErrPct, 1)} and ${pc(d67.lrErrPct, 1)} off`, 0),
  },
  {
    short: 'Limits', chapter: 'concept', title: 'Where each method stops',
    body: [
      `<p>The authors of the law mark its limit themselves: "${say('dsLimit')}". And: "${say('dsAlloc')}". The fit is for their data, model family and schedule. Our check above only shows it reproduces their own two choices, not that it holds for yours.</p>`,
      `<p>μP has its own limits, listed in the step on what transfers: a minimum proxy size, a list of settings, and caveats for depth. The Smol playbook mentions μP only as one initialization scheme some models use, and as a topic left for further ablations.</p>`,
      `<p>Our reading: the two methods answer different questions. μP asks "what stays the same when I make the model wider?" The fitted law asks "what should the rate be at this compute budget?" You can use both, and still check with a short sweep at the target.</p>`,
    ],
    callout: { kind: 'warn', text: 'A rule fitted on someone else\'s setup is a starting point for a short sweep, not a final value.' },
    changes: [['~', 'treat the output as a start']], metrics: chips('two methods', 'their setup to match', 'a first guess'),
    scene: () => textCard('Two methods, two questions', [
      'μP: what stays when I widen?',
      'the law: what at this compute?',
      'both: a start, then a short sweep',
    ], 'start, then check'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'Setting the rate at scale: a short checklist',
    body: [
      `<p>If you can build in μP: sweep a proxy that is at least the minimum size the paper tested, copy the learning rate, scale the hidden matrices by the width ratio, and cost the search first. If you cannot, treat a copied rate as a guess and sweep at the target.</p>`,
      `<p>When you change the batch size, rescale the rate by a rule and confirm with a short branch run. When you want a first value from compute, use a fitted law only as a start, and say whose setup it was fitted on.</p>`,
      `<p>Next: how to design the small experiments that these choices rest on (lesson 7.8).</p>`,
    ],
    callout: { kind: 'tip', text: 'Tune small, copy by a rule, then check at the target.' },
    changes: [['+', 'a way to carry a rate to a big run']], metrics: chips('a rule, then a check', 'a proxy and a cost line', 'a first rate'),
    scene: () => textCard('Before you set the big run rate', [
      'proxy big enough, rule matched',
      'hidden matrices ÷ width ratio',
      'batch changed: branch and compare',
      'fitted law: a start, not an answer',
    ], 'copy, then check'),
  },
];

export const lesson = {
  id: 't7-setting-learning-rate', number: '7.7', track: 'Track 7: Scaling laws and research method', section: 'Lessons',
  title: 'Setting the learning rate at scale',
  summary: 'Why a learning rate does not carry from a small model to a big one by default, what the maximal update setup changes for Adam, what it cost in one large experiment, and how batch-size rules and a fitted law for compute fit in.',
  minutes: 15, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '7.8 Ablation design', nextHref: '#/7.8/1',
  metrics: [{ key: 'rule', label: 'Rule' }, { key: 'needs', label: 'Needs' }, { key: 'gives', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why the best rate moves with width', step: 2 },
    { text: 'The Adam rule for hidden matrices', step: 4 },
    { text: 'What transfers and what does not', step: 6 },
    { text: 'What the batch and compute rules say', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t7-setting-learning-rate.py', import.meta.url), 'The hidden-matrix rule for three widths, the tuning cost of the large experiment, the batch rules, and the fitted law checked on two published models. Change the base rate, the widths or the batch factor and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t7-setting-learning-rate/math.js'),
  },
};
