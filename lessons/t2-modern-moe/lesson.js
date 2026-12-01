// Lesson 2.17: modern MoE. Every fact comes from ./math.js; no number is typed here
// (tests/check-t2-modern-moe.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, DSV3, MIXTRAL, QWEN, TOY, GPU, PAPER_SPLIT, PILE, LOSS, LF, LF_SIZE, V3_RATE,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, fmtB, fmtGB, fmtBig, fmtSets, times, pct, f2, f3,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), ds = s.ds, cb = s.cb, main = s.main, none = s.none;
const metric = (v, sub) => ({ v, tone: '', sub });
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const lateTotal = main.lateLoad.reduce((t, v) => t + v, 0);

const steps = [
  {
    short: 'Three changes', chapter: 'problem', title: 'The plain MoE grew three new parts',
    body: [
      `<p>Lesson 2.15 showed the plain mixture of experts (MoE): many copies of the feed-forward block, called <b>experts</b>, and a <b>router</b> that picks a few per token. Memory follows the stored size and compute follows the used size. Open models since then keep that frame and change three things inside it: <b>fine-grained experts</b>, a <b>shared expert</b> and <b>loss-free balancing</b>.</p>`,
      `<p>Our running example is DeepSeek-V3, set beside Mixtral and Qwen3-30B-A3B from lesson 2.15. Its report says: "${say('v3Size')}" It also names the design: "${say('v3Arch')}"</p>`,
      `<p>Each step below checks one claim against the papers and the saved config files. Nothing here was run on a GPU. The code cell runs a small seeded router of our own, which shows the mechanism and not how a trained model behaves.</p>`,
    ],
    callout: { kind: 'insight', text: 'Three questions for any modern MoE: how small are the experts, is there an expert every token uses, and how is the load kept even?' },
    changes: [['+', 'fine-grained experts'], ['+', 'a shared expert'], ['+', 'loss-free balancing']], metrics: chips('inside each MoE layer', 'new design choices', 'same two sizes'),
    scene: () => barsCard('DeepSeek-V3, parameters (report)', [{ label: 'stored', v: DSV3.paperTotal, text: fmtB(DSV3.paperTotal, 0), color: COL.changed }, { label: 'used per token', v: DSV3.paperActive, text: fmtB(DSV3.paperActive, 0), color: COL.hit }], 'stored is not used'),
  },
  {
    short: 'Fine-grained', chapter: 'concept', title: 'Fine-grained: smaller experts, more of them',
    body: [
      `<p>The DeepSeekMoE paper starts from a standard MoE and cuts each expert into smaller ones: "${say('split')}" To keep the work per token level, more of the small ones are used: "${say('moreActive')}"</p>`,
      `<p>Why bother? The paper's argument is about choice: "${say('combo')}" Our arithmetic with its example: top-${PAPER_SPLIT.k} of ${PAPER_SPLIT.n} experts allows ${fmtBig(cb.before)} different sets. Cut each expert in ${PAPER_SPLIT.parts} and pick ${PAPER_SPLIT.k * PAPER_SPLIT.parts} of ${PAPER_SPLIT.n * PAPER_SPLIT.parts}, and it allows ${fmtBig(cb.after)}, about ${fmtBig(Math.round(s.comboX))} times as many (the paper prints the same count).</p>`,
      `<p>Real models sit at different points on this scale. One expert has ${fmtInt(s.mx.expert)} weights in Mixtral, ${fmtInt(s.qw.expert)} in Qwen3-30B-A3B and ${fmtInt(ds.expert)} in DeepSeek-V3 (three matrices each, from the configs). The paper's ablation on small models: "${say('fineAbl')}" Our reading: that is evidence from the authors' own small runs, not a law for every size.</p>`,
    ],
    callout: { kind: 'tip', text: 'Fine-grained means more, smaller experts and more picks per token. The expert width in config.json is the quickest sign of it.' },
    changes: [['~', 'big experts become small ones'], ['+', `${fmtBig(cb.after)} sets instead of ${fmtBig(cb.before)}`]], metrics: chips('router choices', `${fmtBig(Math.round(s.comboX))}× more sets`, 'same weights per token'),
    scene: () => tableCard('Experts per layer, from the configs', [['model', 14, 'start'], ['experts', 230, 'end'], ['per token', 310, 'end'], ['sets', 406, 'end']], [[MIXTRAL.name, String(MIXTRAL.E), String(MIXTRAL.K), fmtBig(cb.mixtral)], [QWEN.name, String(QWEN.E), String(QWEN.K), fmtSets(cb.qwen)], [DSV3.name, String(DSV3.E), String(DSV3.K), fmtSets(cb.dsv3)]], 'smaller and more', 5),
  },
  {
    short: 'Count it', chapter: 'concept', title: 'Counting DeepSeek-V3 from its config',
    body: [
      `<p>The report gives the layout: "${say('v3Layers')}" And: "${say('v3Experts')}" The same numbers sit in config.json: ${raw(CMD.dsKeys)}. Routed experts are the ones the router picks from; the shared one is covered in the next step.</p>`,
      `<p>One expert is ${EXPR.expert} weights. MoE layers: ${EXPR.layers}. Stored expert weights: ${EXPR.stored} = ${fmtInt(ds.stored)}, or ${fmtB(ds.stored)}. Used by one token: ${EXPR.used} = ${fmtInt(ds.used)}, or ${fmtB(ds.used)}. The report: "${say('v3Active')}"</p>`,
      `<p>The report says ${fmtB(DSV3.paperTotal, 0)} stored and ${fmtB(DSV3.paperActive, 0)} used. So experts are ${pct(ds.storedShare, 1)} of the stored weights but only ${pct(ds.usedShare, 1)} of the used ones. What is left over is attention, the dense layers, the embeddings and the routers, which every token uses. We get ${fmtB(ds.restTotal)} from the first subtraction and ${fmtB(ds.restUsed)} from the second. The report rounds to whole billions, and both fit in ${fmtB(s.rest.lo)} to ${fmtB(s.rest.hi)}, so our count and the report agree (our arithmetic).</p>`,
    ],
    callout: { kind: 'tip', text: 'Check a count two ways. Here the stored and the used totals both leave the same non-expert part.' },
    changes: [['+', `${fmtB(ds.stored)} in experts, ${fmtB(ds.used)} used`], ['~', `${pct(ds.usedShare, 1)} of the used weights are experts`]], metrics: chips('config.json', `${fmtB(ds.stored)} of experts`, `${fmtB(ds.used)} used`),
    scene: () => tableCard('DeepSeek-V3, our count of expert weights', [['part', 14, 'start'], ['weights', 406, 'end']], [['one expert', fmtInt(ds.expert)], ['routed, stored', fmtB(ds.routedAll)], ['shared, stored', fmtB(ds.sharedAll)], ['experts used per token', fmtB(ds.used)], ['not experts (rest)', fmtB(ds.restTotal)]], 'count it twice', 4),
  },
  {
    short: 'Shared expert', chapter: 'concept', title: 'A shared expert every token uses',
    body: [
      `<p>A <b>shared expert</b> is one expert that skips the router. DeepSeekMoE: "${say('sharedDef')}" The idea: "${say('sharedWhy')}" (a claim by the authors).</p>`,
      `<p>In DeepSeek-V3 each MoE layer has ${DSV3.shared} shared and ${DSV3.E} routed experts, and one token uses ${ds.expertsPerToken} per layer: ${DSV3.shared} shared plus ${DSV3.K} routed. The routed experts are picked from ${DSV3.E}, one in ${ds.gap}. The shared one is always on, so its weights are read for every token (our reading).</p>`,
      `<p>The evidence is from small models. The ablation: "${say('sharedAbl')}" On the split between shared and routed: "${say('ratio')}" with validation losses of ${f3(PILE.one)}, ${f3(PILE.two)} and ${f3(PILE.four)} for one, two and four shared experts. Not every model follows: "${say('qwNoShared')}" Its config has ${raw('"num_experts": 128')} and no shared-expert key, and it still uses ${QWEN.K} routed experts per token. Our reading: shared experts are a design choice, and the sources we saved do not compare the two head to head.</p>`,
    ],
    callout: { kind: 'warn', text: 'A shared expert adds to the used size. Count it: used = routed picks plus shared, times the expert width.' },
    changes: [['+', `${DSV3.shared} always-on expert per layer`], ['~', `${ds.expertsPerToken} experts per token, not ${DSV3.K}`]], metrics: chips('every MoE layer', `${DSV3.shared} expert always read`, 'common work in one place'),
    scene: () => textCard('One token in a DeepSeek-V3 MoE layer', ['the shared expert: always used', 'the router: scores all routed experts', 'keep the top routed ones', 'add shared and routed outputs'], 'one shared, several routed'),
  },
  {
    short: 'A price', chapter: 'concept', title: 'Balancing with a loss has a price',
    body: [
      `<p>Lesson 2.16 covers why a router collapses onto a few experts and how an <b>auxiliary loss</b> (an extra term added to the training loss that rewards even use) stops it. The new point is the price. DeepSeek-V3's report: "${say('v3AuxHurts')}"</p>`,
      `<p>The Loss-Free Balancing paper explains the reason: "${say('lfAbstract')}" Our reading: the loss pulls the router two ways at once, towards good predictions and towards even use, and a strong pull on the second can cost the first.</p>`,
      `<p>Models still use such losses. Qwen3: "${say('qwBalance')}" The question for the new method is whether load can be kept even without adding a term to the loss at all.</p>`,
    ],
    callout: { kind: 'insight', text: 'An auxiliary loss changes the gradients the router learns from. A bias rule keeps the gradients as they are.' },
    changes: [['-', 'extra gradients from a balance loss']], metrics: chips('training', 'a trade-off to tune', 'balance or quality'),
    scene: () => textCard('Balance by loss', ['training loss: predict the next token', '+ balance loss: use experts evenly', 'both send gradients to the router', 'a strong balance loss can hurt'], 'one router, two pulls'),
  },
  {
    short: 'Loss-free', chapter: 'concept', title: 'Loss-free: a bias that moves the picks',
    body: [
      `<p>Loss-free balancing gives each expert one extra number, a <b>bias</b>, that is added to its score only when the top picks are made. The report: "${say('v3OnlyRouting')}" And: "${say('v3Gate')}" In short: ${FORMULA.bias}.</p>`,
      `<p>The bias moves by a fixed step after each batch. The paper: "${say('lfHeavy')}" And: "${say('lfLight')}" As a rule: ${FORMULA.update}. The step size is the <b>rate</b>. DeepSeek-V3 keeps watching the load in each training step: "${say('v3Monitor')}" and, per its report, sets the rate to ${V3_RATE.gamma} for most of training and to zero for the last stretch.</p>`,
      `<p>The bias is set from the past, which keeps the method causal: "${say('lfPast')}" DeepSeek-V3 scores with a sigmoid and normalises the picked scores: "${say('v3Sigmoid')}" (config: ${raw(say('cfgScore'))}). It also keeps a very small sequence-wise loss, weight ${V3_RATE.alpha}: "${say('v3Seq')}" So it is "mostly" loss-free, not purely.</p>`,
    ],
    callout: { kind: 'tip', text: 'The bias only answers "who is picked". The expert\'s weight in the output still comes from its own score.' },
    changes: [['+', 'one bias per expert, used only to pick'], ['~', 'busy experts lose bias, quiet ones gain']], metrics: chips('after each batch', 'one number per expert', 'no extra gradient'),
    scene: () => textCard('Loss-free balancing, one batch', ['pick top K by score + bias', 'weight the picked by score alone', 'count tokens per expert', 'busy: bias down. quiet: bias up'], 'a bias that picks'),
  },
  {
    short: 'Run it', chapter: 'concept', title: 'Run the bias rule in a toy',
    body: [
      `<p>The code cell builds a toy: ${TOY.E} experts, ${TOY.K} per token, ${TOY.d}-number tokens, ${TOY.batch} tokens per batch, ${TOY.steps} batches, Park-Miller random numbers (seed ${TOY.seed}). Every token gets the same shift of ${TOY.shift}, which is the case from lesson 2.15 where the router leans on a few experts. We measure the paper's number, MaxVio: ${FORMULA.maxvio}. Zero means perfectly even.</p>`,
      `<p>Here MaxVio counts all the picks of the last ${TOY.window} batches together. With no bias it is ${f2(none.late)}: the busiest expert gets that much more than the even share. With a rate of ${TOY.rate} it is ${f2(main.early)} over the first ${TOY.early} batches and ${f3(main.late)} over the last ${TOY.window}: ${times(s.vioDrop, 1)} lower than with no bias (our arithmetic). The next step measures each batch alone, which is stricter. The busiest expert then holds ${pct(main.busiestLate, 1)} of the picks and the quietest ${pct(main.quietestLate, 1)}; even would be ${pct(main.even, 1)}.</p>`,
      `<p>The cost is visible too: in the last ${TOY.window} batches the bias changed the set of picked experts for ${pct(main.changed, 1)} of tokens, compared with picking by score alone. The weights of the picked experts still summed to ${f3(main.wMin)} on every token. Our reading: this toy is a stress test with deliberately lopsided inputs, so the size of the change says nothing about a real model.</p>`,
    ],
    callout: { kind: 'tip', text: 'Change the rate or the shift in the code cell and watch MaxVio move.' },
    changes: [['-', `${f2(none.late)} to ${f3(main.late)} in MaxVio`], ['~', `${pct(main.changed, 1)} of picks moved`]], metrics: chips('toy router', `${pct(main.changed, 1)} of picks moved`, `MaxVio ${f3(main.late)}`),
    scene: () => barsCard(`Share of picks, rate ${TOY.rate}, last batches`, main.lateLoad.map((v, i) => ({ label: `expert ${i + 1}`, v, text: pct(v / lateTotal, 1), color: v / lateTotal > main.even * 1.5 ? COL.changed : COL.hit })), 'near even', 290),
  },
  {
    short: 'The rate', chapter: 'concept', title: 'The step size matters',
    body: [
      `<p>We ran the same toy at four rates. The measure is the average per-batch MaxVio over the last ${TOY.window} batches: with rate ${TOY.rates[0]} it was ${f2(s.runs[0].lateBatch)}, with ${TOY.rates[1]} it was ${f2(s.runs[1].lateBatch)}, with ${TOY.rates[2]} it was ${f2(s.runs[2].lateBatch)} and with ${TOY.rates[3]} it was ${f2(s.runs[3].lateBatch)}.</p>`,
      `<p>So a tiny rate has barely moved the biases by the end, and a large one overshoots: each batch flips the busy and the quiet experts, so single batches stay uneven even though the long-run share is fine (the large rate reaches ${f3(s.runs[3].late)} over the last ${TOY.window} batches). The paper saw the same shape on real models: "${say('lfRate')}"</p>`,
      `<p>Our rates are not comparable to DeepSeek-V3's: they depend on the scale of the scores and the batch size, and our toy has its own. What carries over is the shape: too small is slow, too large jitters, and a rate that drops to zero near the end (as the report does) lets the biases settle.</p>`,
    ],
    callout: { kind: 'warn', text: 'The rate is a new setting to tune. Loss-free does not mean setting-free.' },
    changes: [['~', 'small rate: slow'], ['~', 'large rate: jitters']], metrics: chips('the rate', `best of four: ${f2(s.runs[2].lateBatch)}`, `none: ${f2(s.runs[0].lateBatch)}`),
    scene: () => barsCard('Per-batch MaxVio, last batches', s.runs.map((r) => ({ label: `rate ${r.u}`, v: r.lateBatch, text: f2(r.lateBatch), color: r.u === TOY.rate ? COL.hit : COL.mixed })), 'too small, too large', 290),
  },
  {
    short: 'Evidence', chapter: 'concept', title: 'What the evidence shows, and what it does not',
    body: [
      `<p>The Loss-Free paper tested its rule on models of ${fmtB(LF_SIZE.b1, 0)} and ${fmtB(LF_SIZE.b3, 0)} parameters: "${say('lfScale')}" Its results: "${say('lfTable')}" At ${fmtB(LF_SIZE.b1, 0)}, perplexity (lower is better) went from ${f2(LF.b1.ctl[0])} to ${f2(LF.b1.free[0])} and global MaxVio from ${LF.b1.ctl[1]} to ${LF.b1.free[1]}, ${times(s.lfDrop, 0)} lower. The perplexity gain is small; the balance gain is large.</p>`,
      `<p>The DeepSeek-V3 report repeats the test against purely auxiliary-loss baselines at two sizes: "${say('v3Abl')}" That is "most", not all. Then it adds a check that cuts the other way: "${say('v3Batch')}" With ${fmtB(LF_SIZE.b1, 0)} models the validation losses were ${f3(LOSS.seq)} with a sequence-wise loss, ${f3(LOSS.free)} loss-free and ${f3(LOSS.batch)} with a batch-wise loss.</p>`,
      `<p>Our reading: loss-free balancing is well supported as a way to get even load without hurting quality at these sizes, and the authors' own check suggests part of the gain comes from balancing over a batch instead of over each sequence. We saw no independent replication in the sources we saved, so we do not claim more.</p>`,
    ],
    callout: { kind: 'warn', text: 'These are the authors\' own runs at small scale. Treat "better" as "supported", not "settled".' },
    changes: [['+', `MaxVio ${LF.b1.ctl[1]} to ${LF.b1.free[1]} at the small size`], ['~', 'a batch-wise loss matched it']], metrics: chips('the papers', `${times(s.lfDrop, 0)} lower MaxVio`, 'small perplexity gain'),
    scene: () => tableCard('Loss-Free paper, validation set', [['size', 14, 'start'], ['method', 130, 'start'], ['perplexity', 330, 'end'], ['MaxVio', 406, 'end']], [[fmtB(LF_SIZE.b1, 0), 'loss-controlled', String(LF.b1.ctl[0]), String(LF.b1.ctl[1])], [fmtB(LF_SIZE.b1, 0), 'loss-free', String(LF.b1.free[0]), String(LF.b1.free[1])], [fmtB(LF_SIZE.b3, 0), 'loss-controlled', String(LF.b3.ctl[0]), String(LF.b3.ctl[1])], [fmtB(LF_SIZE.b3, 0), 'loss-free', String(LF.b3.free[0]), String(LF.b3.free[1])]], 'balance gains most', 1),
  },
  {
    short: 'Serving', chapter: 'concept', title: 'What it means when you serve one',
    body: [
      `<p>Back to the H100 of this course. DeepSeek-V3's files hold ${EXPR.disk} = ${fmtGB(s.disk.bytes)}, from the safetensors counts in the model info (our arithmetic; they include every tensor in the files). One H100 shows ${fmtInt(GPU.smiMiB)} MiB in nvidia-smi, ${fmtGB(GPU.bytes)}, so the weights alone need at least ${s.disk.cards} cards, before any KV cache. Qwen3-30B-A3B, at ${fmtGB(s.qw.bytes)} in BF16, has weights that fit on one (before any KV cache).</p>`,
      `<p>The shared expert changes the serving picture. The report on its decoding setup: "${say('v3Decode')}" And: "${say('v3Nine')}" Our reading: an expert that every token needs is a hot spot, and an engine has to place it with that in mind.</p>`,
      `<p>The bias keeps the routed load even during training. It does not promise even load at serving time, where real prompts decide the picks. Placing experts across GPUs and re-balancing them is lesson 5.42.</p>`,
    ],
    callout: { kind: 'insight', text: 'Compute follows the used size, but memory follows the stored size, so a model like this needs many cards.' },
    changes: [['-', `${s.disk.cards} cards for the weights alone`], ['~', 'the shared expert is always selected']], metrics: chips('serving', `${fmtGB(s.disk.bytes, 0)} of weights`, `${s.disk.cards} cards at least`),
    scene: () => barsCard('Weights against one H100', [{ label: DSV3.name, v: s.disk.bytes, text: fmtGB(s.disk.bytes, 0), color: COL.changed }, { label: 'Qwen3-30B-A3B', v: s.qw.bytes, text: fmtGB(s.qw.bytes, 0), color: COL.hit }, { label: 'H100 memory', v: GPU.bytes, text: fmtGB(GPU.bytes, 0), color: COL.own }], 'it does not fit one'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What to remember',
    body: [
      `<p>Modern MoE keeps the plain frame and changes three things. Experts get smaller and more numerous, so the router has far more sets to choose from. One expert is shared and always used, so a token uses ${ds.expertsPerToken} experts in a DeepSeek-V3 layer. And load is balanced by a bias that only moves the picks, with at most a small loss on top.</p>`,
      `<p>Our count: ${fmtB(ds.stored)} of expert weights stored and ${fmtB(ds.used)} used per token, which fits the report's ${fmtB(DSV3.paperTotal, 0)} and ${fmtB(DSV3.paperActive, 0)}. In our toy a bias took MaxVio (pooled over the last ${TOY.window} batches) from ${f2(none.late)} to ${f3(main.late)} when the rate was right. The papers' evidence is from small models and the authors' own runs.</p>`,
      `<p>Next: cleaning web-scale data (lesson 2.18). How do you remove duplicates and junk from a huge crawl without comparing every pair?</p>`,
    ],
    callout: { kind: 'tip', text: 'Reading a new MoE card: expert width, routed count, shared count, how load is balanced.' },
    changes: [['+', 'check width, routed, shared, balancing']], metrics: chips('all', 'three design choices', 'count both sizes'),
    scene: () => textCard('Modern MoE', ['fine-grained: small experts, more picks', 'shared: one expert always on', 'loss-free: a bias that only picks', 'memory still follows stored size'], 'three changes'),
  },
];

export const lesson = {
  id: 't2-modern-moe', number: '2.17', track: 'Track 2: Transformers and LLMs', section: 'Lessons',
  title: 'Modern MoE',
  summary: `What fine-grained experts, a shared expert and loss-free balancing add to the plain mixture of experts, counted on DeepSeek-V3's config and tried in a small seeded router.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '2.18 Cleaning web-scale data', nextHref: '#/2.18/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What fine-grained and shared experts are', step: 2 },
    { text: 'How to count a model that has a shared expert', step: 3 },
    { text: 'How a bias balances load without a loss', step: 6 },
    { text: 'What the evidence shows and what it does not', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t2-modern-moe.py', import.meta.url), 'Count DeepSeek-V3 expert weights from its config, count the expert sets a router can choose from, and run a small seeded router with the loss-free bias rule at four rates. Change the shift, the batch size or the rates and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t2-modern-moe/math.js'),
  },
};
