// Lesson 2.15: mixture of experts. Every fact comes from ./math.js; no number is typed here
// (tests/check-t2-mixture-experts.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, MIXTRAL, QWEN, TOY, BATCHES, GPU, BF16,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, fmtB, fmtGB, fmtMs, times, pct, f2, f3,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), mx = s.mx, qw = s.qw;
const metric = (v, sub) => ({ v, tone: '', sub });
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const toyTot = TOY.T * TOY.K;

const steps = [
  {
    short: 'Two numbers', chapter: 'problem', title: 'Stored is not used',
    body: [
      `<p>Mixtral 8x7B is an open model from Mistral. Its paper says: "${say('headline')}" A parameter is one learned number (a weight). So how can a model keep ${fmtB(mx.total)} of them and use only ${fmtB(mx.active)} for each token?</p>`,
      `<p>The answer is a design called a <b>mixture of experts</b> (MoE). We counted both numbers ourselves from the model's saved <code>config.json</code>: ${fmtInt(mx.total)} stored and ${fmtInt(mx.active)} used per token. The stored count matches the safetensors total on the model's Hugging Face page, parameter for parameter (our arithmetic).</p>`,
      `<p>Our running example for serving is Qwen3-30B-A3B on one H100, set beside the dense Qwen3-8B of the inference lessons (lesson 5.12). A dense model uses all its weights for every token. This lesson asks what the split between stored and used means for memory, speed and training.</p>`,
    ],
    callout: { kind: 'insight', text: 'An MoE has two sizes: what it stores and what one token uses. Memory follows the first, compute the second.' },
    changes: [['+', `${fmtB(mx.total)} stored, ${fmtB(mx.active)} used per token`]], metrics: chips('config.json', `${fmtB(mx.total)} stored`, `${fmtB(mx.active)} used`),
    scene: () => barsCard('Mixtral 8x7B, parameters', [{ label: 'stored', v: mx.total, text: fmtB(mx.total), color: COL.changed }, { label: 'used per token', v: mx.active, text: fmtB(mx.active), color: COL.hit }], 'stored is not used'),
  },
  {
    short: 'Experts', chapter: 'concept', title: 'Many copies of one block',
    body: [
      `<p>A transformer layer (lesson 2.5) has an attention part and a feed-forward block, a few matrices applied to each token on its own. An MoE keeps attention as it is and swaps the feed-forward block. The paper: "${say('replaces')}"</p>`,
      `<p>Instead of one block there are several copies, called <b>experts</b>. Mixtral: "${say('layers')}" Each expert has the same shape as an ordinary block: "${say('swiglu')}" (SwiGLU is a feed-forward block with three matrices). The config says how many: ${raw(CMD.expertsKey)} for Mixtral, ${raw('num_experts')} for Qwen3-30B-A3B.</p>`,
      `<p>Each token then visits only a few of them. Mixtral: "${say('router')}" The next step shows how the router chooses.</p>`,
    ],
    callout: { kind: 'tip', text: 'Think of the experts as spare copies of the feed-forward block, with a small chooser in front.' },
    changes: [['~', 'one feed-forward block becomes many']], metrics: chips('every layer', `${MIXTRAL.E} experts to hold`, `${MIXTRAL.K} used per token`),
    scene: () => tableCard('Experts in each layer', [['model', 14, 'start'], ['experts', 250, 'end'], ['per token', 320, 'end'], ['width', 406, 'end']], [[MIXTRAL.name, String(MIXTRAL.E), String(MIXTRAL.K), fmtInt(MIXTRAL.FF)], [QWEN.name, String(QWEN.E), String(QWEN.K), fmtInt(QWEN.FF)]], 'a few of many', 5),
  },
  {
    short: 'Router', chapter: 'concept', title: 'The router picks K experts',
    body: [
      `<p>The chooser is the <b>router</b>: one matrix that turns a token's vector into one score per expert. Keep the K best scores and turn them into weights. The paper: "${say('gate')}" In words: ${FORMULA.gate}. The weights are positive and add up to one, and the layer's output is the weighted sum of the chosen experts' outputs.</p>`,
      `<p>The Hugging Face code reaches the same weights in another order: ${raw(say('hfTopk'))} after a softmax over all experts, then ${raw(say('hfNorm'))}. Our test ran both orders on ${fmtInt(TOY.T)} random tokens and they agree. Qwen3-30B-A3B has a switch for this step in its config, ${raw(say('cfgQwNorm'))}, and the code notes: ${raw(say('hfQwNorm'))}.</p>`,
      `<p>Our small router below, seeded and untrained, kept ${fmtInt(s.spread.picked)} picks from ${fmtInt(TOY.T)} tokens, and the weights summed to ${f3(s.spread.wSumMin)} on every one (our arithmetic). The choice is made per token and per layer, so one token can use different experts in different layers.</p>`,
    ],
    callout: { kind: 'insight', text: 'The router is tiny next to an expert: one score per expert, then a softmax over the winners.' },
    changes: [['+', 'top-K scores, softmax over the winners']], metrics: chips('before each expert block', 'one small matrix', 'K weights adding to one'),
    scene: () => textCard('One token in one layer', ['the router scores every expert', 'keep the top K scores', 'softmax them: weights add to one', 'add up the K experts, weighted'], 'the router picks K'),
  },
  {
    short: 'Counting', chapter: 'concept', title: 'Counting both numbers',
    body: [
      `<p>One expert is three matrices (gate, up and down), so its size is ${EXPR.expert}. A Mixtral layer holds ${MIXTRAL.E} of them; its attention part is only ${fmtInt(mx.attn)} weights, so experts hold ${pct(s.mxLayer.expertsShare)} of the weights in one layer (attention plus experts).</p>`,
      `<p>Stored: ${EXPR.mxTotal} = ${fmtInt(mx.total)}. Used per token: ${EXPR.mxActive} = ${fmtInt(mx.active)}. The shared part is attention, routers, norms and the two embedding tables, which every token uses. Used is ${pct(mx.activeFrac, 1)} of stored, so the stored count is ${times(mx.ratio)} the used one. The paper's definition: "${say('activeDef')}"</p>`,
      `<p>One idea carries the design: "${say('kFixed')}" Add experts and the stored size grows; the used size moves only if K moves.</p>`,
    ],
    callout: { kind: 'tip', text: 'To count an MoE yourself, read three numbers from its config: experts, experts per token and expert width.' },
    changes: [['+', `${fmtInt(mx.expert)} weights per expert`]], metrics: chips('the config', `${fmtB(mx.expertsAll)} in experts`, `${fmtB(mx.fixed)} shared`),
    scene: () => tableCard('Mixtral 8x7B, our count', [['part', 14, 'start'], ['weights', 406, 'end']], [['shared by all tokens', fmtB(mx.fixed)], ['all experts, stored', fmtB(mx.expertsAll)], ['stored in total', fmtB(mx.total)], ['used per token', fmtB(mx.active)]], 'two sizes, one model', 3),
  },
  {
    short: 'Two costs', chapter: 'concept', title: 'Memory follows stored, compute follows used',
    body: [
      `<p>Compute first. A token multiplies by each weight it uses once, and each multiply comes with an add: ${FORMULA.flops} operations. For Mixtral that is about ${fmtB(s.flopsPerTok.mx)} per token, where a dense model with all its weights used would need about ${fmtB(s.flopsPerTok.mxIfDense)}. This leaves out attention over the cache, which an MoE does not change.</p>`,
      `<p>Memory is the other side: every expert must sit in GPU memory, because the next token may pick any of them. The paper: "${say('memory')}" In BF16 (${BF16} bytes per weight), Mixtral's weights are ${fmtGB(mx.bytes)} by our arithmetic. One H100 shows ${fmtInt(GPU.smiMiB)} MiB in nvidia-smi, ${fmtGB(GPU.bytes)}, so they do not fit on one card (${pct(mx.h100Share)} of its memory before any cache).</p>`,
      `<p>Qwen3-30B-A3B stores ${fmtB(qw.total)} and uses ${fmtB(qw.active)}. Its weights take ${fmtGB(qw.bytes)}, ${pct(qw.h100Share)} of the card, so it fits and leaves room for the cache (lesson 5.7).</p>`,
    ],
    callout: { kind: 'warn', text: 'A model name with a small number in it, such as A3B, tells you the compute, not the memory.' },
    changes: [['+', `${fmtGB(qw.bytes)} to hold Qwen3-30B-A3B`], ['-', `${fmtGB(mx.bytes)} does not fit one H100`]], metrics: chips('GPU memory', `${fmtGB(qw.bytes)} of weights`, `fits: ${qw.fitsH100 ? 'yes' : 'no'}`),
    scene: () => barsCard('Weights in BF16', [{ label: 'Mixtral', v: mx.bytes, text: fmtGB(mx.bytes), color: COL.changed }, { label: 'Qwen3-30B-A3B', v: qw.bytes, text: fmtGB(qw.bytes), color: COL.hit }, { label: 'H100 memory', v: GPU.bytes, text: fmtGB(GPU.bytes), color: COL.own }], 'memory follows stored'),
  },
  {
    short: 'Small experts', chapter: 'concept', title: 'Many small experts',
    body: [
      `<p>Qwen3-30B-A3B cuts the same idea finer. The Qwen3 report: "${say('qwExperts')}" A shared expert would be one that every token uses; Qwen3 has none. In the config: ${raw(CMD.qwKeys)}.</p>`,
      `<p>Each Qwen3 expert is small, ${EXPR.qwExpert} weights, against ${fmtInt(mx.expert)} for a Mixtral one, and ${QWEN.K} of ${QWEN.E} are used per token. By our count, the stored size is ${times(qw.ratio)} the used one, against ${times(mx.ratio)} for Mixtral: used is ${pct(qw.activeFrac, 1)} of stored.</p>`,
      `<p>Our reading: with many small experts the router has more combinations to choose from, and a token pays only for the few it picks. The sources we saved do not compare the two designs head to head, so we do not claim one is better.</p>`,
    ],
    callout: { kind: 'insight', text: 'Finer experts widen the gap between stored and used, and make the router pick more at once.' },
    changes: [['~', 'more, smaller experts; no shared expert']], metrics: chips('Qwen3-30B-A3B', `${QWEN.K} of ${QWEN.E} experts`, `${pct(qw.activeFrac, 1)} used`),
    scene: () => tableCard('Stored against used', [['model', 14, 'start'], ['stored', 270, 'end'], ['used', 340, 'end'], ['ratio', 406, 'end']], [[MIXTRAL.name, fmtB(mx.total), fmtB(mx.active), times(mx.ratio)], [QWEN.name, fmtB(qw.total), fmtB(qw.active), times(qw.ratio)]], 'finer experts, bigger gap', 5),
  },
  {
    short: 'Decode reads', chapter: 'concept', title: 'A batch reads more than K experts',
    body: [
      `<p>Decoding is limited by reading weights from memory (lesson 2.9), so the weights read per step set a floor on step time: bytes divided by the H100's ${GPU.bandwidthTBs} TB/s. For one chat on Qwen3-30B-A3B the step reads the shared weights and ${QWEN.K} experts per layer: ${fmtGB(s.floors[0].bytes)}, a floor of ${fmtMs(s.floors[0].s)} by our model. The dense Qwen3-8B reads ${fmtGB(s.dense.bytes)}, a floor of ${fmtMs(s.dense.s)}: ${times(s.dropQwen)} higher, though it stores far less. Both are weights only, a floor by our model, not a measurement.</p>`,
      `<p>With a batch, each chat picks its own ${QWEN.K}. If picks were uniform and independent (our assumption), a batch of B touches ${FORMULA.touched} experts per layer; here ${EXPR.qwTouched}. At ${BATCHES[1]} chats that is ${s.floors[1].touched.toFixed(1)} experts and ${fmtMs(s.floors[1].s)}; at ${BATCHES[3]} it is ${s.floors[3].touched.toFixed(1)} of ${QWEN.E} and ${fmtMs(s.floors[3].s)}, close to reading everything.</p>`,
      `<p>The paper's view of batching: "${say('batched')}" Real routers are not uniform, so measure with your own prompts before you quote a number.</p>`,
    ],
    callout: { kind: 'warn', text: 'The saving is biggest at batch one. A big batch touches nearly every expert, so the saving is mostly gone.' },
    changes: [['+', `${fmtMs(s.floors[0].s)} floor at one chat`], ['~', `${fmtMs(s.floors[3].s)} at ${BATCHES[3]} chats`]], metrics: chips('decode step, weights', `${fmtMs(s.floors[0].s)} floor, one chat`, `${times(s.dropQwen)} below dense`),
    scene: () => barsCard('Weight-read floor per step', [{ label: 'Qwen3-8B', v: s.dense.s, text: fmtMs(s.dense.s), color: COL.mixed }, ...s.floors.map((f) => ({ label: `batch ${f.B}`, v: f.s, text: fmtMs(f.s), color: f.B === 1 ? COL.hit : COL.changed }))], 'a batch touches more'),
  },
  {
    short: 'A toy router', chapter: 'concept', title: 'Run a small router',
    body: [
      `<p>The code cell below builds a router you can read in a few lines: ${TOY.E} experts, ${TOY.K} per token, ${TOY.d}-number tokens, ${fmtInt(TOY.T)} random tokens, Park-Miller random numbers (seed ${TOY.seed}). It is untrained, so it shows the mechanism, not how a real model routes.</p>`,
      `<p>With varied tokens the picks spread out: the busiest expert got ${pct(s.spread.busiest, 1)} of the picks and the quietest ${pct(s.spread.quietest, 1)}, where an even split is ${pct(s.spread.even, 1)}. We also counted how many different experts a batch touched: at ${TOY.batches[1]} tokens, ${f2(s.spread.distinct[1].mean)} against ${f2(s.spread.distinct[1].formula)} from the formula, and at ${TOY.batches[2]} tokens, ${f2(s.spread.distinct[2].mean)} against ${f2(s.spread.distinct[2].formula)}. The formula runs a little high. Our reading: this router is not perfectly uniform, so some picks repeat inside a batch.</p>`,
    ],
    callout: { kind: 'tip', text: 'Change the seed or the scale in the code cell and watch the loads move.' },
    changes: [['+', `${pct(s.spread.busiest, 1)} of picks to the busiest expert`]], metrics: chips('toy router', `${TOY.E} experts, ${TOY.K} each`, `${pct(s.spread.busiest, 1)} at most`),
    scene: () => barsCard('Picks per expert, varied tokens', s.spread.load.map((v, i) => ({ label: `expert ${i + 1}`, v, text: pct(v / toyTot, 1), color: COL.hit })), 'an even-ish split', 290),
  },
  {
    short: 'Collapse', chapter: 'concept', title: 'When the router plays favourites',
    body: [
      `<p>Training can go wrong in a quiet way. Shazeer and others: "${say('collapse')}" The fix adds a loss that rewards even use. First they define: "${say('importance')}" Then: "${say('cvLoss')}"</p>`,
      `<p>Our toy shows what that loss measures. When all tokens share a direction (a shift added to every number), the router leans on a few experts: the busiest got ${pct(s.shared.busiest, 1)} of the picks, the quietest ${pct(s.shared.quietest, 1)}. The squared spread of importance, the quantity in that loss, was ${f3(s.shared.cv2)} here against ${f3(s.spread.cv2)} for varied tokens.</p>`,
      `<p>Real models use this idea. Mixtral's config sets ${raw(say('cfgMxAux'))}, and the Hugging Face code says "${say('hfAux')}" Qwen3 chose another form: "${say('qwBalance')}" Our toy is random and untrained: it shows the size of the signal, not how a trained router behaves.</p>`,
    ],
    callout: { kind: 'insight', text: 'Without a balancing term, a few experts get all the training and the rest sit idle, stored and unused.' },
    changes: [['-', `${pct(s.shared.busiest, 1)} of picks on one expert`], ['+', 'a balancing loss pulls the load back']], metrics: chips('training', `${pct(s.shared.busiest, 1)} on one expert`, `spread ${f3(s.shared.cv2)}`),
    scene: () => barsCard('Picks per expert, shared direction', s.shared.load.map((v, i) => ({ label: `expert ${i + 1}`, v, text: pct(v / toyTot, 1), color: v / toyTot > s.shared.even * 2 ? COL.changed : COL.mixed })), 'a few favourites', 290),
  },
  {
    short: 'What experts do', chapter: 'concept', title: 'Experts are not topics',
    body: [
      `<p>The word suggests that one expert knows maths and another biology. The Mixtral authors looked at which expert each token went to, by topic: "${say('noTopic')}" They did find structure of another kind: "${say('syntax')}" And "${say('repeat')}"</p>`,
      `<p>That last point matters for serving. When experts are spread over several GPUs, repeated picks can overload some. The paper: "${say('oversub')}" And: "${say('epLoad')}" (EP, expert parallelism, means different GPUs hold different experts.)</p>`,
      `<p>Our reading: an expert is a part of the network the router found useful for some tokens, and a name like "expert" promises nothing more. How to keep all of them busy is the next lesson (lesson 2.16) and, for serving, lesson 5.42.</p>`,
    ],
    callout: { kind: 'warn', text: 'Do not assume an expert owns a subject. The paper that introduced Mixtral did not find that.' },
    changes: [['~', 'experts follow syntax and position more than topic']], metrics: chips('Mixtral analysis', 'no topic pattern', 'syntax patterns'),
    scene: () => textCard('What the Mixtral authors saw', ['no pattern by topic', 'some pattern by syntax', 'neighbouring tokens often repeat experts', 'repeats can overload one GPU'], 'not topics'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What to remember',
    body: [
      `<p>An MoE replaces each feed-forward block with many experts and a router that picks K per token. It stores a lot (${fmtB(mx.total)} for Mixtral) and uses a part (${fmtB(mx.active)}). Compute follows used; memory follows stored; and a batch reads more experts than one chat does.</p>`,
      `<p>On our H100, Qwen3-30B-A3B has a weight-read floor of ${fmtMs(s.floors[0].s)} for one chat, against ${fmtMs(s.dense.s)} for Qwen3-8B, and ${fmtMs(s.floors[3].s)} at ${BATCHES[3]} chats, all floors by our model with weights only. Nothing here was run on a GPU.</p>`,
      `<p>Next: keeping experts busy (lesson 2.16). What does a router need so that no expert starves and none is swamped?</p>`,
    ],
    callout: { kind: 'tip', text: 'When a model says MoE, ask two questions: how many parameters does it store, and how many does a token use?' },
    changes: [['+', 'read the config, count both numbers']], metrics: chips('all', 'stored and used', 'count both'),
    scene: () => textCard('Mixture of experts', ['experts: copies of the feed-forward block', 'router: top K, softmax weights', 'memory: all experts; compute: K of them', 'balance: a loss keeps the router fair'], 'two sizes, two costs'),
  },
];

export const lesson = {
  id: 't2-mixture-experts', number: '2.15', track: 'Track 2: Transformers and LLMs', section: 'Lessons',
  title: 'Mixture of Experts',
  summary: `How a model can store ${fmtB(mx.total)} parameters and use only ${fmtB(mx.active)} per token: experts, the router, what it means for memory and decode speed on an H100, and what keeps the experts balanced.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '2.16 Keeping experts busy', nextHref: '#/2.16/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What experts and the router are', step: 2 },
    { text: 'How to count stored and used parameters', step: 4 },
    { text: 'Why memory and speed follow different numbers', step: 7 },
    { text: 'Why a router needs a balancing loss', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t2-mixture-experts.py', import.meta.url), 'Count the parameters of Mixtral and Qwen3-30B-A3B from their configs, the weights a decode step reads at small batches, and a small seeded router. Change the seed, the shift or the batch sizes and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t2-mixture-experts/math.js'),
  },
};
