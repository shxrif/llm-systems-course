// Lesson 2.13: fewer K and V heads (MQA, GQA, MLA). Every fact comes from ./math.js; no number is typed here
// (tests/check-t2-fewer-kv-heads.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, CFG, CTX, BATCH, TOY, DSV2, T8, T9, SHAZEER, WORK, DEEPER, SOURCES, CHECKED,
  fmtInt, times, pct, fmtMs, fmtGB, fmtKB,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), b = s.by;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const f1 = (x) => x.toFixed(1);
const f3 = (x) => x.toFixed(3);
const sc = T9.small.scores, lg = T9.large.scores;

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'Decoding re-reads the whole cache',
    body: [
      `<p>Every new token of a chat needs the keys and the values (K and V, lesson 2.4) of all earlier tokens. The engine keeps them in the <b>KV cache</b> (lesson 2.9) and reads them again at every step. The first paper on sharing K and V says decoding "${say('mqaSlow')}"</p>`,
      `<p>Our setup for every size below (our arithmetic, no GPU run): Qwen3-8B on one H100, ${BATCH} chats decoding together, each at ${fmtInt(CTX)} tokens of context (the story's chat half-way through its answer). Qwen3-8B stores ${EXPR.gqa} of cache for each token.</p>`,
      `<p>Three designs shrink that number: <b>MQA</b> (multi-query attention), <b>GQA</b> (grouped-query attention) and <b>MLA</b> (multi-head latent attention). The first two keep fewer K and V heads. MLA keeps one small vector per token. We look at what each saves and what each costs.</p>`,
    ],
    callout: { kind: 'insight', text: 'Each step reads the weights and the whole cache. These designs make the cache smaller.' },
    changes: [['+', 'a smaller cache to read every step']], metrics: chips('every decode step', 'reading the cache', 'a smaller cache'),
    scene: () => textCard('What this lesson shrinks', [
      'MHA: a K and V head for every query head',
      'MQA: one K and V head for all of them',
      'GQA: one K and V head for each group',
      'MLA: one small vector for each token',
    ], 'less cache to read'),
  },
  {
    short: 'Sharing', chapter: 'concept', title: 'Many query heads, fewer K and V heads',
    body: [
      `<p>In plain multi-head attention (<b>MHA</b>, lesson 2.4) every query head has its own K head and V head. MQA, from Shazeer's paper: "${say('mqaDef')}"</p>`,
      `<p>GQA sits in between. "${say('gqaDef')}" And at the two ends: "${say('gqaEnds')}" The query heads stay as they were; only the K and V side shrinks.</p>`,
      `<p>Qwen3-8B is a GQA model. Its config lists ${raw(CMD.cfgGroups)} and ${raw(CMD.cfgKv)}, so ${EXPR.group} query heads share each K and V head. Its code names the group size: ${code('qwenGroups')} Before the scores it copies each K and V head to match the query heads: ${code('qwenRepeat')} The copy is made at attention time. The cache update comes earlier in the same file, so the cache holds the K and V heads before copying (our reading of the order of the code).</p>`,
    ],
    callout: { kind: 'tip', text: 'Read the config: the query head count divided by the K and V head count is the group size.' },
    changes: [['~', 'K and V heads shared across a group of query heads']], metrics: chips('inside attention', `${s.groupSize} query heads per pair`, `${CFG.kvHeads} K and V heads`),
    scene: () => tableCard('Qwen3-8B shape, other head counts', [['design', 14, 'start'], ['K and V heads', 270, 'end'], ['query heads each', 406, 'end']],
      s.rows.filter((r) => r.kv !== null).map((r) => [r.name, String(r.kv), String(CFG.heads / r.kv)]), 'same queries, fewer K and V', 1),
  },
  {
    short: 'Cache size', chapter: 'concept', title: 'The cache follows the K and V heads',
    body: [
      `<p>The cache of one token is ${raw(FORMULA.cache)}. The two is for K and V; the head count is the number of K and V heads, not of query heads. Qwen3-8B (our arithmetic, BF16):</p>`,
      `<p>With its real ${CFG.kvHeads} K and V heads: ${raw(EXPR.gqa)}. With one for every query head: ${raw(EXPR.mha)}, which is ${times(s.mhaOverGqa, 0)} more. With one in all: ${raw(EXPR.mqa)}, which is ${times(s.gqaOverMqa, 0)} less than the real model.</p>`,
      `<p>For one chat of ${fmtInt(CTX)} tokens the real cache is ${raw(EXPR.chat)}, about ${fmtGB(b.gqa8.perChat)}. The weights do not change with the head count in this count; a real model with fewer K and V heads would also have smaller K and V weight matrices (our reading).</p>`,
    ],
    callout: { kind: 'insight', text: 'Cache size scales with K and V heads. Query heads do not enter the formula.' },
    changes: [['-', `${times(s.mhaOverGqa, 0)} less than one K and V head per query head`]], metrics: chips('per token', `${fmtKB(b.gqa8.perTok)} real`, `${fmtKB(b.mqa.perTok)} at one head`),
    scene: () => barsCard('Cache per token (our arithmetic)', s.rows.filter((r) => r.kv !== null).map((r) => ({ label: r.name, v: r.perTok, text: fmtKB(r.perTok), color: r.key === 'gqa8' ? COL.hit : COL.mixed })), 'K and V heads set the size'),
  },
  {
    short: 'One step', chapter: 'concept', title: 'What a smaller cache buys in one step',
    body: [
      `<p>Our floor model (Track 5) says a decode step takes at least the time to read the weights and the cache once from memory. For ${BATCH} chats at ${fmtInt(CTX)} tokens the real cache is ${fmtGB(b.gqa8.readBytes)} to read. With a K and V head for every query head it would be ${fmtGB(b.mha.readBytes)}. The floor of one step goes from ${fmtMs(b.mha.floorS)} to ${fmtMs(b.gqa8.floorS)}, then to ${fmtMs(b.mqa.floorS)} at one head (our arithmetic: a lower bound, not a measurement).</p>`,
      `<p>A smaller cache also leaves room for more chats. What the weights leave of the card's memory, divided by the bytes per token, gives the tokens in the table. Real engines hold back memory for other things, so real numbers are lower.</p>`,
      `<p>The last row puts DeepSeek's MLA recipe (the MLA step below) on Qwen3-8B's shapes, which is only a size comparison: ${raw(EXPR.mla)}. Also note what we left out: Shazeer's MQA model got wider feed-forward layers to keep its parameter count: "${say('mqaWiden')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'A floor assumes perfect reading speed. Real steps are slower, and the weights are held fixed here.' },
    changes: [['-', `the floor of a step: ${fmtMs(b.mha.floorS)} to ${fmtMs(b.gqa8.floorS)}`]], metrics: chips('per decode step', `${fmtGB(b.gqa8.readBytes)} cache read`, `${fmtMs(b.gqa8.floorS)} floor`),
    scene: () => tableCard('Floor and room, by our model', [['cache', 14, 'start'], ['step floor', 250, 'end'], ['tokens that fit', 406, 'end']],
      s.rows.map((r) => [r.name, fmtMs(r.floorS), fmtInt(r.fit)]), 'fewer heads, shorter steps', 1),
  },
  {
    short: 'Averaging', chapter: 'concept', title: 'Turning many K and V heads into fewer',
    body: [
      `<p>Can you shrink a trained multi-head model? The GQA paper's recipe: "${say('gqaMean')}" It adds: "${say('gqaAfter')}" and "${say('gqaUp')}" (uptraining means a little more training after the conversion).</p>`,
      `<p>Our toy shows why averaging alone is not enough. It has ${TOY.heads} query heads of size ${TOY.dh}, width ${TOY.dModel}, ${TOY.tokens} tokens and whole-number weights from a seeded generator. We average the K and V weights inside each group and compare the output of the last token (our arithmetic). With ${TOY.heads} groups nothing changes. With fewer, the output moves by about its own size.</p>`,
      `<p>The weights here are random, so the numbers do not say how much a trained model changes. They show the pattern: the cache per token falls with the groups, and the output is not kept for free. That is why the paper trains afterwards (our reading).</p>`,
    ],
    callout: { kind: 'tip', text: 'Averaging the K and V weights gives a starting point. A little training afterwards is what makes it work.' },
    changes: [['~', 'K and V weights averaged per group']], metrics: chips('conversion', 'extra training', 'fewer K and V heads'),
    scene: () => tableCard('Toy: groups and the output change', [['K and V heads', 14, 'start'], ['numbers per token', 270, 'end'], ['output change', 406, 'end']],
      s.toy.map((r) => [String(r.groups), String(r.perToken), f3(r.change)]), 'average, then train', 1),
  },
  {
    short: 'MQA', chapter: 'concept', title: 'What the first MQA test showed',
    body: [
      `<p>Shazeer tested MQA on translation: "${say('mqaSetup')}…" The score is <b>BLEU</b>, a translation score where higher is better. The paper's own summary: models "${say('mqaMinor')}".</p>`,
      `<p>The numbers (dev set, the paper's runs): BLEU ${f1(SHAZEER.bleu.mha)} for multi-head and ${f1(SHAZEER.bleu.mqa)} for multi-query, a gap of ${f1(s.shazeerBleuGap)}. The decoder cost per output token on one TPUv2 device (Google's accelerator; the paper's own timing set-up) fell from ${SHAZEER.decUs.mha} to ${SHAZEER.decUs.mqa} microseconds, which is ${times(s.shazeerSpeed, 0)} faster; with beam search from ${SHAZEER.beamUs.mha} to ${SHAZEER.beamUs.mqa}.</p>`,
      `<p>Setup matters: a small encoder-decoder model on TPUs, sequence length ${SHAZEER.seqLen}. This is not Qwen3-8B on an H100, and the speed-up is what that model's decoder showed, not a promise for others.</p>`,
    ],
    callout: { kind: 'warn', text: 'The speed-up is measured on a small translation model on TPUs. Treat it as a direction, not a number for your model.' },
    changes: [['-', `decoder cost per token: ${SHAZEER.decUs.mha} to ${SHAZEER.decUs.mqa} microseconds`], ['~', `BLEU: ${f1(SHAZEER.bleu.mha)} to ${f1(SHAZEER.bleu.mqa)}`]], metrics: chips('decoder, TPUv2', `${f1(s.shazeerBleuGap)} BLEU`, `${times(s.shazeerSpeed, 0)} faster`),
    scene: () => tableCard('Shazeer, translation (paper)', [['', 14, 'start'], ['multi-head', 290, 'end'], ['multi-query', 406, 'end']], [
      ['BLEU', f1(SHAZEER.bleu.mha), f1(SHAZEER.bleu.mqa)],
      ['feed-forward width', fmtInt(SHAZEER.dff.mha), fmtInt(SHAZEER.dff.mqa)],
      ['decoder us per token', String(SHAZEER.decUs.mha), String(SHAZEER.decUs.mqa)],
      ['beam search us', String(SHAZEER.beamUs.mha), String(SHAZEER.beamUs.mqa)],
    ], 'similar score, cheaper steps', 2),
  },
  {
    short: 'GQA', chapter: 'concept', title: 'Groups: between MQA and multi-head',
    body: [
      `<p>The GQA paper's reason for the middle: "${say('gqaDeg')}" Its answer: "${say('gqaMid')}" And on cost: "${say('gqaGroups')}" Large models make MQA a harder cut: "${say('gqaBig')}"</p>`,
      `<p>We have no test of our own, but DeepSeek ran all three designs on 7B dense models, same architecture and training except for attention: "${say('dsT8same')}" Their MMLU scores: MQA ${f1(T8.scores.MMLU[0])}, GQA ${f1(T8.scores.MMLU[1])}, MHA ${f1(T8.scores.MMLU[2])}. Their reading: "${say('dsT8says')}"</p>`,
      `<p>The GQA paper's abstract: "${say('gqaAbs')}" DeepSeek's run shows a gap at its size (${f1(s.t8gapGqa)} MMLU points from GQA to MHA). Different sizes and set-ups, so neither number carries over to your model (our reading). Qwen3-8B chose the middle: ${CFG.kvHeads} K and V heads for ${CFG.heads} query heads.</p>`,
    ],
    callout: { kind: 'warn', text: 'In DeepSeek\'s own test, multi-head led on every row. The GQA paper reports quality close to multi-head after extra training. Check scale and set-up before trusting either.' },
    changes: [['~', 'groups give a middle point between MQA and MHA']], metrics: chips('7B dense, same training', `${f1(s.t8gap)} MMLU points`, 'MQA to MHA'),
    scene: () => tableCard('DeepSeek Table 8: 7B dense, same training', [['score', 14, 'start'], ['MQA', 230, 'end'], ['GQA', 318, 'end'], ['MHA', 406, 'end']],
      Object.entries(T8.scores).map(([k, v]) => [k, f1(v[0]), f1(v[1]), f1(v[2])]), 'MHA led in this test', 1),
  },
  {
    short: 'MLA', chapter: 'concept', title: 'MLA: keep one latent instead of K and V',
    body: [
      `<p>DeepSeek-V2's idea: "${say('dsAbs')}" and "${say('dsCore')}" Our reading of the plan: store one small vector per token, the <b>latent</b>. Rebuild each head's K and V from it with learned matrices when needed.</p>`,
      `<p>A trick makes this cheap. The paper notes "${say('dsNoKeys')}" The matrix that rebuilds the key can be folded into the query. Our toy checks it: ${TOY.heads} heads of size ${TOY.dh}, a latent of ${s.latent.latentPerToken} numbers. K and V for all heads hold ${s.latent.fullPerToken} numbers per token, the latent holds ${s.latent.latentPerToken}, which is ${times(s.latent.ratio, 0)} smaller (our arithmetic). Scores computed from the latent through the folded query equal the scores from rebuilt keys, and the outputs agree, to rounding error.</p>`,
      `<p>The toy has no position code yet. That is the catch of the next step.</p>`,
    ],
    callout: { kind: 'insight', text: 'MLA stores a small latent and folds the key rebuild into the query, so the big keys are never built.' },
    changes: [['+', 'one latent per token and layer'], ['-', 'the K and V of every head']], metrics: chips('the cache', `${s.latent.latentPerToken} per token (toy)`, `${times(s.latent.ratio, 0)} smaller`),
    scene: () => tableCard('Toy: numbers kept per token', [['kept', 14, 'start'], ['numbers', 406, 'end']], [
      ['K and V, all heads', String(s.latent.fullPerToken)],
      ['one latent', String(s.latent.latentPerToken)],
    ], 'one small vector', 1),
  },
  {
    short: 'Rotary', chapter: 'concept', title: 'The rotary catch, and what DeepSeek keeps',
    body: [
      `<p>Rotary position code (lesson 2.10) turns keys by an amount that depends on position. The paper: "${say('dsRope')}" If the code were applied to rebuilt keys, "${say('dsRecompute')}" Their fix: "${say('dsDecoupled')}…" So MLA also caches a short rotary key per token, next to the latent.</p>`,
      `<p>DeepSeek-V2's config (saved file) has ${raw(CMD.cfgLatent)} of ${DSV2.latent} and a rotary size of ${DSV2.rope}, ${DSV2.layers} layers and ${DSV2.heads} heads of size ${DSV2.headDim}. Our arithmetic, in numbers per token: MLA ${raw(EXPR.dsMla)}; plain multi-head with the same heads ${raw(EXPR.dsMha)}. MLA holds ${pct(s.d.share)} of that. The paper's formula says the same: "${say('dsGroups')}" Our count gives ${s.d.groups} groups too.</p>`,
      `<p>The paper's headline is a different comparison, against another model: "${say('dsNumbers')}" Do not mix the two: ${pct(s.d.share)} is against multi-head of the same shape, the abstract's cut is against DeepSeek 67B, a different model.</p>`,
    ],
    callout: { kind: 'warn', text: 'The rotary part is cached on top of the latent. Skip it and you must rebuild every key at every step.' },
    changes: [['+', 'a small rotary key next to the latent']], metrics: chips('DeepSeek-V2 config', `${fmtInt(s.d.mla)} per token`, `${pct(s.d.share)} of multi-head`),
    scene: () => tableCard('DeepSeek-V2: cache numbers per token', [['kind', 14, 'start'], ['numbers', 406, 'end']], [
      ['MHA, same heads', fmtInt(s.d.mha)],
      ['MLA: latent + rotary', fmtInt(s.d.mla)],
      ['same as GQA groups', String(s.d.groups)],
    ], 'latent plus a small rotary part', 1),
  },
  {
    short: 'MLA quality', chapter: 'concept', title: 'Does MLA lose quality? The authors\' own runs',
    body: [
      `<p>DeepSeek tested MLA against MHA at two sizes of MoE model (mixture of experts: a model that uses only part of its weights for each token): "${say('dsT9same')}" Their cache numbers, in elements per token: small ${T9.small.mha}K for MHA and ${T9.small.mla}K for MLA; large ${T9.large.mha}K and ${T9.large.mla}K. They write: "${say('dsT9says')}"</p>`,
      `<p>Scores (MMLU, MHA then MLA): small ${f1(sc.MMLU[0])} then ${f1(sc.MMLU[1])}; large ${f1(lg.MMLU[0])} then ${f1(lg.MMLU[1])}. Over all ${s.t9n} score pairs in the table, MLA is ahead in ${s.t9wins} (our count). The pair it lost is C-Eval at the small size, ${f1(sc['C-Eval'][1])} against ${f1(sc['C-Eval'][0])}.</p>`,
      `<p>Two cautions (our reading). These are the authors' runs, not an outside test. And the groups step showed the same authors finding multi-head ahead of GQA and MQA: the claim is that a latent keeps quality where fewer heads lose some. Nobody here tested that on a model we can run.</p>`,
    ],
    callout: { kind: 'warn', text: 'Cache numbers are exact counts. The quality results are the authors\' own, at their sizes.' },
    changes: [['-', 'cache: much smaller than multi-head'], ['~', `scores ahead in ${s.t9wins} of ${s.t9n} pairs`]], metrics: chips('two MoE sizes', `${pct(s.t9smallShare, 0)} and ${pct(s.t9largeShare, 0)} of the cache`, `${s.t9wins} of ${s.t9n} pairs ahead`),
    scene: () => tableCard('DeepSeek Table 9: cache and MMLU', [['model', 14, 'start'], ['cache (elements)', 270, 'end'], ['MMLU', 406, 'end']], [
      ['small MHA', `${T9.small.mha}K`, f1(sc.MMLU[0])],
      ['small MLA', `${T9.small.mla}K`, f1(sc.MMLU[1])],
      ['large MHA', `${T9.large.mha}K`, f1(lg.MMLU[0])],
      ['large MLA', `${T9.large.mla}K`, f1(lg.MMLU[1])],
    ], 'smaller cache, scores held', 3),
  },
  {
    short: 'Recap', chapter: 'result', title: 'Three ways to shrink the cache',
    body: [
      `<p>MQA keeps one K and V head, GQA keeps one per group, MLA keeps one latent plus a small rotary key. Each has a price: MQA and GQA move weights toward sharing and need a conversion or training with that in mind; MLA adds rebuild matrices and the rotary workaround.</p>`,
      `<p>For Qwen3-8B (our arithmetic): ${EXPR.gqa} per token as built, ${times(s.mhaOverGqa, 0)} less than multi-head, and the floor of one decode step at ${BATCH} chats is ${fmtMs(b.gqa8.floorS)} where multi-head would give ${fmtMs(b.mha.floorS)}. When you read a model card, divide the query heads by the K and V heads, and look for ${raw(CMD.cfgLatent)}.</p>`,
      `<p>What this lesson did not show: any speed measured on our setup, or quality of a model we trained. We ran no GPU. Next: attention that does not look at every earlier token (lesson 2.14).</p>`,
    ],
    callout: { kind: 'tip', text: `Cache per token: ${FORMULA.cache}. MLA replaces it with latent plus rotary.` },
    changes: [['+', 'a way to read any model\'s cache from its config']], metrics: chips('serving', 'a conversion or training', 'read it from the config'),
    scene: () => textCard('Fewer K and V heads', [
      'MQA: one K and V head for every query head',
      'GQA: one pair for each group of query heads',
      'MLA: a latent plus a small rotary key',
      'cache size follows K and V, not queries',
    ], 'share, group or compress'),
  },
];

export const lesson = {
  id: 't2-fewer-kv-heads', number: '2.13', track: 'Track 2: Transformers and LLMs', section: 'Lessons',
  title: 'Fewer KV heads: MQA, GQA, MLA',
  summary: 'How sharing K and V across query heads (MQA, GQA) or storing one small latent (MLA) shrinks the KV cache of Qwen3-8B, and what the papers say it costs in quality.',
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '2.14 Beyond full attention', nextHref: '#/2.14/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Which head count sets the cache size', step: 3 },
    { text: 'What MQA and GQA save and what they risk', step: 7 },
    { text: 'How MLA keeps a latent instead of K and V', step: 8 },
    { text: 'Read the cache of a model from its config', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t2-fewer-kv-heads.py', import.meta.url), 'The cache of Qwen3-8B with other K and V head counts and the floor of one decode step, a toy that averages K and V heads, and a toy that keeps a latent. Change the seed or the head counts and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t2-fewer-kv-heads/math.js'),
  },
};
