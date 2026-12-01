// Lesson 2.10: RoPE, position as rotation. Every fact comes from ./math.js; no number is typed here
// (tests/check-t2-rope-position-as.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, CFG, BLEU, NUMS, WORK, DEEPER, SOURCES, CHECKED, SMOL, fmtInt, f1, f2, f3, f6, f8,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), t = s.t, w = s.w;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const sg = (x) => (x < 0 ? '−' : '') + f3(Math.abs(x));
const ex = t.same[1], far = t.same[3];

const steps = [
  {
    short: 'The gap', chapter: 'problem', title: 'Attention does not know the order of words',
    body: [
      `<p>In lesson 2.4 the score of a query and a key came from a dot product of two vectors. That number depends on what the two tokens are, not on where they sit. Shuffle the tokens and every pair still gets its old score. The RoFormer paper says it plainly (PLMs are pretrained language models): "${say('agnostic')}".</p>`,
      `<p>So the model needs the position put in some other way. This lesson builds the way most open models use today, <b>RoPE</b> (rotary position embedding). We work on a toy head you can read in full, with whole-number q and k from a seeded generator: q = (${t.q.join(', ')}) and k = (${t.k.join(', ')}), and their plain dot product is ${t.plain}, wherever they sit. The Python cell on this page prints every line quoted here. At the end we read the same numbers off Qwen3-8B.</p>`,
    ],
    callout: { kind: 'insight', text: 'A dot product of content alone cannot tell "the word before me" from "a word far away".' },
    changes: [['+', 'the question: how does position get into the score?']], metrics: chips('inside attention', 'nothing yet', 'order is invisible'),
    scene: () => textCard('Attention without position', [
      'the score depends on the two contents',
      'move a token: the score stays the same',
      'so word order is lost',
    ], 'content only'),
  },
  {
    short: 'The aim', chapter: 'concept', title: 'The aim: a score that knows the distance',
    body: [
      `<p>What we want, in one line: the score of a query at position m and a key at position n should depend on their contents and on the <b>distance</b> m − n, and on nothing else. Our reading of why: a pattern such as "look at the word just before me" should work at the start of a text and far into it, with no new learning.</p>`,
      `<p>The paper puts it this way: "${say('idea')}" Older methods add a position vector to the input. The paper contrasts them: "${say('additive')}", and then "${say('mult')}" Instead of adding something to q and k, RoPE turns them.</p>`,
    ],
    callout: { kind: 'tip', text: 'Relative means: only the gap between two tokens counts, not where the pair sits in the text.' },
    changes: [['+', 'the target: score from content and distance only']], metrics: chips('on q and k', 'no new weights', 'distance-only position'),
    scene: () => textCard('What we want', [
      'same content, same distance: same score',
      'at the start of the text or far into it',
      'the position enters by turning q and k',
    ], 'distance, not place'),
  },
  {
    short: 'One pair', chapter: 'concept', title: 'Turning one pair of numbers',
    body: [
      `<p>Take two numbers of a vector as a point on a flat sheet, such as (${t.q[0]}, ${t.q[1]}), the first pair of our toy q. To <b>rotate</b> it by an angle is to swing it around the middle of the sheet without changing its distance from the middle. Angles here are in radians; one full turn is about ${f2(w.waveFirst)} radians.</p>`,
      `<p>RoPE turns the pair by position × an angle per token. In the toy the first pair gets ${f1(t.th[0])} radian per token, so position one turns it by one radian, position two by two, and so on. The first pair of q lands at (${f2(t.first[0])}, ${f2(t.first[1])}) at position one and (${f2(t.second[0])}, ${f2(t.second[1])}) at position two.</p>`,
      `<p>A turn keeps the length. The paper calls the turning matrix orthogonal, which means it keeps lengths: "${say('orth')}" In the toy, the squared length of q is ${t.norm.before} before and ${f6(t.norm.after)} after turning to position ${CFG_FAR()}: the turn only adds position, it does not change how big q is.</p>`,
    ],
    callout: { kind: 'insight', text: 'A rotation moves a vector around without stretching it, so position is added without changing its size.' },
    changes: [['+', 'q and k pairs turned by position × angle']], metrics: chips('per pair of numbers', 'one cos and one sin', 'same length'),
    scene: () => tableCard('First pair of q, turned (toy)', [['position', 14, 'start'], ['first number', 250, 'end'], ['second number', 406, 'end']], [
      [String(NUMS[0]), String(t.q[0]), String(t.q[1])],
      [String(NUMS[1]), f2(t.first[0]), f2(t.first[1])],
      [String(NUMS[2]), f2(t.second[0]), f2(t.second[1])],
      [String(NUMS[3]), f2(t.third[0]), f2(t.third[1])],
    ], 'turned, not stretched', 1),
  },
  {
    short: 'The trick', chapter: 'concept', title: 'Turn q by its place, k by its own: only the gap is left',
    body: [
      `<p>For two flat vectors, the dot product is ${raw(FORMULA.score)}. It depends on the lengths and on the angle between the two vectors (lesson 0.1). Turn q by its position m times the angle per token, and k by its position n times the same angle. The angle between them changes by the difference: ${raw(FORMULA.between)}. The lengths do not change.</p>`,
      `<p>So the score depends on m and n only through m − n. Check it on the toy (our arithmetic): at positions ${t.same.map((x) => `${x.m} and ${x.n}`).join('; ')} the distance is always ${ex.dist}, and the score is ${sg(s.sameScore)} each time, a spread of ${f6(s.sameSpread)} up to rounding.</p>`,
      `<p>This holds for the toy and by the arithmetic above for any vectors. It is exact for the rotation; whether a trained model uses it well is a separate matter.</p>`,
    ],
    callout: { kind: 'insight', text: 'q at place m and k at place n: the angle between them is the gap times the angle per token.' },
    changes: [['+', 'the score depends on m − n only']], metrics: chips('in the score', 'no extra work', `${sg(s.sameScore)} at all places`),
    scene: () => tableCard(`Same distance, four places (toy)`, [['positions', 14, 'start'], ['distance', 230, 'end'], ['score', 406, 'end']],
      t.same.map((x) => [`${x.m} and ${x.n}`, String(x.dist), sg(x.score)]), 'same gap, same score', 3),
  },
  {
    short: 'Many pairs', chapter: 'concept', title: 'Many pairs, each turning at its own speed',
    body: [
      `<p>A real head has more than two numbers. The paper (the inner product is the dot product): "${say('subspaces')}" Each pair gets its own angle per token: ${raw(FORMULA.angle)}. The <b>base</b> is a constant picked by the model's designers; the toy uses ${t.base}.</p>`,
      `<p>In the toy that gives ${s.d.pairs} pairs with angles ${t.th.map(f3).join(' and ')} per token, from ${raw(EXPR.toyAngles)}. The first pair is fast: a few tokens apart already look different. The second is slow: it only tells tokens far apart from each other. Our reading: like the hands of a clock, one for fine time and one for coarse time.</p>`,
      `<p>The score is the sum over pairs, and each pair's part depends on the gap (the step before). A short check (our arithmetic): the sum written out pair by pair, with one cosine and one sine each, agrees with the rotated vectors to within ${f6(t.closedDiff)}.</p>`,
    ],
    callout: { kind: 'tip', text: 'Fast pairs separate near tokens, slow pairs separate far ones; together they give the distance.' },
    changes: [['+', 'one angle per pair, from the base']], metrics: chips('per head', `${s.d.pairs} pairs in the toy`, 'near and far both'),
    scene: () => tableCard('Angle per token, toy', [['pair', 14, 'start'], ['angle per token', 406, 'end']],
      t.th.map((x, i) => [`pair ${i}`, f3(x)]), 'one speed per pair', 0),
  },
  {
    short: 'By distance', chapter: 'concept', title: 'The score as the distance grows',
    body: [
      `<p>Keep q and k fixed and move the key further back. The toy's scores for distances ${t.curve[0].dist} to ${t.curve[t.curve.length - 1].dist} are in the table: they swing between ${sg(s.minCurve)} and ${sg(s.maxCurve)}. At distance zero there is no turn at all, so the score is the plain dot product, ${t.plain}.</p>`,
      `<p>The swings come from the cosine and the sine of each pair, and which pairs matter is set by what q and k contain. In a trained model the learned matrices (lesson 2.4) decide that, so the same distance can give a high score for one pair of tokens and a low one for another. That is what we want.</p>`,
      `<p>The paper adds a claim about its setting: "${say('decay')}" It says one can prove this; we have not checked the proof, and our toy has only ${s.d.pairs} pairs and does not show a decay.</p>`,
    ],
    callout: { kind: 'warn', text: 'A distance does not mean "less" or "more": what a distance scores depends on the content of q and k.' },
    changes: [['~', 'score changes with distance, set by content']], metrics: chips('per distance', 'one rotation', `${sg(s.minCurve)} to ${sg(s.maxCurve)}`),
    scene: () => tableCard('Toy score by distance (q, k fixed)', [['distance', 14, 'start'], ['score', 406, 'end']],
      t.curve.map((c) => [String(c.dist), sg(c.score)]), 'content sets the shape', 0),
  },
  {
    short: 'In code', chapter: 'concept', title: 'The rotation in code',
    body: [
      `<p>Hugging Face's Qwen3 code does the turn with two helpers. First the angles: ${code('invFreq')} (that is ${raw(FORMULA.perToken)} in code; the position is multiplied in later). Then each pair is turned by multiplying by a cosine and a sine: ${code('applyQ')}, and ${code('applyK')} for the key. The helper line ${code('rotHalf')} swaps the two numbers of each pair and flips one sign.</p>`,
      `<p>One detail trips people up. The paper pairs neighbours: number ${NUMS[0]} with number ${NUMS[1]}, number ${NUMS[2]} with number ${NUMS[3]}. The code pairs ${raw(FORMULA.halves)}; it builds the angles once and repeats them: ${code('twice')}. Both are a turn of the same pairs, only numbered differently. In the toy (our arithmetic) the two layouts give scores that differ by at most ${f6(t.layoutDiff)}.</p>`,
    ],
    callout: { kind: 'warn', text: 'A trained checkpoint expects one pairing layout. Port the code with the other one and the outputs change.' },
    changes: [['+', 'cos and sin tables, rotate_half']], metrics: chips('per layer', 'a few multiplies', 'same maths, two layouts'),
    scene: () => textCard('Two ways to number the pairs', [
      `paper: (number ${NUMS[0]}, number ${NUMS[1]}), (number ${NUMS[2]}, number ${NUMS[3]})`,
      'Hugging Face code: (number i, number i + half)',
      'same turn, same scores, if used on both q and k',
    ], 'two layouts, one rotation'),
  },
  {
    short: 'In the layer', chapter: 'concept', title: 'Where it sits: q and k only, before the cache',
    body: [
      `<p>In Qwen3's attention, the query goes through its norm (lesson 2.5): ${code('qNorm')} The key is treated the same way. Then one call turns both: ${code('qkOnly')} The value is not turned. Our reading: the value is what a token hands over once chosen; only the match of q and k needs to know the distance.</p>`,
      `<p>Next the keys go into the cache: ${code('cacheAfter')} The turn comes first, so the cache holds keys already turned by their own positions (our reading of the order of these lines). A key is turned once and kept (lesson 2.9). The new token's query is turned at its own position and meets them.</p>`,
      `<p>RoPE adds no learned weights: the angles are made from the config, and the code registers them as ${code('regBuf')} (our reading: not part of the saved weights).</p>`,
    ],
    callout: { kind: 'insight', text: 'Only q and k are turned. Keys are turned before they are cached, so the cache needs no extra work per step.' },
    changes: [['~', 'q and k turned, v left alone']], metrics: chips('in the attention layer', 'no extra weights', 'cache holds turned keys'),
    scene: () => textCard('Order inside one attention layer', [
      'project q, k, v; norm q and k',
      'turn q and k by their positions',
      'put the turned k and v in the cache',
      'scores, softmax, mix v',
    ], 'turn q and k, not v'),
  },
  {
    short: 'Qwen3-8B', chapter: 'concept', title: 'The same numbers inside Qwen3-8B',
    body: [
      `<p>From config.json: head size ${CFG.headDim}, ${code('cTheta')} (that is the base), ${code('cMax')} and ${code('cScale')} (no scaling trick; a plain rotation). So ${EXPR.pairs} per head, and the angles go from ${f6(w.thFirst)} per token (pair ${w.firstPair}) down to ${f8(w.thLast)} (pair ${w.lastPair}), our arithmetic from the code's formula.</p>`,
      `<p>A full turn takes ${f2(w.waveFirst)} tokens for pair ${w.firstPair} and about ${fmtInt(Math.round(w.waveLast))} tokens for the slowest pair. Within the config's ${fmtInt(CFG.maxPos)} positions, ${w.full} of the ${w.pairs} pairs turn at least once and ${w.slow} do not; the slowest turns ${f3(w.turnsLast)} of a turn (${EXPR.turns}).</p>`,
      `<p>So a head has fast pairs for fine order and slow pairs for coarse place. A large base makes the slow ones slower, which suits long contexts (our reading; the base is a design choice we did not test).</p>`,
    ],
    callout: { kind: 'tip', text: 'To read a model\'s rotary setup: head size, the base (rope_theta), any scaling, and its position limit.' },
    changes: [['+', `${w.pairs} pairs of angles per head`]], metrics: chips('every layer', `${w.pairs} pairs per head`, `${w.slow} slow pairs`),
    scene: () => tableCard('Qwen3-8B, one head', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['pairs', String(w.pairs)],
      [`pair ${w.firstPair}, tokens per turn`, f2(w.waveFirst)],
      [`pair ${w.lastPair}, tokens per turn`, fmtInt(Math.round(w.waveLast))],
      [`pairs not yet turned once`, String(w.slow)],
    ], 'fast and slow pairs', 3),
  },
  {
    short: 'NoPE layers', chapter: 'concept', title: 'Some layers skip the rotation: NoPE',
    body: [
      `<p>Not every layer has to turn q and k. <b>NoPE</b> (no position encoding) means a layer that skips the rotation, so its scores come from content alone. ${SMOL}, a small open model, mixes the two. Its blog lists it under architecture (an ablation is a test with one part removed): "${say('nope')}"</p>`,
      `<p>Read that sentence as the ${SMOL} team's own report on their own model. The blog does not give the test setup in that sentence, and we did not rerun it. Our reading: the other layers keep the rotation of this lesson, so the model still gets distance from them, and the layers without it are the ones the team ties to long text.</p>`,
    ],
    callout: { kind: 'warn', text: 'NoPE is a choice per layer, not a switch for the whole model. The evidence here is one team reporting on its own model.' },
    changes: [['~', 'some layers skip the turn of q and k']], metrics: chips('in chosen layers', 'no turn at all', 'content only'),
    scene: () => textCard('Two kinds of layer in a NoPE mix', [
      'rotation layers: q and k turned by position',
      'NoPE layers: no turn, content only',
      `reported by the ${SMOL} team, not rerun here`,
    ], 'skip the turn in some layers'),
  },
  {
    short: 'Limits', chapter: 'concept', title: 'What this does not give you',
    body: [
      `<p>Slow pairs have turned only a fraction of a cycle within the config's limit. Our reading: the model has then seen only part of their cycle in training, and a longer text would show angles it never met. This is the failure that the context-stretching methods of lesson 2.11 are for; we have not run any model here.</p>`,
      `<p>The paper's own evidence is modest. On the WMT English to German translation task (a standard test set) its model scored ${f1(BLEU.rope)} BLEU against ${f1(BLEU.base)} for the baseline ("${say('bleu')}"; BLEU is a translation score, higher is better). That is a small gap in one test. The authors also write that "${say('noWhy')}" for why it does well on long texts.</p>`,
    ],
    callout: { kind: 'warn', text: 'RoPE gives distance-only scores. It does not by itself make a model read lengths it never trained on.' },
    changes: [['-', 'no promise about unseen lengths']], metrics: chips('at long context', `${w.slow} pairs under one turn`, 'see lesson 2.11'),
    scene: () => tableCard('What is shown, what is not', [['claim', 14, 'start'], ['status', 406, 'end']], [
      ['score depends on distance', 'shown by maths'],
      ['paper: BLEU gain', 'small, one test'],
      ['any length works', 'not claimed'],
    ], 'read the limits', 2),
  },
  {
    short: 'Recap', chapter: 'result', title: 'Position as rotation, in one picture',
    body: [
      `<p>Per head: split the numbers into pairs, give each pair an angle per token, turn q by its position and k by its own, then take the dot product as usual. The score now depends on content and on the distance, and the turn changes no lengths and adds no weights.</p>`,
      `<p>What this lesson did not show: what trained models do with the distances, any measured quality or speed, and how to read longer text than the model trained on. We ran no GPU. The next lesson is about stretching context (lesson 2.11).</p>`,
    ],
    callout: { kind: 'tip', text: 'Turn q and k by position; the dot product keeps only the gap. That is the whole idea.' },
    changes: [['+', 'relative position without new weights']], metrics: chips('all', 'a cos and a sin', 'distance in the score'),
    scene: () => textCard('RoPE in four moves', [
      'split q and k into pairs of numbers',
      'one angle per token for each pair',
      'turn q and k by position times angle',
      'dot product: only the distance is left',
    ], 'turn, then compare'),
  },
];

function CFG_FAR() { return far.m; }

export const lesson = {
  id: 't2-rope-position-as', number: '2.10', track: 'Track 2: Transformers and LLMs', section: 'Lessons',
  title: 'RoPE: position as rotation',
  summary: 'How turning each pair of numbers in q and k by its position makes the attention score depend on the distance only, shown on a toy head and read off Qwen3-8B.',
  minutes: 13, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '2.11 Stretching context', nextHref: '#/2.11/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why attention alone cannot tell order', step: 1 },
    { text: 'How a turn makes the score depend on distance only', step: 4 },
    { text: 'Why each pair turns at its own speed', step: 5 },
    { text: 'Where RoPE sits in Qwen3-8B and what it does not fix', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t2-rope-position-as.py', import.meta.url), 'A toy head of size four: turn q and k by position, check that the same distance gives the same score at four places, and see the angles of Qwen3-8B. Change the seed or the base and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t2-rope-position-as/math.js'),
  },
};
