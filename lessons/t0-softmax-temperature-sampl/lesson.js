// Lesson 0.5: softmax, temperature and sampling basics. Every fact comes from ./math.js; no number is typed here
// (tests/check-t0-softmax-temperature-sampl.mjs fails if one is).
import {
  story, quiz, say, FORMULA, CMD, PROMPT, TOKENS, SCORES, TEMPS, TOPK, TOPP, BIG, SMALL, QW, HF, QWEN, DRAWS, TAIL, SETTINGS, HFV,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, f1, f2, f3, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const words = TOKENS.map((t) => t.trim()).join(', ');
const top = TOKENS[0].trim();
const T1 = s.temps[2], T05 = s.temps[1], T01 = s.temps[0], T2 = s.temps[3];
const plain = s.tail[0], onlyP = s.tail[1], onlyK = s.tail[2], cool = s.tail[3], qset = s.tail[4];
const tableToy = (title, cols, rows, hero, hot) => tableCard(title, cols, rows, hero, hot);
const C3 = [['word', 14, 'start'], ['score', 210, 'end'], ['chance', 406, 'end']];

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'Many scores in, one token out',
    body: [
      `<p>At every step the model (here Qwen3-8B) gives one number to each token in its vocabulary: ${fmtInt(QW.V)} of them, from its config.json. Such a number is a <b>score</b> (code and papers also say <b>logit</b>). It can be any size, even negative. The engine must now choose one token to write.</p>`,
      `<p>Three small tools decide how. <b>Softmax</b> turns scores into chances. <b>Temperature</b> makes the chances sharper or flatter. <b>Top-k</b> and <b>top-p</b> cut away tokens we do not want to risk. We read the Hugging Face transformers code of ${HFV} to see exactly how.</p>`,
      `<p>Our example is a toy, made up by us and not output of any model: after ${raw(PROMPT)} the model scores ${TOKENS.length} words (${words}). Later we add ${fmtInt(s.tailN)} rare words. No GPU or model was run for this lesson.</p>`,
    ],
    callout: { kind: 'insight', text: 'The model only gives scores. Choosing a token is a separate step with its own settings.' },
    changes: [['+', 'one token chosen per step']], metrics: chips('after the last layer', 'a little arithmetic', `${fmtInt(QW.V)} scores`),
    scene: () => textCard('One step of choosing a token', [
      'the model scores every token',
      'softmax: scores to chances',
      'temperature, top-k, top-p reshape them',
      'one token is drawn',
    ], 'scores to one token'),
  },
  {
    short: 'Softmax', chapter: 'concept', title: 'Softmax turns scores into chances',
    body: [
      `<p>${FORMULA.softmax}. Here e raised to a power is the exponential: it is always above zero and grows fast. Dividing by the total makes the chances add to one.</p>`,
      `<p>Two things follow. Every token gets some chance, even a very low score. And the order never changes: the higher the score, the higher the chance. In our toy ${top} has a score of ${f1(SCORES[0])} and gets ${pct(s.base[0])}; ${TOKENS[5].trim()} has ${f1(SCORES[5])} and gets ${pct(s.base[5])}.</p>`,
      `<p>The gaps count, not the sizes. A gap of ${f1(SCORES[0] - SCORES[1])} between ${top} and ${TOKENS[1].trim()} is large, so ${top} gets most of the chance (our arithmetic).</p>`,
    ],
    callout: { kind: 'tip', text: 'Softmax keeps the order of the scores and only changes how they are shared out.' },
    changes: [['+', 'scores become chances that add to one']], metrics: chips('before sampling', 'one exp per token', `${pct(s.base[0])} for ${top}`),
    scene: () => tableToy('Our toy after the prompt', C3, TOKENS.map((t, i) => [t.trim(), f1(SCORES[i]), pct(s.base[i])]), `${top} leads`, 0),
  },
  {
    short: 'Gaps', chapter: 'concept', title: 'Only the gaps between scores matter',
    body: [
      `<p>Add the same number to every score and the chances do not move. That is why code subtracts the highest score first (${FORMULA.shift}) before it takes exponentials: the biggest number becomes zero and nothing grows out of range.</p>`,
      `<p>We tried it. The scores ${BIG.join(', ')} and ${SMALL.join(', ')} have the same gaps and give the same chances: ${s.big.map(f3).join(', ')}. Without the subtraction, exp of ${BIG[0]} overflows in ordinary double-precision numbers (JavaScript gives infinity, Python raises an error), and then infinity divided by infinity is not a number.</p>`,
      `<p>So when you hand-write a softmax, subtract the highest score first. The answer is the same and it cannot overflow.</p>`,
    ],
    callout: { kind: 'tip', text: 'Subtract the largest score before the exponential: same chances, no overflow.' },
    changes: [['~', 'subtract the highest score first']], metrics: chips('inside softmax', 'one subtraction', 'same chances'),
    scene: () => tableToy('Same gaps, same chances (our run)', [['scores', 14, 'start'], ['chances', 406, 'end']], [
      [BIG.join(' '), s.big.map(f3).join(' ')],
      [SMALL.join(' '), s.small.map(f3).join(' ')],
    ], 'only gaps count', 0),
  },
  {
    short: 'Greedy', chapter: 'concept', title: 'Greedy: always the top one',
    body: [
      `<p>The simplest rule: write the token with the highest score. Softmax keeps the order, so the highest score is also the highest chance and no softmax is needed. In transformers this is the plain path: ${raw(say('greedyCode'))}. It is the default, because the setting is ${raw(say('defSample'))}.</p>`,
      `<p>It is the same every run. In our toy it writes ${top} every time. But a model's authors may advise against it. The Qwen3-8B card says: "${say('qwenGreedy').replace(/\*\*/g, '')}" That is their statement, not our test.</p>`,
      `<p>Qwen3-8B's own generation_config.json turns sampling on (${raw(say('qwenJsonS'))}), so a library reading that file will sample unless you say otherwise.</p>`,
    ],
    callout: { kind: 'warn', text: 'Greedy repeats exactly, but check the model card: some models do worse with it.' },
    changes: [['+', 'argmax: one fixed choice']], metrics: chips('token choice', 'no softmax needed', `always ${top}`),
    scene: () => textCard('Greedy decoding', [
      'take the highest score',
      'same reply every run',
      'transformers: sampling off',
      'some model cards advise against it',
    ], 'one fixed choice'),
  },
  {
    short: 'Temperature', chapter: 'concept', title: 'Temperature: sharper or flatter',
    body: [
      `<p>Temperature (T) divides every score before softmax: ${FORMULA.temp}. In transformers it is one line, ${raw(say('tempCode'))}. Hinton and colleagues write the same softmax with a knob, "${say('hintonT')}", and note: "${say('hintonSoft')}"</p>`,
      `<p>Below one, the gaps grow, the top token gains and the reply gets more predictable. Above one, the gaps shrink. In our toy ${top} gets ${pct(T01.pr[0])} at T ${f1(T01.T)}, ${pct(T05.pr[0])} at T ${f1(T05.T)}, ${pct(T1.pr[0])} at T ${f1(T1.T)} and ${pct(T2.pr[0])} at T ${f1(T2.T)}. The order never changes.</p>`,
      `<p>The transformers docs say: "${say('tempDoc')}" Zero is refused: the code requires a temperature that "${say('tempPos')}" and, for exactly zero, adds "${say('tempGreedy')}" And one trap: "${say('tempTip')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'Temperature does not remove any token; it reshapes how much chance the top ones get.' },
    changes: [['+', 'divide scores by T']], metrics: chips('before softmax', 'one division per token', `${pct(T05.pr[0])} at T ${f1(T05.T)}`),
    scene: () => tableToy(`Chance of ${top} by temperature`, [['T', 14, 'start'], ['chance', 406, 'end']], s.temps.map((t) => [f1(t.T), pct(t.pr[0])]), 'lower T, sharper', 2),
  },
  {
    short: 'Sampling', chapter: 'concept', title: 'Sampling: draw by the chances',
    body: [
      `<p>With sampling on, transformers computes ${raw(say('sampleCode'))} and then draws one token by those chances: ${raw(say('multinomial'))}. A token with ${pct(s.base[1])} is picked about that often.</p>`,
      `<p>We ran it with a seeded random generator (Park-Miller, ${raw(CMD.seed)}, the same in the Python cell). ${fmtInt(DRAWS)} draws at T ${f1(T1.T)} gave the counts in the table, close to the chances.</p>`,
      `<p>So two runs of the same prompt differ, and a rare word does appear now and then. The next tools limit that risk.</p>`,
    ],
    callout: { kind: 'insight', text: 'Sampling is a weighted dice roll: over many draws the counts follow the chances.' },
    changes: [['+', 'a random draw, not argmax']], metrics: chips('after softmax', 'one random number', `${fmtInt(s.toyDraws[0])} ${top} draws`),
    scene: () => tableToy(`${fmtInt(DRAWS)} draws, our toy`, [['word', 14, 'start'], ['chance', 210, 'end'], ['drawn', 406, 'end']], TOKENS.map((t, i) => [t.trim(), pct(s.base[i]), fmtInt(s.toyDraws[i])]), 'draws follow chances', 0),
  },
  {
    short: 'Top-k', chapter: 'concept', title: 'Top-k: keep the best few',
    body: [
      `<p>Top-k keeps only the k tokens with the highest scores. The transformers docs: "${say('topKDoc')}" The code finds the k-th best score and removes everything below it: ${raw(say('topKCode'))}. Our reading: the removed tokens are set to the filter value, which the docs give as ${raw(say('filterInf'))} so the softmax that follows gives them zero.</p>`,
      `<p>In our toy with k at ${TOPK}, ${TOKENS.filter((_, i) => i < TOPK).map((t) => t.trim()).join(', ')} stay and hold ${pct(s.kMass)} of the chance. After the cut the chances are shared out again and add to one: ${s.kPr.filter((_, i) => i < TOPK).map((p) => pct(p)).join(', ')}.</p>`,
      `<p>In transformers the default is ${raw(say('defTopK'))}, and a code comment says these filters are "${say('warpOnly')}". Qwen3-8B advises ${QWEN.think.k}: that keeps ${QWEN.think.k} of ${fmtInt(QW.V)} tokens, ${pct(s.kShare, 3)} (our arithmetic). Our reading: k is the same whether the model is sure or unsure.</p>`,
    ],
    callout: { kind: 'tip', text: 'Top-k drops everything outside the k best tokens, then shares the chance again.' },
    changes: [['-', 'tokens below the k-th best']], metrics: chips('after temperature', 'one sort', `${pct(s.kMass)} kept`),
    scene: () => tableToy(`Top-k at ${TOPK}`, C3.map((c, i) => (i === 1 ? ['before', 210, 'end'] : i === 2 ? ['after', 406, 'end'] : c)), TOKENS.map((t, i) => [t.trim(), pct(s.base[i]), pct(s.kPr[i])]), 'keep the best few', 0),
  },
  {
    short: 'Top-p', chapter: 'concept', title: 'Top-p: keep enough to reach p',
    body: [
      `<p>Top-p (also called nucleus sampling) keeps the smallest set of top tokens whose chances add up to p. The transformers docs: "${say('topPDoc')}" Holtzman and colleagues: "${say('nucleusDef')}"</p>`,
      `<p>In our toy with p at ${f2(TOPP)} and T ${f1(T1.T)}, ${top} alone is short of it, so ${TOKENS[1].trim()} joins: ${s.pKept} tokens hold ${pct(s.pMass)}. The set size follows the model. At T ${f1(T05.T)} the set is ${T05.keptP} token; at T ${f1(T2.T)} it grows to ${T2.keptP}.</p>`,
      `<p>This is the difference from top-k: a sure model keeps few tokens, an unsure one keeps many (our reading of the two rules).</p>`,
    ],
    callout: { kind: 'insight', text: 'Top-p adapts: the set grows when the model is unsure and shrinks when it is sure.' },
    changes: [['-', 'tokens outside the top-p set']], metrics: chips('after top-k', 'sort and running sum', `${s.pKept} tokens kept`),
    scene: () => tableToy(`Tokens kept by top-p ${f2(TOPP)}`, [['temperature', 14, 'start'], ['kept', 406, 'end']], s.temps.map((t) => [`T ${f1(t.T)}`, String(t.keptP)]), 'the set adapts', 2),
  },
  {
    short: 'Rare words', chapter: 'concept', title: 'The long tail of rare words',
    body: [
      `<p>A real vocabulary has ${fmtInt(QW.V)} tokens, nearly all of them unlikely. Together they can hold real chance. Holtzman and colleagues: "${say('tail')}"</p>`,
      `<p>To see it, we added ${fmtInt(s.tailN)} made-up rare words to the toy (scores from ${f1(TAIL.start)} downward in steps of ${TAIL.step}). With plain sampling at T ${f1(plain.T)} they hold ${pct(plain.share)} of the chance, and ${fmtInt(plain.drawn)} of ${fmtInt(DRAWS)} draws are a rare word. Top-p alone keeps ${onlyP.kept} tokens and cuts it to ${pct(onlyP.share)}; top-k ${QWEN.think.k} alone, to ${pct(onlyK.share)}; a cool T ${f1(cool.T)} alone, to ${pct(cool.share)}. All three together keep ${qset.kept} token: our toy's top word is far ahead.</p>`,
      `<p>The order in the transformers loop is temperature, then top-k, then top-p (our reading of the code order: first ${raw(say('orderT'))}, then ${raw(say('orderK'))}, then the top-p one). These sizes belong to our toy, not to any real model.</p>`,
    ],
    callout: { kind: 'warn', text: 'Pure sampling can pick rare words; temperature, top-k and top-p each cut that risk.' },
    changes: [['-', `rare-word chance ${pct(plain.share)} → ${pct(qset.share)}`]], metrics: chips('after softmax', 'a sort or a sum', `${pct(plain.share)} → ${pct(qset.share)}`),
    scene: () => barsCard('Chance of a rare word (our toy)', s.tail.map((t) => ({ label: t.name, v: Math.max(t.share, 0.0005), text: pct(t.share), color: t.share > 0.05 ? COL.changed : t.share > 0.002 ? COL.mixed : COL.hit })), 'cut the tail'),
  },
  {
    short: 'Settings', chapter: 'result', title: 'Settings to carry forward',
    body: [
      `<p>The Qwen3-8B card says: "${say('qwenThink')}". For the non-thinking mode: "${say('qwenPlain')}" Its generation_config.json holds ${raw(say('qwenJsonT'))} ${raw(say('qwenJsonK'))} ${raw(say('qwenJsonP'))} and the transformers docs say of each setting: "${say('fromJson')}"</p>`,
      `<p>So the chain is: scores, divide by T, softmax, cut by top-k, cut by top-p, draw. Greedy skips all of it. In transformers the call is ${raw(CMD.sample)}; with ${raw(CMD.greedy)} the temperature and the cuts are ignored. Defaults when nothing is set: T ${f1(HF.temperature)}, top-k ${HF.topK}, top-p ${f1(HF.topP)} (and sampling off).</p>`,
      `<p>Next: how wrong is a chance that the model gave, and how far apart are two sets of chances (lesson 0.6).</p>`,
    ],
    callout: { kind: 'tip', text: 'Copy the sampling values from the model card, turn sampling on, and check what your server really got.' },
    changes: [['+', 'temperature, top-k, top-p, draw']], metrics: chips('all', 'three settings', 'a controlled draw'),
    scene: () => textCard('Choosing a token, in order', [
      'scores from the model',
      'divide by temperature, softmax',
      'cut with top-k, then top-p',
      'draw one (or take the top)',
    ], 'scale, cut, draw'),
  },
];

export const lesson = {
  id: 't0-softmax-temperature-sampl', number: '0.5', track: 'Track 0: Maths and tools', section: 'Lessons',
  title: 'Softmax, temperature and sampling basics',
  summary: 'How scores become chances, what temperature, top-k and top-p do to them, shown on a made-up next-word choice and read in the Hugging Face transformers code.',
  minutes: 12, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '0.6 Cross-entropy, perplexity and KL', nextHref: '#/0.6/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'How softmax turns scores into chances', step: 2 },
    { text: 'What temperature does', step: 5 },
    { text: 'How top-k and top-p cut tokens', step: 7 },
    { text: 'Why the tail of rare words matters', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t0-softmax-temperature-sampl.py', import.meta.url), 'Softmax, temperature, top-k and top-p on the toy next-word choice, and the seeded draws. Change a score, the temperature or the cut and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t0-softmax-temperature-sampl/math.js'),
  },
};
