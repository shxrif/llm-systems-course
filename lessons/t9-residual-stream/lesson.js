// Lesson 9.8: the residual stream. Every fact comes from ./math.js; no number is typed here
// (tests/check-t9-residual-stream.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, TOY, NAMES, STOPS, SOURCES, CHECKED, WORK, DEEPER, TF, fmtInt, f2, f3,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), q = s.q, t = s.t;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, reads, shows) => ({ where: metric(where, 'where it happens'), reads: metric(reads, 'what it reads'), shows: metric(shows, 'what you learn') });
const V = TOY.vocab, ans = V[TOY.answer], dec = V[TOY.decoy];
const sgn = (x) => (x < 0 ? '-' : '') + f2(Math.abs(x));

const steps = [
  {
    short: 'The question', chapter: 'problem', title: 'Where did the answer appear?',
    body: [
      `<p>A language model ends by choosing a next token. Somewhere between the input and that choice the answer was formed. The question for this lesson: after which layer is it there, and how far can we trust a tool that claims to show it?</p>`,
      `<p>The thing to look at is the <b>residual stream</b>: the running list of numbers (a vector) that each layer reads from and adds to. Qwen3-8B keeps ${fmtInt(q.H)} numbers per position and has ${q.L} layers (its config.json). A <b>layer</b> here is one repeat of attention then an MLP (a small feed-forward network), as in lesson 2.5.</p>`,
      `<p>We cannot run Qwen3-8B here, so we follow a toy of ours: ${TOY.d} numbers per position, ${V.length} tokens, ${TOY.layers} layers, seeded random numbers, built so that its answer is the token ${ans}. It is not a trained model and proves nothing about real ones. It lets us check every rule on the page by running it.</p>`,
    ],
    callout: { kind: 'insight', text: 'One object, the stream, holds everything a layer passes on. Reading it is how we ask where the answer is.' },
    changes: [['+', 'a stream to read, layer by layer']], metrics: chips('input to output', 'the stream', 'where the answer forms'),
    scene: () => textCard('The question', [
      'the model writes an answer token',
      'each layer reads and adds to the stream',
      'after which layer is the answer there?',
      'and can the reading mislead?',
    ], 'where did it appear?'),
  },
  {
    short: 'Running sum', chapter: 'concept', title: 'The stream is a running sum',
    body: [
      `<p>The Anthropic circuits paper says it plainly: "${say('sum')}" And: "${say('channel')}"</p>`,
      `<p>Count the writes in Qwen3-8B. The embedding writes once. Each of the ${q.L} layers writes twice, once from attention and once from its MLP. So ${EXPR.writes} writes (our arithmetic from the config). Whatever the last layer holds is the embedding plus all of them.</p>`,
      `<p>Our toy has the same shape with fewer parts: ${NAMES.length} writes, named the ${NAMES[0]}, the ${NAMES[1]}, the ${NAMES[2]} and so on.</p>`,
    ],
    callout: { kind: 'tip', text: `${FORMULA.stream}.` },
    changes: [['+', `${q.writes} writes in Qwen3-8B`]], metrics: chips('every layer', 'earlier writes', `${q.writes} writes`),
    scene: () => tableCard('Writes to the stream, Qwen3-8B', [['source', 14, 'start'], ['count', 406, 'end']], [
      ['embedding', String(q.writes - 2 * q.L)],
      ['attention, one per layer', String(q.L)],
      ['MLP, one per layer', String(q.L)],
      ['all writes', String(q.writes)],
    ], 'a sum of writes', 3),
  },
  {
    short: 'In the code', chapter: 'concept', title: 'How Qwen3 writes to it',
    body: [
      `<p>The real code, from Transformers ${TF}, shows the pattern in one decoder layer. The layer first normalises a copy: ${code('qIn')} It runs attention on that copy, then adds the result to the untouched original: ${code('qAdd')} The MLP does the same with its own norm: ${code('qMid')} and adds again.</p>`,
      `<p>Our reading of those lines: the stream itself is never normalised inside the layers; each layer reads a normalised copy and adds its output to the stream. (Norms are lesson 1.10.)</p>`,
      `<p>This is the pre-norm layout. The tools in this lesson are made for it: the tuned-lens paper says "${say('prenorm')}".</p>`,
    ],
    callout: { kind: 'insight', text: 'Layers add to the stream; they do not replace it. Anything written stays unless a later layer cancels it.' },
    changes: [['+', 'read a normalised copy, add to the stream']], metrics: chips('each layer', 'a normalised copy', 'adds, never replaces'),
    scene: () => textCard('One decoder layer', [
      'norm a copy of the stream',
      'attention reads the copy',
      'add its output to the stream',
      'norm a copy, MLP, add again',
    ], 'read a copy, add to the stream'),
  },
  {
    short: 'No fixed axes', chapter: 'concept', title: 'A shared space with no fixed axes',
    body: [
      `<p>The stream has many numbers per position, and layers use different parts of it: "${say('subspaces')}" A <b>subspace</b> is a set of directions in the stream; two layers can use separate ones and not disturb each other.</p>`,
      `<p>Nothing in the layout fixes which direction means what. The paper says: "${say('linear')}" One of them: "${say('noBasis')}" The paper makes this point for its simplified model. Our reading: in a real model such as Qwen3 the final norm has its own weight for each number (next steps), so do not assume the axes are free to rotate. Treat a single number as having no promised meaning.</p>`,
      `<p>Why it matters here: an answer can sit in a direction that nothing reads out as a word until a later layer turns it into one. Our reading: a tool that reads the stream as words can miss it. Our toy has exactly such a direction (trap two, below).</p>`,
    ],
    callout: { kind: 'warn', text: 'A direction can hold information without looking like any word.' },
    changes: [['~', 'no single number has a fixed meaning']], metrics: chips('the stream', 'directions', 'hidden room'),
    scene: () => textCard('Subspaces in one stream', [
      'one layer writes direction A',
      'another writes direction B',
      'they do not disturb each other',
      'a later layer reads A and acts',
    ], 'directions, not numbers'),
  },
  {
    short: 'Reading it out', chapter: 'concept', title: 'The last steps are linear, so we can split the score',
    body: [
      `<p>At the end the model does two things (Transformers ${TF}): ${code('qFinal')} then ${code('qLogits')} The head is defined as ${code('qHead')}; Qwen3-8B does not tie it to the embedding (config), so it has ${EXPR.head} weights of its own. This head is the <b>unembedding</b>: one row per token of the vocabulary.</p>`,
      `<p>A <b>logit</b> is a token's raw score before it becomes a probability. The final norm divides the stream by one number, its scale, then multiplies each number by a fixed learned weight (<code>${say('qWeight')}</code> in the same file; our toy leaves that weight at one). Both are fixed steps, so the scoring is a plain sum, so the final score splits into one piece per write: ${FORMULA.attr}. Our term for this: attribution by write.</p>`,
      `<p>In the toy, each write's share of the gap between ${ans} and ${dec} is on the card. The ${NAMES.length} pieces add to ${f3(t.diffSum)}, and the model's own gap is ${f3(t.diff)}. They match because the sum is exact. One write is far larger than the rest: the ${NAMES[6]} write, ${f2(t.diffParts[6])}, which is more than the whole gap because other writes pull it back down.</p>`,
    ],
    callout: { kind: 'tip', text: 'Hold the final scale fixed and the final score is a sum of pieces, one per write. Check that they add up.' },
    changes: [['+', 'one piece of the score per write']], metrics: chips('output head', 'norm, then unembedding', `${f2(t.diffParts[6])} from one write`),
    scene: () => tableCard(`${ans} minus ${dec}, by write (toy)`, [['write', 14, 'start'], ['share', 406, 'end']], NAMES.map((n, i) => [n, sgn(t.diffParts[i])]), 'the pieces add up', 6),
  },
  {
    short: 'The logit lens', chapter: 'concept', title: 'The logit lens: read half-built streams',
    body: [
      `<p>nostalgebraist tried this in a post on GPT-2: "${say('nbIdea')}" He found that "${say('nbConverge')}"</p>`,
      `<p>The <b>logit lens</b> is that trick. Take the stream as it stands after layer k, skip every later write, and push it through the final norm and the unembedding. The tuned-lens paper states it exactly: "${say('lensZero')}" (the residuals are the later layers' writes).</p>`,
      `<p>In the toy we take ${STOPS.length} stops: ${STOPS.join(', ')}. At each, the card shows the top token and the rank of ${ans} among the ${V.length} tokens (one is best).</p>`,
    ],
    callout: { kind: 'insight', text: `${FORMULA.lens}.` },
    changes: [['+', 'a guess at every layer']], metrics: chips('after any layer', 'norm and unembedding', 'a stop-here guess'),
    scene: () => tableCard('The lens at each stop (toy)', [['stop', 14, 'start'], ['top', 270, 'end'], ['rank', 406, 'end']], t.lens.map((l, i) => [STOPS[i], l.top, String(l.rank)]), 'a guess at each stop', 3),
  },
  {
    short: 'It appears', chapter: 'concept', title: 'In the toy, the answer appears at the third layer',
    body: [
      `<p>Read the card: through ${STOPS[1]} the lens ranks ${ans} at ${t.lens[0].rank} and ${t.lens[1].rank} of ${V.length}. After ${STOPS[3]} it is first, with a gap over ${dec} of ${f2(t.lens[3].diff)}. By ${STOPS[4]} the gap is ${f2(t.lens[4].diff)}, the model's own.</p>`,
      `<p>So "where did the answer appear?" has a clean answer in the toy: in the write of the ${NAMES[6]}, whose piece, ${f2(t.diffParts[6])}, is the largest and is bigger than the whole ${f2(t.diff)} gap (other pieces subtract). We built the toy that way, so this is a check of the method, not a discovery. In a real model the same two readings (the lens by stop, the split by write) give clues, with the limits in the next steps.</p>`,
    ],
    callout: { kind: 'tip', text: 'Two readings that should agree: where the lens flips, and which write carries the score.' },
    changes: [['+', 'answer first at the third layer']], metrics: chips(`${STOPS[3]}`, 'the stream so far', `${ans} ranked first`),
    scene: () => barsCard(`${ans} minus ${dec} at each stop (toy)`, t.lens.map((l, i) => ({ label: STOPS[i].replace('the ', ''), v: Math.max(l.diff, 0.05), text: sgn(l.diff), color: l.diff > 0 ? COL.hit : COL.changed })), 'it flips at the third layer'),
  },
  {
    short: 'Trap one', chapter: 'concept', title: 'Trap one: a guess the model throws away',
    body: [
      `<p>Look at ${STOPS[2]}. The lens says ${t.lens[2].top}, the wrong token, and ${ans} is ranked ${t.lens[2].rank} of ${V.length}. Yet the final answer is ${ans}. A write put a decoy in the stream and a later layer removed it.</p>`,
      `<p>So the lens does not show what the model believes on its way. It shows what the model would say if it stopped there. The tuned-lens paper reports a bias of this kind for the logit lens on real models (its figure is for a GPT-Neo model): "${say('biased')}"</p>`,
      `<p>It also reports other failures: "${say('neo')}" and "${say('inputTok')}" In the paper the first is nostalgebraist's finding, and the second was measured on BLOOM and a small OPT model. These are published findings on other models, not on Qwen3.</p>`,
    ],
    callout: { kind: 'warn', text: 'A lens reading is a stop-here guess. A wrong guess in the middle does not mean the model was wrong.' },
    changes: [['~', 'lens guess can differ from the final answer']], metrics: chips(STOPS[2], 'the stream so far', `${t.lens[2].top}, not ${ans}`),
    scene: () => textCard('Lens trap one (toy)', [
      `after the second layer: ${t.lens[2].top}`,
      `the final answer: ${t.finalTop}`,
      'a later layer removed the decoy',
      'a stop-here guess, not a belief',
    ], 'a guess thrown away'),
  },
  {
    short: 'Trap two', chapter: 'concept', title: 'Trap two: information the lens cannot read',
    body: [
      `<p>Now ${STOPS[1]}. The lens ranks ${ans} last, at ${t.lens[1].rank} of ${V.length}. Is nothing there? In the toy, the first MLP wrote into a private direction that the unembedding cannot see: its overlap with every token row is at most ${f3(t.seen)}. The stream holds ${f2(t.stored)} along that direction, and the third layer reads it and writes ${ans}.</p>`,
      `<p>To test whether that write matters, change the run: set it to zero and run again (our ablation; zero is the simplest replacement, and lesson 9.13 shows why the choice matters). The full run leaves a gap of ${f2(t.diff)}. Without the first MLP write, ${ans} drops to rank ${t.abl.store.rank} (top token ${t.abl.store.top}), gap ${f2(t.abl.store.diff)}. Without the decoy write, nothing changes: gap ${f2(t.abl.decoy.diff)}.</p>`,
      `<p>The lens read the decoy as important and the hidden write as empty. Changing the run shows the opposite.</p>`,
    ],
    callout: { kind: 'insight', text: 'The lens showed the unimportant write and missed the important one. Only a change to the run tells them apart.' },
    changes: [['+', 'a cause test: remove one write']], metrics: chips('the first MLP write', 'a hidden direction', `rank ${t.abl.store.rank} without it`),
    scene: () => barsCard(`${ans} minus ${dec}, one write removed (toy)`, [
      { label: 'full run', v: t.diff, text: f2(t.diff), color: COL.hit },
      { label: 'no decoy', v: t.abl.decoy.diff, text: f2(t.abl.decoy.diff), color: COL.hit },
      { label: 'no stored', v: t.abl.store.diff, text: f2(t.abl.store.diff), color: COL.changed },
    ], 'the lens had it backwards'),
  },
  {
    short: 'Better lens', chapter: 'concept', title: 'Repairing the lens, and what it still cannot do',
    body: [
      `<p>Belrose and others kept the idea and fixed the reading: "${say('affine')}" This is the <b>tuned lens</b>. An affine map is a matrix multiply plus a shift. It is trained, so it learns to translate each layer's stream into the unembedding's terms; the plain lens uses no such translation.</p>`,
      `<p>Our reading: a trained map can read information stored in a direction like the toy's, because it is allowed to rotate. It is still a reading. Both lenses answer "what would the output be if the model stopped here", not "which part caused the output".</p>`,
      `<p>For cause, you change the run: replace a write and watch the output (lesson 9.13), or copy a write from another run (lesson 9.14). You capture streams with hooks (lesson 9.2). The next lesson asks what each attention head reads and writes (lesson 9.9).</p>`,
    ],
    callout: { kind: 'tip', text: 'Use a lens to find where to look. Use a change to the run to say what matters.' },
    changes: [['~', 'trained lens for reading, a change for cause']], metrics: chips('after any layer', 'trained map, then head', 'a better guess'),
    scene: () => textCard('Reading versus testing', [
      'plain lens: norm, then unembedding',
      'tuned lens: trained map first',
      'both only read the stream',
      'cause needs a changed run',
    ], 'read, then test'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What to keep',
    body: [
      `<p>The stream is a running sum of writes: the embedding and then ${q.perLayer} per layer, ${q.writes} in Qwen3-8B (our arithmetic). The final score is a sum over writes once the final scale is fixed, so you can split it and check that the pieces add up.</p>`,
      `<p>The logit lens reads a half-built stream as if it were final. In our toy it flips to ${ans} at the third layer, shows a decoy at the second and misses a hidden write at the first. Published work reports bias and failures on real models, and a trained lens as a repair.</p>`,
      `<p>Next: where one attention head looks and what it writes (lesson 9.9).</p>`,
    ],
    callout: { kind: 'tip', text: 'Read with a lens, split by write, then change the run to say what matters.' },
    changes: [['+', 'the stream as a sum, a lens, a cause test']], metrics: chips('all', 'a sum of writes', 'where, then why'),
    scene: () => textCard('The residual stream', [
      'a running sum of writes',
      'the score splits by write',
      'a lens reads half-built streams',
      'a changed run shows cause',
    ], 'sum, lens, test'),
  },
];

export const lesson = {
  id: 't9-residual-stream', number: '9.8', track: 'Track 9: Interpretability', section: 'Lessons',
  title: 'The residual stream',
  summary: `Where does the answer appear? The stream as a running sum of writes, the logit lens that reads it layer by layer, and two ways the lens can mislead, tested on a small seeded toy.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '9.9 QK and OV circuits', nextHref: '#/9.9/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'reads', label: 'Reads' }, { key: 'shows', label: 'Shows' }],
  legend: [],
  goals: [
    { text: 'The stream as a running sum of writes', step: 2 },
    { text: 'Splitting the final score by write', step: 5 },
    { text: 'What the logit lens shows', step: 6 },
    { text: 'Two ways the lens misleads, and how to test', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t9-residual-stream.py', import.meta.url), 'The toy model, the lens at each stop, the split of the score by write, and the two cut-one-write runs. Change a gain or the seed and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t9-residual-stream/math.js'),
  },
};
