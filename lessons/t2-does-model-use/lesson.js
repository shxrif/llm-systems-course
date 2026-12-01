// Lesson 2.12: does the model use its context? Every fact comes from ./math.js; no number is typed here
// (tests/check-t2-does-model-use.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, KEEP, SINK, LENGTHS, THRESH, RULER, LITM, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, fmtK, fmtMB, fmtGB, f1, f3, times, pct1, pctS,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), gpt = s.rows[0], llama = s.rows[1], tog = s.rows[4], sk = s.sink;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const short = (r) => r.name.split(' ')[0];

const steps = [
  {
    short: 'The claim', chapter: 'problem', title: 'The window says one thing. Does the model do it?',
    body: [
      `<p>Qwen3-8B's config file lists ${code('maxPos')}, which is ${fmtInt(s.ctx)} positions: the longest input the model is set up for. It does not say how well the model uses the text at the far end of it.</p>`,
      `<p>Three papers measure that. Lost in the Middle asks <i>where</i> in the prompt a fact sits. StreamingLLM asks why the <i>first</i> tokens get so much attention. RULER asks <i>how long</i> a prompt a model can really handle. None of them tested Qwen3-8B, and we ran no model here: we read their tables and add small toys and arithmetic.</p>`,
      `<p>Our running example stays the same: Qwen3-8B on one H100 with vLLM, where each token takes ${fmtInt(s.per)} bytes of cache (lesson 2.2).</p>`,
    ],
    callout: { kind: 'insight', text: 'A window is a limit the model is set up for. Usable length is something you have to measure.' },
    changes: [['+', 'claimed length is not usable length']], metrics: chips('the config', `${fmtInt(s.ctx)} positions`, 'a limit, not a score'),
    scene: () => textCard('Qwen3-8B config', ['the window it accepts: a number in a file', 'how well it reads the far end: not in the file', 'this lesson: three ways to find out'], 'accepted is not used'),
  },
  {
    short: 'Position', chapter: 'concept', title: 'Where the fact sits matters',
    body: [
      `<p>Liu and others gave a model ${LITM.docs[0]}, ${LITM.docs[1]} or ${LITM.docs[2]} documents and one question ("${say('docs')}" in the paper's words); exactly one document held the answer. They moved that document around. Their finding: "${say('uShape')}"</p>`,
      `<p>Two reference points set the scale. Closed-book: "${say('closed')}" (parametric memory means what the model learned in training.) Oracle: "${say('oracle')}" For GPT-3.5-Turbo these were ${pctS(LITM.closedBook)} and ${pctS(LITM.oracle)} (from the paper's closed-book and oracle table), a gap of ${f1(s.gap)} points (our arithmetic). With the answer in the middle, the paper says: "${say('worst')}" (closed-book performance is the ${pctS(LITM.closedBook)} above).</p>`,
      `<p>So the order of the text in your prompt is part of your design. This was tested on GPT-3.5-Turbo and other models of its time, with question answering over documents; your model and task may differ, so test them.</p>`,
    ],
    callout: { kind: 'tip', text: 'Put the text the answer needs first or last, not in the middle.' },
    changes: [['+', 'start and end are read best'], ['-', 'the middle can be worse than no documents']], metrics: chips('GPT-3.5-Turbo', `${pctS(LITM.closedBook)} no documents`, `${pctS(LITM.oracle)} right one only`),
    scene: () => barsCard('Same question, GPT-3.5-Turbo (%)', [{ label: 'no documents', v: LITM.closedBook, text: pctS(LITM.closedBook), color: COL.changed }, { label: 'only the answer', v: LITM.oracle, text: pctS(LITM.oracle), color: COL.hit }], 'the right text alone wins'),
  },
  {
    short: 'Softmax', chapter: 'concept', title: 'Attention must add up to one',
    body: [
      `<p>Each new token looks back at all earlier tokens (keys) and gives each a weight. The weights come from <b>softmax</b>: ${FORMULA.softmax}. They always add up to one.</p>`,
      `<p>That is a rule with a side effect. If a token finds nothing useful to read, its weights still must add up to one. They have to go somewhere. Xiao and others looked at this and wrote: "${say('softmax')}"</p>`,
      `<p>Where do they go? The paper found a fixed place, next.</p>`,
    ],
    callout: { kind: 'insight', text: 'Softmax cannot say "nothing here". It can only choose a place to put the weight.' },
    changes: [['+', 'weights always add up to one']], metrics: chips('every attention head', 'weights sum to one', 'spare weight'),
    scene: () => textCard('Softmax', ['each key gets a weight', 'the weights add up to one', 'no useful key? the weight still goes somewhere'], 'weight must go somewhere'),
  },
  {
    short: 'Sinks', chapter: 'concept', title: 'The first tokens soak it up',
    body: [
      `<p>Xiao and others found that the first tokens of a prompt collect a large share of the attention: "${say('noMeaning')}" They call these <b>attention sinks</b>. And what matters is the place, not the word: "${say('position')}"</p>`,
      `<p>Why does a sink help? A sink with a near-empty value lets a head say "I have nothing to add": it puts its weight there and the output barely changes. This is our reading of the paper, shown in a toy in the next step.</p>`,
    ],
    callout: { kind: 'insight', text: 'A sink is a parking place for attention that has nothing useful to read.' },
    changes: [['+', 'early tokens collect attention'], ['~', 'by position, not by meaning']], metrics: chips('the first tokens', 'large attention share', 'no meaning needed'),
    scene: () => textCard('Attention sinks', ['the first tokens get a big share', 'even when they mean nothing', 'it is their position that counts'], 'the first tokens are special'),
  },
  {
    short: 'Toy', chapter: 'concept', title: 'A toy sink: one query, twelve keys',
    body: [
      `<p>Our toy (seeded; the code cell below runs it): one query looks at ${SINK.keys} keys. Key one is a sink with score ${SINK.sinkScore} and a value of zero. The other ${sk.others} keys have small drawn scores and values. A key's value is the content it hands to the output when it gets weight.</p>`,
      `<p>The sink takes ${pct1(sk.sink)} of the weight and the other ${sk.others} keys share ${pct1(sk.rest)}. The output is ${f3(sk.outWith)}. Now remove the sink and the other keys must share all the weight: each weight grows ${times(sk.scale)} and the output jumps to ${f3(sk.outWithout)}.</p>`,
      `<p>This is our toy, not a measurement of a real model. It shows only the mechanism: take away the parking place and the same query is forced to read the others much harder.</p>`,
    ],
    callout: { kind: 'insight', text: 'Remove the sink and every other weight is scaled up. Our reading: the next layer then receives a very different input.' },
    changes: [['+', `sink holds ${pct1(sk.sink)}`], ['-', `without it the output grows ${times(sk.scale)}`]], metrics: chips('toy, one query', `${pct1(sk.sink)} on the sink`, `output ${times(sk.scale)} larger`),
    scene: () => barsCard('Weight, one query (toy)', [{ label: 'the sink', v: sk.sink, text: pct1(sk.sink), color: COL.own }, { label: `other ${sk.others} keys`, v: sk.rest, text: pct1(sk.rest), color: COL.mixed }], 'one key takes most'),
  },
  {
    short: 'Window', chapter: 'concept', title: 'Why dropping the first tokens breaks the model',
    body: [
      `<p>An engine can save cache by keeping only the most recent tokens: a sliding <b>window</b> (the paper calls it window attention). The paper tested this on Llama-2-13B and reports: "${say('windowFails')}" That is the point where the first tokens are thrown out.</p>`,
      `<p>The fix was small: "${say('sinkFind')}" And: "${say('fourSinks')}" The paper reports, for Llama-2-13B on one book: "${say('restored')}" Perplexity is a score of how surprised the model is by the text; lower is better.</p>`,
      `<p>The method, StreamingLLM, keeps ${EXPR.keep} tokens: ${KEEP.sinks} sinks and ${fmtInt(KEEP.recent)} recent ones. That is ${fmtInt(s.tokens)} tokens, ${fmtMB(s.kept)} of Qwen3-8B cache by our arithmetic (${EXPR.cache} bytes per token), against ${fmtGB(s.full)} for all ${fmtInt(s.ctx)} positions: ${times(s.smaller, 0)} less.</p>`,
    ],
    callout: { kind: 'warn', text: 'If you evict old cache, never evict the first few tokens. Test it on your engine; the paper tested its own code.' },
    changes: [['+', `keep ${KEEP.sinks} first tokens`], ['-', 'window alone collapses']], metrics: chips('cache eviction', `${fmtInt(s.tokens)} tokens kept`, `${times(s.smaller, 0)} smaller cache`),
    scene: () => barsCard('Qwen3-8B cache for one chat', [{ label: 'all positions', v: s.full, text: fmtGB(s.full), color: COL.changed }, { label: 'sinks + recent', v: s.kept, text: fmtMB(s.kept), color: COL.hit }], 'keep four first, drop the old'),
  },
  {
    short: 'No memory', chapter: 'concept', title: 'Sinks do not give a longer memory',
    body: [
      `<p>It is easy to read StreamingLLM as "infinite context". The paper says otherwise about its own method: "${say('noExtend')}" The tokens between the first few and the recent window are gone; the model cannot read them.</p>`,
      `<p>So sinks answer a different question from Lost in the Middle. Sinks: how do we keep a model stable while the cache is cut? Position tests: how well does the model use what is still in the cache? Both are about using a context, neither makes it longer.</p>`,
    ],
    callout: { kind: 'warn', text: 'A stable stream is not a long memory. Evicted text is gone.' },
    changes: [['+', 'stable at any length'], ['-', 'no recall of evicted text']], metrics: chips('after eviction', `${fmtInt(s.tokens)} tokens visible`, 'no longer memory'),
    scene: () => textCard('What StreamingLLM does', ['keeps the model stable on a long stream', 'keeps the cache small', 'does not remember what it dropped'], 'stable, not longer'),
  },
  {
    short: 'RULER', chapter: 'concept', title: 'RULER: a test with a bar',
    body: [
      `<p>The common test is the needle in a haystack. The paper defines it: "${say('niah')}" In our reading, finding one odd sentence is a narrow skill. RULER goes further: "${say('expands')}"</p>`,
      `<p>RULER has tasks in four kinds: retrieval, multi-hop tracing, aggregation and question answering. One example is variable tracking: follow a chain of linked names through several steps (multi-hop) to find the one that holds a value.</p>`,
      `<p>The set-up: "${say('tasks13')}." And: "${say('n500')}" Our arithmetic: ${EXPR.prompts} is ${fmtInt(s.prompts)} prompts for each model.</p>`,
      `<p>And the bar: "${say('bar')}" That score is ${f1(THRESH)}. "${say('effDef')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'Effective length means: the longest length where the model still scores above a stated bar.' },
    changes: [['+', 'retrieval, tracing, aggregation and question answering'], ['+', 'a bar so that "works" has a number']], metrics: chips('RULER', `${RULER.tasks} tasks`, `bar ${f1(THRESH)}`),
    scene: () => textCard('RULER', [`${RULER.tasks} tasks, four kinds`, `${RULER.perTaskLength} prompts per task per length`, `lengths ${LENGTHS.map(fmtK).join(', ')}`, `bar: ${f1(THRESH)}`], 'a score and a bar'),
  },
  {
    short: 'Scores', chapter: 'concept', title: 'Reading a RULER row',
    body: [
      `<p>Take the paper's row for ${llama.name}: ${llama.scores.map((v, i) => `${f1(v)} at ${fmtK(LENGTHS[i])}`).join(', ')}. The bar is ${f1(THRESH)}. The score is above it up to ${fmtK(llama.eff)} and below it from ${fmtK(llama.firstFail)}. So the effective length is ${fmtK(llama.eff)}, and the model claims ${fmtK(llama.claimed)}: ${pct1(llama.share)} of the claim (our arithmetic).</p>`,
      `<p>The paper's conclusion: "${say('below')}" All numbers are from the paper's tests of those models (average accuracy over its ${RULER.tasks} tasks), not ours.</p>`,
      `<p>One edge: ${gpt.name} scores ${f1(gpt.scores[4])} at ${fmtK(LENGTHS[4])}, just ${f1(s.atBar)} points over the bar, and ${f1(gpt.scores[5])} at ${fmtK(LENGTHS[5])}. A bar is a choice; a different one moves the answer.</p>`,
    ],
    callout: { kind: 'tip', text: 'Find the first length that falls below the bar. Usable length is the one before it.' },
    changes: [['+', `${llama.name}: usable ${fmtK(llama.eff)}`], ['-', `${fmtK(llama.firstFail)} falls below the bar`]], metrics: chips(llama.name, `usable ${fmtK(llama.eff)}`, `claims ${fmtK(llama.claimed)}`),
    scene: () => barsCard(`${short(llama)} score by length`, llama.scores.map((v, i) => ({ label: fmtK(LENGTHS[i]), v, text: f1(v), color: v > THRESH ? COL.hit : COL.changed })), `usable up to ${fmtK(llama.eff)}`),
  },
  {
    short: 'Five models', chapter: 'concept', title: 'Claimed against usable, five models',
    body: [
      `<p>Our arithmetic on the paper's table, with the same bar: ${s.rows.map((r) => `${r.name} claims ${fmtK(r.claimed)}, usable ${fmtK(r.eff)} (${pct1(r.share)})`).join('; ')}.</p>`,
      `<p>The paper's own column agrees: ${s.rows.map((r) => `${fmtK(r.paper)}`).join(', ')}. Some models fall slowly (${gpt.name} stays above the bar to ${fmtK(gpt.eff)}); one falls early (${tog.name} is usable to ${fmtK(tog.eff)} and scores ${f1(tog.scores[4])} at ${fmtK(LENGTHS[4])}).</p>`,
      `<p>These are other models, not Qwen3-8B. For yours, run the sweep. Lesson 2.13 starts the next topic: how to make the cache for all those tokens smaller.</p>`,
    ],
    callout: { kind: 'insight', text: 'Claimed and usable can be far apart, and the gap differs a lot from model to model.' },
    changes: [['~', 'the gap is a property of each model']], metrics: chips('RULER, five models', `${pct1(tog.share)} to ${pct1(gpt.share)}`, 'of the claim'),
    scene: () => tableCard('Claimed and usable', [['model', 14, 'start'], ['claims', 300, 'end'], ['usable', 406, 'end']], s.rows.map((r) => [r.name, fmtK(r.claimed), fmtK(r.eff)]), 'usable is less than claimed', 3),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What to remember',
    body: [
      `<p>Three checks for any long prompt. <b>Position:</b> the same fact at the start, middle and end; the middle may lose. <b>Sinks:</b> if you cut the cache, keep the first few tokens (the paper kept ${KEEP.sinks}) or the model can fall apart; it still will not remember what you cut. <b>Length:</b> sweep your own model at several lengths against a bar you write down.</p>`,
      `<p>None of the three is a measurement of Qwen3-8B by us: there is no GPU here. They are papers' results on other models, a toy and our arithmetic, and a plan for your test.</p>`,
      `<p>Next: fewer KV heads (lesson 2.13). The cache costs ${fmtInt(s.per)} bytes per token for Qwen3-8B; can a model keep less per token?</p>`,
    ],
    callout: { kind: 'tip', text: 'Trust your own sweep at your own length more than a number on a model card.' },
    changes: [['+', 'test position, sinks and length']], metrics: chips('your prompts', 'one sweep, one bar', 'usable length'),
    scene: () => textCard('Before you trust a long prompt', ['move the fact: start, middle, end', 'keep the first tokens when you evict', 'sweep lengths against a written bar'], 'test it, do not assume'),
  },
];

export const lesson = {
  id: 't2-does-model-use', number: '2.12', track: 'Track 2: Transformers and LLMs', section: 'Lessons',
  title: 'Does the model use its context?',
  summary: `Lost in the middle, attention sinks, and how RULER measures a model's usable length, read from three papers, with a seeded toy and our own arithmetic on Qwen3-8B's cache.`,
  minutes: 13, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '2.13 Fewer KV heads: MQA, GQA, MLA', nextHref: '#/2.13/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why the middle of a prompt can be read worse', step: 2 },
    { text: 'What an attention sink is and why it exists', step: 5 },
    { text: 'What StreamingLLM does and does not do', step: 7 },
    { text: 'How to read a RULER score and a usable length', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t2-does-model-use.py', import.meta.url), 'The Qwen3-8B cache for a kept stream, the seeded attention-sink toy, and effective length from RULER\'s table. Change the sink score or the bar and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t2-does-model-use/math.js'),
  },
};
