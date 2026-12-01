// Lesson 9.7: reading attention patterns. Every fact comes from ./math.js; no number is typed here
// (tests/check-t9-reading-attention-pattern.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, TOY, QW, LONG, NAMES, nm, HEADS, HEAD_LABEL, NORM, AVG,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, f2, pct, ramp,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), t = s.toy, m = s.m;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'what you look at'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you learn') });
const prompt = t.tokens.join(' ');

// a small grid: one character per weight (dark = more weight), rows are the asking token, columns the token looked at
const gridCard = (kind, hero) => {
  const A = t.A[kind], cols = [['asks', 14, 'start'], ...t.tokens.map((tk, j) => [tk, 90 + j * 36, 'middle'])];
  const rows = A.map((r, i) => [t.tokens[i], ...r.map((w, j) => (j > i ? ' ' : ramp(w)))]);
  return tableCard(`${HEAD_LABEL[kind]} head, our toy`, cols, rows, hero);
};

const steps = [
  {
    short: 'The picture', chapter: 'problem', title: 'One head, one picture, one big claim',
    body: [
      `<p>An <b>attention head</b> is one of the small parts inside a layer that lets each token look back at earlier tokens (lesson 2.4). Every head produces a grid of weights, its <b>attention pattern</b>. It is tempting to open one grid, see a bright spot, and say what the head does.</p>`,
      `<p>That is a lot to read. Qwen3-8B has ${EXPR.count} heads, so one prompt gives ${fmtInt(s.patterns)} patterns. At ${fmtInt(LONG)} tokens each pattern holds ${EXPR.weights} weights (our arithmetic, counting the lower triangle only).</p>`,
      `<p>This lesson asks: what do the common shapes look like, and when does a pattern mislead? We use a small toy we build by rule, because there is no model run behind this page. Its shapes are the ones papers report; its numbers are ours.</p>`,
    ],
    callout: { kind: 'insight', text: 'A pattern shows where a head looks. It does not, alone, show what the head does.' },
    changes: [['+', 'a way to read a pattern, and its limits']], metrics: chips('one grid per head', `${fmtInt(s.patterns)} per prompt`, 'a claim to test'),
    scene: () => tableCard('Patterns to read, Qwen3-8B', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['layers', String(QW.layers)],
      ['heads per layer', String(QW.heads)],
      ['patterns per prompt', fmtInt(s.patterns)],
      [`weights per pattern at ${fmtInt(LONG)} tokens`, fmtInt(s.weightsPer)],
    ], `${fmtInt(s.patterns)} grids`, 2),
  },
  {
    short: 'The grid', chapter: 'concept', title: 'Rows ask, columns answer',
    body: [
      `<p>Take one head. Each token makes a <b>query</b> (what it is looking for) and a <b>key</b> (what it offers). A score for every pair goes through softmax, which turns scores into weights that are positive and add up to one (lesson 0.5). Vaswani et al. describe it as: "${say('vSoft')}"</p>`,
      `<p>Two facts hold for every pattern from a model that predicts the next token. ${FORMULA.rowCap}. And the upper triangle is zero: "${say('vMask')}" In code the future positions get a huge negative score before softmax. Hugging Face's Qwen3 code does it as ${raw(say('hfMask'))}, then ${raw(say('hfSoft'))}.</p>`,
      `<p>Our toy prompt is ${raw(prompt)}: a start token, then ${t.letters.length} letters drawn by a seeded generator, then the same ${t.letters.length} letters again. Each row is a token asking; each column is a token looked at. The grid on the right is a head that looks at the previous token: dark means more weight. Our previous-token head: every row sums to ${f2(s.rowSum[3])} and the upper triangle is ${s.upper ? 'all zero' : 'not zero'}.</p>`,
    ],
    callout: { kind: 'tip', text: 'First check the grid: rows sum to one, the upper triangle is empty. If not, it is the wrong grid.' },
    changes: [['+', 'rows ask, columns answer']], metrics: chips('a grid of weights', 'one row per token', 'where tokens look'),
    scene: () => gridCard('previous', 'rows ask, columns answer'),
  },
  {
    short: 'Previous token', chapter: 'concept', title: 'Shape one: a stripe under the diagonal',
    body: [
      `<p>A <b>previous-token head</b> puts most of its weight on the token just before. On the grid it is a stripe one step below the diagonal. In the toy: previous-token weight ${f2(m.previous.previous)}, averaged over rows.</p>`,
      `<p>Real models have them. Clark et al. looked at BERT's heads and report: "${say('clarkOffset')}" In GPT-2 small, the IOI paper lists ${nm(NAMES.prev)} as previous-token heads: "${say('ioiPrev')}"</p>`,
      `<p>Why would a model want that? Our reading: a token cannot see what came before it unless something copies it in. Olsson et al. describe the job: "${say('olsFirst')}" That sets up the next shape.</p>`,
    ],
    callout: { kind: 'insight', text: 'A stripe under the diagonal means the head reads the previous token.' },
    changes: [['+', 'previous-token stripe']], metrics: chips('below the diagonal', f2(m.previous.previous), 'copies the last token'),
    scene: () => gridCard('previous', 'a stripe under the diagonal'),
  },
  {
    short: 'First column', chapter: 'concept', title: 'Shape two: everyone looks at the first token',
    body: [
      `<p>A head can put most of its weight in the first column, the start token, whatever the text says. In the toy the first-token head puts ${f2(m.first.first)} there on average, and ${pct(s.w0)} in the last row.</p>`,
      `<p>This is common in real models. Xiao et al. looked at Llama-2 and report: "${say('xiaoAll')}" On BERT, Clark et al. report: "${say('clarkSep')}"</p>`,
      `<p>Why? Softmax weights must add up to one, so a head with nothing useful to do still has to put its weight somewhere. Xiao et al.: "${say('xiaoDump')}" They found position matters more than meaning: "${say('xiaoPos')}" Clark et al. suggest the same for BERT: "${say('clarkNoop')}" That is their reading; it is a guess about the purpose, not a measured proof.</p>`,
    ],
    callout: { kind: 'warn', text: 'A bright first column usually means "nothing to do here", not "the start token is important".' },
    changes: [['+', 'first-token column']], metrics: chips('column one', f2(m.first.first), 'a parking place'),
    scene: () => gridCard('first', 'a bright first column'),
  },
  {
    short: 'Induction', chapter: 'concept', title: 'Shape three: look one step past an earlier copy',
    body: [
      `<p>Our prompt repeats itself, so a head can use the repeat. An <b>induction head</b> finds the earlier copy of the current token and looks at the token after it. Olsson et al.: the head "${say('olsInd')}"; the one before it, in an earlier layer, makes that possible (the previous-token head above). Their test: "${say('olsRep')}"</p>`,
      `<p>On the grid it is a stripe that starts only in the second copy: in our toy the last ${t.letters.length} rows look back ${f2(m.induction.induction)} of their weight at the token after the earlier copy. The first copy has nothing to match, so its rows are flat. Lesson 9.16 builds the circuit.</p>`,
      `<p>Careful with the target: the head looks at the token <i>after</i> the earlier copy, not at the copy itself.</p>`,
    ],
    callout: { kind: 'insight', text: 'An induction head looks one step past the earlier copy of the current token, so it only shows in a repeat.' },
    changes: [['+', 'induction stripe in the repeat']], metrics: chips('second copy only', f2(m.induction.induction), 'finds the next token'),
    scene: () => gridCard('induction', 'a stripe only in the repeat'),
  },
  {
    short: 'Numbers', chapter: 'concept', title: 'Turn looking into numbers',
    body: [
      `<p>Eyes disagree; numbers do not. For each head we measure the weight on the previous token, on the first token, and on the induction target, averaged over rows. We also measure <b>entropy</b> (${FORMULA.entropy}), which is low when a row is peaked and high when it is spread out. Our rule: a head gets a label when one of the first three passes ${f2(TOY.rule)}.</p>`,
      `<p>Our toy gives: ${HEADS.map((h) => `${HEAD_LABEL[h]} ${f2(m[h].entropy)} bits`).join('; ')}. The fading head is not labelled by this rule: it puts ${f2(m.decay.self)} on the token itself and ${f2(m.decay.previous)} on the one before, so its weight falls with distance. The flat head has the highest entropy.</p>`,
      `<p>One trap. The induction head's entropy is ${f2(m.induction.entropy)} bits, not low, because its first-copy rows are flat. Score it only on rows that have an earlier copy (${s.copyRows} of them): ${f2(m.induction.induction)}. A measure has to match the shape it is meant to find.</p>`,
    ],
    callout: { kind: 'tip', text: 'Pick the measure for the shape. Entropy alone cannot tell previous-token from first-token.' },
    changes: [['+', 'a label from numbers']], metrics: chips('four numbers per head', 'one pass over rows', 'a label and a score'),
    scene: () => tableCard('Weight per head, our toy', [['head', 14, 'start'], ['previous', 250, 'end'], ['first', 320, 'end'], ['copy', 396, 'end']],
      ['previous', 'first', 'induction', 'decay', 'flat'].map((h) => [HEAD_LABEL[h], f2(m[h].previous), f2(m[h].first), f2(m[h].induction)]), 'numbers, not looks', 0),
  },
  {
    short: 'Averages', chapter: 'concept', title: 'Pitfall one: an average can hide the pattern',
    body: [
      `<p>A common step is to average a head's pattern over many prompts. That works when the head looks at the same column every time, as the first-token head does. It fails when the target moves with the input.</p>`,
      `<p>Take our induction rule on ${AVG.periods.length} prompts of the same length, whose repeats have lengths ${AVG.periods.join(', ')}. In each prompt the last row peaks at ${f2(t.avg[0].max)}, but in the columns ${t.avg.map((a) => a.col).join(', ')}. The average of the three last rows peaks at only ${f2(t.avgMax)}, with ${f2(t.avgEntropy)} bits against ${f2(t.oneEntropy[0])} for one prompt.</p>`,
      `<p>The head did not change; the average hid it. Our reading: look at single prompts first, and when you average, group prompts so that the target sits in the same place (the same repeat length, here).</p>`,
    ],
    callout: { kind: 'warn', text: 'If single prompts look sharp and the average looks flat, the head moves with the input.' },
    changes: [['~', 'peak falls when prompts are averaged']], metrics: chips('three prompts', `${f2(t.avg[0].max)} to ${f2(t.avgMax)}`, 'a flatter grid'),
    scene: () => barsCard('Peak of the last row (our toy)', [
      { label: 'one prompt', v: t.avg[0].max, text: f2(t.avg[0].max), color: COL.hit },
      { label: 'another', v: t.avg[1].max, text: f2(t.avg[1].max), color: COL.hit },
      { label: 'the average', v: t.avgMax, text: f2(t.avgMax), color: COL.changed },
    ], 'an average hides it'),
  },
  {
    short: 'Weight', chapter: 'concept', title: 'Pitfall two: weight is not contribution',
    body: [
      `<p>A head's output is a sum of value vectors, each multiplied by its weight. So the weight is only half the story. Kobayashi et al. say that "${say('kobTwo')}". The other factor is the length of the value vector. In BERT, once that length is counted, they report: "${say('kobSpecial')}". Our reading: a weight picture and a measure of effect can disagree.</p>`,
      `<p>Our toy shows the size of the gap. In the first-token head's last row, ${pct(s.w0)} of the weight sits on the first token. If its value vector were ${NORM.ratios[1]} as long as the others (an assumption we chose, not a measurement), that weight carries about ${pct(s.contrib[1].share)} of the weight-times-length total; at ${NORM.ratios[2]} as long, ${pct(s.contrib[2].share)}. The heatmap holds none of this.</p>`,
      `<p>Jain and Wallace tested attention as an explanation in recurrent models (a BiLSTM, a model that reads text in both directions) on several text tasks and report: "${say('jwDiff')}" That was not a transformer, but their conclusion fits the habit: "${say('jwShould')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'Weight times value length, not weight alone, says how much a token adds to the head\'s output.' },
    changes: [['~', 'weight is only one of two factors']], metrics: chips('weight × value length', `${pct(s.w0)} to ${pct(s.contrib[1].share)}`, 'much less'),
    scene: () => barsCard('Share kept by the first token', s.contrib.map((c) => ({ label: `length ${c.ratio}`, v: c.share, text: pct(c.share), color: c.ratio === 1 ? COL.mixed : COL.changed })), 'weight is not a vote'),
  },
  {
    short: 'Real heads', chapter: 'concept', title: 'How named heads were really found',
    body: [
      `<p>The IOI paper (lesson 9.17) names classes of heads in GPT-2 small, with their layer.head numbers. Name movers: ${nm(NAMES.nameMover)}; negative name movers: ${nm(NAMES.negative)}; S-inhibition heads: ${nm(NAMES.sInhib)}; previous-token heads: ${nm(NAMES.prev)}.</p>`,
      `<p>They did not pick these from heatmaps alone. They used path patching, a causal test that traces back from the answer which heads matter, and knock-outs: "${say('ioiMovers')}" and "${say('ioiQueries')}". Then they looked at the patterns of the heads that mattered. Their description of name movers: "${say('ioiMover')}" Of the negative ones: "${say('ioiNeg')}"</p>`,
      `<p>The order matters. Our reading: a pattern helped read a head already shown to matter; it did not pick the head. Lessons 9.13 and 9.14 teach the tests.</p>`,
    ],
    callout: { kind: 'insight', text: 'The test picked the heads; the pattern helped read them.' },
    changes: [['+', 'test first, then read the pattern']], metrics: chips('GPT-2 small', 'path patching', 'named head classes'),
    scene: () => textCard('Head classes in GPT-2 small (IOI paper)', [
      `previous-token: ${nm(NAMES.prev)}`,
      `S-inhibition: ${nm(NAMES.sInhib)}`,
      `name movers: ${nm(NAMES.nameMover)}`,
      `negative name movers: ${nm(NAMES.negative)}`,
    ], 'found by patching'),
  },
  {
    short: 'In practice', chapter: 'concept', title: 'Getting real patterns from a model',
    body: [
      `<p>With Hugging Face Transformers, pass ${raw(CMD.outAtt)}; the weights come back in ${raw(CMD.attn)}, one tensor per layer. The docs describe the flag: "${say('hfReturn')}"</p>`,
      `<p>One catch, from the Qwen3 code of v4.51.0 (the version in Qwen3-8B's config): with the fast kernel called SDPA, which never returns the weights, the code warns that it ${raw(say('hfSdpa'))} eager attention (the plain route that does return them). Load with ${raw(CMD.eager)} to be explicit about which route produced the weights.</p>`,
      `<p>Qwen3-8B also shares keys: ${EXPR.group} = ${s.perGroup} query heads share each key-value head (grouped-query attention, lesson 2.13). Every query head still has its own grid, so you still read ${fmtInt(s.patterns)}; our reading of the config is that heads in a group share their keys.</p>`,
    ],
    callout: { kind: 'tip', text: 'Load with the eager route when you need the weights, and check that rows sum to one.' },
    changes: [['+', 'the flag and the catch']], metrics: chips('eager attention', `${fmtInt(s.patterns)} grids`, 'real weights'),
    scene: () => textCard('Getting the weights', [
      'load with the eager route',
      'run with the attention flag on',
      'read one tensor per layer',
      'check: rows sum to one',
    ], 'ask for the weights'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'Look, count, then test',
    body: [
      `<p>The common shapes, in our toy: a stripe under the diagonal (previous token), a bright first column (a place to park weight), a stripe that starts in the repeat (induction), weight that fades with distance, and a flat grid.</p>`,
      `<p>The habits that keep you honest: check the grid is a real one; turn the shape into numbers; look at single prompts before averages; weigh weight by value length; and treat the pattern as a guess about where the head looks, to be tested by knocking the head out (lesson 9.13) or patching (lesson 9.14).</p>`,
      `<p>Next: the residual stream, the shared line every head writes into (lesson 9.8).</p>`,
    ],
    callout: { kind: 'tip', text: 'Check the grid, count the shape, test the claim.' },
    changes: [['+', 'five shapes, five habits']], metrics: chips('all of it', 'a few numbers', 'a claim you can test'),
    scene: () => textCard('Reading a pattern', [
      'check: rows sum to one',
      'name the shape, then count it',
      'single prompts before averages',
      'then test: knock out or patch',
    ], 'look, count, test'),
  },
];

export const lesson = {
  id: 't9-reading-attention-pattern', number: '9.7', track: 'Track 9: Interpretability', section: 'Lessons',
  title: 'Reading attention patterns',
  summary: `What the common attention-head shapes look like on a small toy, how to turn them into numbers, and where a pattern misleads: averages, weight against value length, and tests that name heads.`,
  minutes: 14, // reading time: our estimate, the one number not computed
  level: 'Intermediate', nextLesson: '9.8 The residual stream', nextHref: '#/9.8/1',
  metrics: [{ key: 'where', label: 'Look' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Read a grid: rows, columns, the empty triangle', step: 2 },
    { text: 'Name the common shapes and measure them', step: 6 },
    { text: 'See when averages and weights mislead', step: 8 },
    { text: 'Get real weights from a model', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t9-reading-attention-pattern.py', import.meta.url), 'Five small heads built by rule on a repeated prompt, the numbers that describe them, an average that hides a pattern, and a weight that is not a contribution. Change the prompt length, the peak score or the assumed value length and run again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t9-reading-attention-pattern/math.js'),
  },
};
