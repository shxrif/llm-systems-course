// Lesson 9.16: Induction heads. Every fact comes from ./math.js; no number is typed here
// (tests/check-t9-induction-heads.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, CFG, TOY, TL, SOURCES, CHECKED, WORK, DEEPER, fmtInt, f4, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), t = s.toy, q = s.q, ex = t.example;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'the part'), cost: metric(cost, 'size'), result: metric(result, 'what you learn') });
const SLOT = ['start', 'first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh'];
const rowBars = (row, hit) => row.map((v, i) => ({ label: SLOT[i], v, text: f4(v), color: i === hit ? COL.hit : COL.mixed }));
const copy1 = ex.seq.slice(1, s.H + 1).join(' '), copy2 = ex.seq.slice(s.H + 1).join(' ');

const steps = [
  {
    short: 'The question', chapter: 'problem', title: 'Continuing a repeat the model has not seen',
    body: [
      `<p>Take a context where token A is followed by token B early on, and where A shows up again later. A model that now predicts B is using the context, not something it memorised in training: A and B may never have stood next to each other anywhere else.</p>`,
      `<p>Lesson 9.9 split one attention head into where it looks (QK) and what it writes (OV). This lesson applies that split to the best-known circuit in a transformer, the <b>induction head</b>: a pair of heads, in two different layers, that together continue a repeat.</p>`,
      `<p>The running example is a small two-layer model built by hand with whole-number weights. It runs in the page, and nothing in it was trained. The only Qwen3-8B numbers are its head counts, from its config file. No GPU run is involved.</p>`,
    ],
    callout: { kind: 'insight', text: 'To continue a repeat of something new, a model needs a rule that works for any A and any B.' },
    changes: [['+', 'a circuit of two heads that completes a repeat']], metrics: chips('two heads', 'two layers', 'a rule, not a table'),
    scene: () => textCard('Continuing a repeat', [
      'A, then B, early in the context',
      'A again, later',
      'the model predicts B',
      'which two heads make that happen?',
    ], 'A ... A, then B'),
  },
  {
    short: 'The rule', chapter: 'concept', title: 'The rule: A, B, ..., A, then B',
    body: [
      `<p>Olsson and colleagues at Anthropic describe the behaviour: an induction head is a head whose function is to "${say('define')}" The pattern is written ${raw(FORMULA.rule)}.</p>`,
      `<p>The paper stresses what this is not: "${say('notTable')}" A table of pairs would need one entry per pair; a rule that matches by identity needs none.</p>`,
      `<p>Our reading: the rule has three parts. Find the earlier copy of the current token. Move to the token right after it. Raise that token's score as the next prediction. The next steps show which head does which part.</p>`,
    ],
    callout: { kind: 'insight', text: 'Match by identity, not by a stored pair: the same rule fits any A and B.' },
    changes: [['+', 'find A, step one on, copy what is there']], metrics: chips('the rule', 'three parts', 'any A and B'),
    scene: () => textCard('The induction rule', [
      'find the earlier copy of the current token',
      'step one position forward',
      'copy the token found there',
      'no table of pairs is stored',
    ], 'find, step, copy'),
  },
  {
    short: 'The test', chapter: 'concept', title: 'The test: random tokens that repeat',
    body: [
      `<p>How do you tell an induction head from a head that merely guesses well? The paper's definition: "${say('byDefinition')}" It explains the choice: "${say('whyRandom')}" With random tokens there is nothing in the language to guess from, so only the repeat can help.</p>`,
      `<p>Our toy uses the same test in small form: a start token, then ${fmtInt(s.H)} random tokens, then the same ${fmtInt(s.H)} again, so the sequence is ${fmtInt(s.LEN)} tokens long. The vocabulary has ${fmtInt(s.V)} tokens, and the ${fmtInt(s.H)} tokens in a copy are all different (our simplification, so each token has only one successor). One example, first copy then second copy, is on the card.</p>`,
      `<p>We score the positions in the second copy that still have a next token inside it: ${fmtInt(s.scored)} of them per sequence. A head's <b>induction score</b> (our wording of the usual measure) is: ${raw(FORMULA.score)}.</p>`,
    ],
    callout: { kind: 'tip', text: 'Repeated random tokens isolate the induction effect: nothing else can predict them.' },
    changes: [['+', `${fmtInt(s.scored)} scored positions per sequence`]], metrics: chips('random repeat', `${fmtInt(s.LEN)} tokens`, 'only repeats help'),
    scene: () => tableCard('One test sequence (token ids)', [['part', 14, 'start'], ['tokens', 406, 'end']], [
      ['first copy', copy1],
      ['second copy', copy2],
      ['tokens in a copy', fmtInt(s.H)],
      ['scored positions', fmtInt(s.scored)],
    ], 'random, then repeated', 1),
  },
  {
    short: 'Two heads', chapter: 'concept', title: 'Two heads in two layers',
    body: [
      `<p>The paper's account of the mechanism: "${say('twoHeads')}"</p>`,
      `<p>Why two? A key at position j in the second layer must say "the token before me was X". But in the first layer a key only knows its own token. So a head in the first layer first writes, at every position, the token that came before it. Our reading: that is a one-step shift of information, done once so that a later head can use it. The writing goes into the <b>residual stream</b> (the running vector at each position that every layer reads and adds to; lesson 9.8).</p>`,
      `<p>The second head then does the lookup. Its query says "my token is A". Its keys, now carrying "my previous token was ...", match at exactly the position after an earlier A. Its value is the token at that position, which is B.</p>`,
    ],
    callout: { kind: 'insight', text: 'Layer one shifts the previous token forward; layer two matches on it and copies.' },
    changes: [['+', 'previous-token head, then induction head']], metrics: chips('two layers', 'two heads', 'shift, then match'),
    scene: () => tableCard('The two heads', [['head', 14, 'start'], ['job', 406, 'end']], [
      ['first layer', 'previous-token head'],
      ['writes', 'the token before, at each position'],
      ['second layer', 'induction head'],
      ['reads and copies', 'match on that, copy the token'],
    ], 'shift, then match', 2),
  },
  {
    short: 'Previous token', chapter: 'concept', title: 'The first head: previous token',
    body: [
      `<p>We build the first head so that its query at place p asks for "slot p" and its key at place p offers "slot p plus one". The score is therefore high exactly between a position and the one just before it. The strength of the query is ${fmtInt(TOY.strength)}, so the softmax is nearly all on one position. Its value reads the token, and its output matrix writes that token into a separate "previous token" part of the vector (the third block of ${fmtInt(s.NT)} entries, of ${fmtInt(s.D)} in all).</p>`,
      `<p>Measured over the ${fmtInt(TOY.runs)} random sequences (seeded with the same Park-Miller generator in the Python cell): this head puts a mean weight of ${f4(t.prevW)} on the previous position. Used as an induction head it would score ${f4(t.prevAsInd)}: it looks one back, never at the token after an earlier copy.</p>`,
      `<p>This is a teaching device, not a trained head. The bars show its weights at the first position of the second copy.</p>`,
    ],
    callout: { kind: 'tip', text: 'A previous-token head is a head whose pattern is one step back, and whose write is the token it finds there.' },
    changes: [['+', `weight on the previous token: ${f4(t.prevW)}`]], metrics: chips('first layer', `${fmtInt(s.D)} wide`, `${f4(t.prevW)} on one back`),
    scene: () => barsCard('Weights, first head, one position', rowBars(ex.row1, s.H), 'looks one back'),
  },
  {
    short: 'Induction head', chapter: 'concept', title: 'The second head: match, then copy',
    body: [
      `<p>Now the second head. The paper names how its keys get the information: "${say('kcomp')}" The framework paper defines the term: "${say('elhageK')}" (lesson 9.9 gave the QK and OV language.) The induction paper explains why it is needed: "${say('keyInfo')}"</p>`,
      `<p>In the toy, the query reads the current token, the key reads the "previous token" part that the first head wrote, and the value reads the token itself. The score is high when the token before position j equals my token: ${raw(FORMULA.kcomp)}. Output goes straight to a score for each token.</p>`,
      `<p>Measured on the repeats: this head puts a mean weight of ${f4(t.indW)} on the position right after the earlier copy. Its weight on the previous position, the first head's job, is ${f4(t.indPrevScore)}. The paper's second requirement is the copy: "${say('copying')}" Here the output is exactly the attended token, so that part holds by construction.</p>`,
    ],
    callout: { kind: 'insight', text: 'The second head matches on what the first head wrote, then copies what it finds.' },
    changes: [['+', `weight on the right slot: ${f4(t.indW)}`]], metrics: chips('second layer', 'keys use layer one', `${f4(t.indW)} on target`),
    scene: () => barsCard('Weights, second head, same position', rowBars(ex.row, 2), 'finds the next token'),
  },
  {
    short: 'Run it', chapter: 'concept', title: 'Run it on random repeats',
    body: [
      `<p>Result over ${fmtInt(TOY.runs)} random sequences: at the ${fmtInt(t.positions)} scored positions, the token with the single highest score is the true next token in ${fmtInt(t.full)} of ${fmtInt(t.positions)} positions. (A tie counts as wrong, so this is not a rounding trick.)</p>`,
      `<p>The paper's claim is that the rule holds "regardless of what A and B are". Our toy can test that completely, because it is small. We took every ordered pair of different tokens (A, B), put them first in a sequence, repeated the sequence, and asked what follows A the second time: ${fmtInt(t.pairsOk)} of ${fmtInt(s.pairs)} pairs come out right.</p>`,
      `<p>Nothing was learned from data, and the weights contain no entry for any pair. They only say "match my token against the previous-token slot". That is the sense in which the toy continues a repeat it has never seen. Limits of the toy: tokens match exactly, tokens within a copy are all different, and there is no language to mix in.</p>`,
    ],
    callout: { kind: 'tip', text: 'Test a rule on every case you can list: our toy could check all ordered pairs.' },
    changes: [['+', `${fmtInt(t.full)} of ${fmtInt(t.positions)} right; ${fmtInt(t.pairsOk)} of ${fmtInt(s.pairs)} pairs`]], metrics: chips('random repeats', `${fmtInt(t.positions)} positions`, `${fmtInt(t.full)} right`),
    scene: () => tableCard('The toy on random repeats', [['test', 14, 'start'], ['next token right', 406, 'end']], [
      ['random repeats', `${fmtInt(t.full)} of ${fmtInt(t.positions)}`],
      ['every ordered pair', `${fmtInt(t.pairsOk)} of ${fmtInt(s.pairs)}`],
      ['weight on target slot', f4(t.indW)],
      ['trained on', 'nothing'],
    ], 'all pairs work', 1),
  },
  {
    short: 'Take one away', chapter: 'concept', title: 'Take a head away, or change its key',
    body: [
      `<p>Two changes test which part does what; each leaves everything else as it was. First, switch off the first head, so nothing is written to the previous-token slot. The second head's weight on the target slot falls to ${f4(t.noPrevW)}, which is the same as looking at all earlier positions equally. The next token is right in ${fmtInt(t.noPrev)} of ${fmtInt(t.positions)} positions.</p>`,
      `<p>Second, leave both heads in place but let the second head's keys read the token itself rather than the previous-token slot. It now finds earlier copies of the current token, and it also matches the current position, so its weight on the earlier copy of A is ${f4(t.curW)}. What it writes is A, not B, so the next token is right in ${fmtInt(t.cur)} of ${fmtInt(t.positions)} positions.</p>`,
      `<p>Our reading: this is why the previous-token head is part of the circuit. Matching on the token alone finds where A was and copies A. Matching on the previous token finds the place after A, and copies B. Both changes use the idea of lesson 9.13 (ablations) on a model small enough to do it by hand.</p>`,
    ],
    callout: { kind: 'warn', text: 'A head that finds the earlier A and copies A is not an induction head: it must read the shifted token.' },
    changes: [['~', `first head off: ${fmtInt(t.noPrev)} of ${fmtInt(t.positions)} right`], ['~', `keys read own token: ${fmtInt(t.cur)} of ${fmtInt(t.positions)} right`]], metrics: chips('ablations', 'two changes', `${fmtInt(t.noPrev)} right`),
    scene: () => barsCard('Positions with the right next token', [
      { label: 'both heads', v: t.full, text: fmtInt(t.full), color: COL.hit },
      { label: 'first head off', v: t.noPrev, text: fmtInt(t.noPrev), color: COL.changed },
      { label: 'key = own token', v: t.cur, text: fmtInt(t.cur), color: COL.changed },
      { label: 'all positions', v: t.positions, text: fmtInt(t.positions), color: COL.own },
    ], 'both heads needed'),
  },
  {
    short: 'Why two layers', chapter: 'concept', title: 'Why two layers, and what a non-repeat does',
    body: [
      `<p>The paper states the consequence: "${say('noOneLayer')}" It adds that the need is about keys, not depth as such: "${say('smeared')}" In that variant (the "smeared key" model) a key is mixed with the key of the position before it, so one layer can match on the previous token.</p>`,
      `<p>One more control in our toy: keep the first copy, but make the second copy new random tokens instead of a repeat. The head still looks for an earlier copy of the current token and writes what followed it, but now that is a guess. The next token is right in ${fmtInt(t.fresh)} of ${fmtInt(t.positions)} positions (${pct(t.fresh / t.positions)}), a coincidence rather than the rule.</p>`,
      `<p>So on text with no repeat, this circuit adds nothing. That is why the test uses repeated random tokens: only there can the circuit show an effect.</p>`,
    ],
    callout: { kind: 'insight', text: 'No repeat, no gain: the circuit only helps where an earlier copy exists.' },
    changes: [['+', `new random tokens: ${fmtInt(t.fresh)} of ${fmtInt(t.positions)} right`]], metrics: chips('control', `${pct(t.fresh / t.positions)} right`, 'no repeat, no gain'),
    scene: () => barsCard('Right next token: repeat or not', [
      { label: 'repeat', v: t.full, text: fmtInt(t.full), color: COL.hit },
      { label: 'new tokens', v: t.fresh, text: fmtInt(t.fresh), color: COL.changed },
      { label: 'all positions', v: t.positions, text: fmtInt(t.positions), color: COL.own },
    ], 'repeats only'),
  },
  {
    short: 'Learning in context', chapter: 'concept', title: 'What this has to do with in-context learning',
    body: [
      `<p>The paper's wider claim is about <b>in-context learning</b>: a model predicting later tokens better because of the earlier ones. It measures it as: "${say('iclScore')}" It reports a "phase change" in training: "${say('phase')}"</p>`,
      `<p>Two lines of evidence: removing induction heads from small models, "${say('knockOut')}" and examples where the same heads do more than literal copying: "${say('general')}"</p>`,
      `<p>The paper names an alternative to the causal story: "${say('latent')}" Our reading: the rule on random repeats is measured directly; "induction heads explain most in-context learning" is an argument, strongest in small attention-only models. Lessons 9.13 and 9.14 give the tools to test such causal claims.</p>`,
    ],
    callout: { kind: 'warn', text: 'Keep two claims apart: what the heads do on random repeats, and how much of in-context learning they explain.' },
    changes: [['~', 'behaviour: measured; share of in-context learning: argued']], metrics: chips('the claim', 'two parts', 'one measured'),
    scene: () => textCard('What the paper shows', [
      'on random repeats: measured directly',
      'knocking heads out: small models, causal',
      'large models: weaker evidence',
      'a shared cause is not ruled out',
    ], 'measured, argued'),
  },
  {
    short: 'In Qwen3-8B', chapter: 'result', title: 'Finding them in a real model',
    body: [
      `<p>A recipe for Qwen3-8B or any model you can load (we ran none of it here). Feed random tokens followed by the same random tokens. Take every head's attention pattern, which one forward pass gives for all of them: ${EXPR.heads} query heads in Qwen3-8B. In TransformerLens ${TL} the pattern is at ${raw(CMD.pattern)}; its docs say: "${say('tlPattern')}" Lesson 9.3 explains attention patterns.</p>`,
      `<p>For each head compute the induction score from step three, and for heads in earlier layers the previous-token score from step five. Candidates are heads with a high induction score in layers after a head with a high previous-token score. That is the paper's two-head picture, as a search.</p>`,
      `<p>A high score is a candidate, not a finding. Check the copy (does the head raise the logit (the raw score for a token, before it becomes a probability) of the token it attends to?) and the cause (does removing the earlier head weaken it? lessons 9.13, 9.14). Also remember what Qwen3-8B adds to our toy: ${fmtInt(q.group)} query heads share each key head (lesson 2.13), and normalisation and rotary positions change the score (lesson 9.9). We did not look up which Qwen3-8B heads are induction heads.</p>`,
      `<p>Next: the IOI circuit (lesson 9.17), a larger circuit traced the same way.</p>`,
    ],
    callout: { kind: 'tip', text: 'Random repeat, score every head, then test copy and cause before you name one.' },
    changes: [['+', `search ${fmtInt(q.queryHeads)} heads in one pass`]], metrics: chips('Qwen3-8B', `${fmtInt(q.queryHeads)} query heads`, 'score, then test'),
    scene: () => tableCard('Searching Qwen3-8B', [['step', 14, 'start'], ['what', 406, 'end']], [
      ['query heads', fmtInt(q.queryHeads)],
      ['per key head', fmtInt(q.group)],
      ['input', 'random tokens, repeated'],
      ['then', 'copy test, cause test'],
    ], 'score, then test', 0),
  },
];

export const lesson = {
  id: 't9-induction-heads', number: '9.16', track: 'Track 9: Interpretability', section: 'Lessons',
  title: 'Induction heads',
  summary: 'How do two heads let a model continue a repeat it has never seen? Build both heads by hand in a small model, take each away in turn, and see how to search a real model.',
  minutes: 16, // reading time: our estimate, the one number not computed
  level: 'Intermediate', nextLesson: '9.17 The IOI circuit', nextHref: '#/9.17/1',
  metrics: [{ key: 'where', label: 'Part' }, { key: 'cost', label: 'Size' }, { key: 'result', label: 'Learn' }],
  legend: [],
  goals: [
    { text: 'The rule and the random-repeat test', step: 3 },
    { text: 'What each of the two heads does', step: 6 },
    { text: 'Why both are needed, shown by taking each away', step: 8 },
    { text: 'How to search a real model, and what to claim', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t9-induction-heads.py', import.meta.url), 'The hand-built two-layer model: both heads, the test on random repeats, every ordered pair, the two ablations and the control with new random tokens. Change the strength, the copy length or the seed and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t9-induction-heads/math.js'),
  },
};
