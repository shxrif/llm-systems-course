// Lesson 0.6: cross-entropy, perplexity and KL. Every fact comes from ./math.js; no number is typed here
// (tests/check-t0-cross-entropy-perplexity.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, P, WORDS, PROMPT, LOGITS, TOKENS, SAMPLE, QW, MODELS,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, f2, f3,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const [even, sens, sure] = s.models;
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const bits = (x) => `${f2(x)} bits`;
const bits3 = (x) => `${f3(x)} bits`;
const lv = `[${LOGITS.join(', ')}]`;
const truth = WORDS.map((w, i) => `${w} ${P[i]}`).join(', ');
const guess = (m) => WORDS.map((w, i) => `${w} ${f2(m.q[i])}`).join(', ');
const termSum = s.terms.map((t) => `${t.p} × ${f3(t.bits)}`).join(' + ');

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'How wrong was the guess?',
    body: [
      `<p>At every step a language model gives a probability to each possible next token (lesson 0.5). To train a model, or to say that one model is better than another, we need a single number for how good that list of probabilities was. This lesson builds that number in steps: how surprised the model was by the word that really came, how that averages over many words, and how far the whole list is from the list the world would give.</p>`,
      `<p>Our running toy is small on purpose. After the text "${PROMPT}", only ${s.words} words can come, with the real chances ${truth}. These chances are made up by us for teaching, not measured on any model. Three guesses are scored against them: ${even.name}, ${sens.name} and ${sure.name}. At the end we scale up to the real vocabulary of Qwen3-8B.</p>`,
    ],
    callout: { kind: 'insight', text: 'A guess is a list of probabilities. We need one number that says how bad the list was.' },
    changes: [['+', 'one score per guess']], metrics: chips('a list of chances', 'one number', 'a score per guess'),
    scene: () => barsCard(`What really follows "${PROMPT}" (ours)`, WORDS.map((w, i) => ({ label: w, v: P[i], text: String(P[i]), color: COL.hit })), 'the truth to match'),
  },
  {
    short: 'Surprise', chapter: 'concept', title: 'Surprise: a rare word hurts more',
    body: [
      `<p>The <b>surprise</b> of an event is minus the log of its probability: ${raw(FORMULA.surprise)}. A sure thing has surprise zero. A rarer thing has more. With log base two the unit is a <b>bit</b>: a fair coin landing heads is one bit.</p>`,
      `<p>Our table: ${s.surp.map((x) => `probability ${x.p} gives ${bits(x.bits)}`).join('; ')}. Halving the chance adds one bit, so the surprise grows slowly while the chance shrinks fast.</p>`,
      `<p>Libraries use the natural log instead, and call the unit a <b>nat</b>. One nat is ${f2(s.natBits)} bits (our arithmetic). Our reading: the KLDivLoss code in PyTorch's docstring calls <code>target.log()</code>, the natural log, so PyTorch losses are in nats, not bits.</p>`,
    ],
    callout: { kind: 'tip', text: 'Bits and nats differ only by a fixed factor; pick one and stay with it.' },
    changes: [['+', 'surprise = −log of the chance']], metrics: chips('one word', 'one log', bits(s.surp[3].bits)),
    scene: () => tableCard('Surprise by chance', [['chance', 14, 'start'], ['surprise in bits', 406, 'end']], s.surp.map((x) => [String(x.p), f2(x.bits)]), 'rare means more', 3),
  },
  {
    short: 'Cross-entropy', chapter: 'concept', title: 'Cross-entropy: the average surprise',
    body: [
      `<p>The truth does not give the same word every time. So we average: each real word counts as often as it really happens, and its surprise is measured under the guess. That is the <b>cross-entropy</b>: ${raw(FORMULA.ce)}.</p>`,
      `<p>For the ${sens.name}: ${termSum} = ${f3(sens.ce)} bits (terms rounded; the total uses the unrounded values). The ${even.name} gives ${bits(even.ce)}, the ${sure.name} ${bits(sure.ce)}. Lower is better, and the confident wrong guess is by far the worst because it gave the real word only a small chance.</p>`,
      `<p>PyTorch's <code>CrossEntropyLoss</code>, the usual loss for training language models (our reading), says the same thing: its docstring begins "${say('ceTorch')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'Cross-entropy is the surprise you can expect, scoring each real word by the guess.' },
    changes: [['+', 'average surprise under the guess']], metrics: chips('over the truth', 'one sum', bits(sens.ce)),
    scene: () => barsCard('Cross-entropy, bits (ours)', s.models.map((m, i) => ({ label: m.short, v: m.ce, text: f2(m.ce), color: i === 2 ? COL.changed : i === 1 ? COL.hit : COL.mixed })), 'average surprise'),
  },
  {
    short: 'Entropy', chapter: 'concept', title: 'Entropy: the floor nobody can beat',
    body: [
      `<p>What if the guess is the truth itself? The cross-entropy of the truth with itself is its <b>entropy</b>: ${raw(FORMULA.entropy)}. In our toy it is ${bits3(s.H)}. It is not zero: the next word is genuinely uncertain, so even a perfect model is sometimes surprised.</p>`,
      `<p>Every other guess scores above it in our toy: ${s.models.map((m) => `${m.short} ${bits3(m.ce)}`).join(', ')}. That is a general fact about this score (the lowest cross-entropy is reached only when the guess equals the truth). For a real model the floor is the uncertainty of language itself, and we cannot measure it exactly.</p>`,
    ],
    callout: { kind: 'insight', text: 'Even a perfect model has a loss above zero, because the next word is not certain.' },
    changes: [['+', 'a floor set by the truth']], metrics: chips('the truth itself', 'nothing', bits3(s.H)),
    scene: () => tableCard('Cross-entropy against the floor', [['guess', 14, 'start'], ['bits', 406, 'end']], [['truth (entropy)', f3(s.H)], ...s.models.map((m) => [m.short, f3(m.ce)])], 'the floor', 0),
  },
  {
    short: 'KL', chapter: 'concept', title: 'KL divergence: the extra surprise',
    body: [
      `<p>Subtract the floor and what is left is the price of guessing wrong. That is the <b>KL divergence</b> (Kullback-Leibler): ${raw(FORMULA.kl)}. It is zero when the guess equals the truth and larger the further apart they are. PyTorch has a loss of that name: "${say('klTorch')}"</p>`,
      `<p>In our toy: ${even.short} ${bits3(even.kl)}, ${sens.short} ${bits3(sens.kl)} (that is ${f3(sens.ce)} − ${f3(s.H)}), ${sure.short} ${bits3(sure.kl)}. Our reading: KL is the extra surprise per word you pay for using q where the world follows p.</p>`,
      `<p>This is why training on cross-entropy also works as training on KL: the floor does not depend on the model, so pushing cross-entropy down pushes KL down by the same amount.</p>`,
    ],
    callout: { kind: 'tip', text: 'KL = cross-entropy − entropy. The model can only change the first part.' },
    changes: [['+', 'KL is the extra surprise']], metrics: chips('guess against truth', 'one sum', bits3(sens.kl)),
    scene: () => barsCard('KL divergence, bits (ours)', s.models.map((m, i) => ({ label: m.short, v: m.kl, text: f3(m.kl), color: i === 2 ? COL.changed : COL.hit })), 'the extra surprise'),
  },
  {
    short: 'Direction', chapter: 'concept', title: 'KL has a direction',
    body: [
      `<p>KL is not symmetric. KL(p ‖ q) scores the guess q against the truth p; KL(q ‖ p) swaps them. In our toy the ${sens.short} guess gives ${f3(sens.kl)} one way and ${f3(sens.klRev)} the other; the ${sure.short} guess gives ${f3(sure.kl)} against ${f3(sure.klRev)}. (The ${even.short} guess happens to be equal both ways: ${f3(even.kl)}. That is chance, not a rule.)</p>`,
      `<p>So when someone says "the KL between two models", ask which one comes first. PyTorch's docs warn about exactly this in <code>KLDivLoss</code>. Its first argument is the model's output and its second is the observations, and the docs note: "${say('klOrder')}" KL(P‖Q), where P is the observations and Q the model. Its docs also say that the default reduction (how the pieces are combined) does not return the true KL, and that <code>batchmean</code> does.</p>`,
    ],
    callout: { kind: 'warn', text: 'Always check which distribution is the first argument; swapping them changes the number.' },
    changes: [['~', 'KL(p, q) is not KL(q, p)']], metrics: chips('two directions', 'two sums', `${f3(sure.kl)} vs ${f3(sure.klRev)}`),
    scene: () => tableCard('Both directions, bits (ours)', [['guess', 14, 'start'], ['p to q', 260, 'end'], ['q to p', 406, 'end']], [sens, sure].map((m) => [m.short, f3(m.kl), f3(m.klRev)]), 'order matters', 1),
  },
  {
    short: 'From logits', chapter: 'concept', title: 'From a model\'s scores to the loss',
    body: [
      `<p>A model does not output probabilities directly. It outputs one score (a <b>logit</b>) per vocabulary token, and softmax turns them into probabilities (lesson 0.5). Qwen3-8B has ${fmtInt(QW.V)} scores per position. Our four-word toy has ${raw(lv)}, which softmax turns into ${s.logit.q.map((x, i) => `${WORDS[i]} ${f2(x)}`).join(', ')}.</p>`,
      `<p>If the word that really came was "${WORDS[0]}", the loss is its surprise: ${f3(s.logit.lossNats)} nats, which is ${bits3(s.logit.lossBits)}. A shortcut that frameworks use: ${raw(FORMULA.logsm)} = ${f3(s.logit.lse)} − ${f3(LOGITS[0])} = ${f3(s.logit.lseLoss)} nats, the same number, with no probabilities needed on the way.</p>`,
      `<p>That is what ${raw(CMD.loss)} computes from raw logits and the index of the true word. Its docs say this case is equivalent to log-softmax followed by a negative-log-likelihood loss, so you give it logits, not probabilities. Averaged over many positions it is the cross-entropy with the truth being one real word each time.</p>`,
    ],
    callout: { kind: 'tip', text: 'Give the loss raw logits. Applying softmax first and then the loss applies it twice.' },
    changes: [['+', 'logits → probabilities → loss']], metrics: chips('model output', 'one score per token', `${f3(s.logit.lossNats)} nats`),
    scene: () => tableCard('Scores to probabilities (ours)', [['word', 14, 'start'], ['logit', 250, 'end'], ['chance', 406, 'end']], WORDS.map((w, i) => [w, String(LOGITS[i]), f2(s.logit.q[i])]), 'the loss is the true word', 0),
  },
  {
    short: 'Perplexity', chapter: 'concept', title: 'Perplexity: loss as a count of choices',
    body: [
      `<p>Hugging Face defines it: "${say('ppl')}" So <b>perplexity</b> is two to the power of the average surprise in bits (or e to the power of nats): ${raw(FORMULA.ppl)}. It adds: "${say('pplCE')}"</p>`,
      `<p>Their intuition: "${say('pplUniform')}" Our reading: a perplexity of ${f2(sens.ppl)} means the model is about as unsure as if it picked evenly among ${f2(sens.ppl)} words. In our toy: truth ${f2(s.hPpl)}, ${even.short} ${f2(even.ppl)}, ${sens.short} ${f2(sens.ppl)}, ${sure.short} ${f2(sure.ppl)}.</p>`,
      `<p>The even guess over four words scores exactly four, the number of words. In the same way a guess that is even over Qwen3-8B's whole vocabulary has loss ${EXPR.even} = ${f2(s.lnV)} nats (${f2(s.bitsV)} bits) and perplexity ${fmtInt(QW.V)} (our arithmetic from its config). A model that has learned anything should sit far below that.</p>`,
    ],
    callout: { kind: 'insight', text: 'Perplexity is the loss turned back into "about how many equally likely choices".' },
    changes: [['+', 'perplexity = two to the loss in bits']], metrics: chips('the average loss', 'one exponent', `${f2(sens.ppl)} choices`),
    scene: () => barsCard('Perplexity (ours)', [{ label: 'truth', v: s.hPpl, text: f2(s.hPpl), color: COL.own }, ...s.models.map((m, i) => ({ label: m.short, v: m.ppl, text: f2(m.ppl), color: i === 2 ? COL.changed : COL.hit }))], 'choices, not bits'),
  },
  {
    short: 'Tokenizer', chapter: 'concept', title: 'Perplexity depends on the tokenizer',
    body: [
      `<p>The average is taken per token, so what counts as a token changes the number. Hugging Face's docs warn: "${say('pplTok')}"</p>`,
      `<p>Our arithmetic: say a sentence costs ${TOKENS.totalBits} bits of surprise in total, whichever way it is cut. Cut into ${TOKENS.counts[0]} tokens it averages ${s.tok[0].perToken} bits per token, perplexity ${f2(s.tok[0].ppl)}. Cut into ${TOKENS.counts[1]} tokens it averages ${s.tok[1].perToken} bit per token, perplexity ${f2(s.tok[1].ppl)}. The sentence did not change; the count did.</p>`,
      `<p>So compare perplexities only for the same text and the same tokenizer. Qwen3-8B has ${fmtInt(QW.V)} tokens in its vocabulary; another model with a different vocabulary cuts the same text differently. To compare across tokenizers use a per-character or per-byte score instead (our suggestion).</p>`,
    ],
    callout: { kind: 'warn', text: 'A lower perplexity from a different tokenizer proves nothing.' },
    changes: [['~', 'compare only on one tokenizer']], metrics: chips('per token', 'a fixed text', `${f2(s.tok[0].ppl)} vs ${f2(s.tok[1].ppl)}`),
    scene: () => tableCard('One sentence, two cuts (ours)', [['tokens', 14, 'start'], ['bits each', 250, 'end'], ['perplexity', 406, 'end']], s.tok.map((t) => [String(t.n), f2(t.perToken), f2(t.ppl)]), 'same text, new number', 1),
  },
  {
    short: 'Learning', chapter: 'concept', title: 'Why training works on samples',
    body: [
      `<p>A real model never sees the true chances. It sees real text: one word at a time, drawn from the truth. Our demo draws ${fmtInt(SAMPLE.n)} words from the truth with the seeded generator ${raw(CMD.seed)} and averages the surprise under each guess: ${s.models.map((m, i) => `${m.short} ${bits3(s.samp[i])} (formula ${f3(m.ce)})`).join('; ')}.</p>`,
      `<p>The averages of many draws land close to the formula (our reading: more draws, closer). So minimising the average loss over training text is the same as minimising the cross-entropy, and, since the floor is fixed, the KL.</p>`,
      `<p>The same score is used between two models. Hinton and colleagues train a small model on the big model's full probability list: "${say('distill1')}" and then "${say('distill2')}" Using the whole list as the target carries more information than one correct word (our reading).</p>`,
    ],
    callout: { kind: 'insight', text: 'Sampled words are enough: their average surprise approaches the cross-entropy.' },
    changes: [['+', 'average of draws ≈ formula']], metrics: chips('over training text', `${fmtInt(SAMPLE.n)} draws`, bits3(s.samp[1])),
    scene: () => tableCard('Draws against the formula, bits (ours)', [['guess', 14, 'start'], ['formula', 260, 'end'], ['draws', 406, 'end']], s.models.map((m, i) => [m.short, f3(m.ce), f3(s.samp[i])]), 'samples agree', 1),
  },
  {
    short: 'Summary', chapter: 'result', title: 'What to carry forward',
    body: [
      `<p>Surprise is minus the log of the chance. Cross-entropy is the average surprise under a guess. Entropy is the floor, ${bits3(s.H)} in our toy. KL is the gap above the floor and has a direction. Perplexity is two to the power of the loss in bits (or e to the loss in nats): about how many equally likely choices the model faces, and only comparable on one tokenizer.</p>`,
      `<p>What we did not show: a loss measured on a real model, or what a good value is for Qwen3-8B on real text. Nothing here was run on a GPU. Next: how numbers are stored in memory and what that does to them (lesson 0.7).</p>`,
    ],
    callout: { kind: 'tip', text: 'Loss in nats, perplexity as e to the loss, KL as the gap above the floor.' },
    changes: [['+', 'loss, floor, gap, choices']], metrics: chips('all', 'a log and a mean', 'a score to compare'),
    scene: () => textCard('Cross-entropy in one page', [
      'surprise: minus the log of the chance',
      'cross-entropy: average surprise',
      'KL: cross-entropy minus the floor',
      'perplexity: the loss as a count',
    ], 'loss, gap, count'),
  },
];

export const lesson = {
  id: 't0-cross-entropy-perplexity', number: '0.6', track: 'Track 0: Maths and tools', section: 'Lessons',
  title: 'Cross-entropy, perplexity and KL',
  summary: 'How one number scores a guessed list of probabilities, what perplexity and KL divergence add to it, and why the direction and the tokenizer matter, shown on a four-word toy and Qwen3-8B\'s vocabulary.',
  minutes: 13, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '0.7 Number formats', nextHref: '#/0.7/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Surprise and cross-entropy', step: 3 },
    { text: 'KL divergence and its direction', step: 5 },
    { text: 'From logits to the loss', step: 7 },
    { text: 'Perplexity, and why the tokenizer matters', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t0-cross-entropy-perplexity.py', import.meta.url), 'The toy\'s surprise, cross-entropy, KL and perplexity, the loss from logits, Qwen3-8B\'s even-guess loss and the seeded draws. Change a guess and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t0-cross-entropy-perplexity/math.js'),
  },
};
