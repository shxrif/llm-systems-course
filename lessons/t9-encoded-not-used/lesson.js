// Lesson 9.6: encoded is not used. Every fact comes from ./math.js; no number is typed here
// (tests/check-t9-encoded-not-used.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, TOY, PAPER, HID,
  SOURCES, CHECKED, WORK, DEEPER, fmtInt, pct, pts, p1, p2,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), P = PAPER, I = s.ind, T = s.tied;
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });

const steps = [
  {
    short: 'The score', chapter: 'problem', title: 'A probe finds it. Does the model use it?',
    body: [
      `<p>A <b>probe</b> is a small classifier trained on a model's activations to predict a property (lesson 9.4). Elazar and colleagues probed BERT (${say('bert')}) for six properties. For <b>phrase start</b> (is this word the first of a phrase?) the probe scored ${p2(P.probe[4])}. Always guessing the most common label, the <b>majority baseline</b>, scores ${p2(P.majority[4])}. So the probe beats the baseline by ${p1(s.marginStart)} points: the feature is clearly there.</p>`,
      `<p>Then they removed that feature from the activation and let BERT predict the masked word (a word hidden from the model, which it has to guess). Word-prediction accuracy went from ${p2(P.vanilla[4])} to ${p2(P.amnesic[4])}. The paper: "${say('small')}" Nothing was lost.</p>`,
      `<p>The paper's warning: "${say('naive')}" Its answer: "${say('notCase')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'A feature can be easy to read and still not be used by the model.' },
    changes: [['+', 'a test that changes the activation']], metrics: chips('phrase start in BERT', 'one removal run', `${p2(P.amnesic[4])} words correct`),
    scene: () => barsCard('Phrase start in BERT (paper)', [
      { label: 'probe', v: P.probe[4], text: p2(P.probe[4]), color: COL.hit },
      { label: 'majority', v: P.majority[4], text: p2(P.majority[4]), color: COL.mixed },
      { label: 'words before', v: P.vanilla[4], text: p2(P.vanilla[4]), color: COL.mixed },
      { label: 'words after', v: P.amnesic[4], text: p2(P.amnesic[4]), color: COL.changed },
    ], 'readable, not used'),
  },
  {
    short: 'Two questions', chapter: 'concept', title: 'Two questions, two experiments',
    body: [
      `<p>A probe answers: <i>can I read this feature from the activation?</i> Use asks something else: <i>if this feature changed, would the output change?</i> The second needs an <b>intervention</b>: you change a value inside the run, let the rest of the model go on, and compare the output with the unchanged run.</p>`,
      `<p>The paper states the gap in its abstract: "${say('inability')}". And its finding: "${say('notCorrelated')}". Our reading: how well a probe scores says how readable a feature is, not how much the output needs it.</p>`,
      `<p>The probe is still the first step. It tells you <i>where</i> to intervene: the direction in activation space that carries the feature. The intervention then tells you whether anything downstream cares.</p>`,
    ],
    callout: { kind: 'insight', text: 'Probe: can it be read? Intervention: does the output depend on it?' },
    changes: [['+', 'readable and used are two claims']], metrics: chips('inside one run', 'a second run', 'a claim about use'),
    scene: () => textCard('Two claims, two tests', [
      'probe: the feature can be read',
      'intervention: change it, watch the output',
      'the probe finds the direction',
      'the intervention tests the direction',
    ], 'readable is not used'),
  },
  {
    short: 'The recipe', chapter: 'concept', title: 'Remove the direction, run the rest',
    body: [
      `<p>The paper's method, <b>amnesic probing</b>, "${say('intuition')}" In their words: "${say('remove')}"</p>`,
      `<p>To remove a feature they use iterative nullspace projection (INLP): "${say('inlp')}" (Z is the property to remove, H the representations.) The method behind it: "${say('inlpMethod')}" A <b>projection</b> here means taking out the part of a vector that lies along one direction.</p>`,
      `<p>For one direction, with <i>u</i> the probe's direction scaled to length one and <i>h</i> the activation, the removal is ${raw(FORMULA.erase)} (our arithmetic: the dot product <i>h · u</i> is how much of <i>h</i> lies along <i>u</i>). After it, the activation has nothing left along <i>u</i>. Then the rest of the model runs on the changed activation.</p>`,
    ],
    callout: { kind: 'tip', text: `Remove: ${FORMULA.erase}. Then run the rest of the model and compare.` },
    changes: [['+', 'erase one direction at one layer']], metrics: chips('one layer, one direction', 'one forward pass', 'output with and without'),
    scene: () => textCard('Amnesic probing in four moves', [
      'train a probe for the feature',
      'take its direction u',
      'remove u from the activation',
      'run on, compare the output',
    ], 'remove, then compare'),
  },
  {
    short: 'Our toy', chapter: 'concept', title: 'A toy where we know the answer',
    body: [
      `<p>We ran no model, so we build a toy where the truth is known. Our toy: a token is a vector of ${fmtInt(TOY.dim)} numbers. Number zero holds feature A (plus or minus one), number one holds feature B (plus or minus one), and every number gets noise up to ${TOY.noise} in size. Seeded random numbers, so the page and the Python cell print the same lines.</p>`,
      `<p>The rest of the model, the <b>readout</b>, looks at number zero only: it reads A and ignores B. So by construction A is used and B is encoded but not used. The readout's accuracy at guessing A on ${fmtInt(TOY.test)} test tokens is ${pct(s.base)}.</p>`,
      `<p>The probe is the simplest linear one: the direction from the average vector of the minus class to the average of the plus class. Trained on ${fmtInt(TOY.train)} tokens, it reads A with ${pct(I.probeA)} accuracy and B with ${pct(I.probeB)} on the test tokens. A probe alone cannot tell the two features apart. This is our toy, not a language model.</p>`,
    ],
    callout: { kind: 'tip', text: 'In a toy you can build the answer in, then check the test finds it.' },
    changes: [['+', 'A is read, B is encoded only']], metrics: chips('our toy, seeded', `${pct(I.probeA)}, ${pct(I.probeB)}`, 'both look encoded'),
    scene: () => tableCard('Our toy: what each part does', [['part', 14, 'start'], ['value', 406, 'end']], [
      ['numbers per token', fmtInt(TOY.dim)],
      ['probe score, feature A', pct(I.probeA)],
      ['probe score, feature B', pct(I.probeB)],
      ['model accuracy, no change', pct(s.base)],
    ], 'both readable', 1),
  },
  {
    short: 'Erase A, B', chapter: 'concept', title: 'Erase each direction and watch the output',
    body: [
      `<p>Now the experiment. Take the probe's direction for A, remove it from every test token, and run the readout. Model accuracy goes from ${pct(s.base)} to ${pct(I.A.erase)}. Do the same for B's direction: accuracy is ${pct(I.B.erase)}.</p>`,
      `<p>Both probes scored well. Only one removal hurt. That is the whole point: the probe could not tell A from B, and the intervention can. Our reading: the output <i>depends on</i> A and does not depend on B.</p>`,
      `<p>B's removal changed accuracy by ${pts(Math.abs(s.base - I.B.erase))}, not exactly nothing. The probe's direction is not exactly B's axis: it has a small part (${p2(I.B.u0)} of its length) along number zero. Real probe directions are rarely clean either.</p>`,
    ],
    callout: { kind: 'insight', text: 'Equal probe scores, very different removals: the removal shows which one the output needs.' },
    changes: [['~', `erase A: ${pct(s.base)} down to ${pct(I.A.erase)}`], ['~', `erase B: stays near ${pct(I.B.erase)}`]], metrics: chips('our toy, test tokens', 'one run per feature', `${pct(I.A.erase)} against ${pct(I.B.erase)}`),
    scene: () => barsCard('Model accuracy after erasing (our toy)', [
      { label: 'no change', v: s.base, text: pct(s.base), color: COL.mixed },
      { label: 'erase A', v: I.A.erase, text: pct(I.A.erase), color: COL.changed },
      { label: 'erase B', v: I.B.erase, text: pct(I.B.erase), color: COL.hit },
    ], 'A is used, B is not'),
  },
  {
    short: 'Random control', chapter: 'concept', title: 'Any change might hurt: run the control',
    body: [
      `<p>The paper names a worry: "${say('anyChange')}" Its answer, a control: "${say('rand')}" The rule: "${say('randLower')}" And the other side: "${say('randSame')}"</p>`,
      `<p>Our version of the control: erase ${fmtInt(TOY.randDirs)} random directions, one at a time, and run the readout each time. Average accuracy: ${pct(I.randMean)}. Worst single direction: ${pct(I.randWorst)}. Erasing A gave ${pct(I.A.erase)}, far below the worst random one, so the damage is not just "we changed something". Erasing B gave ${pct(I.B.erase)}, no worse than the random directions.</p>`,
      `<p>The drop for A (${pts(s.indDrop)}) against the average random drop (${pts(s.randDrop)}) is our arithmetic. With only ${fmtInt(TOY.randDirs)} directions and one seed, the control is a rough yardstick; more directions make it firmer.</p>`,
    ],
    callout: { kind: 'warn', text: 'Compare the drop with random directions of the same count, not with zero.' },
    changes: [['+', 'random directions as the yardstick']], metrics: chips('our toy', `${fmtInt(TOY.randDirs)} extra removals`, `${pct(I.randMean)} on average`),
    scene: () => barsCard('Erase a feature or a random direction (our toy)', [
      { label: 'erase A', v: I.A.erase, text: pct(I.A.erase), color: COL.changed },
      { label: 'random worst', v: I.randWorst, text: pct(I.randWorst), color: COL.mixed },
      { label: 'random mean', v: I.randMean, text: pct(I.randMean), color: COL.mixed },
      { label: 'erase B', v: I.B.erase, text: pct(I.B.erase), color: COL.hit },
    ], 'beat the random control'),
  },
  {
    short: 'Flip', chapter: 'concept', title: 'Flip it: a stronger test',
    body: [
      `<p>Erasing asks whether the model needs the feature. A <b>flip</b> asks whether it reads the feature's value. Instead of removing the direction, reflect the activation across it: ${raw(FORMULA.flip)} (our arithmetic). What was plus becomes minus along <i>u</i>.</p>`,
      `<p>In our toy, flipping A's direction takes model accuracy to ${pct(I.A.flip)}. That is below chance, which is the point: the output now follows the flipped value. Flipping B's direction leaves it at ${pct(I.B.flip)}. Flipping a random direction gives ${pct(I.randFlipMean)} on average.</p>`,
      `<p>Our reading: a flip that moves the output the opposite way shows the model reads the sign of the feature, not only that it needs the direction. Copying a value in from another run, the cousin of this test, is activation patching (lesson 9.14); replacing values to see what breaks is ablation (lesson 9.13).</p>`,
    ],
    callout: { kind: 'tip', text: 'Output below chance after a flip: the model follows that feature.' },
    changes: [['~', `flip A: ${pct(I.A.flip)}`], ['~', `flip B: stays near ${pct(I.B.flip)}`]], metrics: chips('our toy, test tokens', 'one run per feature', `${pct(I.A.flip)} after flipping A`),
    scene: () => barsCard('Model accuracy after flipping (our toy)', [
      { label: 'no change', v: s.base, text: pct(s.base), color: COL.mixed },
      { label: 'flip A', v: I.A.flip, text: pct(I.A.flip), color: COL.changed },
      { label: 'flip B', v: I.B.flip, text: pct(I.B.flip), color: COL.hit },
      { label: 'flip random', v: I.randFlipMean, text: pct(I.randFlipMean), color: COL.mixed },
    ], 'the output follows A'),
  },
  {
    short: 'BERT results', chapter: 'concept', title: 'What the paper found in BERT',
    body: [
      `<p>The paper's table (BERT, masked-word prediction) has six properties, in this order: dependency relations (dep), fine and coarse part of speech (f-pos, c-pos), named entities (ner), phrase start and phrase end. Its header row: "${say('header')}". "Vanilla" means nothing removed, "Amnesic" means after removal, "N. dir" means the number of directions removed. Probe scores: "${say('rowProbe')}" Majority baselines: "${say('rowMajority')}" Word accuracy with nothing removed: "${say('rowVanilla')}" After removal: "${say('rowAmnesic')}" The directions removed: "${say('rowDirs')}"</p>`,
      `<p>The paper's reading of the drops: "${say('drops')}" Phrase markers: "${say('small')}" Its summary: "${say('conclude')}"</p>`,
      `<p>Set the probe margins next to the drops (our arithmetic from the table). Coarse part of speech (c-pos): probe ${p1(s.marginCpos)} points over the baseline, ${p1(P.drops.cpos)} points lost on removal. Named entities (ner): ${p1(s.marginNer)} over, ${p1(P.drops.ner)} lost. Phrase start: ${p1(s.marginStart)} over, nothing lost. Phrase start had a bigger margin than ner but lost nothing, while ner lost ${p1(P.drops.ner)} points. Our reading: this fits the paper's finding: "${say('notCorrelated')}".</p>`,
    ],
    callout: { kind: 'insight', text: 'Probe margin over the baseline did not line up with how much removal hurt.' },
    changes: [['~', 'probe margin and removal cost disagree']], metrics: chips('BERT, six properties', 'one removal per property', `${p1(P.drops.dep)} lost on dep`),
    scene: () => tableCard('Probe margin against removal (BERT, paper)', [['property', 14, 'start'], ['probe over', 270, 'end'], ['removal', 406, 'end']], [
      ['c-pos', p1(s.margin[2]), `−${p1(P.drops.cpos)}`],
      ['ner', p1(s.margin[3]), `−${p1(P.drops.ner)}`],
      ['phrase start', p1(s.margin[4]), `+${p2(P.gains.start)}`],
      ['phrase end', p1(s.margin[5]), `+${p2(P.gains.end)}`],
    ], 'margin is not use', 2),
  },
  {
    short: 'Tied features', chapter: 'concept', title: 'When B is tied to A',
    body: [
      `<p>Make B equal to A on ${pct(TOY.tie, 0)} of tokens, as when two properties go together in real text. The readout still ignores B. Now the probe for B scores ${pct(T.probeB)}, and its direction leans on both numbers: ${p2(T.B.u0)} along number zero and ${p2(T.B.u1)} along number one.</p>`,
      `<p>Erase that direction and model accuracy falls from ${pct(s.base)} to ${pct(T.B.erase)}, though B is not read at all (our toy). The paper names this: "${say('correlating')}" On its dependency property: "${say('coupled')}"</p>`,
      `<p>Their check: "${say('restore')}" Our reading: a drop after erasing a feature is a claim about the direction, not yet about the feature. To pin it on the feature, give the model the feature back and see whether the damage goes away, or test features that are not tied.</p>`,
    ],
    callout: { kind: 'warn', text: 'A drop after erasing B may be damage to a feature tied to B.' },
    changes: [['~', `erase B, tied: ${pct(T.B.erase)}`]], metrics: chips('our toy, tied features', 'a restore run', `${pct(T.B.erase)} after erasing B`),
    scene: () => barsCard('Erase B, with and without a tie (our toy)', [
      { label: 'no change', v: s.base, text: pct(s.base), color: COL.mixed },
      { label: 'B independent', v: I.B.erase, text: pct(I.B.erase), color: COL.hit },
      { label: 'B tied to A', v: T.B.erase, text: pct(T.B.erase), color: COL.changed },
    ], 'the drop may be a neighbour'),
  },
  {
    short: 'Qwen3-8B', chapter: 'concept', title: 'The same test on Qwen3-8B',
    body: [
      `<p>A Qwen3-8B hidden vector has ${fmtInt(HID)} numbers per token (hidden size, from its config.json). One removed direction takes out ${EXPR.one} of that width (our arithmetic), a small change. The paper removed ${fmtInt(P.dirs[0])} directions for its dependency property; the same count in a Qwen3-8B vector would be ${EXPR.share} of the width (our arithmetic; the paper ran BERT, not Qwen3-8B). Our reading: removing that many random directions could change the output by itself, which is why the paper's random control removes the same count.</p>`,
      `<p>On a real model you would capture the activation with a hook (lesson 9.2), remove the probe's direction inside the hook, let the later layers run, and compare the output (for example the next-word probabilities) with the run that was not changed. We did not run this on Qwen3-8B, so we have no number for it; the toy shows the shape of the result, not its size.</p>`,
    ],
    callout: { kind: 'tip', text: 'Match the number of removed directions in the random control to the number removed for the feature.' },
    changes: [['+', 'a removal inside a hook']], metrics: chips('one Qwen3-8B layer', 'a pass per variant', 'two outputs'),
    scene: () => tableCard('Removed directions in a Qwen3-8B vector (our arithmetic)', [['removal', 14, 'start'], ['share of width', 406, 'end']], [
      ['one direction', pct(s.oneShare, 3)],
      ['the paper\'s dep count', pct(s.dirsShare)],
    ], 'same count, random', 1),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'Encoded is not used, in four lines',
    body: [
      `<p>One: a probe shows a feature is <i>readable</i>. Two: to show it is <i>used</i>, remove or flip its direction at one layer, run the rest of the model and compare the output. Three: run the same removal with random directions of the same count, and check whether the feature is tied to others. Four: write the claim with the layer, the inputs and the metric.</p>`,
      `<p>What it buys: a claim about the output, not only about the activation. What it does not: the claim for other layers, other inputs or other models. We did not run any model for this lesson; the numbers are the paper's (BERT) and our toy's.</p>`,
      `<p>Next: reading attention patterns (lesson 9.7).</p>`,
    ],
    callout: { kind: 'tip', text: 'Probe for where, intervene for whether, random directions for how much.' },
    changes: [['+', 'readable and used kept apart']], metrics: chips('every feature claim', 'one intervention run', 'used, or only readable'),
    scene: () => textCard('Before you say "the model uses it"', [
      'find the direction with a probe',
      'remove or flip it, run the rest',
      'compare with random directions',
      'check features that are tied to it',
    ], 'readable, then test use'),
  },
];

export const lesson = {
  id: 't9-encoded-not-used', number: '9.6', track: 'Track 9: Interpretability', section: 'Lessons',
  title: 'Encoded is not used',
  summary: 'Why a probe that finds a feature does not show the model uses it, and how removing or flipping the feature\'s direction (amnesic probing, with a random-direction control) shows whether the output depends on it, with BERT numbers from the paper and a seeded toy.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '9.7 Reading attention patterns', nextHref: '#/9.7/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why readable is not used', step: 2 },
    { text: 'Remove or flip a direction, then compare', step: 3 },
    { text: 'The random-direction control', step: 6 },
    { text: 'Why tied features can fool the test', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t9-encoded-not-used.py', import.meta.url), 'The toy: two features, a probe for each, and the model accuracy after erasing or flipping each probe direction, with and without a tie between the features. Change the noise or the tie and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t9-encoded-not-used/math.js'),
  },
};
