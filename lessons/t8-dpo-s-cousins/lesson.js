// Lesson 8.18: DPO's cousins. Every fact comes from ./math.js; no number is typed here
// (tests/check-t8-dpo-s-cousins.mjs fails if one is).
import {
  story, quiz, say, CMD, EXPR, FORMULA, PAIR, DIAL, TRAIN, PUBLISHED, PASSES, QWEN,
  SOURCES, CHECKED, WORK, DEEPER, TRL_VERSION, fmtInt, f2, f3, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const qt = (k) => `"${esc(say(k))}"`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (method, fixes, costs) => ({ method: metric(method, 'the method'), fixes: metric(fixes, 'what it changes'), costs: metric(costs, 'what it costs') });
const p = s.p, sw = s.sw, shown = s.shown, bal = s.bal, last = sw[sw.length - 1], fin = shown[shown.length - 1];
const cols2 = (a, b) => [[a, 14, 'start'], [b, 100, 'start']];
const cols3 = (a, b, c) => [[a, 14, 'start'], [b, 250, 'end'], [c, 406, 'end']];
const cols4 = (a, b, c, d) => [[a, 14, 'start'], [b, 190, 'end'], [c, 300, 'end'], [d, 406, 'end']];

const steps = [
  {
    short: 'Four complaints', chapter: 'problem', title: 'One recipe, four complaints',
    body: [
      `<p>DPO (lesson 8.17) teaches a model from <b>pairs</b>: for one prompt, a better reply (the winner) and a worse one (the loser). It needs no reward model; the DPO paper calls it ${qt('dpoImplicit')}. What it does keep is a frozen copy of the starting model, the <b>reference</b>, and asks how much more the <b>policy</b> (the model being trained) likes each reply than the reference does. ${FORMULA.dpo}.</p>`,
      `<p>Four later methods each change one part of that recipe. <b>IPO</b> changes the loss, because DPO's can overfit when labels are sure. <b>KTO</b> drops the need for pairs. <b>ORPO</b> drops the reference copy and the separate SFT stage (lesson 8.3). <b>SimPO</b> drops the reference copy and scores replies by their average log-probability per token. (A log-probability is the log of the chance the model gave a reply; it is zero or below.)</p>`,
      `<p>We test one idea per step on one made-up pair. Our reading: this is a map of what each paper says it fixes, not a ranking. The demo is a toy and we ran nothing on a GPU.</p>`,
    ],
    callout: { kind: 'insight', text: 'Each cousin keeps DPO\'s pairs-and-gap idea and changes one thing. Learn the one thing.' },
    changes: [['+', 'four methods, four complaints']], metrics: chips('DPO and four', 'one part each', 'varies'),
    scene: () => tableCard('What each one changes', cols2('method', 'what it changes'), [
      ['IPO', 'the loss, for sure labels'],
      ['KTO', 'no pairs, good or bad labels'],
      ['ORPO', 'no reference, no SFT stage'],
      ['SimPO', 'no reference, per-token score'],
    ], 'one change each'),
  },
  {
    short: 'DPO, one pair', chapter: 'concept', title: 'DPO on one pair, with numbers',
    body: [
      `<p>Here is our pair, with made-up numbers. The winner has ${PAIR.wTokens} tokens. The policy gave it a total log-probability of ${f2(PAIR.wLp)} and the reference gave ${f2(PAIR.wRef)}. The loser has ${PAIR.lTokens} tokens, with ${f2(PAIR.lLp)} from the policy and ${f2(PAIR.lRef)} from the reference.</p>`,
      `<p>For each reply, subtract: policy minus reference. Winner: ${EXPR.gapW}. Loser: ${EXPR.gapL}. The policy likes the winner more than the reference does and the loser less. The difference is the gap Δ: ${EXPR.delta}.</p>`,
      `<p>DPO multiplies the gap by beta (${DIAL.beta}; TRL ${TRL_VERSION} defaults to ${PUBLISHED.trlBeta}): ${EXPR.z}. The loss is the negative log of the sigmoid of that (a sigmoid squeezes any number into the range zero to one): ${f3(p.dpo)}. The loss shrinks as Δ grows. Its slope, how hard it still pushes Δ up, is ${f3(p.push)} here. Our arithmetic.</p>`,
    ],
    callout: { kind: 'insight', text: 'One number, the gap, carries the whole pair. Every cousin below reads the same pair differently.' },
    changes: [['+', 'a gap between winner and loser']], metrics: chips('DPO', 'the gap Δ', `loss ${f3(p.dpo)}`),
    scene: () => tableCard('Our pair (made-up numbers)', cols4('reply', 'tokens', 'policy', 'minus ref'), [
      ['winner', String(PAIR.wTokens), f2(PAIR.wLp), f2(p.rw)],
      ['loser', String(PAIR.lTokens), f2(PAIR.lLp), f2(p.rl)],
      ['gap', '', '', f2(p.delta)],
    ], 'one pair, one gap', 2),
  },
  {
    short: 'IPO', chapter: 'concept', title: 'IPO: a target instead of a forever',
    body: [
      `<p>The IPO paper's complaint: ${qt('ipoOverfit')} (KL is a measure of how far the trained model has drifted from the reference; a KL term holds it back.) Our reading: if every pair in the data says the winner wins, no gap is ever big enough. The paper's worry about the DPO-style objective, in its words: ${qt('ipoFew')} the loser's chance zero.</p>`,
      `<p>Our arithmetic below shows the shape. At a larger gap DPO's loss keeps falling, and its push never reaches zero. IPO squares the distance from a target: ${FORMULA.ipo}. The paper: ${qt('ipoRegress')} to a target. TRL ${TRL_VERSION} exposes it as ${raw(CMD.ipo)}, and its config says: ${qt('trlTau')}. So the same default beta of ${PUBLISHED.trlBeta} gives a target of ${EXPR.target}.</p>`,
      `<p>On our pair, Δ is ${f2(p.delta)}, which is ${f2(p.past)} past the target. IPO charges ${f3(p.ipo)} for that overshoot; DPO would still want more.</p>`,
    ],
    callout: { kind: 'insight', text: 'DPO\'s loss only falls as the gap grows. IPO\'s loss has a bottom, at the target.' },
    changes: [['~', 'loss: sigmoid replaced by a squared distance'], ['+', 'a target gap']], metrics: chips('IPO', 'a bottom at the target', `target ${f2(p.target)}`),
    scene: () => tableCard('A growing gap, sure labels', cols4('gap', 'DPO loss', 'DPO push', 'IPO loss'), sw.map((r) => [String(r.d), f3(r.dpo), f3(r.push), fmtInt(r.ipo)]), 'only IPO has a bottom', 2),
  },
  {
    short: 'Two runs', chapter: 'concept', title: 'Run both losses to the end',
    body: [
      `<p>A small run. Start Δ at zero and move it down the slope of each loss, with every label saying the winner wins. DPO uses a step size of ${TRAIN.dpoLr} and IPO ${TRAIN.ipoLr}; we picked both, and they differ because the slopes differ. The point is where each one goes, not how fast. Our arithmetic, in the Python cell below.</p>`,
      `<p>IPO reaches ${f2(fin.ipo)} and stays there. DPO passes that point and keeps going: ${f2(fin.dpo)} after ${fmtInt(TRAIN.show.at(-1))} steps, and still rising. The IPO paper puts the difference this way: ${qt('ipoAvoid')}.</p>`,
      `<p>Two cautions. Real runs stop after a few epochs (passes over the data) and real labels are rarely all sure, so this is the limit of the objective, not what a real DPO run reaches. And the paper's argument is about the objective; we did not run any language model.</p>`,
    ],
    callout: { kind: 'warn', text: 'This is a toy limit. It shows the loss has no bottom, not that every DPO run overfits.' },
    changes: [['+', 'two runs, one target']], metrics: chips('DPO vs IPO', 'where the gap ends', `IPO stops ${f2(fin.ipo)}`),
    scene: () => tableCard('The gap, step by step', cols3('step', 'DPO gap', 'IPO gap'), shown.map((r) => [fmtInt(r.step), f2(r.dpo), f2(r.ipo)]), 'one stops, one climbs', 4),
  },
  {
    short: 'SimPO: length', chapter: 'concept', title: 'SimPO: score what the model writes',
    body: [
      `<p>SimPO's authors start from a mismatch. Their reward is ${qt('simpoReward')} and their reason: DPO's reward is not the score the model goes by when it writes, which they describe as ${qt('simpoGen')}. They write: ${qt('simpoMismatch')}.</p>`,
      `<p>Our pair shows why per-token matters. The totals are ${f2(PAIR.wLp)} and ${f2(PAIR.lLp)}, a difference of ${f2(p.sumGap)}. But the loser is ${s.longerBy.toFixed(2)} times as long. Divide by the number of tokens: winner ${EXPR.avgW}, loser ${EXPR.avgL}. Per token the two are ${f3(p.avgGap)} apart. Our arithmetic with made-up numbers.</p>`,
      `<p>The paper's own test removes the length division from SimPO: ${qt('simpoLN')} (LN is length normalization.) TRL exposes a length-normalized loss as ${raw(CMD.simpo)}: ${qt('trlSimpo')} We did not check whether that variant also drops the reference model.</p>`,
    ],
    callout: { kind: 'insight', text: 'Summed log-probabilities grow with length. An average per token does not.' },
    changes: [['~', 'reward: average log-probability per token']], metrics: chips('SimPO', 'per-token reward', `gap ${f3(p.avgGap)}`),
    scene: () => tableCard('Same pair, two ways to score', cols4('', 'winner', 'loser', 'gap'), [
      ['summed', f2(PAIR.wLp), f2(PAIR.lLp), f2(p.sumGap)],
      ['per token', f3(p.avgW), f3(p.avgL), f3(p.avgGap)],
    ], 'divide by the length', 1),
  },
  {
    short: 'SimPO: margin', chapter: 'concept', title: 'SimPO: a margin and no reference',
    body: [
      `<p>SimPO multiplies each average by its own beta (${DIAL.simBeta}, our choice) and asks for a margin: ${FORMULA.simpo}. The paper: ${qt('simpoMargin')}.</p>`,
      `<p>On our pair: winner ${f2(p.sw)}, loser ${f2(p.sl)}, margin ${f2(p.margin)}. Gamma is ${DIAL.gamma} (our choice), so the sigmoid sees ${EXPR.sim}. Loss ${f3(p.simpo)}, against ${f3(p.simpoNoMargin)} without gamma. The margin keeps the loss high until the winner is clearly ahead. Our arithmetic.</p>`,
      `<p>Nothing in it needs the reference, so no second copy of the model. The authors' measurement: ${qt('simpoEff')} ${qt('simpoSetup')}. That is their setup, not ours, and it is measured against a vanilla DPO implementation; the paper adds that DPO can be as memory efficient if its reference passes are run separately. They also warn: ${qt('simpoNoKl')}. Their abstract claims gains over DPO of up to ${PUBLISHED.simpoAlpaca} points on AlpacaEval 2 and ${PUBLISHED.simpoArena} on Arena-Hard, on Mistral, Llama 3 and Gemma 2 models. We did not re-run any of it.</p>`,
    ],
    callout: { kind: 'tip', text: 'No reference copy means less memory, and also no KL leash. The paper says so itself.' },
    changes: [['-', 'the reference model'], ['+', 'a target margin']], metrics: chips('SimPO', 'no reference, a margin', `loss ${f3(p.simpo)}`),
    scene: () => tableCard('SimPO on our pair', cols3('part', 'winner', 'loser'), [
      ['average log-prob', f3(p.avgW), f3(p.avgL)],
      ['times beta', f2(p.sw), f2(p.sl)],
      ['margin minus gamma', f2(p.arg), ''],
      ['loss', f3(p.simpo), ''],
    ], 'no reference needed', 3),
  },
  {
    short: 'KTO: no pairs', chapter: 'concept', title: 'KTO: one reply, one label',
    body: [
      `<p>Pairs are costly: two replies to one prompt and someone choosing. Often you only have a label on single replies, good or bad. KTO's abstract: it matches or exceeds pair methods at its tested sizes ${qt('ktoBinary')}. TRL describes the data as ${qt('trlKtoBinary')}.</p>`,
      `<p>KTO still uses the reference. For one reply it takes the gap (policy minus reference) and compares it to a reference point z: ${FORMULA.kto}. The paper takes z as a KL estimate. TRL ${TRL_VERSION}: ${qt('trlKtoKl')} In our toy, z is ${DIAL.z0}, made up.</p>`,
      `<p>Score our two replies as if they arrived alone, with beta ${DIAL.ktoBeta}. The winner (good): sigmoid is ${f3(p.kw)}, loss ${f3(p.ktoW)}. The loser (bad): sigmoid is ${f3(p.kl)}, loss ${f3(p.ktoL)}. Each one is judged on its own gap. Our arithmetic.</p>`,
    ],
    callout: { kind: 'insight', text: 'KTO needs a label per reply. A pair is just two labelled replies to the same prompt.' },
    changes: [['-', 'the need for pairs'], ['+', 'a reference point z']], metrics: chips('KTO', 'good or bad labels', `loss ${f3(p.ktoW)}`),
    scene: () => tableCard('Our replies, scored alone', cols4('reply', 'label', 'gap', 'loss'), [
      ['winner', 'good', f2(p.rw), f3(p.ktoW)],
      ['loser', 'bad', f2(p.rl), f3(p.ktoL)],
    ], 'each judged alone', 1),
  },
  {
    short: 'KTO: weights', chapter: 'concept', title: 'KTO when one kind is rare',
    body: [
      `<p>Real label sets are lopsided. KTO has a weight for each kind. Define the ratio: ${FORMULA.ratio}. The paper: ${qt('ktoRatio')} the weight on the good ones between ten and fifteen, so the ratio lands from ${PUBLISHED.ktoRange[0]} to ${PUBLISHED.ktoRange[1]}.</p>`,
      `<p>With ${bal[0].nD} good and ${bal[0].nU} bad (our counts), weights of one give a ratio of ${f2(bal[0].ratio)}: the good replies pull a tenth as hard. A weight of ${bal[1].lamD} gives ${f2(bal[1].ratio)}, and ${bal[2].lamD} gives ${f2(bal[2].ratio)}. The paper's own example, for a set where it dropped ${pct(PUBLISHED.ktoDrop)} of the good ones, sets the weight to ${PUBLISHED.ktoLamD}; on our counts that weight gives ${f2(bal[3].ratio)}. Our arithmetic.</p>`,
      `<p>When to use it, from the authors: ${qt('ktoWhen')} Their caution: ${qt('ktoDpoBetter')}. The abstract also claims ${qt('ktoImbalance')}, on their models and data; we did not re-run it.</p>`,
    ],
    callout: { kind: 'tip', text: 'With few good replies, raise their weight until the ratio is near one, not above one and a half.' },
    changes: [['+', 'a weight per kind'], ['+', 'a ratio to check']], metrics: chips('KTO', 'weights by count', `ratio ${f2(bal[1].ratio)}`),
    scene: () => tableCard('Weight on the good replies', cols3('weight', 'good', 'ratio'), bal.map((b) => [String(b.lamD), String(b.nD), f2(b.ratio)]), 'balance the two kinds', 1),
  },
  {
    short: 'ORPO', chapter: 'concept', title: 'ORPO: reading and preferring in one loss',
    body: [
      `<p>ORPO merges two stages. Its claim: ${qt('orpoMinor')}. So its loss is two parts: ${FORMULA.orpo}. The first part is ordinary reading (SFT): make the winner likely. The second part is a penalty on the loser.</p>`,
      `<p>Odds need a chance p for a whole reply. The paper uses ${qt('orpoAvg')} and its odds mean ${qt('orpoOdds')}. On our pair, p (the average chance per token) is ${f3(p.pW)} for the winner and ${f3(p.pL)} for the loser, so the odds are ${f3(p.oddsW)} and ${f3(p.oddsL)}. The log of their ratio is ${f3(p.logOr)}, an odds loss of ${f3(p.lOr)}. The reading loss is ${f3(p.lSft)}. With lambda ${DIAL.lambda} (one of the values the paper tried), the total is ${f3(p.orpo)}. Our arithmetic.</p>`,
      `<p>Why odds, not a plain ratio: ${qt('orpoStable')} No reference copy is needed, so the count of forward passes per batch drops: ${qt('orpoFour')} for a reference method, and ${qt('orpoHalf')}</p>`,
    ],
    callout: { kind: 'insight', text: 'ORPO has no reference and no separate SFT stage: one loss reads the winner and penalizes the loser.' },
    changes: [['-', 'the reference model'], ['-', 'the separate SFT stage'], ['+', 'an odds term']], metrics: chips('ORPO', 'SFT and odds in one', `loss ${f3(p.orpo)}`),
    scene: () => barsCard('Forward passes per batch', [
      { label: 'DPO', v: PASSES.dpo, text: String(PASSES.dpo), color: COL.changed },
      { label: 'ORPO', v: PASSES.orpo, text: String(PASSES.orpo), color: COL.hit },
    ], 'half the passes'),
  },
  {
    short: 'Which one', chapter: 'result', title: 'What each costs, and how to choose',
    body: [
      `<p>The table sums up what each method needs. A frozen reference copy of Qwen3-8B in BF16 is ${fmtInt(QWEN.totalBytes)} bytes, about ${s.gb.toFixed(1)} GB of weights (the saved file sizes, our arithmetic), before gradients or optimizer state. DPO, IPO and KTO carry it. ORPO and SimPO do not. TRL ${TRL_VERSION} keeps ORPO in its experimental part: ${raw(CMD.experimental)}. Its page says: ${qt('trlOrpo')}</p>`,
      `<p>Our reading, from the papers above and not from a run: with single good or bad labels, KTO is the one that fits; with pairs whose labels are always the same, IPO's target is the reason to look; with memory tight, ORPO and SimPO drop the reference copy. The KTO authors close with ${qt('ktoNoOne')} (a HALO is a human-aware loss, the KTO paper's name for losses of this kind). ${raw(CMD.kto)} and ${raw(CMD.orpo)} are the TRL names for two of the four methods.</p>`,
      `<p>What we could not show: any run on a language model, any ranking, and any benchmark. The made-up pair shows how each loss reads one example. The published numbers are the authors' own on their setups, and we did not re-run them. We also did not read TRL's ORPO config file; it was not at the path we tried. Next: GRPO, learning from answers that can be checked (lesson 8.19).</p>`,
    ],
    callout: { kind: 'tip', text: 'Pick by your data and your memory first. Then test on your own prompts.' },
    changes: [['+', 'a table of data and memory needs']], metrics: chips('all four', 'one change each', `reference ${s.gb.toFixed(1)} GB`),
    scene: () => tableCard('What each one needs', [['method', 14, 'start'], ['data', 90, 'start'], ['reference copy', 290, 'start']], [
      ['DPO', 'pairs', 'yes'],
      ['IPO', 'pairs', 'yes'],
      ['KTO', 'good or bad labels', 'yes'],
      ['ORPO', 'pairs', 'no'],
      ['SimPO', 'pairs', 'no'],
    ], 'data and memory'),
  },
];

export const lesson = {
  id: 't8-dpo-s-cousins', number: '8.18', track: 'Track 8: Post-training', section: 'Lessons',
  title: 'DPO\'s cousins',
  summary: 'What IPO, KTO, ORPO and SimPO each change about DPO: a loss with a target, labels on single replies, no reference copy and no SFT stage, and a per-token reward with a margin, shown on one made-up pair and checked against each paper and TRL.',
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '8.19 GRPO and verifiable rewards', nextHref: '#/8.19/1',
  metrics: [{ key: 'method', label: 'Method' }, { key: 'fixes', label: 'Fixes' }, { key: 'costs', label: 'Costs' }],
  legend: [],
  goals: [
    { text: 'Which complaint each method answers', step: 1 },
    { text: 'Read one pair with DPO and with IPO', step: 4 },
    { text: 'Read it with SimPO, KTO and ORPO', step: 9 },
    { text: 'What each needs in data and memory', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t8-dpo-s-cousins.py', import.meta.url), 'Scores one made-up pair with the DPO, IPO, SimPO, ORPO and KTO losses, runs DPO and IPO on sure labels, and prints the KTO weight ratios. Change a log-probability, a beta or a weight and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t8-dpo-s-cousins/math.js'),
  },
};
