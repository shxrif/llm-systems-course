// Lesson 10.14: capstone, ship a fine-tuned model. Every fact comes from ./math.js; no number is typed here
// (tests/check-t10-capstone-ship-fine.mjs fails if one is).
import {
  story, quiz, say, EXPR, CMD, JOB, EVAL, LIVE, CANARY, GATES, VERSION, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, fmtMB, fmtGB, fmtMs, fmtUs, pct, pts, f2,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), [eHeld, eSized, eBig] = s.e;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const CI = pct(JOB.conf, 0);
const day = (d) => `day ${d}`;

const steps = [
  {
    short: 'The job', chapter: 'problem', title: 'One job, seven gates',
    body: [
      `<p>This is the last lesson of the track, so it uses one made-up job from start to end. A company wants support tickets sorted into the right queue. Success means ${pct(JOB.bar, 0)} of tickets sorted correctly. The open model is Qwen3-8B, on one H100, served with vLLM ${VERSION}. Every score, set size and traffic figure below is invented and seeded. Nothing here ran on a GPU.</p>`,
      `<p>Shipping a fine-tuned model is seven checks in a row, and each one has to leave something a second person can inspect: ${GATES.map((g) => raw(g)).join(', ')}. The rest of the lesson takes them one at a time and puts a number on each.</p>`,
    ],
    callout: { kind: 'insight', text: 'A model ships when each gate has left a file or a number a reviewer can check.' },
    changes: [['+', 'seven gates, each with evidence']], metrics: chips('your own job', 'seven checks', 'a shipped adapter'),
    scene: () => textCard('From idea to live model', [
      'evidence: is training needed?',
      'train, exam, serve, card',
      'watch the live traffic',
      'roll out as a canary',
    ], 'seven gates'),
  },
  {
    short: 'Evidence', chapter: 'concept', title: 'Gate one: can prompting already do it?',
    body: [
      `<p>The Smol Training Playbook says to start here: "${say('firstFind')}" (lesson 10.1 covers the question in full.)</p>`,
      `<p>Our prompted Qwen3-8B scores ${pct(JOB.base, 0)} on ${fmtInt(JOB.held)} held-out tickets (made up). A score from a finite set is noisy, so we attach an error bar. The <b>standard error</b> is the typical size of that noise: ${raw(EXPR.se)}. Miller's paper gives the same formula for a score that is a share of right answers, and says: "${say('ci95')}" the score plus or minus ${f2(JOB.z)} standard errors.</p>`,
      `<p>Our arithmetic: the standard error is ${pct(s.baseSe, 2)}, so the ${CI} interval runs from ${pct(s.baseLo, 1)} to ${pct(s.baseHi, 1)}. Even its upper end is ${pts(s.baseShort, 1)} points short of the bar. Our reading: the gap is not noise, so prompting alone fails this job, and a fine-tune is worth trying.</p>`,
    ],
    callout: { kind: 'tip', text: 'Compare the upper end of the interval with the bar before you spend a GPU hour.' },
    changes: [['+', 'prompted score with its interval']], metrics: chips('held-out set', `${fmtInt(JOB.held)} tickets`, `top ${pct(s.baseHi, 1)}`),
    scene: () => barsCard('Prompted model against the bar', [
      { label: 'prompted', v: JOB.base, text: pct(JOB.base, 0), color: COL.own },
      { label: 'upper end', v: s.baseHi, text: pct(s.baseHi, 1), color: COL.mixed },
      { label: 'the bar', v: JOB.bar, text: pct(JOB.bar, 0), color: COL.changed },
    ], 'short of the bar'),
  },
  {
    short: 'Train', chapter: 'concept', title: 'Gate two: train an adapter, not the whole model',
    body: [
      `<p>A <b>LoRA adapter</b> freezes the base weights and trains two thin matrices beside each big one (lesson 8.7). With rank ${s.rank} on all seven linear layers of all ${s.layers} blocks, Qwen3-8B's adapter has ${fmtInt(s.na)} numbers (our arithmetic: ${raw(EXPR.adapter)}). In BF16 that is ${fmtMB(s.adapterBytes)}, ${pct(s.share, 2)} of the ${fmtGB(s.baseBytes)} of base weights.</p>`,
      `<p>In TRL, which Hugging Face maintains, the training call takes the adapter's settings directly: ${raw(say('peftConfig').replace(/,$/, ''))}. Lesson 10.4's habits matter for this run: record the data version, the seed, the library versions and the settings, so the run can be repeated.</p>`,
      `<p>We did not train anything for this lesson. What the gate must leave behind is the adapter file, the settings and a training log. The next gate decides whether the adapter is any good.</p>`,
    ],
    callout: { kind: 'tip', text: 'Keep the data version, seed and settings next to the adapter file.' },
    changes: [['+', `adapter of ${fmtMB(s.adapterBytes)}`]], metrics: chips('training run', `${fmtMB(s.adapterBytes)} to keep`, `${pct(s.share, 2)} of the base`),
    scene: () => tableCard('The adapter for Qwen3-8B', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['rank', String(s.rank)],
      ['adapter numbers', fmtInt(s.na)],
      ['adapter size', fmtMB(s.adapterBytes)],
      ['base weights', fmtGB(s.baseBytes)],
    ], fmtMB(s.adapterBytes), 2),
  },
  {
    short: 'The exam', chapter: 'concept', title: 'Gate three: freeze the exam before you train',
    body: [
      `<p>The playbook puts evals first: "${say('evalsFirst')}" For us that means a written pass rule and a held-out set, fixed before the first training run. Held-out means no ticket in it appears in any training file; search for that, do not assume it. The playbook also says: "${say('worksWell')}"</p>`,
      `<p>Our pass rule: ${raw(EXPR.gate)}. We ask for the lower end, not the score, because a lucky draw of tickets can lift a score above the bar. The rule is ours, not a standard, and a team could choose another, but it must be chosen before the numbers arrive.</p>`,
      `<p>The paper gives a reporting rule to copy: "${say('reportN')}" So every number in the model card (gate five) carries its set size and its error bar. Lesson 10.3 covers the harder case where an answer has to be judged rather than matched.</p>`,
    ],
    callout: { kind: 'warn', text: 'Write the pass rule down before you see a score, or you will bend it to fit.' },
    changes: [['+', 'held-out set and pass rule, written first']], metrics: chips('before training', 'one file', 'no moving goalposts'),
    scene: () => textCard('What is fixed before training', [
      'the held-out tickets',
      'their number',
      'the pass rule: lower end at the bar',
      'a search for leaks into training',
    ], 'fix it first'),
  },
  {
    short: 'Size', chapter: 'concept', title: 'A pass needs a big enough exam',
    body: [
      `<p>Say the fine-tuned model's true rate is ${pct(JOB.tuned, 0)} (we choose it; in real work you never know it). On ${fmtInt(JOB.held)} tickets the standard error is ${pct(s.seHeld, 2)}, so the lower end is ${pct(s.lowerHeld, 1)}, just under the bar (our arithmetic). A model that is truly ${pts(JOB.margin)} points above the bar can still fail the gate.</p>`,
      `<p>Our sizing rule: ${raw(EXPR.size)}. It sets the interval's half-width equal to the margin and gives ${fmtInt(s.sized)} tickets. But that only makes the average lower end land on the bar. We reran the whole eval ${fmtInt(EVAL.runs)} times with seeded draws. The score alone reached the bar in ${fmtInt(eHeld.point)} of ${fmtInt(EVAL.runs)} runs at ${fmtInt(eHeld.n)} tickets, but the lower end did in only ${fmtInt(eHeld.lower)}. At ${fmtInt(eSized.n)} tickets: ${fmtInt(eSized.lower)}. At ${fmtInt(eBig.n)} (${fmtInt(EVAL.widen)} times as many): ${fmtInt(eBig.lower)}.</p>`,
      `<p>Four times the tickets halves the standard error. That is the price of a gate that a good model passes nearly every time. If labelling is expensive, the choice is between a bigger exam and a weaker claim, and the card should say which one was made.</p>`,
    ],
    callout: { kind: 'warn', text: 'A score above the bar is not a pass; the lower end of the interval is.' },
    changes: [['~', `${fmtInt(eHeld.n)} tickets → ${fmtInt(eBig.n)}`]], metrics: chips('eval set', `${fmtInt(eBig.n)} tickets`, `${fmtInt(eBig.lower)} of ${fmtInt(EVAL.runs)} pass`),
    scene: () => barsCard(`Lower end clears the bar, of ${fmtInt(EVAL.runs)} runs`, [eHeld, eSized, eBig].map((e, i) => ({ label: `${fmtInt(e.n)} tickets`, v: e.lower, text: fmtInt(e.lower), color: [COL.changed, COL.mixed, COL.hit][i] })), 'size the exam'),
  },
  {
    short: 'Serve', chapter: 'concept', title: 'Gate four: serve the adapter',
    body: [
      `<p>vLLM ${VERSION} serves an adapter next to its base model: ${raw(CMD.serve)}. Its docs describe the flag this way: "${say('loraModules')}" and a request names the adapter like any model: "${say('modelParam')}" In JSON that is ${raw(CMD.call)}.</p>`,
      `<p>Two limits from the saved config file. The default maximum rank is set by "${say('maxRank')}" and ours is ${s.rank}, so the default fits; a larger rank needs ${raw(CMD.rank)}. And "${say('maxLoras')}" so by default one adapter is active per batch (our reading of the config).</p>`,
      `<p>The cost, on our floor model (lesson 5.12): a plain decode step floors at ${fmtMs(s.floor)} for Qwen3-8B on one H100. If the adapter's ${fmtMB(s.adapterBytes)} are read in every step at the datasheet's "${say('bandwidth')}", that adds ${fmtUs(s.extra)}, ${pct(s.extraShare, 2)} of the floor. Our reading: this counts bytes only; the extra kernels cost more than that and we did not measure them. The LoRA paper's claim of "${say('noLatency')}" we read as being about merging the product into the weights, which a server that keeps adapters separate does not do.</p>`,
    ],
    callout: { kind: 'tip', text: 'Score the replies that come back from the HTTP endpoint, not only the offline run.' },
    changes: [['+', `adapter named in each request`]], metrics: chips('vLLM server', `+${fmtUs(s.extra)} floor`, 'adapter by name'),
    scene: () => tableCard('One H100, base plus adapter', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['base weights', fmtGB(s.baseBytes)],
      ['adapter', fmtMB(s.adapterBytes)],
      ['floor per step', fmtMs(s.floor)],
      ['adapter read', fmtUs(s.extra)],
    ], 'one server, one adapter', 3),
  },
  {
    short: 'The card', chapter: 'concept', title: 'Gate five: write the model card',
    body: [
      `<p>Hugging Face's docs say why: "${say('cardRepro')}" and list what the card should describe: the model, "${say('cardUses')}", "${say('cardParams')}", "${say('cardData')}" and "${say('cardEval')}". (Lesson 10.5 covers packaging.)</p>`,
      `<p>For our adapter each item is a sentence or a number we already have: the base model and its version; the rank and training settings; the dataset version; the held-out score with its ${fmtInt(eBig.n)} tickets and its interval; and the line a reviewer needs most, which job it must not be used for. Ours is only sorting tickets into queues for the made-up company; it was never tested on other text.</p>`,
      `<p>Our reading: the card is also the handover to the person who will watch the model live. The next gate depends on the bar and the set sizes being written where they can find them.</p>`,
    ],
    callout: { kind: 'tip', text: 'Put the bar, the set size and the interval in the card, not in a chat message.' },
    changes: [['+', 'card with results, limits and data']], metrics: chips('adapter repo', 'one page', 'a handover'),
    scene: () => textCard('The model card says', [
      'base model and its version',
      'intended use and limits',
      'training settings and data',
      'results with set size and interval',
    ], 'write it down'),
  },
  {
    short: 'Watch', chapter: 'concept', title: 'Gate six: watch the live traffic',
    body: [
      `<p>After launch the tickets change: a new product, a new phrasing. The model's accuracy can fall without any error message. This is <b>drift</b>: the live inputs move away from what you tested. To see it you need labels, so a sample of live tickets goes to a person (lesson 10.12 covers monitoring in full).</p>`,
      `<p>Our toy: ${fmtInt(LIVE.perDay)} labelled tickets a day; accuracy is ${pct(LIVE.before, 0)} until ${day(LIVE.driftDay)}, when it drops to ${pct(LIVE.after, 0)}. The alarm rule is ${raw(EXPR.alarm)}, measured over the last ${fmtInt(LIVE.window)} days, so ${fmtInt(s.windowN)} tickets.</p>`,
      `<p>In the first seeded run the alarm fired on ${day(s.live.first)}. Over ${fmtInt(LIVE.runs)} drifted runs the first alarm came between ${day(s.live.earliest)} and ${day(s.live.latest)} (median ${day(s.live.median)}), and ${fmtInt(s.live.missed)} run never fired within ${fmtInt(LIVE.days)} days. Over ${fmtInt(LIVE.runs)} runs with no drift, ${fmtInt(s.live.falseAlarms)} false alarms. Our reading: a window this long avoids false alarms but waits several days after the drop; a shorter window would react sooner and cry wolf more.</p>`,
    ],
    callout: { kind: 'warn', text: 'An alarm needs labelled tickets and a window long enough to trust; expect it to lag.' },
    changes: [['+', 'alarm on the live interval']], metrics: chips('live traffic', `${fmtInt(LIVE.perDay)} labels a day`, `alarm ${day(s.live.median)}`),
    scene: () => barsCard('Day of the first alarm (toy)', [
      { label: 'drift starts', v: LIVE.driftDay, text: day(LIVE.driftDay), color: COL.own },
      { label: 'earliest', v: s.live.earliest, text: day(s.live.earliest), color: COL.hit },
      { label: 'median', v: s.live.median, text: day(s.live.median), color: COL.mixed },
      { label: 'latest', v: s.live.latest, text: day(s.live.latest), color: COL.changed },
    ], 'alarms lag drift'),
  },
  {
    short: 'Canary', chapter: 'concept', title: 'Gate seven: roll out as a canary',
    body: [
      `<p>The SRE Workbook defines it: "${say('canaryDef')}" The canary gets a small share of traffic and the rest, the control, stays on the old setup. In their example, going back is simple: "${say('rollback')}"</p>`,
      `<p>The question is how long the canary must run. Our toy: ${fmtInt(CANARY.labelledPerDay)} labelled tickets a day, ${pct(CANARY.share, 0)} of them to the canary, so ${fmtInt(s.can.nc)} a day there and ${fmtInt(s.can.nk)} on the control. We want to see a drop of ${pts(CANARY.drop)} percentage points. Miller's paper combines two scores' errors for a difference by squaring each, adding them and taking the root. Our arithmetic with that rule, taking the same rate p = ${pct(CANARY.p, 0)} for both groups: ${raw(EXPR.canary)}, which falls under the drop after ${s.can.days} days: ${fmtInt(s.can.canaryTickets)} canary tickets and ${fmtInt(s.can.controlTickets)} control tickets.</p>`,
      `<p>Our rule: if the interval for canary minus control lies wholly below zero, route back to the old model; if the whole interval lies above minus the drop (so a drop that big is ruled out), widen the share. Anything in between means keep waiting. Even at ${s.can.days} days, a smaller drop than that stays hidden in the noise.</p>`,
    ],
    callout: { kind: 'insight', text: 'The canary needs enough labelled tickets to show the smallest drop you care about.' },
    changes: [['+', `${pct(CANARY.share, 0)} canary for ${s.can.days} days`]], metrics: chips('router', `${s.can.days} days of labels`, `${fmtInt(s.can.canaryTickets)} canary tickets`),
    scene: () => tableCard('The canary plan (toy)', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['canary share', pct(CANARY.share, 0)],
      ['labelled a day', fmtInt(CANARY.labelledPerDay)],
      ['drop to detect', pct(CANARY.drop, 0)],
      ['days needed', String(s.can.days)],
    ], `${s.can.days} days`, 3),
  },
  {
    short: 'Ship record', chapter: 'result', title: 'The ship record, gate by gate',
    body: [
      `<p>One line per gate, each with the evidence it leaves: evidence, the prompted interval's top at ${pct(s.baseHi, 1)} against the ${pct(JOB.bar, 0)} bar; train, a ${fmtMB(s.adapterBytes)} adapter with its settings; exam, ${fmtInt(eBig.n)} tickets and a written rule; serve, the adapter named in the request and the replies scored; card, results with intervals; watch, a ${fmtInt(LIVE.window)}-day alarm; rollout, ${s.can.days} days at ${pct(CANARY.share, 0)}.</p>`,
      `<p>What we did not do: train, serve or measure anything. The scores, set sizes and traffic are invented, the reruns are seeded draws, and the floor is our model's lower bound. A real capstone replaces each invented number with a measured one and keeps the same checks.</p>`,
      `<p>Next track, beyond text: how an image becomes tokens (lesson 11.1).</p>`,
    ],
    callout: { kind: 'tip', text: 'Write the pass rule first, size the exam, score the endpoint, then watch and canary.' },
    changes: [['+', 'seven gates, each with evidence']], metrics: chips('all seven gates', 'a few files', 'a reviewable ship'),
    scene: () => tableCard('Evidence each gate leaves', [['gate', 14, 'start'], ['evidence', 406, 'end']], [
      ['evidence', `top ${pct(s.baseHi, 1)}`],
      ['train', fmtMB(s.adapterBytes)],
      ['exam', `${fmtInt(eBig.n)} tickets`],
      ['serve', 'endpoint scored'],
      ['watch', `${day(s.live.median)} median`],
      ['rollout', `${s.can.days} days`],
    ], 'seven gates, seven files', 2),
  },
];

export const lesson = {
  id: 't10-capstone-ship-fine', number: '10.14', track: 'Track 10: ML engineering in production', section: 'Lessons',
  title: 'Capstone: ship a fine-tuned model',
  summary: `Fine-tune, evaluate, serve and monitor one made-up ticket-sorting model end to end, with one number and one piece of evidence at each of seven gates.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '11.1 How an image becomes tokens', nextHref: '#/11.1/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Show fine-tuning is needed, with an error bar', step: 2 },
    { text: 'Size the exam so a good model can pass', step: 5 },
    { text: 'Serve the adapter and write the card', step: 6 },
    { text: 'Watch live traffic and roll out as a canary', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t10-capstone-ship-fine.py', import.meta.url), 'The adapter size for Qwen3-8B, the reruns of the exam at three sizes, the live drift alarm and the canary length. Change the bar, the true rate or the window and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t10-capstone-ship-fine/math.js'),
  },
};
