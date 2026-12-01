// Lesson 10.12: monitoring and rollout. Every fact comes from ./math.js; no number is typed here
// (tests/check-t10-monitoring-rollout.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, TRAFFIC, DRIFT, CANARY, EXPOSE, PEEK, RATED, ALPHA, POWER,
  VERSION, SOURCES, CHECKED, WORK, DEEPER, fmtInt, pct, f3, mins, times,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'what you watch'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you learn') });
const [bump, bad, thumbs] = s.sizes;

const steps = [
  {
    short: 'The risk', chapter: 'problem', title: 'A live model can break without anyone touching it',
    body: [
      `<p>Our running example is a support assistant: Qwen3-8B on one H100, served by vLLM ${VERSION}, getting ${TRAFFIC.rps} requests per second. Every number in this lesson is an input we chose or arithmetic on it, or something a source measured and we say whose. We ran nothing on a GPU.</p>`,
      `<p>Two kinds of change reach that endpoint. You make some: a new model, a new prompt, a new engine setting. The world makes the others: users start pasting whole documents, a new app release sends longer requests, a topic gets popular. Both can make answers worse, and neither shows up as a crash.</p>`,
      `<p>The question: how do you find out early, on few users, and how do you get back? We take it in order: what to watch, how to notice that inputs moved, how many requests a test needs, canaries, A/B tests, and the three ways to fix a problem.</p>`,
    ],
    callout: { kind: 'insight', text: 'The goal of a safe rollout is to make a mistake cost a small slice of traffic for a short time.' },
    changes: [['+', 'two sources of change: ours and the world\'s']], metrics: chips('a live endpoint', 'a slice of users', 'an early warning'),
    scene: () => textCard('Two ways a live model changes', [
      'we change it: model, prompt, settings',
      'the world changes it: inputs drift',
      'neither one crashes the server',
      'so we need numbers to watch',
    ], 'watch, then widen'),
  },
  {
    short: 'Signals', chapter: 'concept', title: 'What to watch: health first, quality too',
    body: [
      `<p>Google's SRE book gives a short list for any service people use: "${say('golden')}" On the vLLM side the names are ${raw(CMD.ttft)} (${'time to first token, the wait before the reply starts'}), ${raw(CMD.e2e)} (the whole request) and ${raw(CMD.kv)} (how full the KV cache is, lesson 5.49 reads all of them). The Prometheus docs say to ${raw(say('symptoms'))}: page on what users feel, not on every possible cause.</p>`,
      `<p>These tell you the server is healthy. They do not tell you the answers are good: a model can reply fast, with no errors, and be wrong more often than last week. So add a quality signal next to the golden ones (our reading). Three kinds exist. An explicit rating (a thumbs-down button). An implicit one (the user asks again or edits the reply). A score from a judge model on a sample of replies (lesson 10.3).</p>`,
      `<p>Prometheus can turn a latency histogram into a percentile on the dashboard. Its docs: "${say('histQ')}" For example ${raw(CMD.rate)} is the slow tail of first-token waits over the last few minutes.</p>`,
    ],
    callout: { kind: 'tip', text: 'Put one quality signal beside latency, traffic, errors and saturation on the same dashboard.' },
    changes: [['+', 'a quality signal beside the golden four']], metrics: chips('five signals', 'a dashboard', 'health and quality'),
    scene: () => tableCard('What the dashboard needs', [['signal', 14, 'start'], ['tells you', 406, 'end']], [
      ['latency', 'how long users wait'],
      ['traffic', 'how much is asked'],
      ['errors', 'what fails outright'],
      ['saturation', 'how full the server is'],
      ['quality', 'whether answers are good'],
    ], 'health is not quality', 4),
  },
  {
    short: 'Drift', chapter: 'concept', title: 'Noticing that the inputs moved',
    body: [
      `<p><b>Drift</b> means today's inputs no longer look like the ones you tested on. To check it, keep a <b>reference window</b> (a sample of recent normal traffic) and compare each new window with it. Rabanser and colleagues studied this on image datasets (MNIST, Fashion MNIST and SVHN, among others): "${say('flPipeline')}" Their best result: "${say('flDetect')}" and "${say('flUni')}"</p>`,
      `<p>We try the simplest case: one number per request, prompt length in tokens. The test is the Kolmogorov-Smirnov test: ${FORMULA.ks}. With ${fmtInt(DRIFT.n)} requests in each window and a ${pct(ALPHA)} level, an alarm fires when the gap is above ${EXPR.crit}. A ${pct(ALPHA)} level means: on two windows from the same traffic it should still fire in about one window of every twenty.</p>`,
      `<p>Our demo, seeded: normal prompts run from ${DRIFT.lo} to ${DRIFT.hi} tokens; after a pretend app release, a share of requests carry a pasted document of ${fmtInt(DRIFT.longMin)} tokens or more. Over ${DRIFT.trials} pairs of windows: with no change it fired ${s.d.none.flagged} times (${pct(s.noneRate, 1)}, near the ${pct(ALPHA)} it promises). With ${pct(DRIFT.shifts[1])} of requests long it fired ${s.d.big.flagged} times. With ${pct(DRIFT.shifts[2])} long it fired ${s.d.small.flagged} times.</p>`,
    ],
    callout: { kind: 'insight', text: 'Run the test on two windows you know are alike first: it shows how often it cries wolf.' },
    changes: [['+', 'reference window and two-sample test']], metrics: chips('prompt length', `${fmtInt(DRIFT.n)} per window`, `${s.d.none.flagged} false of ${DRIFT.trials}`),
    scene: () => barsCard(`Windows flagged, of ${DRIFT.trials} (our demo)`, [
      { label: 'no change', v: s.d.none.flagged, text: String(s.d.none.flagged), color: COL.hit },
      { label: `${pct(DRIFT.shifts[2])} long`, v: s.d.small.flagged, text: String(s.d.small.flagged), color: COL.mixed },
      { label: `${pct(DRIFT.shifts[1])} long`, v: s.d.big.flagged, text: String(s.d.big.flagged), color: COL.changed },
    ], 'a test has a floor'),
  },
  {
    short: 'Alarm, not verdict', chapter: 'concept', title: 'A drift alarm is a question',
    body: [
      `<p>The alarm says the inputs look different. It does not say the model got worse. A longer prompt may be handled as well as a short one, or not; only a quality number on the new traffic answers that.</p>`,
      `<p>The paper is careful about this. Of earlier work on shift it says: "${say('flImpossible')}" (you cannot correct for a shift without assuming something about it), so those papers assume one kind of shift or another. BBSD is black box shift detection: run a trained classifier on both windows and test its outputs. Their finding: "${say('flBbsd')}" That is a result on their test data (image datasets with made-up shifts); we have not measured it on a chat assistant, and nothing here does.</p>`,
      `<p>Our reading of what to do with an alarm: open a sample of the flagged requests and read them; compare the quality signal for the new traffic with the reference; then decide. The small shift in our demo (${pct(DRIFT.shifts[2])} long) slipped past the test most of the time. A test needs a gap big enough to see, so a quiet alarm does not mean nothing moved.</p>`,
    ],
    callout: { kind: 'warn', text: 'Do not retrain on an alarm alone: check that quality really fell on the new inputs.' },
    changes: [['~', 'alarm leads to a look, not to a retrain']], metrics: chips('inputs vs reference', 'a person reads', 'a reason to look'),
    scene: () => textCard('When the drift alarm fires', [
      'read a sample of the new requests',
      'compare quality on old and new traffic',
      'only then pick a fix',
      'no alarm does not mean no drift',
    ], 'look before you fix'),
  },
  {
    short: 'How many', chapter: 'concept', title: 'How many requests before a test can tell?',
    body: [
      `<p>Every check below, canary or A/B, compares two rates and has the same limit: with few requests, a real difference hides in noise. For two groups of equal size, ${FORMULA.size}, with the level (${pct(ALPHA)}) and the power (the chance, ${pct(POWER)}, of catching a real difference of that size) built into the two z values. This is textbook arithmetic, ours, not taken from the saved sources.</p>`,
      `<p>Our traffic is ${TRAFFIC.rps} requests per second, and a canary gets ${pct(CANARY.frac)} of it: ${s.perSec} per second. ${bump.label}: ${fmtInt(bump.n)} requests per group, ${mins(bump.mins)} of canary traffic. ${bad.label}: ${fmtInt(bad.n)}, ${mins(bad.mins)}. A small harm needs far more requests than a big one, because the gap sits in the square.</p>`,
      `<p>Ratings are slower still. If ${pct(RATED)} of replies get rated, ${thumbs.label} needs ${fmtInt(thumbs.n)} ratings per group, so ${fmtInt(thumbs.replies)} replies, which is ${mins(thumbs.mins)} at that canary speed. Slow signals belong in a longer A/B test, not in a canary.</p>`,
    ],
    callout: { kind: 'tip', text: `Rule of thumb: ${FORMULA.size}.` },
    changes: [['+', 'size the test before you start']], metrics: chips('two rates', `${fmtInt(bump.n)} small change`, `${fmtInt(bad.n)} big change`),
    scene: () => barsCard('Time on the canary slice (our arithmetic)', [
      { label: 'big errors', v: bad.mins, text: mins(bad.mins), color: COL.hit },
      { label: 'small errors', v: bump.mins, text: mins(bump.mins), color: COL.mixed },
      { label: 'thumbs-down', v: thumbs.mins, text: mins(thumbs.mins), color: COL.changed },
    ], 'small harm, long wait'),
  },
  {
    short: 'Canary', chapter: 'concept', title: 'Canary: a small slice for a short time',
    body: [
      `<p>The Site Reliability Workbook defines it: "${say('canaryDef')}" The slice with the change is the canary and the rest is the control: "${say('canaryNames')}" It adds: "${say('canaryAB')}"</p>`,
      `<p>The point is cost. The book's worked example: "${say('expose')}" That is ${EXPR.expo}, against ${pct(s.full)} if the bad build had gone to everyone, ${times(s.ratio)} as many failures (our arithmetic on their example). The book's reading: "${say('budget')}"</p>`,
      `<p>Two rules from the same chapter. Compare like with like: "${say('attributable')}" And widen in stages: "${say('gradual')}" A related trick is <b>shadow traffic</b> (our reading of the book's teeing): "${say('tee')}" The new build's replies are thrown away, so users cannot be hurt, but only speed, errors and cost are visible, not whether users liked the answers.</p>`,
    ],
    callout: { kind: 'insight', text: 'Harm is the share of traffic on the canary times the failure rate, so a small slice caps the damage.' },
    changes: [['+', 'canary and control compared at the same time']], metrics: chips('canary vs control', `${pct(EXPOSE.frac)} of traffic`, `${pct(s.exposure)} failing, not ${pct(s.full)}`),
    scene: () => barsCard('Share of requests that fail', [
      { label: `canary ${pct(EXPOSE.frac)}`, v: s.exposure, text: pct(s.exposure), color: COL.hit },
      { label: 'all traffic', v: s.full, text: pct(s.full), color: COL.changed },
    ], 'the slice caps the damage'),
  },
  {
    short: 'A canary run', chapter: 'concept', title: 'A canary on a bad build, minute by minute',
    body: [
      `<p>Our demo, seeded, our inputs: ${TRAFFIC.rps} requests per second, so ${s.c.perMin} canary requests and ${s.ctrlPerMin} control requests a minute. The old build fails ${pct(CANARY.base)} of requests. The new build is bad and fails ${pct(CANARY.bad)}. Each minute, once the canary has ${fmtInt(CANARY.minReq)} requests, we test the canary's failure rate against the control's (${FORMULA.z}) and roll back when z passes ${(CANARY.z).toFixed(2)}.</p>`,
      `<p>Over ${CANARY.trials} runs, the bad build was rolled back in ${s.c.bad.stopped}, in a median of ${s.c.bad.median} minutes. In the first run it stopped at minute ${s.c.bad.first.min} after ${s.badFirstReqs} canary requests, ${s.c.bad.first.badServed} of them failed. Our reading: it stops sooner than the sample-size figure (${fmtInt(bad.n)}) because that figure assumes two equal groups, and here the control group is large and we look every minute.</p>`,
      `<p>Looking every minute has a price. We ran ${CANARY.trials} runs with a good build, the same ${pct(CANARY.base)} as the old one: ${s.c.good.stopped} were rolled back by mistake. Google's book warns about false alarms when the definition of acceptable behaviour is too strict: "${say('falsePos')}" Our reading: every extra look gives chance another try at a false alarm. A false rollback costs a delay and a missed bad build costs users, so some false alarms are fine, but a tunable threshold and a second look before you roll back keep them from piling up.</p>`,
    ],
    callout: { kind: 'warn', text: 'Every extra look raises the false alarm rate; know how many looks your rule takes.' },
    changes: [['+', 'automatic rollback rule']], metrics: chips('canary failure rate', `${s.c.good.stopped} false of ${CANARY.trials}`, `median stop ${s.c.bad.median} min`),
    scene: () => tableCard(`${CANARY.trials} seeded canary runs`, [['build', 14, 'start'], ['rolled back', 406, 'end']], [
      [`bad (${pct(CANARY.bad)} errors)`, `${s.c.bad.stopped} runs`],
      [`good (${pct(CANARY.base)} errors)`, `${s.c.good.stopped} runs`],
      ['median stop (bad)', `minute ${s.c.bad.median}`],
    ], `${s.c.good.stopped} false rollbacks`, 1),
  },
  {
    short: 'A/B test', chapter: 'concept', title: 'A/B tests and the peeking trap',
    body: [
      `<p>A canary asks "is the new build broken?" quickly. An <b>A/B test</b> asks "which version is better?" and runs longer, on ratings or task success. The workbook calls a canary a kind of A/B test; the habits differ because a canary stops early on harm and an A/B test waits for a winner.</p>`,
      `<p>The trap is looking early. Johari and colleagues: "${say('avAssume')}" and "${say('avPeek')}"</p>`,
      `<p>Our demo of the trap, seeded: two identical versions, each with a ${pct(PEEK.p)} success rate, ${PEEK.per} requests per group added at each of ${PEEK.looks} looks, ${fmtInt(PEEK.experiments)} experiments, and a "winner" called when z passes ${(CANARY.z).toFixed(2)}. Looking once at the end gave a false winner in ${s.p.atEnd} experiments (${pct(s.peekEnd, 1)}, near the ${pct(ALPHA)} promised). Stopping at the first significant look gave one in ${s.p.atAny} (${pct(s.peekAny, 1)}).</p>`,
      `<p>Two fixes: decide the group size and the stopping time before the test (the sample-size step), or use a method designed for repeated looks, which is the subject of that paper.</p>`,
    ],
    callout: { kind: 'warn', text: 'A dashboard that updates live makes peeking easy: fix the stop time first.' },
    changes: [['~', 'one planned look, or a method for many']], metrics: chips('two identical versions', `${PEEK.looks} looks`, `${pct(s.peekAny, 0)} false winners`),
    scene: () => barsCard(`False winners in ${fmtInt(PEEK.experiments)} runs`, [
      { label: 'look once', v: s.p.atEnd, text: String(s.p.atEnd), color: COL.hit },
      { label: `look ${PEEK.looks} times`, v: s.p.atAny, text: String(s.p.atAny), color: COL.changed },
    ], 'looking early cheats'),
  },
  {
    short: 'The fix', chapter: 'concept', title: 'Roll back, patch or retrain',
    body: [
      `<p>When a check fails, or a bad behaviour shows up in the feedback, there are three ways to respond. This step is our reading; none of the saved sources compares them.</p>`,
      `<p><b>Roll back</b> means sending traffic to the old build again. It is the fastest because nothing is trained. The workbook's example is a blue-green setup, two full copies behind a router: "${say('rollbackEasy')}" It only works if the old build is still running or can start quickly. <b>Patch</b> means a small, targeted change: a prompt edit, a rule in front of the model, or a small fine-tune such as a LoRA adapter (lesson 8.7; serving many of them is lesson 5.46). <b>Retrain</b> means a new model from new data, slow and expensive, and the choice when the inputs moved a lot (lesson 8.6 covers how fine-tuning can damage old skills).</p>`,
      `<p>Whichever you choose is a new build, and a new build goes through the same canary. A patch for one behaviour can change others. Order of use, our reading: roll back first to stop the harm, patch to fix the narrow problem, retrain when the reference window itself is out of date.</p>`,
    ],
    callout: { kind: 'insight', text: 'Roll back to stop the harm, then fix; the fix is a new build and needs its own canary.' },
    changes: [['+', 'one rollout path for every fix']], metrics: chips('quality after the fix', 'old build kept warm', 'a way back'),
    scene: () => tableCard('Three responses (our reading)', [['response', 14, 'start'], ['what changes', 406, 'end']], [
      ['roll back', 'traffic goes to the old build'],
      ['patch', 'prompt, rule or small adapter'],
      ['retrain', 'a new model on new data'],
      ['all three', 'ship through a canary'],
    ], 'every fix is a new build', 3),
  },
  {
    short: 'The ladder', chapter: 'result', title: 'A safe rollout, in order',
    body: [
      `<p>Before: a reference window, a dashboard with the four golden signals and one quality signal, a test size worked out from your traffic (the sample-size step), and a rollback that someone has practised. Then: a short shadow run if you can afford the copy, a canary at a small share, a wider canary after it passes, then everyone, with the old build kept until the new one has run a full cycle of normal traffic.</p>`,
      `<p>What the numbers here do not cover: a real service's traffic is bursty and has daily cycles, so a canary that looks fine at one hour may not at another; real errors are not independent coin flips; and our demos use made-up rates. Use them to see the mechanics, then measure your own.</p>`,
      `<p>Next: what actually breaks in production serving and what real postmortems say to check first (lesson 10.12a). Prompt injection and data leaks come later (lesson 10.13).</p>`,
    ],
    callout: { kind: 'tip', text: 'Reference window, quality signal, sized test, staged canary, practised rollback.' },
    changes: [['+', 'five habits before a rollout']], metrics: chips('all stages', 'a slower release', 'small mistakes'),
    scene: () => textCard('A safe rollout, in order', [
      'reference window and dashboard',
      'size the test from your traffic',
      'shadow, then canary, then widen',
      'old build kept until the new one holds',
    ], 'small first, then wider'),
  },
];

export const lesson = {
  id: 't10-monitoring-rollout', number: '10.12', track: 'Track 10: ML engineering in production', section: 'Lessons',
  title: 'Monitoring and rollout',
  summary: 'How to notice that inputs drifted, how many requests a test needs, and how to ship a model, prompt or setting change through a canary and an A/B test with a way back.',
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '10.12a When serving goes wrong: incident types and postmortems', nextHref: '#/10.12a/1',
  metrics: [{ key: 'where', label: 'Watch' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Learn' }],
  legend: [],
  goals: [
    { text: 'What to watch beside latency and errors', step: 2 },
    { text: 'Spotting drift, and why an alarm is a question', step: 4 },
    { text: 'Sizing a canary or A/B test, and the peeking trap', step: 8 },
    { text: 'Roll back, patch or retrain', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t10-monitoring-rollout.py', import.meta.url), 'A drift test on prompt length, the requests a test needs, a canary on a bad and a good build, and the peeking trap. Change the shares, the rates or the number of looks and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t10-monitoring-rollout/math.js'),
  },
};
