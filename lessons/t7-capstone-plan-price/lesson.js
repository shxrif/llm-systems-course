// Lesson 7.16: capstone, plan and price a run. Every fact comes from ./math.js; no number is typed here
// (tests/check-t7-capstone-plan-price.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, PLAN, TOY, PCTL, WATCH, SOURCES, CHECKED, WORK, DEEPER, RATIO,
  PILOT, fmtInt, fmtCount, sci, pct, pc, f1, f3, times, gph, usd,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const chips = (a, b, c) => ({ a: metric(a, 'what it is'), b: metric(b, 'what it costs'), c: metric(c, 'what you get') });
const stop = (v) => (v === null ? 'no stop' : `${v}% in`);
const [healthy, loud, faint, silent] = s.watch;
const [lo, mid, hi] = s.ladder;

const steps = [
  {
    short: 'A pot', chapter: 'problem', title: 'You have a pot of money. What do you build?',
    body: [
      `<p>A team has ${usd(PLAN.dollars)}, ${PLAN.weeks} weeks and a cluster of H100 cards. The first question is always the same: what model, on how many tokens, on how many GPUs, for what price, and how sure are we?</p>`,
      `<p>This lesson joins Track 7 into one plan. The chain is <b>${FORMULA.chain}</b>. Each arrow uses a tool from an earlier lesson: price per hour (lesson 7.9), the split of the pot (lesson 7.10), the size rule (lesson 7.5) and the width of a forecast (lesson 7.3). We cannot run anything on a GPU here, so every number is our arithmetic on published inputs, and the pot, the price and the ranges are our assumptions.</p>`,
      `<p>The goal is a page you can hand to the person who signs off the money: numbers, bands, and the rules that say go or stop.</p>`,
    ],
    callout: { kind: 'insight', text: 'A plan is a chain of estimates. Put a band on each link, not only on the last one.' },
    changes: [['+', 'one plan from money to a model size']], metrics: chips('a pot and a deadline', 'one chain of sums', 'a plan with bands'),
    scene: () => textCard('The chain we will build', [
      'dollars to GPU-hours',
      'GPU-hours to FLOPs',
      'FLOPs to parameters and tokens',
      'loss, cost and time, with bands',
      'go and no-go rules',
    ], 'a plan, link by link'),
  },
  {
    short: 'Hours', chapter: 'concept', title: 'Money to GPU-hours, and the split',
    body: [
      `<p>A <b>GPU-hour</b> is one GPU running for one hour. ${FORMULA.hours}. Our pot: ${EXPR.hours}. The price is the placeholder of lesson 7.9, not a quote from any provider: use your own.</p>`,
      `<p>Not all of it trains the main model. The Hugging Face team's table for SmolLM3 puts ${pct(s.share)} of its GPU-hours in the main run and the rest in ablations (small test runs that change one thing), a reset and debugging; the authors advise: "${say('plan')}" We borrow that share as a starting point only (lesson 7.10). The main run gets ${gph(s.main)} (${usd(s.dollarsMain)}) and the side work ${gph(s.side)} (${usd(s.dollarsSide)}).</p>`,
    ],
    callout: { kind: 'tip', text: 'Write the split first. Everything after it is sized from the main run only.' },
    changes: [['+', `${gph(s.main)} for the main run`]], metrics: chips(usd(PLAN.dollars), gph(s.pot), `${pct(s.share, 0)} to the main run`),
    scene: () => barsCard('The pot, in GPU-hours', [
      { label: 'main run', v: s.main, text: fmtInt(s.main), color: COL.own },
      { label: 'side work', v: s.side, text: fmtInt(s.side), color: COL.mixed },
    ], gph(s.pot)),
  },
  {
    short: 'FLOPs', chapter: 'concept', title: 'GPU-hours to FLOPs',
    body: [
      `<p>A <b>FLOP</b> is one floating-point operation. ${FORMULA.flops}. The peak is the dense BF16 (a compact number format used for training) number of the H100 SXM. NVIDIA's page lists "${say('bf16Row')}" and marks it: "${say('star')}". Dense is half of the starred figure: ${EXPR.peak} (lesson 7.9 explains the trap).</p>`,
      `<p><b>MFU</b> is the share of that peak a real run uses. For Llama 3 405B, trained on thousands of H100 cards, Meta reports: "${say('l3Mfu')}". We take ${PLAN.mfu} as our middle value. The <b>useful share</b> is the part of the clock that goes to training and not to failures and restarts; the same report says: "${say('l3Eff')}". We take ${pct(PLAN.eff, 0)}. Both are borrowed from other runs on other models, so they are assumptions here until a pilot measures them.</p>`,
      `<p>Our arithmetic: ${EXPR.flops}. That is ${f1(s.perGpu / 1e12)} TFLOP/s per GPU while it runs (one TFLOP/s is a trillion operations per second).</p>`,
    ],
    callout: { kind: 'warn', text: 'MFU and useful share are the two numbers you cannot read from a datasheet. A pilot has to measure them.' },
    changes: [['+', `${sci(s.C)} FLOPs for the main run`]], metrics: chips(`${f1(s.perGpu / 1e12)} TFLOP/s each`, `MFU ${PLAN.mfu}`, `${sci(s.C)} FLOPs`),
    scene: () => tableCard('From hours to FLOPs (our arithmetic)', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['GPU-hours', fmtInt(s.main)],
      ['dense peak', `${f1(s.perGpu / 1e12 / PLAN.mfu)} TFLOP/s`],
      ['MFU', String(PLAN.mfu)],
      ['useful share', pct(PLAN.eff, 0)],
      ['FLOPs', sci(s.C)],
    ], `${sci(s.C)} FLOPs`, 4),
  },
  {
    short: 'Size', chapter: 'concept', title: 'FLOPs to parameters and tokens',
    body: [
      `<p>Training a transformer costs about six operations per parameter per token, so ${FORMULA.six} (lesson 7.5; N is the parameter count, D the token count). Hoffmann et al. conclude that "${say('equal')}". The rule of thumb is ${RATIO} tokens per parameter, which gives ${FORMULA.rule}.</p>`,
      `<p>Our arithmetic: about ${fmtCount(s.rule.n)} parameters on ${fmtCount(s.rule.d)} tokens. The loss law fitted in the same paper predicts a loss of ${f3(s.rule.loss)} there.</p>`,
      `<p>The fitted surface itself picks a different corner for this budget: ${fmtCount(s.fit.n)} parameters on ${fmtCount(s.fit.d)} tokens, ${f1(s.fit.ratio)} tokens per parameter, loss ${f3(s.fit.loss)}. The two answers differ by ${times(s.fitVsRule.sizeGap)} in size but only ${f3(Math.abs(s.fitVsRule.dLoss))} in loss. Our reading: the loss is flat near its minimum, so many sizes are nearly as good, and other things (who will serve the model, lesson 7.13) decide.</p>`,
    ],
    callout: { kind: 'insight', text: 'Near the optimum the loss barely moves. Choose the size for the reasons the loss cannot see.' },
    changes: [['+', `${fmtCount(s.rule.n)} parameters, ${fmtCount(s.rule.d)} tokens`]], metrics: chips(`${fmtCount(s.rule.n)} parameters`, `${fmtCount(s.rule.d)} tokens`, `loss ${f3(s.rule.loss)}`),
    scene: () => tableCard('Two ways to read the same budget', [['rule', 14, 'start'], ['params', 220, 'end'], ['loss', 406, 'end']], [
      [`${RATIO} per parameter`, fmtCount(s.rule.n), f3(s.rule.loss)],
      ['fitted surface', fmtCount(s.fit.n), f3(s.fit.loss)],
    ], 'a flat valley', 0),
  },
  {
    short: 'Loss band', chapter: 'concept', title: 'How wrong can the loss forecast be?',
    body: [
      `<p>A forecast is a number and a width. Lesson 7.3 built a toy study: six pilot runs, noise of ${f1(s.noisePct)}% of the loss (our assumption), pilots spanning a hundredfold range of size. A ${s.level}% band on the extrapolated loss came out about ${pc(s.bandPct)} wide, and a straight line fitted through a law that really has a floor missed by ${pc(s.shapePct)} in the same toy.</p>`,
      `<p>Applied to our plan (our reading, not a measurement): the forecast ${f3(s.rule.loss)} sits inside ${f3(s.band.lo)} to ${f3(s.band.hi)} at best. Hoffmann et al. say themselves: "${say('hoffUncertain')}". A replication found a much wider interval for the same fitted law: "${say('besWide')}".</p>`,
      `<p>Now compare. The fitted surface and the rule of ${RATIO} differ by ${f3(Math.abs(s.fitVsRule.dLoss))}, which is ${pct(s.fitVsRule.pctOfBand, 0)} of the band. A choice that moves the loss by that little cannot be judged by the forecast.</p>`,
    ],
    callout: { kind: 'warn', text: 'The band from a toy is a floor on the honest width, not a promise. Real pilots add shape and setup error.' },
    changes: [['+', `a ${pc(s.bandPct)} band on the loss`]], metrics: chips(`loss ${f3(s.rule.loss)}`, `${pc(s.bandPct)} band`, `${f3(s.band.lo)} to ${f3(s.band.hi)}`),
    scene: () => tableCard('The forecast and its band (our reading)', [['', 14, 'start'], ['loss', 406, 'end']], [
      ['low end', f3(s.band.lo)],
      ['forecast', f3(s.rule.loss)],
      ['high end', f3(s.band.hi)],
      ['fit vs rule', f3(Math.abs(s.fitVsRule.dLoss))],
    ], `${pc(s.bandPct)} wide`, 1),
  },
  {
    short: 'Cost band', chapter: 'concept', title: 'How wrong can the bill be?',
    body: [
      `<p>The FLOPs are fixed by the plan, but the hours they take depend on two unknowns. Our toy draws MFU between ${TOY.mfu[0]} and ${TOY.mfu[1]} and the useful share between ${pct(TOY.eff[0], 0)} and ${pct(TOY.eff[1], 0)}, evenly, ${fmtInt(TOY.draws)} times with seeded random numbers (the price is fixed by contract, so it is not drawn). The ranges are ours.</p>`,
      `<p>The main run's GPU-hours: ${PCTL.lo}th percentile ${fmtInt(s.toy.p10)}, median ${fmtInt(s.toy.median)}, ${PCTL.hi}th percentile ${fmtInt(s.toy.p90)}. The budget is ${fmtInt(s.main)}. The median already sits above the budget, and the ${PCTL.hi}th percentile is ${pct(s.over, 0)} over it (our arithmetic). A <b>percentile</b> is the value below which that share of the draws fall.</p>`,
      `<p>If you plan for the middle, about half the draws overspend. The usual cure is to plan for the high end: ${FORMULA.safe}. That cuts the FLOPs by ${pct(s.safe.cut, 0)}: the model shrinks to ${fmtCount(s.safe.n)} parameters and the forecast loss rises by ${f3(s.safe.dLoss)}, which is ${pct(s.safe.pctOfBand, 0)} of the band. A small price for a run that fits.</p>`,
    ],
    callout: { kind: 'tip', text: 'Spend the safety margin on model size, not on hope. It costs little loss.' },
    changes: [['~', `main run planned for the ${PCTL.hi}th percentile`], ['-', `${pct(s.safe.cut, 0)} fewer FLOPs`]], metrics: chips(`${PCTL.hi}th: ${fmtInt(s.toy.p90)} h`, `+${f3(s.safe.dLoss)} loss`, `${fmtCount(s.safe.n)} parameters`),
    scene: () => barsCard('Main-run GPU-hours (our toy)', [
      { label: `${PCTL.lo}th pct`, v: s.toy.p10, text: fmtInt(s.toy.p10), color: COL.hit },
      { label: 'median', v: s.toy.median, text: fmtInt(s.toy.median), color: COL.mixed },
      { label: `${PCTL.hi}th pct`, v: s.toy.p90, text: fmtInt(s.toy.p90), color: COL.changed },
      { label: 'budget', v: s.main, text: fmtInt(s.main), color: COL.own },
    ], 'plan for the high end'),
  },
  {
    short: 'Speed gate', chapter: 'concept', title: 'The first gate: measure MFU in a pilot',
    body: [
      `<p>MFU is the shakiest input, so measure it before the big run starts: run a short pilot on the real cluster and read the throughput. Then re-plan with what you measured. Our arithmetic for three values with the same pot and the rule of ${RATIO}:</p>`,
      `<p>At MFU ${lo.mfu} the model is ${fmtCount(lo.n)} parameters on ${fmtCount(lo.d)} tokens, loss ${f3(lo.loss)}, which is ${f3(lo.dLoss)} above the plan. At ${mid.mfu} it is ${fmtCount(mid.n)} on ${fmtCount(mid.d)}, loss ${f3(mid.loss)}. At ${hi.mfu} it is ${fmtCount(hi.n)} on ${fmtCount(hi.d)}, loss ${f3(hi.loss)}. Size scales with the square root of the FLOPs: ${times(lo.nRatio)} the plan at the low end, ${times(hi.nRatio)} at the high end.</p>`,
      `<p>Our reading: if the pilot lands inside the range, re-size and go. If it lands below the low end, stop and find out why (data loading, a slow link, one slow GPU; lesson 6.16) before spending the main budget. Our arithmetic: at MFU ${PLAN.mfu} a GPU does ${f1(s.perGpu / 1e12)} TFLOP/s, and at six operations per parameter per token that is about ${f1(s.sched.tokPerGpu / 1e3)} thousand tokens per second per GPU for this model size. A pilot that reads far below that is the sign to stop.</p>`,
    ],
    callout: { kind: 'tip', text: 'Gate one: measured MFU inside your range means re-size and go; below it means stop and diagnose.' },
    changes: [['+', 'a speed gate before launch']], metrics: chips(`MFU ${lo.mfu} to ${hi.mfu}`, `${times(lo.nRatio)} to ${times(hi.nRatio)} size`, `loss ${f3(hi.loss)} to ${f3(lo.loss)}`),
    scene: () => tableCard('If the pilot measures a different MFU', [['MFU', 14, 'start'], ['params', 200, 'end'], ['loss', 406, 'end']], s.ladder.map((r) => [String(r.mfu), fmtCount(r.n), f3(r.loss)]), 'size follows speed', 1),
  },
  {
    short: 'Time', chapter: 'concept', title: 'GPUs, weeks, and the reserve',
    body: [
      `<p>${FORMULA.gpus}. Our arithmetic: ${EXPR.gpus} GPUs for ${PLAN.weeks} weeks. GPUs come in nodes of ${PLAN.node}, so we book ${s.sched.gpus} (${s.sched.nodes} nodes), and the run ends in about ${f1(s.sched.weeks)} weeks.</p>`,
      `<p>Now the side work: ${gph(s.side)}. We expect ${PLAN.pilots} pilots of the playbook's baseline recipe, which cost ${f1(s.pilot.hours)} GPU-hours each (lesson 7.10; the playbook's setup is a ${PILOT.n / 1e9} billion parameter model on ${PILOT.d / 1e9} billion tokens at ${PILOT.tokPerSecGpu / 1e3} thousand tokens per second per GPU on H100 cards, and ours would differ), ${gph(s.pilot.total)} in all. That leaves ${gph(s.pilot.left)} as a reserve for restarts and debugging.</p>`,
      `<p>A restart after a fraction of the main run throws that fraction away. Our reading: the reserve pays for one restart at any point up to ${pct(s.pilot.restartAt)} of the run. Past that point a bug ends the project or you continue with a flaw. Write that point into the plan and agree it before launch.</p>`,
    ],
    callout: { kind: 'insight', text: 'The reserve sets the latest point at which you may restart. Choose it in advance.' },
    changes: [['+', `${s.sched.gpus} GPUs, ${f1(s.sched.weeks)} weeks`], ['+', `restart allowed up to ${pct(s.pilot.restartAt, 0)}`]], metrics: chips(`${s.sched.gpus} GPUs`, `${f1(s.sched.weeks)} weeks`, `restart to ${pct(s.pilot.restartAt, 0)}`),
    scene: () => tableCard('Time and reserve (our arithmetic)', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['GPUs booked', String(s.sched.gpus)],
      ['weeks', f1(s.sched.weeks)],
      ['pilots', gph(s.pilot.total)],
      ['reserve', gph(s.pilot.left)],
      ['restart limit', pct(s.pilot.restartAt, 0)],
    ], `${s.sched.gpus} GPUs`, 0),
  },
  {
    short: 'Stop rules', chapter: 'concept', title: 'Go and no-go rules during the run',
    body: [
      `<p>Lesson 7.10 tested two stop rules on a seeded toy, each needing ${WATCH.inARow} breaches in a row: stop if the loss runs more than ${pct(WATCH.lossBand, 0)} above the forecast, or if a score falls more than ${pct(WATCH.evalBand, 0)} behind a reference run. Our toy's results: the healthy run never stops (${stop(healthy.stopLoss)}); the loud bug stops the loss rule at ${stop(loud.stopLoss)}; the faint bug slips past both rules; the silent bug, which leaves the loss on the forecast, stops only the score rule at ${stop(silent.stopEval)}.</p>`,
      `<p>The playbook's authors found a real bug the same way: "${say('notLoss')}"</p>`,
      `<p>Note the width. Our forecast band is ${pc(s.bandPct)}, wider than the loss rule's ${pct(WATCH.lossBand, 0)} trigger. A rule tighter than the band will fire on forecast error, not on bugs. Our reading: set the loss rule against the pilots' measured curve, not against the plan alone, and keep the band for the sign-off page.</p>`,
    ],
    callout: { kind: 'warn', text: 'Know what each rule cannot see. A faint bug under the band stays invisible to every rule here.' },
    changes: [['+', 'a loss rule and a score rule']], metrics: chips('two stop rules', `${stop(loud.stopLoss)} loud bug`, `${stop(silent.stopEval)} silent bug`),
    scene: () => tableCard('Where each rule stops (lesson 7.10 toy)', [['bug', 14, 'start'], ['loss rule', 230, 'end'], ['score rule', 406, 'end']], s.watch.map((w) => [w.name, stop(w.stopLoss), stop(w.stopEval)]), 'two signals', 3),
  },
  {
    short: 'One page', chapter: 'result', title: 'The plan on one page',
    body: [
      `<p>Our example, from an assumed pot of ${usd(PLAN.dollars)}: ${gph(s.pot)}, of which ${gph(s.main)} go to the main run. Planned for the ${PCTL.hi}th percentile, it is ${fmtCount(s.safe.n)} parameters on ${fmtCount(s.safe.d)} tokens, forecast loss ${f3(s.safe.loss)} with a band of ${pc(s.bandPct)} at best, on ${s.sched.gpus} GPUs for about ${f1(s.sched.weeks)} weeks. The reserve is ${gph(s.pilot.left)}, which allows a restart up to ${pct(s.pilot.restartAt, 0)} of the run.</p>`,
      `<p>The go and no-go rules: before launch, a pilot must measure MFU inside the range and the loss measured in the pilots must land inside the forecast band. At each checkpoint, throughput, loss against the forecast and scores against a reference are checked. A restart is allowed only before the limit above. The thresholds are ours; the pilots decide the final ones.</p>`,
      `<p>What the page does not say: that the loss law holds at this scale, that the price will not move, or that the data exists (lesson 7.11 covers running out of data). A plan is a bet with written conditions. Next track: how a model becomes an assistant (lesson 8.1).</p>`,
    ],
    callout: { kind: 'tip', text: 'Hand over the page with the assumptions named: pot, price, MFU, useful share, and the split.' },
    changes: [['+', 'a signed-off plan with bands and rules']], metrics: chips(`${fmtCount(s.safe.n)} parameters`, usd(PLAN.dollars), `${pc(s.bandPct)} band at best`),
    scene: () => tableCard('The plan (our example)', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['pot', usd(PLAN.dollars)],
      ['model', fmtCount(s.safe.n)],
      ['tokens', fmtCount(s.safe.d)],
      ['GPUs, weeks', `${s.sched.gpus}, ${f1(s.sched.weeks)}`],
      ['loss forecast', f3(s.safe.loss)],
    ], 'ready to sign', 1),
  },
];

export const lesson = {
  id: 't7-capstone-plan-price', number: '7.16', track: 'Track 7: Scaling laws and research method', section: 'Lessons',
  title: 'Capstone: plan and price a run',
  summary: 'From a budget to parameters, tokens, GPUs, cost, an error band and go and no-go rules, as one worked plan that uses the whole track.',
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '8.1 Why a base model isn\'t an assistant', nextHref: '#/8.1/1',
  metrics: [{ key: 'a', label: 'What' }, { key: 'b', label: 'Costs' }, { key: 'c', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Turn a budget into GPU-hours and FLOPs', step: 3 },
    { text: 'Size a run and see what the forecast cannot tell apart', step: 5 },
    { text: 'Put a band on the bill and plan for the high end', step: 6 },
    { text: 'Write the gates and stop rules before launch', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t7-capstone-plan-price.py', import.meta.url), 'The whole chain: pot, FLOPs, sizes, the seeded cost spread, the MFU ladder, the reserve and the schedule. Change the pot, the price or the MFU and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t7-capstone-plan-price/math.js'),
  },
};
