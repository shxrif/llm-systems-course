// Lesson 5.15: Why p99 explodes near full load. Every number comes from ./math.js; no number is typed here
// (tests/check-queueing.mjs fails if one is).
import {
  story, quiz, mm1, pk, simulate, cs2Of, MU, LOADS, TAIL, SIM, TRACE, LONG, CURVE, SPREADS, BURST, LITTLE, ODD, CASE, ADD, FULL, TRY,
  FORMULA, QUOTES, SOURCES, CHECKED, VLLM, NOISE, fmtTime, fmtInt, pct, f2, times,
} from './math.js';
import { pill, labelScaleNow } from '../../js/iso.js';
import { asCard } from '../../js/cards.js';
import { WORK, DEEPER } from './math.js';
import { workBox, deeperBox } from '../../js/extras.js';
import { paint } from '../../js/player.js';
import { codeCell, quizBox, sourcesBox } from '../../js/extras.js';
import { t2, card } from '../paged-attention/lesson.js';

const s = story();
const { calm, busy, half, ninety, top, theory, sim } = s;
const metric = (v, tone, sub) => ({ v, tone, sub });
const WAIT = 'var(--c-wait)', SERVE = 'var(--c-a)';

// ---------- cards ----------------------------------------------------------------

function place(W, H, inner, hero, note) {
  const k = labelScaleNow();
  let out = card(450 - (W * k) / 2, 280 - (H * k) / 2, W, H, inner) + pill(450, 280 - (H * k) / 2 - 36, hero, { hero: true });
  if (note) out += pill(450, 280 + (H * k) / 2 + 30, note, {});
  return out;
}

function textCard(title, lines, hero, note) {
  const W = 420, H = 44 + lines.length * 26 + 8;
  let inner = t2(14, 26, title, { size: 14, weight: 700 });
  lines.forEach(([txt, bold, cls], i) => { inner += t2(14, 56 + i * 26, txt, { size: 14, weight: bold ? 700 : 400, cls: cls || '' }); });
  return asCard({ kind: 'text', title, lines, hero, note }, place(W, H, inner, hero, note));
}

function tableCard(title, cols, rows, hero, note) {
  const W = 420, H = 44 + (rows.length + 1) * 26 + 6;
  let inner = t2(14, 26, title, { size: 14, weight: 700 });
  cols.forEach(([label, x, anchor]) => { inner += t2(x, 56, label, { size: 14, weight: 700, anchor, cls: 'muted' }); });
  rows.forEach((r, i) => r.forEach((v, j) => { inner += t2(cols[j][1], 82 + i * 26, v, { size: 14, anchor: cols[j][2], weight: j === 0 ? 700 : 400 }); }));
  return asCard({ kind: 'table', title, cols, rows, hero, note }, place(W, H, inner, hero, note));
}

// Average time in the system against load (Khintchine-Pollaczek, so any service spread), with marked loads.
function curveCard({ cs2 = cs2Of('exponential'), marks = [], hero, title = 'Average time in the system vs load' }) {
  const W = 420, H = 214, x0 = 64, x1 = 400, y0 = 176, y1 = 48;
  const X = (r) => x0 + r * (x1 - x0), Y = (t) => y0 - (Math.min(t, CURVE.yMax) / CURVE.yMax) * (y0 - y1);
  const Wof = (r) => pk(r, cs2) + 1 / MU;
  const pts = [];
  for (let i = 0; i <= CURVE.points; i++) {
    const r = (i / CURVE.points) * CURVE.rhoMax, t = Wof(r);
    pts.push(`${X(r).toFixed(1)},${Y(t).toFixed(1)}`);
    if (t >= CURVE.yMax) break;
  }
  let inner = t2(14, 26, title, { size: 14, weight: 700 });
  inner += CURVE.yTicks.map((t) => `<line class="gridline" x1="${x0}" x2="${x1}" y1="${Y(t)}" y2="${Y(t)}"/>` + t2(x0 - 8, Y(t) + 5, `${t} s`, { size: 14, anchor: 'end', cls: 'muted' })).join('');
  inner += CURVE.xTicks.map((r) => t2(X(r), y0 + 24, pct(r), { size: 14, anchor: 'middle', cls: 'muted' })).join('');
  inner += `<polyline class="wire" style="stroke: ${WAIT}; stroke-width: 2.6" fill="none" points="${pts.join(' ')}"/>`;
  for (const m of marks) {
    const t = Wof(m), x = X(m), y = Y(t);
    inner += `<circle class="dot" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="5" fill="${SERVE}"/>` + t2(x - 9, y - 9, t >= CURVE.yMax ? `${fmtTime(t)} ↑` : fmtTime(t), { size: 14, anchor: 'end', weight: 700, cls: 'num' });
  }
  return place(W, H, inner, hero);
}

// The traced run at half load: arrival ticks and the count in the system over time.
function traceCard(hero) {
  const W = 420, H = 214, x0 = 96, x1 = 404, T = s.traceEnd, X = (t) => x0 + (t / T) * (x1 - x0);
  const yb = 186, yt = 96, Yc = (c) => yb - (c / s.traceMaxIn) * (yb - yt);
  let inner = t2(14, 26, `Simulated: the first ${TRACE.n} requests, ${pct(TRACE.rho)} load`, { size: 14, weight: 700 });
  inner += t2(14, 66, 'arrivals', { size: 14, cls: 'muted' });
  inner += s.trace.rows.map((r) => `<line class="leader" x1="${X(r.arrive).toFixed(1)}" x2="${X(r.arrive).toFixed(1)}" y1="48" y2="72"/>`).join('');
  const [t0, c0] = s.traceSteps[0];
  let d = `M${X(t0)} ${Yc(c0)}`, prev = c0;
  for (const [t, c] of s.traceSteps.slice(1)) { d += ` L${X(t).toFixed(1)} ${Yc(prev).toFixed(1)} L${X(t).toFixed(1)} ${Yc(c).toFixed(1)}`; prev = c; }
  inner += t2(14, 132, 'in system', { size: 14, cls: 'muted' });
  inner += `<line class="gridline" x1="${x0}" x2="${x1}" y1="${Yc(s.traceMaxIn)}" y2="${Yc(s.traceMaxIn)}"/><line class="gridline" x1="${x0}" x2="${x1}" y1="${yb}" y2="${yb}"/>`;
  inner += t2(x0 - 8, Yc(s.traceMaxIn) + 5, String(s.traceMaxIn), { size: 14, anchor: 'end', cls: 'muted' }) + t2(x0 - 8, yb + 5, String(0), { size: 14, anchor: 'end', cls: 'muted' });
  inner += `<path class="wire" style="stroke: ${WAIT}; stroke-width: 2.4" fill="none" d="${d}"/>`;
  inner += t2(x1, H - 6, `${f2(T)} s`, { size: 14, anchor: 'end', cls: 'muted' });
  return place(W, H, inner, hero);
}

// Little's law picture: each request a bar (waiting, then being served); the count over time above.
function littleCard(hero) {
  const W = 420, H = 214, x0 = 96, x1 = 404, T = s.traceEnd, X = (t) => x0 + (t / T) * (x1 - x0), rows = s.trace.rows;
  const yb = 86, yt = 40, Yc = (c) => yb - (c / s.traceMaxIn) * (yb - yt), barH = 5, gap = 6.6, by = 100;
  let inner = t2(14, 26, 'Same run, as bars', { size: 14, weight: 700 });
  inner += `<rect x="196" y="15" width="12" height="12" rx="2" fill="${WAIT}"/>` + t2(214, 26, 'waiting', { size: 14 });
  inner += `<rect x="290" y="15" width="12" height="12" rx="2" fill="${SERVE}"/>` + t2(308, 26, 'being served', { size: 14 });
  const [t0, c0] = s.traceSteps[0];
  let d = `M${X(t0)} ${Yc(c0)}`, prev = c0;
  for (const [t, c] of s.traceSteps.slice(1)) { d += ` L${X(t).toFixed(1)} ${Yc(prev).toFixed(1)} L${X(t).toFixed(1)} ${Yc(c).toFixed(1)}`; prev = c; }
  inner += t2(14, 70, 'count', { size: 14, cls: 'muted' }) + `<path class="wire" style="stroke-width: 2.2" fill="none" d="${d}"/>`;
  inner += t2(14, 158, 'requests', { size: 14, cls: 'muted' });
  rows.forEach((r, i) => {
    const y = by + i * gap;
    if (r.start > r.arrive) inner += `<rect x="${X(r.arrive).toFixed(1)}" y="${y.toFixed(1)}" width="${(X(r.start) - X(r.arrive)).toFixed(1)}" height="${barH}" fill="${WAIT}"/>`;
    inner += `<rect x="${X(r.start).toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(1, X(r.end) - X(r.start)).toFixed(1)}" height="${barH}" fill="${SERVE}"/>`;
  });
  return place(W, H, inner, hero);
}

function spreadCard(hero) {
  const W = 420, H = 200, x0 = 14, x1 = 330, most = Math.max(...s.spreads.map((x) => x.formula));
  let inner = t2(14, 26, `Average wait at ${pct(SIM.rho)} load, same mean time`, { size: 14, weight: 700 });
  s.spreads.forEach((x, i) => {
    const y = 56 + i * 48, w = ((x1 - x0) * x.formula) / most;
    inner += t2(14, y, `${x.label} (Cs² ${f2(x.cs2)})`, { size: 14 });
    inner += `<rect class="bar" x="${x0}" y="${y + 8}" width="${w.toFixed(1)}" height="16" rx="3" fill="${WAIT}"/>` + t2(x0 + w + 8, y + 22, fmtTime(x.formula), { size: 14, weight: 700 });
  });
  return place(W, H, inner, hero);
}

// ---------- steps -----------------------------------------------------------------

const at = (r, tone, note = '') => ({ load: metric(pct(r.rho), tone), avg: metric(fmtTime(r.W), tone, `average time in system${note}`), p99: metric(fmtTime(r.p99), tone, `p99 time in system${note}`) });
const loadsTable = () => tableCard(`M/M/1, ${MU} requests per second`, [['load', 14, 'start'], ['Wq', 150, 'end'], ['W', 240, 'end'], ['Lq', 320, 'end'], ['L', 400, 'end']],
  s.table.map((r) => [pct(r.rho), fmtTime(r.Wq), fmtTime(r.W), f2(r.Lq), f2(r.L)]), `at ${pct(top.rho)}: wait ${fmtTime(top.Wq)}`);
const tailTable = () => tableCard('Average and p99, time in the system', [['load', 14, 'start'], ['average', 170, 'end'], ['p99', 280, 'end'], ['p99 wait', 400, 'end']],
  s.table.map((r) => [pct(r.rho), fmtTime(r.W), fmtTime(r.p99), fmtTime(r.p99q)]), `p99 ≈ ${f2(s.tailOverAvg)}× the average`);
const runs = s.heads.map((h) => `T = ${h.T} s: ${f2(h.lam)} per second (${pct(h.load)} load)`);

const steps = [
  {
    short: 'The bend', chapter: 'problem', title: 'Fine at half load, slow near full load',
    body: [
      `<p>A server's dashboard shows it at half load, with requests finishing fast. Traffic grows to ${pct(busy.rho)} of what it can handle, and users start waiting seconds. Traffic grew ${f2(s.hookLoad)}×; the average time grew <b>${s.hookTimes.toFixed(0)}×</b>.</p>`,
      `<p>Our toy: one server that handles requests one at a time, ${MU} per second on average (${s.serviceMs} ms each). A request's <b>time in the system</b> is its time waiting in the queue plus its time being served. At half load a request spends <b>${fmtTime(calm.W)}</b> in the system on average; at ${pct(busy.rho)}, <b>${fmtTime(busy.W)}</b>, and the slowest one in ${TAIL} (the p99, lesson 5.4) takes ${fmtTime(busy.p99)} or more.</p>`,
      `<p>Latency doesn't rise in a straight line with load: it stays low, bends, then shoots up near full load. Below: why it happens, how to predict it, how to measure it.</p>`,
    ],
    callout: { kind: 'insight', text: `The vLLM paper saw a similar sharp rise on real LLM servers (its measure: each request's latency divided by its output length, averaged): "${QUOTES.explodes}".` },
    changes: [['+', `load ${pct(calm.rho)} → ${pct(busy.rho)}: time ×${s.hookTimes.toFixed(0)}`]], metrics: at(busy, 'bad'),
    scene: () => curveCard({ marks: [calm.rho, busy.rho], hero: `${fmtTime(calm.W)} → ${fmtTime(busy.W)}` }),
  },
  {
    short: 'Three numbers', chapter: 'concept', title: 'Arrival rate, service rate, load',
    body: [
      `<p>Three numbers describe a queue. <b>λ</b> (lambda), the arrival rate: requests per second coming in. <b>μ</b> (mu), the service rate: requests per second the server finishes while busy. <b>ρ</b> (rho), the load or utilisation, ${FORMULA.rho}: the share of time the server is busy.</p>`,
      `<p>The model assumes random arrivals: each request comes independently of the others, at a steady average rate (a Poisson process). It also assumes random service times that are <b>exponential</b>: most are short, a few are long, with an average <b>S</b> (${FORMULA.S} = ${s.serviceMs} ms). One server serves them in arrival order. Random arrivals, random service times, one server: the <b>M/M/1</b> queue.</p>`,
      `<p>Even at half load a queue forms, because random arrivals bunch up. In the simulated run in the picture, up to <b>${s.traceMaxIn}</b> requests are in the system at once, ${s.traceStreak} requests in a row had to wait, and the longest wait was ${fmtTime(s.traceMaxWait)}. That is one short run; over a long time the average at half load is ${f2(half.L)} request in the system (step three).</p>`,
    ],
    callout: { kind: 'tip', text: `Randomness is the cause: with evenly spaced arrivals and equal service times, no request would wait at any load below ${pct(FULL)}.` },
    changes: [['+', 'λ arrivals, μ service, ρ = λ ÷ μ']], metrics: at(half, ''),
    scene: () => traceCard(`up to ${s.traceMaxIn} in the system at half load`),
  },
  {
    short: 'Formulas', chapter: 'technique', title: 'What the M/M/1 model predicts',
    body: [
      `<p>For this model the averages have exact formulas (Zukerman's textbook): time in the system ${FORMULA.W}; wait in the queue ${FORMULA.Wq}; number in the system ${FORMULA.L}; number waiting ${FORMULA.Lq}. Keep the pairs apart: <b>W</b> and <b>L</b> include the request being served, <b>Wq</b> and <b>Lq</b> count only waiting.</p>`,
      `<p>Measured in service times S, the average wait is ${FORMULA.services}: ${s.table.map((r) => `${r.waitInServices.toFixed(0)} at ${pct(r.rho)}`).join(', ')}. As λ nears μ, the gap μ − λ shrinks toward zero, and the wait has no ceiling.</p>`,
      `<p>From ${pct(half.rho)} to ${pct(ninety.rho)} load the average wait grows ${s.growWait.toFixed(0)}×; from ${pct(ninety.rho)} to ${pct(top.rho)}, another ${s.grow99.toFixed(0)}×. The last few percent of load cost the most.</p>`,
    ],
    callout: { kind: 'insight', text: `You may hear "stay under ${pct(LOADS[1])}". At ${pct(LOADS[1])} load the average request already waits ${times(s.table[1].waitInServices)}. A later step sets the limit from a latency target instead.` },
    changes: [['+', `${FORMULA.W}`], ['+', `${FORMULA.Wq}`]], metrics: at(ninety, 'bad'), scene: loadsTable,
  },
  {
    short: 'The tail', chapter: 'insight', title: 'The p99 explodes the same way',
    body: [
      `<p>In this model the time in the system W is exponential (Zukerman): the chance that a request spends longer than t seconds is ${FORMULA.tailW}. Long times get rarer and rarer, but never impossible. This holds for requests served in arrival order.</p>`,
      `<p>The p99 is the time t that only one request in ${TAIL} exceeds, so ${FORMULA.solve}. Here e ≈ ${Math.E.toFixed(3)}, and the natural log, ln, undoes raising e to a power: ${FORMULA.lnStep}. So <b>${FORMULA.p99}</b>: ln(${TAIL}) ≈ <b>${f2(s.tailOverAvg)}</b> times the average, at every load.</p>`,
      `<p>So the p99 grows exactly like the average: ${s.table.map((r) => `${fmtTime(r.p99)} at ${pct(r.rho)}`).join(', ')}. Every percentile divides by μ − λ.</p>`,
      `<p>The wait in the queue alone has a different tail. A request finds the server busy with chance ρ, and only then waits: ${FORMULA.tailQ}, so ${FORMULA.p99q}. That gives ${fmtTime(half.p99q)} at half load and ${fmtTime(ninety.p99q)} at ${pct(ninety.rho)}. From ${pct(half.rho)} to ${pct(ninety.rho)} load the average wait grows ${s.growWait.toFixed(0)}× and the p99 wait ${f2(s.growP99q)}×. The p99 wait grows less, but it stays well above the average wait: ${fmtTime(ninety.p99q)} vs ${fmtTime(ninety.Wq)} at ${pct(ninety.rho)}.</p>`,
    ],
    callout: { kind: 'warn', text: `A common slip: p99 wait = ln(${TAIL}) × average wait. A request that finds the server idle doesn't wait at all, so the wait's tail is ${FORMULA.tailQ}. At half load the p99 wait is ${fmtTime(half.p99q)}, not ${fmtTime(s.wrongP99q)}.` },
    changes: [['+', `${FORMULA.p99}`]], metrics: at(ninety, 'bad'), scene: tailTable,
  },
  {
    short: 'Simulate', chapter: 'case', title: 'Check it with a simulation',
    body: [
      `<p>A simulation draws random gaps between arrivals and random service times, and serves requests in arrival order. Each request waits for whatever is left of the one before it: ${FORMULA.lindley} (Lindley's recursion). ${fmtInt(SIM.n)} requests at ${pct(SIM.rho)} load:</p>`,
      `<p>Average time in the system: simulated <b>${fmtTime(sim.avgW)}</b>, formula ${fmtTime(theory.W)}. p99: simulated <b>${fmtTime(sim.p99)}</b>, formula ${fmtTime(theory.p99)}, ${pct(s.simOff)} off in this run.</p>`,
      `<p>That is this one run. Across ${NOISE.runs} random runs of ${fmtInt(SIM.n)} requests, the average ranged ${f2(NOISE.avg[0])}–${f2(NOISE.avg[1])} s and the p99 ${f2(NOISE.p99[0])}–${f2(NOISE.p99[1])} s. Both wobble; the p99 far more. It rests on the slowest ${fmtInt(s.tailCount)} requests, and slow requests come in bunches: one long busy spell delays many in a row (step two's run had ${s.traceStreak} waiting in a row). Runs of ${fmtInt(LONG.n)} requests land within ${pct(LONG.within)} of the formula (checked for ${LONG.seeds.length} random runs).</p>`,
      `<p>One trap: a simulation that lets only one request arrive per time step, and finishes each in one step, never builds a queue. The model must allow bunched arrivals.</p>`,
    ],
    callout: { kind: 'tip', text: `Try it below: move the load and press Run again for a new random run. Near full load the simulated p99 jumps around while the average stays close.` },
    changes: [['+', `simulated p99 ${fmtTime(sim.p99)}`]],
    metrics: { load: metric(pct(SIM.rho), 'bad'), avg: metric(fmtTime(sim.avgW), '', `formula ${fmtTime(theory.W)}`), p99: metric(fmtTime(sim.p99), 'bad', `formula ${fmtTime(theory.p99)}`) },
    scene: () => textCard(`Simulated: ${fmtInt(SIM.n)} requests, ${pct(SIM.rho)} load`, [
      ['average time in system', true], [`simulated ${fmtTime(sim.avgW)}, formula ${fmtTime(theory.W)}`],
      ['p99 time in system', true], [`simulated ${fmtTime(sim.p99)}, formula ${fmtTime(theory.p99)}`],
      [`the tail needs far more requests`, false, 'muted'],
    ], `p99 ${pct(s.simOff)} off in this run`),
  },
  {
    short: "Little's law", chapter: 'insight', title: "Little's law: count = rate × time",
    body: [
      `<p>Little's law: "${QUOTES.little[0]}" (L) "${QUOTES.little[1]}" (λ) "${QUOTES.little[2]}" (W). In short, ${FORMULA.little}, for any stable system (${FORMULA.stable}, so the queue doesn't grow without end). It needs no detailed assumptions about arrival gaps or service times, and it "${QUOTES.discipline}" (first in first out, last in first out, random or by priority); only the long-run averages must exist.</p>`,
      `<p>Why it holds: draw each request as a bar as long as its time in the system, and the count over time above. The area under the count equals the total length of the bars. Divide both by the time span: the average count on one side, arrival rate × average time on the other.</p>`,
      `<p>Uses: ${LITTLE.rate} requests per second, each taking ${LITTLE.time} s, means <b>${s.littleA}</b> in the system on average. ${LITTLE.inSystem} in the system on average at ${LITTLE.rate2} per second means ${fmtTime(s.littleB)} per request. It works on the waiting room alone too: ${FORMULA.littleQ}. In the simulation: average count ${f2(sim.Lsampled)}; measured rate ${f2(sim.lamHat)} per second × average time ${fmtTime(sim.avgW)} = ${f2(sim.Llittle)}.</p>`,
    ],
    callout: { kind: 'warn', text: `L is an average, not a cap: a service averaging ${LITTLE.inSystem} in the system often holds more. And a dashboard showing ${ODD.rate} requests per second, ${ODD.latency} s average latency and ${ODD.inFlight} in flight can't be right: the law says ${s.oddExpected}.` },
    changes: [['+', FORMULA.little]], metrics: { load: metric(pct(SIM.rho), ''), avg: metric(f2(sim.Lsampled), 'good', `average count; rate × time ${f2(sim.Llittle)}`), p99: metric(fmtTime(sim.p99), '', 'p99 time in system, simulated') },
    scene: () => littleCard('area under the count = total bar length'),
  },
  {
    short: 'Spread', chapter: 'insight', title: 'Uneven requests wait longer',
    body: [
      `<p>Exponential service times are a modelling choice. With random (Poisson) arrivals, the Khintchine-Pollaczek formula gives the exact average wait for any service times: ${FORMULA.pk}. S is the average service time. Cs² compares how spread out the service times are with their average: the variance (the average squared distance from the average) ÷ S²: ${cs2Of('constant')} means all equal, ${cs2Of('exponential')} is the exponential case, bigger means a few very long ones.</p>`,
      `<p>At ${pct(SIM.rho)} load: ${s.spreads.map((x) => `${x.label}, ${fmtTime(x.formula)}`).join('; ')}. In the mix, ${pct(s.mixShare)} of requests take ${s.mixShortMs} ms and ${pct(s.mixLongShare)} take ${s.mixLongMs} ms, still ${s.serviceMs} ms on average. Answer lengths differ from request to request (lesson 5.14), so LLM service times are uneven.</p>`,
      `<p>Uneven arrivals add more. Kingman's law, an approximation for heavy load: ${FORMULA.kingman}. Ca² measures the arrival gaps the same way; random (Poisson) arrivals have ${FORMULA.ca2Poisson}. vLLM's load tester (next step) has a burstiness setting b with ${FORMULA.ca2}: lower b is burstier, higher b more even, b = ${BURST.poisson} is Poisson. With exponential service times, b = ${BURST.bursty} (${FORMULA.ca2Bursty}) gives about ${fmtTime(s.bursty)}, ×${f2(s.burstyFactor)} the ${fmtTime(s.spreads[1].formula)}; b = ${BURST.even} gives about ${fmtTime(s.even)}. Expect the same direction on an LLM engine, but check it with the load tester; the exact numbers will differ (step nine).</p>`,
    ],
    callout: { kind: 'insight', text: `Queues come from load and randomness together: at the same load, more even service times or more even arrivals mean shorter waits.` },
    changes: [['+', `uneven: ${fmtTime(s.spreads[2].formula)} vs equal: ${fmtTime(s.spreads[0].formula)}`]],
    metrics: { load: metric(pct(SIM.rho), ''), avg: metric(fmtTime(s.spreads[2].formula), 'bad', 'average wait, the mix'), p99: metric('—', '', 'no formula for the mix') },
    scene: () => spreadCard(`uneven: ${fmtTime(s.spreads[2].formula)}, equal: ${fmtTime(s.spreads[0].formula)}`),
  },
  {
    short: 'Load tests', chapter: 'technique', title: 'Measuring it on vLLM',
    body: [
      `<p>vLLM's load tester, <code>vllm bench serve</code>, sends requests on a clock: <code>--request-rate</code> sets requests per second. Its default is inf: "${QUOTES.rateInf}" A finite rate draws random (Poisson) arrival gaps by default; <code>--burstiness</code> b makes them burstier (b below ${BURST.poisson}) or more even (b above ${BURST.poisson}).</p>`,
      `<p>It reports the p99 by default for three clocks: time to first token (TTFT: from sending a request to its first streamed output), time per output token (TPOT: one average per request, ${FORMULA.tpot}) and inter-token latency (ITL: every gap between two streamed outputs). To see the bend, run it at several rates and plot the p99 against the rate.</p>`,
      `<p><code>--max-concurrency</code> N caps how many requests are out at once ("${QUOTES.backpressure}"). The tester still creates requests on schedule (all at time zero if the rate is inf); each then waits inside the tester until one of the N slots frees. That wait is <code>client_queue_time</code>; its percentiles are printed only if you add it to <code>--percentile-metrics</code>. The server sees at most N at a time, so with N at or below what it can run at once, its own queue stays short and the real queue sits in the tester. To see the server's own bend, use a finite <code>--request-rate</code> without a cap.</p>`,
      `<p>On the server, two gauges (numbers right now), <code>vllm:num_requests_waiting</code> and <code>vllm:num_requests_running</code>, count the queue and the batch. A histogram (counts of requests by how long they took), <code>vllm:request_queue_time_seconds</code>, records each request's time waiting.</p>`,
    ],
    callout: { kind: 'insight', text: `vLLM's tester notes that when --request-rate and --max-concurrency are set together, "${QUOTES.maxConc}".` },
    changes: [['+', 'vllm bench serve at several rates']], metrics: at(ninety, '', ', toy M/M/1'),
    scene: () => textCard(`vLLM ${VLLM.version}: measuring the queue`, [
      ['vllm bench serve', true], ['--request-rate: requests per second', false], ['--burstiness: burstier or more even gaps', false],
      ['--max-concurrency: cap requests in flight', false], ['server: waiting and running gauges', true], ['and a queue-time histogram', false],
    ], 'measure p99 at several rates'),
  },
  {
    short: 'Batching', chapter: 'tradeoff', title: 'A batching server is not one queue',
    body: [
      `<p>The M/M/1 server does one request at a time. An LLM engine runs a batch: many requests share each step (lessons 5.3 and 5.11), a step takes longer as the batch grows (lesson 5.3), and memory caps the batch (lessons 5.7 and 5.13). Its service rate isn't one fixed number.</p>`,
      `<p>The vLLM paper's curves rise sharply too, and it says what happens past capacity: "${QUOTES.why}". The M/M/1 formulas describe the approach to that limit. The paper measured an average latency, not a p99, so its curves are not the M/M/1 curve. Use the formulas for intuition and a load test for your server's numbers.</p>`,
      `<p>Queueing isn't the only cause of a slow tail: a long prompt can hold up others' tokens (lesson 5.12), and a paused request recomputes its cache (lesson 5.13). Near full load these add to the queue wait.</p>`,
    ],
    callout: { kind: 'warn', text: `Rare big delays and the queue both land in the p99. Measure the tail on your own server and traffic; don't read it off a formula.` },
    changes: [['~', 'formulas give the shape, tests give the numbers']], metrics: at(ninety, '', ', toy M/M/1'),
    scene: () => textCard('M/M/1 vs an LLM engine', [
      ['M/M/1: one request at a time', true], ['engine: a batch per step (lessons 5.3, 5.11)', false], ['memory caps the batch (lessons 5.7, 5.13)', false],
      ['a sharp rise near capacity', true], ['measured in the vLLM paper', false, 'muted'],
    ], 'same shape, different numbers'),
  },
  {
    short: 'Headroom', chapter: 'solution', title: 'How much load a p99 target allows',
    body: [
      `<p>Turn the p99 formula around. To keep the p99 time in the system under a target T: <b>${FORMULA.headroom}</b>. For the toy server, ${runs.join('; ')}.</p>`,
      `<p>A target under ${fmtTime(s.floor)} is out of reach at any load: that is the p99 of the service time alone. "Stay under ${pct(LOADS[1])}" is a rule of thumb that fits one target; work out your own from your target and your measured tail. For a real engine there is no single μ: run the load test at rising rates (step eight) and find where the measured p99 crosses your target. The formula shows why the margin must be large; the test shows where your limit is.</p>`,
      `<p>The bend also works in reverse. At ${fmtInt(ADD.lam)} requests per second, a server ${pct(s.addMore)} faster (load ${pct(s.addFrom.rho)} → ${pct(s.addTo.rho)}) cuts the average time ${fmtTime(s.addFrom.W)} → ${fmtTime(s.addTo.W)} and the p99 ${fmtTime(s.addFrom.p99)} → ${fmtTime(s.addTo.p99)}: <b>${(s.addFrom.W / s.addTo.W).toFixed(0)}× faster</b> for ${pct(s.addMore)} more capacity.</p>`,
    ],
    callout: { kind: 'tip', text: `Real services add capacity with more servers behind a router (lesson 5.43) and autoscaling (lesson 5.45); lesson 5.51 plans for peaks.` },
    changes: [['+', FORMULA.headroom]],
    metrics: { load: metric(pct(s.addTo.rho), 'good', `was ${pct(s.addFrom.rho)}, server ${pct(s.addMore)} faster`), avg: metric(fmtTime(s.addTo.W), 'good', `was ${fmtTime(s.addFrom.W)}`), p99: metric(fmtTime(s.addTo.p99), 'good', `was ${fmtTime(s.addFrom.p99)}`) },
    scene: () => textCard('Headroom for a p99 target', [
      [FORMULA.headroom, true], ...runs.map((x) => [x]), [`below ${fmtTime(s.floor)}: impossible`, false, 'muted'],
      [`${pct(s.addMore)} more capacity: p99 ${fmtTime(s.addFrom.p99)} → ${fmtTime(s.addTo.p99)}`, true],
    ], `${pct(s.addMore)} more capacity, ${(s.addFrom.W / s.addTo.W).toFixed(0)}× faster`),
  },
  {
    short: 'Dashboard', chapter: 'case', title: 'Case: reading a queue off the dashboard',
    body: [
      `<p>A vLLM server takes ${CASE.rate} requests per second. <code>vllm:num_requests_waiting</code> averages ${CASE.waiting}, and <code>vllm:num_requests_running</code> stays at its maximum. Time to first token has grown to seconds, for the median request and the p99 alike.</p>`,
      `<p>Little's law on the waiting room: average wait = waiting count ÷ arrival rate = ${CASE.waiting} ÷ ${CASE.rate} = <b>${fmtTime(s.caseWait)}</b> before any work starts. The time goes to the queue, before any prefill or decode.</p>`,
      `<p>Fixes: add capacity, or send this server less traffic (another server, lesson 5.43). Turning extra requests away (an error, or "try later") keeps the wait short for the rest. A cap in front of the server, in a client or gateway, adds no capacity: callers wait there instead of in the engine's queue, so users still wait, unless requests are also turned away (step eight shows the same in the tester). Lesson 5.49 reads the rest of the dashboard.</p>`,
    ],
    callout: { kind: 'insight', text: `vllm:request_queue_time_seconds is a "${QUOTES.queueHist}" From it you can read the wait's tail directly, p99 included.` },
    changes: [['+', `queue wait ${fmtTime(s.caseWait)} by Little's law`]],
    metrics: { load: metric('full', 'bad', 'running at its maximum'), avg: metric(fmtTime(s.caseWait), 'bad', 'average queue wait'), p99: metric('—', '', 'read it from the histogram') },
    scene: () => textCard('A queue on the dashboard', [
      [`arrivals: ${CASE.rate} per second`], [`waiting: ${CASE.waiting} on average`], ['running: at its maximum'],
      [`queue wait = ${CASE.waiting} ÷ ${CASE.rate} = ${fmtTime(s.caseWait)}`, true], ['fix: capacity or less traffic', false, 'muted'],
    ], `${fmtTime(s.caseWait)} in the queue`),
  },
  {
    short: 'Recap', chapter: 'recap', title: 'Recap',
    body: [`<ul class="takeaways">
      <li>With random arrivals, the queue grows like ${FORMULA.services}: ${s.table.map((r) => `${times(r.waitInServices)} at ${pct(r.rho)}`).join(', ')}.</li>
      <li>The p99 grows the same way; in the M/M/1 model it is ${f2(s.tailOverAvg)}× the average time in the system.</li>
      <li>Little's law, ${FORMULA.little}, holds for averages in any stable system; use it to turn queue counts into waits.</li>
      <li>Uneven requests and bursty arrivals wait longer at the same load.</li>
      <li>Set the load limit from a p99 target (${FORMULA.headroom}), and measure the real curve with a load test.</li>
    </ul>`],
    callout: { kind: 'next', text: `Next: 5.16 Workload shape.` },
    changes: [], metrics: at(busy, 'bad'),
    scene: () => curveCard({ marks: [calm.rho, ninety.rho, busy.rho], hero: 'the bend near full load' }),
  },
];

// ---------- extras: calculator, code, quiz, sources -------------------------

function tryIt(el) {
  el.innerHTML = `
    <h2>Try it: load the queue</h2>
    <p class="lead">One server, ${MU} requests per second on average. Each change simulates ${fmtInt(SIM.n)} requests and compares them with the formulas.</p>
    <div class="calc">
      <div>
        <label for="q-load">Load: <span class="val" id="q-load-v"></span></label>
        <input type="range" id="q-load" min="${TRY.min}" max="${TRY.max}" step="${TRY.step}" value="${SIM.rho}" />
        <label for="q-spread">Service times</label>
        <select id="q-spread">${Object.entries(SPREADS).map(([k, x]) => `<option value="${k}"${k === 'exponential' ? ' selected' : ''}>${x.label}</option>`).join('')}</select>
        <div class="code-bar"><button class="chip-btn" id="q-again">Run again</button></div>
        <div class="out" id="q-out" aria-live="polite"></div>
        <div class="note" id="q-note" aria-live="polite"></div>
      </div>
      <div><svg viewBox="0 0 900 560" id="q-svg" class="stage" role="img" aria-label="Average time in the system against load"></svg></div>
    </div>`;
  const $ = (id) => el.querySelector('#' + id);
  let seed = SIM.seed;
  const update = () => {
    const rho = +(+$('q-load').value).toFixed(2), spread = $('q-spread').value, cs2 = cs2Of(spread);
    $('q-load-v').textContent = pct(rho);
    const r = simulate({ rho, spread, seed, little: true }), Wq = pk(rho, cs2);
    const rows = [
      ['Average wait, formula', fmtTime(Wq)], ['Average wait, simulated', fmtTime(r.avgWq)],
      ['p99 time in system, simulated', fmtTime(r.p99)], ['p99, M/M/1 formula', spread === 'exponential' ? fmtTime(mm1(rho).p99) : '—'],
      ['Average count', f2(r.Lsampled)], ['Rate × average time', f2(r.Llittle)],
    ];
    $('q-out').innerHTML = rows.map(([k, v]) => `<div class="metric set"><div class="k">${k}</div><div class="v">${v}</div></div>`).join('');
    $('q-note').textContent = `Random run number ${seed}. The p99 formula holds only for exponential times; Little's law holds for all three.` +
      (rho >= LOADS[3] ? ` Near full load, ${fmtInt(SIM.n)} requests are too few even for the average: press Run again and watch it swing.` : '');
    paint($('q-svg'), () => curveCard({ cs2, marks: [rho], hero: `${pct(rho)} load: ${fmtTime(Wq + 1 / MU)} on average` }));
  };
  el.addEventListener('input', update);
  $('q-again').onclick = () => { seed += 1; update(); };
  let timer;
  window.addEventListener('resize', () => { clearTimeout(timer); timer = setTimeout(update, 200); });
  update();
}

export const lesson = {
  id: 'queueing', number: '5.15', track: 'Track 5: Inference engineering', section: 'C. Batching and scheduling',
  title: 'Why p99 explodes near full load',
  summary: 'Arrival rate, service rate and load; why waits and the p99 shoot up near capacity; Little\'s law; and how to set a load limit from a p99 target.',
  minutes: 12, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '5.16 Workload shape', nextHref: '#/5.16/1',
  metrics: [{ key: 'load', label: 'Load' }, { key: 'avg', label: 'Average' }, { key: 'p99', label: 'p99' }],
  legend: [],
  goals: [
    { text: 'Why latency bends up near full load', step: 1 },
    { text: 'The M/M/1 formulas for the average and the p99', step: 3 },
    { text: "Little's law and how to use it on a dashboard", step: 6 },
    { text: 'How variability, load tests and p99 targets fit in', step: 7 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    tryit: tryIt,
    code: (el) => codeCell(el, new URL('./kv_queueing.py', import.meta.url), 'The M/M/1 table, a seeded simulation checked against it, and Little\'s law. Change SEED or the load and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/queueing/math.js'),
  },
};
