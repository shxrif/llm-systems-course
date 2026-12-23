// Lesson 5.14: Who goes next? Every number comes from ./math.js; no number is typed here
// (tests/check-scheduling.mjs fails if one is).
import { WORK, DEEPER } from './math.js';
import { workBox, deeperBox } from '../../js/extras.js';
import { story, quiz, TOY, STREAM, FASTSERVE, LTR, VLLM, QUOTES, SOURCES, CHECKED, PRIORITY_DEFAULT, BOOST, MAXMIN, INVERSION, pct, serve, jain, rates, fcfsOrder, fmtInt } from './math.js';
import { pill, labelScaleNow } from '../../js/iso.js';
import { asCard } from '../../js/cards.js';
import { codeCell, quizBox, sourcesBox } from '../../js/extras.js';
import { t2, card } from '../paged-attention/lesson.js';

const s = story();
const L = s.lens, fc = s.fc, sj = s.sj;
const REQ = { A: 'var(--c-a)', B: 'var(--c-b)', C: 'var(--c-c)', D: 'var(--c-d)', E: 'var(--c-wait)', F: 'var(--c-weights)' };
const ids = Object.keys(L);
const longest = ids.reduce((a, b) => (L[a] >= L[b] ? a : b));
const f2 = (x) => x.toFixed(2);
const metric = (v, tone, sub) => ({ v, tone, sub });

// Seats over time (one token per step).
function gantt(run, { hero, title }) {
  const unit = 5.2, lx = 70, rowH = 30, end = Math.max(fc.rows.at(-1).end, ...sj.rows.map((r) => r.end));
  const W = lx + end * unit + 20, H = 64 + TOY.seats * rowH + 30;
  let inner = t2(14, 26, title, { size: 14, weight: 700 });
  for (let k = 0; k < TOY.seats; k++) inner += t2(14, 64 + k * rowH, `seat ${k + 1}`, { size: 14, cls: 'muted' });
  for (const r of run.rows) {
    const y = 46 + r.seat * rowH, x = lx + r.start * unit, w = (r.end - r.start) * unit;
    inner += `<rect class="bar" x="${x.toFixed(1)}" y="${y}" width="${w.toFixed(1)}" height="${rowH - 6}" rx="4" fill="${REQ[r.id]}"/>` + t2(x + w / 2, y + 17, r.id, { size: 14, weight: 700, anchor: 'middle', cls: 'num' });
  }
  inner += t2(14, H - 12, `averages: wait ${f2(run.avgWait)}, finish ${f2(run.avgDone)}`, { size: 14 });
  const k = labelScaleNow();
  return card(450 - (W * k) / 2, 285 - (H * k) / 2, W, H, inner) + pill(450, 285 - (H * k) / 2 - 36, hero, { hero: true });
}

function textCard(title, lines, hero, note) {
  const W = 420, H = 44 + lines.length * 26 + 8;
  let inner = t2(14, 26, title, { size: 14, weight: 700 });
  lines.forEach(([txt, bold, cls], i) => { inner += t2(14, 56 + i * 26, txt, { size: 14, weight: bold ? 700 : 400, cls: cls || '' }); });
  const k = labelScaleNow();
  let out = card(450 - (W * k) / 2, 280 - (H * k) / 2, W, H, inner) + pill(450, 280 - (H * k) / 2 - 36, hero, { hero: true });
  if (note) out += pill(450, 280 + (H * k) / 2 + 30, note, {});
  return asCard({ kind: 'text', title, lines, hero, note }, out);
}

const fairCard = () => textCard('Jain\'s fairness index of the rates', [
  [`first-come-first-served: ${f2(s.jainFc)}`], [`shortest-first: ${f2(s.jainSj)}`, true],
  [`rate = answer tokens ÷ steps until done`, false, 'muted'], [`${f2(jain([s.jainFc, s.jainFc]))} means everyone got the same rate`, false, 'muted'],
], `fairer by rate: ${f2(s.jainSj)} vs ${f2(s.jainFc)}`);

const starveCard = () => textCard('One seat, a stream of short requests', [
  [`a ${STREAM.long}-token request; ${STREAM.short}-token ones keep coming`, false, 'muted'],
  ['shortest-first:', true], [`the long one never starts in ${STREAM.horizon} steps`],
  [`with a boost after ${STREAM.limit} steps of waiting:`, true], [`it starts at step ${s.boosted.longStart}`],
], 'boost the ones that wait too long');

const enginesCard = () => textCard('Engines today', [
  [`vLLM ${VLLM.version}: first-come (default) or priority`, true], ['lower value goes first; ties by arrival', false],
  ['SGLang: e.g. longest cached prefix first', false], ['TensorRT-LLM: first-come or priority queue', false],
  ['Hugging Face: decodes first, or prefills first', false],
], 'first-come default, priority optional');

const paperCard = () => textCard('Measured by their authors', [
  ['FastServe (preemptive, multi-level queue)', true], [`up to ${FASTSERVE.avgTarget}× throughput vs vLLM (${FASTSERVE.model})`],
  ['Learning to rank (shortest-first by rank)', true], [`${LTR.latency}× lower latency; ${LTR.throughput}× throughput`],
], 'order pays, if you can rank lengths');

// ---------- steps -----------------------------------------------------------

const base = { wait: metric(f2(fc.avgWait), 'bad', 'average wait (steps)'), done: metric(f2(fc.avgDone), '', 'average finish') };
const better = { wait: metric(f2(sj.avgWait), 'good', `was ${f2(fc.avgWait)}`), done: metric(f2(sj.avgDone), 'good', `was ${f2(fc.avgDone)}`) };

const rateList = (rs, order) => order.map((id) => `${id} ${f2(rs[id])}`).join(', ');
const inversionCard = () => textCard('A high-priority request arrives', [
  [`every seat busy: ${INVERSION.busyLeft.join(' and ')} tokens left`], [`it waits ${s.vipWait} steps for a seat`, true],
  [`keep ${INVERSION.reservedSeats} of ${s.seatsWithReserve} seats free for it: no wait`], [`cost: that seat idles when none waits (${pct(s.idleShare)})`, false, 'muted'],
], `priority request waits ${s.vipWait} steps`);
const tiersCard = () => textCard('Tiers (an example)', [
  ['critical: on-call tools', true], ['high: paying chat users', false], ['normal: free chat users', false], ['low: batch jobs', false],
  ['a boost moves long waiters up a tier', false, 'muted'],
], 'lower tiers wait; a boost lifts them');

const steps = [
  {
    short: 'A queue', chapter: 'problem', title: 'When the server is full, a queue forms',
    body: [
      `<p>Lesson 5.13's server was full: every <b>seat</b> (a slot in the running batch) and almost every <b>block</b> (a chunk of KV-cache memory, lesson 5.8) in use. New requests wait. When a seat frees, the scheduler must pick <b>who goes next</b>.</p>`,
      `<p>Our toy: ${TOY.seats} seats and ${ids.length} requests waiting at the start, ${ids.join(', ')}, with answers of ${ids.map((i) => L[i]).join(', ')} tokens. Each step writes one token per seat. A request's <b>wait</b> is the step it starts.</p>`,
      `<p>vLLM serves in arrival order by default: first come, first served (FCFS).</p>`,
    ],
    callout: { kind: 'insight', text: `The PagedAttention paper: "${QUOTES.fcfsPaper}".` },
    changes: [['+', `${TOY.seats} seats, ${ids.length} waiting requests`]], metrics: base,
    scene: () => gantt(fc, { title: 'First-come-first-served', hero: `average wait ${f2(fc.avgWait)} steps` }),
  },
  {
    short: 'Convoy', chapter: 'problem', title: 'Long answers block short ones',
    body: [
      `<p>Under first-come, ${longest}'s ${fmtInt(L[longest])}-token answer holds a seat while short requests queue behind long ones. ${fc.rows.at(-1).id}, only ${L[fc.rows.at(-1).id]} tokens, waits until step ${fc.byId[fc.rows.at(-1).id].start}.</p>`,
      `<p>This is <b>head-of-line blocking</b>. Average wait: <b>${f2(fc.avgWait)} steps</b>; average finish: ${f2(fc.avgDone)}.</p>`,
      `<p>First-come is fair in one sense, everyone in order, and unfair in another: a short request can wait far longer than its own work.</p>`,
    ],
    callout: { kind: 'warn', text: `FastServe: "${QUOTES.hol}".` },
    changes: [['~', `average wait ${f2(fc.avgWait)} steps`]], metrics: base,
    scene: () => gantt(fc, { title: 'First-come-first-served', hero: `${fc.rows.at(-1).id} waits ${fc.byId[fc.rows.at(-1).id].start} steps` }),
  },
  {
    short: 'Shortest first', chapter: 'technique', title: 'Shortest first',
    body: [
      `<p>Serve the shortest answers first: ${s.sjOrder.join(', ')}. Short requests finish early and stop holding up the queue.</p>`,
      `<p>Average wait drops to <b>${f2(sj.avgWait)} steps</b> and average finish to ${f2(sj.avgDone)}. When all requests are waiting at once, shortest-first gives the lowest average.</p>`,
      `<p>The longest one pays: ${longest} now starts at step ${sj.byId[longest].start} and finishes at ${sj.byId[longest].end} instead of ${fc.byId[longest].end}.</p>`,
    ],
    callout: { kind: 'insight', text: `Learning to rank, on shortest job first (SJF) and shortest remaining time first (SRTF): they "${QUOTES.starve}".` },
    changes: [['~', `average wait ${f2(fc.avgWait)} → ${f2(sj.avgWait)}`]], metrics: better,
    scene: () => gantt(sj, { title: 'Shortest first', hero: `average wait ${f2(sj.avgWait)} steps` }),
  },
  {
    short: 'Unknown', chapter: 'problem', title: 'But nobody knows the length',
    body: [
      `<p>A server knows each prompt's length, but not how long the answer will be: the model decides when to stop, and sampling adds chance (lesson 5.5).</p>`,
      `<p>Exact lengths are not needed, though. Shortest-first only needs the order: which request will finish before which. A model can learn to rank requests by predicted length (the learning-to-rank paper).</p>`,
      `<p>FastServe avoids predicting answers: it uses the known prompt length to pick each new request's starting queue, moves requests that run long to lower-priority queues, and periodically promotes the ones left waiting.</p>`,
    ],
    callout: { kind: 'insight', text: `FastServe: the output length is unknown, so its scheduler "${QUOTES.fastJoin}". Learning to rank: "${QUOTES.ranks}" (SJF: shortest job first; SRTF: shortest remaining time first).` },
    changes: [['+', 'rank lengths instead of knowing them']], metrics: better,
    scene: () => gantt(sj, { title: 'Shortest first (if lengths were known)', hero: 'needs only the order' }),
  },
  {
    short: 'Starvation', chapter: 'problem', title: 'Starvation',
    body: [
      `<p>On a busy server, short requests keep arriving. Shortest-first keeps picking them, and a long request may never start: <b>starvation</b>.</p>`,
      `<p>Toy: one seat; a ${STREAM.long}-token request waits while a ${STREAM.short}-token request arrives every ${STREAM.short} steps. Those bring ${s.load} token per step, all the seat can write, so a short one is always waiting. In ${STREAM.horizon} steps the long one never starts.</p>`,
      `<p>To spot it, watch the longest wait, and the slow tail of long requests apart from short ones (p99, lesson 5.4). Lesson 5.15 shows how queues grow as load nears capacity.</p>`,
    ],
    callout: { kind: 'warn', text: `Learning to rank: shortest-first "${QUOTES.starve}".` },
    changes: [['+', `short requests: ${s.load} token per step`]], metrics: better, scene: starveCard,
  },
  {
    short: 'Boost', chapter: 'solution', title: 'Boost the ones that wait too long',
    body: [
      `<p>The fix: count how long each request has waited, and once it passes a limit, move it up. The OSTEP textbook calls this a priority boost. With a limit of ${STREAM.limit} steps, the long request starts at step ${s.boosted.longStart}.</p>`,
      `<p>A smoother version scores each request: −length + wait × f. A ${BOOST.long}-token request then ties a ${BOOST.short}-token one after ${fmtInt(s.gap)} ÷ f steps: ${s.ties.map((x) => `${fmtInt(x.wait)} with f = ${x.f}`).join(', ')}. Choose f as the length gap divided by the wait you will accept.</p>`,
      `<p>The learning-to-rank paper counts steps a request was skipped and promotes it at a threshold; FastServe promotes starved requests periodically.</p>`,
    ],
    callout: { kind: 'insight', text: `OSTEP, on multi-level feedback queues: "${QUOTES.boost}". FastServe: "${QUOTES.fastPromote}".` },
    changes: [['+', `boost after ${STREAM.limit} steps`], ['+', 'score: −length + wait × f']], metrics: better, scene: starveCard,
  },
  {
    short: 'Fairness', chapter: 'insight', title: 'Measuring fairness',
    body: [
      `<p>Jain's fairness index scores how evenly something is shared among n users, where x is each user's share: (sum of x)² ÷ (n × sum of x²). RFC 5166: "${QUOTES.jainRange}" "${QUOTES.kn}"</p>`,
      `<p>Take each request's rate: answer tokens ÷ the step it finished, counting from the start. First-come: ${rateList(s.ratesFc, fcfsOrder())}; index <b>${f2(s.jainFc)}</b>. Shortest-first: ${rateList(s.ratesSj, fcfsOrder())}; index <b>${f2(s.jainSj)}</b>. The index judges each rate relative to the request's own size, so it can call shortest-first fairer even though ${longest} waited longer.</p>`,
      `<p><b>Max-min fairness</b> instead raises the worst-off first: ${MAXMIN.demands.length} users asking for ${MAXMIN.demands.join(', ')} of ${MAXMIN.capacity} get ${s.maxmin.join(', ')}.</p>`,
    ],
    callout: { kind: 'insight', text: `RFC 5166: Jain's index is "${QUOTES.jain}". "${QUOTES.maxMin} priority to the smallest flows."` },
    changes: [['+', `Jain's index: ${f2(s.jainFc)} → ${f2(s.jainSj)}`], ['+', `max-min: ${s.maxmin.join(', ')}`]], metrics: better, scene: fairCard,
  },
  {
    short: 'Priorities', chapter: 'technique', title: 'Priority tiers in real engines',
    body: [
      `<p>Some requests matter more: a paying customer, an interactive chat over a batch job. vLLM ${VLLM.version} has a priority policy: each request carries a number, lower goes first, ties go by arrival, and when memory runs out the request with the largest number (latest on ties) is paused first (preemption, lesson 5.13).</p>`,
      `<p>The number is a <code>priority</code> field on vLLM's chat and completion requests (default ${PRIORITY_DEFAULT}); it only works when the server runs with the priority policy. A service might map tiers onto it, as in the example on the left.</p>`,
      `<p>Other engines differ: SGLang offers several policies, such as serving the request with the longest cached prefix first; TensorRT-LLM has a first-come or priority queue; Hugging Face serves decodes (writing answer tokens) first, or prefills (reading prompts) first.</p>`,
    ],
    callout: { kind: 'tip', text: `By the same logic as starvation, a strict priority order can leave low tiers waiting; OSTEP's fix is to "${QUOTES.boost}".` },
    changes: [['+', `vLLM ${VLLM.version}: first-come or priority`]], metrics: better, scene: tiersCard,
  },
  {
    short: 'Inversion', chapter: 'tradeoff', title: 'When priority arrives too late',
    body: [
      `<p>A high-priority request can still wait behind low-priority work: if every seat is busy, it waits until one frees. In the toy, with ${INVERSION.busyLeft.join(' and ')} tokens left in the seats, it waits <b>${s.vipWait} steps</b>. This is called <b>priority inversion</b>.</p>`,
      `<p>Two ways out: pause a low-priority request (lesson 5.13), or keep ${INVERSION.reservedSeats} of ${s.seatsWithReserve} seats free for high priority. The reserved seat costs capacity: it idles whenever no high-priority request waits, ${pct(s.idleShare)} of the seats here. These are design choices, not features of a named engine.</p>`,
      `<p>Priorities can also be gamed: users may claim a higher tier, split one job into many short requests, or word prompts to look short. Limits per user and per tier are the usual design answers; this lesson has no measurement of them.</p>`,
    ],
    callout: { kind: 'warn', text: `Every rule here has a failure mode: first-come blocks short requests, shortest-first starves long ones, priorities can invert or be gamed.` },
    changes: [['+', `priority request waits ${s.vipWait} steps`], ['+', `reserved seat: ${pct(s.idleShare)} idle`]], metrics: better, scene: inversionCard,
  },
  {
    short: 'Measured', chapter: 'case', title: 'Case: what smarter order buys',
    body: [
      `<p>FastServe preempts requests token by token across several priority queues. On ${FASTSERVE.model}, a ${FASTSERVE.paramsB}-billion-parameter model, its authors report up to <b>${FASTSERVE.avgTarget}×</b> the throughput of vLLM (requests served per second) under an average-latency limit, and ${FASTSERVE.tailTarget}× under a tail-latency limit (the slowest few percent of requests).</p>`,
      `<p>The learning-to-rank scheduler orders requests by predicted rank: <b>${LTR.latency}×</b> lower latency in chatbot serving and ${LTR.throughput}× higher throughput in synthetic data generation.</p>`,
      `<p>Both are the authors' own measurements, each on one setup; the gain on another model, GPU or load can differ.</p>`,
    ],
    callout: { kind: 'tip', text: `Lesson 5.15 measures how queues grow as load rises.` },
    changes: [['+', `FastServe up to ${FASTSERVE.avgTarget}×; learning to rank ${LTR.latency}×`]], metrics: better, scene: paperCard,
  },
  {
    short: 'Recap', chapter: 'recap', title: 'Recap',
    body: [`<ul class="takeaways">
      <li>A full server queues requests; the order decides who waits.</li>
      <li>First-come is simple and starvation-free, but long answers block short ones: average wait ${f2(fc.avgWait)} steps in the toy. Shortest-first cuts it to ${f2(sj.avgWait)}, needs only a ranking of lengths, and can starve long requests; a boost fixes that.</li>
      <li>Fairness can be measured (Jain's index, max-min), and priorities can invert or be gamed.</li>
      <li>Every policy has a failure mode: first-come blocks short requests, shortest-first starves long ones, priorities can invert or be gamed. A boost or a reserved seat covers the first gaps.</li>
    </ul>`],
    callout: { kind: 'next', text: `Next: 5.15 Why p99 explodes near full load.` },
    changes: [], metrics: better,
    scene: () => gantt(sj, { title: 'Shortest first', hero: 'order decides who waits' }),
  },
];

export const lesson = {
  id: 'scheduling', number: '5.14', track: 'Track 5: Inference engineering', section: 'C. Batching and scheduling',
  title: 'Who goes next?',
  summary: 'First-come, shortest-first, boosts and priority tiers: who waits, who starves, and how to measure fairness.',
  minutes: 10, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '5.15 Why p99 explodes near full load', nextHref: '#/5.15/1',
  metrics: [{ key: 'wait', label: 'Average wait' }, { key: 'done', label: 'Average finish' }],
  legend: ids.map((id) => ({ label: `request ${id}`, color: REQ[id] })),
  goals: [
    { text: 'Why first-come lets long answers block short ones', step: 2 },
    { text: 'How shortest-first lowers the average, and why lengths are unknown', step: 3 },
    { text: 'Starvation and the boost that fixes it', step: 5 },
    { text: 'Fairness measures, priority tiers and their failure modes', step: 7 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./kv_scheduling.py', import.meta.url), 'First-come vs shortest-first on the toy, Jain\'s index, and a starved request. Change the lengths and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/scheduling/math.js'),
  },
};
