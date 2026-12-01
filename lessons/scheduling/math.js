// Lesson 5.14, "Who goes next?": the single source of truth for every number in the lesson.
// Facts: review/514-facts.md (sources in sources/scheduling/). tests/check-scheduling.mjs checks every one.
import { story as preemptStory, VLLM, fmtInt, fmtTokens, CHECKED, SOURCES as S13 } from '../preemption/math.js';

export { VLLM, fmtInt, fmtTokens, CHECKED };

// Measured gains reported by the papers (their own setups).
export const FASTSERVE = { avgTarget: '31.4', tailTarget: '17.9', model: 'OPT-175B', paramsB: 175, gpus: 16 };
export const LTR = { latency: '2.8', throughput: '6.5' };
// vLLM 0.34's chat and completion requests: `priority: int` with default 0.
export const PRIORITY_DEFAULT = 0;

export const QUOTES = {
  fcfsPaper: 'we adopt the first-come-first-serve (FCFS) scheduling policy for all requests, ensuring fairness and preventing starvation',
  hol: 'a long job may block the incoming ones, known as head-of-line blocking',
  semiAgnostic: 'while the output length is not known a priori',
  ranks: 'just knowing the relative ordering between request lengths is sufficient for SJF/SRTF scheduling',
  starve: 'which provably yield the lowest average latency, but may suffer from starvation problems',
  boost: 'periodically boost the priority of all the jobs',
  jain: '(( sum_i x_i )^2) / (n * sum_i ( (x_i)^2 ))',
  jainRange: 'This fairness index ranges from 0 to 1, and it is maximum when all users receive the same allocation.',
  maxMin: 'Thus, the max-min fairness gives absolute',
  fastJoin: 'leverages the input length information to assign an appropriate initial queue for each arrival job to join',
  fastPromote: 'the scheduler periodically examines the starved jobs',
  kn: 'This index is k/n when k users equally share the resource, and the other n-k users receive zero allocation.',
};

export const SOURCES = {
  pagedPaper: S13.pagedPaper,
  fastserve: { label: `Wu et al., FastServe (arXiv 2305.05920): head-of-line blocking, skip-join multi-level feedback queue; up to ${FASTSERVE.avgTarget}x and ${FASTSERVE.tailTarget}x throughput vs vLLM (${FASTSERVE.model})`, url: 'https://arxiv.org/abs/2305.05920' },
  ltr: { label: `Fu et al., Efficient LLM Scheduling by Learning to Rank (arXiv 2408.15792): rank lengths instead of predicting them; ${LTR.latency}x lower latency (chatbot), ${LTR.throughput}x throughput (synthetic data)`, url: 'https://arxiv.org/abs/2408.15792' },
  ostep: { label: 'Arpaci-Dusseau, Operating Systems: Three Easy Pieces, chapters "Scheduling: Introduction" and "Multi-level Feedback Queue": SJF, convoy effect, starvation, priority boost', url: 'https://pages.cs.wisc.edu/~remzi/OSTEP/cpu-sched.pdf' },
  rfc5166: { label: 'IETF RFC 5166, Metrics for the Evaluation of Congestion Control Mechanisms: Jain\'s fairness index, max-min fairness', url: 'https://www.rfc-editor.org/rfc/rfc5166' },
  jain: { label: 'Jain, Chiu, Hawe, A Quantitative Measure of Fairness and Discrimination (DEC TR-301, 1984; arXiv cs/9809099)', url: 'https://arxiv.org/abs/cs/9809099' },
  vllmSched: S13.vllmSched,
};

// ---- the toy: two seats, six requests waiting at step 0 (answer lengths in tokens) --------
export const TOY = { seats: 2, answers: { A: 40, B: 8, C: 30, D: 6, E: 10, F: 4 } };

// Serve requests in the given order: each takes the first seat that frees (one token per step).
export function serve(order, lens = TOY.answers, seats = TOY.seats) {
  const free = Array(seats).fill(0), rows = [];
  for (const id of order) {
    const k = free.indexOf(Math.min(...free));
    rows.push({ id, seat: k, start: free[k], end: free[k] + lens[id] });
    free[k] += lens[id];
  }
  const n = rows.length, avg = (f) => rows.reduce((a, r) => a + f(r), 0) / n;
  return { rows, avgWait: avg((r) => r.start), avgDone: avg((r) => r.end), byId: Object.fromEntries(rows.map((r) => [r.id, r])) };
}
export const pct = (x) => `${(x * 100).toFixed(1)}%`;
export const fcfsOrder = (lens = TOY.answers) => Object.keys(lens);
export const sjfOrder = (lens = TOY.answers) => Object.keys(lens).sort((a, b) => lens[a] - lens[b]);

// Jain's fairness index (RFC 5166): (sum x)^2 / (n * sum x^2), between 1/n and 1.
export const jain = (xs) => xs.reduce((a, x) => a + x, 0) ** 2 / (xs.length * xs.reduce((a, x) => a + x * x, 0));
// Each request's rate: answer tokens / steps from arrival (step 0) to its last token.
export const rates = (run, lens = TOY.answers) => run.rows.map((r) => lens[r.id] / r.end);

// Starvation: one seat; a long request L waits while a short request (s tokens) arrives every s steps.
// Shortest-first always picks the newcomer; with a boost after `limit` steps of waiting, L gets in.
export const STREAM = { long: 30, short: 3, limit: 12, horizon: 60 };
export function streamRun(boost) {
  const { long, short, limit, horizon } = STREAM;
  let t = 0, longStart = null;
  while (t < horizon) {
    if (longStart == null && boost && t >= limit) { longStart = t; t += long; continue; }
    t += short; // a short request is always waiting, and shortest-first picks it
  }
  return { longStart };
}

// Boost: effective priority = -length + wait x f. A long request ties a short one after (long - short) / f steps.
export const BOOST = { long: 500, short: 50, fs: [0.5, 1] };
export const tieWait = (f, b = BOOST) => (b.long - b.short) / f;
// Max-min fairness by progressive filling (RFC 5166): raise everyone equally; whoever is satisfied drops out.
export const MAXMIN = { capacity: 100, demands: [10, 30, 50, 50] };
export function maxMin(capacity, demands) {
  const give = demands.map(() => 0), open = new Set(demands.map((_, i) => i));
  let left = capacity;
  while (open.size && left > 1e-12) {
    const share = left / open.size, smallest = Math.min(...[...open].map((i) => demands[i] - give[i]));
    const step = Math.min(share, smallest);
    for (const i of open) give[i] += step;
    left -= step * open.size;
    for (const i of [...open]) if (demands[i] - give[i] < 1e-12) open.delete(i);
  }
  return give;
}
// Priority inversion: every seat holds low-priority work (tokens left); a high-priority request arrives.
export const INVERSION = { busyLeft: [40, 30], reservedSeats: 1 };
// Starvation in token terms: short requests arriving every `short` steps, each `short` tokens long,
// bring short x (1 / short) tokens per step: as much as one seat can write.
export const shortLoad = (s = STREAM) => s.short * (1 / s.short);

export function story() {
  const p = preemptStory();
  const fc = serve(fcfsOrder()), sj = serve(sjfOrder());
  return {
    p, fc, sj, sjOrder: sjfOrder(), lens: TOY.answers,
    jainFc: jain(rates(fc)), jainSj: jain(rates(sj)),
    starve: streamRun(false), boosted: streamRun(true),
    ratesFc: Object.fromEntries(fc.rows.map((r) => [r.id, TOY.answers[r.id] / r.end])),
    ratesSj: Object.fromEntries(sj.rows.map((r) => [r.id, TOY.answers[r.id] / r.end])),
    ties: BOOST.fs.map((f) => ({ f, wait: tieWait(f) })), gap: BOOST.long - BOOST.short,
    maxmin: maxMin(MAXMIN.capacity, MAXMIN.demands),
    vipWait: Math.min(...INVERSION.busyLeft), seatsWithReserve: INVERSION.busyLeft.length + INVERSION.reservedSeats,
    idleShare: INVERSION.reservedSeats / (INVERSION.busyLeft.length + INVERSION.reservedSeats),
    load: shortLoad(),
  };
}

export function quiz() {
  const s = story();
  const q = { X: 12, Y: 3, Z: 6 }, a = serve(fcfsOrder(q), q, 1), b = serve(sjfOrder(q), q, 1);
  return [
    { q: `One seat; three requests waiting with answers of ${Object.values(q).join(', ')} tokens, in that order. Average wait under first-come-first-served, and shortest-first?`,
      a: `First-come: waits ${a.rows.map((r) => r.start).join(', ')}, average ${a.avgWait.toFixed(2)}. Shortest-first: waits ${b.rows.map((r) => r.start).join(', ')}, average ${b.avgWait.toFixed(2)}.` },
    { q: `Why can't a server simply sort requests by answer length?`,
      a: `It doesn't know the answer length until the answer ends; only the prompt length is known. Ranking requests by predicted length is enough for shortest-first.` },
    { q: `Shortest-first lowers the average wait. Who pays?`,
      a: `The long requests: if short ones keep arriving, a long one can wait forever (starvation). A boost after it has waited long enough fixes that.` },
    { q: `A premium tier must never wait behind free users. Name two ways, and what each costs.`,
      a: `Keep seats reserved for it (they sit idle when no premium request waits), or give it priority and pause others when needed (lesson 5.13), with a boost so the free tier still moves.` },
    { q: `One seat writes one token per step. Short requests of ${STREAM.short} tokens arrive every ${STREAM.short} steps. Can a long request ever start under shortest-first?`,
      a: `No: the short ones bring ${shortLoad()} token per step, all the seat can write, so a short request is always waiting and always picked.` },
    { q: `Jain's index for rates 1, 1, 1, 1 and for 1, 0, 0, 0?`,
      a: `${jain([1, 1, 1, 1]).toFixed(2)} (everyone equal) and ${jain([1, 0, 0, 0]).toFixed(2)}: one user of four gets everything, so k/n = 1/4.` },
  ];
}

// "Use it at work" and "Go deeper" (drafted from this lesson's own text and SOURCES, checked by a skeptic and by tests/check-boxes.mjs).
export const WORK = {
  "lead": "Use this to compare queue orders, stop long requests starving, and set priority tiers in vLLM.",
  "rows": [
    {
      "want": "Estimate what a queue order costs short requests.",
      "do": "For the waiting requests on one seat, compute the average wait in arrival order, then with the shortest first.",
      "check": "Shortest-first gives the lower average wait. The longest request pays."
    },
    {
      "want": "Order requests when the answer length is not known.",
      "do": "Rank requests by predicted length (learning to rank), or as FastServe does, use the prompt length to pick each new request's starting queue and move long runners down.",
      "check": "You only need which request finishes before which, not the exact length."
    },
    {
      "want": "Spot starvation and stop it.",
      "do": "Watch the longest wait and the p99 tail of long requests apart from short ones. Fix with a priority boost after a wait limit, or a score of minus length plus wait times f.",
      "check": "A long request starts once its wait passes the limit instead of never starting."
    },
    {
      "want": "Give a paying or interactive tier priority in vLLM.",
      "do": "Run the server with the priority policy and set the priority field on chat and completion requests. Lower goes first.",
      "check": "Ties go by arrival. When memory runs out, the largest number is paused first."
    },
    {
      "want": "Stop priority inversion: a high-priority request waiting behind low-priority work.",
      "do": "Pause a low-priority request (lesson 5.13), or keep a seat free for high priority.",
      "check": "The reserved seat idles whenever no high-priority request waits; that is its cost."
    },
    {
      "want": "Measure how fair a policy is.",
      "do": "Compute Jain's index: the square of the sum of rates divided by n times the sum of squared rates. Use each request's rate: answer tokens divided by the step it finished.",
      "check": "The index is at its maximum when all users get the same. It is k over n when k users share equally and the rest get nothing."
    }
  ]
};
export const DEEPER = [
  {
    "title": "Wu et al., FastServe (arXiv 2305.05920)",
    "url": "https://arxiv.org/abs/2305.05920",
    "why": "Preemptive scheduling across skip-join multi-level feedback queues, with the throughput gains over vLLM that the lesson reports."
  },
  {
    "title": "Fu et al., Efficient LLM Scheduling by Learning to Rank (arXiv 2408.15792)",
    "url": "https://arxiv.org/abs/2408.15792",
    "why": "Ranks request lengths instead of predicting them; the lesson uses it for shortest-first and its promotion threshold."
  },
  {
    "title": "Jain, Chiu, Hawe, A Quantitative Measure of Fairness and Discrimination (1984)",
    "url": "https://arxiv.org/abs/cs/9809099",
    "why": "The original paper on the fairness index that the lesson computes."
  },
  {
    "title": "Arpaci-Dusseau, Operating Systems: Three Easy Pieces, chapters \"Scheduling: Introduction\" and \"Multi-level Feedback Queue\"",
    "url": "https://pages.cs.wisc.edu/~remzi/OSTEP/cpu-sched.pdf",
    "why": "The textbook account of shortest job first, starvation and the priority boost."
  },
  {
    "title": "vLLM v0.34.0, vllm/v1/core/sched/scheduler.py",
    "url": "https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/sched/scheduler.py",
    "why": "Where vLLM picks the request to preempt: the last running one, or the lowest priority."
  }
];
