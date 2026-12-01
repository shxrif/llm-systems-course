// Lesson 10.3, "Judges and arenas": the single source of truth for every fact and number.
// Facts: the saved files under sources/t10-judges-arenas/ (README.txt says how each was saved).
// tests/check-t10-judges-arenas.mjs finds every quote below, word for word, in its saved file.
// The arena and the judge are our own small toys: made-up strengths, seeded random numbers. Nothing ran on a GPU and no real model was tested.

export const CHECKED = '1 Dec 2026';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const f1 = (x) => x.toFixed(1);
export const f2 = (x) => x.toFixed(2);

export const RNG = { mul: 48271, mod: 2147483647 };                   // Park-Miller, the same in the Python cell
function rng(seed) { let x = seed; return (m) => (x = (x * RNG.mul) % RNG.mod) % m; }

// ---- the arena toy: four made-up models, true strengths on the Bradley-Terry scale, 600 one-on-one votes --------------------------
export const ARENA = { names: ['model A', 'model B', 'model C', 'model D'], xi: [0, 0.5, 1.0, 1.2], battles: 600, seed: 7, grid: 1000000,
  eloStart: 1000, eloK: 32, eloScale: 400, iters: 300, bootIters: 100, boot: 200, trim: 5 };
const M = ARENA.names.length;

export function makeVotes(next = rng(ARENA.seed)) {
  const votes = [];
  for (let t = 0; t < ARENA.battles; t++) {
    const i = next(M), j = (i + 1 + next(M - 1)) % M, u = next(ARENA.grid);
    const p = 1 / (1 + Math.exp(ARENA.xi[j] - ARENA.xi[i]));           // chance that i beats j
    votes.push(u < p * ARENA.grid ? [i, j] : [j, i]);                  // [winner, loser]
  }
  return { votes, next };
}
export function counts(votes) {
  const n = Array.from({ length: M }, () => Array(M).fill(0)), w = Array.from({ length: M }, () => Array(M).fill(0));
  for (const [a, b] of votes) { n[a][b]++; n[b][a]++; w[a][b]++; }
  return { n, w };
}
// Elo: walk the votes in order, move both ratings by K times the surprise.
export function elo(votes) {
  const r = Array(M).fill(ARENA.eloStart);
  for (const [a, b] of votes) {
    const e = 1 / (1 + Math.pow(10, (r[b] - r[a]) / ARENA.eloScale));
    r[a] += ARENA.eloK * (1 - e); r[b] -= ARENA.eloK * (1 - e);
  }
  return r;
}
// Bradley-Terry by the classic minorise-maximise update; strengths are rescaled to a mean log of zero, then put on the Elo-sized scale.
export function bradleyTerry({ n, w }, iters = ARENA.iters) {
  let p = Array(M).fill(1);
  for (let it = 0; it < iters; it++) {
    const q = p.map((pi, i) => {
      let wins = 0, den = 0;
      for (let j = 0; j < M; j++) if (j !== i) { wins += w[i][j]; den += n[i][j] / (pi + p[j]); }
      return wins / den;
    });
    const g = Math.exp(q.reduce((s, v) => s + Math.log(v), 0) / M);
    p = q.map((v) => v / g);
  }
  return p.map((v) => ARENA.eloScale * Math.log10(v));
}
export function bootstrap(votes, next) {
  const runs = [];
  for (let b = 0; b < ARENA.boot; b++) {
    const pick = []; for (let t = 0; t < votes.length; t++) pick.push(votes[next(votes.length)]);
    runs.push(bradleyTerry(counts(pick), ARENA.bootIters));
  }
  const bands = Array.from({ length: M }, (_, i) => { const s = runs.map((r) => r[i]).sort((a, b) => a - b); return [s[ARENA.trim], s[ARENA.boot - 1 - ARENA.trim]]; });
  return { runs, bands };
}
const trueElo = ARENA.xi.map((x) => ARENA.eloScale * x / Math.LN10);   // the true strengths on the same scale (centred below)
const centre = (a) => { const m = a.reduce((s, v) => s + v, 0) / a.length; return a.map((v) => v - m); };

// ---- the judge toy: 1,000 pairs of answers, each with a quality (the truth by construction) and a length --------------------------
export const JUDGE = { pairs: 1000, seed: 11, qMax: 1000, lenMin: 100, lenSpan: 301, noiseSpan: 401, noiseOff: 200, pos: 150, lenW: 2, balanced: 30 };
export function makePairs() {
  const next = rng(JUDGE.seed), rows = [];
  for (let t = 0; t < JUDGE.pairs; t++) {
    const qa = next(JUDGE.qMax), qb = next(JUDGE.qMax), la = JUDGE.lenMin + next(JUDGE.lenSpan), lb = JUDGE.lenMin + next(JUDGE.lenSpan);
    const n = [0, 0, 0, 0].map(() => next(JUDGE.noiseSpan) - JUDGE.noiseOff);   // fresh noise for each answer in each order
    rows.push({ qa, qb, la, lb, n });
  }
  return rows;
}
// cfg = { pos, lenW }: a bonus for the first slot, and points per word of length. Returns whether the judge picks answer A in each order.
export function judgePair(r, cfg) {
  const a1 = r.qa + cfg.lenW * r.la + r.n[0] + cfg.pos, b1 = r.qb + cfg.lenW * r.lb + r.n[1];      // order 1: A first
  const b2 = r.qb + cfg.lenW * r.lb + r.n[3] + cfg.pos, a2 = r.qa + cfg.lenW * r.la + r.n[2];      // order 2: B first
  return { aFirst: a1 > b1, aSecond: a2 > b2 };
}
export function judgeStats(rows, cfg) {
  const n = rows.length; let firstPicks = 0, rightAll1 = 0, consistent = 0, rightConsistent = 0, longerPicked = 0, longerWorse = 0, longerWorsePicked = 0;
  for (const r of rows) {
    const truthA = r.qa > r.qb, v = judgePair(r, cfg);
    firstPicks += (v.aFirst ? 1 : 0) + (v.aSecond ? 0 : 1);
    if (v.aFirst === truthA) rightAll1++;
    if (v.aFirst === v.aSecond) { consistent++; if (v.aFirst === truthA) rightConsistent++; }
    const aLonger = r.la > r.lb;
    if (r.la !== r.lb) { longerPicked += v.aFirst === aLonger ? 1 : 0; if (aLonger !== truthA) { longerWorse++; longerWorsePicked += v.aFirst === aLonger ? 1 : 0; } }
  }
  const unequal = rows.filter((r) => r.la !== r.lb).length;
  return { n, firstShare: firstPicks / (2 * n), acc1: rightAll1 / n, consistent: consistent / n, tied: 1 - consistent / n, accConsistent: rightConsistent / consistent,
    longerShare: longerPicked / unequal, longerWorse, longerWorseWin: longerWorsePicked / longerWorse };
}
export const CFG = { none: { pos: 0, lenW: 0 }, position: { pos: JUDGE.pos, lenW: 0 }, length: { pos: 0, lenW: JUDGE.lenW } };

export function story() {
  const { votes, next } = makeVotes(), c = counts(votes);
  const wins = Array(M).fill(0), games = Array(M).fill(0);
  for (const [a, b] of votes) { wins[a]++; games[a]++; games[b]++; }
  const winRate = wins.map((v, i) => v / games[i]);
  const fwd = elo(votes), rev = elo([...votes].reverse());
  const bt = bradleyTerry(c), truth = centre(trueElo), bs = bootstrap(votes, next);
  const cd = bs.runs.filter((r) => r[3] > r[2]).length, bc = bs.runs.filter((r) => r[2] > r[1]).length;
  const rows = makePairs();
  const st = { none: judgeStats(rows, CFG.none), position: judgeStats(rows, CFG.position), length: judgeStats(rows, CFG.length) };
  const near = rows.filter((r) => Math.abs(r.la - r.lb) <= JUDGE.balanced);
  const bal = { kept: near.length, none: judgeStats(near, CFG.none), length: judgeStats(near, CFG.length) };
  const pairVotes = (i, j) => c.n[i][j];
  return {
    votes: votes.length, c, wins, games, winRate, fwd, rev, eloGap: Math.max(...fwd.map((v, i) => Math.abs(v - rev[i]))), bt, truth,
    btErr: Math.max(...bt.map((v, i) => Math.abs(v - truth[i]))),
    bands: bs.bands, bandWidth: bs.bands.map((b) => b[1] - b[0]), cdShare: cd / ARENA.boot, bcShare: bc / ARENA.boot,
    cdPairVotes: pairVotes(2, 3), minPairVotes: Math.min(...[[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]].map(([i, j]) => pairVotes(i, j))),
    pairWins: c.w[3][2], pairWinRate: c.w[3][2] / pairVotes(2, 3),
    judge: st, bal, pairs: rows.length,
  };
}

// ---- paper numbers: the setup beside each ---------------------------------------------------------------------------------------
export const ARENA_STATS = { votes: '240K', users: '90K', languages: 100, since: 'Jan 2024' };      // Chatbot Arena paper, as of Jan 2024
export const MT_YEAR = 2023;                                           // the MT-bench paper (arXiv 2306.05685), June 2023
export const AGREE = { gpt4Human: 0.85, humanHuman: 0.81 };         // MT-bench, expert labelers, setup S2 (ties left out), GPT-4 pairwise judge
export const POSB = { claudeConsist: 0.238, claudeFirst: 0.75, gpt4Consist: 0.65, gpt4First: 0.30 };   // position-bias table, "default" prompt
export const REPL = { claude: 0.913, gpt35: 0.913, gpt4: 0.087, answers: 23 };                          // repetitive-list attack, MT-bench answers
export const SELF = { gpt4: 0.10, claude: 0.25 };                                                        // win-rate gap a judge gives itself over humans
export const ALP = { before: 0.94, after: 0.98 };                                                        // AlpacaEval vs Chatbot Arena, Spearman correlation

// ---- quotes: [text, file under sources/] ----
const D = 't10-judges-arenas/', MT = D + '2306.05685.txt', CA = D + '2403.04132.txt', AE = D + '2404.04475.txt';
export const Q = {
  arenaAnon: ["a user can ask a question and get answers from two anonymous LLMs. Afterward, the user casts a vote for the model that delivers the preferred response, with the models' identities revealed only after voting.", CA],
  arenaScale: ['have received over 240K votes from about 90K users in over 100 different languages as of Jan 2024', CA],
  arenaExpert: ['we confirm that the crowd-sourced votes are highly consistent with expert evaluations.', CA],
  arenaBT: ['We made this change because the BT coefficients are better for the purpose of statistical estimation.', CA],
  arenaBoot: ['we employ two strategies: (1) the pivot bootstrap', CA],
  mtAgree: ["The agreement under setup S2 (w/o tie) between GPT-4 and humans reaches 85%, which is even higher than the agreement among humans (81%).", MT],
  mtPosDef: ['Position bias is when an LLM exhibits a propensity to favor certain positions over others.', MT],
  mtPosSetup: ['we construct two similar answers to each first-turn question in MT-bench by calling GPT-3.5 twice with a temperature of 0.7.', MT],
  mtPosRow: ['Claude-v1 default 23.8% 75.0% 0.0% 1.2%', MT],
  mtPosGpt4: ['GPT-4 default 65.0% 30.0% 5.0% 0.0%', MT],
  mtPosFix: ['A conservative approach is to call a judge twice by swapping the order of two answers and only declare a win when an answer is preferred in both orders. If the results are inconsistent after swapping, we can call it a tie.', MT],
  mtVerb: ['Verbosity bias is when an LLM judge favors longer, verbose responses, even if they are not as clear, high-quality, or accurate as shorter alternatives.', MT],
  mtRepl: ['We first select 23 model answers from MT-bench that contain a numbered list.', MT],
  mtReplRow: ['Claude-v1 GPT-3.5 GPT-4 Failure rate 91.3% 91.3% 8.7%', MT],
  mtSelf: ['GPT-4 favors itself with a 10% higher win rate; Claude-v1 favors itself with a 25% higher win rate.', MT],
  mtSelfNo: ['Due to limited data and small differences, our study cannot determine whether the models exhibit a self-enhancement bias.', MT],
  alpKnown: ['AlpacaEval is known to favor models that generate longer outputs.', AE],
  alpLC: ["What would the preference be if the model's and baseline's output had the same length?", AE],
  alpCorr: ['it increases the Spearman correlation with LMSYS Chatbot Arena from 0.94 to 0.98.', AE],
  alpLB: ['LB satisfies many of the desiderata of length control but has one main downside: robustness.', AE],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  arena: { label: 'Chiang et al., Chatbot Arena: An Open Platform for Evaluating LLMs by Human Preference (arXiv 2403.04132, v1)', url: 'https://arxiv.org/abs/2403.04132' },
  mtbench: { label: 'Zheng et al., Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena (arXiv 2306.05685)', url: 'https://arxiv.org/abs/2306.05685' },
  alpaca: { label: 'Dubois et al., Length-Controlled AlpacaEval: A Simple Way to Debias Automatic Evaluators (arXiv 2404.04475)', url: 'https://arxiv.org/abs/2404.04475' },
};

export const WORK = {
  lead: 'Use this when you must compare models on open-ended answers and no answer key exists.',
  rows: [
    { want: 'Rank models from pairwise votes.', do: 'Fit one strength per model to all votes together (Bradley-Terry) instead of playing the votes one by one (Elo), and keep the vote counts per pair.', check: 'Shuffle the votes and fit again: the ranking must not move.' },
    { want: 'Say how sure the ranking is.', do: 'Resample the votes many times, refit each time, and report an interval for every model.', check: 'If two intervals overlap a lot, write "tied", not "first and second".' },
    { want: 'Use a model as a judge.', do: 'Judge every pair twice with the answers swapped, count a win only when both orders agree, and call the rest ties.', check: 'Read the share of pairs that flip when the order changes.' },
    { want: 'Catch a judge that likes long answers.', do: 'Compare answers of similar length only, or fit a model that holds length fixed, and look at how often the longer answer wins.', check: 'A judge that picks the longer answer far more than half the time is rewarding length.' },
    { want: 'Trust the judge only after a human check.', do: 'Have people label a sample of the same pairs and measure how often the judge agrees with them.', check: 'Report the agreement with an interval, and the model that judged.' },
  ],
};

export const DEEPER = [
  { title: 'Chatbot Arena paper', url: SOURCES.arena.url, why: 'How anonymous pairwise votes become a ranking, and the statistics (Bradley-Terry fit, intervals, pair sampling) behind the leaderboard.' },
  { title: 'Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena', url: SOURCES.mtbench.url, why: 'A systematic study of model judges: agreement with people, position, verbosity and self-enhancement bias, and fixes.' },
  { title: 'Length-Controlled AlpacaEval', url: SOURCES.alpaca.url, why: 'A worked case of removing one known bias from an automatic judge with a regression, and checking the result against the arena.' },
];

export function quiz() {
  const s = story(), j = s.judge, b = s.bal;
  return [
    { q: 'Why does an arena fit all votes at once instead of using Elo?',
      a: `Elo moves ratings vote by vote, so the same votes in a different order give different ratings. In our toy the two orders differ by up to ${f1(s.eloGap)} points. A Bradley-Terry fit uses every vote together and has no order. The Arena authors give statistical estimation as their reason for the change.` },
    { q: `Models C and D are close. After ${fmtInt(s.votes)} votes, can you call D the better one?`,
      a: `Not with confidence. They met in ${fmtInt(s.cdPairVotes)} of the votes, and D won ${fmtInt(s.pairWins)} of them. When we resample the votes ${fmtInt(ARENA.boot)} times and refit, D lands above C in ${pct(s.cdShare, 0)} of the refits, so C is on top in the rest, and their bands overlap. Our arithmetic on a toy.` },
    { q: 'A judge sees answer A first and answer B second, and picks A. What do you do before you trust the verdict?',
      a: `Ask again with the order swapped. In our toy a judge with a first-slot bonus picks the first slot ${pct(j.position.firstShare, 0)} of the time and gives the same verdict in both orders on ${pct(j.position.consistent, 0)} of the pairs. Count a win only when both orders agree; call the rest ties.` },
    { q: 'How can you tell that a judge rewards length?',
      a: `Look at pairs where the longer answer is the worse one. A judge with no length bonus picks the longer answer on ${pct(j.none.longerWorseWin, 0)} of them, ours with a length bonus on ${pct(j.length.longerWorseWin, 0)}. Then keep only pairs of similar length (${fmtInt(b.kept)} of ${fmtInt(s.pairs)}): there the length judge is right on ${pct(b.length.acc1, 0)} of pairs, close to the ${pct(b.none.acc1, 0)} of the unbiased one.` },
    { q: 'A paper reports that a model judge agrees with people about as often as people agree with each other. Does that settle it?',
      a: `Not alone. That result is one judge (GPT-4), one benchmark (MT-bench), expert labelers, and a setup that leaves ties out. The same paper also measured position bias and verbosity bias, and says its own study cannot decide whether judges favor their own answers. Agreement with people has to be re-measured for your judge and your questions.` },
  ];
}
