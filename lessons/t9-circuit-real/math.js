// Lesson 9.18, "Is the circuit real?": the single source of truth for every fact and number.
// Facts: sources/t9-circuit-real/ (README.txt says how each was saved). The toy is ours: seeded, no model, no GPU.
// tests/check-t9-circuit-real.mjs finds every quote below, word for word, in its saved file.
export const CHECKED = '1 Dec 2026';
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell

// ---- the toy: eight made-up components that write to one number, the logit difference --------------------------------
// Components 0 to 5 are the circuit we claim; 6 and 7 sit outside it.
//   movers A, B, C : each writes `mover` times the prompt's strength straight to the logit difference.
//   backups A, B   : write nothing while the movers are on; when movers are knocked out they fill in, each up to its cap.
//   decoy          : in our circuit, writes almost nothing.
//   hidden backup  : NOT in our circuit; fills in after the backups, up to a big cap.
//   rest           : NOT in our circuit; writes a steady share.
// Knocking a component out sets its output to the reference mean, which is zero here because each one only carries
// name-dependent signal (our simplification of mean ablation). The fill-in rule is ours, inspired by the paper's backup name movers.
export const NAMES = ['mover A', 'mover B', 'mover C', 'backup A', 'backup B', 'decoy', 'hidden backup', 'rest'];
export const CIRCUIT = 6;                              // components 0..5 form the claimed circuit
export const TOY = {
  prompts: 200, seed: 11, lo: 0.8, hi: 1.2,
  movers: 3, mover: 1.0, capIn: 1.5, capHidden: 2.0, rest: 0.4, decoy: 0.02,
  randomSets: 10, cut: 0.01,
  shiftMover: 0.6, shiftRest: 1.6,                     // the shifted template: another route carries more
};
const SHIFT = { mover: TOY.shiftMover, rest: TOY.shiftRest };
const BASE = { mover: TOY.mover, rest: TOY.rest };

function perPrompt(alive, s, cfg) {
  let mv = 0;
  for (let i = 0; i < TOY.movers; i++) if (alive[i]) mv += cfg.mover * s;
  const want = cfg.mover * TOY.movers * s;
  let rem = want - mv, bk = 0;
  for (const [idx, cap] of [[3, TOY.capIn], [4, TOY.capIn], [6, TOY.capHidden]]) {
    if (alive[idx]) { const take = Math.min(cap * s, rem); bk += take; rem -= take; }
  }
  let out = 0;
  if (alive[7]) out += cfg.rest * s;
  if (alive[5]) out += TOY.decoy * s;
  return mv + bk + out;
}
const meanF = (alive, strengths, cfg) => { let t = 0; for (const s of strengths) t += perPrompt(alive, s, cfg); return t / strengths.length; };
export const nameList = (mask, n = CIRCUIT) => { const a = []; for (let i = 0; i < n; i++) if (mask & (1 << i)) a.push(NAMES[i]); return a.length ? a.join(' + ') : 'nothing'; };

let toyMemo = null;
export function toy() {
  if (toyMemo) return toyMemo;
  const T = TOY;
  let x = T.seed;
  const rnd = () => { x = (x * RNG.mul) % RNG.mod; return x / RNG.mod; };
  const draw = () => { const a = []; for (let i = 0; i < T.prompts; i++) a.push(T.lo + (T.hi - T.lo) * rnd()); return a; };
  const disc = draw(), held = draw();
  // F of the full model and of a circuit (a bit mask of components), both with the components in `ko` knocked out.
  const FM = (ko, d = disc, c = BASE) => meanF(Array.from({ length: 8 }, (_, i) => !(ko & (1 << i))), d, c);
  const FC = (cm, ko, d = disc, c = BASE) => meanF(Array.from({ length: 8 }, (_, i) => !!(cm & (1 << i)) && !(ko & (1 << i))), d, c);
  const inc = (cm, ko) => Math.abs(FC(cm, ko) - FM(ko));
  const full = (1 << CIRCUIT) - 1;

  const fm = FM(0), fc = FC(full, 0);
  const faith = (d, c) => { const m = FM(0, d, c), k = FC(full, 0, d, c); return { fm: m, fc: k, gap: Math.abs(m - k), share: k / m }; };
  const faithDisc = faith(disc, BASE), faithShift = faith(held, SHIFT);

  // completeness: the largest incompleteness over every knockout set K inside the circuit
  let exh = { mask: 0, v: -1 };
  for (let k = 0; k < (1 << CIRCUIT); k++) { const v = inc(full, k); if (v > exh.v + 1e-12) exh = { mask: k, v }; }
  const setsAll = 1 << CIRCUIT;
  const nearMax = []; for (let k = 0; k < setsAll; k++) if (inc(full, k) >= exh.v / 2) nearMax.push(k);
  // greedy: add the one component that raises incompleteness most, stop when none does
  let gk = 0, gv = inc(full, 0), cur = 0, curV = gv, steps = 0, evals = 1;
  for (let n = 0; n < CIRCUIT; n++) {
    let best = -1, bv = -1;
    for (let i = 0; i < CIRCUIT; i++) if (!(cur & (1 << i))) { const v = inc(full, cur | (1 << i)); evals++; if (v > bv + 1e-12) { bv = v; best = i; } }
    if (bv < curV - 1e-12) break;
    cur |= 1 << best; curV = bv; steps++;
    if (curV > gv + 1e-12) { gv = curV; gk = cur; }
  }
  // random: ten sets, each component in with chance one half
  let rk = 0, rv = -1;
  for (let j = 0; j < T.randomSets; j++) { let m = 0; for (let i = 0; i < CIRCUIT; i++) if (rnd() < 0.5) m |= 1 << i; const v = inc(full, m); if (v > rv + 1e-12) { rv = v; rk = m; } }
  const complete = { empty: inc(full, 0), exh, greedy: { mask: gk, v: gv, steps, evals }, random: { mask: rk, v: rv }, sets: setsAll, nearMax: nearMax.length };

  const ks = [0, 1, 7, 27].map((k) => ({ mask: k, fc: FC(full, k), fm: FM(k), v: inc(full, k) }));
  // minimality: for each component v, the biggest change from removing v after some K (K inside the circuit, without v)
  const minimal = [];
  for (let v = 0; v < CIRCUIT; v++) {
    const single = Math.abs(FC(full, 1 << v) - FC(full, 0));
    let best = { mask: 0, v: -1 };
    for (let k = 0; k < setsAll; k++) if (!(k & (1 << v))) { const d = Math.abs(FC(full, k | (1 << v)) - FC(full, k)); if (d > best.v + 1e-12) best = { mask: k, v: d }; }
    minimal.push({ i: v, name: NAMES[v], single, best: best.v, mask: best.mask, share: best.v / fm, singleShare: single / fm, keep: best.v / fm >= T.cut });
  }
  // the whole model as its own "circuit": all eight components
  const all = (1 << 8) - 1;
  let wholeInc = 0; for (let k = 0; k < (1 << 8); k++) wholeInc = Math.max(wholeInc, Math.abs(FC(all, k) - FM(k)));
  let wholeFail = [];
  for (let v = 0; v < 8; v++) {
    let best = -1;
    for (let k = 0; k < (1 << 8); k++) if (!(k & (1 << v))) best = Math.max(best, Math.abs(FC(all, k | (1 << v)) - FC(all, k)));
    if (best / fm < T.cut) wholeFail.push(NAMES[v]);
  }
  const whole = { gap: Math.abs(FM(0) - FC(all, 0)), inc: wholeInc, fail: wholeFail };
  toyMemo = { ks, fm, fc, faithDisc, faithShift, complete, minimal, whole, kept: minimal.filter((m) => m.keep).length };
  return toyMemo;
}

// ---- published numbers: Wang et al. 2022 (GPT-2 small, indirect object identification) ------------------------------------
export const PAPER = {
  fm: 3.56, gap: 0.46, gapShare: 13, perf: 87, ioShare: 99.3,
  heads: 26, classes: 7, pairsPct: 1.1, layers: 12, headsPerLayer: 12,
  backupDrop: 5, backupHeads: 8, greedyMax: 3.09, greedyPct: 87, naiveFaith: 0.1, minFloor: 1,
  adv: { ld: 1.23, sOver: 23.4, ioProb: 0.36, stdLd: 3.55 },
};

export function story() {
  const t = toy(), P = PAPER, c = t.complete;
  const nodes = P.layers * P.headsPerLayer;
  return {
    t, nodes, subsets: 2 ** P.heads,
    toySubsetsPow: CIRCUIT,
    gapCheck: P.fm - P.gap, gapPct: (P.gap / P.fm) * 100, greedyOfFm: (P.greedyMax / P.fm) * 100,
    greedyVsGap: P.greedyMax / P.gap,
    toyGapPct: (1 - t.faithDisc.share) * 100,
    exhVsEmpty: c.exh.v / c.empty,
    prunedLeft: t.kept, decoy: t.minimal[5], moverSingle: t.minimal[0], backupA: t.minimal[3],
    shiftLoss: (t.faithDisc.share - t.faithShift.share) * 100,
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const p2 = (x) => x.toFixed(2);
export const p1 = (x) => x.toFixed(1);
export const FORMULA = {
  faith: 'faithfulness gap = |F(M) − F(C)|',
  incomplete: 'incompleteness(K) = |F(C without K) − F(M without K)|',
  minimal: 'minimality(v, K) = |F(C without K and v) − F(C without K)|',
  subsets: 'sets to try = 2 ^ (parts in the circuit)',
};
export const EXPR = {
  subsets: `2 ^ ${PAPER.heads} = ${fmtInt(2 ** PAPER.heads)}`,
  toySubsets: `2 ^ ${CIRCUIT} = ${fmtInt(2 ** CIRCUIT)}`,
  heads: `${PAPER.layers} × ${PAPER.headsPerLayer} = ${PAPER.layers * PAPER.headsPerLayer}`,
};

// ---- quotes: [text, file under sources/] ----
const WA = 't9-circuit-real/arxiv-2211.00593.txt';
export const Q = {
  three: ['These criteria are faithfulness (the circuit can perform the task as well as the whole model), completeness (the circuit contains all the nodes used to perform the task), and minimality (the circuit doesn\'t contain nodes irrelevant to the task).', WA],
  task: ['of the two names in the sentence, predict the name that isn\'t the subject of the last clause', WA],
  example: ['When Mary and John went to the store, John gave a drink to', WA],
  logitDiff: ['Logit difference measures the difference in logit value between the two names, where a positive score means the correct name (IO) has higher probability.', WA],
  meanLd: ['GPT-2 small has mean logit difference of 3.56 (IO predicted over S 99.3% of the time)', WA],
  gpt2: ['GPT-2 small is a decoder-only transformer with 12 layers and 12 attention heads per attention layer.', WA],
  circuit: ['We discover a circuit of 26 attention heads', WA],
  classes: ['The circuit uses 7 categories of heads', WA],
  zero: ['0 is an arbitrary value, and subsequent nodes might rely on the average activation value as an implicit bias term.', WA],
  meanAbl: ['Mean-ablations remove the information that varies in the reference distribution', WA],
  meanKeep: ['but will preserve constant information', WA],
  faithAsk: ['asks that C has similar performance to the full model M', WA],
  notEnough: ['faithfulness alone is not enough to ensure a complete account', WA],
  similar: ['C and M should not just be similar, but remain similar under knockouts.', WA],
  intractable: ['Testing completeness requires a search over exponentially many subsets', WA],
  methods: ['we use three sampling methods to seek sets K that give large incompleteness scores', WA],
  firstTwo: ['The first two methods of sampling K suggested to us that our circuit was complete, as every incompleteness score computed with those methods was small.', WA],
  greedy: ['the third resulted in sets K that had high incompleteness score: up to 3.09 (87% of the original logit difference)', WA],
  backup: ['To our surprise, the circuit still worked (only 5% drop in logit difference).', WA],
  backupWhy: ['These new heads compensate for the loss of Name Movers Heads by replacing their role.', WA],
  backupEight: ['We selected the eight heads with the highest direct influence on logit difference after knockout and call them Backup Name Mover Heads', WA],
  unnecessary: ['A faithful and complete circuit may contain unnecessary components, and so be overly complex.', WA],
  nontrivial: ['all have a nontrivial impact (at least 1% of the original logit difference)', WA],
  small: ['do show that the individual contribution of some attention heads is small', WA],
  naive: ['This circuit has a faithfulness score of 0.1, comparable to the full circuit', WA],
  naiveGreedy: ['when we applied the greedy heuristic to optimize for the incompleteness score, both circuits have similarly large incompleteness scores', WA],
  fails: ['fails to pass the most challenging tests', WA],
  advRow: ['Additional occurrence of IO (natural sentence) 1.23 0.36 23.4%', WA],
  advExample: ['John and Mary went to the store. Mary had a good day. John gave a bottle of milk to', WA],
  naiveDef: ['a naïve circuit that consists of the Name Mover Heads (but no Backup nor Negative Name Mover Heads)', WA],
  advLimit: ['we do not have a full understanding of the mechanisms at play in these adversarial examples', WA],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  wang: { label: 'Wang, Variengien, Conmy, Shlegeris and Steinhardt, Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small (arXiv 2211.00593, version 1)', url: 'https://arxiv.org/abs/2211.00593' },
  hn: { label: 'Heimersheim and Nanda, How to use and interpret activation patching (arXiv 2404.15255, version 1, 23 Apr 2024)', url: 'https://arxiv.org/abs/2404.15255v1' },
};

export const WORK = {
  lead: 'Use this whenever you write that a set of heads or components explains a behaviour, or when you read a paper that says so.',
  rows: [
    { want: 'State what is being claimed.', do: 'Write the behaviour, the metric (for example the logit difference between the right and the wrong answer), the prompt set and the list of parts in the circuit.', check: 'Someone else can rebuild the knockout test from your text alone.' },
    { want: 'Test faithfulness.', do: 'Knock out every part outside the circuit, using a stated replacement value, and compare the metric with the full model on prompts you did not use to find the circuit.', check: 'Report the gap and the share of the full model, and say which replacement value you used.' },
    { want: 'Test completeness.', do: 'Pick knockout sets inside the circuit, including whole classes of parts and sets found by a greedy search for the biggest gap, and compare circuit and full model after each.', check: 'Report the worst gap you found, not the average, and say how many sets you tried.' },
    { want: 'Test minimality.', do: 'For each part, look for some knockout set after which removing that part still changes the metric by a clear amount.', check: 'A part with no such set is a candidate to drop; removing it alone is not the test.' },
    { want: 'Say what the result does not show.', do: 'Write the prompts you tested, the tests that failed and the ones you did not run.', check: 'The write-up says "passed these tests on these prompts", never "this is the mechanism".' },
  ],
};

export const DEEPER = [
  { title: 'Wang et al., the IOI circuit (arXiv 2211.00593)', url: SOURCES.wang.url, why: 'The paper that defines the three criteria and applies them to a real circuit, with the knockout sets in its appendix.' },
  { title: 'Heimersheim and Nanda, how to use and interpret activation patching (arXiv 2404.15255)', url: SOURCES.hn.url, why: 'A practical guide to the knockouts these tests rely on: which replacement value to use and how to read a small or a missing effect.' },
];

export function quiz() {
  const s = story(), t = s.t, c = t.complete, P = PAPER;
  return [
    { q: 'A circuit alone keeps most of the model\'s output. Which of the paper\'s three criteria is that, and what does it leave open?',
      a: `Faithfulness: the circuit performs the task as well as the whole model. It leaves open whether the circuit holds every part the model uses (completeness) and whether every part is needed (minimality). In the paper: ${p2(P.gap)} short of ${p2(P.fm)}, about ${P.perf}% of the full model. In our toy: ${pct(t.faithDisc.share)}.` },
    { q: 'Why can removing one part at a time hide that a part matters?',
      a: `Backups fill in. In our toy, removing mover A alone changes the circuit's output by ${p2(s.moverSingle.single)}, but after removing movers B and C first, removing A changes it by ${p2(s.moverSingle.best)}. The paper saw the same with real heads: knocking out all name movers at once gave only a ${P.backupDrop}% drop.` },
    { q: 'Why does a completeness check need many knockout sets, and how did the paper pick them?',
      a: `The number of sets grows as ${FORMULA.subsets}: ${EXPR.subsets} for the paper's ${P.heads} heads. The paper used random sets, whole classes and a greedy search; the greedy search found a gap of ${p2(P.greedyMax)}. In our toy the empty set gives ${p2(c.empty)} and the worst set gives ${p2(c.exh.v)}.` },
    { q: `In our toy, why is the decoy dropped but the backups kept?`,
      a: `The decoy changes the output by at most ${p2(s.decoy.best)} (${pct(s.decoy.share)} of the full model) after any knockout set, under the ${pct(TOY.cut, 0)} cut we borrowed from the paper's floor for its heads. Each backup changes it by ${p2(s.backupA.best)} once the movers are knocked out.` },
    { q: 'A circuit passes all three tests on your prompts. What can you write?',
      a: `That it passed these tests on these prompts, with the replacement value and the sets you tried. In our toy a shifted template drops the circuit from ${pct(t.faithDisc.share)} to ${pct(t.faithShift.share)} of the full model. The paper says its own circuit "${say('fails')}".` },
  ];
}
