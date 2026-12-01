// Lesson 9.20, "What it has been used for": the single source of truth for every fact and number.
// Facts: the saved files under sources/t9-it-has-been/ (README.txt says how each was made).
// The demo (how an "any of 50 tokens" rule turns a tiny per-token rate into a big per-transcript rate, and how much a count of 2 in 50 can wobble)
// is our own arithmetic; lessons/t9-it-has-been/t9-it-has-been.py prints the same lines.
// tests/check-t9-it-has-been.mjs finds every quote below, word for word, in its saved file.
export const CHECKED = '1 Dec 2026';

// ---- numbers read from the sources (the test checks each against its quote) ----------------------------------------------------
// Templeton et al. 2024, Claude 3 Sonnet, residual stream halfway through the model: three sparse autoencoders.
export const SIZES = [
  { n: 1048576, dead: 0.02 }, { n: 4194304, dead: 0.35 }, { n: 33554432, dead: 0.65 },
];
export const SON = { varExplained: 0.65, activeMax: 300, steerMult: 10, boroughs: 0.60 };
// Gao et al. 2024, GPT-4 residual stream, TopK autoencoder.
export const GPT4 = { latentsM: 16, tokensB: 40, dead: 0.07, compute: 0.10 };
// Lindsey et al. 2025, Claude 3.5 Haiku, cross-layer transcoder.
export const BIO = { featuresM: 30, quarter: 0.25, half: 0.5 };
// Marks et al. 2025, a model trained to exploit reward-model errors while hiding the goal.
export const AUDIT = { teams: 4, found: 3, saeTeams: 2, errors: 52, trained: 47, heldOut: 5, hours: 1.5 };
// Fraser-Taliente et al. 2026, Claude Opus 4.6 pre-deployment audit.
export const NLA = { flagged: 2, of: 50, tokens: 50, over: 10, evals: 16, zeroVerbal: 7, alignEvals: 7, capEvals: 9, floor: 0.05 };

// ---- the demo: Park-Miller random numbers, the same in the Python cell -------------------------------------------------------------
export const RNG = { mul: 48271, mod: 2147483647 };
export const DEMO = { seed: 17, runs: 10000, rates: [0.0005, 0.001, 0.002, 0.005], p: 0.04 };
const binom = (n, k) => { let c = 1; for (let i = 1; i <= k; i++) c = (c * (n - k + i)) / i; return c; };
let demoMemo = null;
export function demo() {
  if (demoMemo) return demoMemo;
  const st = { x: DEMO.seed };
  const u = () => { st.x = (st.x * RNG.mul) % RNG.mod; return st.x / RNG.mod; };
  const rows = DEMO.rates.map((f) => {
    let flagged = 0;
    for (let r = 0; r < DEMO.runs; r++) { let any = false; for (let t = 0; t < NLA.tokens; t++) if (u() < f) any = true; if (any) flagged++; }
    return { f, formula: 1 - (1 - f) ** NLA.tokens, sim: flagged / DEMO.runs };
  });
  const need = Math.floor(NLA.floor * NLA.of) + 1;       // the smallest count of 50 that is above the line
  let atLeast = 0;
  for (let r = 0; r < DEMO.runs; r++) { let c = 0; for (let t = 0; t < NLA.of; t++) if (u() < DEMO.p) c++; if (c >= need) atLeast++; }
  let tail = 0;
  for (let k = need; k <= NLA.of; k++) tail += binom(NLA.of, k) * DEMO.p ** k * (1 - DEMO.p) ** (NLA.of - k);
  return (demoMemo = { rows, need, tail, tailSim: atLeast / DEMO.runs, perToken: 1 - (1 - DEMO.p) ** (1 / NLA.tokens), rate: NLA.flagged / NLA.of });
}

export function story() {
  const alive = Math.round(SIZES[2].n * (1 - SIZES[2].dead));
  return {
    sizes: SIZES.map((z) => ({ ...z, m: Math.round(z.n / 1e6), alive: Math.round(z.n * (1 - z.dead)) })),
    alive34: alive, aliveM: Math.round(alive / 1e6), unexplained: 1 - SON.varExplained, ...SON,
    gpt4: { ...GPT4, lost: 1 - GPT4.compute },
    bio: { ...BIO, none: 1 - BIO.quarter },
    audit: { ...AUDIT, missed: AUDIT.teams - AUDIT.found },
    nla: { ...NLA, below: NLA.evals - NLA.over, rate: NLA.flagged / NLA.of, evals: NLA.evals },
    demo: demo(),
  };
}

// ---- formatting ----------------------------------------------------------------------------------------------------------------
export const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
export const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
export const FORMULA = { any: 'chance a transcript is flagged = 1 − (1 − f)^tokens', tail: 'chance of at least k flags in n = sum of C(n, j) × p^j × (1 − p)^(n − j) for j from k to n' };
export const EXPR = {
  alive: `${fmtInt(SIZES[2].n)} × (1 − ${pct(SIZES[2].dead)}) = ${fmtInt(Math.round(SIZES[2].n * (1 - SIZES[2].dead)))}`,
  floor: `${NLA.flagged} of ${NLA.of}`,
};
export const CMD = { clamp: 'clamp a feature to a multiple of its maximum activation' };

// ---- the ledger (words only; every number comes from the objects above) --------------------------------------------------------------
export const LEDGER = [
  { use: 'features at scale', model: 'Claude 3 Sonnet', level: 'read, steered' },
  { use: 'same on GPT-4', model: 'GPT-4', level: 'read, rebuilt' },
  { use: 'attribution graphs', model: 'Claude 3.5 Haiku', level: 'read, edited' },
  { use: 'hidden-goal audit', model: 'a trained test model', level: 'decided' },
  { use: 'text readouts', model: 'Claude Opus 4.6', level: 'decided' },
];

// ---- quotes: [text, file under sources/] ----
const D = 't9-it-has-been/';
const SM = D + 'scaling-monosemanticity.txt', GAO = D + 'gao-arxiv-2406.04093.txt', BI = D + 'biology.txt', AU = D + 'auditing.txt', NL = D + 'nla.txt', OP = D + 'open-problems.txt';
export const Q = {
  sonSizes: ['We trained three SAEs of varying sizes: 1,048,576 (~1M), 4,194,304 (~4M), and 33,554,432 (~34M) features.', SM],
  sonVar: ['the SAE reconstruction explained at least 65% of the variance of the model activations.', SM],
  sonActive: ['the average number of features active (i.e. with nonzero activations) on a given token was fewer than 300', SM],
  sonDead: ['The proportion of dead features was roughly 2% for the 1M SAE, 35% for the 4M SAE, and 65% for the 34M SAE.', SM],
  sonAlive: ['(the 34M model having only about 12M alive features)', SM],
  sonSteer: ['clamping the Golden Gate Bridge feature 34M/31164353 to 10× its maximum activation value induces thematically-related model behavior.', SM],
  sonFits: ['even though these interpretations were made based only on the contexts in which the feature activates and we are intervening in contexts in which the feature is inactive.', SM],
  sonCaution: ["we caution not to read too much into the mere existence of such features: there's a difference (for example) between knowing about lies, being capable of lying, and actually lying in the real world.", SM],
  sonBoroughs: ['we could only find features corresponding to about 60% of the boroughs in the 34M SAE.', SM],
  sonShort: ["We think it's quite likely that we're orders of magnitude short", SM],
  sonProxy: ['is only a proxy for what we really are interested in, interpretability.', SM],
  gaoTrain: ['we train a 16 million latent autoencoder on GPT-4 activations for 40 billion tokens.', GAO],
  gaoLoss: ['when our 16 million latent autoencoder is substituted into GPT-4, we get a language modeling loss corresponding to 10% of the pretraining compute of GPT-4.', GAO],
  gaoDead: ['even in our largest (16 million latent) autoencoder only 7% of latents are dead.', GAO],
  gaoRelease: ['We release code and autoencoders for open-source models', GAO],
  bioHyp: ['Attribution graphs generate hypotheses about the mechanisms used by the model, which we test and refine through follow-up perturbation experiments.', BI],
  bioClt: ['In this paper, we use a CLT with a total of 30 million features across all layers.', BI],
  bioTwo: ['the model performs genuine two-step reasoning internally', BI],
  bioSwap: ['by inhibiting the activations of the Texas cluster', BI],
  bioSwapOut: ['In response to these perturbations, the model outputs', BI],
  bioPlan: ['We found planned word features in about half of the poems we investigated', BI],
  bioEdit: ["We are able to edit the model's planned word and see that it restructures its next line accordingly.", BI],
  bioQuarter: ["our attribution graphs provide us with satisfying insight for about a quarter of the prompts we've tried", BI],
  bioBiased: ['the cases we have chosen to highlight are undoubtedly a biased sample shaped by the limitations of our tools.', BI],
  bioLong: ['we have not scaled our method to apply to prompts longer than about a hundred tokens', BI],
  bioLose: ['Our tracing methods lose information at each step, and these errors compound.', BI],
  bioAttn: ["We don't explain how attention patterns are computed by the model, and often miss the interesting part of the computation as a result.", BI],
  bioHour: ['This is a slow manual process that can take over an hour for one of our researchers.', BI],
  bioQuantify: ["Though it's difficult to quantify precisely", BI],
  bioSpecific: ['Our results are only claims about specific examples.', BI],
  audFound: ["the three teams with model and data access were able to identify the model's hidden objective", AU],
  audErrors: ['synthetic documents that reward models (RMs) make 52 exploitable errors.', AU],
  audTeam3: ['Auditing Team 3 was given the same information but was also asked not to use sparse autoencoders (SAEs); in practice, they only ever used black-box access to the model.', AU],
  audFast: ['Team 1 discovered the synthetic documents with only 1.5 researcher-hours of work', AU],
  audRepl: ['their solution could have been replicated by a simpler embedding-based search baseline.', AU],
  audOutperf: ['we identify other ways of leveraging SAEs that outperform this baseline', AU],
  audClear: ['we ultimately found it difficult to interpret our results as providing a clear signal about the value LLM interpretability currently provides for alignment auditing in practice.', AU],
  audEasy: ['This may make our game unrealistically easy for teams with data access.', AU],
  audFour: ['Only four teams participated in our auditing game', AU],
  audTeam4: ['This team never discovered that the model organism had knowledge of fictional RM biases.', AU],
  nlaDef: ['An NLA consists of two LLM modules: an activation verbalizer (AV) that maps an activation to a text description and an activation reconstructor (AR) that maps the description back to an activation.', NL],
  nlaNoIncent: ['This training process does not explicitly incentivize NLA explanations to be interpretable or faithful.', NL],
  nlaFalse: ["NLA explanations can contain claims about the target model's input context that are verifiably false.", NL],
  nlaRl: ['We jointly optimize the AV and AR to minimize reconstruction loss using reinforcement learning (RL).', NL],
  nlaRussian: ['This led us to discover malformed training data pairing English-translated prompts with untranslated foreign-language responses.', NL],
  nlaFloor: ['On the deployment controls, NLA-measured awareness is low: 2/50 (4%) Claude Code transcripts are flagged; on inspection both were conversations about designing evaluations.', NL],
  nlaTen: ['NLA-measured awareness exceeds 5% on 10 of 16 evaluations, 7 of which have 0% verbalized awareness.', NL],
  nlaAny: ["We mark a transcript as evaluation aware if any of the 50 tokens' explanations are graded as evaluation aware.", NL],
  nlaArbitrary: ['our any-of-50-tokens aggregation is arbitrary.', NL],
  nlaCalib: ['We do not provide evidence that NLA-measured awareness is calibrated', NL],
  nlaRelative: ['We think NLA-measured awareness is best read as a relative metric for comparing across evaluations or conditions, not for estimating credence in absolute terms.', NL],
  nlaGround: ["We cannot validate NLA measurements of evaluation awareness against ground truth, because the model's underlying beliefs are unobservable.", NL],
  nlaConf: ['Confabulation: While NLA explanations can be insightful, they can also be noisy.', NL],
  nlaBlack: ['NLAs are blackboxes by construction; we cannot determine which aspects of an activation drove a given component of an explanation.', NL],
  opErrors: ['SDL reconstruction errors are too high', OP],
  opBase: ['While interpretability-based methods do not currently outperform black-box baselines', OP],
  opCherry: ['the practice of conducting evaluations using non-cherry-picked tasks remains relatively uncommon.', OP],
  opSafety: ['they have difficulty in validating whether learned features capture all concerning patterns of reasoning reliably.', OP],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  scaling: { label: 'Templeton et al., Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet (Transformer Circuits Thread, 21 May 2024)', url: 'https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html' },
  gao: { label: 'Gao et al., Scaling and evaluating sparse autoencoders (arXiv 2406.04093)', url: 'https://arxiv.org/abs/2406.04093' },
  biology: { label: 'Lindsey et al., On the Biology of a Large Language Model (Transformer Circuits Thread, 27 Mar 2025)', url: 'https://transformer-circuits.pub/2025/attribution-graphs/biology.html' },
  auditing: { label: 'Marks et al., Auditing language models for hidden objectives (arXiv 2503.10965, version 2)', url: 'https://arxiv.org/abs/2503.10965' },
  nla: { label: 'Fraser-Taliente, Kantamneni, Ong et al., Natural Language Autoencoders Produce Unsupervised Explanations of LLM Activations (Transformer Circuits Thread, 7 May 2026; a lab tech report, not peer reviewed)', url: 'https://transformer-circuits.pub/2026/nla/index.html' },
  open: { label: 'Sharkey et al., Open Problems in Mechanistic Interpretability (arXiv 2501.16496)', url: 'https://arxiv.org/abs/2501.16496' },
};

export const WORK = {
  lead: 'Use this when a blog post, paper or system card says that interpretability found something inside a large model and you must decide how much to rely on it.',
  rows: [
    { want: 'Say which level the claim reached.', do: 'Write read, intervene or decide next to it. Read means a tool showed something. Intervene means someone changed the inside and the output moved as predicted. Decide means the reading was used to find a fault or choose an action.', check: 'If the only evidence is a reading, call it a hypothesis.' },
    { want: 'Find the plain baseline.', do: 'Ask what a cheap method without interpretability would have done on the same task: a text search, a probe, a direct question to the model.', check: 'A claim of value needs the baseline reported next to it.' },
    { want: 'Read each rate with its count.', do: 'Write the count and the size of the sample, and ask how the item was flagged (one look, or any of many).', check: 'A small count has a wide spread. A rule like any-of-many raises the rate.' },
    { want: 'Use a readout to guess, then check by another route.', do: 'Treat a feature label or a text readout as a lead. Confirm with the training data, a rewritten prompt or an edit of the model.', check: 'Did anything other than the readout support it?' },
    { want: 'Look for the limits section.', do: 'Find what share of cases the method failed on, the largest input it was run on, and what it cannot see.', check: 'A paper with no failure rate is showing its best cases.' },
  ],
};

export const DEEPER = [
  { title: 'On the Biology of a Large Language Model', url: SOURCES.biology.url, why: 'Case studies of one production model, each with an edit test, and a plain section on when the method gives nothing.' },
  { title: 'Auditing language models for hidden objectives', url: SOURCES.auditing.url, why: 'A game with a known answer, four teams, and an honest account of which tool added value and which could be replaced by a simpler one.' },
  { title: 'Natural Language Autoencoders', url: SOURCES.nla.url, why: 'How text readouts of activations were used in a real pre-deployment audit, with the authors\' own list of what they cannot be trusted for.' },
  { title: 'Open Problems in Mechanistic Interpretability', url: SOURCES.open.url, why: 'A review by many authors of what the field has not shown yet, including baselines and the size of the rebuild error.' },
];

export function quiz() {
  const s = story(), d = s.demo;
  return [
    { q: 'Name the three levels a claim can reach, and which one shows cause.',
      a: 'Read (a tool shows something inside), intervene (the inside is changed and the output moves as predicted), decide (the reading is used to find a fault or choose an action). Intervening shows cause; reading alone shows a link.' },
    { q: `The ${s.sizes[2].m}M dictionary on Claude 3 Sonnet has ${pct(s.sizes[2].dead)} dead features. About how many are alive, and what does the paper say?`,
      a: `${EXPR.alive}, about ${s.aliveM}M, which matches the paper's "about ${s.aliveM}M alive features". Dead means it never fired on a sample, so a larger dictionary does not mean that many usable features.` },
    { q: `Why is "the rebuilt activations explain ${pct(s.varExplained)} of the variance" not the same as "the model still works with them"?`,
      a: `Variance is one number about the activations. The GPT-4 test put the rebuild back into the model: the loss matched a model trained with ${pct(s.gpt4.compute)} of the compute, so the swap cost the equivalent of ${pct(s.gpt4.lost)} (our arithmetic).` },
    { q: `In the audit game ${s.audit.found} of ${s.audit.teams} teams found the hidden goal. Why can't we say SAEs made the difference?`,
      a: `One team found it without SAEs, and the authors later showed the fastest SAE route could be replicated by a simple embedding search. Only ${s.audit.teams} teams played, and the hidden facts sat in a small part of the training data, which the authors say may make the game easy.` },
    { q: `A transcript is flagged if any of ${s.nla.tokens} explanations is flagged. If each explanation is flagged ${pct(d.rows[1].f, 1)} of the time, about how many transcripts are flagged, and what does that show?`,
      a: `${FORMULA.any}: about ${pct(d.rows[1].formula, 1)} (our simulation: ${pct(d.rows[1].sim, 1)}). A tiny per-explanation rate becomes a rate close to the ${pct(s.nla.floor)} line, so the line is a relative yardstick, as the authors say.` },
  ];
}
