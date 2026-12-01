// Lesson 9.19, "What breaks at scale": the single source of truth for every fact and number.
// Facts: the saved files under sources/t9-breaks-at-scale/ (its README.txt says how each was made) and sources/Qwen_Qwen3-8B-config.json.
// tests/check-t9-breaks-at-scale.mjs finds every quote below, word for word, in its saved file and recomputes the counts and the toy.
import { fmtInt, SOURCES as SC } from '../chunking/math.js';
import { CFG, RNG } from '../t2-attention-many-heads/math.js';

export { fmtInt, CFG, RNG };
export const CHECKED = '1 Dec 2026';

// ---- model shapes: layers and heads per layer, each from a config file or a paper ----------------------------------------------
export const GPT2 = { name: 'GPT-2 small', layers: 12, heads: 12 };         // config.json of openai-community/gpt2: n_layer, n_head
export const QWEN = { name: 'Qwen3-8B', layers: CFG.layers, heads: CFG.heads };   // config.json of Qwen3-8B
export const CHIN = { name: 'Chinchilla 70B', layers: 80, heads: 64 };       // Lieberum et al., section 2.1
export const MODELS = [GPT2, QWEN, CHIN];

// numbers the papers print (the test finds each in its saved file)
export const IOI = { heads: 26, classes: 7 };                                // Wang et al.: 26 attention heads grouped into 7 main classes, in GPT-2 small
export const LIEB = { prompts: 128, topNodes: 45, topHeads: 32, topMlps: 13, sharePct: 80 };   // Lieberum et al., section 3.1
export const MMLU = [                                                         // Lieberum et al., Table 1: 5-shot MMLU accuracy (percent), scored by label or by answer text
  { b: 1, label: 25, text: 27 }, { b: 7, label: 26, text: 32 }, { b: 70, label: 68, text: 65 }];

// ---- our arithmetic: how big is the search? -------------------------------------------------------------------------------------
// Edges between heads that go from an earlier layer to a later one (a head cannot feed its own layer), and every way to remove two heads at once.
export function size(m) {
  const n = m.layers * m.heads;
  return { name: m.name, layers: m.layers, perLayer: m.heads, heads: n, edges: (n * n - m.layers * m.heads * m.heads) / 2, pairs: (n * (n - 1)) / 2, sweep: n * LIEB.prompts };
}
export function chinNodes() {
  const heads = CHIN.layers * CHIN.heads, mlps = CHIN.layers, nodes = heads + mlps;
  return { heads, mlps, nodes, shareNodes: LIEB.topNodes / nodes, shareHeads: LIEB.topHeads / heads, comparable: LIEB.topHeads + LIEB.topMlps === LIEB.topNodes };
}
// Forward passes for all direct effects (one per prompt: the logits are a sum of the parts), against one patch per head per prompt.
export const PASSES = { direct: LIEB.prompts };   // direct effects: one forward pass per prompt collects every head (Lieberum et al., section 3.1)

// ---- the toy: how redundancy hides heads from single-head ablation --------------------------------------------------------------
// One job needs strength NEED. A group of r heads shares it; each head draws a strength between LO and LO + SPAN - 1 (tenths of the job).
// Groups whose heads together are too weak are redrawn (a model that cannot do the job would not be studied). We then remove one head at a time.
export const TOY = { need: 10, lo: 3, span: 8, groups: 4000, seed: 7, sizes: [1, 2, 3, 4, 6] };
export function toyRun(r) {
  let x = TOY.seed;
  const next = () => { x = (x * RNG.mul) % RNG.mod; return x; };
  let heads = 0, flagged = 0, hidden = 0, removal = 0, redraws = 0;
  for (let g = 0; g < TOY.groups; g++) {
    let s;
    for (;;) {
      s = Array.from({ length: r }, () => TOY.lo + (next() % TOY.span));
      if (s.reduce((a, b) => a + b, 0) >= TOY.need) break;
      redraws++;
    }
    const tot = s.reduce((a, b) => a + b, 0);
    let f = 0;
    for (const v of s) if (tot - v < TOY.need) f++;
    heads += r; flagged += f; if (f === 0) hidden++;
    let left = tot, k = 0;
    for (const v of s.slice().sort((a, b) => b - a)) { if (left < TOY.need) break; left -= v; k++; }
    removal += k;
  }
  return { r, heads, flagged, flaggedShare: flagged / heads, hiddenShare: hidden / TOY.groups, meanRemoval: removal / TOY.groups, redraws };
}
export function toy() { return TOY.sizes.map(toyRun); }

export function story() {
  const sizes = MODELS.map(size);
  return { sizes, gpt2: sizes[0], qwen: sizes[1], chin: sizes[2], c: chinNodes(), toy: toy(), ioiShare: IOI.heads / sizes[0].heads,
    headsX: sizes[1].heads / sizes[0].heads, edgesX: sizes[1].edges / sizes[0].edges, chinHeadsX: sizes[2].heads / sizes[0].heads, chinPairsX: sizes[2].pairs / sizes[0].pairs,
    mmluJump: MMLU[2].label - MMLU[1].label };
}

// ---- formatting -----------------------------------------------------------------------------------------------------------------
export const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
export const f2 = (x) => x.toFixed(2);
export const times = (x, d = 0) => `${x.toFixed(d)}×`;
export const FORMULA = { edges: 'head pairs across layers = (n² − layers × heads per layer²) / 2, with n = layers × heads per layer', pairs: 'ways to remove two heads = n × (n − 1) / 2', sweep: 'passes = heads × prompts' };
export const EXPR = {
  qwenHeads: `${QWEN.layers} layers × ${QWEN.heads} heads = ${fmtInt(size(QWEN).heads)}`,
  chinHeads: `${CHIN.layers} layers × ${CHIN.heads} heads = ${fmtInt(size(CHIN).heads)}`,
  gpt2Heads: `${GPT2.layers} layers × ${GPT2.heads} heads = ${fmtInt(size(GPT2).heads)}`,
  chinSweep: `${fmtInt(size(CHIN).heads)} heads × ${LIEB.prompts} prompts = ${fmtInt(size(CHIN).sweep)}`,
  chinNodes: `${fmtInt(chinNodes().heads)} heads + ${CHIN.layers} MLPs = ${fmtInt(chinNodes().nodes)}`,
};
export const CMD = { shape: 'config.json: n_layer, n_head' };

// ---- quotes: [text, file under sources/] ----
const T = 't9-breaks-at-scale/', LI = T + 'arxiv-2307.09458.txt', AT = T + 'arxiv-2403.00745.txt', SY = T + 'arxiv-2310.10348.txt', WS = T + 'arxiv-2511.13653.txt',
  HY = T + 'hydra-arxiv-2307.15771.txt', IO = T + 'ioi-arxiv-2211.00593.txt', GA = T + 'gao-arxiv-2406.04093.txt';
export const Q = {
  ioi: ['Our explanation encompasses 26 attention heads grouped into 7 main classes', IO],
  smallModels: ['However, existing analyses are done in small models far from the state of the art.', LI],
  scales: ['the existing techniques of logit attribution, attention pattern visualization, and activation patching naturally scale to Chinchilla', LI],
  layers: ['The model has 80 layers, with 64 attention heads per layer', LI],
  tail: ['We observe that there are a few nodes with moderately high direct effects and a long tail of small direct effects.', LI],
  fortyFive: ['These 45 nodes are comprised of 32 attention heads and 13 MLPs.', LI],
  share: ['Concretely, 45 nodes explain 80% of the summed positive', LI],
  trackOnly: ['Overall the total effect seems to track the direct only somewhat.', LI],
  compensates: ['a downstream node compensates for that change, resulting in a net-zero change', LI],
  emerges: ['it only emerges at scale (and in particular is not present in a 7B-parameter model)', LI],
  rareNote: ['the emergence with scale is likely because multiple-choice questions are rare in the training data, rather than the task being inherently challenging for neural networks to learn.', LI],
  lacks: ['This suggests that Chinchilla 7B lacks the ability to perform the required symbol manipulation, while still possessing some of the relevant knowledge.', LI],
  onlyBig: ['Only the 70B model is able to perform well in the standard setting.', LI],
  tableRow: ['Model Size Label Text 1B 25% 27% 7B 26% 32% 70B 68% 65%', LI],
  messy: ['the specific features used to implement them can be quite messy in their semantics', LI],
  noisy: ['we also find the results relatively noisy and at times contradictory, highlighting the need for more research into improved tools and methods', LI],
  labour: ['as research of this kind is labour intensive', LI],
  hydra: ['ablations of one attention layer of a language model cause another layer to compensate (which we term the Hydra effect)', HY],
  repair: ['LLMs exhibit not just redundancy but actively self-repairing computations.', HY],
  sweepCost: ['applying it exhaustively requires a sweep with cost scaling linearly in the number of model components, which can be prohibitively expensive for SoTA Large Language Models (LLMs)', AT],
  millions: ['each intervention requires a separate forward pass, and so the number of forward passes can easily climb into the millions or billions', AT],
  falseNeg: ['find two classes of failure modes of AtP which lead to significant false negatives', AT],
  twoPasses: ['requiring just two forward passes and a backward pass', SY],
  weakCorr: ['Surprisingly, we find a fairly weak correlation between activation and attribution patching scores', SY],
  docstring: ['We use the docstring task as a case study due to the small model size used.', SY],
  manual: ['almost all previous work has been limited to relatively small models since manually applying mechanistic interpretability methods has not currently scaled to end-to-end circuits in larger models', SY],
  saeBig: ['Since language models learn many concepts, autoencoders need to be very large to recover all relevant features.', GA],
  saeGpt4: ['we train a 16 million latent autoencoder on GPT-4 activations for 40 billion tokens', GA],
  sparseWhy: ['We train models to have more understandable circuits by constraining most of their weights to be zeros', WS],
  sparseTrade: ['making weights sparser trades off capability for interpretability, and scaling model size improves the capability-interpretability frontier', WS],
  sparseLimit: ['scaling sparse models beyond tens of millions of nonzero parameters while preserving interpretability remains a challenge', WS],
  sparseDense: ['we show preliminary results suggesting our method can also be adapted to explain existing dense models', WS],
};
export const say = (k) => Q[k][0];

export const SOURCES = {
  lieberum: { label: 'Lieberum et al., Does Circuit Analysis Interpretability Scale? Evidence from Multiple Choice Capabilities in Chinchilla (arXiv 2307.09458, v3)', url: 'https://arxiv.org/abs/2307.09458' },
  atp: { label: 'Kramár et al., AtP*: An efficient and scalable method for localizing LLM behaviour to components (arXiv 2403.00745)', url: 'https://arxiv.org/abs/2403.00745' },
  syed: { label: 'Syed, Rager, Conmy, Attribution Patching Outperforms Automated Circuit Discovery (arXiv 2310.10348, v2)', url: 'https://arxiv.org/abs/2310.10348' },
  hydra: { label: 'McGrath et al., The Hydra Effect: Emergent Self-repair in Language Model Computations (arXiv 2307.15771)', url: 'https://arxiv.org/abs/2307.15771' },
  ioi: { label: 'Wang et al., Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small (arXiv 2211.00593)', url: 'https://arxiv.org/abs/2211.00593' },
  saeScale: { label: 'Gao et al., Scaling and evaluating sparse autoencoders (arXiv 2406.04093)', url: 'https://arxiv.org/abs/2406.04093' },
  sparse: { label: 'Gao et al., Weight-sparse transformers have interpretable circuits (arXiv 2511.13653)', url: 'https://arxiv.org/abs/2511.13653' },
  gpt2Config: { label: 'Hugging Face, openai-community/gpt2 config.json (commit 607a30d783dfa663caf39e06633721c8d4cfcd7e)', url: 'https://huggingface.co/openai-community/gpt2/blob/607a30d783dfa663caf39e06633721c8d4cfcd7e/config.json' },
  qwen3Config: SC.qwen3Config,
};

export const WORK = {
  lead: 'Use this when someone shows you a circuit found in a large model, or when you plan to search for one yourself.',
  rows: [
    { want: 'Size the search before you start.', do: 'Count layers, heads and prompts, then count the forward passes your plan needs: one patch per head per prompt, or one pass for direct effects.', check: 'If the count is in the millions, plan a cheap first screen and a real patch only on its shortlist.' },
    { want: 'Screen cheaply, confirm exactly.', do: 'Rank components with direct effects or with attribution patching, then run real activation patching on the top of the list.', check: 'Compare the cheap score with the real one on a sample; a weak match means the screen can miss parts.' },
    { want: 'Test for backups before you trust a negative.', do: 'Ablate groups of heads that look alike, not only single heads, and watch whether later components make up the difference.', check: 'A head that scores zero on one ablation may still matter; say "not found by single ablation", not "not used".' },
    { want: 'Report the setup beside the claim.', do: 'Name the model, the task, the prompt set, the ablation kind and how much of the effect the circuit covers.', check: 'Someone else could rerun it on the same prompts and see the same numbers.' },
  ],
};

export const DEEPER = [
  { title: 'Does Circuit Analysis Interpretability Scale?', url: SOURCES.lieberum.url, why: 'The case study behind this lesson: logit attribution, attention patterns and activation patching run on a very large model, with honest notes on what stayed messy.' },
  { title: 'AtP*: an efficient and scalable method for localizing LLM behaviour to components', url: SOURCES.atp.url, why: 'What a fast approximation to patching gets wrong, how its two failure modes were fixed, and how to bound what is still missed.' },
  { title: 'The Hydra Effect', url: SOURCES.hydra.url, why: 'Where the idea of self-repair comes from, with the ablation protocol that shows another layer taking over.' },
  { title: 'Weight-sparse transformers have interpretable circuits', url: SOURCES.sparse.url, why: 'A different answer to scale: train the model so its circuits are small, and measure what that costs in capability.' },
];

export function quiz() {
  const s = story(), g = s.gpt2, qn = s.qwen, c = s.c, t6 = s.toy[4], t1 = s.toy[0];
  return [
    { q: 'Why can you see the direct effect of every head in one forward pass, when a patching sweep needs one pass per head?',
      a: 'At a fixed normalisation scale the final logits are a sum of the parts, so each part\'s direct push on the logits can be read off from one run (Lieberum et al.). A patch changes one part and lets everything after it react, so it needs its own run.' },
    { q: `Qwen3-8B has ${fmtInt(qn.heads)} query heads and GPT-2 small has ${fmtInt(g.heads)}. By how much does the number of head-to-head edges grow?`,
      a: `${times(s.edgesX)} (${fmtInt(g.edges)} against ${fmtInt(qn.edges)}), while the head count grows ${times(s.headsX)} (our arithmetic). Pairs of parts grow with the square of the parts.` },
    { q: `In our toy, groups of ${fmtInt(t6.r)} interchangeable heads share one job. What does single-head ablation flag, and how many heads must be removed together to break a group on average?`,
      a: `It flags ${pct(t6.flaggedShare)} of the heads (against ${pct(t1.flaggedShare, 0)} when one head does the job alone), and ${f2(t6.meanRemoval)} heads must go together on average (our toy, not a measurement of any model).` },
    { q: `Forty-five nodes explain ${fmtInt(LIEB.sharePct)}% of the summed positive direct effect in Chinchilla 70B. Why is that not a finished circuit?`,
      a: 'Direct effect is not total effect: the paper found the total effect tracks the direct one only somewhat, and a node patched out can be made up for downstream. The 80% also counts only positive direct effects, on one task and one prompt set.' },
    { q: 'What do AtP* and the edge attribution paper tell you about using a cheap approximation to patching?',
      a: 'It is cheaper than patching every part, but it can give false negatives and agrees only weakly with real patching in a case the authors checked. Use it to build a shortlist, then confirm with real patching.' },
  ];
}
