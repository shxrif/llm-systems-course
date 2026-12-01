// Lesson 9.19a: transcoders and attribution graphs. Every fact comes from ./math.js; no number is typed here
// (tests/check-t9-transcoders-attribution.mjs fails if one is).
import {
  story, quiz, say, FORMULA, CMD, EXPR, SOURCES, CHECKED, WORK, DEEPER, PAPER, fmtInt, f2, f3, pct, sg, sg3,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const q = (k) => esc(say(k));
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const F = s.focus, T = s.tokens;
const differ = T.find((g) => g.top !== g.topNoErr);
const pair = (g) => `${sg(g.abl.repl)} | ${sg(g.abl.real)}`;

const steps = [
  {
    short: 'The gap', chapter: 'problem', title: 'A graph where every arrow has a number',
    body: [
      `<p>Lesson 9.12 gave you features: directions in a layer that a sparse autoencoder (SAE) finds. Lessons 9.14 and 9.15 traced which heads and paths carry an effect. This lesson joins the two. The aim is a graph for one prompt: the tokens on one side, the predicted next token on the other, features in between, and a number on every arrow.</p>`,
      `<p>The obstacle is the MLP, the feed-forward block in each layer. An SAE feature before an MLP and one after it are tied together through that block. The Dunefsky paper gives the reason: SAE features are often interpretable, but "${q('dunDense')}". So, in their words, linking one before an MLP to one after it "${q('dunInfeasible')}"</p>`,
      `<p>Anthropic's circuit-tracing papers get past this with a transcoder variant, and report what they found in a production model, Claude 3.5 Haiku. For a prompt asking for the capital of the state containing Dallas, the model goes Dallas, then Texas, then Austin. The methods paper's summary of its companion paper says of the middle step: "${q('dallas')}" This lesson covers the machinery behind such a picture, and where it stops working.</p>`,
    ],
    callout: { kind: 'insight', text: 'To draw feature-to-feature arrows you need a way to cross the MLP that gives one number per link.' },
    changes: [['+', 'a number on every arrow']], metrics: chips('one prompt', 'the MLP in between', 'a graph with numbers'),
    scene: () => textCard('The gap in a feature graph', [
      'SAE feature before an MLP',
      'many neurons and a nonlinearity',
      'SAE feature after the MLP',
      'no single number links them',
    ], 'a nonlinear block in between'),
  },
  {
    short: 'Transcoder', chapter: 'concept', title: 'A transcoder imitates one MLP',
    body: [
      `<p>A <b>transcoder</b> is a small sparse network trained to imitate one MLP. It reads the same input the MLP reads and predicts the same output, as a sum of a few feature directions. The Dunefsky paper: "${q('dunTrans')}" Their figure caption gives the difference from an SAE in one line: "${q('dunFig')}"</p>`,
      `<p>Each feature has an <b>encoder vector</b> (it decides how much the feature fires on this input) and a <b>decoder vector</b> (what the feature adds to the output). In one line: ${raw(FORMULA.tc)}.</p>`,
      `<p>Our toy: a model with a residual width of ${s.d}, two MLPs with ${s.hidden} hidden units each and ${s.vocab} tokens. Each MLP gets a transcoder of ${s.feats} features. Our shortcut: the encoder directions are random and only the decoders are fitted, by least squares on ${s.fitN} inputs. This is not a trained sparse transcoder: about ${f2(s.fit[0].active)} of the ${s.feats} features are on per input, where a trained sparse transcoder would have far fewer on (our reading). It does have the property we need, which is that it is imperfect. On the fitting inputs it leaves ${pct(s.fit[0].unexplained)} of the first MLP's output (by squared size) unexplained, and ${pct(s.fit[1].unexplained)} of the second's (our arithmetic).</p>`,
    ],
    callout: { kind: 'tip', text: 'An SAE reads one place in the model. A transcoder reads what the MLP reads and writes what the MLP writes.' },
    changes: [['+', `${s.feats} features per MLP`]], metrics: chips('replaces an MLP', `${s.feats} features per layer`, 'a sparse sum'),
    scene: () => tableCard('Our toy transcoders', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['features per layer', String(s.feats)],
      ['features on per input', f2(s.fit[0].active)],
      ['layer 1 output not rebuilt', pct(s.fit[0].unexplained)],
      ['layer 2 output not rebuilt', pct(s.fit[1].unexplained)],
    ], 'imperfect on purpose', 2),
  },
  {
    short: 'One product', chapter: 'concept', title: 'A link becomes one multiplication',
    body: [
      `<p>A transcoder feature writes a fixed direction (its decoder vector) into the stream. A feature in the next layer reads a fixed direction (its encoder vector). So the link from one to the other is the activation of the first times the match between the two directions: ${raw(FORMULA.edge)}.</p>`,
      `<p>The match is a property of the weights; it is the same on every prompt. Only the activation changes with the prompt. The Dunefsky authors write that, to their knowledge, the transcoder-based method "${q('dunInvariant')}". That is their claim. In a real model the path from one feature to the next can also run through attention heads. The Dunefsky paper has a section on that, and the methods paper keeps the paths that attention heads copy between positions while holding the attention patterns fixed (our toy has no attention).</p>`,
      `<p>With an SAE, the paper says, the standard tool is "${q('dunPatch')}", so it tells you about one input at a time. Here the weight part can be read once, and the activation part prompt by prompt.</p>`,
    ],
    callout: { kind: 'insight', text: 'Weight: fixed. Activation: depends on the prompt. An edge is their product.' },
    changes: [['+', 'edge = activation × fixed weight']], metrics: chips('between two features', 'one dot product', 'a number per link'),
    scene: () => textCard('One edge', [
      'source feature fires: its activation',
      'decoder vector goes into the stream',
      'target encoder vector reads it',
      'edge = activation × dot product',
    ], 'weight fixed, activation varies'),
  },
  {
    short: 'Vs SAEs', chapter: 'concept', title: 'Is a transcoder as readable as an SAE?',
    body: [
      `<p>The Dunefsky authors checked on small models. First a blind test of readability. In the paper, "${q('dunShuffle')}", and the examples were shown without saying which kind each feature was. In their words, "${q('dunBlindSetup')}". Counts of interpretable, maybe and uninterpretable features out of ${PAPER.blind.n}: transcoder ${PAPER.blind.tc.join(', ')}, SAE ${PAPER.blind.sae.join(', ')}. The results, they write, "${q('dunBlind')}"</p>`,
      `<p>Second, the trade-off between sparsity and accuracy, measured on GPT2-small, Pythia-410M and Pythia-1.4B and evaluated on ${PAPER.tokensM} million tokens of OpenWebText: "${q('dunPareto')}" One caveat is theirs: "${q('dunHyper')}", so another setting might favour SAEs.</p>`,
      `<p>Our reading: the authors rated the features themselves, on small models, and the score says transcoders are not worse. It does not say a transcoder feature is the thing the model uses. The paper is open about its limits: "${q('dunApprox')}" and "${q('dunFew')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'Equal readability and equal fidelity to an SAE is a reason to try transcoders, not proof that their features are the model\'s own.' },
    changes: [['~', 'as readable as an SAE (small models)']], metrics: chips(`Pythia-410M, layer ${PAPER.blind.layer}`, `${PAPER.blind.n} features each`, 'about equal'),
    scene: () => tableCard(`Blind test, ${PAPER.blind.n} features each`, [['rating', 14, 'start'], ['transcoder', 280, 'end'], ['SAE', 406, 'end']], [
      ['interpretable', String(PAPER.blind.tc[0]), String(PAPER.blind.sae[0])],
      ['maybe', String(PAPER.blind.tc[1]), String(PAPER.blind.sae[1])],
      ['uninterpretable', String(PAPER.blind.tc[2]), String(PAPER.blind.sae[2])],
    ], 'about as readable', 0),
  },
  {
    short: 'Replacement', chapter: 'concept', title: 'Replace every MLP and check the output',
    body: [
      `<p>Anthropic's team uses a variant, the <b>cross-layer transcoder</b> (CLT): "${q('cltRead')}". They say this "${q('cltSimple')}". Our reading: one feature can stand for work that would otherwise be split over several layers.</p>`,
      `<p>Swap a CLT in for every MLP and you have a <b>replacement model</b>. It is an approximation, and its authors say how good: "${q('cltMatch')}". So on such prompts the replacement agrees with the original on the next token about half the time. That model is "${q('smallModel')}". It is not the production model.</p>`,
      `<p>Training is not cheap. The methods paper estimates roughly ${PAPER.cost.small.hours} H100 hours for Gemma 2 2B (a CLT with ${PAPER.cost.small.feats} million features, ${PAPER.cost.small.tokens} billion training tokens) and roughly ${fmtInt(PAPER.cost.big.hours)} H100 hours for Gemma 2 9B (${PAPER.cost.big.feats} million features, ${PAPER.cost.big.tokens} billion tokens), both at ${PAPER.cost.eff}% flops efficiency (flops are arithmetic operations; an H100 hour is one hour on one H100 graphics chip, a GPU). These are estimates from counted operations, not measured runs.</p>`,
    ],
    callout: { kind: 'insight', text: 'A replacement model is a second model that you study as a stand-in for the first.' },
    changes: [['+', 'every MLP replaced by a CLT']], metrics: chips('all layers at once', `est. ${fmtInt(PAPER.cost.big.hours)} H100 hours`, `${PAPER.cltMatchPct}% next-token match`),
    scene: () => tableCard('Replacement model (paper)', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['model studied', `${PAPER.cltLayers} layers`],
      ['next-token match', `${PAPER.cltMatchPct}%`],
      ['Gemma 2 2B, estimate', `${PAPER.cost.small.hours} H100 hours`],
      ['Gemma 2 9B, estimate', `${fmtInt(PAPER.cost.big.hours)} H100 hours`],
    ], 'half the time', 1),
  },
  {
    short: 'Local model', chapter: 'concept', title: 'One prompt: freeze attention, add the error back',
    body: [
      `<p>For one prompt the authors build a <b>local replacement model</b>. They keep the original's attention patterns and normalisation numbers for that prompt ("${q('freeze')}") and add back the part the CLT missed. The authors list three changes that turn the CLT into this local model. The third reads: "${q('localErr')}". Then "${q('localExact')}"</p>`,
      `<p>That match is by construction. It does not mean the two models work the same way: the authors compare it to a Taylor approximation, where, they write, "${q('taylor')}"</p>`,
      `<p>Our toy has one position and no attention, so there is nothing to freeze; the error term is the part we can show. Without error nodes the replacement model picks a different top token for ${s.differ} of ${s.vocab} tokens (token ${differ.t}: token ${differ.topNoErr} instead of token ${differ.top}). The error is ${f2(s.relMin)} to ${f2(s.relMax)} of the true MLP output by vector length, yet it carries only ${pct(s.shareMin)} to ${pct(s.shareMax)} of the absolute edge weight into the top logit. The token that flips is the one with the largest share (our arithmetic).</p>`,
    ],
    callout: { kind: 'warn', text: 'The error term makes the graph exact for this prompt. It does not make the mechanism the same.' },
    changes: [['+', 'error added back per layer']], metrics: chips('per prompt', `error ${f2(s.relMin)} to ${f2(s.relMax)}`, 'exact match, by design'),
    scene: () => tableCard('Toy: top token with and without error', [['token', 14, 'start'], ['real', 170, 'end'], ['no error', 290, 'end'], ['error share', 406, 'end']],
      T.map((g) => [String(g.t), String(g.top), String(g.topNoErr), pct(g.errShare)]), 'one token flips', T.indexOf(differ)),
  },
  {
    short: 'The graph', chapter: 'concept', title: 'Four kinds of node, edges that add up',
    body: [
      `<p>The methods paper: "${q('nodes')}" Output nodes are the candidate next tokens ("${q('outputs')}"). Intermediate nodes are the active CLT features at each token position. Input nodes are the token embeddings. The fourth kind, error nodes, "${q('errNodes')}" They are the leftover: error nodes "${q('errPop')}".</p>`,
      `<p>Each edge is ${raw(FORMULA.edge)}, now computed with the frozen attention. "${q('linear')}" The reason, in the authors' words: "${q('bridge')}" So ${raw(FORMULA.pre)}.</p>`,
      `<p>We checked this in the toy. For every token and every layer-2 feature, the embedding edge, the layer-1 feature edges and the layer-1 error edge sum to the feature's pre-activation (its input number before the activation function is applied), and the edges into the top logit sum to the logit, both to rounding (our arithmetic). It holds for the replacement model. What the graph leaves out is stated plainly: "${q('qkOv')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'Freezing attention and replacing the MLP nonlinearity leaves a linear step between features, so each edge is a share of an exact sum.' },
    changes: [['+', 'edges sum to the pre-activation']], metrics: chips('per prompt', 'linear, per prompt', 'exact sums'),
    scene: () => textCard('Nodes in an attribution graph', [
      'output: the likely next tokens',
      'features: the active ones, each position',
      'inputs: the token embeddings',
      'errors: what the dictionary missed',
    ], 'errors have no inputs'),
  },
  {
    short: 'One token', chapter: 'concept', title: 'Reading one graph in the toy',
    body: [
      `<p>Take input token ${F.t} (the toy's tokens are only numbered), the token whose check in step ten is hardest (chosen by that rule, not by looks). The real model's top output is token ${F.top}, with logit ${f3(F.logit)}. Its graph has ${F.n} edges into that logit. Grouped, ${EXPR.logit}. The four groups come to ${sg3(F.groups.emb)}, ${sg3(F.groups.l1)}, ${sg3(F.groups.l2)} and ${sg3(F.groups.err)}, which add to ${f3(F.sum)} (the parts are rounded, so they can miss by a digit).</p>`,
      `<p>Our reading: the embedding and layer-2 features carry this logit, and the layer-1 features net out near zero. That is a sum of larger edges of both signs, not an absence of edges. The biggest positive layer-1 edge is feature ${F.abl.feat} at ${sg3(F.abl.direct)}, and the smaller negative layer-1 edges cancel it. Read alone, that one edge would overstate what layer 1 does here. A net effect and an edge are different things.</p>`,
      `<p>Across the ${s.vocab} tokens the toy graphs have ${s.edgesMin} to ${s.edgesMax} edges into the top logit. A real graph has features at every position and layer, far more than anyone can read, so real graphs are pruned (next step).</p>`,
    ],
    callout: { kind: 'tip', text: 'Read edges as shares of a sum. A large edge can be cancelled by others.' },
    changes: [['+', `${F.n} edges, one sum`]], metrics: chips('one token', `${F.n} edges`, `sum ${f3(F.sum)}`),
    scene: () => tableCard(`Edges into the top logit, token ${F.t}`, [['group', 14, 'start'], ['sum of edges', 406, 'end']], [
      ['embedding', sg3(F.groups.emb)],
      ['layer-1 features', sg3(F.groups.l1)],
      ['layer-2 features', sg3(F.groups.l2)],
      ['error nodes', sg3(F.groups.err)],
      ['logit', f3(F.sum)],
    ], 'they add to the logit', 4),
  },
  {
    short: 'Pruning', chapter: 'concept', title: 'Too many arrows: pruning',
    body: [
      `<p>A graph for a real prompt has far too many nodes to read. The methods paper prunes it to the nodes and edges that matter most for the output, and reports: "${q('prune')}" Here completeness is the methods paper's score, which "${q('completeness')}"</p>`,
      `<p>Our toy rule is simpler than theirs: ${CMD.prune}. Per token that keeps ${s.keptMin} to ${s.keptMax} of ${s.edgesMin} to ${s.edgesMax} edges; token ${F.t} keeps ${F.kept} of ${F.n}. It is our rule, chosen to show the idea, not the paper's.</p>`,
      `<p>Pruning has a price. Whatever is cut cannot be read, and the authors say even the unpruned picture is partial: "${q('partial')}".</p>`,
    ],
    callout: { kind: 'warn', text: 'A pruned graph shows the biggest edges, not everything. State the pruning rule next to the graph.' },
    changes: [['-', `${F.n} edges → ${F.kept} (toy, token ${F.t})`]], metrics: chips('on a built graph', `keep ${s.keepPct}% of the weight`, `${F.kept} of ${F.n} edges`),
    scene: () => barsCard(`Token ${F.t}, edges (toy)`, [
      { label: 'all edges', v: F.n, text: String(F.n), color: COL.mixed },
      { label: 'kept', v: F.kept, text: String(F.kept), color: COL.hit },
    ], `keep ${s.keepPct}% of the weight`),
  },
  {
    short: 'Intervene', chapter: 'concept', title: 'Test an arrow in the model itself',
    body: [
      `<p>The graph is about the replacement model, so it needs a check against the real one. The methods paper: "${q('validate')}"</p>`,
      `<p>Our toy version. For each token, take the layer-1 feature with the biggest positive edge into the top logit and remove its contribution from the stream. The <b>graph's answer</b> reruns the replacement model with the error nodes held at their old values; the <b>model's answer</b> reruns the real MLPs. Signs agree for ${s.signs} of ${s.vocab} tokens: every removal lowers the logit. Sizes differ: ${EXPR.gap} averages ${f3(s.meanGap)}, and is ${f3(s.maxGap)} for token ${F.t}, where the graph says ${sg3(F.abl.repl)} and the model does ${sg3(F.abl.real)} (our arithmetic).</p>`,
      `<p>Our reading: the graph keeps the error node fixed, while the real MLP responds to its changed input. The companion paper's rule: "${q('confidence')}" The methods paper adds limits: "${q('coarse')}" It also warns that a replacement model can reconstruct activations well and still use other routes: "${q('mechFaith')}".</p>`,
    ],
    callout: { kind: 'insight', text: 'Agreement in sign is easy. Agreement in size is the real test of an arrow.' },
    changes: [['~', `signs agree ${s.signs} of ${s.vocab}, sizes do not`]], metrics: chips('real model', `gap ${f3(s.maxGap)} at worst`, `${s.signs} of ${s.vocab} signs agree`),
    scene: () => tableCard('Remove one feature: graph | model', [['token', 14, 'start'], ['graph says', 250, 'end'], ['model does', 406, 'end']],
      T.map((g) => [String(g.t), sg(g.abl.repl), sg(g.abl.real)]), `widest gap at token ${F.t}`, T.indexOf(F)),
  },
  {
    short: 'Failures', chapter: 'concept', title: 'Where graphs fail',
    body: [
      `<p><b>Attention is frozen.</b> The graph shows what moved between positions, not why. The methods paper gives a case: "${q('sally')}" Their method on that prompt misses the induction story. The Dunefsky paper has the same limit: it "${q('dunAttn')}"</p>`,
      `<p><b>Error nodes can hide the story:</b> "${q('errObscure')}" <b>Features that stayed off do not appear:</b> "${q('inactive')}" Our reading: circuits where one feature switches another off are therefore hard to see.</p>`,
      `<p><b>It often does not work.</b> The companion paper, on Claude 3.5 Haiku: "${q('quarter')}", and "${q('smallFraction')}". The same paper says that when it works, "${q('hours')}". Our reading: the case studies in the papers are the prompts where it worked.</p>`,
    ],
    callout: { kind: 'warn', text: 'A clean graph is a result about that prompt and that replacement model. Count the prompts that gave nothing.' },
    changes: [['-', 'attention, inactive features and error nodes are blind spots']], metrics: chips('a production model', 'often no clear answer', 'partial pictures'),
    scene: () => textCard('Known blind spots', [
      'attention patterns are frozen',
      'error nodes can hide the answer',
      'features that stay off do not show',
      'same output is not same mechanism',
    ], 'frozen attention hides the why'),
  },
  {
    short: 'Result', chapter: 'result', title: 'What a graph is evidence for',
    body: [
      `<p>A transcoder lets you cross an MLP with one number per link. A cross-layer transcoder, frozen attention and an error term turn that into a graph for one prompt in which edges add up exactly. The graph is a hypothesis about a replacement model, tested by interventions in the real one.</p>`,
      `<p>Four questions to ask of any graph. How large are the error nodes? (The methods paper's completeness score measures this, as defined in step nine.) Did interventions in the real model match the predicted sizes? (The methods paper calls this mechanistic faithfulness.) What did pruning cut? How many prompts failed to give a graph?</p>`,
      `<p>Next: what interpretability has actually been used for on frontier models, and what not yet (lesson 9.20).</p>`,
    ],
    callout: { kind: 'tip', text: 'Ask for the error share, the intervention sizes, the pruning rule and the failed prompts.' },
    changes: [['+', 'a graph is a hypothesis, then a test']], metrics: chips('per prompt', 'error, pruning, checks', 'a testable claim'),
    scene: () => textCard('Before you trust a graph', [
      'what was frozen and replaced',
      'how big the error nodes are',
      'which arrows were tested in the model',
      'how many prompts gave nothing',
    ], 'ask for the failures'),
  },
];

export const lesson = {
  id: 't9-transcoders-attribution', number: '9.19a', track: 'Track 9: Interpretability', section: 'Lessons',
  title: 'Transcoders and attribution graphs',
  summary: 'How a transcoder lets you put a number on a link between features across an MLP, how an attribution graph is built from those links for one prompt, and where it fails, shown on a toy you can run.',
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '9.20 What it has been used for', nextHref: '#/9.20/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What a transcoder is, and what an edge is', step: 3 },
    { text: 'The local model and the error node', step: 6 },
    { text: 'How a graph is checked in the real model', step: 10 },
    { text: 'Where graphs fail', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t9-transcoders-attribution.py', import.meta.url), 'A small model with two MLPs, a fitted transcoder for each, and one attribution graph per token: the error nodes, the edge sums, the pruning and the check by removing one feature. Change the seed, the number of features or the pruning share and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t9-transcoders-attribution/math.js'),
  },
};
