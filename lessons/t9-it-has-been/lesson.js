// Lesson 9.20: what interpretability has been used for. Every fact comes from ./math.js; no number is typed here
// (tests/check-t9-it-has-been.mjs fails if one is).
import {
  story, quiz, say, FORMULA, EXPR, LEDGER, SOURCES, CHECKED, WORK, DEEPER, DEMO, fmtInt, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), d = s.demo, big = s.sizes[2];
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const q = (k) => esc(say(k));
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });

const steps = [
  {
    short: 'The question', chapter: 'problem', title: 'What does "it has been used" mean?',
    body: [
      `<p>Earlier lessons built the tools on small models: GPT-2, toy dictionaries, a few attention heads. This lesson asks what those ideas have done on large production models, and what they have not done yet. We read five published uses. For each one we write down what was done to the model, how the claim was checked, and what the authors say it cannot do.</p>`,
      `<p>We sort each claim into one of three levels. <b>Read</b>: a tool shows something inside the model, such as a feature or a graph. <b>Intervene</b>: someone changes the inside and the output moves the way the reading predicted (lessons 9.6 and 9.14). <b>Decide</b>: the reading is used to find a fault or to choose what to do next. A reading shows a link. An edit shows cause. A decision is where the tool earns its place.</p>`,
      `<p>One limit applies to all five: the large models are not public, so you cannot rerun any of these studies. The paper that trained dictionaries on GPT-4 releases code and dictionaries only for open models (its words: "${q('gaoRelease')}"). Three of the sources are reports from the interpretability team of the lab that built the models, not peer-reviewed papers. We name the model next to every number. The numbers are the authors', except where we write "our arithmetic".</p>`,
    ],
    callout: { kind: 'insight', text: 'A reading shows a link. An edit shows cause. A decision shows use.' },
    changes: [['+', 'three levels: read, intervene, decide']], metrics: chips('five published uses', 'no GPU run by us', 'a ledger of claims'),
    scene: () => textCard('Three levels of claim', [
      'read: a tool shows something inside',
      'intervene: change it, the output moves',
      'decide: the reading changes an action',
      'we ask which level each use reached',
    ], 'read, intervene, decide'),
  },
  {
    short: 'Features', chapter: 'concept', title: 'Features at scale: Claude 3 Sonnet',
    body: [
      `<p>The first use is the sparse autoencoder (lesson 9.12) at large size. Templeton et al. trained three dictionaries on one layer of Claude 3 Sonnet: the residual stream (lesson 9.8) halfway through the model. "${q('sonSizes')}" The paper reports that "${q('sonActive')}", and the rebuild explained at least ${pct(s.varExplained)} of the variance of the activations.</p>`,
      `<p>Each feature was named from the texts where it fires. A feature for the Golden Gate Bridge was then tested by force: "${q('sonSteer')}" The labels came from texts where a feature is active, and the clamp was applied elsewhere. The authors say the effect fits the label "${q('sonFits')}" Our reading: this clamp-and-compare test, not the list of features, is what turns the result into a claim about cause.</p>`,
      `<p>The paper also lists features for deception, sycophancy and dangerous content. It adds a warning we repeat: "${q('sonCaution')}" The existence of a feature is a reading, not a behaviour.</p>`,
    ],
    callout: { kind: 'insight', text: 'Our reading: forcing a feature on and seeing the named behaviour is the evidence. The feature list alone is not.' },
    changes: [['+', `${big.m}M features on one layer`], ['+', `clamp at ${s.steerMult}× the maximum`]], metrics: chips('one middle layer', `${fmtInt(big.n)} features`, 'features, steered'),
    scene: () => tableCard('Three dictionaries on Claude 3 Sonnet', [['size', 14, 'start'], ['features', 250, 'end'], ['never fire', 406, 'end']],
      s.sizes.map((z) => [`${z.m}M`, fmtInt(z.n), pct(z.dead)]), 'three sizes, one layer'),
  },
  {
    short: 'What it holds', chapter: 'concept', title: 'How much of the model a dictionary holds',
    body: [
      `<p>A big dictionary is not a complete one. Dead features are ones that never fire on a sample. They took most of the largest dictionary: "${q('sonDead')}" Our arithmetic: ${EXPR.alive}, which agrees with the paper's note: "${q('sonAlive')}". The rebuild explained at least ${pct(s.varExplained)} of the variance, so at most ${pct(s.unexplained)} of it was left over.</p>`,
      `<p>Variance is one number about the activations. The test that matters puts the rebuilt activations back into the model. Gao et al. did this on GPT-4: "${q('gaoTrain')}" Their techniques kept dead latents low: "${q('gaoDead')}" But the swap still cost a lot: "${q('gaoLoss')}"</p>`,
      `<p>Our arithmetic on that last sentence: in loss terms, putting the dictionary in throws away ${pct(s.gpt4.lost)} of GPT-4's pretraining compute. A dictionary can explain most of the variance and still damage the model.</p>`,
    ],
    callout: { kind: 'warn', text: 'Rebuild error is a cost, not a footnote. Always ask how the model does when the rebuild is put back.' },
    changes: [['-', `${pct(big.dead)} of the ${big.m}M features never fire`], ['-', `loss as if ${pct(s.gpt4.lost)} of compute were gone`]], metrics: chips('dictionary vs model', `${pct(s.gpt4.lost)} of compute lost`, `${pct(s.unexplained)} variance left over`),
    scene: () => barsCard('Dead features (different recipes)', [
      ...s.sizes.map((z) => ({ label: `${z.m}M, Sonnet`, v: z.dead, text: pct(z.dead), color: COL.mixed })),
      { label: `${s.gpt4.latentsM}M, GPT-4`, v: s.gpt4.dead, text: pct(s.gpt4.dead), color: COL.own },
    ], 'bigger, more dead'),
  },
  {
    short: 'Graphs', chapter: 'concept', title: 'Attribution graphs on Claude 3.5 Haiku',
    body: [
      `<p>The second use traces how a model gets from one prompt to one answer. Lindsey et al. build a replacement model that swaps the MLP neurons for sparse features (lesson 9.19a gives the detail). "${q('bioClt')}" For one prompt this gives an attribution graph: features as nodes, influence between them as edges. The authors call it a source of ideas: "${q('bioHyp')}"</p>`,
      `<p>First example, with an edit. On a prompt about the capital of the state containing Dallas, the authors report that "${q('bioTwo')}", with a Texas step in the middle. The swap is done "${q('bioSwap')}" and by turning on California features taken from a prompt about Oakland. The paper reports: "${q('bioSwapOut')}" Sacramento, the capital of California.</p>`,
      `<p>Second example, poems. The model seems to pick the rhyme word before it writes the line: "${q('bioPlan')}" And an edit works here too: "${q('bioEdit')}" Both are claims about particular examples: "${q('bioSpecific')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'The graph says where to edit. The edit in the real model is the test.' },
    changes: [['+', `${s.bio.featuresM} million replacement features`], ['~', 'claims backed by edits, on chosen prompts']], metrics: chips('chosen prompts', `${s.bio.featuresM}M features`, 'graph, then edit'),
    scene: () => textCard('Two-hop example, Claude 3.5 Haiku', [
      'the graph shows a middle step: Texas',
      'normal answer: Austin',
      'edit the middle step to California',
      'the answer becomes Sacramento',
    ], 'graph, then edit'),
  },
  {
    short: 'Where it fails', chapter: 'concept', title: 'Where graphs give nothing',
    body: [
      `<p>The same paper says how often this works: "${q('bioQuarter')}" Our arithmetic: about ${pct(s.bio.none)} of the prompts gave no satisfying insight. The authors add that the figure is hard to pin down ("${q('bioQuantify')}"). The published examples are the successes, and the authors say so: "${q('bioBiased')}"</p>`,
      `<p>The paper lists where the method fails. Length: "${q('bioLong')}" Long reasoning: "${q('bioLose')}" Attention: "${q('bioAttn')}" Even a graph that works costs a person's time. For a graph ten times the size of the paper's pruned ones, with no labels: "${q('bioHour')}"</p>`,
      `<p>Our reading: a method that explains about one prompt in four, on short prompts, shows that a model can do something a certain way. It does not yet show that the model usually does it that way, or that it does nothing else on the side.</p>`,
    ],
    callout: { kind: 'warn', text: 'Published case studies are the cases where the method worked. Ask for the failure rate.' },
    changes: [['-', `${pct(s.bio.none)} of prompts: no insight`]], metrics: chips('short prompts', 'an hour per big graph', `${pct(s.bio.quarter)} of prompts`),
    scene: () => barsCard('Prompts the authors tried (about)', [
      { label: 'insight', v: s.bio.quarter, text: pct(s.bio.quarter), color: COL.hit },
      { label: 'no insight', v: s.bio.none, text: pct(s.bio.none), color: COL.changed },
    ], 'one in four'),
  },
  {
    short: 'An audit', chapter: 'concept', title: 'An audit with a known answer',
    body: [
      `<p>The third use asks whether tools can find a hidden problem. Marks et al. trained a model with a hidden goal. It was first trained on text stating that reward models make mistakes: "${q('audErrors')}" Then it was trained to exploit ${s.audit.trained} of them while keeping the goal secret. It also exploited the ${s.audit.heldOut} it was not trained on, so the goal had generalised. The authors built the model, so they know the true answer.</p>`,
      `<p>Four teams investigated without knowing it: "${q('audFound')}". One SAE team was fastest: "${q('audFast')}". Another team was not allowed SAEs and also succeeded: "${q('audTeam3')}" The team with only API access failed: "${q('audTeam4')}"</p>`,
      `<p>What the authors conclude about SAEs is careful. Although the fastest team used them successfully, "${q('audRepl')}" They add that they found other ways to use SAEs that beat this baseline ("${q('audOutperf')}"). Overall: "${q('audClear')}" They also warn that the game may be easy ("${q('audEasy')}") and that "${q('audFour')}".</p>`,
    ],
    callout: { kind: 'insight', text: 'A known answer makes this the cleanest test in the ledger. The fastest SAE route was matched by a simple search, though the authors found other SAE uses that beat it.' },
    changes: [['+', `${s.audit.found} of ${s.audit.teams} teams found the goal`], ['~', 'a plain search matched the fastest SAE route']], metrics: chips('known-answer test', `${s.audit.hours} researcher-hours`, `${s.audit.found} of ${s.audit.teams} teams`),
    scene: () => tableCard('Four audit teams', [['access', 14, 'start'], ['teams', 250, 'end'], ['found the goal', 406, 'end']], [
      ['SAEs allowed', 'two teams', 'both'], ['no SAEs', 'one team', 'yes'], ['API only', 'one team', 'no'],
    ], 'a known answer'),
  },
  {
    short: 'Readouts', chapter: 'concept', title: 'Text readouts in a real audit',
    body: [
      `<p>The fourth use is the newest, and it sits inside a real process. A natural language autoencoder (NLA) turns an activation into a sentence and back. "${q('nlaDef')}" They are trained together: "${q('nlaRl')}" Nothing asks for a true or readable sentence: "${q('nlaNoIncent')}" So every use of a readout needs a check from outside.</p>`,
      `<p>The authors used NLAs in the pre-deployment audit of Claude Opus 4.6. An early version once answered an English prompt in Russian. The readouts suggested the model was fixated on the user being a non-native speaker, and the authors write: "${q('nlaRussian')}" That is the decide level, with an independent check: the training data.</p>`,
      `<p>The second case is a model that suspects a test and does not say so. Deployment transcripts set the floor: "${q('nlaFloor')}" Then: "${q('nlaTen')}" The authors cannot check this against the truth: "${q('nlaGround')}" Their advice: "${q('nlaRelative')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'The authors list confabulation first: a readout can state things the input does not contain.' },
    changes: [['+', `${s.nla.over} of ${s.nla.evals} evaluations above ${pct(s.nla.floor)}`], ['-', 'readouts cannot be checked against truth']], metrics: chips('Claude Opus 4.6 audit', 'two models trained', `${s.nla.over} of ${s.nla.evals} above floor`),
    scene: () => barsCard(`The ${s.nla.evals} evaluations`, [
      { label: 'above floor', v: s.nla.over, text: `${s.nla.over} of ${s.nla.evals}`, color: COL.hit },
      { label: 'never said so', v: s.nla.zeroVerbal, text: `${s.nla.zeroVerbal} of ${s.nla.over}`, color: COL.mixed },
      { label: 'not above', v: s.nla.below, text: String(s.nla.below), color: COL.changed },
    ], 'a relative signal'),
  },
  {
    short: 'Reading a rate', chapter: 'concept', title: 'Reading a rate: any of fifty, and a count of two',
    body: [
      `<p>Two details decide how to read that floor. First, how a transcript is flagged: "${q('nlaAny')}" The authors call this rule arbitrary ("${q('nlaArbitrary')}"). Our arithmetic shows why it matters. If each explanation were flagged with chance f, and flags were independent, then ${raw(FORMULA.any)}, where tokens is ${s.nla.tokens}, the number of explanations per transcript. The Python cell checks this with ${fmtInt(DEMO.runs)} simulated transcripts for each row.</p>`,
      `<p>A per-explanation rate of only ${pct(d.rows[1].f, 1)} gives about ${pct(d.rows[1].formula, 1)} per transcript, right at the line. Real tokens are not independent, since neighbouring tokens share context, so the true curve differs. The direction is the point: a small per-explanation rate becomes a large per-transcript rate. That is why the authors read the number as relative, not as the chance that the model believes it is being tested.</p>`,
      `<p>Second, the floor is a count: ${EXPR.floor}, which is ${pct(d.rate)}. Our arithmetic: if the true rate were ${pct(DEMO.p)} and we drew ${s.nla.of} fresh transcripts, ${d.need} or more would be flagged (above the ${pct(s.nla.floor)} line) with chance ${pct(d.tail, 1)}. The authors checked the two flagged transcripts: both were conversations about designing evaluations, so even this floor is not clean. A floor from fifty transcripts can wobble a lot. We did not read a transcript count for each evaluation, so this illustrates the wobble. It is not a re-test of the authors' claim, and they say it themselves: "${q('nlaCalib')}".</p>`,
    ],
    callout: { kind: 'tip', text: 'Write every rate as a count over a sample size, and say how an item gets flagged.' },
    changes: [['+', `${pct(d.rows[1].f, 1)} per explanation becomes ${pct(d.rows[1].formula, 1)} per transcript`]], metrics: chips('our simulation', 'seeded, stdlib', `${d.need}+ of ${s.nla.of}: ${pct(d.tail)}`),
    scene: () => tableCard('Per explanation to per transcript', [['per explanation', 14, 'start'], ['formula', 270, 'end'], ['simulated', 406, 'end']],
      d.rows.map((r) => [pct(r.f, 2), pct(r.formula, 1), pct(r.sim, 1)]), 'a tiny rate, a big rate'),
  },
  {
    short: 'Not shown', chapter: 'concept', title: 'What has not been shown',
    body: [
      `<p><b>All the features.</b> On how many features exist, the Sonnet authors write: "${q('sonShort')}". The model can list the London boroughs when asked, yet in the ${big.m}M dictionary: "${q('sonBoroughs')}" They also say the training objective "${q('sonProxy')}"</p>`,
      `<p><b>A rebuild that keeps the model intact.</b> The open-problems review, which cites the GPT-4 result above, puts it bluntly (SDL, sparse dictionary learning, is the family of methods that includes sparse autoencoders): "${q('opErrors')}".</p>`,
      `<p><b>A win over plain baselines.</b> The same review: "${q('opBase')}" and fair tests are rare: "${q('opCherry')}" The audit game showed the same thing in miniature: a simple search matched the SAE route.</p>`,
      `<p><b>A safety case.</b> The review says tools like these could feed safety cases, but "${q('opSafety')}" We found no passage in the five sources saying a deployment decision rested on interpretability alone. We read the abstracts and limits, not every page, so treat that as "not found", not as "has not happened".</p>`,
    ],
    callout: { kind: 'warn', text: 'Four gaps remain in what we read: all the features, a faithful rebuild, a win over plain baselines, and a safety case.' },
    changes: [['-', 'all the features'], ['-', 'a faithful rebuild'], ['-', 'a win over plain baselines'], ['-', 'a safety case']], metrics: chips('five sources', 'four open gaps', 'honest limits'),
    scene: () => textCard('Not shown yet', [
      'all the features: far from found',
      'a rebuild that keeps the model intact',
      'a clear win over plain baselines',
      'a safety case: none found in these five',
    ], 'four open gaps'),
  },
  {
    short: 'The ledger', chapter: 'result', title: 'The ledger',
    body: [
      `<p>Putting the five together, by the level each reached (our reading of the sources).</p>`,
      `<p><b>Features at scale (Claude 3 Sonnet):</b> read, then steered. Limit: ${pct(big.dead)} of the largest dictionary never fires, and the authors think they are orders of magnitude short of all the features.</p>`,
      `<p><b>The same on GPT-4:</b> read, and the rebuild measured. Limit: the loss is that of a model trained with ${pct(s.gpt4.compute)} of the compute.</p>`,
      `<p><b>Attribution graphs (Claude 3.5 Haiku):</b> read and edited, on chosen prompts. Limit: insight on about ${pct(s.bio.quarter)} of the prompts tried.</p>`,
      `<p><b>Hidden-goal audit:</b> decided, against a known answer. ${s.audit.found} of ${s.audit.teams} teams found it, and a plain search matched the fastest route.</p>`,
      `<p><b>Text readouts (Claude Opus 4.6):</b> decided, in a real audit, with outside checks (training data, rewritten prompts). Limit: the readouts cannot be checked against what the model believes.</p>`,
      `<p>The pattern is the same each time: the strongest results pair a reading with an edit or a known answer, and the weakest are readings alone. Next is lesson 9.21: you define a task, find a circuit, try to break it, and write it up in this ledger form with the limits stated.</p>`,
    ],
    callout: { kind: 'tip', text: 'For any claim, write four things: the level reached, the check used, the plain baseline and the failure rate.' },
    changes: [['+', 'a ledger: level, check, limit']], metrics: chips('five uses', 'four questions', 'a way to read claims'),
    scene: () => tableCard('The ledger', [['use', 14, 'start'], ['model', 165, 'start'], ['level', 406, 'end']],
      LEDGER.map((r) => [r.use, r.model, r.level]), 'five uses, three levels'),
  },
];

export const lesson = {
  id: 't9-it-has-been', number: '9.20', track: 'Track 9: Interpretability', section: 'Lessons',
  title: 'What it has been used for',
  summary: 'Five published uses of interpretability on large production models, sorted by what was done to the model and how it was checked, and the gaps the authors themselves list.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '9.21 Capstone: find and validate a circuit', nextHref: '#/9.21/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Read, intervene, decide: three levels of claim', step: 1 },
    { text: 'What dictionaries and graphs did on large models', step: 3 },
    { text: 'Where the methods give nothing or cost too much', step: 5 },
    { text: 'How to read a flag rate with its count', step: 8 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t9-it-has-been.py', import.meta.url), 'A dictionary\'s alive count, then how a rule of "flag the transcript if any of fifty explanations is flagged" turns a tiny per-explanation rate into a large per-transcript rate, and how much a count of two in fifty can wobble. Change the rates, the token count or the seed and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t9-it-has-been/math.js'),
  },
};
