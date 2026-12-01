// Lesson 5.5: what the sampler does. Every fact comes from ./math.js; no number is typed here
// (tests/check-t5-sampler-does.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, REQS, WORDS, LOGITS, HISTORY, BEAM, BATCH, DRAWS,
  VERSION, SOURCES, CHECKED, WORK, DEEPER, fmtInt, fmtMs, fmtMB, times, pct, f2, f3,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const [A, B, C] = s.runs;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const w = (i) => WORDS[i];
const sc = (x) => (x === -Infinity ? '—' : f2(x));
const list = (a) => a.join(', ');
const gone = (from, to) => WORDS.filter((_, i) => from[i] !== -Infinity && to[i] === -Infinity);   // words a stage removed
const left = (run) => run.kept.map(w);
const alive = (l) => WORDS.filter((_, i) => l[i] !== -Infinity);
const [the, a, cat] = WORDS;
const W0 = HISTORY.counts.the;

const steps = [
  {
    short: 'The pick', chapter: 'problem', title: 'One token out of a whole vocabulary',
    body: [
      `<p>At the end of every step the model gives each request one score per vocabulary token. These scores are called <b>logits</b>. Qwen3-8B has ${fmtInt(s.V)} tokens, so each request gets ${fmtInt(s.V)} scores. The <b>sampler</b> turns those scores into one token per request, then the loop runs again.</p>`,
      `<p>Hugging Face's docs name the two basic ways to pick. Greedy: "${say('hfGreedy')}" Sampling: "${say('hfSampling')}"</p>`,
      `<p>Real requests ask for more than that: penalties, cut-offs, probabilities back, several answers, beam search. We follow one question on our course setup (Qwen3-8B on one H100, vLLM ${VERSION}): what happens at each step, per request, when the batch holds requests with different settings? To see every stage we use a toy vocabulary of ${WORDS.length} words with made-up scores (our toy); the order of the stages is vLLM's.</p>`,
    ],
    callout: { kind: 'insight', text: 'The sampler is a fixed list of small steps applied to each request\'s scores, with that request\'s own settings.' },
    changes: [['+', 'one score per token in, one token out']], metrics: chips('after the last layer', `${fmtInt(s.V)} scores each`, 'one token each'),
    scene: () => textCard('The sampler\'s job', [
      'in: one score per vocabulary token',
      'between: penalties, filters, a draw',
      'out: one token per request',
      'then the next step starts',
    ], 'scores in, token out'),
  },
  {
    short: 'Greedy or draw', chapter: 'concept', title: 'Two ways to pick: the top score, or a draw',
    body: [
      `<p>Turn scores into chances with <b>softmax</b>: raise e to each score and divide by the total, so the chances add up to one. In our toy the raw chances are ${WORDS.map((x, i) => `"${x}" ${f2(s.rawProbs[i])}`).join(', ')}.</p>`,
      `<p>Greedy takes the top one every time ("${w(s.pickA)}" here). Sampling draws by those chances, so "${the}" wins most often and "${a}" sometimes. vLLM's field doc: "${say('tempZero')}" Its code: "${say('gumbel')}"</p>`,
      `<p>vLLM does not walk a running total of chances. Our reading of its code comment: it adds random noise to the scores and takes the highest, the Gumbel-Max trick, which "${say('gumbelTrick')}" (Jang, Gu and Poole). Our toy draws by a running total with seeded numbers instead; the choices follow the same chances.</p>`,
    ],
    callout: { kind: 'tip', text: 'Temperature zero means greedy: the same scores give the same token.' },
    changes: [['+', 'greedy picks the top; sampling draws']], metrics: chips('last step of the loop', 'one pick per row', `top ${pct(Math.max(...s.rawProbs), 0)} in toy`),
    scene: () => barsCard('Toy chances before any setting', WORDS.slice(0, 5).map((x, i) => ({ label: x, v: s.rawProbs[i], text: f2(s.rawProbs[i]), color: i === 0 ? COL.hit : COL.mixed })), 'chances from scores'),
  },
  {
    short: 'The order', chapter: 'concept', title: 'The stages run in a fixed order',
    body: [
      `<p>In vLLM ${VERSION}'s GPU sampler the scores are first copied to a fresh tensor (a block of numbers held in GPU memory): "${say('fp32')}" (FP32 is ordinary full-size decimal numbers; the model itself computes in BF16). Then the processors run, in a list whose order matters. The code comment: "${say('order')}" so the first two cannot swap places. Next come temperature, min_p, and top_k and top_p, and last the pick. The code comments say it plainly: "${say('applyPen')}" "${say('tempIn')}" "${say('minpIn')}" "${say('topIn')}"</p>`,
      `<p>Order matters because each stage sees what the last one left. A penalty changes which word is on top; temperature changes how far apart the chances are; a filter then cuts using those chances. Swap two stages and the same settings can keep different words. The next four steps take them one by one, on three requests of our toy batch: ${REQS.map((r) => `${r.id}, ${r.label}`).join('; ')}.</p>`,
    ],
    callout: { kind: 'insight', text: 'Penalties, then temperature, then min_p, then top_k and top_p, then the pick.' },
    changes: [['+', 'the same order for every request']], metrics: chips('GPU, before the pick', 'one pass per stage', 'same order each step'),
    scene: () => tableCard('vLLM sampler stages', [['stage', 14, 'start'], ['changes', 406, 'end']], [
      ['penalties', 'scores'],
      ['temperature', 'scores'],
      ['min_p', 'removes tokens'],
      ['top_k, top_p', 'removes tokens'],
      ['pick', 'draw or top'],
    ], 'one fixed order', 1),
  },
  {
    short: 'Penalties', chapter: 'concept', title: 'Penalties lower the score of words already used',
    body: [
      `<p>Three penalties work on the scores. Repetition: "${say('repDoc')}" Frequency: "${say('freqDoc')}" Presence: "${say('presDoc')}"</p>`,
      `<p>In code, the repetition rule is "${say('repRule')}" (${FORMULA.rep}); frequency is ${code('freqRule')} (${FORMULA.freq}); presence is ${code('presRule')} (${FORMULA.pres}).</p>`,
      `<p>Toy: the chat so far used "${the}" ${W0} times and "${cat}" once, and the prompt held "${HISTORY.prompt[0]}". Request ${REQS[1].id} sets frequency ${f2(REQS[1].freq)} and presence ${f2(REQS[1].pres)}. "${the}" drops from ${f2(LOGITS[0])} to ${f2(B.stages[1][0])} (${f2(LOGITS[0])} − ${f2(REQS[1].freq)} × ${W0} − ${f2(REQS[1].pres)}); "${a}", never used, stays at ${f2(LOGITS[1])}. The top word changes from "${the}" to "${a}" (our arithmetic). Request ${REQS[0].id} has no penalties and keeps "${the}".</p>`,
      `<p>Penalties need a count of every token per request. The saved code keeps one whole-vocabulary row for that: ${code('counts')}, so the count row alone is ${fmtInt(s.countsRow)} bytes per request slot at Qwen3-8B's vocabulary (our reading of the shape and the integer type; the file keeps a prompt mask too). If no request in the batch uses a penalty the kernel (the small GPU program that does that work) is skipped: "${say('skipPen')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'Penalties change scores, not just chances, so their strength depends on how big your scores are. Test them on your own prompts.' },
    changes: [['~', `${the}: ${f2(LOGITS[0])} to ${f2(B.stages[1][0])}`]], metrics: chips('scores, per request', `${fmtInt(s.countsRow)} B per slot`, `top word becomes ${a}`),
    scene: () => tableCard(`Request ${REQS[1].id}: penalties`, [['word', 14, 'start'], ['before', 280, 'end'], ['after', 406, 'end']], [0, 1, 2, 3].map((i) => [w(i), f2(LOGITS[i]), f2(B.stages[1][i])]), 'penalties change scores', 0),
  },
  {
    short: 'Temperature, min_p', chapter: 'concept', title: 'Temperature stretches, min_p cuts the tail',
    body: [
      `<p><b>Temperature</b> divides every score (${FORMULA.temp}). Below one it widens the gaps, so the top words win more often; above one it narrows them. Request ${REQS[1].id} uses ${f2(REQS[1].temperature)}: "${a}" goes from ${f2(B.stages[1][1])} to ${f2(B.stages[2][1])}. The doc says what zero does: "${say('tempZero')}"</p>`,
      `<p><b>min_p</b>: "${say('minPDoc')}" The code finds the top score and uses ${code('minpThr')}, which matches ${FORMULA.minp}; for chances this is the same test as "at least min_p times the top chance", because a chance is e raised to its score (our arithmetic). Request ${REQS[2].id} sets min_p ${f2(REQS[2].minP)}: the top score is ${f2(Math.max(...C.stages[2]))}, the line is ${f2(s.thrC)}, so ${list(gone(C.stages[2], C.stages[3]))} go and ${list(alive(C.stages[3]))} stay.</p>`,
      `<p>min_p adapts: when the model is sure, few tokens pass the line; when it is unsure, many do. A fixed count would not do that. Each request has its own value: ${code('perReqMinP')}</p>`,
    ],
    callout: { kind: 'tip', text: 'min_p keeps tokens within a fraction of the top chance, so the cut follows how sure the model is.' },
    changes: [['~', `request ${REQS[2].id}: tail cut at ${f2(s.thrC)}`]], metrics: chips('scores, per request', `line at ${f2(s.thrC)}`, `${s.minpLeft} words pass`),
    scene: () => tableCard(`Request ${REQS[2].id}: min_p`, [['word', 14, 'start'], ['score', 280, 'end'], ['kept', 406, 'end']], WORDS.slice(0, 6).map((x, i) => [x, f2(C.stages[2][i]), C.stages[3][i] === -Infinity ? 'no' : 'yes']), `line at ${f2(s.thrC)}`, 0),
  },
  {
    short: 'top_k, top_p', chapter: 'concept', title: 'top_k counts words, top_p counts chance',
    body: [
      `<p><b>top_k</b> keeps the k highest scores, and a k of zero turns it off ("${say('topKDoc')}"). Request ${REQS[2].id} sets k to ${REQS[2].topK}, so after min_p it also drops "${list(gone(C.stages[3], C.stages[4]))}", leaving ${list(left(C))}.</p>`,
      `<p><b>top_p</b>: "${say('topPDoc')}" In code the words are sorted from the lowest score up and a running total of chances is kept; a word goes while that total is at most one minus p: ${code('topPMask')}, and the last word always stays (${code('topPOne')}). The PyTorch version's own note: "${say('topPSort')}"</p>`,
      `<p>Request ${REQS[1].id} sets top_p ${f2(REQS[1].topP)}. The three lowest words, ${list(s.dropB.words)}, hold ${f3(s.dropB.mass)} of the chance together, under ${f2(s.cutP)}, so they go; adding the next word would pass that line, so it stays. ${B.kept.length} of ${WORDS.length} words are left. The chances are taken after earlier cuts and renormalised, so top_p judges what is left, not the raw vocabulary (our reading of the order above).</p>`,
    ],
    callout: { kind: 'insight', text: 'top_k fixes how many words survive; top_p fixes how much chance they hold. Together, each cut works on what the one before left.' },
    changes: [['-', `request ${REQS[2].id}: ${list(gone(C.stages[3], C.stages[4]))} cut by top_k`], ['-', `request ${REQS[1].id}: ${list(s.dropB.words)} cut by top_p`]], metrics: chips('scores, per request', 'a sort for top_p', `${C.kept.length} and ${B.kept.length} words left`),
    scene: () => tableCard('Words left after every stage', [['request', 14, 'start'], ['words left', 406, 'end']], s.runs.map((r) => [`${r.r.id}, ${r.r.label}`, String(r.kept.length)]), 'filters shrink the choice', 1),
  },
  {
    short: 'One batch', chapter: 'concept', title: 'One batch, a different recipe per row',
    body: [
      `<p>The step's batch holds one row of scores per request, and each request keeps its own settings. The kernels look their request up row by row: ${code('perReq')} In our toy: ${s.runs.map((r) => `request ${r.r.id} (${r.r.label}) has ${r.kept.length} of ${WORDS.length} words left`).join('; ')}. The settings are data held per row, not separate runs.</p>`,
      `<p>Draws: with seeded random numbers (Park and Miller's generator, the same in the Python cell), ${fmtInt(DRAWS)} draws for request ${REQS[1].id} gave ${B.kept.map((i) => `"${w(i)}" ${fmtInt(s.drawsB[i])}`).join(', ')}, close to the chances ${B.kept.map((i) => `${f2(B.probs[i])}`).join(', ')} in the same order (our simulation).</p>`,
      `<p>Cost of the scores themselves: one FP32 row is ${EXPR.row}. For ${BATCH} requests, ${EXPR.batch} = ${fmtMB(s.logitsBatch)}; reading it once at the H100's memory speed takes ${s.logitsUs.toFixed(1)} µs, ${pct(s.logitsShare, 2)} of the ${fmtMs(s.winB)} floor for the whole step (our floor for ${BATCH} chats at the course chat's half-way context on one H100, lesson 5.12; our arithmetic; lesson 5.12 looks at the logits tensor too). The expensive parts are the extra passes over the vocabulary (the sort for top_p, the counts for penalties), and we have not measured those.</p>`,
    ],
    callout: { kind: 'tip', text: 'A mixed batch is normal: every request carries its own temperature, penalties and cut-offs.' },
    changes: [['+', 'settings are per row, not per batch']], metrics: chips('GPU, one row each', `${fmtMB(s.logitsBatch)} at ${BATCH}`, `${pct(s.logitsShare, 2)} of the floor`),
    scene: () => barsCard(`Request ${REQS[1].id}: ${fmtInt(DRAWS)} draws (our simulation)`, B.kept.map((i) => ({ label: w(i), v: s.drawsB[i], text: fmtInt(s.drawsB[i]), color: i === 1 ? COL.hit : COL.mixed })), 'draws follow the chances'),
  },
  {
    short: 'Logprobs', chapter: 'concept', title: 'Logprobs: which numbers come back',
    body: [
      `<p>A <b>logprob</b> is the natural log of a token's chance (zero for certain, more negative for less likely). vLLM's field doc: "${say('logprobsDoc')}" The server mode decides which scores they come from: the default is ${code('modeDefault')}, and "${say('rawDoc')}" The other kind: "${say('procDoc')}" Our reading of the saved sampler: it reads the scores before the stages unless the mode asks for the processed ones.</p>`,
      `<p>So by default a returned logprob is not the chance the draw used. In the toy: request ${REQS[1].id} ends with "${s.tops[1].word}" on top at chance ${f2(s.tops[1].p)}, whose log is ${f3(s.tops[1].proc)}; the default mode would report ${f3(s.tops[1].raw)}, the model's view before penalties, temperature and cut-offs. Request ${REQS[2].id}: ${f3(s.tops[2].raw)} against ${f3(s.tops[2].proc)}. Request ${REQS[0].id} (greedy, no penalties): ${f3(s.tops[0].raw)} both ways.</p>`,
      `<p>To read what the draw used, start the server with ${raw(CMD.mode)}; to ask for the top few alongside the chosen token, set ${raw(CMD.logprobs)}.</p>`,
    ],
    callout: { kind: 'warn', text: 'Default logprobs show the model\'s view, not the chances after your settings.' },
    changes: [['~', 'raw by default; processed on request']], metrics: chips('read from the scores', 'extra top-k pass', `${f3(s.tops[1].raw)} against ${f3(s.tops[1].proc)}`),
    scene: () => tableCard('Logprob of the top word', [['request', 14, 'start'], ['raw', 280, 'end'], ['processed', 406, 'end']], s.runs.map((r, i) => [`${r.r.id}: ${s.tops[i].word}`, f3(s.tops[i].raw), f3(s.tops[i].proc)]), 'two kinds of logprob', 1),
  },
  {
    short: 'n answers', chapter: 'concept', title: 'n above one: several answers, several rows',
    body: [
      `<p>"${say('nDoc')}" In vLLM's current engine the parent request is split into children: ${code('childN')}, and when a seed is set "${say('childSeed')}" (the comment says each child gets a clone with its own seed). Our reading: each child is an ordinary request with its own row of scores, its own draws and its own cache.</p>`,
      `<p>So n answers cost n rows in every step. On our floor model (every sequence's cache read, one H100, the course chat's half-way context): ${s.floorN.map((f) => `n = ${f.n}: ${fmtMs(f.s)}`).join('; ')}. At the widest that is ${times(s.floorN[2].over)} the one-answer step (our arithmetic; the floor counts every sequence's cache read separately). Storing the shared prompt once is lesson 5.9.</p>`,
      `<p>A seed makes the set repeatable: ${raw(CMD.seed)}. At temperature zero the children would be identical, since greedy has nothing to draw.</p>`,
    ],
    callout: { kind: 'tip', text: 'n is not free: each extra answer is another row in every step, even when the prompt is shared.' },
    changes: [['+', 'each answer is its own request']], metrics: chips('engine, per child', `${times(s.floorN[2].over)} step at n = ${s.floorN[2].n}`, 'n different answers'),
    scene: () => barsCard('Step floor by n (our model)', s.floorN.map((f) => ({ label: `n = ${f.n}`, v: f.s, text: fmtMs(f.s), color: f.n === 1 ? COL.own : COL.mixed })), 'n rows per step'),
  },
  {
    short: 'Beam search', chapter: 'concept', title: 'Beam search keeps several paths',
    body: [
      `<p>Hugging Face: "${say('hfBeam')}" The docs add that after some steps it picks the sequence with the highest overall probability. vLLM's SamplingParams doc says: "${say('noOpenAI')}" It is its own call, ${raw(CMD.beam)}, not a sampling option.</p>`,
      `<p>Our reading of the saved loop: every beam goes back to the engine as a one-token request, asking for twice the width in logprobs ("${say('twoW')}"). The loop then ranks all candidates and keeps the best few: ${code('beamKeep')}. Ranking uses ${code('beamScore')} (${FORMULA.beam}); the length-penalty doc: "${say('beamLen')}"</p>`,
      `<p>Toy: first word "${Object.keys(BEAM.first)[0]}" has chance ${f2(Object.values(BEAM.first)[0])}, "${Object.keys(BEAM.first)[1]}" ${f2(Object.values(BEAM.first)[1])}. Greedy takes "${s.beams.greedy.text}" with ${f2(s.beams.greedy.p)}. Beam search of width ${BEAM.width} keeps both first words, tries every second word, and finds "${s.beams.best.text}" with ${f2(s.beams.best.p)}: a better whole, from a first word that looked worse.</p>`,
      `<p>The price: a width-${BEAM.width} beam is ${BEAM.width} rows per step and is sent to the engine as new requests every round (our reading). Whether a repeated prompt is reused from the prefix cache depends on that cache (lesson 5.23); we did not check it for beams.</p>`,
    ],
    callout: { kind: 'insight', text: 'Beam search is a loop around the sampler, not a stage inside it: it ranks whole paths by total chance.' },
    changes: [['+', `${s.beams.best.text} beats ${s.beams.greedy.text}`]], metrics: chips('loop around sampler', `${BEAM.width} rows per step`, `${f2(s.beams.best.p)} against ${f2(s.beams.greedy.p)}`),
    scene: () => tableCard('Toy beam search, width kept', [['path', 14, 'start'], ['chance', 406, 'end']], s.beams.cands.slice(0, 4).map((c) => [c.text, f2(c.p)]), 'better whole path', 0),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What to set, and what it costs',
    body: [
      `<p>Per step, per request: copy scores, penalties, temperature, min_p, top_k and top_p, then the pick. Greedy needs none of the filters. Each request carries its own settings in the same batch.</p>`,
      `<p>Beyond one token: logprobs read the model's raw view unless told otherwise; n makes n requests; beam search is a loop that makes several requests per round. n and beam search add rows; logprobs only change which numbers are read.</p>`,
      `<p>Next: how a web request becomes tokens, and how streaming and cancelling work (lesson 5.6).</p>`,
    ],
    callout: { kind: 'tip', text: 'Know which stage each setting touches, check which logprobs you read, and count rows when you raise n or the beam width.' },
    changes: [['+', 'one order, per-request settings']], metrics: chips('all', 'rows, not passes', 'same pick rule'),
    scene: () => textCard('What the sampler does', [
      'penalties, then temperature',
      'min_p, top_k, top_p cut the tail',
      'greedy takes the top, else a draw',
      'n and beam search add rows',
    ], 'order, then pick'),
  },
];

export const lesson = {
  id: 't5-sampler-does', number: '5.5', track: 'Track 5: Inference engineering', section: 'A. One request',
  title: 'What the sampler does',
  summary: `How the engine turns one row of scores into one token per request: penalties, temperature, min_p, top_k and top_p, then the pick, plus logprobs, n answers and beam search, in vLLM ${VERSION}.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '5.6 From HTTP to tokens', nextHref: '#/5.6/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'The order of the sampler stages', step: 3 },
    { text: 'What penalties, min_p, top_k and top_p each do', step: 6 },
    { text: 'Different settings in one batch', step: 7 },
    { text: 'Logprobs, n and beam search', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t5-sampler-does.py', import.meta.url), 'Three requests with different settings run through the sampler stages on a toy vocabulary, with logprobs and a toy beam search. Change a score, a temperature or a cut-off and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t5-sampler-does/math.js'),
  },
};
