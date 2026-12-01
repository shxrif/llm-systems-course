// Lesson 9.15: Path patching. Every fact comes from ./math.js; no number is typed here
// (tests/check-t9-path-patching.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, CFG, TOY, TRANSFORMERS, IOI, SOURCES, CHECKED, WORK, DEEPER, fmtInt, f2, pct,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), p = s.path, c = s.intoC, d = s.direct, av = s.avg, sc = s.scale;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (route, cost, learn) => ({ route: metric(route, 'the route'), cost: metric(cost, 'cost'), learn: metric(learn, 'what you learn') });

const steps = [
  {
    short: 'The question', chapter: 'problem', title: 'A head matters, but through whom?',
    body: [
      `<p>Activation patching (lesson 9.14) copies one component's value from one run into another run and watches the score change. If the score moves a lot, that component matters. It cannot say which later part made use of what the component wrote, because every later head reads the same residual stream (lesson 9.8), so the change reaches all of them at once.</p>`,
      `<p><b>Path patching</b> changes what <i>one</i> receiver reads from <i>one</i> sender and leaves every other reader alone. The method comes from the paper that traced the indirect-object circuit in GPT-2 small (lesson 9.17). Its definition: "${say('ioiDef')}"</p>`,
      `<p>We build a toy with ${fmtInt(s.nodes)} heads that you can check by hand, then count what the same method costs in Qwen3-8B (shapes from its config file) and what the real GPT-2 small circuit looked like. No GPU run is involved. The toy runs in the page; the Python cell prints the same lines.</p>`,
    ],
    callout: { kind: 'insight', text: 'Activation patching says a head matters. Path patching says which reader of that head matters.' },
    changes: [['+', 'one sender, one receiver, all else frozen']], metrics: chips('sender to reader', 'one test per edge', 'which edge matters'),
    scene: () => textCard('What each method can say', [
      'activation patching: this head matters',
      'path patching: it matters through that reader',
      'neither says what is being sent',
    ], 'which route?'),
  },
  {
    short: 'The toy', chapter: 'concept', title: 'A residual stream with four heads',
    body: [
      `<p>The residual stream is a running sum: each head reads the sum so far and adds its own write. In our toy, each head has its own slot in the sum, so who reads whom is a plain table. (In a real model all heads write into the same width, so the same fact is a direction, not a slot; that is our reading of the setup.)</p>`,
      `<p><b>S</b> reads the input and writes twice its value. <b>A</b> reads only S. <b>B</b> reads only the input. <b>C</b> reads S and A, minus one. A, B and C each keep only positive values (a ReLU). The <b>score</b> adds S, B and twice C. Real work uses the logit difference as the score: the logit of the right answer minus the logit of the wrong one.</p>`,
      `<p>Two inputs, named as in the papers. The <b>original</b> input is ${fmtInt(TOY.eo)} and the <b>new</b> input is ${TOY.en}. The original run scores ${fmtInt(s.o.y)}; the new run scores ${s.n.y}. The gap of ${fmtInt(s.ate)} is the total input effect, and it is what we try to explain, route by route.</p>`,
    ],
    callout: { kind: 'tip', text: 'Keep one table in mind: S is read by A, C and the score, but not by B.' },
    changes: [['+', `toy: ${fmtInt(s.nodes)} heads and a score`]], metrics: chips('four heads', 'whole numbers', `gap ${fmtInt(s.ate)}`),
    scene: () => tableCard('Who reads whom in the toy', [['head', 14, 'start'], ['reads', 90, 'start'], ['writes', 406, 'end']], [
      ['S', 'the input', 'twice the input'],
      ['A', 'S only', 'S, if positive'],
      ['B', 'the input only', 'input, if positive'],
      ['C', 'S and A, minus one', 'sum, if positive'],
      ['score', 'S, B, twice C', 'a number'],
    ], 'who reads whom', 0),
  },
  {
    short: 'Patch the head', chapter: 'concept', title: 'Patching S everywhere is a flood',
    body: [
      `<p>First the plain test. Run the original input, but give every reader of S the value S has on the new input. The score falls from ${fmtInt(s.o.y)} to ${fmtInt(s.o.y - s.total)}: a drop of ${fmtInt(s.total)} out of ${fmtInt(s.ate)}, which is ${pct(s.totalShare)} (our arithmetic).</p>`,
      `<p>So S matters. But three things read S: head A, head C and the score itself. This test changed all three at once. It cannot say whether the effect travels through A, through C or straight into the score, and a researcher who wants a circuit diagram needs exactly that.</p>`,
      `<p>The remaining ${fmtInt(s.ate - s.total)} point of the gap is head B. It reads the input slot, not S, so patching S never touches it.</p>`,
    ],
    callout: { kind: 'insight', text: 'The drop is a total over every route. It hides which route did the work.' },
    changes: [['~', `S patched everywhere: drop of ${fmtInt(s.total)} of ${fmtInt(s.ate)}`]], metrics: chips('all readers', `drop ${fmtInt(s.total)}`, 'no route'),
    scene: () => barsCard('Score drop when S is patched', [
      { label: 'input effect', v: s.ate, text: fmtInt(s.ate), color: COL.own },
      { label: 'S patched', v: s.total, text: fmtInt(s.total), color: COL.changed },
      { label: 'not via S', v: s.ate - s.total, text: fmtInt(s.ate - s.total), color: COL.mixed },
    ], 'a total, no route'),
  },
  {
    short: 'The recipe', chapter: 'concept', title: 'One sender, one receiver, four passes',
    body: [
      `<p>The method needs a sender head h, an original input and a new input, and a receiver. In the paper, "${say('ioiReceivers')}". It measures the effect along "${say('ioiPaths')}". Paths that go through another head are excluded on purpose: those are other routes, tested on their own.</p>`,
      `<p>The paper's steps, in our words. <b>Pass one and two:</b> run the original and the new input and keep every head's write. <b>Pass three:</b> run the original input with every head frozen at its original write, except the sender, which gets its new write; keep what the receiver would read. The paper adds this note: ${say('ioiRecompute')}. <b>Pass four:</b> run the original input once more, "${say('ioiLast')}". The effect is the original score minus the final score.</p>`,
      `<p>Because the stream is a sum, pass three has a simple form: ${raw(FORMULA.swap)}. ${raw(FORMULA.effect)}. Our toy has no MLPs and no layer norm, so these are the whole story. New values into the original run is called noising in the activation-patching guide.</p>`,
    ],
    callout: { kind: 'tip', text: 'Freeze every other head. Without that, the sender\'s change would leak through the other heads and blur the route.' },
    changes: [['+', 'four passes per sender and receiver']], metrics: chips('one reader', 'four passes', 'one edge'),
    scene: () => textCard('Path patching, one edge', [
      'pass one: original run, keep writes',
      'pass two: new run, keep writes',
      'pass three: freeze all but the sender',
      'pass four: patch the receiver only',
    ], 'one sender, one reader'),
  },
  {
    short: 'By hand', chapter: 'concept', title: 'Four routes out of S, measured',
    body: [
      `<p>Now run it on the toy, with S as the sender and each possible reader in turn (our arithmetic). Into the <b>score</b>: the drop is ${fmtInt(p.y)}. Into <b>A</b>: ${fmtInt(p.a)}. Into <b>B</b>: ${fmtInt(p.b)}. Into <b>C</b>: ${fmtInt(p.c)}.</p>`,
      `<p>Why these numbers. C falls from ${fmtInt(s.o.c)} to ${fmtInt(s.cAfter.viaS)} when it reads S's new write, so the score loses twice that: ${fmtInt(p.c)}. When only A reads S's new write, A falls from ${fmtInt(s.o.a)} to ${fmtInt(s.n.a)}, C then falls from ${fmtInt(s.o.c)} to ${fmtInt(s.cAfter.intoAViaS)}, and the score drops by ${fmtInt(p.a)}. Head B stays at ${fmtInt(s.o.b)}: the route S to B carries ${fmtInt(p.b)}, although B itself changes when the input changes. It depends on the input, not on S.</p>`,
      `<p>Those four numbers add to ${fmtInt(s.pathSum)}, not to the ${fmtInt(s.total)} we got by patching S everywhere. We come back to why in a moment.</p>`,
    ],
    callout: { kind: 'insight', text: 'A head can react to the input without taking anything from the sender. Path patching shows that; a total does not.' },
    changes: [['+', `S to C: ${fmtInt(p.c)}; S to A: ${fmtInt(p.a)}; S to B: ${fmtInt(p.b)}`]], metrics: chips('S to four readers', `${fmtInt(p.y)}, ${fmtInt(p.a)}, ${fmtInt(p.b)}, ${fmtInt(p.c)}`, 'B is no reader'),
    scene: () => barsCard('Score drop per route out of S', [
      { label: 'S to score', v: p.y, text: fmtInt(p.y), color: COL.hit },
      { label: 'S to A', v: p.a, text: fmtInt(p.a), color: COL.hit },
      { label: 'S to B', v: p.b, text: fmtInt(p.b), color: COL.mixed },
      { label: 'S to C', v: p.c, text: fmtInt(p.c), color: COL.hit },
    ], 'B is not a reader'),
  },
  {
    short: 'Back from the score', chapter: 'concept', title: 'Start at the score: who writes to it?',
    body: [
      `<p>A circuit is usually traced backwards. The IOI paper reports: "${say('ioiBack')}" The first hop asks which heads write straight into the score. In the toy, replace each head's write by its new value, in the score's input only (our arithmetic): C gives ${fmtInt(d.c)}, S gives ${fmtInt(d.s)}, B gives ${fmtInt(d.b)}, A gives ${fmtInt(d.a)}.</p>`,
      `<p>These add to ${fmtInt(s.directSum)}, which is exactly the input effect. That holds here because the score is a plain sum of writes. A footnote in the IOI paper says: "${say('lnBefore')}". Our toy has no layer norm. Our reading: in GPT-2 small the direct effects need not add up to the input effect exactly.</p>`,
      `<p>The IOI paper found both signs in GPT-2 small. Its authors write: "${say('ioiNM')}", "${say('ioiNeg')}". The second group writes <i>against</i> the right answer: the paper's own gloss is that they contribute negatively to the logit difference. Our reading: one input pair can mislead, so it is safer to average over many. We drew ${fmtInt(av.runs)} input pairs with a simple pseudo-random number generator, Park-Miller (seed ${fmtInt(TOY.seed)}): the route S to B was exactly zero in ${fmtInt(av.zeroB)} of them, the direct effects added up to the input effect in ${fmtInt(av.sumsToAte)} of them, and the mean input effect was ${f2(av.mean.ate)}.</p>`,
    ],
    callout: { kind: 'tip', text: 'Hop one: find who writes to the score. Then ask the same of each head you found.' },
    changes: [['+', `direct effects: C ${fmtInt(d.c)}, S ${fmtInt(d.s)}, B ${fmtInt(d.b)}, A ${fmtInt(d.a)}`]], metrics: chips('into the score', `C ${fmtInt(d.c)}, S ${fmtInt(d.s)}`, `sum ${fmtInt(s.directSum)}`),
    scene: () => barsCard('Direct effect on the score, by head', [
      { label: 'C', v: d.c, text: fmtInt(d.c), color: COL.hit },
      { label: 'S', v: d.s, text: fmtInt(d.s), color: COL.hit },
      { label: 'B', v: d.b, text: fmtInt(d.b), color: COL.mixed },
      { label: 'A', v: d.a, text: fmtInt(d.a), color: COL.mixed },
    ], 'who writes to the score'),
  },
  {
    short: 'Second hop', chapter: 'concept', title: 'The second hop: who feeds C?',
    body: [
      `<p>C carries the largest direct effect, so ask who writes into C's input. Two heads do: S and A (our arithmetic). Patching S into C alone drops the score by ${fmtInt(c.s)}. Patching A into C alone drops it by ${fmtInt(c.a)}. Patching both into C also gives ${fmtInt(c.both)}, not their sum ${fmtInt(c.sum)}.</p>`,
      `<p>The reason is the ReLU in C. C starts at ${fmtInt(s.o.c)}. The route from S alone takes C to ${fmtInt(s.cAfter.viaS)}, which is the floor. The route from A alone takes C to ${fmtInt(s.cAfter.viaA)}. Together they cannot remove more than C had, so the total stays ${fmtInt(c.both)}, not ${fmtInt(c.sum)}. Effects through different routes add only when nothing nonlinear sits between them (our reading). Our reading: the same clipping explains why the four routes out of S added to ${fmtInt(s.pathSum)} while patching S everywhere gave ${fmtInt(s.total)}.</p>`,
      `<p>This hop also finds head A, which the first hop missed: A has no direct effect on the score (${fmtInt(d.a)}), yet it matters through C. A head that writes nowhere near the logits can still be on the circuit.</p>`,
    ],
    callout: { kind: 'warn', text: 'Route effects do not add up when a nonlinear step sits between them. Do not sum them to a total.' },
    changes: [['~', `into C: from S ${fmtInt(c.s)}, from A ${fmtInt(c.a)}, both ${fmtInt(c.both)}`]], metrics: chips('into head C', `S ${fmtInt(c.s)}, A ${fmtInt(c.a)}`, `not ${fmtInt(c.sum)}`),
    scene: () => barsCard('Score drop, patching into C', [
      { label: 'from S', v: c.s, text: fmtInt(c.s), color: COL.hit },
      { label: 'from A', v: c.a, text: fmtInt(c.a), color: COL.hit },
      { label: 'from both', v: c.both, text: fmtInt(c.both), color: COL.own },
      { label: 'the sum', v: c.sum, text: fmtInt(c.sum), color: COL.changed },
    ], 'two routes, no sum'),
  },
  {
    short: 'Path sets', chapter: 'concept', title: 'A claim is a set of paths',
    body: [
      `<p>A later paper generalised the method to any set of paths. It says: "${say('gdFirst')}". Its authors write that "${say('gdPaths')}" The reason is in the maths: "${say('gdSum')}", so a set of paths is a precise claim.</p>`,
      `<p>Our toy has ${fmtInt(s.paths)} paths from the input to the score. A hypothesis names the paths that matter. Every other path gets the new input; the important ones keep the original. The <b>average unexplained effect</b> (AUE) is the gap between the original score and the score of that mixed run, and ${raw(FORMULA.explained)}, where ATE is the average total effect: the score gap between the original and the new input (the paper's term).</p>`,
      `<p>The table drops one path at a time (our arithmetic). Each drop equals a route measured before: ${fmtInt(s.hypos[0].aue)}, ${fmtInt(s.hypos[1].aue)} and ${fmtInt(s.hypos[2].aue)}. Keeping only the three paths through S explains ${pct(s.sOnlyExplained)}. Keeping only B's path explains ${pct(s.sOutExplained)}. The paper's own caution: "${say('gdNeg')}", and "${say('gdAue')}".</p>`,
    ],
    callout: { kind: 'insight', text: 'Write the circuit claim as paths, give everything else the new input, and score the claim.' },
    changes: [['+', `paths through S explain ${pct(s.sOnlyExplained)}`]], metrics: chips('paths', `${fmtInt(s.paths)} in the toy`, `S: ${pct(s.sOnlyExplained)}`),
    scene: () => tableCard('Leave one path out (toy)', [['path left out', 14, 'start'], ['unexplained', 300, 'end'], ['explained', 406, 'end']],
      s.hypos.map((h) => [h.name, fmtInt(h.aue), pct(h.explained)]), 'a claim as paths', 3),
  },
  {
    short: 'In real models', chapter: 'concept', title: 'The same method in GPT-2 small and Qwen3-8B',
    body: [
      `<p>A receiver can be the query, key or value input of a head, or the end of the stream. The paper's own words: "${say('ioiReceivers')}". In TransformerLens (v4.4.1) the per-head inputs are the hooks ${raw(CMD.qin)}, ${raw(CMD.kin)} and ${raw(CMD.vin)}, available when ${raw(CMD.flag)} is set. The docs describe them as "${say('tlFork')}"</p>`,
      `<p>That fork sits before the layer norm, and it matters. Each Qwen3 decoder layer runs ${code('inLn')} before its attention block (transformers ${TRANSFORMERS}), so the heads read a normalised stream. Our reading: build the receiver's input by subtracting and adding writes on the stream, then let the head normalise. Editing after the norm would change the wrong thing.</p>`,
      `<p>Count the edges (our arithmetic). GPT-2 small has ${fmtInt(sc.g.heads)} heads: ${EXPR.gpt2}. Qwen3-8B has ${fmtInt(sc.q.heads)} query heads (${fmtInt(CFG.heads)} per layer) and ${fmtInt(CFG.kvHeads)} key-value heads per layer. A head group shares keys and values, so one layer has ${fmtInt(CFG.heads)} query inputs, ${fmtInt(CFG.kvHeads)} key inputs and ${fmtInt(CFG.kvHeads)} value inputs, ${fmtInt(sc.q.inputs)} in all (the TransformerLens docs size the key and value inputs by the key-value head count): ${EXPR.qwen}. Testing all of them is why people go backwards from the logits. The GPT-2 circuit ended up with ${fmtInt(IOI.heads)} of ${fmtInt(sc.g.heads)} heads (${pct(sc.g.circuitShare)}) in ${fmtInt(IOI.classes)} classes.</p>`,
    ],
    callout: { kind: 'warn', text: 'Patch the stream before the norm, per head and per input type. Otherwise you edit something the head never reads.' },
    changes: [['+', `edges: GPT-2 small ${fmtInt(sc.g.edges)}, Qwen3-8B ${fmtInt(sc.q.edges)}`]], metrics: chips('edge count', `${fmtInt(sc.q.edges)} in Qwen3-8B`, 'go backwards'),
    scene: () => barsCard('Sender-to-input edges (our count)', [
      { label: 'GPT-2 small', v: sc.g.edges, text: fmtInt(sc.g.edges), color: COL.own },
      { label: 'Qwen3-8B', v: sc.q.edges, text: fmtInt(sc.q.edges), color: COL.changed },
    ], 'too many to test'),
  },
  {
    short: 'Limits', chapter: 'concept', title: 'What a path result cannot say',
    body: [
      `<p><b>It does not say what flows.</b> The path paper defines its job narrowly: "${say('gdLocal')}" A route with a large effect still needs a separate study of its content (lesson 9.9 for the matrices, lesson 9.12 for features).</p>`,
      `<p><b>It tests sufficiency.</b> The path paper warns: "${say('gdSuff')}". Sufficiency means the traced paths are enough to produce the behavior; completeness would mean nothing else matters. The activation-patching guide says the same of circuits: "${say('hnMin')}".</p>`,
      `<p><b>It stays on its distribution.</b> "${say('gdDist')}" Our toy's inputs were whole numbers from a small set; nothing here says anything about other inputs.</p>`,
      `<p><b>Backups can hide a route.</b> In the IOI circuit, "${say('ioiBackup')}" The guide describes "${say('hnBackup')}", and the Hydra paper reports that "${say('hydra')}". Our reading: a small effect for one route can mean another route took over, not that the first is unimportant. Check with knockouts (lesson 9.13) before you drop a head.</p>`,
    ],
    callout: { kind: 'warn', text: 'A route with a big effect is a lead. Content, completeness and backups still need their own tests.' },
    changes: [['~', 'route, not content; sufficiency, not completeness']], metrics: chips('what it misses', 'content, backups', 'treat as a lead'),
    scene: () => textCard('Four limits of a path result', [
      'says which route, not what flows',
      'tests sufficiency, not completeness',
      'holds only on the tested inputs',
      'backup heads can hide a route',
    ], 'a lead, not a proof'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'Tracing a circuit, in order',
    body: [
      `<p><b>One.</b> Choose an original input, a new input that removes the information the task needs, and a score such as the logit difference. Average over many pairs. <b>Two.</b> Find the heads that write straight into the score. <b>Three.</b> For each, find which earlier heads feed its query, key and value inputs, one input type at a time. Repeat until the effects fade.</p>`,
      `<p><b>Four.</b> Write what you found as a set of paths, give every other path the new input, and report the proportion explained. <b>Five.</b> Knock out single heads and look for backups, then state what you did not test: content, other inputs, completeness.</p>`,
      `<p>A sanity check to run first: set the new input equal to the original. Every effect must be exactly zero. Next: induction heads (lesson 9.16), a two-head mechanism that a path set can describe. The path paper itself reports: "${say('gdInduction')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'Back from the score, one hop at a time; write paths; test them; list what is untested.' },
    changes: [['+', 'a way to trace a circuit']], metrics: chips('all', 'passes per edge', 'a traced route'),
    scene: () => textCard('Tracing one circuit', [
      'score and pair of inputs: fixed first',
      'hop one: who writes to the score',
      'next hops: query, key, value inputs',
      'then: path set, explained, backups',
    ], 'back, hop by hop'),
  },
];

export const lesson = {
  id: 't9-path-patching', number: '9.15', track: 'Track 9: Interpretability', section: 'Lessons',
  title: 'Path patching',
  summary: 'Which route carries a head\'s effect? Trace one sender into one reader on a small network you can check by hand, then see what the method costs in GPT-2 small and Qwen3-8B.',
  minutes: 16, // reading time: our estimate, the one number not computed
  level: 'Advanced', nextLesson: '9.16 Induction heads', nextHref: '#/9.16/1',
  metrics: [{ key: 'route', label: 'Route' }, { key: 'cost', label: 'Cost' }, { key: 'learn', label: 'Learn' }],
  legend: [],
  goals: [
    { text: 'Why patching a head cannot name a route', step: 3 },
    { text: 'Run path patching by hand on a toy', step: 5 },
    { text: 'Write a claim as a set of paths', step: 8 },
    { text: 'Know what a path result cannot say', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t9-path-patching.py', import.meta.url), 'The toy network: patching S everywhere, patching one route at a time, the paths, the seeded averages and the edge counts for GPT-2 small and Qwen3-8B. Change a weight or the seed and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t9-path-patching/math.js'),
  },
};
