// Lesson 5.11a: same prompt, different answer. Every fact comes from ./math.js; no number is typed here
// (tests/check-t5-same-prompt-different.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, TML, FP8, KERN, ATT, SUM, PYSUM, ALONE, BUSY, HIDDEN,
  VERSION, SOURCES, CHECKED, WORK, DEEPER, fmtInt, fmtMs, times, pct, sec, list,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const q = (k) => esc(say(k));
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });

const steps = [
  {
    short: 'The puzzle', chapter: 'problem', title: 'Temperature zero, and still different text',
    body: [
      `<p>Temperature zero means greedy decoding: at each step the model takes its single most likely token (lesson 5.5). With the same weights and the same prompt you would expect the same text every time.</p>`,
      `<p>Thinking Machines Lab tested this. Setup: "${q('tmlSetup')}", with one prompt and ${fmtInt(TML.tokens)} tokens each. Result: "${q('tmlUnique')}" The completions were identical for the first ${fmtInt(TML.identical)} tokens. "${q('tmlDiverge')}" At that token, "${q('tmlSplit')}" one continuation "${q('tmlSplit2')}" another. The part of the post we saved does not name the GPU.</p>`,
      `<p>The sampler is not the cause. Their report on switching to batch-invariant kernels: "${q('tmlAllSame')}" Three questions follow, on our running example (Qwen3-8B on one H100 with vLLM ${VERSION}): why does the answer depend on the neighbours, what does the fix cost, and how do you catch it?</p>`,
    ],
    callout: { kind: 'insight', text: 'Temperature zero fixes the sampler. It does not fix the arithmetic under it.' },
    changes: [['+', `${fmtInt(TML.unique)} different texts from one prompt`]], metrics: chips(`${fmtInt(TML.completions)} completions`, 'not the sampler', `${fmtInt(TML.unique)} unique texts`),
    scene: () => tableCard('One prompt, many runs (their test)', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['completions', fmtInt(TML.completions)],
      ['different texts', fmtInt(TML.unique)],
      ['most common text', fmtInt(TML.common)],
      ['first token that differs', fmtInt(TML.firstSplit)],
    ], 'same prompt, many texts', 1),
  },
  {
    short: 'Adding order', chapter: 'concept', title: 'Adding in a different order gives different bits',
    body: [
      `<p>Computers keep real numbers with a fixed number of digits (floating point), so every addition rounds. That breaks a school rule: ${raw(FORMULA.assoc)}. Thinking Machines show it with two lines: ${code('tmlAssoc')} FlashInfer says the same about GPUs: "${q('fiNonAssoc')}"</p>`,
      `<p>Our demo takes their array: ${s.sum.count} numbers of four sizes, each with its negative, so the true sum is zero. We add them left to right in ${fmtInt(s.sum.shuffles)} shuffled orders (seeded Park-Miller numbers). The computer gives ${fmtInt(s.sum.distinct)} different sums.</p>`,
      `<p>Their post reports: "${q('tml102')}" Running their own code in the Python cell gives ${fmtInt(PYSUM.builtin)} with Python's built-in <code>sum</code> and ${fmtInt(PYSUM.loop)} with a plain left-to-right loop (our check, run in the Python cell). So the count depends on how you add, and only the idea carries over: one set of numbers, many different sums.</p>`,
    ],
    callout: { kind: 'insight', text: 'On paper the order of additions does not matter. In floating point it does.' },
    changes: [['+', `${fmtInt(s.sum.distinct)} sums from ${s.sum.count} numbers`]], metrics: chips('every addition', 'rounding', `${fmtInt(s.sum.distinct)} sums`),
    scene: () => tableCard('The same numbers, added in shuffled orders', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['numbers added', String(s.sum.count)],
      ['orders tried', fmtInt(s.sum.shuffles)],
      ['different sums', fmtInt(s.sum.distinct)],
      ['true sum', String(s.sum.trueSum)],
    ], 'order changes the sum', 2),
  },
  {
    short: 'Not invariant', chapter: 'concept', title: 'Repeatable is not the same as batch-invariant',
    body: [
      `<p>If order were the whole story, a GPU run twice would differ. It does not: "${q('tmlRepeat')}" Such a kernel is <b>deterministic</b>: same call, same bits. What changes is the call itself. Thinking Machines multiply one row of numbers alone and then as part of a large batch of rows; the results differ, with a largest gap of ${TML.mmDiff} on their test inputs (their GPU is not named): ${code('tmlMm')}</p>`,
      `<p>FlashInfer names the property we want, <b>bitwise batch invariance</b>: "${q('fiBI')}" And warns that "${q('fiDet')}" So four things must be told apart: determinism (same call, same bits), batch invariance (any neighbours, same bits), configuration agreement (two kernel settings agree) and phase consistency (prefill and decode agree).</p>`,
      `<p>Why users see it: "${q('tmlLoad')}" On our example, a decode step with B chats has B rows in each weight matmul (lesson 5.3): one chat alone is ${ALONE} row, with ${s.neighbours} neighbours it is ${BUSY}. Floors by our model, at the story's context length: ${fmtMs(s.floorAlone)} a step alone and ${fmtMs(s.floorBusy)} with ${BUSY} chats. Chats join and leave between steps (lesson 5.11), so one answer of a few hundred tokens meets many different row counts.</p>`,
    ],
    callout: { kind: 'warn', text: 'Same input giving the same bits twice is not enough. The bits must not depend on the neighbours.' },
    changes: [['~', 'deterministic is not batch-invariant']], metrics: chips('matmul rows', 'neighbours change', 'bits depend on load'),
    scene: () => tableCard('Four related properties', [['property', 14, 'start'], ['what must stay equal', 406, 'end']], [
      ['determinism', 'same call twice'],
      ['batch invariance', 'any neighbours'],
      ['configuration', 'two kernel settings'],
      ['phase', 'prefill and decode'],
    ], 'repeatable is not invariant', 1),
  },
  {
    short: 'Why it changes', chapter: 'concept', title: 'Why a kernel changes its order with the batch',
    body: [
      `<p>A <b>kernel</b> is a small program that runs on the GPU. A weight matmul sums ${fmtInt(HIDDEN)} products for every output number (${fmtInt(HIDDEN)} is Qwen3-8B's hidden size, from its config). With many rows there is plenty of independent work and each GPU core can add a whole sum alone. With few rows, cores sit idle.</p>`,
      `<p>Kernel writers then spread each sum over more cores: "${q('tmlSplitK')}" Each chunk is added on its own, rounding on its own, and the partial sums are added after. "${q('tmlSplitKBreaks')}" FlashInfer: "${q('fiSplitK')}" Another trick at small batches: "${q('tmlSmall')}" Each tensor-core instruction may add in its own inner order.</p>`,
      `<p>The kernel library picks by shape: "${q('fiHeur')}" None of these choices is a bug. Each order is a valid way to sum, within rounding. The trouble is only that the choice follows the number of rows, which follows the load.</p>`,
    ],
    callout: { kind: 'tip', text: `Rule of thumb: ${FORMULA.mrows}.` },
    changes: [['~', 'kernel choice follows the row count']], metrics: chips('matmul', 'split or smaller tile', 'a different sum order'),
    scene: () => textCard('The kernel picks by row count', [
      'many rows: each core adds a whole sum',
      'few rows: idle cores, so split the sum',
      'or use a smaller tensor-core step',
      'each choice adds in another order',
    ], 'shape picks the order'),
  },
  {
    short: 'Toy switch', chapter: 'concept', title: 'A toy switch on Qwen3-8B\'s width',
    body: [
      `<p>Our toy shows the effect with plain arithmetic on a CPU (nothing here ran on a GPU). One token's ${fmtInt(HIDDEN)} activation numbers meet ${fmtInt(s.kern.outputs)} columns of weights, a stand-in for ${fmtInt(s.kern.outputs)} output numbers. Every product and every sum is rounded to a 32-bit float. <b>Single</b> keeps one running sum. <b>Split</b> cuts the products into ${s.split} chunks, sums each from zero, and adds the partials in order (${EXPR.chunks}). Our toy rule: a call with fewer than ${s.switchAt} rows uses Split, a bigger call uses Single. Real libraries use their own rules.</p>`,
      `<p>Result: the same kernel run twice differs in ${s.kern.rerunDiffer} outputs, but Single and Split differ in ${fmtInt(s.kern.differ)} of ${fmtInt(s.kern.outputs)}. The largest gap is ${s.fmt.maxAbs} on outputs up to ${s.fmt.maxOut}. Neither is exact: against a double-precision sum of the same products the largest errors are ${s.fmt.errSingle} (Single) and ${s.fmt.errSplit} (Split). The split one is closer here, which says nothing about real kernels. It shows that a different order is not a worse order, only a different one.</p>`,
      `<p>Would the choice of best token change? Among our ${fmtInt(s.kern.outputs)} outputs, ${s.kern.swapped} of ${fmtInt(s.kern.pairs)} pairs swap order. The smallest gap between neighbours is ${s.fmt.minGap}, larger than the largest difference ${s.fmt.maxAbs}, so no swap was possible. Greedy decoding only flips when the top two candidates are closer than the difference. That is rare per token (our reading), and a long answer has many tokens.</p>`,
    ],
    callout: { kind: 'insight', text: 'Almost every number changes in the last digits. The text changes only when two top candidates nearly tie.' },
    changes: [['+', `${fmtInt(s.kern.differ)} of ${fmtInt(s.kern.outputs)} outputs change bits`]], metrics: chips('one dot product', `${fmtInt(s.kern.differ)} of ${fmtInt(s.kern.outputs)} differ`, `${s.kern.swapped} order swaps`),
    scene: () => barsCard('Single against Split (our toy)', [
      { label: 'same bits', v: s.kern.same, text: fmtInt(s.kern.same), color: COL.hit },
      { label: 'different bits', v: s.kern.differ, text: fmtInt(s.kern.differ), color: COL.changed },
    ], 'a new order, new bits'),
  },
  {
    short: 'Attention', chapter: 'concept', title: 'Attention cuts its key/value list too',
    body: [
      `<p>In decode, each new token attends over the whole KV cache (lesson 5.7). With a short query and few requests, the kernel splits the cache list across cores and combines the pieces afterwards (split-KV). If the number of pieces depends on how many cores are free, the cut points move with the load.</p>`,
      `<p>Our arithmetic on a list of ${fmtInt(ATT.len)} tokens: cutting it into ${ATT.evenA} even pieces gives cuts at ${list(s.att.evenA)}; into ${ATT.evenB} pieces, ${list(s.att.evenB)}. They share ${s.att.sharedEven} cuts. A fixed size avoids that: "${q('tmlFixedSize')}" Their example: "${q('tmlFixedEx')}" Our check: size ${fmtInt(ATT.fixedSize)} gives cuts at ${list(s.att.fixed)} and a last piece of ${s.att.lastFixed}, whatever the load.</p>`,
      `<p>It also has to survive how the engine slices a request: "${q('tmlSlice')}" That includes chunked prefill (lesson 5.12). In vLLM ${VERSION}'s FlashAttention backend, the call is written as ${code('attSplits')} Our reading: with the switch on it asks for a single piece, and otherwise passes zero, which we take to mean "let the kernel decide". We did not run it.</p>`,
    ],
    callout: { kind: 'tip', text: 'Fix the size of each piece, not the number of pieces, and the cuts stay where they are.' },
    changes: [['~', 'fixed piece size, same cuts']], metrics: chips('decode attention', 'fewer parallel pieces', 'same cuts at any load'),
    scene: () => tableCard(`Cuts in a list of ${fmtInt(ATT.len)} tokens`, [['way', 14, 'start'], ['cut points', 406, 'end']], [
      [`even, ${ATT.evenA} pieces`, list(s.att.evenA)],
      [`even, ${ATT.evenB} pieces`, list(s.att.evenB)],
      [`fixed size ${fmtInt(ATT.fixedSize)}`, list(s.att.fixed)],
    ], 'fixed size keeps the cuts', 2),
  },
  {
    short: 'One flip', chapter: 'concept', title: 'From one flipped token to a different answer',
    body: [
      `<p>Greedy decoding picks the top token. If the top two are almost tied, a difference in the last digits can swap them. After that the two texts have different contexts, so every later token is computed from different input (our reading). Small number changes grow into different sentences.</p>`,
      `<p>In the Thinking Machines test, the ${EXPR.tmlSum} runs went one of two ways at token ${fmtInt(TML.firstSplit)}: ${fmtInt(TML.queens)} (${pct(s.tml.queensShare)}) one way, ${fmtInt(TML.nyc)} (${pct(s.tml.nycShare)}) the other. Over the whole ${fmtInt(TML.tokens)} tokens the runs spread into ${fmtInt(TML.unique)} different texts. Our arithmetic: the most common text appeared ${fmtInt(TML.common)} times, so ${fmtInt(s.tml.notCommon)} of ${fmtInt(TML.completions)} runs were something else. A flip that happens in under one percent of runs at one token adds up over a thousand tokens.</p>`,
      `<p>Whether it matters depends on the job. A chat answer that says one of two equal facts is harmless. A test that compares outputs, an evaluation you repeat over months, or reinforcement learning that scores the same tokens twice (vLLM's docs list it as a use, saying "${q('vdocWhy')}") all need the same bits.</p>`,
    ],
    callout: { kind: 'insight', text: 'One rare flip early in an answer is enough to change everything after it.' },
    changes: [['+', `${fmtInt(TML.nyc)} of ${fmtInt(TML.completions)} runs took the other path`]], metrics: chips(`token ${fmtInt(TML.firstSplit)}`, `${pct(s.tml.nycShare)} of runs`, `${fmtInt(TML.unique)} texts by the end`),
    scene: () => barsCard(`The split at token ${fmtInt(TML.firstSplit)} (their test)`, [
      { label: 'Queens', v: TML.queens, text: fmtInt(TML.queens), color: COL.hit },
      { label: 'New York City', v: TML.nyc, text: fmtInt(TML.nyc), color: COL.changed },
    ], 'a rare flip, a new text'),
  },
  {
    short: 'The switch', chapter: 'concept', title: 'The fix and its price',
    body: [
      `<p>The fix is to give every row the same order of additions whatever the batch: one kernel setting for all shapes ("${q('tmlOneKernel')}"), no split along the sum, fixed-size attention pieces. In vLLM ${VERSION} the switch is ${raw(`export ${CMD.env}`)} on the server (it is off by default: ${code('envDef')}). The docs: "${q('vdocWhat')}" They also say "${q('vdocBeta')}" and list ${code('vdocQwen')} among the tested models.</p>`,
      `<p>The price. vLLM's docs: "${q('vdocPerf')}" Thinking Machines measured their own kernels on Qwen3-8B on one GPU (type not stated): "${q('tmlPerfSetup')}" Total time: ${sec(TML.secDefault)} with vLLM's defaults, ${sec(TML.secDet)} with their first deterministic version (${EXPR.slow} = ${times(s.tml.slowDet)}), ${sec(TML.secBetter)} after an attention fix (${EXPR.slowB} = ${times(s.tml.slowBetter)}). They add: "${q('tmlPerfWhy')}" and, for matmul alone, "${q('tmlMatmul')}"</p>`,
      `<p>We found no measurement of vLLM ${VERSION} with the switch on, so treat their numbers as the order of magnitude and time your own workload. FlashInfer has a separate, kernel-level flag: "${q('fiFlag')}" The post adds: "${q('fiBackend')}" It says: "${q('fiVersion')}" That list does not include Hopper, so it is not our H100 case. They also warn that "${q('fiScale')}" Invariant kernels need invariant inputs around them.</p>`,
    ],
    callout: { kind: 'warn', text: 'The switch costs speed. Measure your own workload before you turn it on for everything.' },
    changes: [['-', `${sec(TML.secDefault)} to ${sec(TML.secDet)}, then ${sec(TML.secBetter)}`]], metrics: chips('server switch', `${times(s.tml.slowBetter)} to ${times(s.tml.slowDet)} time`, 'same text at any load'),
    scene: () => barsCard('Qwen3-8B, total time (their test)', [
      { label: 'vLLM default', v: TML.secDefault, text: sec(TML.secDefault), color: COL.hit },
      { label: 'deterministic', v: TML.secDet, text: sec(TML.secDet), color: COL.changed },
      { label: 'better attn', v: TML.secBetter, text: sec(TML.secBetter), color: COL.mixed },
    ], 'invariance costs time'),
  },
  {
    short: 'Other traps', chapter: 'concept', title: 'Other numerical traps that show up only sometimes',
    body: [
      `<p>Anthropic's postmortem (the bugs it describes ran on Anthropic's TPU servers, not on vLLM) describes the same family. A sampling step ran in two precisions: "${q('anPrecision')}" After a rewrite, "${q('anTopk')}" A top-k step finds the few most likely tokens, and the approximate version was wrong only in some setups. The earlier workaround had hidden it: "${q('anMask')}" Their summary of how it felt: "${q('anSame')}"</p>`,
      `<p>Their fix: "${q('anExact')}" And the price: "${q('anCost')}"</p>`,
      `<p>A second case, from the vLLM blog on FP8 (an 8-bit number format) for the KV cache. Setup: Hopper GPUs, the Flash Attention 3 kernel, long context. "${q('fpHw')}" The test: "${q('fpDrop')}" (the sentence does not name the model). The fix, a two-level sum, "${q('fpFix')}" At a cost: "${q('fpCost')}" The post says "${q('fpB200')}" on the newer B200.</p>`,
    ],
    callout: { kind: 'warn', text: 'A fast shortcut can be wrong only for some batch sizes, some contexts or some hardware. Test across all three.' },
    changes: [['~', 'precision and shortcuts fail quietly']], metrics: chips('sampling, long context', `${FP8.bf16}% to ${FP8.fp8}%`, 'tests at every size'),
    scene: () => tableCard('Two quiet numeric faults', [['case', 14, 'start'], ['what happened', 406, 'end']], [
      ['approximate top-k', 'wrong at some batch sizes'],
      [`FP8 KV, ${FP8.ctxK}k needle`, `${FP8.bf16}% to ${FP8.fp8}%, fix ${FP8.fixed}%`],
    ], 'wrong, but only sometimes', 1),
  },
  {
    short: 'Catching it', chapter: 'concept', title: 'How to catch it',
    body: [
      `<p><b>Alone against crowd.</b> Send the same prompts at temperature zero once alone and once while many other requests run, then compare token ids. This is the pattern of the Thinking Machines test (our reading); use many prompts and long outputs, because a flip is rare per token.</p>`,
      `<p><b>Count unique texts.</b> Send one prompt many times at temperature zero and count the different texts. Their count was ${fmtInt(TML.unique)} of ${fmtInt(TML.completions)}; zero extra texts is the goal when the switch is on.</p>`,
      `<p><b>Record and replay.</b> SGLang's docs: "${q('sgDump')}" and "${q('sgReplay')}" Note that "${q('sgDefault')}" so turn recording on knowingly. Replay the same requests while you vary batch size, kernel settings or precision, one change at a time.</p>`,
      `<p><b>Evals on live traffic.</b> Anthropic: "${q('anEvals')}" and now "${q('anProd')}" Cheap checks help too: "${q('anDetect')}" Check the gaps after every change to kernels, precision, sampling or KV format.</p>`,
    ],
    callout: { kind: 'tip', text: 'Change one thing at a time, and compare tokens, not impressions.' },
    changes: [['+', 'alone-against-crowd test']], metrics: chips('release and live', 'replays and evals', 'a flip you can see'),
    scene: () => textCard('Four ways to catch it', [
      'alone against crowd, compare token ids',
      'one prompt many times, count the texts',
      'record real requests and replay them',
      'evals and checks on live traffic',
    ], 'compare, then change one thing'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What to remember',
    body: [
      `<p>Why: floating-point sums depend on the order of additions, and GPU kernels choose the order from the number of rows, which depends on the load. Where: matmul (split along the sum, smaller instructions) and decode attention (split-KV). What it looks like: the last digits change for almost every number and the text changes only when two top candidates nearly tie, rarely per token but often over a long answer.</p>`,
      `<p>The fix is real but not free. In vLLM ${VERSION} it is a switch (${code('envDef')} by default) that is in beta, with a speed price that Thinking Machines measured at ${times(s.tml.slowBetter)} to ${times(s.tml.slowDet)} on Qwen3-8B (their kernels, not vLLM's). Other numeric faults, like approximate top-k or FP8 accumulation, need tests that vary batch size and context length.</p>`,
      `<p>Next: long prompts without stalls (lesson 5.12).</p>`,
    ],
    callout: { kind: 'tip', text: 'Decide if you need the same bits at any load. If you do, switch it on and test; if not, watch quality.' },
    changes: [['+', 'batch size in every numeric test']], metrics: chips('all', 'order of additions', 'vary batch in tests'),
    scene: () => textCard('Same prompt, different answer', [
      'cause: sum order follows the row count',
      'places: matmul split, attention split',
      'fix: one order for every batch',
      'price: speed, so measure it',
    ], 'order follows load'),
  },
];

export const lesson = {
  id: 't5-same-prompt-different', number: '5.11a', track: 'Track 5: Inference engineering', section: 'C. Batching and scheduling',
  title: 'Same prompt, different answer: batch invariance and numerical traps',
  summary: `Why the same prompt at temperature zero can give different text depending on batch size or kernel choice, what the fix costs, and how to catch it. Running example: Qwen3-8B on one H100, vLLM ${VERSION}.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '5.12 Long prompts without stalls', nextHref: '#/5.12/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why neighbours change your answer', step: 3 },
    { text: 'Where kernels change the sum order', step: 4 },
    { text: 'What the switch costs', step: 8 },
    { text: 'How to catch it', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t5-same-prompt-different.py', import.meta.url), 'The same numbers added in different orders, one token\'s dot products with two reduction orders, and the attention cut points. Change the chunk count or the seed and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t5-same-prompt-different/math.js'),
  },
};
