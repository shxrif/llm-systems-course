// Lesson 5.29: structured output. Every fact comes from ./math.js; no number is typed here
// (tests/check-structured.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, TOY, MLC, VOCAB_PAPER, MASK_US, ABLATION, LLG, COVER, ENGINES, COMPILE_S, TPOT_MS, VLLM, REPLY, BATCH, WORD_BITS, BLOCK,
  VERSION, SOURCES, CHECKED, WORK, DEEPER, fmtInt, fmtMs, fmtUs, fmtKB, fmtMB, times, pct, f2,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const sec = (x) => `${x.toFixed(2)} s`;
const ms2 = (x) => `${x.toFixed(2)} ms`;

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'You asked for JSON. Will it parse?',
    body: [
      `<p>An app calls the model and parses the reply as JSON. Asking nicely in the prompt usually works, but not always. In an outside test (JSONSchemaBench, a small Llama model, real schemas) the model alone produced matching output for ${pct(COVER[0].empirical, 0)} of the GlaiveAI schemas; for ${pct(s.noneMiss, 0)} it did not.</p>`,
      `<p>Serving engines fix this with <b>structured output</b> (also called constrained decoding): at every step the engine forbids the tokens that would break the format, so the model can only write text that fits.</p>`,
      `<p>We follow one chat on one H100 with Qwen3-8B and vLLM ${VERSION}, as in lessons 5.25 to 5.28a, and ask: how is the guarantee made, what exactly does it promise, and what does it cost per token, with and without speculative decoding?</p>`,
    ],
    callout: { kind: 'insight', text: 'A prompt asks for a format; a grammar in the engine forces it.' },
    changes: [['+', 'a format the reply must follow']], metrics: chips('—', '—', `${pct(COVER[0].empirical, 0)} without a grammar`),
    scene: () => barsCard('Schemas where the output matched', [
      { label: 'prompt only', v: COVER[0].empirical, text: pct(COVER[0].empirical, 0), color: COL.changed },
      { label: 'with XGrammar', v: COVER[4].empirical, text: pct(COVER[4].empirical, 0), color: COL.hit },
      { label: 'with Guidance', v: COVER[1].empirical, text: pct(COVER[1].empirical, 0), color: COL.hit },
    ], 'prompting is not enough'),
  },
  {
    short: 'The mask', chapter: 'concept', title: 'Forbidden tokens get probability zero',
    body: [
      `<p>The model scores every token in its vocabulary at every step (lesson 5.5). The engine keeps a small machine for the format (a <b>grammar</b>: rules for what may come next) and asks it which tokens are allowed now. The rest are masked. XGrammar's paper puts it this way: their scores "are set to minus infinity, effectively assigning them zero probability", while the allowed tokens keep their relative chances.</p>`,
      `<p>Hugging Face's TGI describes the same loop in four steps: the grammar is compiled, the model runs, "${say('tgiMask')}" and then "${say('tgiUpdate')}"</p>`,
      `<p>The allowed tokens keep their relative chances, so within the format the model still writes what it would have written. The mask decides shape, not content.</p>`,
    ],
    callout: { kind: 'insight', text: 'Masking sets a forbidden token\'s score to minus infinity, so the sampler can never draw it.' },
    changes: [['+', 'mask before sampling']], metrics: chips('sampler input', 'one mask per position', 'only valid tokens'),
    scene: () => textCard('One step with a grammar', [
      'the model scores every token',
      'the grammar lists the allowed ones',
      'the rest get minus infinity',
      'sample, then advance the grammar',
    ], 'mask, then sample'),
  },
  {
    short: 'Mask size', chapter: 'concept', title: 'One bit per token',
    body: [
      `<p>vLLM stores the mask as bits: one bit per vocabulary token, packed in ${WORD_BITS}-bit words. In its code the mask array has this shape and type: ${code('words')}</p>`,
      `<p>For Qwen3-8B: ${EXPR.row} = ${fmtInt(s.m.bytes)} bytes, ${times(s.m.smaller, 0)} smaller than one byte per token. One row per sampled position. On the GPU a kernel applies it in blocks (${code('blockSize')}), ${s.m.blocks} blocks per row for this vocabulary.</p>`,
      `<p>So the mask is tiny to move: ${fmtKB(s.m.bytes)} per row, beside the gigabytes of weights read in every step. The work is in deciding which bits are set.</p>`,
    ],
    callout: { kind: 'tip', text: `Rule of thumb: ${FORMULA.row}.` },
    changes: [['+', `${fmtInt(s.m.bytes)} bytes per row`]], metrics: chips('built on CPU, applied on GPU', `${fmtKB(s.m.bytes)} per row`, 'a mask cheap to move'),
    scene: () => tableCard('The mask for Qwen3-8B', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['vocabulary', fmtInt(s.m.vocab)],
      ['words per row', fmtInt(s.m.words)],
      ['bytes per row', fmtInt(s.m.bytes)],
      ['kernel blocks', String(s.m.blocks)],
    ], `${fmtKB(s.m.bytes)} per row`, 2),
  },
  {
    short: 'The promise', chapter: 'concept', title: 'What "always valid" really promises',
    body: [
      `<p>The mask only allows tokens after which the text <i>can still</i> become valid. That is a promise about every prefix, not about the finished text. If generation stops early, for example at <code>max_tokens</code> (the request's cap on reply length), the reply can be cut in the middle of an object.</p>`,
      `<p>Our toy shows it. The format is ${raw(CMD.jsonExample)}: an object with one key "a" whose value is a whole number with no leading zero; the vocabulary has ${TOY.vocab.length} tokens; the "model" picks at random among the allowed ones; at most ${TOY.maxTokens} tokens; ${fmtInt(TOY.runs)} runs. Every one of the ${fmtInt(s.toy.validEos)} runs that ended by the grammar's own end token parsed as JSON. Of the ${fmtInt(s.toy.truncated)} runs cut at the limit, ${fmtInt(s.toy.badTrunc)} did not parse, such as ${raw(s.toy.example)}. These counts come from the toy's random picks and its short limit: they show that a cut can break the JSON, not how often it happens.</p>`,
      `<p>vLLM's docs add a second guard: "${say('promptTip')}" A model that knows the schema reaches the end sooner, and its values make more sense.</p>`,
    ],
    callout: { kind: 'warn', text: 'Check why generation stopped before you parse: a reply cut by the token limit is not guaranteed valid.' },
    changes: [['~', 'valid prefixes, not valid endings']], metrics: chips('stop rule', `${fmtInt(TOY.maxTokens)}-token limit in the toy`, `${fmtInt(s.toy.badTrunc)} broken`),
    scene: () => barsCard('Toy runs (our simulation)', [
      { label: 'ended, parse', v: s.toy.validEos, text: fmtInt(s.toy.validEos), color: COL.hit },
      { label: 'cut, parse', v: s.toy.validTrunc, text: fmtInt(s.toy.validTrunc), color: COL.mixed },
      { label: 'cut, broken', v: s.toy.badTrunc, text: fmtInt(s.toy.badTrunc), color: COL.changed },
    ], 'cut replies can break'),
  },
  {
    short: 'What to ask', chapter: 'concept', title: 'Formats and engines in vLLM',
    body: [
      `<p>A request picks one kind of format: ${CMD.kinds}. In that order: a fixed list of answers, a regular expression, a JSON Schema, a grammar, and a schema inside tags ("${say('structTag')}"). Send it as ${raw(CMD.soField)}; the OpenAI-style <code>response_format</code> with a JSON Schema maps onto the same thing.</p>`,
      `<p>Behind it sit <b>grammar engines</b> (libraries that turn the format into a mask): XGrammar, Guidance (the llguidance library) and Outlines. The flag is ${raw(CMD.backend)}, default ${code('backendAuto')}. With auto, vLLM tries XGrammar first and falls back to Guidance when XGrammar refuses the schema (Outlines in a few special cases).</p>`,
      `<p>Two limits: a request cannot pick its engine ("${say('noPerRequest')}" supported), and one vLLM server runs one grammar engine: "${say('oneBackend')}" (vLLM's word "engine" here means the server) Our reading of the code: with auto, a server that started on XGrammar will reject a later schema that only Guidance accepts. Set the engine yourself and test your schemas on it.</p>`,
    ],
    callout: { kind: 'warn', text: 'One engine per server: pick it explicitly and test every schema you will send.' },
    changes: [['+', 'choose one engine']], metrics: chips('server flag', 'one engine', 'predictable support'),
    scene: () => textCard('vLLM structured output', [
      'json, regex, grammar, choice, tags',
      'engines: XGrammar, Guidance, Outlines',
      'auto: XGrammar, else Guidance',
      'one engine per server',
    ], 'set the engine'),
  },
  {
    short: 'Support', chapter: 'concept', title: 'Accepting a schema is not obeying it',
    body: [
      `<p>No engine handles every JSON Schema keyword. vLLM checks the schema first. With the engine set to XGrammar it refuses what XGrammar cannot do (for example <code>multipleOf</code>, <code>uniqueItems</code>, some string formats); with auto it falls back to Guidance instead.</p>`,
      `<p>JSONSchemaBench measured three numbers per engine on the GlaiveAI schemas: <b>declared</b> (share of schemas the engine accepted), <b>empirical</b> (share where the output then matched) and <b>compliance</b> (empirical ÷ declared). ${ENGINES.map((c) => `${c.name}: ${f2(c.declared)}, ${f2(c.empirical)}, ${f2(c.compliance)}`).join('; ')}.</p>`,
      `<p>These are the engine versions of the paper's time, on a small model, older than the ones vLLM ${VERSION} pins, so read them as "why to test your own schemas", not as a ranking today. The paper does not split the failures by cause (cut replies, ignored keywords, bugs), except one: "${say('olTimeout')}" It also ran with a time limit, so a slow grammar counts as a failure.</p>`,
    ],
    callout: { kind: 'tip', text: 'Test each schema end to end: accepted, then output parsed and validated.' },
    changes: [['~', 'accepted ≠ always matched']], metrics: chips('schema check', 'a test set', `${pct(COVER[4].compliance, 0)} to ${pct(COVER[1].compliance, 0)} compliance`),
    scene: () => barsCard('Compliance, GlaiveAI schemas (paper)', ENGINES.map((c) => ({ label: c.name, v: c.compliance, text: f2(c.compliance), color: COL.hit })), 'test your schemas'),
  },
  {
    short: 'Fast masks', chapter: 'concept', title: 'Making the mask cheap',
    body: [
      `<p>The plain way checks every vocabulary token against the grammar at every step. XGrammar's paper timed that baseline at ${ms2(ABLATION[0].ms)} per token on Llama-3.1's vocabulary: about ${s.naiveSteps.toFixed(0)} plain Qwen3-8B steps' worth (our arithmetic; their CPU, not ours).</p>`,
      `<p>XGrammar notices that most tokens can be judged from where the parser is in the grammar alone, checks those once ahead of time and stores the answer (the <b>mask cache</b>), and checks the few others live. Their other steps merge parser states that behave alike (node merging), copy small rules into the rules that use them (rule inlining), and look a little ahead to rule out more tokens early (context expansion). Times: ${ABLATION.map((a) => `${a.label} ${ms2(a.ms)}`).join(', ')}. Adding the cache cut the time ${times(s.cacheX, 1)} (from the node-merging row); the whole chain ${times(s.ablationX, 0)}. Their summary for whole runs (µs is a microsecond, a millionth of a second; CFG is a context-free grammar, a set of rules for nested formats): "${say('xgSpeed')}" So ${fmtUs(MASK_US.xgJson)} is an upper bound for JSON; the ablation's last row is ${s.lastUs.toFixed(0)} µs.</p>`,
      `<p>Outlines builds a full index from grammar state to allowed tokens, so each step is a lookup that costs constant time on average (the Outlines paper's words). llguidance precomputes nothing: "${say('llgSpeed')}" Its README says of XGrammar's precompute: "${say('llgOnXg')}" The XGrammar paper gives no compile time of its own; the outside test in the next step measured a median of ${sec(COMPILE_S.xgrammar)} for XGrammar. All per-token times here were measured on the authors' CPUs with vocabularies of about ${fmtInt(VOCAB_PAPER)} tokens; Qwen3-8B's has ${fmtInt(s.m.vocab)}, and we do not scale the numbers.</p>`,
    ],
    callout: { kind: 'insight', text: 'Good engines spend tens of microseconds of CPU per mask row, not milliseconds.' },
    changes: [['-', `${ms2(ABLATION[0].ms)} → ${ms2(ABLATION[ABLATION.length - 1].ms)} per token (XGrammar)`]], metrics: chips('CPU', `${fmtUs(MASK_US.xgJson)} to ${fmtUs(MASK_US.xgXml)} per row`, times(s.ablationX, 0)),
    scene: () => tableCard('XGrammar ablation, ms per token', [['step', 14, 'start'], ['ms', 406, 'end']], ABLATION.map((a) => [a.label, a.ms.toFixed(3)]), 'precompute what you can', ABLATION.length - 1),
  },
  {
    short: 'Compile', chapter: 'concept', title: 'The one big cost: compiling a new schema',
    body: [
      `<p>Before the first token, the engine turns the schema into its grammar machine. In vLLM ${VERSION} this runs in a thread pool; the request waits in the state ${raw(CMD.waiting)} and the scheduler skips it until the grammar is ready, while other requests keep going. A new schema adds its compile time to that request's time to first token.</p>`,
      `<p>JSONSchemaBench's medians on the GlaiveAI schemas: Guidance ${sec(COMPILE_S.guidance)}, llama.cpp ${sec(COMPILE_S.llamacpp)}, Outlines ${sec(COMPILE_S.outlines)}, XGrammar ${sec(COMPILE_S.xgrammar)}. The first three ran inside llama.cpp; XGrammar's number is from a separate run on Hugging Face Transformers, so compare it only roughly. Take a ${REPLY}-token reply (our assumption). At our ${fmtMs(s.plain)} floor per token it takes ${fmtMs(s.reply, 0)}. XGrammar's compile is ${times(s.compile.xgrammar)} the reply, Outlines' ${times(s.compile.outlines, 1)} (our arithmetic, mixed machines).</p>`,
      `<p>The result is cached: ${code('cacheMB')} megabytes for XGrammar by default. Send the same schema again and only the first request pays. A regular expression gets a time limit (${code('regexS')} seconds) so a bad pattern cannot hang the server.</p>`,
    ],
    callout: { kind: 'tip', text: 'Reuse schemas, and warm each one with a request after the server starts.' },
    changes: [['+', 'first request with a schema waits']], metrics: chips('before the first token', `${sec(COMPILE_S.xgrammar)} XGrammar (paper)`, 'cached after'),
    scene: () => barsCard('Compile time, median (paper)', [
      { label: 'Guidance', v: COMPILE_S.guidance, text: sec(COMPILE_S.guidance), color: COL.hit },
      { label: 'llama.cpp', v: COMPILE_S.llamacpp, text: sec(COMPILE_S.llamacpp), color: COL.hit },
      { label: 'XGrammar', v: COMPILE_S.xgrammar, text: sec(COMPILE_S.xgrammar), color: COL.mixed },
      { label: 'Outlines', v: COMPILE_S.outlines, text: sec(COMPILE_S.outlines), color: COL.changed },
    ], 'pay once per schema'),
  },
  {
    short: 'Per step', chapter: 'concept', title: 'The mask every step, against the GPU step',
    body: [
      `<p>vLLM starts the GPU step without waiting, and the CPU fills the mask rows meanwhile; sampling then applies them. The CPU fills one row per structured request, one after another. The parallel path (slices of ${VLLM.parBatch} rows on a few threads) runs only when ${code('parCond')}, that is with ${CMD.parCond}.</p>`,
      `<p>Using XGrammar's upper bound of ${fmtUs(MASK_US.xgJson)} per row against our floor (lesson 5.12's model, not a measured step): one request costs ${pct(s.one.plain)} of a ${fmtMs(s.plain)} step; a whole ${REPLY}-token reply's masks ${fmtMs(s.one.replyMs, 1)}. With ${BATCH} structured requests the floor of the step grows to ${fmtMs(s.winB)} (every chat's cache is read), and the fill takes ${fmtMs(s.batchPlain.t)}, ${pct(s.batchPlain.share, 0)} of it, still hidden. Real steps are longer than floors, so these shares are upper figures.</p>`,
      `<p>Measured setups differ, so take each on its own. XGrammar's paper, MLC-LLM engine with Llama-3.1 8B: ${ms2(MLC.b1[0])} to ${ms2(MLC.b1[1])} per token at batch one, ${ms2(MLC.b16[0])} to ${ms2(MLC.b16[1])} at batch ${MLC.batches[1]} with JSON Schema. JSONSchemaBench, llama.cpp at batch one on an A100: Guidance ${ms2(TPOT_MS.guidance)} against ${ms2(TPOT_MS.none)} with no grammar, faster because it inserts forced text without asking the model (vLLM ${VERSION} lacks that; see forced tokens below); Outlines ${ms2(TPOT_MS.outlines)}. The same paper on Hugging Face Transformers had XGrammar at ${ms2(TPOT_MS.hfXgrammar)} against Guidance ${ms2(TPOT_MS.hfGuidance)}, a separate run the authors added because XGrammar does not run inside llama.cpp.</p>`,
    ],
    callout: { kind: 'insight', text: 'While the CPU fill is shorter than the GPU step, the mask is nearly free.' },
    changes: [['+', `${pct(s.batchPlain.share, 0)} of a step at ${BATCH} requests`]], metrics: chips('CPU, during the GPU pass', fmtMs(s.batchPlain.t), 'hidden'),
    scene: () => barsCard(`${BATCH} requests, no drafts (floor)`, [
      { label: 'GPU step', v: s.winB, text: fmtMs(s.winB), color: COL.own },
      { label: 'CPU fill', v: s.batchPlain.t, text: fmtMs(s.batchPlain.t), color: COL.mixed },
    ], 'hidden behind the GPU'),
  },
  {
    short: 'With drafts', chapter: 'concept', title: 'Grammar plus speculative decoding',
    body: [
      `<p>vLLM ${VERSION} runs both together. The target checks ${s.K} guesses plus one bonus position each round, so it needs ${s.rows} mask rows per request: ${code('stride')} The mask goes on the target's scores, then the rejection sampler runs (lesson 5.25): a draft token the grammar forbids has target chance zero and is rejected.</p>`,
      `<p>Our reading of the saved vLLM files: the mask goes on the target's scores only; we found no mask code on the drafter. The scheduler trims each draft after the first token the grammar refuses (the code line: ${code('trim')}). To fill the rows the CPU walks the draft through the grammar and then steps back with ${code('rollback')}.</p>`,
      `<p>The catch: at ${BATCH} requests the fill is one by one with or without drafts (the parallel path needs ${CMD.parCond}), but drafts make it ${s.rows} rows per request instead of one; above the threshold they also switch the parallel path off. The fill can hide only behind the target's pass, not behind the drafter's steps, which come after sampling (our reading). ${EXPR.batch} = ${fmtMs(s.batchSpec[0].t)} against a ${fmtMs(s.winBs)} target pass (floor): ${pct(s.batchSpec[0].share, 0)}. At llguidance's average ${fmtUs(MASK_US.llg)}: ${pct(s.batchSpec[1].share, 0)}. At ${fmtUs(MASK_US.xgXml)} (XGrammar's figure for XML and Python-like grammars, not JSON): ${pct(s.batchSpec[2].share, 0)}. Our arithmetic counts the fill only, every row as a full fill, on the authors' per-row costs: the CPU can become the limit. Nobody we found has measured it.</p>`,
    ],
    callout: { kind: 'warn', text: 'With drafts on, mask rows multiply and are filled serially: measure step time with and without the grammar.' },
    changes: [['+', `${s.rows} rows per request per round`]], metrics: chips('CPU, row by row', fmtMs(s.batchSpec[0].t), `${pct(s.batchSpec[0].share, 0)} of the pass`),
    scene: () => barsCard(`${BATCH} requests, ${s.K} guesses (our arithmetic)`, [
      { label: 'target pass', v: s.winBs, text: fmtMs(s.winBs), color: COL.own },
      ...s.batchSpec.map((b) => ({ label: `CPU at ${fmtUs(b.us)}`, v: b.t, text: fmtMs(b.t), color: b.share < 1 ? COL.mixed : COL.changed })),
    ], 'the CPU can catch up'),
  },
  {
    short: 'Forced tokens', chapter: 'concept', title: 'Where the grammar helps the drafter',
    body: [
      `<p>In a JSON reply many tokens are forced: braces, quotes, the key names of the schema. Where the grammar allows only one token, the masked target gives it chance one, so the acceptance rule ${FORMULA.accept} is one whatever the drafter thought. A drafter that proposes the forced token always wins there; one that proposes something else still loses the position.</p>`,
      `<p>The ceiling for one chat, mask cost ignored, if every position were forced and the drafter always proposed the forced token: all ${s.rows} positions accepted each round, ${fmtMs(s.forced.perWord)} per token, ${times(s.forced.speedup)} over plain decoding on our floor. Real replies are not all forced (values and free text are not), and no source we found measures speculation under a grammar.</p>`,
      `<p>Some engines skip the model for forced text altogether ("fast-forward"): "${say('ff')}" vLLM ${VERSION} does not do it yet (a code note says ${code('ffTodo')}). One more catch for metrics: vLLM's draft count is "${say('draftMetric')}" so compare the mean acceptance length, not only the rate. Turn on ${raw(CMD.specMetrics)} and read it from the reply: "${say('specField')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'A forced token is accepted for sure if the drafter proposed it; free values are where drafts still miss.' },
    changes: [['+', `ceiling ${times(s.forced.speedup)} if all forced`]], metrics: chips('acceptance', 'drafter must propose the forced token', `up to ${times(s.forced.speedup)}, one chat`),
    scene: () => tableCard('Every position forced (ceiling)', [['item', 14, 'start'], ['value', 406, 'end']], [
      ['accepted per round', String(s.forced.L)],
      ['round', fmtMs(s.round)],
      ['per token', fmtMs(s.forced.perWord)],
      ['speed-up', times(s.forced.speedup)],
    ], 'a ceiling, not a result', 3),
  },
  {
    short: 'Thinking', chapter: 'concept', title: 'Thinking models: when the grammar starts',
    body: [
      `<p>Qwen3 thinks before it answers: "${say('qwenThink')}" When vLLM runs with a reasoning parser (${code('qwenParser')}), the grammar leaves the thinking part alone and starts after the end-of-thinking token (${code('inReasoning')}). The parser is off by default (${code('reasonDefault')}), and then the grammar applies from the first token, thinking included.</p>`,
      `<p>For a service that only wants the JSON, turn thinking off: ${raw(CMD.thinkOff)}. Then the whole reply is under the grammar. It also matches lesson 5.28's drafter, which was trained with thinking off.</p>`,
      `<p>Two more settings matter for a thinking model. First, the name of the field. The thinking comes back in a <code>reasoning</code> field, which used to be called <code>reasoning_content</code>. vLLM warns: "${say('renameWarn')}" An old client then shows no thinking and no error.</p>`,
      `<p>Second, the thinking budget. A request can carry <code>thinking_token_budget</code>. The docs say: "${say('budgetStop')}" And: "${say('budgetNone')}" So a budget is a hard stop on the thinking, set per request. Our reading: it cuts the thinking short, so the answer may be worse, and you should test that on your own prompts. The docs give no quality numbers.</p>`,
      `<p>Grammars that contain special tokens (tool-call tags, end-of-thinking) need them as token ids, not text, in XGrammar; tool calling itself is lesson 10.9.</p>`,
    ],
    callout: { kind: 'tip', text: 'Pick one thinking setting for structured replies and use it for the drafter too.' },
    changes: [['~', 'thinking off for JSON replies']], metrics: chips('chat template', 'one setting', 'whole reply constrained'),
    scene: () => textCard('Qwen3 with a grammar', [
      'parser on: grammar after the thinking',
      'no parser: grammar from token one',
      'thinking off: grammar on the whole reply',
      'budget: a per-request cap on thinking',
      'use one setting everywhere',
    ], 'decide when it starts'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What it costs, in order',
    body: [
      `<p>Three costs. Compile: once per schema, from about nothing to seconds depending on the engine, and the request waits; cached after. Mask fill: tens of microseconds of CPU per row per step, hidden behind the GPU while it fits. Apply: a ${fmtKB(s.m.bytes)} row and one kernel, small.</p>`,
      `<p>What it buys: every prefix stays valid, so a reply that ends normally parses. What it does not: a cut reply, a right answer, or every schema keyword. With speculative decoding the rows multiply and the fill goes serial, so measure before you combine them.</p>`,
      `<p>Next: where quantization error comes from (lesson 5.30).</p>`,
    ],
    callout: { kind: 'tip', text: 'Set the engine, test the schemas, warm the cache, check the stop reason, measure with drafts on.' },
    changes: [['+', 'compile, fill, apply']], metrics: chips('all', 'three costs', 'valid prefixes'),
    scene: () => textCard('Structured output costs', [
      'compile: once per schema',
      'fill: CPU, every step, every row',
      'apply: one small GPU kernel',
      'with drafts: more rows, serial',
    ], 'compile, fill, apply'),
  },
];

export const lesson = {
  id: 'structured', number: '5.29', track: 'Track 5: Inference engineering', section: 'E. Shortcuts and controls',
  title: 'Structured output',
  summary: `How a grammar makes the model write valid JSON, what that guarantee really covers, and what it costs per token in vLLM ${VERSION}, alone and with speculative decoding.`,
  minutes: 15, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '5.30 Where quantization error comes from', nextHref: '#/5.30/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'How the mask works and how big it is', step: 2 },
    { text: 'What "always valid" promises', step: 4 },
    { text: 'Compile and per-step costs', step: 8 },
    { text: 'Grammar with speculative decoding', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./structured.py', import.meta.url), 'The mask size for Qwen3-8B, the toy grammar run, and the CPU time for the mask rows with drafts on. Change the vocabulary, the token limit or the per-row cost and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/structured/math.js'),
  },
};
