// Lesson 5.36: forgetting tokens. Every fact comes from ./math.js; no number is typed here
// (tests/check-evict.mjs fails if one is).
import {
  story, quiz, say, sayCode, EXPR, FORMULA, CMD, SETUP, SLLM, H2O, SNAP, MISTRAL, MLX, TOY, SINKS, RECENT, WIN, BUDGET, CTX, KV_TOK,
  VERSION, SOURCES, CHECKED, G, M, WORK, DEEPER, fmtInt, fmtGB, gb3, fmtMB, fmtKB, fmtMs, times, pct, f1, f2, f3,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), L = s.longRow, R = s.reqs, T = s.toy;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(sayCode(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const row = (name) => ({ steady: T.steady.find((x) => x.name === name), needle: T.needle.find((x) => x.name === name) });
const rec = row('recent'), sr = row('sinks + recent'), hr = row('heavy + recent'), rd = row('random');

const steps = [
  {
    short: 'The question', chapter: 'problem', title: 'Which tokens can the cache forget?',
    body: [
      `<p>Every token the model reads or writes adds a row to the cache (lesson 5.7). We follow Qwen3-8B on one H100 with vLLM ${VERSION}, as in lessons 5.34 and 5.35: ${fmtInt(KV_TOK)} bytes of cache per token, a pool of ${fmtGB(s.pool)} after the BF16 file (lesson 5.34; the reserve is not subtracted). Our chat holds ${CTX} tokens, so ${f1(R.chat)} such chats fit.</p>`,
      `<p>Forgetting means keeping only some of those rows. For our chat StreamingLLM's window forgets nothing: its cache, ${EXPR.win} tokens, is larger than the whole chat. (A ${pct(BUDGET)} budget keeps a share, ${s.chatBudget} of ${CTX} tokens, so it would drop here.) We want a case where the saving is big, so we need a long one. The longest context Qwen3-8B accepts is ${fmtInt(s.long)} tokens. One request there is ${fmtGB(L.full)}, and the pool holds ${f1(R.full)} of them.</p>`,
      `<p>Three questions: which tokens can go, how do we pick them, and what does it cost? We will see in the toy that the price depends on the question asked later. No source we found measures this on Qwen3-8B, so every quality figure below belongs to another model, and we name it.</p>`,
    ],
    callout: { kind: 'insight', text: 'A fixed-size cache saves nothing until the context outgrows it. A cache that is a share of the context saves at every length, but little on a short one.' },
    changes: [['+', `long case: ${fmtInt(s.long)} tokens`]], metrics: chips('the cache', `${fmtGB(L.full)} per request`, `${f1(R.full)} requests fit`),
    scene: () => barsCard('Requests that fit in the pool', [
      { label: `${CTX} tokens`, v: R.chat, text: f1(R.chat), color: COL.hit },
      { label: `${fmtInt(s.long)} tokens`, v: R.full, text: f1(R.full), color: COL.changed },
    ], 'long contexts crowd the pool'),
  },
  {
    short: 'Two windows', chapter: 'concept', title: 'Two different things are called a window',
    body: [
      `<p>A <b>window</b> means a token looks only at the last W tokens. There are two cases, and they are not the same.</p>`,
      `<p><b>Trained with a window.</b> ${SETUP.mistral}: each layer looks back W tokens, but the layer above sees what the layer below saw, so information reaches ${FORMULA.reach}. The paper: "${say('misSpan')}" That is its theoretical reach (${EXPR.reach}); how well the model uses it is a separate test the paper does not run (our reading). No layer ever needs older rows, so the engine can free them: "${say('misBuffer')}" In vLLM ${VERSION} the hybrid manager does this: sliding-window layers "${say('hybSlots')}" window of tokens. This forgetting is free, because the model was trained for it.</p>`,
      `<p><b>Cut after training.</b> The model was trained to see everything, and at serving time some rows are removed. StreamingLLM, H2O and SnapKV do this. The model never saw it in training, so the cut can cost quality and must be tested.</p>`,
      `<p>Qwen3-8B is the second kind: its config says ${raw('sliding_window')} is null and ${raw('use_sliding_window')} is false, with a longest context of ${fmtInt(s.long)} tokens. We cannot switch the first kind on for it. The rest of the lesson is about the second.</p>`,
    ],
    callout: { kind: 'warn', text: 'A window the model was trained with is free. A window cut in afterwards is a bet.' },
    changes: [['+', 'two cases: trained, or cut after']], metrics: chips('config and training', 'none or a bet', 'free or tested'),
    scene: () => tableCard('Two kinds of window', [['case', 14, 'start'], ['example', 406, 'end']], [
      ['trained with a window', 'Mistral 7B'],
      ['reach, by layers', fmtInt(s.reach)],
      ['cut after training', 'Qwen3-8B'],
      ['its window setting', 'none'],
    ], 'free, or a bet', 3),
  },
  {
    short: 'Window breaks', chapter: 'concept', title: 'The newest tokens alone break the model',
    body: [
      `<p>The simplest cut after training: keep the newest tokens and drop the rest. StreamingLLM's paper tried it. Setup: ${SETUP.sllm}. <b>Perplexity</b> is how surprised the model is by the real next word (lower is better). Keeping the newest ${fmtInt(WIN)} tokens gave ${f2(SLLM.ppl.window)}.</p>`,
      `<p>Keeping the first ${SINKS} tokens plus the newest ${fmtInt(RECENT)} gave ${f2(SLLM.ppl.sinks)}. Same cache size, about ${times(s.ppl.ratio)} better (our arithmetic). The tokens at the start, which hold nothing special, were doing a job.</p>`,
      `<p>These are language-modelling scores on one book, not answers to questions. Qwen3-8B was not tested.</p>`,
    ],
    callout: { kind: 'insight', text: 'Dropping the oldest tokens without keeping the first few makes the model fail at once.' },
    changes: [['+', `${f2(SLLM.ppl.window)} against ${f2(SLLM.ppl.sinks)}`]], metrics: chips('the paper, Llama-2-13B', `${f2(SLLM.ppl.window)} perplexity`, `${f2(SLLM.ppl.sinks)} with sinks`),
    scene: () => tableCard('Perplexity, Llama-2-13B (paper)', [['cache', 14, 'start'], ['perplexity', 406, 'end']], [
      [`newest ${fmtInt(WIN)}`, f2(SLLM.ppl.window)],
      [`${SINKS} first + ${fmtInt(RECENT)} newest`, f2(SLLM.ppl.sinks)],
      [`${SINKS} line breaks + ${fmtInt(RECENT)}`, f2(SLLM.ppl.newlines)],
    ], 'the first tokens matter', 1),
  },
  {
    short: 'Sinks', chapter: 'concept', title: 'Four tokens that hold the softmax steady',
    body: [
      `<p>Attention weights for one token add up to one (the softmax). When a new token has nothing special to look at, the spare weight still needs somewhere to go. Of the first tokens, the paper says: "${say('sllmSink')}" In their tests the spare weight lands on the first tokens, in nearly every layer. These are the <b>attention sinks</b>. Why a model learns this belongs to lesson 2.12; here we only use it.</p>`,
      `<p>It is position, not meaning: "${say('sllmPos')}" (the authors swapped the first ${SINKS} tokens for line breaks and got ${f2(SLLM.ppl.newlines)}). And "${say('sllmFour')}"</p>`,
      `<p>What they cost on Qwen3-8B: ${SINKS} × ${fmtInt(KV_TOK)} bytes = ${fmtKB(s.sinkBytes)} per request, ${pct(s.sinkShare, 1)} of a ${fmtInt(WIN)}-token cache. One detail of the method: positions are counted inside the cache, "${say('sllmCachePos')}" and for RoPE (the way the model marks where each token sits) they cache the keys before rotating them. Qwen3-8B uses RoPE (${raw('rope_theta')} in its config); the paper tested ${SETUP.sllmModels}, not Qwen.</p>`,
    ],
    callout: { kind: 'tip', text: 'Keep the first four tokens whatever they say; they are the sinks.' },
    changes: [['+', `${fmtKB(s.sinkBytes)} for the sinks`]], metrics: chips('first tokens', `${fmtKB(s.sinkBytes)} per request`, 'stable softmax'),
    scene: () => textCard('The cache after the cut', [
      'first four tokens: the sinks',
      'newest tokens: a rolling window',
      'positions counted inside the cache',
      'everything between: dropped',
    ], 'keep the first four'),
  },
  {
    short: 'Bytes', chapter: 'concept', title: 'A cache that stops growing',
    body: [
      `<p>StreamingLLM's cache is ${fmtInt(WIN)} tokens whatever the text length. For Qwen3-8B: ${FORMULA.cache} = ${fmtInt(WIN)} × ${fmtInt(KV_TOK)} bytes = ${fmtMB(s.winBytes)} per request. H2O's budget is a share of the context (${FORMULA.budget}), so it grows with the text: its speed tests use ${pct(BUDGET)} (its accuracy runs sweep ${H2O.budgetLo}% to ${H2O.budgetHi}%), which for ${fmtInt(s.long)} tokens is ${fmtInt(L.budgetTok)} kept.</p>`,
      `<p>The table shows gigabytes per request, BF16. At ${CTX} tokens the window row equals the full row: the cache is never full, so nothing is dropped, and the window saves only once the context passes ${fmtInt(WIN)}. The budget row keeps a share, so it saves at every length, though little on a short one.</p>`,
      `<p>At ${fmtInt(s.long)} tokens: full ${fmtGB(L.full)}, window ${fmtGB(L.window)} (${times(s.xWindow)} smaller), ${pct(BUDGET)} budget ${fmtGB(L.budget)} (${times(s.xBudget)} smaller). Our arithmetic from the model config; what these cuts do to quality is the subject of the next steps.</p>`,
    ],
    callout: { kind: 'tip', text: 'The saving is the context minus the cache you keep. A fixed window saves nothing below its size; a share-of-context budget saves at every length.' },
    changes: [['+', `${fmtGB(L.window)} per request, any length`]], metrics: chips('per request', `${fmtMB(s.winBytes)} for the window`, `${times(s.xWindow)} smaller`),
    scene: () => tableCard('GB per request, BF16', [['context', 14, 'start'], ['full', 160, 'end'], ['window', 280, 'end'], [pct(BUDGET), 406, 'end']],
      s.rows.map((r) => [fmtInt(r.n), gb3(r.full), gb3(r.window), gb3(r.budget)]), 'the window stops growing', 3),
  },
  {
    short: 'What it buys', chapter: 'concept', title: 'What the smaller cache buys',
    body: [
      `<p>Room. At ${fmtInt(s.long)} tokens the ${fmtGB(s.pool)} pool holds ${f1(R.full)} requests; with a ${fmtInt(WIN)}-token cache ${f1(R.window)} (${times(s.xWindow)}); with a ${pct(BUDGET)} budget ${f1(R.budget)} (${times(s.xBudget)}). Our arithmetic, reserve not subtracted. These are fractions, the pool divided by one request's cache; the whole requests used below (${s.whole.full}, ${s.whole.budget} and ${s.whole.window}) give slightly different ratios. They also assume steady state, with the cut made as tokens arrive. A cut made after the prompt (SnapKV, kvpress) still needs the full ${fmtGB(L.full)} per request while the prompt is read (our reading). If the FP8 cache of lesson 5.35 saves as much on top, the window gives ${times(s.stackWindow)} and the budget ${times(s.stackBudget)}, but we found no source in our saved set that measures quality for the two together on this model. H2O's paper tests its method with ${H2O.quantBits}-bit quantization on ${SETUP.h2oBig} (its Table ${H2O.quantTable}), which is not an FP8 cache on Qwen3-8B.</p>`,
      `<p>Time. A decode step reads every weight and every request's cache. By lesson 5.12's floor, ${s.same} requests at ${fmtInt(s.long)} tokens need at least ${fmtMs(s.stepSame.full.s)} per step, and the same ${s.same} requests with a ${fmtInt(WIN)}-token cache need ${fmtMs(s.stepSame.window.s)}, because there is less to read. These are floors by our model: ${G.bandwidthTBs} TB/s of memory bandwidth (an H100 SXM), every stored weight (${fmtGB(M.weightBytes)}, the embedding table included) read once per step, plus every request's cache. The attention maths is not counted, so real steps are longer, and nothing here is measured.</p>`,
      `<p>Fill the pool for each policy and our floor allows at most ${fmtInt(Math.round(s.tps.full))}, ${fmtInt(Math.round(s.tps.budget))} and ${fmtInt(Math.round(s.tps.window))} tokens per second (full, ${pct(BUDGET)} budget, window). The step floors behind them: ${s.whole.full} whole requests at ${fmtMs(s.stepFull.full.s)}, ${s.whole.budget} at ${fmtMs(s.stepFull.budget.s)}, ${s.whole.window} at ${fmtMs(s.stepFull.window.s)}. A floor on time is a ceiling on speed. That is room turned into batch size, not a measured speed; lesson 5.35's point holds: capacity is not speed.</p>`,
    ],
    callout: { kind: 'warn', text: 'These are floors for the cache bytes only. The price in quality comes next, and none of it is measured on this model.' },
    changes: [['+', `${f1(R.window)} requests fit`]], metrics: chips('GPU memory', 'quality, not measured', `${times(s.xWindow)} room, ${fmtMs(s.stepSame.window.s)} floor`),
    scene: () => barsCard(`Requests that fit, ${fmtInt(s.long)} tokens`, [
      { label: 'no forgetting', v: R.full, text: f1(R.full), color: COL.changed },
      { label: `${pct(BUDGET)} budget`, v: R.budget, text: f1(R.budget), color: COL.mixed },
      { label: 'window', v: R.window, text: f1(R.window), color: COL.hit },
    ], 'room, not speed'),
  },
  {
    short: 'Heavy hitters', chapter: 'concept', title: 'H2O: keep the tokens that get attention',
    body: [
      `<p>H2O starts from a measurement: "${say('h2oSparse')}", and each token's total attention follows a power law, so a few tokens, the <b>heavy hitters</b>, collect most of it ("${say('h2oPower')}"). Keep those and little is lost.</p>`,
      `<p>The rule: for each cached token, keep a running sum of the attention it received, "${say('h2oSum')}", so no future is needed. Over budget, drop the lowest sum. The budget is split evenly: the paper "${say('h2oEven')}" the heavy hitters and the newest tokens.</p>`,
      `<p>The price in the paper (${SETUP.h2oModels}): at ${pct(BUDGET)} and below it reached scores comparable to the full cache on most of the tasks tested (the paper: "${say('h2oMajority')}", so not all, our reading). Keeping only the heavy hitters or only the newest tokens fell short by ${H2O.drop[0]}% to ${H2O.drop[1]}% (${SETUP.h2oAblate}). Both halves matter. None of this is Qwen3-8B.</p>`,
      `<p>One catch for engines: the sums need the attention weights, and fast fused kernels do not write them out. kvpress marks one method as "${say('kvpLag')}" which suggests the others are not (our reading).</p>`,
    ],
    callout: { kind: 'insight', text: 'Heavy hitters alone and the newest tokens alone both fall short; the pair holds up on most tasks tested.' },
    changes: [['+', `a ${pct(BUDGET)} budget, half heavy and half newest`]], metrics: chips('per token score', 'needs the weights', `comparable, most tasks`),
    scene: () => textCard('H2O: what stays', [
      'score = attention received so far',
      'keep the top scores: heavy hitters',
      'keep the newest tokens',
      'half the budget each',
      'drop the rest',
    ], 'heavy hitters plus newest'),
  },
  {
    short: 'SnapKV', chapter: 'concept', title: 'SnapKV: choose from the prompt, once',
    body: [
      `<p>H2O and StreamingLLM manage what generation adds. SnapKV's authors say of H2O: "${say('snapVsH2o')}" SnapKV cuts the prompt. Its finding, in the paper's words: "${say('snapObs')}" So after reading the prompt, it looks at a stretch at the end (the observation window), lets each attention head vote for the earlier prompt positions it uses, smooths the votes over neighbours (a pooling kernel) and keeps the winners plus that last stretch, head by head. "${say('snapSelect')}" In its needle test it used the last ${SNAP.obs} tokens and a kernel of ${SNAP.pool}; the paper says both are "${say('snapCustom')}".</p>`,
      `<p>Results, with their setups. ${SETUP.snapSpeed}: ${SNAP.speed}× faster decoding at a ${SNAP.ctxK}K prompt; the baseline needed more than ${SNAP.baseMs} ms per token. The ${SNAP.mem}× is how much longer an input fits, not a memory ratio at ${SNAP.ctxK}K: "${say('snapOom')}" (batch ${SNAP.batch}; the paper's figure for this is ${SNAP.mem}×). ${SETUP.snapNeedle}: a ${SNAP.ratio}× cut, and "${say('snapNegl')}" On ${SNAP.datasets} long datasets it stayed comparable to the baseline.</p>`,
      `<p>Its limits, in the authors' words: "${say('snapLimit')}" So the memory used while the prompt is read is not lowered by it (our reading). And the choice depends on the question: "${say('snapInstr')}".</p>`,
    ],
    callout: { kind: 'warn', text: 'SnapKV picks tokens using the question at the end of the prompt. Change the question and the best picks change.' },
    changes: [['+', 'one cut, after the prompt, per head']], metrics: chips('after the prompt', 'needs the question', `${SNAP.speed}× decode (paper)`),
    scene: () => textCard('SnapKV: one cut', [
      'read the whole prompt first',
      'look at its last stretch',
      'each head votes for prompt positions',
      'keep the votes plus that stretch',
    ], 'cut the prompt, once'),
  },
  {
    short: 'Toy', chapter: 'concept', title: 'A toy: which tokens survive',
    body: [
      `<p>A toy to watch the rules work. It uses made-up scores and measures nothing about Qwen3-8B. A context of ${TOY.n} tokens; every query scores every token with noise, plus a big bonus for the first ${SINKS} tokens (the sinks, whose values add nothing: our assumption), ${TOY.heavy} fixed heavy tokens, and the newest ${TOY.recentSpan}. We keep ${TOY.budget} tokens (${pct(BUDGET)}), take the softmax over the kept tokens only, which is what a smaller cache does, and measure how far the output moves, relative to the full output. Random numbers are Park-Miller, the same in the Python cell.</p>`,
      `<p>Keeping the newest ${TOY.budget}: error ${f3(rec.steady.err)}, with ${f3(rec.steady.mass)} of the attention kept. Sinks plus newest: ${f3(sr.steady.err)} (${f3(sr.steady.mass)} kept). Heavy hitters plus newest, chosen from ${TOY.obs} earlier queries: ${f3(hr.steady.err)} (${f3(hr.steady.mass)} kept). Random: ${f3(rd.steady.err)}. An error can be bigger than one, the size of the output itself, because the first tokens soak up much of the softmax and carry no value (our assumption). Drop them and the softmax over what is left scales the remaining weights up, so the output can move by more than its own size (our reading).</p>`,
      `<p>The heavy-hitter rule found all ${s.toy.sinksInHeavy} sinks by itself, because they collect attention. It wins here because we planted the heavy tokens: the toy shows how the rules behave, not how often a real model has such tokens.</p>`,
    ],
    callout: { kind: 'insight', text: 'Score by attention and the sinks come out on their own; but the toy wins by construction.' },
    changes: [['+', `error ${f3(hr.steady.err)} against ${f3(rec.steady.err)}`]], metrics: chips('toy, made-up scores', `${TOY.budget} of ${TOY.n} kept`, `${f3(hr.steady.err)} error`),
    scene: () => barsCard('Output error, steady queries (toy)', [
      { label: 'newest only', v: rec.steady.err, text: f3(rec.steady.err), color: COL.changed },
      { label: 'sinks + newest', v: sr.steady.err, text: f3(sr.steady.err), color: COL.mixed },
      { label: 'heavy + newest', v: hr.steady.err, text: f3(hr.steady.err), color: COL.hit },
      { label: 'random', v: rd.steady.err, text: f3(rd.steady.err), color: COL.own },
    ], 'a toy, made-up scores'),
  },
  {
    short: 'The price', chapter: 'concept', title: 'Toy: when the question needs an old token',
    body: [
      `<p>Now each query also loves one old token, a needle: the fact a question about a document needs. The cut was made before the question was known. Errors: newest only ${f3(rec.needle.err)}, sinks plus newest ${f3(sr.needle.err)}, heavy plus newest ${f3(hr.needle.err)}, random ${f3(rd.needle.err)}. We placed the needle in the old part, outside the newest ${TOY.budget} tokens, so the first two lose it by construction; the toy only tests whether heavy scores or luck find it.</p>`,
      `<p>The needle survived in ${rec.needle.kept}, ${sr.needle.kept}, ${hr.needle.kept} and ${rd.needle.kept} of ${s.toy.needleQueries} queries (same order). The heavy-hitter rule kept it no better than random did: it picks by past attention, and nothing in the past pointed at the needle. Its error is still far below random's because the kept heavy tokens carry much of the output (our reading).</p>`,
      `<p>The sources say the same in their own words. StreamingLLM: "${say('sllmLimit')}" and "${say('sllmQA')}" kvpress warns that its ${raw('generate')} method cannot exclude the question from the compression, "${say('kvpQuestion')}".</p>`,
      `<p>Our arrangement of those sources, not a source's table: chat that needs the latest turns suits a window with sinks. A question that arrives after the cut, or changes between turns, can lose the evidence. A question known at cut time is where SnapKV-style selection fits.</p>`,
    ],
    callout: { kind: 'warn', text: 'A cut made before the question is known can drop the one token the question needs.' },
    changes: [['~', 'the price depends on the next question']], metrics: chips('toy and sources', 'lost evidence', `needle kept ${hr.needle.kept} of ${s.toy.needleQueries}`),
    scene: () => barsCard(`Needle kept, of ${s.toy.needleQueries} queries (toy)`, [
      { label: 'newest only', v: rec.needle.kept, text: String(rec.needle.kept), color: COL.changed },
      { label: 'sinks + newest', v: sr.needle.kept, text: String(sr.needle.kept), color: COL.changed },
      { label: 'heavy + newest', v: hr.needle.kept, text: String(hr.needle.kept), color: COL.mixed },
      { label: 'random', v: rd.needle.kept, text: String(rd.needle.kept), color: COL.own },
    ], 'the needle is usually lost'),
  },
  {
    short: 'Baselines', chapter: 'concept', title: 'The speed-ups, and what they were against',
    body: [
      `<p><b>H2O.</b> The paper's setup: "${say('h2oT4')} ${say('h2oModels')}" When the model and cache do not fit, "${say('h2oOffload')}" With a ${pct(BUDGET)} budget it "${say('h2oBase')}" ${H2O.tput.flexgen}×, ${H2O.tput.deepspeed}× and ${H2O.tput.accelerate}× (FlexGen, DeepSpeed Zero-Inference, Accelerate). The paper names two gains: "${say('h2oBatch')}" and "${say('h2oNoOff')}". In ${SETUP.h2oT3}, the ${SETUP.h2oSmall} baselines ran on the GPU at batch ${H2O.t67.baseBatch}: Accelerate ${H2O.t67.accelerate} and FlexGen ${H2O.t67.flexgen} tokens per second against ${H2O.t67.h2o} for H2O at batch ${H2O.t67.h2oBatch}. The ${SETUP.h2oBig} baselines in the same table all offload to the CPU. Against FlexGen at the same batch, latency fell ${H2O.lat[0]}× to ${H2O.lat[1]}× (${SETUP.h2oLat}).</p>`,
      `<p><b>StreamingLLM.</b> Up to ${SLLM.speed}×, against "${say('sllmRecomp')}" That baseline recomputes the window at every token; it is not a normal cache (${SETUP.sllmSpeed}).</p>`,
      `<p><b>SnapKV.</b> ${SNAP.speed}× faster decoding (${SETUP.snapSpeed}). A Hugging Face implementation, not a serving engine.</p>`,
      `<p>None of these is against a serving engine such as vLLM, and none was measured on Qwen3-8B. H2O's baselines are mostly offloading systems and, at the smaller model, small-batch GPU runs. Compare each with its own baseline, never with another row.</p>`,
    ],
    callout: { kind: 'warn', text: 'A speed-up against a baseline that offloads or recomputes is not a speed-up for an engine that does neither.' },
    changes: [['~', 'each gain has its own baseline']], metrics: chips('three papers', 'three baselines', 'not comparable'),
    scene: () => tableCard('Gains and their baselines (papers)', [['method', 14, 'start'], ['gain', 190, 'end'], ['against', 406, 'end']], [
      ['H2O vs FlexGen', `up to ${H2O.tput.flexgen}×`, 'offload, small batch'],
      ['H2O vs DeepSpeed', `up to ${H2O.tput.deepspeed}×`, 'offloading'],
      ['H2O vs Accelerate', `up to ${H2O.tput.accelerate}×`, 'offload, small batch'],
      ['StreamingLLM', `${SLLM.speed}×`, 'recomputing'],
      ['SnapKV', `${SNAP.speed}×`, 'full cache'],
    ], 'check the baseline', -1),
  },
  {
    short: 'What runs', chapter: 'concept', title: 'What you can actually run',
    body: [
      `<p><b>vLLM ${VERSION}</b>: we found no file named for H2O, SnapKV or StreamingLLM in its saved file tree. That was a search of file names only, so it cannot rule out code under another name. We found only an unrelated vision model, ${raw(CMD.hisparse)} (sparse attention with host offload, "${say('hisparse')}") and a sink attention file for models that define their own sink. Its attention-backends page lists a sink column: "${say('vllmSink')}", which we read as that kind of sink, not a cut policy (our reading). What it does have is the window support above, for models trained with a window. We found no switch to turn on, so this lesson is not a flag.</p>`,
      `<p><b>kvpress</b> (NVIDIA): "${say('kvpPrefill')}" It lists ${raw(CMD.snapPress)}, ${raw(CMD.streamPress)} ("${say('kvpStream')}") and ${raw(CMD.observedPress)}, the average attention seen while reading the prompt, which is H2O-style but not H2O's loop. Compression during generation is experimental: "${say('kvpDecode')}" ${raw(CMD.decodingPress)} wrapper. It wraps a Hugging Face transformers pipeline (${raw(CMD.kvpPipe)}), not vLLM. It lists ${code('kvpQwen')} among tested models, with no result saved here. For measuring it has an accuracy command and a notebook: "${say('kvpBench')}" We found no serving test in it.</p>`,
      `<p><b>mlx-lm</b> on a Mac: ${raw(CMD.mlxMax)} gives "${say('mlxRot')}" The code builds ${raw(CMD.rotating)} with ${MLX.keep} kept first tokens plus a window, the StreamingLLM shape (our reading). "${say('mlxSmall')}" A rotating cache cannot be quantized yet.</p>`,
      `<p><b>llama.cpp</b> server: ${raw(CMD.lcKeep)} sets the "${say('lcKeep')}" and ${raw(CMD.lcShift)} is "${say('lcShift')}" The README does not say how the shift chooses what to drop, so we name only the flags. Lesson 5.37 can try them.</p>`,
    ],
    callout: { kind: 'tip', text: 'To test the idea on Qwen3-8B, use kvpress or the paper code; for a laptop, use the rotating cache or the keep flag.' },
    changes: [['+', 'kvpress, mlx-lm, llama.cpp'], ['-', 'no vLLM switch found']], metrics: chips('outside the engine', 'a library or a flag', 'a test, not a setting'),
    scene: () => textCard('What you can run', [
      'vLLM: no policy found',
      'kvpress: cuts after the prompt',
      'mlx-lm: rotating cache, keeps four',
      'llama.cpp: keep and context shift',
    ], 'not a vLLM flag'),
  },
  {
    short: 'Your price', chapter: 'result', title: 'Find the price on your own traffic',
    body: [
      `<p>What forgetting can buy is ours to compute, in steady state with the cut made as tokens arrive: at ${fmtInt(s.long)} tokens, ${f1(R.full)} requests become ${f1(R.window)} with a ${fmtInt(WIN)}-token cache, or ${f1(R.budget)} with a ${pct(BUDGET)} budget, and a decode step has less to read. What it costs on Qwen3-8B is not known: the papers tested other models and other scores.</p>`,
      `<p>To find it: take the same prompts, run the full cache and each budget, with a long-context test such as needle or RULER and a decode-heavy test, ask the question after the cut as well as before, and report each score as a share of the full-cache score (the same recovery measure as lessons 5.34 and 5.35). Check memory while the prompt is read too: a cut that comes after the prompt does not lower that peak (our reading of SnapKV's stated limit).</p>`,
      `<p>Next: a quantized model on a laptop (lesson 5.37).</p>`,
    ],
    callout: { kind: 'tip', text: 'Count first, test the price on your questions, and compare with the full cache.' },
    changes: [['+', 'bytes known'], ['~', 'quality not measured here']], metrics: chips('your traffic', 'a test per policy', `${times(s.xWindow)} room, price open`),
    scene: () => textCard('Before you forget tokens', [
      'compare context with the cache',
      'pick trained window or cut after',
      'ask the question after the cut too',
      'score against the full cache',
    ], 'measure the price'),
  },
];

export const lesson = {
  id: 'evict', number: '5.36', track: 'Track 5: Inference engineering', section: 'F. Smaller numbers',
  title: 'Forgetting tokens',
  summary: `Which tokens a KV cache can drop (windows, sinks, heavy hitters), what that saves for Qwen3-8B on one H100, what the papers say it costs, and what you can actually run, since we found no switch for it in vLLM ${VERSION}.`,
  minutes: 17, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '5.37 A quantized model on a laptop', nextHref: '#/5.37/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Trained window against a cut after training', step: 2 },
    { text: 'Why four sinks matter', step: 4 },
    { text: 'The bytes and the room a smaller cache gives', step: 6 },
    { text: 'The price, and what was measured against what', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./evict.py', import.meta.url), 'The cache per request under three policies, the pool, the step floor, and the toy with made-up attention scores. Change the budget, the seed or the bonuses and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/evict/math.js'),
  },
};
