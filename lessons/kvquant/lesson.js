// Lesson 5.35: quantizing the KV cache. Every fact comes from ./math.js; no number is typed here
// (tests/check-kvquant.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, KIVI, HF, LLAMA, LOAD, HOPPER, BORROWED, DTYPES, TQ, DEMO, GROUP, LONG, CTX, M, KV_TOK, AWQ_FILE, FILE,
  VERSION, SOURCES, CHECKED, WORK, DEEPER, fmtInt, fmtMs, fmtGB, times, pct, f1, f2, fmtN,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const b = s.by, r = s.roof, L = s.long, ll = s.llama, d = s.demo;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const q = (k) => esc(say(k));
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (saves, costs, gets) => ({ saves: metric(saves, 'what it saves'), costs: metric(costs, 'what it costs'), gets: metric(gets, 'what you get') });
const mb = (x) => `${x.toFixed(1)} MB`;
const bits = (x) => `${x.toFixed(1)} bits`;
const ms = (x) => fmtMs(x);
const up = (x) => `+${pct(x)}`;
const floorLine = (bt) => `${bt.R} requests: ${ms(bt.bf.s)} (BF16 cache) against ${ms(bt.q.s)} (FP8), ${pct(bt.cut)} shorter`;

const steps = [
  {
    short: 'The question', chapter: 'problem', title: 'Fewer bytes for each cached number',
    body: [
      `<p>You serve Qwen3-8B with vLLM ${VERSION} on one H100, as in lessons 5.25 to 5.34. Every token a chat has seen leaves a key and a value behind in each layer: the <b>KV cache</b> (lesson 5.7). For this model it costs ${EXPR.kv}. One request (one chat) of ${CTX} tokens holds ${mb(s.per.mb)}; one of the model's longest context, ${fmtInt(LONG)} tokens, holds ${fmtGB(s.cfg.perLong)}.</p>`,
      `<p>Lesson 5.34 left a <b>pool</b> (the memory vLLM may fill with cache) of ${f2(s.pool.gb)} GB after the BF16 weight file: ${fmtN(s.pool.tokens)} tokens, which is ${f1(s.pool.req)} requests of ${CTX} tokens, or ${f1(s.pool.long)} of ${fmtInt(LONG)}. To <b>quantize</b> the cache is to store each of those numbers in fewer bits. The question for this lesson: with an 8-bit or a 4-bit cache, how many more requests fit, and what does it cost?</p>`,
      `<p>The cost has three parts, and we take them in order: bytes (capacity), time (bytes read at every step) and quality (the error). One warning for the whole lesson: no source we have measures a quantized cache on Qwen3-8B, and we ran no GPU. Sizes and step floors are our arithmetic. Speed and accuracy numbers belong to the studies that measured them, on their own models and cards, and we name the setup each time.</p>`,
    ],
    callout: { kind: 'insight', text: 'The cache is paid per token and per request, so it is the part of memory that grows with traffic.' },
    changes: [['+', `${fmtInt(s.cfg.kvTok)} bytes per token to shrink`]], metrics: chips('—', `${fmtInt(s.cfg.kvTok)} B per token`, `${f1(s.pool.req)} requests`),
    scene: () => barsCard('Bytes to hold, BF16', [
      { label: 'weights', v: FILE, text: fmtGB(FILE), color: COL.own },
      { label: `${CTX} tokens`, v: s.cfg.perReq, text: mb(s.per.mb), color: COL.mixed },
      { label: `${fmtInt(LONG)} tokens`, v: s.cfg.perLong, text: fmtGB(s.cfg.perLong), color: COL.changed },
    ], 'one request, one cache'),
  },
  {
    short: 'Scales', chapter: 'concept', title: 'Where does the scale go?',
    body: [
      `<p>To quantize a list of numbers is to keep, for each one, only the number of a level, and to store beside the list how levels map back: a <b>scale</b> (the gap between levels) and a <b>zero point</b> (where the first level sits). The error per number is at most about half a gap. Lesson 5.30 showed where that error comes from. The new question here is how many numbers share one scale.</p>`,
      `<p>That choice is the <b>grouping</b>. One scale for a whole tensor is the cheapest to store. One per head, per token (one row), per channel (one column, across tokens) or per group of ${GROUP} numbers costs more bits but follows the data. A shared scale is set by the largest number in its group: one big number stretches the gaps and crushes the small ones.</p>`,
      `<p>vLLM ${VERSION} offers two groupings for its FP8 cache. Its docs page: "${q('vdPerTensor')}" and "${q('vdPerHead')}" (the per-head kind needs the Flash Attention backend and the calibration path, described next). The code also lists cache types whose scales are computed ${code('vkDyn')} We found no doc and no test number for them, so we do not teach them.</p>`,
    ],
    callout: { kind: 'insight', text: 'The largest number in a group sets the gap for all of it.' },
    changes: [['+', 'a grouping to choose'], ['~', 'error follows the grouping']], metrics: chips('bits per number', 'a scale per group', 'error follows grouping'),
    scene: () => tableCard('What shares one scale', [['grouping', 14, 'start'], ['numbers sharing it', 406, 'end']], [
      ['per tensor', 'a layer\'s keys or values'],
      ['per head', 'one attention head'],
      ['per token', 'one row of the cache'],
      ['per channel', 'one column, all tokens'],
      ['per group', `${GROUP} numbers together`],
    ], 'the biggest number sets the gap', 4),
  },
  {
    short: 'Keys, values', chapter: 'concept', title: 'Keys and values need different scales',
    body: [
      `<p>An <b>outlier</b> is a number far larger than most of the others around it. The KIVI paper looked at real caches. Keys: "${q('kiviOutlier')}". Values: "${q('kiviNoPattern')}". KVQuant saw the same on LLaMA-7B: "${q('kvqValues')}" So one scale per key channel keeps the big channels from stretching the gaps of all the others, and the values have no such problem.</p>`,
      `<p>KIVI measured it on ${KIVI.tableModel} (their table of errors, averaged over layers and heads). Grouping keys per token gives almost ${KIVI.attnX} times the attention-score error of per channel. For values the order flips: per-token error is almost ${KIVI.valueX} times smaller than per channel. Their explanation: "${q('kiviSparse')}" Their rule: "${q('kiviOb3')}" Per token also suits values because a new token is just a new row: "${q('kiviStream')}".</p>`,
      `<p>Per channel has a price for keys. A channel's scale needs many tokens, so KIVI quantizes keys in groups of ${KIVI.group} tokens and keeps the newest ${KIVI.residual} in full precision (more on that when we reach four bits). KVQuant instead finds the scales ahead of time ("${q('kvqOffline')}") and, for keys, works before the rotary step (RoPE): "${q('kvqKeys')}". Why: "${q('kvqRope')}", so after that step the outlier channels are less consistent. The documented fp8 path of vLLM ${VERSION} has per-tensor and per-head scales (offline calibration with LLM Compressor is documented). Our reading of the docs page: it has no per-channel key scale and no step before the rotary one. The code also lists per-(token, head) types, which the docs do not describe.</p>`,
      `<p>A small demo shows the mechanism, with made-up numbers (seeded random keys, ${DEMO.channels} channels, two of them ${DEMO.boost} times larger; run it in the code cell). At ${d.four.bits} bits, the error on the ${d.four.ordinary} ordinary channels, as a share of their size: one scale per tensor ${pct(d.four.tensor)}, per token ${pct(d.four.token)}, per channel ${pct(d.four.channel)}. The tensor-wide scale is so wide that its error is bigger than the signal. At ${d.eight.bits} bits the same demo gives ${pct(d.eight.tensor)}, ${pct(d.eight.token)} and ${pct(d.eight.channel)}. This is a demo of the pattern, not a measurement of Qwen3-8B.</p>`,
    ],
    callout: { kind: 'tip', text: 'Keys: one scale per channel. Values: one scale per token.' },
    changes: [['~', 'keys per channel, values per token']], metrics: chips('same bits', 'keys need more care', 'keys per channel'),
    scene: () => barsCard(`Demo keys, ${d.four.bits} bits (made up)`, [
      { label: 'per tensor', v: d.four.tensor, text: pct(d.four.tensor), color: COL.changed },
      { label: 'per token', v: d.four.token, text: pct(d.four.token), color: COL.mixed },
      { label: 'per channel', v: d.four.channel, text: pct(d.four.channel), color: COL.hit },
    ], 'one big channel ruins a shared scale'),
  },
  {
    short: 'What vLLM does', chapter: 'concept', title: 'What vLLM stores, and how the docs and code differ',
    body: [
      `<p>The flag is ${raw(CMD.fp8)}. The default is ${raw('auto')} (in the code: ${code('vcAuto')}), which changes nothing: "${q('vcDoc')}" With fp8, vLLM writes each key and value as one byte (its table of storage types maps ${raw(CMD.fp8Name)} to bytes: ${code('vtFp8')}).</p>`,
      `<p>Each attention layer has a scale for Q, K and V. The code marks a scale as not loaded with an invalid value: "${q('vkInvalid')}" If the checkpoint supplies none, the code goes on to ${code('vkOne')}. The docs say the same of the no-calibration default: "${q('vdDefault')}" They advise more: "${q('vdRecommend')}" with LLM Compressor, which is also how you get one scale per head. The vLLM study ran everything uncalibrated: "${q('fbUncal')}"</p>`,
      `<p>With the Flash Attention 3 backend the docs add that "${q('vdFa3')}": the queries are quantized too. The vLLM team's TurboQuant study says of TurboQuant, which dequantizes before attention: "${q('tqStore')}" Our reading: because FP8 attention works on the stored bytes, with no dequantize step, an FP8 cache costs little per step. We ran no GPU; below we show our floors and the vLLM blog's measured fit on ${LLAMA.name}. It can also fail in its own way (the Hopper issue, below).</p>`,
      `<p>Docs and code disagree in ${VERSION}; we read the docs page (${raw('docs/features/quantization/quantized_kvcache.md')}) and ${raw('vllm/config/cache.py')} at that tag. The docs page names ${raw('auto')}, ${raw(CMD.fp8Name)}, ${raw(CMD.e4)} and ${raw(CMD.e5)}, and says it explains "${q('vdThree')}" but lists only ${DTYPES.docsListed}. The code's list of cache types has ${DTYPES.code} values, among them TurboQuant, NVFP4, and per-token-head INT4 and INT8. It lists ${raw(CMD.e5)}, but the Flash Attention backend's own list holds only ${raw(CMD.fp8Name)} and ${raw(CMD.e4)} (our reading of its code). We teach ${raw(CMD.fp8Name)} and trust nothing else as supported.</p>`,
    ],
    callout: { kind: 'warn', text: 'The cache dtype list in the code is far longer than the docs page; use what the docs and a test back.' },
    changes: [['+', 'one byte per number'], ['~', 'docs and code disagree']], metrics: chips('one byte per number', 'scales default to one', 'attention in FP8'),
    scene: () => textCard('Cache types in vLLM, v0.34.0', [
      'docs page: auto, fp8, fp8_e4m3, fp8_e5m2',
      `code: ${DTYPES.code} values, default auto`,
      'Flash Attention: fp8 and fp8_e4m3 only',
      'this lesson teaches fp8',
    ], 'docs and code disagree'),
  },
  {
    short: 'FP8 fits', chapter: 'concept', title: 'FP8: exactly twice the tokens',
    body: [
      `<p>An FP8 cache keeps one byte per number where BF16 keeps two, and one scale per tensor is nothing beside millions of numbers. So each token takes ${fmtInt(b.fp8.perTok)} bytes instead of ${fmtInt(b.bf16.perTok)}, and ${FORMULA.req} gives twice the requests: ${f1(b.bf16.req)} become ${f1(b.fp8.req)} at ${CTX} tokens, and ${f1(b.bf16.long)} become ${f1(b.fp8.long)} at ${fmtInt(LONG)}. The pool holds ${fmtN(b.fp8.tokens)} tokens: ${fmtN(s.fp8.extra)} more, as many as the pool held before. The vLLM team's TurboQuant study states the same factor, at their load and models: "${q('tqFp8')}"</p>`,
      `<p>It stacks with lesson 5.34. The AWQ file leaves a pool of ${f2(s.awq.gb)} GB: ${f1(s.awq.bf)} requests of ${CTX} tokens with a BF16 cache, ${f1(s.awq.fp8)} with FP8. The two savings multiply, and the cache grows with context: at ${fmtInt(LONG)} tokens one request's cache (${fmtGB(s.cfg.perLong)}) is about as big as the whole AWQ file (${fmtGB(AWQ_FILE)}).</p>`,
      `<p>These counts are best cases. The reserve for activations and graphs is not subtracted, as in lesson 5.34. And the pool only binds when more requests are waiting than fit.</p>`,
    ],
    callout: { kind: 'tip', text: FORMULA.req },
    changes: [['+', `${fmtN(s.fp8.extra)} more tokens in the pool`], ['-', `${fmtInt(b.bf16.perTok)} to ${fmtInt(b.fp8.perTok)} bytes per token`]],
    metrics: chips(`${fmtN(s.fp8.extra)} tokens`, 'one scale per tensor', `${f1(b.fp8.req)} requests`),
    scene: () => barsCard(`Requests of ${CTX} tokens that fit`, [
      { label: 'BF16 cache', v: b.bf16.req, text: f1(b.bf16.req), color: COL.changed },
      { label: 'FP8 cache', v: b.fp8.req, text: f1(b.fp8.req), color: COL.hit },
      { label: 'BF16, AWQ', v: s.awq.bf, text: f1(s.awq.bf), color: COL.mixed },
      { label: 'FP8, AWQ', v: s.awq.fp8, text: f1(s.awq.fp8), color: COL.hit },
    ], 'one byte instead of two'),
  },
  {
    short: 'Four bits', chapter: 'concept', title: 'Four bits is not four times',
    body: [
      `<p>A four-bit cache needs a scale and a zero point for each group: ${EXPR.group} (our assumption; we did not read the layout of the library behind Hugging Face's cache). So ${FORMULA.bits}: ${EXPR.g4} = ${bits(b.g4.bits)}, which is ${times(b.g4.x)} smaller, not ${times(s.four.vsFour, 0)}. On our pool: ${f1(b.g4.req)} requests of ${CTX} tokens, ${f1(b.g4.long)} of ${fmtInt(LONG)}. This is a format size, not an option of vLLM ${VERSION}: the vLLM four-bit path the studies tested is TurboQuant (in the quality step). Bits are rounded to one decimal here; the ratios come from the unrounded value. The same arithmetic makes an 8-bit grouped cache ${bits(b.g8.bits)} (${times(b.g8.x)}), a little worse than vLLM's FP8, which keeps one scale per tensor.</p>`,
      `<p>A second cost: the newest tokens stay in BF16. KIVI: "${q('kiviSetup')}" At most ${KIVI.residual} tokens sit in that window. As a worst case, with a full window and KIVI's two-bit setting (${bits(s.eff.kiviBits)} per number with its group), the effective size is ${bits(s.eff.kivi)} (${times(s.eff.kiviX)}) at ${CTX} tokens and ${bits(s.eff.kiviLong)} (${times(s.eff.kiviLongX)}) at ${fmtInt(LONG)} (our arithmetic, with our assumed scale and zero point).</p>`,
      `<p>Hugging Face's cache has a window too; its defaults are ${HF.bits} bits, groups of ${HF.group} and a window of ${HF.residual} (${raw('nbits')}, ${raw('q_group_size')} and ${raw('residual_length')} in its code). Our reading of its code: the first update quantizes the whole prompt, <code>${esc(say('hfFirst'))}</code>, so after a prompt the window is empty and an ${CTX}-token prompt is ${bits(b.g4.bits)} (${times(b.g4.x)}). The window fills only as tokens are generated, and when it reaches its length it is quantized and emptied, so it holds fewer than ${HF.residual} tokens.</p>`,
      `<p>Measured savings are another quantity. KIVI's abstract reports ${KIVI.peak} times lower peak memory including the weights (${KIVI.model} in its introduction), up to ${KIVI.batch} times the batch size, and ${KIVI.tput[0]} to ${KIVI.tput[1]} times the throughput. Hugging Face's blog speaks of "${q('hfX25')}" (for int4), and "${q('hf128k')}" (${f1(s.four.hfBlogX)} times; the blog does not name the model beside it). Peak memory is measured over a whole run, and Hugging Face does not say what its figure covers, so none of these has to match our cache-only ratio.</p>`,
      `<p>The Hugging Face cache does its work differently from vLLM's. Our reading of its code (not timed): at each step it dequantizes the whole quantized part (${code('hfDequant')}), joins it to the window and the new token, and quantizes everything again when the window fills. Their blog gives the cost: "${q('hfEveryStep')}" And the docs warn: "${q('hfLatency')}"</p>`,
      `<p>The code and the blog also disagree on the grouping: the blog says "${q('hfPerToken')}", while the code comment says per channel, "${q('hfDocstring')}". We did not read the two backends' code, so we do not say which axis is which. So the rule of the keys-and-values step is not confirmed for the Hugging Face cache.</p>`,
      `<p>The TurboQuant study says of TurboQuant, which also dequantizes before attention: "${q('tqDeq')}" Our reading: saving memory by dequantizing every step spends time; FP8 attention avoids it by working on the stored bytes.</p>`,
    ],
    callout: { kind: 'warn', text: 'A four-bit cache is about three and a half times smaller, and a window of recent tokens in BF16 shrinks the gain a little.' },
    changes: [['~', `${bits(b.g4.bits)} per number, not four`], ['+', 'a BF16 window of recent tokens']], metrics: chips(`${times(b.g4.x)} smaller`, `${bits(b.g4.bits)}, not four`, `${f1(b.g4.req)} requests`),
    scene: () => tableCard('Our pool, by cache format', [['cache', 14, 'start'], ['bits', 170, 'end'], ['smaller', 250, 'end'], [`at ${CTX}`, 330, 'end'], [`at ${fmtInt(LONG)}`, 406, 'end']],
      s.rows.map((x) => [x.name, x.bits.toFixed(1), times(x.x), f1(x.req), f1(x.long)]), 'four bits cost more than four', 3),
  },
  {
    short: 'Not speed', chapter: 'concept', title: 'Capacity is not speed',
    body: [
      `<p>Capacity is how many requests the pool holds; speed is how long a step takes. A decode step reads the weights once and every request's cache. Lesson 5.12's floor model: ${FORMULA.floor} (the fewest milliseconds at peak rates; real steps are longer).</p>`,
      `<p>At ${CTX} tokens one request's cache is ${mb(s.per.mb)} with BF16 and ${mb(s.per.fp8Mb)} with FP8, against ${fmtN(s.per.weightsMb)} MB of weights. At one request the cache is ${pct(r.kvShareOne)} of the bytes read. The cache bytes read equal the weight bytes once the requests number ${FORMULA.meet}: ${fmtN(r.meets.bf)} requests with a BF16 cache, ${fmtN(r.meets.q)} with FP8 (our arithmetic). That count is where the two are equal, not where the gain starts: by our floors the gain grows with the number of requests, ${pct(r.cutOne)} at one request, ${pct(r.batches[0].cut)} at ${r.batches[0].R} and ${pct(r.batches[1].cut)} at ${r.batches[1].R}.</p>`,
      `<p>Floors, with the cache in BF16 and in FP8: ${r.batches.map(floorLine).join('; ')}.</p>`,
      `<p>At the counts the pool holds, the two floors are about the same: ${ms(r.atFull.bf.s)} for ${r.full.bf16} requests with BF16, ${ms(r.atFull.q.s)} for ${r.full.fp8} with FP8 (the counts are rounded down to whole requests). That is twice the requests for about one floor. At one new token per request per step, requests divided by the floor give ${fmtN(r.atFull.bf.tokensPerS)} against ${fmtN(r.atFull.q.tokensPerS)} per second by our floors (our arithmetic, not a measurement, and not to be set beside the blog's measured rates).</p>`,
      `<p>One more caveat. Per request, reading the cache takes ${f1(r.kvReadUs.bf)} µs at peak bandwidth (${f1(r.kvReadUs.q)} µs with FP8) and the matrix math ${f1(r.mathUs)} µs at peak speed (the layer matrices only, as in lesson 5.12's model: the output layer and the attention maths are not counted, so the true figure is higher), so by this model every step stays memory-bound. A real kernel does not reach peak math speed, so an FP8 step might turn compute-bound sooner. We have no measurement of either.</p>`,
    ],
    callout: { kind: 'insight', text: 'A smaller cache fits more requests at once; it lowers the floor of a step only when the cache is a big part of the bytes read.' },
    changes: [['+', `cache equals weights at ${fmtN(r.meets.bf)} requests`], ['-', `floor ${pct(r.batches[2].cut)} lower at ${r.batches[2].R} requests (our model)`]],
    metrics: chips('cache bytes read', 'little at one request', `floor ${pct(r.batches[2].cut)} lower`),
    scene: () => tableCard(`Step floor, ${CTX}-token requests`, [['requests', 14, 'start'], ['BF16 cache', 170, 'end'], ['FP8 cache', 290, 'end'], ['shorter', 406, 'end']],
      r.batches.map((x) => [String(x.R), ms(x.bf.s), ms(x.q.s), pct(x.cut)]), 'the cache matters as requests grow', 2),
  },
  {
    short: 'Measured', chapter: 'concept', title: 'A measured fit: short contexts lose a little, load wins',
    body: [
      `<p>The one measured speed fit we have is the vLLM FP8 blog's, on Llama-3.1-8B, not Qwen3-8B. Setup: "${q('fbH100')}", one request at a time: "${q('fbSetup')}" They fitted inter-token latency (<b>ITL</b>, the time between two output tokens) against input length: "${q('fbFit')}" FP8 starts a little higher and rises more slowly, so the lines cross: "${q('fbBreak')}" (Their summary table has one row for this: ${code('fbTable3')}. Read it as model, vLLM version, FP8 break-even in tokens, and ${pct(LLAMA.ratio, 0)}, the FP8 slope as a share of the BF16 slope, the two slopes quoted above. Our check of their numbers agrees.)</p>`,
      `<p>At our ${CTX} tokens, their rounded fit gives ${f2(ll.itl[0])} ms with a BF16 cache and ${f2(ll.itl[1])} ms with FP8: FP8 about ${pct(ll.slower)} slower per token (our arithmetic on their fit). Our reading: the two models are alike where it matters here: ${LLAMA.name} has ${LLAMA.layers} layers, ${LLAMA.kvHeads} KV heads of size ${LLAMA.headDim}, so ${fmtInt(ll.kvTok)} bytes per token against Qwen3-8B's ${fmtInt(KV_TOK)}. But their fit also depends on the kernel, the weight bytes and the intercept, which we cannot show match, and no source measures Qwen3-8B, so the ${pct(ll.slower)} is only a size hint. Our floor has no constant FP8 overhead, so it cannot show this short-context loss; only their fit does. Their advice: "${q('fbShort')}"</p>`,
      `<p>Under load it flips. Their load test on the same model and card: "${q('fbLoadSetup')}". Output tokens per second went from ${LOAD.tps[0]} to ${LOAD.tps[1]} (${up(ll.tpsGain)}) and median ITL from ${LOAD.itl[0]} ms to ${LOAD.itl[1]} ms (${pct(ll.itlCut)} lower). Our reading: our ${CTX}-token story is far below their break-even and far shorter than their load test. Neither is a measurement on our model or our contexts.</p>`,
    ],
    callout: { kind: 'warn', text: `At short contexts the cache is too small a share of each step for FP8 to pay; the blog's break-even is ${fmtInt(LLAMA.breakEven)} tokens.` },
    changes: [['~', `${up(ll.slower)} per token at ${CTX} tokens (their fit)`], ['+', `${up(ll.tpsGain)} tokens per second under load`]],
    metrics: chips('step time at load', `${pct(ll.slower)} slower at ${CTX}`, `${up(ll.tpsGain)} tokens/s`),
    scene: () => tableCard(`${LLAMA.name}, one H100 (their runs)`, [['', 14, 'start'], ['BF16 cache', 290, 'end'], ['FP8 cache', 406, 'end']], [
      [`ITL at ${CTX} tokens`, `${f2(ll.itl[0])} ms`, `${f2(ll.itl[1])} ms`],
      ['output tokens/s, load', String(LOAD.tps[0]), String(LOAD.tps[1])],
      ['median ITL, load', `${LOAD.itl[0]} ms`, `${LOAD.itl[1]} ms`],
    ], 'their setup, not ours', 1),
  },
  {
    short: 'Long context', chapter: 'concept', title: 'Where it binds: the longest context',
    body: [
      `<p>Our model's longest context is ${fmtInt(LONG)} tokens, and there the cache is the big term. One request's cache is ${fmtGB(s.cfg.perLong)} with BF16 and ${s.per.fp8GbLong.toFixed(2)} GB with FP8. The pool holds ${f1(b.bf16.long)} such requests, or ${f1(b.fp8.long)} with FP8; whole requests: ${L.fit.bf16} and ${L.fit.fp8}. The cache bytes equal the weight bytes at only ${f1(r.meets.bfLong)} requests with BF16, ${f1(r.meets.qLong)} with FP8.</p>`,
      `<p>By our floors at ${fmtInt(LONG)} tokens: ${L.fit.bf16} requests with a BF16 cache take ${ms(L.bf.s)}. The same ${L.fit.bf16} with FP8 take ${ms(L.same.s)}, ${pct(L.cutSame)} less. And ${L.fit.fp8} requests with FP8 take ${ms(L.fp.s)}, the same floor as the ${L.fit.bf16} with BF16: twice the requests for one floor. Floors, not measurements.</p>`,
      `<p>When the pool is the limit, what shows is waiting. The TurboQuant study ran Llama-3.3-70B on four H100s, where the cache has little room: "${q('tqTtft')}" (TTFT: time to first token.) With FP8: "${q('tqFp8Ttft')}" Their setups: ${code('tqSetup')}. At ${CTX} tokens our pool holds ${fmtN(r.full.bf16)} requests, far from that limit; at ${fmtInt(LONG)} it holds ${L.fit.bf16}, and the limit comes quickly. The longer the context, the more FP8 gives.</p>`,
    ],
    callout: { kind: 'insight', text: 'FP8 pays where the cache is big: long contexts and many requests, not a short chat.' },
    changes: [['+', `${L.fit.fp8} requests instead of ${L.fit.bf16} at ${fmtInt(LONG)} tokens`]], metrics: chips(`${L.fit.fp8} requests, not ${L.fit.bf16}`, 'one scale per tensor', `floor ${pct(L.cutSame)} lower`),
    scene: () => tableCard(`${fmtInt(LONG)}-token requests, floors`, [['cache', 14, 'start'], ['requests', 250, 'end'], ['step floor', 406, 'end']], [
      ['BF16', String(L.fit.bf16), ms(L.bf.s)],
      ['FP8', String(L.fit.fp8), ms(L.fp.s)],
      ['FP8, same count', String(L.fit.bf16), ms(L.same.s)],
    ], 'twice the requests, one floor', 1),
  },
  {
    short: 'Quality cost', chapter: 'concept', title: 'What it costs in quality (other models)',
    body: [
      `<p>No source we have measures a quantized cache on Qwen3-8B. Everything here is another model, so read it as a range, not a promise. FP8 first, from vLLM's study, run on Hopper cards with default sampling. Scores are given as <b>recovery</b>: ${raw(CMD.recovery)}. Its scales were left at the default, <b>uncalibrated</b> (calibration comes in the last steps): "${q('fbUncal')}" Reasoning, on Qwen3-30B-A3B-Thinking: "${q('fbThinking')}" On Qwen3.5-27B: "${q('fbQwen35')}" Long retrieval (finding facts in long text; AUC@${HOPPER.ctxK}k is the blog's score for it at a context of ${HOPPER.ctxK}k tokens, and we did not save its exact definition), on Llama-3.3-70B: "${q('fbMrcr')}" On Qwen3-30B-A3B-Instruct: "${q('fbMrcr2')}". Runs were repeated: "${q('fbReps')}"</p>`,
      `<p>Four bits next. The four-bit method the vLLM team tested is <b>TurboQuant</b> ("${q('tqVersion')}", on ${code('tqSetup')}). Its names, from the study: "${q('tqNc')}" and "${q('tqK8v4')}" (nc is norm correction). The code of ${VERSION} lists a TurboQuant cache type (${raw(CMD.tq)}), but the docs page does not teach it, so we teach only ${raw(CMD.fp8Name)}. The study: "${q('tq4bit')}" Its recovery on reasoning, on Qwen3-30B-A3B-Thinking: "${q('tq4Recovery')}". On long retrieval, on Qwen3-30B-A3B-Instruct: "${q('tqSafe')}" On that retrieval test, 4bit-nc scored ${pct(TQ.retr[0])} against ${pct(TQ.retr[1])} for BF16.</p>`,
      `<p>Below four bits, the study says of its three-bit variants: "${q('tq3bit')}" The study ties the length effect to these variants: "${q('tqLong')}" It costs time too. Overhead means extra latency against BF16. For all TurboQuant variants on Llama-3.3-70B: "${q('tqLat')}" Throughput is the share of BF16 speed kept: for all TurboQuant variants on the same model it falls "${q('tqTput')}" So 4bit-nc keeps ${pct(TQ.tput[0], 0)} of BF16 throughput and 3bit-nc ${pct(TQ.tput[1], 0)}. And it is limited to some models: "${q('tqStd')}".</p>`,
      `<p>The research end: KIVI is "${q('kiviNoTune')}". KVQuant, with scales found ahead of time and the largest one per cent of numbers kept apart, reports "${q('kvq3bit')}" (perplexity is how surprised a model is by real text; lower is better; it needs calibration, and no engine in our sources ships it). Hugging Face reports that its int4 "${q('hfQuality')}" on Llama-2-7b-chat perplexity; the plot values are an image we did not save. The vLLM blog's own verdict on FP8: "${q('fbDefault')}".</p>`,
    ],
    callout: { kind: 'warn', text: 'FP8 loses little on the models measured; four bits costs some accuracy, time and throughput; the three-bit variants lose more at long length; none of it is a Qwen3-8B number.' },
    changes: [['~', 'quality: borrowed, other models'], ['+', 'four bits costs more than FP8']], metrics: chips('borrowed numbers', 'more at fewer bits', 'no Qwen3-8B number'),
    scene: () => tableCard('Borrowed, not Qwen3-8B', [['cache', 14, 'start'], ['model', 120, 'start'], ['recovery', 406, 'end']], [
      ['FP8', BORROWED.thinking.model, `lowest ${pct(BORROWED.thinking.worst, 0)}`],
      ['FP8', BORROWED.q35.model, `lowest ${pct(BORROWED.q35.worst, 0)}`],
      ['4bit-nc', BORROWED.tq4.model, `average ${pct(BORROWED.tq4.avg, 0)}`],
    ], 'other models, other setups', 2),
  },
  {
    short: 'Hopper issue', chapter: 'concept', title: 'The Hopper FP8 accuracy issue, and what we could not check',
    body: [
      `<p>Fast FP8 attention had a bug on Hopper cards (the H100 generation). The vLLM blog's test hides one fact (the needle) in a very long text and asks for it back: "${q('fbHopper')}". The cause: "${q('fbAccum')}" When the attention weights are multiplied by the values, the dimension that is summed over is the context length, so a long context means a long sum. The fix, a two-level accumulation in the flash-attention repository, "${q('fbFix')}". On the B200: "${q('fbB200')}"</p>`,
      `<p>Our reading of what that means for us: ${pct(HOPPER.bf16, 0)}, ${pct(HOPPER.before, 0)} and ${pct(HOPPER.after, 0)} come from one needle test at ${HOPPER.ctxK}k tokens, and the blog puts the trouble at ${HOPPER.dimK}K or more. Both of our contexts, ${CTX} and ${fmtInt(LONG)}, are below that. But the blog's bug example is that one test, its other plots are images we did not save, and no saved source covers Qwen3-8B at ${fmtInt(LONG)} tokens. We do not call it safe or broken; we call it untested here.</p>`,
      `<p>What we could not verify. The blog tested v0.10.2 and v0.19.1; ${VERSION} is later. The fix lives in the flash-attention repository, not in the vLLM files we saved, so we cannot say it is in the ${VERSION} build. A test at long context on your own card is the only answer.</p>`,
    ],
    callout: { kind: 'warn', text: 'Test FP8 at your longest context on your card: the Hopper fix is not something we could confirm in this version.' },
    changes: [['~', `${pct(HOPPER.bf16, 0)} to ${pct(HOPPER.before, 0)} before the fix`], ['+', `${pct(HOPPER.after, 0)} after it`]], metrics: chips('—', `${pct(HOPPER.before, 0)} on one test`, 'fixed, unchecked here'),
    scene: () => textCard(`Needle test, ${HOPPER.ctxK}k tokens (blog)`, [
      `BF16 cache: ${pct(HOPPER.bf16, 0)}`,
      `FP8, before the fix: ${pct(HOPPER.before, 0)}`,
      `FP8, two-level accumulation: ${pct(HOPPER.after, 0)}`,
      `not verified in ${VERSION} files`,
    ], 'a bug, a fix, a gap'),
  },
  {
    short: 'Your traffic', chapter: 'concept', title: 'Finding out on your own traffic, and when to stay in BF16',
    body: [
      `<p>The test is the one from lesson 5.34, with the cache as the thing that changes. Same prompts, same sampling, several repeats; one decode-heavy task (long answers) and one long-prompt task; BF16 cache, then FP8 uncalibrated, then FP8 calibrated; report ${raw(CMD.recovery)}. Test your longest context.</p>`,
      `<p>When to calibrate: the blog's Kimi-K2.5 run is a different model with a different attention kernel (FlashMLA, on H200s), where uncalibrated FP8 gave a small drop at every context length: "${q('fbKimiFig')}". What to look for: "${q('fbKimi')}". Calibrate on your own text with LLM Compressor, and try one scale per head on the Flash Attention backend.</p>`,
      `<p>When to stay in BF16, the blog's list, one line each: "${q('fbShort')}" "${q('fbHead256')}" (Qwen3-8B's head size is ${M.headDim}, so this does not apply). "${q('fbBelow')}". The fourth is many small sliding-window layers, where the vLLM docs say: "${q('vdSkip')}" Qwen3-8B has no sliding-window layers, so ${raw(CMD.skip)} would change nothing for it. The TurboQuant study adds: "${q('tqBf16')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'Test uncalibrated first, at your longest context; calibrate only if the loss is steady.' },
    changes: [['+', 'a test on your own prompts']], metrics: chips('a measured answer', 'your own test', 'go or no-go'),
    scene: () => tableCard('Stay in BF16 if... and our story', [['condition', 14, 'start'], ['Qwen3-8B, our story', 406, 'end']], [
      ['contexts are short', `yes at ${CTX}, no at ${fmtInt(LONG)}`],
      ['large head size', `no, head size ${M.headDim}`],
      ['uncalibrated accuracy low', 'not measured'],
      ['sliding-window layers', 'none'],
    ], 'decide on a test', 0),
  },
  {
    short: 'Takeaway', chapter: 'result', title: 'The answer, and what is left to run',
    body: [
      `<p>How many more requests fit? With an FP8 cache, exactly twice: ${f1(b.bf16.req)} become ${f1(b.fp8.req)} at ${CTX} tokens, ${f1(b.bf16.long)} become ${f1(b.fp8.long)} at ${fmtInt(LONG)}. With four bits and a scale per ${GROUP}, ${times(b.g4.x)} (${f1(b.g4.req)}), not ${times(s.four.vsFour, 0)}, and a little less during generation because of the BF16 window. All best cases: the reserve is not subtracted.</p>`,
      `<p>What does it cost? Time: little at ${CTX} tokens, where the cache is a tiny share of each step (Llama's measured fit: about ${pct(ll.slower)} slower per token); a lot saved when requests or contexts are large (our floors: ${pct(r.batches[2].cut)} lower by our model at ${r.batches[2].R} requests; the blog's ${up(ll.tpsGain)} tokens per second under load). Quality: small for FP8 on the models measured, larger at four bits and below, and unmeasured for Qwen3-8B.</p>`,
      `<p>What stays open: any accuracy or timing of a quantized cache for Qwen3-8B on our H100, and whether the Hopper accumulation fix is in the ${VERSION} build. Not here: fewer KV heads (lesson 2.13), moving the cache to CPU memory (lesson 5.24), dropping tokens instead of shrinking them (lesson 5.36), and the cache flags of llama.cpp and MLX on a laptop (lesson 5.37). Next: forgetting tokens (lesson 5.36).</p>`,
    ],
    callout: { kind: 'tip', text: 'FP8 first, tested at your longest context; four bits only when memory is the limit and a test says yes.' },
    changes: [['+', `${times(b.fp8.x)} the requests with FP8`], ['~', 'quality still yours to measure']], metrics: chips(`${times(b.fp8.x)} the requests`, 'quality unmeasured', 'a test to run'),
    scene: () => tableCard('Report: derived, borrowed, not run', [['item', 14, 'start'], ['value', 290, 'end'], ['kind', 406, 'end']], [
      [`FP8, requests of ${CTX}`, f1(b.fp8.req), 'derived'],
      [`4-bit, requests of ${CTX}`, f1(b.g4.req), 'derived'],
      [`step floor, ${r.batches[2].R} requests`, `-${pct(r.batches[2].cut)}`, 'derived'],
      [`Llama step at ${CTX}`, up(ll.slower), 'their fit'],
      ['quality, Qwen3-8B', 'not run', 'you measure'],
    ], 'derived, borrowed, not run', 4),
  },
];

export const lesson = {
  id: 'kvquant', number: '5.35', track: 'Track 5: Inference engineering', section: 'F. Smaller numbers',
  title: 'Quantizing the KV cache',
  summary: `How many more requests fit with an FP8 or four-bit cache on Qwen3-8B and an H100, why four bits is not four times, what it does to step time, and what the studies say it costs in quality, with vLLM ${VERSION}.`,
  minutes: 20, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '5.36 Forgetting tokens', nextHref: '#/5.36/1',
  metrics: [{ key: 'saves', label: 'Saves' }, { key: 'costs', label: 'Costs' }, { key: 'gets', label: 'Gets' }],
  legend: [],
  goals: [
    { text: 'Keys per channel, values per token', step: 3 },
    { text: 'What vLLM stores, and where docs and code differ', step: 4 },
    { text: 'How many more requests fit', step: 5 },
    { text: 'Why capacity is not speed', step: 7 },
    { text: 'The longest context, where it pays', step: 9 },
    { text: 'The quality cost and the Hopper gap', step: 11 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./kvquant.py', import.meta.url), 'The cache bytes of Qwen3-8B, the requests that fit with BF16, FP8 and grouped 4-bit and 8-bit caches, the step floors, the longest-context case, and a seeded demo of one scale per tensor, token or channel. Change the context, the group size or the number of requests and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/kvquant/math.js'),
  },
};
