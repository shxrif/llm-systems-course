// Lesson 5.22: five symptoms, five knobs. Every fact comes from ./math.js; no number is typed here
// (tests/check-knobs.mjs fails if one is).
import {
  story, quiz, runbook, LOOP, loopInline, DEEPER, say, knobState, startCheck, startError, promptError, configError, logLine, gib, fmtMs, pct, f1, fmtInt,
  VERSION, M, SHAPES, KV_DTYPES, DEFAULTS, UTIL, METRICS, LOG_EVERY_S, BURST, LOW_UTIL, LONG_PROMPT, SMALL_BATCH, INTERACTIVE_MAX,
  THROUGHPUT_X, GAP_TARGET_S, SCENE, chatL, TRY, SOURCES, CHECKED, G, QUERIES, CLASS_DEFAULTS, TIGHT, CAP_EXAMPLE, BLOCK, BUDGET_RULE,
  serveCommand, recipeLines as recipeText, perTok, fmtGB, stepsWord, budgetRuleFor, cacheBytes as S_cacheBytes, MID, tokensFromLog,
} from './math.js';
import { pill, labelScaleNow } from '../../js/iso.js';
import { asCard } from '../../js/cards.js';
import { paint } from '../../js/player.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { t2, card } from '../paged-attention/lesson.js';

const s = story(), d = s.doc, df = s.docFp8, c = s.chat, cc = s.chatCapped, th = s.think, thf = s.thinkFp8;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const tok = (x) => `${fmtInt(Math.round(x))} tokens/s`;
const fp8 = KV_DTYPES.fp8.name;
const [b1, b2, b3] = s.budgets;
const len = DEFAULTS.maxModelLen;
const perTokBytes = perTok();
const recipeLines = () => recipeText().map((x) => `<li>${x}</li>`).join('');

// ---------- cards ----------------------------------------------------------------

function place(W, H, inner, hero) {
  const k = labelScaleNow();
  return card(450 - (W * k) / 2, 280 - (H * k) / 2, W, H, inner) + pill(450, 280 - (H * k) / 2 - 36, hero, { hero: true });
}
function textCard(title, lines, hero) {
  const W = 420, H = 44 + lines.length * 26 + 8;
  let inner = t2(14, 26, title, { size: 14, weight: 700 });
  lines.forEach((txt, i) => { inner += t2(14, 56 + i * 26, txt, { size: 14, cls: i ? 'muted' : '' }); });
  return asCard({ kind: 'text', title, lines, hero }, place(W, H, inner, hero));
}
function tableCard(title, cols, rows, hero, hot = -1) {
  const head = cols.some(([label]) => label), top = head ? 82 : 56;   // a table without column names has no header row
  const W = 420, H = 44 + (rows.length + (head ? 1 : 0)) * 26 + 6;
  let inner = t2(14, 26, title, { size: 14, weight: 700 });
  if (head) cols.forEach(([label, x, anchor]) => { inner += t2(x, 56, label, { size: 14, weight: 700, anchor, cls: 'muted' }); });
  rows.forEach((r, i) => r.forEach((v, j) => { inner += t2(cols[j][1], top + i * 26, v, { size: 14, anchor: cols[j][2], weight: j === 0 || i === hot ? 700 : 400, cls: i === hot ? 'num' : '' }); }));
  return asCard({ kind: 'table', title, cols, rows, hero, hot }, place(W, H, inner, hero));
}
function barsCard(title, items, hero, x1 = 300) {
  const W = 420, H = 44 + items.length * 40 + 6, x0 = 150, most = Math.max(...items.map((x) => x.v));
  let inner = t2(14, 26, title, { size: 14, weight: 700 });
  items.forEach((x, i) => {
    const y = 48 + i * 40, w = Math.max(2, ((x1 - x0) * x.v) / most);
    inner += t2(14, y + 18, x.label, { size: 14 });
    inner += `<rect class="bar" x="${x0}" y="${y + 4}" width="${w.toFixed(1)}" height="18" rx="3" fill="${x.color}"/>` + t2(x0 + w + 8, y + 18, x.text, { size: 14, weight: 700 });
  });
  return asCard({ kind: 'bars', title, items, hero }, place(W, H, inner, hero));
}
// The log line as a dashboard: one part per row, the telling one in bold.
function logCard(title, rows, hot, hero) {
  const W = 420, H = 44 + rows.length * 26 + 8;
  let inner = t2(14, 26, title, { size: 14, weight: 700 });
  rows.forEach(([k, v], i) => {
    inner += t2(14, 56 + i * 26, k, { size: 14, cls: 'muted' });
    inner += t2(406, 56 + i * 26, v, { size: 14, anchor: 'end', weight: i === hot ? 700 : 400, cls: i === hot ? 'num' : '' });
  });
  return place(W, H, inner, hero);
}

// ---------- steps -----------------------------------------------------------------

const chips = (run, wait, kv) => ({ run: metric(run, 'requests running'), wait: metric(wait, 'requests waiting'), kv: metric(kv, 'KV cache usage') });
const none = chips('—', '—', '—');
const docLog = logLine(d, s.docWaiting);

const steps = [
  {
    short: 'Stuck?', chapter: 'problem', title: 'Which part is stuck?',
    body: [
      `<p>A server is busy. ${BURST} requests are queued: long documents with a question each, ${fmtInt(SHAPES.doc.P)}-token prompts and ${SHAPES.doc.O}-token answers (lesson 5.16's Mooncake averages), on Qwen3-8B, one H100, vLLM ${VERSION} with its defaults. Every ${LOG_EVERY_S} seconds vLLM prints a line like this one. Here it is filled in with this lesson's worked-out numbers, which are best cases (lesson 5.2's floors), not a real run:</p>`
        + `<p>${raw(docLog)}</p>`,
      `<p>And nvidia-smi says the GPU's memory is almost full. Which part is stuck, and which setting would you change? The tempting guess, "let more requests run", changes nothing here; the last step shows why.</p>`,
      `<p>This lesson pairs five symptoms with five knobs. A symptom is something you can see: an error, a part of that log line, a metric. A knob is a setting you pass when you start the server, such as --max-num-seqs. Every name and default here is vLLM ${VERSION}'s; they change between versions, so check yours.</p>`,
    ],
    callout: { kind: 'insight', text: 'Read the symptom before you touch a knob: "it is slow" has several different causes, each with its own knob.' },
    changes: [['+', `${d.fit} running, ${s.docWaiting} waiting`]], metrics: chips(String(d.fit), String(s.docWaiting), pct(d.kvUsage)),
    scene: () => logCard('The log line, best case', [['Running', `${d.fit} reqs`], ['Waiting', `${s.docWaiting} reqs`], ['GPU KV cache usage', pct(d.kvUsage)], ['Avg generation throughput', tok(d.genTokS)]], 2, 'which part is stuck?'),
  },
  {
    short: 'Gauges', chapter: 'concept', title: 'The log line and the gauges',
    body: [
      `<p>The line is built from parts in vLLM's code, such as ${code('logRunning')} and ${code('logKv')}. It also has a "Preemptions:" part (${code('logPreempt')}), but in ${VERSION}'s code the count is set back to zero just before that part is checked (${code('logPreemptIf')}), so it looks like it never prints (our reading of loggers.py, not run). Count preemptions with the metric below instead.</p>`,
      `<p>The same numbers are metrics on the server's /metrics page (lesson 5.18). Gauges show the value now: ${raw(METRICS.running)} and ${raw(METRICS.waiting)}. ${raw(METRICS.reason)} splits the waiting by reason: "${say('mReason')}" means any ordinary wait, whichever limit causes it, and "deferred" is the rest. ${raw(METRICS.kv)} is "${say('mKvText')}", a fraction despite its name.</p>`,
      `<p>${raw(METRICS.preempt)} is a counter: it only goes up. vLLM makes its metrics with the Prometheus client library (${code('promImport')}), whose counters gain _total on /metrics, as vLLM's own docs show for another one (${code('counterTotal')}). So query it as ${raw(QUERIES.preemptS)}: preemptions per second.</p>`,
    ],
    callout: { kind: 'tip', text: 'Gauges are the value now, counters only go up (read their rate), and the waiting reason does not say which limit is full.' },
    changes: [['+', 'one log line, the gauges, one counter']], metrics: chips(String(d.fit), String(s.docWaiting), pct(d.kvUsage)),
    scene: () => tableCard('Where to look', [['question', 14, 'start'], ['metric', 406, 'end']], [
      ['running', METRICS.running], ['waiting', METRICS.waiting], ['cache use', METRICS.kv], ['paused', `${METRICS.preempt}_total`],
    ], 'read the cache, not the GPU'),
  },
  {
    short: 'Speed', chapter: 'concept', title: 'Speed histograms, and a full GPU',
    body: [
      `<p>Three histograms time each request. ${raw(METRICS.ttft)} is TTFT, the time to the first token; it starts when the request arrives, so it includes the queue (${code('ttftArrival')}). ${raw(METRICS.queue)} is the time spent waiting before it started. ${raw(METRICS.itl)} is ITL, inter-token latency: the gap between tokens (the release notes call the time per output token TPOT). A histogram counts values in ranges; on /metrics each appears as _bucket series (${code('bucketName')} …).</p>`,
      `<p>Prometheus turns these into dashboard numbers. Its rate() "${say('promRate')}", and histogram_quantile() "${say('promQuantile')}" (its docs' example: ${code('promExample')}). So ${raw(QUERIES.genTokS)} is answer tokens per second, and ${raw(QUERIES.itlP99)} the p99 gap (lesson 5.15).</p>`,
      `<p>A full GPU is not a symptom. With the extensible KV cache, on by default on NVIDIA GPUs in ${VERSION} (lesson 5.21), the memory setting is "${say('gmuDefault')}" and "${say('keepsFree')}" So vLLM gives its cache the free memory when it starts, and nvidia-smi shows the GPU nearly full even with no requests (our reading of the code and docs). Of this GPU's ${fmtGB(G.bytes)}, the weights take ${fmtGB(M.weightBytes)}; activations, graphs and the cache share the rest, so the cache gets at most ${fmtGB(S_cacheBytes())}, which is ${f1(s.cacheGiB)} GiB, the unit vLLM prints (worked out).</p>`,
    ],
    callout: { kind: 'warn', text: 'A full GPU is normal for vLLM. A nearly full KV cache, with running far below the cap, is the number that matters.' },
    changes: [['+', 'three histograms, two queries']], metrics: chips(String(d.fit), String(s.docWaiting), pct(d.kvUsage)),
    scene: () => textCard('A full GPU is normal', [`GPU memory: ${fmtGB(G.bytes)}, nearly all taken`, `weights: ${fmtGB(M.weightBytes)}`, `cache: at most ${fmtGB(S_cacheBytes())}`, `read ${METRICS.kv}`], 'read the cache, not the GPU'),
  },
  {
    short: 'Knobs', chapter: 'concept', title: 'Five knobs and their defaults',
    body: [
      `<p>The knobs, with vLLM ${VERSION}'s defaults for this GPU and the API server:</p>`
        + `<ul class="takeaways"><li>--max-model-len, the longest request (prompt plus answer): "${say('mmlDoc')}" For Qwen3-8B that is ${fmtInt(len)} (${code('qwenMaxPos')}).</li>`
        + `<li>--gpu-memory-utilization: "${say('gmuWhat')}" Default ${f1(UTIL.extensible)} with the extensible KV cache, ${UTIL.other} without it. "${say('sharedGpu')}" for example, other jobs on the same GPU.</li>`
        + `<li>--max-num-seqs, the request cap: "${say('seqsDoc')}" Default ${fmtInt(DEFAULTS.maxSeqs)} here.</li>`
        + `<li>--max-num-batched-tokens, the token budget: "${say('budgetDoc')}" Default ${fmtInt(DEFAULTS.budget)} here (lesson 5.11).</li>`
        + `<li>CUDA graphs: on by default, off with --enforce-eager (lesson 5.21).</li></ul>`,
      `<p>Defaults depend on the GPU and on how vLLM is started: ${CLASS_DEFAULTS.map((x) => `${x.label}, ${fmtInt(x.api.tokens)} tokens and ${fmtInt(x.api.seqs)} requests for the API server (${fmtInt(x.offline.tokens)} and ${fmtInt(x.offline.seqs)} offline)`).join('; ')}. An example with every knob set: ${raw(serveCommand())}.</p>`,
      `<p>Three knobs decide how many requests run at once: the cache (every running request's tokens must fit), the cap, and the budget. The budget's limit is subtler. Decodes come first, and in steady state every running request also brings its share of prompt work: with P the prompt length and O the answer length (lesson 5.16), P/O prompt tokens a step. So the budget holds about ${BUDGET_RULE} requests; for code completion's ${fmtInt(SHAPES.code.P)}-token prompts and ${SHAPES.code.O}-token answers, ${budgetRuleFor(SHAPES.code)} (worked out). The smallest of the three wins. The config refuses impossible pairs: the budget must "${say('budgetVsSeqs')}", and with chunked prefill off (it is on by default) vLLM says a budget below --max-model-len "${say('budgetVsLen')} …"</p>`,
      `<p>One warning for every cache number in this lesson: they are upper bounds, this GPU's memory minus the weights, in ${BLOCK}-token blocks (the default; an attention backend may pick another), less the one block vLLM never hands out, a placeholder called the null block (${code('nullBlock')} …). A real server also keeps activations, graphs and a margin, so its cache is smaller. Read the real size in the startup log: "${say('cacheSizeLog')} …"</p>`,
    ],
    callout: { kind: 'tip', text: 'Change one knob at a time: each one moves a different limit.' },
    changes: [['+', 'five knobs, their defaults']], metrics: none,
    scene: () => tableCard(`vLLM ${VERSION} defaults, H100`, [['knob', 14, 'start'], ['default', 406, 'end']], [
      ['--max-model-len', fmtInt(len)], ['--gpu-memory-utilization', f1(UTIL.extensible)], ['--max-num-seqs', fmtInt(DEFAULTS.maxSeqs)],
      ['--max-num-batched-tokens', fmtInt(DEFAULTS.budget)], ['CUDA graphs', 'on'],
    ], 'five knobs'),
  },
  {
    short: 'Start', chapter: 'technique', title: 'First symptom: it will not start, or it refuses long prompts',
    body: [
      `<p>At startup vLLM checks that one request of the full --max-model-len fits in the cache. It does not keep that much for every request (blocks are handed out as tokens arrive, lesson 5.8), but one must fit. Per token, Qwen3-8B's cache holds a K and a V for each of its ${M.kvHeads} KV heads of ${M.headDim} numbers, ${KV_DTYPES.bf16.bytes} bytes each, in all ${M.layers} layers: ${fmtInt(perTokBytes)} bytes (worked out from its config). One full-length request, ${fmtInt(len)} tokens in whole blocks (${code('needRule')}), needs ${gib(s.start.need)} GiB.</p>`,
      `<p>Give vLLM a quarter of the GPU (--gpu-memory-utilization ${LOW_UTIL}) and at most ${gib(s.low.avail)} GiB is left for the cache. vLLM refuses to start; with these upper-bound numbers its message would read (a real server shows smaller numbers):</p><p>${raw(startError(s.low, len))}</p><p>Its hint says to raise the share or lower --max-model-len, and "${say('errShorter')}"</p>`,
      `<p>Which fix depends on why the share was low. If vLLM owns the GPU, leave the setting unset. If other jobs share it, keep the share and lower --max-model-len to what fits: here at most ${fmtInt(s.low.est)} (upper bound); on your server, use the estimate its own message prints, rounded down. Sharing is also behind a second kind of out-of-memory: a process that starts using the GPU after vLLM can run it out of memory later, and an explicit share is what leaves room for it ("${say('gmuLeave')} …"). The cost: "${say('gmuLower')}"</p>`,
      `<p>Per request, a ${fmtInt(LONG_PROMPT)}-token prompt is refused with: ${raw(promptError(LONG_PROMPT, len))} Here a bigger --max-model-len is not the fix: vLLM refuses a value past the model's own length unless you set ${code('allowLong')}, and warns: "${say('ropeNan')} ${say('ropeNanEnd')}" (nan: not a number, broken output). The auto setting ("${say('mmlAutoText')}") never goes past it either. Split the input, or use a model with a longer context.</p>`,
    ],
    callout: { kind: 'tip', text: `With all the memory this cache holds about ${f1(s.start.concurrency)} full-length requests at once (upper bound); vLLM logs its real number at startup ("${say('concurrencyText')}").` },
    changes: [['+', `needs ${gib(s.start.need)} GiB, has ${gib(s.low.avail)}`]], metrics: none,
    scene: () => textCard('One full-length request must fit', [`needs ${gib(s.start.need)} GiB for ${fmtInt(len)} tokens`, `all the GPU: up to ${gib(s.start.avail)} GiB, starts`, `share ${LOW_UTIL}: up to ${gib(s.low.avail)} GiB, refuses`, `longest that fits there: ${fmtInt(s.low.est)}`], 'one full request must fit'),
  },
  {
    short: 'Queue', chapter: 'technique', title: 'Second symptom: the queue grows while the cache is full',
    body: [
      `<p>The waiting count grows, the cache is near full, and running is far below the cap (${d.fit} of ${fmtInt(DEFAULTS.maxSeqs)}): the cache decides how many run at once. Two ways to hold more. Give vLLM all the memory (leave the share unset, unless other jobs share the GPU). And store each token in fewer bytes: --kv-cache-dtype ${fp8.toLowerCase()} halves the cache's bytes per token ("${say('kvFp')}"; what it does to answers is lesson 5.35).</p>`,
      `<p>But first ask what limits each step: the maths or the reading (lessons 5.2 and 5.3). Long reasoning answers (lesson 5.16's ${fmtInt(SHAPES.think.P)} + ${fmtInt(SHAPES.think.O)} tokens, an assumed long answer) are limited by reading: with ${fp8}, ${thf.fit} run at once instead of ${th.fit}, and the answer rate rises from ${fmtInt(Math.round(th.genTokS))} to ${tok(thf.genTokS)}. The long documents are limited by maths: ${fp8} lets ${df.fit} run instead of ${d.fit}, but the answer rate stays ${tok(d.genTokS)}; each step just takes longer, ${fmtMs(df.step.s)} instead of ${fmtMs(d.step.s)}. (Best-case floors, worked out, not run.)</p>`,
      `<p>One gauge cannot tell you which limit binds, but the log line gives a rough rule. Tokens per step are about the running count times (one plus the prompt rate divided by the answer rate). Each step reads the weights and every running request's cache, so where maths takes over depends on how full the cache is: on this GPU and model, about ${fmtInt(s.ridge)} tokens a step with an empty cache and about ${fmtInt(s.ridgeFull)} with a full one (lessons 5.2 and 5.3; at peak specs, so real crossovers come later). The documents run about ${fmtInt(Math.round(s.docTokens))} tokens a step, so maths; the reasoning answers about ${fmtInt(Math.round(s.thinkTokens))}, so reading. In between it can go either way: prompts of ${fmtInt(MID.P)} tokens with ${MID.O}-token answers run about ${fmtInt(Math.round(s.midTokens))} tokens a step with a full cache and are still limited by reading, so ${fp8} lifts them from ${fmtInt(Math.round(s.mid.genTokS))} to ${tok(s.midFp8.genTokS)} (all worked out). Profile before ruling ${fp8} out (lesson 5.21). vLLM's release notes show both sides of a bigger cache: "${say('biggerCache')}", but "${say('tpotCost')}"</p>`,
      `<p>When maths is the limit, a bigger cache cannot drain the queue faster. Less work per request can (prompt starts shared between requests are read once, lesson 5.23), or more GPUs (lesson 5.38). When reading is the limit, more GPUs also free memory for the cache: "${say('docsTp')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'A bigger cache raises throughput only when reading limits the step. When maths limits it, more requests share the same pace.' },
    changes: [['+', `${fp8}: ${th.fit} → ${thf.fit} reasoning, ${d.fit} → ${df.fit} documents`]], metrics: chips(String(d.fit), String(s.docWaiting), pct(d.kvUsage)),
    scene: () => barsCard(`Tokens per second, BF16 vs ${fp8} cache`, [
      { label: 'reasoning', v: th.genTokS, text: fmtInt(Math.round(th.genTokS)), color: 'var(--c-b)' },
      { label: `reasoning, ${fp8}`, v: thf.genTokS, text: fmtInt(Math.round(thf.genTokS)), color: 'var(--c-a)' },
      { label: 'documents', v: d.genTokS, text: fmtInt(Math.round(d.genTokS)), color: 'var(--c-b)' },
      { label: `documents, ${fp8}`, v: df.genTokS, text: fmtInt(Math.round(df.genTokS)), color: 'var(--c-a)' },
    ], 'reading-bound gains, maths-bound not'),
  },
  {
    short: 'Paused', chapter: 'technique', title: 'Third symptom: preemptions climb',
    body: [
      `<p>When the running requests grow and the cache runs out, vLLM pauses the newest (${code('victim')}) and sets its progress back to zero (${code('restart')}, lesson 5.13): "${say('docsRecompute')}" With prefix caching on (the default), a resumed request is looked up in the cache again (${code('prefixLookup')}), so blocks not yet reused can come back without redoing them (our reading). Count pauses with ${raw(QUERIES.preemptS)}. vLLM's docs still show a warning line for each one ("${say('staleWarn')} …"), but ${VERSION}'s scheduler no longer prints one.</p>`,
      `<p>It happens even without overload. vLLM admits requests while their tokens so far fit, so the cache fills with requests at every stage. Chats of ${fmtInt(SHAPES.chat.P)} + ${SHAPES.chat.O} tokens hold ${f1(c.avgBlocks)} blocks on average over their lives, so about ${c.fit} fit. But each needs ${c.endBlocks} blocks at its end, and only ${c.fitAtEnd} of those fit; when many reach their end together, someone is paused (worked out, upper bounds).</p>`,
      `<p>The docs' fixes: "${say('docsUnset')}" and "${say('docsDecrease')}" ${VERSION} also has a narrower knob, --max-num-active-seqs, which "${say('activeDoc')}" A gentler knob keeps room free instead: --watermark, the "${say('watermarkDoc')}" It is off by default ("${say('watermarkOff')}"). In our judgment of cost, from least: cap the running requests or set a watermark; an ${fp8} cache (lesson 5.35); more GPUs (lessons 5.38 and 5.50). A smaller --max-model-len helps only when a few requests grow far longer than the rest, and it costs cut answers and refused prompts.</p>`,
      `<p>Capping running requests at ${c.fitAtEnd} means none has to be paused while every chat is this shape (upper bound). Each step here is limited by maths, so tokens per second stay the same and each step gets shorter: ${fmtMs(c.step.s)} becomes ${fmtMs(cc.step.s)} (best-case floors). The cost is ${c.fit - cc.fit} fewer running at once, so under heavy load more requests wait in the queue. On a real server, take the cache size from the startup log, redo the block count, start lower, and watch the preemption rate fall.</p>`,
    ],
    callout: { kind: 'warn', text: `A paused request costs time, not memory: "${say('preemptCost')}"` },
    changes: [['+', `cap ${c.fit} → ${c.fitAtEnd}: no pauses`]], metrics: chips(String(c.fit), '—', pct(c.kvUsage)),
    scene: () => tableCard(`Chats, ${fmtInt(SHAPES.chat.P)} + ${SHAPES.chat.O} tokens`, [['', 14, 'start'], ['', 406, 'end']], [
      ['blocks each, on average', f1(c.avgBlocks)], ['blocks each, at the end', String(c.endBlocks)], ['fit on average', String(c.fit)], ['fit when all reach the end', String(c.fitAtEnd)],
    ], 'cap at what fits at the end', 3),
  },
  {
    short: 'Budget', chapter: 'tradeoff', title: 'Fourth symptom: a slow first token, or stuttering tokens',
    body: [
      `<p>Both point at the token budget, --max-num-batched-tokens. Chunked prefill is on by default in ${VERSION}, so the budget sets the piece size: vLLM serves the decodes first and gives what is left to prompts ("${say('decodesFirst')}"), reading a long prompt in pieces (lesson 5.12).</p>`,
      `<p>The plain case: prompt tokens per step are the budget minus the running decodes. With ${fmtInt(TIGHT.R)} short chats of ${TIGHT.L} tokens decoding and a budget of ${fmtInt(TIGHT.budget)}, only ${s.tightRoom} prompt tokens fit a step, so a ${fmtInt(SHAPES.chat.P)}-token prompt needs ${s.tight.n} steps and its first token comes after ${fmtMs(s.tight.firstTokenS)}; at the default ${fmtInt(DEFAULTS.budget)} it needs ${s.loose.n} ${stepsWord(s.loose.n)}, ${fmtMs(s.loose.firstTokenS)} (best-case floors, worked out). The fix: a bigger budget, or fewer running at once.</p>`,
      `<p>vLLM's docs: "${say('smallerITL')}" and "${say('higherTTFT')}" Lesson 5.12's scene, worked out: ${SCENE.R} chats of ${fmtInt(chatL())} tokens are decoding when a ${fmtInt(SCENE.P)}-token document arrives. At budgets of ${fmtInt(b1.budget)}, ${fmtInt(b2.budget)} (the default) and ${fmtInt(b3.budget)} (throughput mode), the document is read in ${b1.pieces}, ${b2.pieces} and ${b3.pieces} pieces, and the longest gap the chats see grows from ${fmtMs(b1.gapS)} to ${fmtMs(b2.gapS)} to ${fmtMs(b3.gapS)}. The document's first token comes at ${fmtMs(b2.firstS)} in all three: the same maths is done, and in floors each step's reading hides under its maths. The gain the docs describe comes from what floors leave out, such as each step's fixed work (lessons 5.20 and 5.21), so measure it.</p>`,
      `<p>So check the queue first: if ${raw(METRICS.ttft)} and ${raw(METRICS.queue)} are both high, requests are waiting. With the cache near full that is the second or third symptom; with the cache well below full and running below the cap, the budget itself is the limit, so raise it. If the queue is short, check whether the prompt is simply long; then try the budget one step up, measure the first token and the p99 gap, and undo it if the first token does not move. If tokens stutter when long prompts arrive, lower it. The docs add: "${say('throughputBudget')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'One knob, two directions: a bigger budget finishes prompts in fewer steps; a smaller one keeps the running chats moving.' },
    changes: [['+', `gap ${fmtMs(b1.gapS)} → ${fmtMs(b3.gapS)}`]], metrics: chips(String(SCENE.R), '—', '—'),
    scene: () => tableCard(`A ${fmtInt(SCENE.P)}-token prompt, ${SCENE.R} chats`, [['budget', 14, 'start'], ['pieces', 190, 'end'], ['first token', 300, 'end'], ['gap', 406, 'end']],
      s.budgets.map((b) => [fmtInt(b.budget), String(b.pieces), fmtMs(b.firstS), fmtMs(b.gapS)]), 'bigger budget, longer gaps', 1),
  },
  {
    short: 'Target', chapter: 'technique', title: 'From a gap target to a budget',
    body: [
      `<p>Turn a target into a number. A step that reads b prompt tokens beside the running chats takes at least the maths for b tokens (lesson 5.12). Keep that under the longest gap you accept: with ${SCENE.R} chats of ${fmtInt(chatL())} tokens, a ${fmtMs(GAP_TARGET_S)} target allows at most about ${fmtInt(s.gapBudget)} tokens a step, the decodes included (about ${fmtInt(s.gapPrompt)} for prompts), whose floor is ${fmtMs(s.gapAtBudget)} (worked out). That is a best case: real steps are slower, so start lower and measure.</p>`,
      `<p>To keep big steps for most work but short gaps when one huge prompt arrives, cap one prompt's share instead, with --long-prefill-token-threshold: "${say('longDoc')}" "${say('longOnly')}"</p>`,
      `<p>If gaps stay long even with small steps, the knobs are not the problem: profile. vLLM's docs suggest Nsight Systems "${say('nsysUse')}", and the PyTorch Profiler "${say('torchUse')}" They also warn that profiling "${say('profWarn')}" and that end users should not turn it on "${say('profSlow')}" So profile a test copy with replayed traffic, not the live server, and look for gaps between kernels on the GPU timeline (lesson 5.21).</p>`,
    ],
    callout: { kind: 'tip', text: 'Set the budget from the gap you can accept, then check it with a real measurement.' },
    changes: [['+', `${fmtMs(GAP_TARGET_S)} → about ${fmtInt(s.gapBudget)} tokens`]], metrics: chips(String(SCENE.R), '—', '—'),
    scene: () => barsCard('Longest gap the chats see', [
      { label: fmtInt(b1.budget), v: b1.gapS, text: fmtMs(b1.gapS), color: 'var(--c-a)' },
      { label: `${fmtInt(s.gapBudget)}`, v: s.gapAtBudget, text: fmtMs(s.gapAtBudget), color: 'var(--c-c)' },
      { label: fmtInt(b2.budget), v: b2.gapS, text: fmtMs(b2.gapS), color: 'var(--c-b)' },
      { label: fmtInt(b3.budget), v: b3.gapS, text: fmtMs(b3.gapS), color: 'var(--c-d)' },
    ], `at most, for a ${fmtMs(GAP_TARGET_S)} gap`),
  },
  {
    short: 'Graphs', chapter: 'technique', title: 'Fifth symptom: small steps are slow',
    body: [
      `<p>With few users each step is small, and launching kernels one by one can leave the GPU waiting (lesson 5.21). CUDA graphs fix that, and they are on by default: level -O2, "${say('levelProd')}" The usual way to lose them is --enforce-eager: "${say('eagerDoc')}" The docs: "${say('eagerCost')}"; turning graphs off is "${say('debugText')}"</p>`,
      `<p>${VERSION} adds one switch for the two ends, --performance-mode. "${say('perfInter')}" It captures a graph for every size from one to ${INTERACTIVE_MAX} (${code('interMax')}): ${SMALL_BATCH} chats run on a graph of ${s.small.inter.graph} instead of ${s.small.balanced.graph}, with no padding (worked out; ${s.interCount} graph sizes instead of ${s.balancedCount}). "${say('perfThrough')}" In the code we read, throughput mode doubles the default budget and cap, ${code('perfDouble')}: ${fmtInt(DEFAULTS.budget)} to ${fmtInt(DEFAULTS.budget * THROUGHPUT_X)} tokens and ${fmtInt(DEFAULTS.maxSeqs)} to ${fmtInt(DEFAULTS.maxSeqs * THROUGHPUT_X)} requests here.</p>`,
      `<p>Lesson 5.20's async scheduling, on by default, keeps the GPU busy between steps too: it helps "${say('asyncWhy')}"</p>`,
    ],
    callout: { kind: 'tip', text: 'Keep graphs on in production; turn them off only to debug.' },
    changes: [['+', `${SMALL_BATCH} chats: graph of ${s.small.inter.graph}, not ${s.small.balanced.graph}`]], metrics: chips(String(SMALL_BATCH), '—', '—'),
    scene: () => tableCard(`${SMALL_BATCH} chats decoding`, [['setting', 14, 'start'], ['runs on', 406, 'end']], [
      ['default (balanced)', `a graph of ${s.small.balanced.graph}`], ['interactivity mode', `a graph of ${s.small.inter.graph}`], ['--enforce-eager', 'no graph'],
    ], 'keep graphs on', 1),
  },
  {
    short: 'Tune', chapter: 'tradeoff', title: 'Tune one knob at a time',
    body: [
      `<p>A loop that works for any engine: ${loopInline()}. vllm bench serve sets the load (lesson 5.15): "${say('benchRate')}", and "${say('benchBurst')}" By default it fires every request at once: "${say('benchInf')}" That is a spike, and a flood on a live server, so run it on a test copy. "${say('benchConc')}" For percentiles, --metric-percentiles takes a "${say('benchPctServe')}" Over a spike, watch waiting, cache use and the preemption rate together.</p>`,
      `<p>Which knob matters depends on the workload. At vLLM's defaults, for lesson 5.16's shapes (worked out, best-case floors):</p><ul class="takeaways">${recipeLines()}</ul>`,
      `<p>And the cap binds when you set it low: chats with --max-num-seqs ${CAP_EXAMPLE} run ${s.chatCapLow.fit}, set by the cap; tokens per second stay ${tok(s.chatCapLow.genTokS)} because maths sets the pace, and each step shortens to ${fmtMs(s.chatCapLow.step.s)} (worked out).</p>`,
      `<p>The rule under all of them: find what limits how many run (the cache, the budget or the cap) and what limits each step (maths or reading). A knob raises throughput only if it moves the limit that binds; otherwise it trades one wait for another.</p>`,
    ],
    callout: { kind: 'tip', text: 'Change one knob per measurement, or you will not know which one helped.' },
    changes: [['+', 'one recipe per workload']], metrics: none,
    scene: () => tableCard('At the defaults, worked out', [['workload', 14, 'start'], ['run', 210, 'end'], ['set by', 310, 'end'], ['step', 406, 'end']],
      s.recipes.map((r) => [r.label, String(r.def.fit), r.def.limit === 'memory' ? 'cache' : r.def.limit, r.def.step.bound === 'compute' ? 'maths' : 'reading']), 'what binds decides the knob'),
  },
  {
    short: 'Elsewhere', chapter: 'concept', title: 'Related knobs in other engines',
    body: [
      `<p>Other engines have related knobs under other names (each checked in that version's source). Related, not equal: the memory knobs measure different things.</p><ul class="takeaways">`
        + `<li>Memory: vLLM's --gpu-memory-utilization caps everything the instance uses; SGLang v0.5.23's --mem-fraction-static is "${say('sgMem')}"; TensorRT-LLM v1.3.0's free_gpu_memory_fraction is the cache's share alone: "${say('trFrac')}"; llama.cpp's --fit is a switch, not a share: "${say('llFit')}"; Hugging Face Transformers holds a reserve back: "${say('hfReserve')}".</li>`
        + `<li>Request cap: SGLang's --max-running-requests; TensorRT-LLM's max_batch_size; llama.cpp's -np, its number of slots.</li>`
        + `<li>Token budget: SGLang's --chunked-prefill-size; llama.cpp's -b; Hugging Face's max_batch_tokens.</li>`
        + `<li>Longest request: SGLang's --context-length; llama.cpp's -c, which its slots share (lesson 5.18).</li>`
        + `<li>Graphs: SGLang's --disable-decode-cuda-graph; in TensorRT-LLM, graphs "${say('trGraph')}".</li></ul>`,
      `<p>TGI, now in maintenance (lesson 5.17), used a different lever, a ratio: "${say('tgiRatio')}"</p>`,
    ],
    callout: { kind: 'insight', text: 'New engine, same five questions: how much memory, how many at once, how many tokens a step, how long a request, graphs on or off.' },
    changes: [['+', 'related knobs, other names']], metrics: none,
    scene: () => textCard('Memory knobs, four engines', ['vLLM: a share of all GPU memory', 'SGLang: a share for weights and cache', 'TensorRT-LLM: a share for the cache', 'llama.cpp: --fit, on or off'], 'related, not equal'),
  },
  {
    short: 'Read', chapter: 'insight', title: 'Read the dashboard',
    body: [
      `<p>Back to the opening line: ${BURST} queued, ${d.fit} running, ${s.docWaiting} waiting, the cache at ${pct(d.kvUsage)}. Read it in order. Running against the cap: ${d.fit} of ${fmtInt(DEFAULTS.maxSeqs)}, so not the cap. Cache use: near full while running is far below the cap, so the cache sets how many run (the waiting reason says "capacity" for any ordinary wait, so it cannot tell you this). Had the cache been well below full with running below the cap, the token budget would be the limit. Preemptions: their rate on /metrics, not this line. What limits each step: maths, so the server starts at most about ${f1(d.reqPerS)} requests a second whatever the cache holds, and the ${s.docWaiting} waiting need at least ${Math.round(s.docDrainS)} seconds to start (best-case floors).</p>`,
      `<p>So no cache or cap knob drains this queue. What helps is less work per request (shared document starts, lesson 5.23) or more GPUs; ${fp8} would run ${df.fit} at once at the same pace. The answer to "which part is stuck?" was the maths, hidden behind a full cache.</p>`,
      `<p>What to alert on: not GPU memory, which is full by design, but the waiting count and the preemption rate growing while the cache is full, and the p99 first-token and gap times against your targets (lesson 5.15). No thresholds here: they come from your targets. Lesson 5.49 builds the full dashboard.</p>`,
    ],
    callout: { kind: 'insight', text: 'Five checks before any knob: running vs the cap, cache use, the budget, the preemption rate, then maths or reading in each step.' },
    changes: [['+', `at most about ${f1(d.reqPerS)} requests a second, any cache`]], metrics: chips(String(d.fit), String(s.docWaiting), pct(d.kvUsage)),
    scene: () => textCard('Read in this order', ['running vs the cap', 'cache use: is it the cache?', 'neither full: is it the budget?', 'preemption rate on /metrics', 'maths or reading in each step'], 'five checks before a knob'),
  },
];

// ---------- extras: knob board, at work, deeper, code, quiz, sources -------------------

function tryIt(el) {
  const shapes = Object.entries(SHAPES);
  el.innerHTML = `
    <h2>Try it: the knob board</h2>
    <p class="lead">Qwen3-8B on one H100, vLLM ${VERSION}. Pick a workload, turn the knobs, and see the log line vLLM would print at full load (worked out from floors, not a real run; the cache is an upper bound).</p>
    <div class="calc">
      <div>
        <label for="k-shape">Workload</label>
        <select id="k-shape">${shapes.map(([k, x]) => `<option value="${k}">${x.label} (${fmtInt(x.P)} + ${fmtInt(x.O)})</option>`).join('')}</select>
        <label for="k-util">--gpu-memory-utilization: <span class="val" id="k-util-v"></span></label>
        <input type="range" id="k-util" min="${TRY.util.min}" max="${TRY.util.max}" step="${TRY.util.step}" value="${DEFAULTS.util}" />
        <label for="k-dtype">--kv-cache-dtype</label>
        <select id="k-dtype"><option value="bf16">auto (${KV_DTYPES.bf16.name})</option><option value="fp8">${KV_DTYPES.fp8.name.toLowerCase()}</option></select>
        <label for="k-seqs">--max-num-seqs: <span class="val" id="k-seqs-v"></span></label>
        <input type="range" id="k-seqs" min="${TRY.seqs.min}" max="${TRY.seqs.max}" step="1" value="${DEFAULTS.maxSeqs}" />
        <label for="k-budget">--max-num-batched-tokens</label>
        <select id="k-budget">${TRY.budgets.map((b) => `<option value="${b}"${b === DEFAULTS.budget ? ' selected' : ''}>${fmtInt(b)}</option>`).join('')}</select>
        <label for="k-len">--max-model-len</label>
        <select id="k-len">${TRY.lens.map((n) => `<option value="${n}"${n === DEFAULTS.maxModelLen ? ' selected' : ''}>${fmtInt(n)}</option>`).join('')}</select>
        <div class="out" id="k-out" aria-live="polite"></div>
        <div class="note" id="k-note" aria-live="polite"></div>
      </div>
      <div><svg viewBox="0 0 900 560" id="k-svg" class="stage" role="img" aria-label="The log line for these knobs"></svg></div>
    </div>`;
  const $ = (id) => el.querySelector('#' + id);
  const update = () => {
    const shape = SHAPES[$('k-shape').value], util = +$('k-util').value, dtype = $('k-dtype').value, maxSeqs = +$('k-seqs').value, budget = +$('k-budget').value, maxModelLen = +$('k-len').value;
    $('k-util-v').textContent = pct(util, 0); $('k-seqs-v').textContent = fmtInt(maxSeqs);
    const st = knobState(shape, { util, dtype, maxSeqs, budget, maxModelLen });
    let note = '', rows;
    if (!st.configOk) note = `Refused at startup: ${configError(budget, maxSeqs)}`;
    else if (!st.start.ok) note = `Refused at startup: ${startError(st.start, maxModelLen)}`;
    else if (st.rejects) note = `Every request is refused: ${promptError(shape.P, maxModelLen)}`;
    if (note || st.fit === 0) {
      rows = [['Runs', '—'], ['Set by', '—'], ['Tokens/s', '—'], ['Paused?', '—']];
    } else {
      note = (st.cutsAnswers ? `Answers are cut at ${fmtInt(maxModelLen - shape.P)} tokens: a request stops at --max-model-len. ` : '') + (st.preemptRisk ? `Preemptions likely: ${st.fit} run on average, but at most ${st.fitAtEnd} fit when all reach their end. ` : '') + `Each step is limited by ${st.step.bound === 'compute' ? 'maths' : 'reading'} (best-case floors).`;
      rows = [['Runs', fmtInt(st.fit)], ['Set by', st.limit === 'memory' ? 'cache' : st.limit], ['Tokens/s', fmtInt(Math.round(st.genTokS))], ['Paused?', st.preemptRisk ? 'likely' : 'no']];
    }
    $('k-out').innerHTML = rows.map(([k, v]) => `<div class="metric set"><div class="k">${k}</div><div class="v">${v}</div></div>`).join('');
    $('k-note').textContent = note;
    paint($('k-svg'), () => (st.configOk && st.start.ok && !st.rejects && st.fit > 0
      ? logCard('The log line, best case', [['Running', `${st.fit} reqs`], ['GPU KV cache usage', pct(st.kvUsage)], ['Avg generation throughput', tok(st.genTokS)], ['Avg prompt throughput', tok(st.promptTokS)]], st.limit === 'memory' ? 1 : 0, `set by the ${st.limit === 'memory' ? 'cache' : st.limit}`)
      : textCard('The server does not run', [!st.configOk ? 'the config refuses the pair' : !st.start.ok ? 'the cache is too small' : 'every prompt is too long', 'see the note for the message'], 'refused')));
  };
  el.addEventListener('input', update);
  let timer;
  window.addEventListener('resize', () => { clearTimeout(timer); timer = setTimeout(update, 200); });
  update();
}

export const lesson = {
  id: 'knobs', number: '5.22', track: 'Track 5: Inference engineering', section: 'D. Inside an engine',
  title: 'Five symptoms, five knobs',
  summary: `Which vLLM ${VERSION} setting fixes which problem you can see: memory, preemptions, first token vs smooth tokens, and graphs, with what each knob costs.`,
  minutes: 18, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '5.23 Prefix caching', nextHref: '#/5.23/1',
  metrics: [{ key: 'run', label: 'Running' }, { key: 'wait', label: 'Waiting' }, { key: 'kv', label: 'KV cache' }],
  legend: [],
  goals: [
    { text: 'Where symptoms show: the log line and metrics', step: 2 },
    { text: 'Memory: start-up, a full cache, preemptions', step: 5 },
    { text: 'The token budget: first token vs smooth tokens', step: 8 },
    { text: 'Graphs, tuning, and reading a dashboard', step: 10 },
  ],
  steps,
  extras: {
    tryit: tryIt,
    atwork: (el) => workBox(el, runbook(), LOOP),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./kv_knobs.py', import.meta.url), 'The knob board in Python: how many run, what limits them, and the startup check. Change the knobs and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/knobs/math.js'),
  },
};
