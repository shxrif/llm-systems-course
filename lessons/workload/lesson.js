// Lesson 5.16: Workload shape. Every number comes from ./math.js; no number is typed here
// (tests/check-workload.mjs fails if one is).
import {
  story, quiz, shapeAtLoad, aloneS, M, G, B, BUDGET, SHAPES, SPLITWISE, MOONCAKE, OPENAI, PAGED_6_1, QWEN3, R1, DISTSERVE, PRICES, TGI,
  QUOTES, SOURCES, CHECKED, VLLM, TRY, MIX, IMG, fmtInt, fmtGB, ms, usd, f1, pct,
} from './math.js';
import { pill, labelScaleNow } from '../../js/iso.js';
import { asCard } from '../../js/cards.js';
import { WORK, DEEPER } from './math.js';
import { workBox, deeperBox } from '../../js/extras.js';
import { paint } from '../../js/player.js';
import { codeCell, quizBox, sourcesBox } from '../../js/extras.js';
import { t2, card } from '../paged-attention/lesson.js';

const s = story();
const { chat, code, doc, think, tripled, pic } = s;
const all = [chat, code, doc, think];
const metric = (v, tone, sub) => ({ v, tone, sub });
const COLOR = { Chat: 'var(--c-a)', 'Code completion': 'var(--c-b)', 'Long context': 'var(--c-c)', Reasoning: 'var(--c-wait)' };

// ---------- cards ----------------------------------------------------------------

function place(W, H, inner, hero, note) {
  const k = labelScaleNow();
  let out = card(450 - (W * k) / 2, 280 - (H * k) / 2, W, H, inner) + pill(450, 280 - (H * k) / 2 - 36, hero, { hero: true });
  if (note) out += pill(450, 280 + (H * k) / 2 + 30, note, {});
  return out;
}
function textCard(title, lines, hero, note) {
  const W = 420, H = 44 + lines.length * 26 + 8;
  let inner = t2(14, 26, title, { size: 14, weight: 700 });
  lines.forEach(([txt, bold, cls], i) => { inner += t2(14, 56 + i * 26, txt, { size: 14, weight: bold ? 700 : 400, cls: cls || '' }); });
  return asCard({ kind: 'text', title, lines, hero, note }, place(W, H, inner, hero, note));
}
function tableCard(title, cols, rows, hero) {
  const W = 420, H = 44 + (rows.length + 1) * 26 + 6;
  let inner = t2(14, 26, title, { size: 14, weight: 700 });
  cols.forEach(([label, x, anchor]) => { inner += t2(x, 56, label, { size: 14, weight: 700, anchor, cls: 'muted' }); });
  rows.forEach((r, i) => r.forEach((v, j) => { inner += t2(cols[j][1], 82 + i * 26, v, { size: 14, anchor: cols[j][2], weight: j === 0 ? 700 : 400 }); }));
  return asCard({ kind: 'table', title, cols, rows, hero }, place(W, H, inner, hero));
}
// One bar per shape: requests that fit at once (or any other per-shape number).
function barsCard(title, items, hero, x1 = 330) {
  const W = 420, H = 44 + items.length * 40 + 6, x0 = 150, most = Math.max(...items.map((x) => x.v));
  let inner = t2(14, 26, title, { size: 14, weight: 700 });
  items.forEach((x, i) => {
    const y = 48 + i * 40, w = Math.max(2, ((x1 - x0) * x.v) / most);
    inner += t2(14, y + 18, x.label, { size: 14 });
    inner += `<rect class="bar" x="${x0}" y="${y + 4}" width="${w.toFixed(1)}" height="18" rx="3" fill="${x.color}"/>` + t2(x0 + w + 8, y + 18, x.text, { size: 14, weight: 700 });
  });
  return asCard({ kind: 'bars', title, items, hero }, place(W, H, inner, hero));
}

const short = (x) => (x.label === 'Code completion' ? 'Code' : x.label);
const kind = (x) => (x === chat || x === code ? 'median' : x === doc ? 'average' : 'assumed');
const fitBars = (hero) => barsCard('Requests at once, and the limit', all.map((x) => ({ label: short(x), v: x.fit, text: `${fmtInt(x.fit)} (${x.limit})`, color: COLOR[x.label] })), hero, 250);
const shapesTable = () => tableCard('Shapes in this lesson (tokens)', [['shape', 14, 'start'], ['prompt', 270, 'end'], ['answer', 400, 'end']],
  all.map((x) => [`${short(x)} (${kind(x)})`, fmtInt(x.P), fmtInt(x.O)]), 'services differ');
const memTable = () => tableCard(`Cache per request, ${M.name}`, [['shape', 14, 'start'], ['average', 250, 'end'], ['at the end', 400, 'end']],
  all.map((x) => [short(x), fmtGB(x.kvAvg), fmtGB(x.kvEnd)]), `reasoning: ${fmtGB(think.kvAvg)} on average`);
const stepTable = () => tableCard('One step at full load', [['shape', 14, 'start'], ['tokens', 200, 'end'], ['step', 300, 'end'], ['limit', 400, 'end']],
  all.map((x) => [short(x), fmtInt(x.tokensPerStep), ms(x.step.s), x.step.bound]), 'prompts: compute; long answers: memory');
const costTable = () => tableCard('One request, full load', [['shape', 14, 'start'], ['GPU time', 250, 'end'], ['its wait', 400, 'end']],
  all.map((x) => [short(x), ms(x.gpuS), ms(x.waitAtLoadS)]), `reasoning: ${s.gpuX.toFixed(0)}× the GPU time of chat`);

// ---------- steps -----------------------------------------------------------------

const atLoad = (x, tone, name = short(x).toLowerCase()) => ({ fit: metric(fmtInt(x.fit), tone, `${name}: requests at once`), step: metric(ms(x.step.s), tone, `${name}: one step (${x.step.bound})`), req: metric(ms(x.gpuS), tone, `${name}: GPU time per request`) });
const thinkSrc = `${fmtInt(think.P)}-token prompt + ${fmtInt(think.O)}-token answer`;

const steps = [
  {
    short: 'Same GPU', chapter: 'problem', title: 'Same model, same GPU, very different traffic',
    body: [
      `<p>Two services run ${M.name} on one ${G.name}, as in lessons 5.7-5.13. One is a chat app: short prompts, short answers. The other serves a reasoning model that thinks for thousands to tens of thousands of tokens before it answers.</p>`,
      `<p>When each server is busy (enough traffic to keep it full), the chat server holds at most <b>${fmtInt(chat.fit)}</b> requests at once and spends about <b>${ms(chat.gpuS)}</b> of GPU time per request. The reasoning server holds at most <b>${fmtInt(think.fit)}</b> and spends about <b>${ms(think.gpuS)}</b> per request: ${s.gpuX.toFixed(0)}× as much.</p>`,
      `<p>GPU time per request is the request's share of the GPU: each step's time divided among the requests in that step. All numbers here are floors from a simple model: every weight byte read once per step, the arithmetic of the layers counted, attention's arithmetic left out (step seven). Real servers do worse. Same model, same GPU: only the lengths differ. This lesson shows how prompt length, answer length and reasoning traces set the batch, the memory and the cost.</p>`,
    ],
    callout: { kind: 'insight', text: `Splitwise, from production traces of two Azure services: "${QUOTES.insight}"` },
    changes: [['+', `chat ${fmtInt(chat.fit)} at once vs reasoning ${fmtInt(think.fit)}`]], metrics: atLoad(think, 'bad'),
    scene: () => textCard(`${M.name} on one ${G.name}, busy`, [
      ['chat', true], [`${fmtInt(chat.fit)} requests at once; ${ms(chat.gpuS)} GPU time each`],
      ['reasoning', true], [`${fmtInt(think.fit)} requests at once; ${ms(think.gpuS)} GPU time each`],
      ['the only difference: lengths', false, 'muted'],
    ], `${s.gpuX.toFixed(0)}× the GPU time per request`),
  },
  {
    short: 'Shapes', chapter: 'concept', title: 'Three lengths, and services differ',
    body: [
      `<p>A request has a <b>prompt</b> (tokens in), an <b>answer</b> (tokens out) and, for reasoning models, <b>thinking</b>: tokens the model writes before its answer. Thinking tokens are answer tokens to the server: they are generated one step at a time and stay in the cache.</p>`,
      `<p>Measured shapes differ a lot. Splitwise's conversation trace has median prompts of ${fmtInt(SPLITWISE.convP)} tokens and median answers of ${fmtInt(SPLITWISE.convO)}; its coding trace (completions while someone types) ${fmtInt(SPLITWISE.codeP)} and ${fmtInt(SPLITWISE.codeO)}. Mooncake's trace from Kimi, a long-context service, averages ${fmtInt(MOONCAKE.P)} tokens in and ${fmtInt(MOONCAKE.O)} out.</p>`,
      `<p>For reasoning, OpenAI says its models may write "${QUOTES.oaiRange}" This lesson assumes a long case, not a measured typical trace: a ${thinkSrc}. OpenAI recommends "${QUOTES.oaiReserve}".</p>`,
    ],
    callout: { kind: 'tip', text: `Medians and averages are summaries. Splitwise's conversation answers have "${QUOTES.bimodal}"; step ten comes back to the spread.` },
    changes: [['+', 'prompt, answer, thinking']], metrics: atLoad(chat, ''), scene: shapesTable,
  },
  {
    short: 'Thinking', chapter: 'concept', title: 'Reasoning traces are answer tokens',
    body: [
      `<p>OpenAI on reasoning tokens: "${QUOTES.oaiContext}" Anthropic says the same of Claude's thinking: "${QUOTES.anthropicBilled}".</p>`,
      `<p>Thinking is often on by default. Qwen3's model card: "${QUOTES.qwenDefault}". It recommends room for long answers: "${QUOTES.qwenRec}" The same model also has a non-thinking mode, "for efficient, general-purpose dialogue".</p>`,
      `<p>Training can make traces longer. The DeepSeek-R1 paper: "${QUOTES.r1}", "${QUOTES.r1Range}". Its practice answers during training (rollouts) were allowed ${fmtInt(R1.capBefore)} and later ${fmtInt(R1.capAfter)} tokens. And sampling several answers to one question multiplies the answer tokens; only the prompt's cache can be shared (lesson 5.9).</p>`,
    ],
    callout: { kind: 'warn', text: `A chat app on a thinking model is a reasoning workload unless thinking is switched off. Check what your model does by default.` },
    changes: [['+', 'thinking = answer tokens: billed, cached, slow']], metrics: atLoad(think, 'bad'),
    scene: () => textCard('Thinking tokens', [
      ['billed as output tokens', true], ['occupy the context window', true], ['so their K and V stay in the cache', false],
      [`Qwen3: thinking on by default`, false], [`room: up to ${fmtInt(QWEN3.recOut)} answer tokens`, false, 'muted'],
    ], 'thinking is answer tokens'),
  },
  {
    short: 'Memory', chapter: 'technique', title: 'Memory per request',
    body: [
      `<p>${M.name} keeps ${fmtInt(s.per)} bytes of cache per token (lesson 5.7). A request holds its prompt's cache, plus one more token's worth for every answer token it has written.</p>`,
      `<p>So over its life a request holds, on average, its prompt plus half its answer. On a busy server, requests sit at random points of their answers, so that average is what each costs the pool. (This holds when requests have equal lengths. When lengths spread, long requests stay longer and crowd the batch, so the real average is higher: step ten.)</p>`,
      `<p>On average a reasoning request holds <b>${fmtGB(think.kvAvg)}</b>, ${(think.kvAvg / chat.kvAvg).toFixed(0)}× a chat request's ${fmtGB(chat.kvAvg)}; at its end, its peak, ${fmtGB(think.kvEnd)}. A long-context request is big from its first step: ${fmtGB(doc.kvAvg)} on average, almost all of it prompt.</p>`,
    ],
    callout: { kind: 'insight', text: `Per token, a prompt costs about twice the memory of an answer: a prompt token is held for the whole request, an answer token for about half of it on average.` },
    changes: [['+', 'average cache = prompt + half the answer']], metrics: atLoad(think, 'bad'), scene: memTable,
  },
  {
    short: 'Batch size', chapter: 'insight', title: 'Three limits on the batch',
    body: [
      `<p><b>Memory.</b> The pool holds ${fmtInt(s.poolBlocks)} blocks of ${B} tokens (lesson 5.8), and each request takes whole blocks. Dividing by the blocks each shape's average needs: ${all.map((x) => `${short(x).toLowerCase()} ${fmtInt(x.byMemory)}`).join(', ')}. That is at most: the engine also needs working memory, and a batch sized to the average sometimes overshoots, so requests get paused (lesson 5.13).</p>`,
      `<p><b>The token budget.</b> On a busy server, every finished request is replaced by a new one, whose prompt must be read too. Each step therefore reads (batch × prompt ÷ answer) prompt tokens besides the batch's answer tokens, and vLLM's budget allows ${fmtInt(BUDGET)} tokens per step on this GPU (lesson 5.11). Code completion hits it: each running request needs its one answer token plus ${fmtInt(code.P / code.O)} prompt tokens per step, about ${fmtInt(code.perRequestBudget)} tokens of budget, so only <b>${fmtInt(code.byBudget)}</b> fit. <b>The request cap</b>, ${fmtInt(VLLM.big.seqs)}, binds none of these shapes.</p>`,
      `<p>Long prompts and long answers both shrink the batch. Splitwise saw the memory limit in its benchmarks of much bigger models (BLOOM-176B and Llama-70B): answer-writing throughput "${QUOTES.memBatch}".</p>`,
    ],
    callout: { kind: 'tip', text: `The binding limit sets how many requests run at once. It sets the cost per request only when memory sets the step (next step): for reasoning, a bigger batch shares the weights among more requests. For the other shapes, a bigger batch means more requests at once and longer steps, not cheaper requests.` },
    changes: [['+', `batch: ${all.map((x) => fmtInt(x.fit)).join(' / ')}`]], metrics: atLoad(code, 'bad'),
    scene: () => fitBars(`${fmtInt(chat.fit)} chats vs ${fmtInt(think.fit)} reasoning requests`),
  },
  {
    short: 'Compute or memory', chapter: 'insight', title: 'Compute or memory: what limits each step',
    body: [
      `<p>Each step does arithmetic on every token it processes, about ${ms(chat.inTok)} per token at the floor (lesson 5.12), and reads the weights plus every running request's cache (lesson 5.2). It takes the longer of the two.</p>`,
      `<p>Prompt-heavy shapes are compute-bound: a chat step also reads ${fmtInt(chat.promptPerStep)} prompt tokens for new requests, so it takes <b>${ms(chat.step.s)}</b>; code ${ms(code.step.s)}; long context ${ms(doc.step.s)}. Reasoning requests rarely finish, so their steps read almost no prompts; reading the caches sets the step: <b>${ms(think.step.s)}</b>, memory-bound.</p>`,
      `<p>These are steady-state averages: arrivals evenly spread, prompts read in parts mixed with answer tokens (lesson 5.12). Real steps vary; a step that takes a long prompt runs longer. Each user gets one token per step, so on average the step is also each user's time between tokens: ${all.map((x) => `${ms(x.step.s)} (${short(x).toLowerCase()})`).join(', ')}. The GPU writes ${all.map((x) => `${fmtInt(x.tokS)} (${short(x).toLowerCase()})`).join(', ')} answer tokens per second.</p>`,
    ],
    callout: { kind: 'insight', text: `When memory sets the step, each answer token pays for reading its own request's whole cache, plus a share of the weights: ${pct(think.ownCacheShare)} and ${pct(think.weightShare)} for reasoning. A long trace has a big cache and shares the weights with few requests.` },
    changes: [['+', 'prompts fill compute; long answers fill memory']], metrics: atLoad(chat, ''), scene: stepTable,
  },
  {
    short: 'Token costs', chapter: 'technique', title: 'When answer tokens cost more than prompt tokens',
    body: [
      `<p>In a compute-bound step every token, prompt or answer, costs about the same ${ms(chat.inTok)}; the cache reads happen in the shadow of the arithmetic. So for chat, code and long context, GPU time per request is about (prompt + answer) × ${ms(chat.inTok)}: ${[chat, code, doc].map((x) => `${ms(x.gpuS)} (${short(x).toLowerCase()})`).join(', ')}.</p>`,
      `<p>In a memory-bound step the arithmetic waits on memory, and each answer token costs the step ÷ the batch: ${ms(think.outTokMem)} for reasoning, ${s.memX.toFixed(0)}× the arithmetic of one token. (A prompt token in such a step costs almost nothing extra: the arithmetic units are idle anyway.) That is when answer tokens get expensive: long answers on a full cache.</p>`,
      `<p>These floors count two operations per parameter per token and every byte read, but leave out attention's arithmetic over the whole context. That grows with the context, so long prompts and long traces cost more still.</p>`,
    ],
    callout: { kind: 'tip', text: `The long-context shape's ${fmtInt(doc.P)} prompt tokens are cheap one by one (${ms(doc.inTok)}) but make up ${pct(s.docShare)} of its ${ms(doc.gpuS)}.` },
    changes: [['+', `answer token: ${ms(chat.inTok)} (compute-bound) to ${ms(think.outTokMem)} (memory-bound)`]], metrics: atLoad(think, 'bad'),
    scene: () => textCard('GPU time per token, full load', [
      ['compute-bound (chat, code, long context)', true], [`any token: about ${ms(chat.inTok)}`],
      ['memory-bound (reasoning)', true], [`answer token: ${ms(think.outTokMem)}, ${s.memX.toFixed(0)}× more`],
      ['attention maths left out', false, 'muted'],
    ], `${s.memX.toFixed(0)}× when the cache sets the step`),
  },
  {
    short: 'Per request', chapter: 'case', title: 'Case: cost and wait of one request',
    body: [
      `<p>GPU time per request = step time × answer tokens ÷ batch: ${all.map((x) => `${ms(x.gpuS)} (${short(x).toLowerCase()})`).join(', ')}. The reasoning request costs ${s.gpuX.toFixed(0)}× a chat request.</p>`,
      `<p>Its own wait is one step per answer token (the step that reads its prompt also writes the first token), plus extra steps when the prompt is bigger than the budget: the long-context prompt needs ${doc.promptSteps}. A reasoning request takes <b>${ms(think.waitAtLoadS)}</b> at full load. Both numbers are right: it waits ${ms(think.waitAtLoadS)} but shares every step with ${fmtInt(think.fit - 1)} others, so its share of the GPU is ${ms(think.gpuS)}. Even alone on the GPU, where each step reads only the weights and its own cache, it needs at least ${ms(think.alone.prefill + think.alone.decode)}.</p>`,
      `<p>When the same long conversation comes back turn after turn, keeping its cache saves reading the prompt again. TGI's own comparison, on prompts over ${TGI.above.replace('+', '')} tokens: replies in ${TGI.tgiS} s in TGI against ${TGI.vllmS} s in vLLM (version not given), because "${QUOTES.tgiKeep}" Lesson 5.23 shows how.</p>`,
    ],
    callout: { kind: 'warn', text: `A request's wait grows with its answer length × the step time. No scheduling order makes a ${fmtInt(think.O)}-token answer fast for its user; fewer tokens, faster steps, or more tokens per step (speculative decoding, lesson 5.25) do.` },
    changes: [['+', `reasoning: ${ms(think.gpuS)} GPU time, ${ms(think.waitAtLoadS)} wait`]], metrics: atLoad(think, 'bad'), scene: costTable,
  },
  {
    short: 'Pictures', chapter: 'concept', title: 'Pictures and video are prompt tokens too',
    body: [
      `<p>Thinking tokens come after the prompt. Pictures and video go the other way: they are turned into tokens that sit in the prompt. The vLLM docs say of video: "${QUOTES.vllmVideo}" So for video, the docs tie the tokens to prefill time and to cache use.</p>`,
      `<p>Our reading: a picture works the same way. Take a chat request and add one picture worth ${fmtInt(IMG.tokens)} tokens. That count is an assumption for this lesson, not a measurement; real counts depend on the model and the image size. The prompt grows from ${fmtInt(chat.P)} to ${fmtInt(pic.P)} tokens. The cache each request holds grows by ${fmtGB(s.picKvBytes)} on ${M.name}, a text model used here only to show the size of the effect. At full load the server holds ${fmtInt(pic.fit)} such requests at once, not ${fmtInt(chat.fit)}.</p>`,
      `<p>Cost follows the same rule as any long prompt: prompt tokens are billed as input and read at prefill. Pruning video tokens, as the docs describe, trades some accuracy for less of both.</p>`,
    ],
    callout: { kind: 'tip', text: `Before sizing a server for a model that reads pictures, find out how many tokens one picture becomes. Then count them as prompt.` },
    changes: [['+', `one picture: ${fmtInt(chat.fit)} to ${fmtInt(pic.fit)} requests at once`]], metrics: atLoad(pic, '', 'chat with picture'),
    scene: () => textCard('Chat request plus one picture (assumed)', [
      [`prompt: ${fmtInt(chat.P)} to ${fmtInt(pic.P)} tokens`, true], [`requests at once: ${fmtInt(chat.fit)} to ${fmtInt(pic.fit)}`, true],
      [`extra cache per request: ${fmtGB(s.picKvBytes)}`], ['picture size is our assumption', false, 'muted'],
    ], 'pictures are prompt tokens'),
  },
  {
    short: 'Prices', chapter: 'tradeoff', title: 'What price lists say',
    body: [
      `<p>API prices per million tokens (official pages, ${CHECKED}): ${[PRICES.opus, PRICES.sonnet, PRICES.astra, PRICES.gpt].map((p) => `${p.name} ${usd(p.in)} in, ${usd(p.out)} out`).join('; ')}. Output costs ${s.priceX.opus.toFixed(0)}× input for the Claude models shown and for ${PRICES.astra.name}, ${s.priceX.gpt.toFixed(0)}× for ${PRICES.gpt.name}.</p>`,
      `<p>Long prompts cost more at some tiers: ${PRICES.gpt.name} above ${PRICES.gpt.longAbove} input tokens charges ${usd(PRICES.gpt.longIn)} in and ${usd(PRICES.gpt.longOut)} out; ${PRICES.haiku.name} charges ${s.longX.haiku.toFixed(0)}× its base prices for prompts over ${fmtInt(PRICES.haiku.longAbove)} tokens. Anthropic's other current models don't: "${QUOTES.sameRate}"</p>`,
      `<p>The floors here give no single ratio. When prompts keep the GPU's arithmetic busy (chat, code, long context), an answer token costs about what a prompt token costs. Only when long answers fill the cache does it cost more: ${s.memX.toFixed(0)}× the arithmetic of one token. Prices are set per model, the same across workloads, and include much this lesson leaves out (other hardware, other models, margins); they can't be derived from these floors.</p>`,
    ],
    callout: { kind: 'insight', text: `Thinking tokens are billed as output tokens at both companies, so a long trace is paid for at the output price.` },
    changes: [['+', `output ${s.priceX.opus.toFixed(0)}–${s.priceX.gpt.toFixed(0)}× input in price lists`]], metrics: atLoad(chat, ''),
    scene: () => textCard('Per million tokens: in / out', [
      ...[PRICES.opus, PRICES.sonnet, PRICES.astra, PRICES.gpt].map((p) => [`${p.name}: ${usd(p.in)} / ${usd(p.out)}`]),
      [`${PRICES.gpt.name} above ${PRICES.gpt.longAbove}: ${usd(PRICES.gpt.longIn)} / ${usd(PRICES.gpt.longOut)}`, false, 'muted'],
    ], `output ${s.priceX.opus.toFixed(0)}–${s.priceX.gpt.toFixed(0)}× input`),
  },
  {
    short: 'Distribution', chapter: 'technique', title: 'Plan with the distribution, not the max',
    body: [
      `<p>${M.name}'s config allows ${fmtInt(M.maxContext)} tokens per request: ${fmtInt(QWEN3.outRoom)} for the answer plus ${fmtInt(QWEN3.promptRoom)} for the prompt. If a server reserved that much for every request, only <b>${fmtInt(s.reserved)}</b> chat requests would fit, at ${ms(s.chatReserved.gpuS)} of GPU time each. Paging by actual length (lesson 5.8) fits ${fmtInt(chat.fit)}, at ${ms(chat.gpuS)}.</p>`,
      `<p>But one average is risky too, because long requests crowd the batch: a request stays in it for all of its answer. If ${pct(MIX.think)} of arriving chat requests were reasoning requests, they would be <b>${pct(s.runShare.think)}</b> of the running batch, and only ${fmtInt(s.mixFit)} requests would fit, not ${fmtInt(chat.fit)}. Averaging over arrivals instead would wrongly say ${fmtInt(s.naiveFit)}.</p>`,
      `<p>Lengths spread in real traffic. In the vLLM paper, ShareGPT (real conversations users shared from ChatGPT) has prompts ${PAGED_6_1.promptX}× longer than Alpaca (instructions generated by GPT-3.5), with ${PAGED_6_1.outputX}× "${QUOTES.sharegpt}" Plan with your own traffic's length distribution, weighted by how long each request stays.</p>`,
    ],
    callout: { kind: 'tip', text: `Lesson 5.51 plans capacity for peaks; this step gives it the input: lengths, weighted by time in the batch, not just request counts.` },
    changes: [['+', `reserve the max: ${fmtInt(s.reserved)} fit; page: ${fmtInt(chat.fit)}; a ${pct(MIX.think)} reasoning mix: ${fmtInt(s.mixFit)}`]],
    metrics: atLoad(s.chatReserved, 'bad', 'chat, reserving the max'),
    scene: () => barsCard('Chat requests that fit', [
      { label: 'Reserve max', v: s.reserved, text: fmtInt(s.reserved), color: 'var(--c-wait)' },
      { label: 'Paged', v: chat.fit, text: fmtInt(chat.fit), color: 'var(--c-a)' },
      { label: `+${pct(MIX.think)} reasoning`, v: s.mixFit, text: fmtInt(s.mixFit), color: 'var(--c-c)' },
    ], `${s.reservedX.toFixed(0)}× more with paging`),
  },
  {
    short: 'Tune', chapter: 'solution', title: 'Tune for the workload',
    body: [
      `<p>Each workload wants different things. DistServe set a latency target (an SLO, the speed a service promises) per workload: ${DISTSERVE.map((d) => `${d.app.toLowerCase()} (${d.model}): first token within ${d.ttft} s, then ${d.tpot} s per token`).join('; ')}. For summarization the paper says: "${QUOTES.longbench}" (TTFT is time to first token; TPOT is time per output token; SLO is the target.)</p>`,
      `<p>vLLM's token budget (lesson 5.11) trades these off. Its docs (ITL is inter-token latency, the gap between one token and the next): "${QUOTES.vllmItl}" "${QUOTES.vllmTtft}" Offline batch jobs have no user waiting, so they aim for throughput: vLLM suggests a budget above ${fmtInt(VLLM.throughputAbove)} tokens. In these floors, the budget sets how many code completions run at once, but the arithmetic sets their tokens per second (about ${fmtInt(code.tokS)}), so a bigger budget doesn't raise it. Real servers have per-step costs this simple model leaves out: check such advice with your own benchmark (lesson 5.48).</p>`,
      `<p>For reasoning, the biggest lever is the length itself: switch thinking off where it isn't needed (Qwen3 has a switch), and cap answer length per request. Volume matters too: GPU time per request × requests per day gives the GPUs you need (lesson 5.51). Lesson 5.22 maps symptoms to these knobs.</p>`,
    ],
    callout: { kind: 'insight', text: `Pick the target first (time to first token, time per token, or throughput), then the knobs; the same server tuned for chat is mistuned for long prompts.` },
    changes: [['+', 'targets per workload; budget; thinking on or off']], metrics: atLoad(chat, 'good'),
    scene: () => tableCard('DistServe latency targets', [['workload', 14, 'start'], ['first token', 290, 'end'], ['per token', 400, 'end']],
      DISTSERVE.map((d) => [d.app === 'Code completion' ? 'Code' : d.app, `${d.ttft} s`, `${d.tpot} s`]), 'each workload, its own target'),
  },
  {
    short: 'Recap', chapter: 'recap', title: 'Recap',
    body: [`<ul class="takeaways">
      <li>Workloads differ in prompt length, answer length and thinking: measured medians range from ${fmtInt(SPLITWISE.codeO)}-token to ${fmtInt(SPLITWISE.convO)}-token answers, and reasoning runs to tens of thousands.</li>
      <li>A request holds about prompt + half its answer of cache. Memory, the token budget and the request cap set the batch: ${fmtInt(chat.fit)} chats, ${fmtInt(code.fit)} code completions (budget), ${fmtInt(think.fit)} reasoning requests on one ${G.name}.</li>
      <li>Prompt-heavy shapes make each step compute-bound; long answers make it memory-bound, and then each answer token costs ${s.memX.toFixed(0)}× a token's arithmetic.</li>
      <li>Thinking tokens are answer tokens: billed as output, kept in the cache.</li>
      <li>Plan with the length distribution, weighted by time in the batch, and tune for each workload's target.</li>
    </ul>`],
    callout: { kind: 'next', text: `Next: 5.17 The engine landscape.` },
    changes: [], metrics: atLoad(think, 'bad'),
    scene: () => fitBars('lengths set the batch'),
  },
];

// ---------- extras: calculator, code, quiz, sources -------------------------

function tryIt(el) {
  el.innerHTML = `
    <h2>Try it: shape your workload</h2>
    <p class="lead">${M.name} on one ${G.name}, busy. Pick a shape or set your own prompt and answer lengths. Floors, attention left out.</p>
    <div class="calc">
      <div>
        <label for="w-shape">Start from</label>
        <select id="w-shape">${Object.entries(SHAPES).map(([k, x]) => `<option value="${k}">${x.label}</option>`).join('')}</select>
        <label for="w-p">Prompt tokens: <span class="val" id="w-p-v"></span></label>
        <input type="range" id="w-p" min="${TRY.min}" max="${QWEN3.native}" step="${TRY.step}" value="${chat.P}" />
        <label for="w-o">Answer tokens: <span class="val" id="w-o-v"></span></label>
        <input type="range" id="w-o" min="${TRY.min}" max="${QWEN3.native}" step="${TRY.step}" value="${chat.O}" />
        <div class="out" id="w-out" aria-live="polite"></div>
        <div class="note" id="w-note" aria-live="polite"></div>
      </div>
      <div><svg viewBox="0 0 900 560" id="w-svg" class="stage" role="img" aria-label="Requests that fit and GPU time"></svg></div>
    </div>`;
  const $ = (id) => el.querySelector('#' + id);
  const load = (k) => { $('w-p').value = SHAPES[k].P; $('w-o').value = SHAPES[k].O; };
  const update = () => {
    const P = +$('w-p').value, O = +$('w-o').value, note = $('w-note');
    $('w-p-v').textContent = fmtInt(P); $('w-o-v').textContent = fmtInt(O);
    if (P + O > M.maxContext) {
      $('w-out').innerHTML = ''; note.className = 'note bad';
      note.textContent = `${fmtInt(P + O)} tokens is more than ${M.name}'s ${fmtInt(M.maxContext)} positions. Shorten the prompt or the answer.`;
      paint($('w-svg'), () => ''); return;
    }
    const x = shapeAtLoad({ P, O }), a = aloneS({ P, O });
    if (x.fit < TRY.min) {
      $('w-out').innerHTML = ''; note.className = 'note bad';
      note.textContent = `Each request would need ${fmtInt(x.perRequestBudget)} tokens of budget per step, more than vLLM's ${fmtInt(BUDGET)}: the server would spend its steps reading prompts and fall behind. This simple model doesn't cover that case; lengthen the answer or shorten the prompt.`;
      paint($('w-svg'), () => ''); return;
    }
    $('w-out').innerHTML = [
      ['Cache at the end', fmtGB(x.kvEnd)], ['Requests at once', `${fmtInt(x.fit)} (${x.limit})`], ['One step', `${ms(x.step.s)} (${x.step.bound})`],
      ['Answer tokens per second', fmtInt(x.tokS)], ['GPU time per request', ms(x.gpuS)], ['Its wait, full load', ms(x.waitAtLoadS)],
    ].map(([k, v]) => `<div class="metric set"><div class="k">${k}</div><div class="v">${v}</div></div>`).join('');
    note.className = 'note';
    const why = { memory: `memory sets the batch (${fmtInt(x.fit)} requests of about ${fmtInt(x.avgTokens)} tokens each)`, budget: `the token budget sets the batch (each step must also read ${fmtInt(x.promptPerStep)} prompt tokens for new requests)`, cap: `vLLM's request cap sets the batch` }[x.limit];
    note.textContent = `Alone on the GPU it would need at least ${ms(a.prefill + a.decode)}. At full load, ${why}; each step is ${x.step.bound}-bound.`;
    paint($('w-svg'), () => barsCard('Requests at once', [
      ...all.map((y) => ({ label: short(y), v: y.fit, text: fmtInt(y.fit), color: COLOR[y.label] })),
      { label: 'Yours', v: x.fit, text: fmtInt(x.fit), color: 'var(--accent-ink)' },
    ], `yours: ${fmtInt(x.fit)} at once, ${ms(x.step.s)} per step`));
  };
  $('w-shape').addEventListener('change', () => { load($('w-shape').value); update(); });
  el.addEventListener('input', (e) => { if (e.target.id !== 'w-shape') update(); });
  let timer;
  window.addEventListener('resize', () => { clearTimeout(timer); timer = setTimeout(update, 200); });
  update();
}

export const lesson = {
  id: 'workload', number: '5.16', track: 'Track 5: Inference engineering', section: 'C. Batching and scheduling',
  title: 'Workload shape',
  summary: 'How long prompts, long answers and reasoning traces set the batch size, the memory and the cost of each request.',
  minutes: 12, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '5.17 The engine landscape', nextHref: '#/5.17/1',
  metrics: [{ key: 'fit', label: 'At once' }, { key: 'step', label: 'Per step' }, { key: 'req', label: 'Per request' }],
  legend: [],
  goals: [
    { text: 'Measured shapes, and why thinking counts as answer tokens', step: 2 },
    { text: 'Memory per request and how many fit at once', step: 4 },
    { text: 'Why answer tokens cost more than prompt tokens, and how much more', step: 7 },
    { text: 'What prices say, and how to plan and tune per workload', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    tryit: tryIt,
    code: (el) => codeCell(el, new URL('./kv_workload.py', import.meta.url), 'Each shape\'s cache, batch, step time and GPU time per request. Change the lengths and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/workload/math.js'),
  },
};
