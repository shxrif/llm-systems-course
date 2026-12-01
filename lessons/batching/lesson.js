// Lesson 5.11: Continuous batching with a token budget. Every number comes from ./math.js (and 5.7-5.9
// through it); no number is typed here (tests/check-batching.mjs fails if one is).
import {
  story, quiz, TOY, VLLM, HF, ORCA, VLLM_PAPER, QUOTES, MODELS, GPUS, KV_DTYPES, SOURCES, CHECKED,
  bytesPerToken, kvBudget, blocksFor, poolBlocks, stepTokens, fmtInt, fmtGB, fmtTokens,
} from './math.js';
import { pill, pillStep, labelScaleNow } from '../../js/iso.js';
import { WORK, DEEPER } from './math.js';
import { workBox, deeperBox } from '../../js/extras.js';
import { paint } from '../../js/player.js';
import { codeCell, quizBox, sourcesBox } from '../../js/extras.js';
import { t2, card } from '../paged-attention/lesson.js';

const s = story();
const q = s.q, st = s.st, co = s.co;
const REQ = { A: 'var(--c-a)', B: 'var(--c-b)', C: 'var(--c-c)', D: 'var(--c-d)', E: 'var(--c-wait)', F: 'var(--c-weights)', G: 'var(--c-kv)', H: 'var(--c-gpu)' };
const ids = Object.keys(TOY.answers);
const firstBatch = ids.slice(0, TOY.lanes), secondBatch = ids.slice(TOY.lanes);
const T = (n) => fmtTokens(n);
const pct = (x) => `${x.toFixed(1)}%`;
const metric = (v, tone, sub) => ({ v, tone, sub });
const lens = (list) => list.map((id) => TOY.answers[id]).join(', ');
const E = s.joiner;
const longest = Math.max(...firstBatch.map((id) => TOY.answers[id])), longestId = firstBatch.find((id) => TOY.answers[id] === longest);

// ---------- scenes ----------------------------------------------------------

// Lanes over time. Static: each batch lasts as long as its longest answer (the rest is hatched, idle).
function gantt(run, { hero, mode }) {
  const unit = 4.6, lx = 70, rowH = 28, W = lx + st.steps * unit + 24, H = 70 + TOY.lanes * rowH + 30;
  let inner = t2(14, 26, mode === 'static' ? `Static batches of ${TOY.lanes}` : 'Continuous: lanes refill at once', { size: 14, weight: 700 });
  for (let lane = 0; lane < TOY.lanes; lane++) inner += t2(14, 64 + lane * rowH, `lane ${lane + 1}`, { size: 14, cls: 'muted' });
  for (const r of run.rows) {
    const y = 46 + r.lane * rowH, x = lx + r.start * unit, w = (r.end - r.start) * unit;
    inner += `<rect class="bar" x="${x.toFixed(1)}" y="${y}" width="${w.toFixed(1)}" height="${rowH - 6}" rx="4" fill="${REQ[r.id]}"/>`;
    inner += t2(x + w / 2, y + 16, r.id, { size: 14, weight: 700, anchor: 'middle', cls: 'num' });
    if (mode === 'static' && r.batchEnd > r.end) inner += `<rect x="${(lx + r.end * unit).toFixed(1)}" y="${y}" width="${((r.batchEnd - r.end) * unit).toFixed(1)}" height="${rowH - 6}" rx="4" fill="url(#hatch)" opacity="0.7"/>`;
  }
  const yAxis = 46 + TOY.lanes * rowH + 4;
  inner += `<line class="leader" x1="${lx}" y1="${yAxis}" x2="${lx + run.steps * unit}" y2="${yAxis}"/>`;
  inner += t2(lx + run.steps * unit, yAxis + 20, `step ${run.steps}`, { size: 14, weight: 700, anchor: 'end' });
  const k = labelScaleNow();
  let out = card(450 - (W * k) / 2, 285 - (H * k) / 2, W, H, inner);
  out += pill(450, 285 - (H * k) / 2 - 36, hero, { hero: true });
  return out;
}

// Rows padded to the longest: real tokens coloured, padding hatched.
function padGrid(rows, { hero, title, unitLabel }) {
  const c = 24, lx = 56, cols = Math.max(...rows.map((r) => r.n)), W = lx + cols * c + 16, H = 60 + rows.length * (c + 4) + 26;
  let inner = t2(14, 26, title, { size: 14, weight: 700 });
  rows.forEach((r, i) => {
    const y = 42 + i * (c + 4);
    inner += t2(14, y + 17, r.id, { size: 14, weight: 700 });
    for (let j = 0; j < cols; j++) {
      const x = lx + j * c;
      inner += j < r.n
        ? `<rect class="bar" x="${x}" y="${y}" width="${c - 3}" height="${c - 3}" rx="3" fill="${REQ[r.id]}"/>`
        : `<rect class="cell" x="${x}" y="${y}" width="${c - 3}" height="${c - 3}" rx="3" fill="url(#hatch)"/>`;
    }
  });
  inner += t2(14, H - 12, unitLabel, { size: 14, cls: 'muted' });
  const k = labelScaleNow();
  let out = card(450 - (W * k) / 2, 285 - (H * k) / 2, W, H, inner);
  out += pill(450, 285 - (H * k) / 2 - 36, hero, { hero: true });
  return out;
}

// Ragged batching: one flat row, with the cumulative lengths under the boundaries.
function raggedRow() {
  const c = 26, lx = 20, n = s.swap.real, W = lx + n * c + 24, H = 150;
  const owners = s.stay.concat(Array(TOY.newcomerPrompt).fill(E));
  let inner = t2(14, 26, `One flat row: ${n} tokens, no batch axis`, { size: 14, weight: 700 });
  owners.forEach((id, j) => {
    const x = lx + j * c;
    inner += `<rect class="bar" x="${x}" y="44" width="${c - 3}" height="34" rx="4" fill="${REQ[id]}"/>` + t2(x + (c - 3) / 2, 66, id, { size: 14, weight: 700, anchor: 'middle', cls: 'num' });
  });
  s.cu.forEach((b) => {
    const x = lx + b * c - 1.5;
    inner += `<line class="leader" x1="${x}" y1="38" x2="${x}" y2="92"/>` + t2(x, 110, String(b), { size: 14, weight: 700, anchor: 'middle' });
  });
  inner += t2(14, 138, 'cumulative lengths mark the starts', { size: 14, cls: 'muted' });
  const k = labelScaleNow();
  let out = card(450 - (W * k) / 2, 285 - (H * k) / 2, W, H, inner);
  out += pill(450, 285 - (H * k) / 2 - 36, `${n} tokens, no padding`, { hero: true });
  return out;
}

// The toy token budget: decodes first, then the waiting prompt fills what is left.
function budgetBar({ prompt, hero }) {
  const c = 19.5, lx = 98, W = lx + TOY.budget * c + 14;
  const r = stepTokens(TOY.budget, s.stay.length, prompt);
  const rows = [['this step', s.stay, r.now]];
  if (r.later) rows.push(['next step', s.stay, r.later]);
  const H = 64 + rows.length * 40 + 24;
  let inner = t2(14, 26, `A budget of ${TOY.budget} tokens per step`, { size: 14, weight: 700 });
  rows.forEach(([label, dec, n], i) => {
    const y = 44 + i * 40;
    inner += t2(14, y + 18, label, { size: 14, cls: 'muted' });
    const cells = dec.map((id) => id).concat(Array(n).fill(E));
    for (let j = 0; j < TOY.budget; j++) {
      const x = lx + j * c;
      inner += j < cells.length
        ? `<rect class="bar" x="${x}" y="${y}" width="${c - 3}" height="26" rx="3" fill="${REQ[cells[j]]}"/>` + t2(x + (c - 3) / 2, y + 18, cells[j], { size: 14, weight: 700, anchor: 'middle', cls: 'num' })
        : `<rect class="cell" x="${x}" y="${y}" width="${c - 3}" height="26" rx="3"/>`;
    }
  });
  inner += t2(14, H - 14, `${s.stay.join(', ')}: one token each; ${E}: its ${prompt}-token prompt`, { size: 14 });
  const k = labelScaleNow();
  let out = card(450 - (W * k) / 2, 285 - (H * k) / 2, W, H, inner);
  out += pill(450, 285 - (H * k) / 2 - 36, hero, { hero: true });
  return out;
}

// The real server's three limits, with the newcomer's needs.
function limitsCard() {
  const W = 420, L = 240, lx = 160, rowH = 46;
  const rows = [
    ['tokens this step', s.chats, s.d.server, `${fmtInt(s.chats)} of ${fmtInt(s.d.server)}`, s.newcomerNow],
    ['requests', s.chats, s.d.seqs, `${fmtInt(s.chats)} of ${fmtInt(s.d.seqs)}`, 1],
    ['KV blocks', s.usedAfter, s.p.pool, `${fmtInt(s.usedAfter)} of ${fmtInt(s.p.pool)}`, s.newBlocks],
  ];
  const H = 50 + rows.length * rowH + 30;
  let inner = t2(14, 26, `${q.name}, ${s.chats} chats of ${T(s.chatTokens)}`, { size: 14, weight: 700 });
  rows.forEach(([label, used, cap, txt, need], i) => {
    const y = 50 + i * rowH, wUsed = Math.max(2, (L * used) / cap), wNeed = Math.max(3, (L * need) / cap), over = used + need > cap;
    inner += t2(14, y + 16, label, { size: 14 });
    inner += `<rect class="track" x="${lx}" y="${y + 3}" width="${L}" height="16" rx="4"/>`;
    inner += `<rect class="bar" x="${lx}" y="${y + 3}" width="${wUsed.toFixed(1)}" height="16" rx="4" fill="var(--c-kv)"/>`;
    inner += `<rect class="bar" x="${(lx + Math.min(wUsed, L - 3)).toFixed(1)}" y="${y + 3}" width="${Math.min(wNeed, L).toFixed(1)}" height="16" rx="3" fill="${over ? 'var(--c-wait)' : 'var(--c-a)'}" opacity="0.85"/>`;
    inner += t2(lx, y + 36, txt, { size: 14, cls: 'muted' });
  });
  inner += t2(14, H - 14, `newcomer: ${T(s.newcomer)}, ${s.newBlocks} blocks; ${s.freeAfter} free`, { size: 14, weight: 700 });
  const k = labelScaleNow();
  let out = card(450 - (W * k) / 2, 285 - (H * k) / 2, W, H, inner);
  out += pill(450, 285 - (H * k) / 2 - 36, 'memory, not the budget, holds it back', { hero: true });
  return out;
}

// The scheduler loop, once per step.
function loopCard() {
  const W = 420, rows = [
    'finished requests leave, free blocks',
    'answers: one token each',
    'prompts: next piece, or join',
    '…if seats and KV blocks allow',
    'one forward pass over the flat row',
    'a token per answer; repeat',
  ];
  const H = 44 + rows.length * 28 + 10;
  let inner = t2(14, 26, 'Every step, the scheduler:', { size: 14, weight: 700 });
  rows.forEach((r, i) => {
    const y = 56 + i * 28, sub = r.startsWith('…');
    if (!sub) inner += `<circle cx="26" cy="${y - 5}" r="10" fill="var(--c-kv)"/>` + t2(26, y, String(rows.slice(0, i + 1).filter((x) => !x.startsWith('…')).length), { size: 14, weight: 700, anchor: 'middle', cls: 'num' });
    inner += t2(sub ? 60 : 46, y, r, { size: 14, cls: sub ? 'muted' : '' });
  });
  inner += `<path class="wire" d="M${W - 18},${44 + (rows.length - 1) * 28} L${W - 18},44" marker-end="url(#arrow)"/>`;
  const k = labelScaleNow();
  let out = card(450 - (W * k) / 2, 285 - (H * k) / 2, W, H, inner);
  out += pill(450, 285 - (H * k) / 2 - 36, 'one loop, every step', { hero: true });
  return out;
}

// What the budget trades, in vLLM's and Hugging Face's own words.
function tuneCard() {
  const W = 420, H = 196;
  let inner = t2(14, 26, 'Choosing the token budget', { size: 14, weight: 700 });
  inner += t2(14, 58, `smaller (e.g. ${fmtInt(VLLM.itlExample)})`, { size: 14, weight: 700 }) + t2(14, 80, 'fewer prompts slow the decodes:', { size: 14 }) + t2(14, 100, 'smoother tokens (better ITL)', { size: 14 });
  inner += t2(14, 132, `larger (over ${fmtInt(VLLM.throughputAbove)})`, { size: 14, weight: 700 }) + t2(14, 154, 'more prompt tokens per step:', { size: 14 }) + t2(14, 174, 'faster first token, more throughput', { size: 14 });
  const k = labelScaleNow();
  let out = card(450 - (W * k) / 2, 270 - (H * k) / 2, W, H, inner);
  out += pill(450, 270 - (H * k) / 2 - 36, 'smaller: smoother; larger: faster start', { hero: true });
  out += pill(450, 270 + (H * k) / 2 + 30, `vLLM ${VLLM.version} on an H100: ${fmtInt(s.d.server)} (server)`, {});
  return out;
}

function orcaCard() {
  const W = 420, H = 176;
  let inner = t2(14, 26, 'Where continuous batching came from', { size: 14, weight: 700 });
  inner += t2(14, 58, `Orca (${ORCA.year})`, { size: 14, weight: 700 }) + t2(14, 80, 'iteration-level scheduling,', { size: 14 }) + t2(14, 100, `${ORCA.speedup}× FasterTransformer's throughput`, { size: 14 });
  inner += t2(14, 132, 'vLLM (PagedAttention)', { size: 14, weight: 700 }) + t2(14, 154, `${VLLM_PAPER.speedLow}–${VLLM_PAPER.speedHigh}× FasterTransformer, own Orca`, { size: 14 });
  const k = labelScaleNow();
  let out = card(450 - (W * k) / 2, 270 - (H * k) / 2, W, H, inner);
  out += pill(450, 270 - (H * k) / 2 - 36, `Orca: ${ORCA.speedup}× at the same latency`, { hero: true });
  out += pill(450, 270 + (H * k) / 2 + 30, 'different papers, different setups', {});
  return out;
}

// ---------- steps -----------------------------------------------------------

const firstPrompts = s.first.map((id) => ({ id, n: TOY.prompts[id] }));
const swapRows = s.stay.map((id) => ({ id, n: 1 })).concat([{ id: E, n: TOY.newcomerPrompt }]);
const base = { steps: metric(`${st.steps}`, 'bad', 'static'), busy: metric(pct(st.busyPct), 'bad', 'lanes busy'), wait: metric(`step ${st.wait[E]}`, 'bad', `${E} starts`) };
const withCont = { steps: metric(`${co.steps}`, 'good', `was ${st.steps}`), busy: metric(pct(co.busyPct), 'good', `was ${pct(st.busyPct)}`), wait: metric(`step ${co.wait[E]}`, 'good', `was ${st.wait[E]}`) };
const withBudget = { ...withCont, budget: metric(`${TOY.budget}`, '', 'toy tokens per step') };
const real = { ...withCont, budget: metric(fmtInt(s.d.server), '', `vLLM ${VLLM.version}, H100`) };

const steps = [
  {
    short: 'Static', chapter: 'problem',
    title: 'A batch waits for its slowest answer',
    body: [
      `<p>The support bot from lesson 5.7 answers many people at once, because one pass over the weights can serve many requests (lesson 5.3). Each pass is one <b>step</b>: it reads new prompts (<b>prefill</b>) and writes one more token of every answer in progress (<b>decode</b>). The simple way to share it is a <b>static batch</b>: take ${TOY.lanes} requests, run them together, and start the next ${TOY.lanes} when all are done.</p>`,
      `<p>Our toy has ${TOY.lanes} <b>lanes</b>, one per request in the batch (a real server calls them seats), and ${ids.length} waiting requests, ${ids.join(', ')}, with answers of ${lens(firstBatch)} and then ${lens(secondBatch)} tokens. To compare schedules on answers alone, the toy leaves prompt reading out of the timing. The first batch lasts ${longest} steps, because ${longestId}'s answer is that long; lanes whose answer ended just wait.</p>`,
      `<p>All ${ids.length} take <b>${st.steps} steps</b>, and the lanes do real work only <b>${pct(st.busyPct)}</b> of the time. ${E} waits until step ${st.wait[E]} to start. For one batch, the busy share is the average length ÷ the longest.</p>`,
    ],
    callout: { kind: 'warn', text: `Hugging Face's blog on this kind of batching: "${QUOTES.sameLength}".` },
    changes: [['+', `${TOY.lanes} lanes, ${ids.length} requests`], ['~', `${st.steps} steps, ${pct(st.busyPct)} busy`]],
    metrics: base,
    scene: () => gantt(st, { mode: 'static', hero: `${st.steps} steps, lanes busy ${pct(st.busyPct)}` }),
  },
  {
    short: 'Padding', chapter: 'problem',
    title: 'Padding: the second waste',
    body: [
      `<p>Prompts differ in length too. A GPU works on rectangular arrays: one row per request (the <b>batch axis</b>) and one column per token. So a static batch pads every prompt to the longest with dummy <b>padding tokens</b>, and the model processes them for nothing.</p>`,
      `<p>The first batch's prompts are ${firstPrompts.map((r) => r.n).join(', ')} tokens. Padded to ${Math.max(...firstPrompts.map((r) => r.n))}, they fill ${s.pad.slots} slots, of which <b>${s.pad.slots - s.pad.real} are padding</b>.</p>`,
      `<p>So there are two wastes: lanes that sit idle after their answer ends, and padding slots in the prompts.</p>`,
    ],
    callout: { kind: 'insight', text: `Hugging Face's blog: "${QUOTES.rectangular}".` },
    changes: [['+', `${s.pad.slots - s.pad.real} of ${s.pad.slots} prompt slots are padding`]],
    metrics: base,
    scene: () => padGrid(firstPrompts, { title: 'The first batch\'s prompts, padded', hero: `${s.pad.slots - s.pad.real} of ${s.pad.slots} slots are padding`, unitLabel: 'one square: one token; hatched: padding' }),
  },
  {
    short: 'Every step', chapter: 'technique',
    title: 'Decide every step, not every batch',
    body: [
      `<p>The fix is to choose the batch again at every step. When a request finishes, it leaves at once, and a waiting request takes its lane. This is <b>iteration-level scheduling</b>, from the Orca paper (${ORCA.year}); an iteration is one step.</p>`,
      `<p>In the toy, ${s.leaver} finishes at step ${s.joinAt} and ${E} starts right then, not at step ${st.wait[E]}. All ${ids.length} requests finish in <b>${co.steps} steps</b> instead of ${st.steps}, and the lanes are busy <b>${pct(co.busyPct)}</b> of the time. Not all the time: once the queue is empty, lanes go idle while the last answers finish.</p>`,
      `<p>The gain comes from uneven lengths. For one batch, the best possible speedup is longest ÷ average, and no schedule can do better than keeping all ${TOY.lanes} lanes busy, so it never exceeds ${TOY.lanes}×. With equal lengths there is nothing to gain.</p>`,
    ],
    callout: { kind: 'insight', text: `The PagedAttention paper on these techniques: "${QUOTES.afterEach}"` },
    changes: [['~', `${st.steps} → ${co.steps} steps`], ['~', `${E} starts at step ${co.wait[E]}, not ${st.wait[E]}`]],
    metrics: withCont,
    scene: () => gantt(co, { mode: 'continuous', hero: `${co.steps} steps, lanes busy ${pct(co.busyPct)}` }),
  },
  {
    short: 'Newcomer', chapter: 'problem',
    title: 'A newcomer brings a whole prompt',
    body: [
      `<p>When ${E} joins at step ${s.joinAt}, ${s.stay.join(', ')} each need one token this step. But ${E}'s prompt (${T(TOY.newcomerPrompt)}) has not been read yet: it must go through the model first (its prefill). The toy's timing leaves this out; lesson 5.12 shows what it costs.</p>`,
      `<p>In a rectangular batch, that means one row of ${TOY.newcomerPrompt} and three rows of one, all padded to ${TOY.newcomerPrompt}: <b>${s.swap.slots} slots for ${s.swap.real} real tokens</b>.</p>`,
      `<p>So swapping requests in and out makes padding worse, not better.</p>`,
    ],
    callout: { kind: 'warn', text: `Hugging Face's blog: with padded batches, "${QUOTES.swapPadding}".` },
    changes: [['+', `${E} joins: ${T(TOY.newcomerPrompt)} to read`], ['~', `${s.swap.slots - s.swap.real} of ${s.swap.slots} slots padding`]],
    metrics: withCont,
    scene: () => padGrid(swapRows, { title: `Step ${s.joinAt}, padded`, hero: `${s.swap.slots - s.swap.real} of ${s.swap.slots} slots are padding`, unitLabel: `${s.stay.join(', ')} decode; ${E} reads its prompt` }),
  },
  {
    short: 'Ragged', chapter: 'technique',
    title: 'Drop the batch axis',
    body: [
      `<p>Instead, put every token of the step in <b>one flat row</b>: ${s.stay.join(', ')}'s new tokens, then ${E}'s ${TOY.newcomerPrompt} prompt tokens. That is ${s.swap.real} tokens and no padding. This is <b>ragged batching</b>.</p>`,
      `<p>The layers that work on each token alone, such as the multiplications by the weight matrices, treat the row as one big batch. Attention must not mix requests. The <b>cumulative lengths</b>, here ${s.cu.join(', ')}, mark which tokens of the row belong to which request, and each request's tokens attend only to that request's keys: its cached K and V plus its new tokens. Each token also keeps its own position within its request.</p>`,
      `<p>In vLLM, each step's attention metadata carries where each request's tokens start in the row, each request's total length and its block table (lesson 5.10). Hugging Face's blog names the pair: "${QUOTES.definition}".</p>`,
    ],
    callout: { kind: 'insight', text: `Hugging Face's blog: "${QUOTES.ragged}"` },
    changes: [['~', `${s.swap.real} tokens in one row, no padding`], ['+', `cumulative lengths: ${s.cu.join(', ')}`]],
    metrics: { ...withCont },
    scene: raggedRow,
  },
  {
    short: 'Budget', chapter: 'technique',
    title: 'One budget of tokens per step',
    body: [
      `<p>A flat row can hold any mix of requests, but a longer row makes the step slower and needs more memory for its working data. So the server caps it: the <b>token budget</b>, the most tokens one step may process (vLLM calls it <code>max_num_batched_tokens</code>).</p>`,
      `<p>vLLM fills it in a fixed order. Requests writing answers go first, one token each. Waiting prompts get what is left, and a prompt that does not fit is cut into pieces, one piece per step (lesson 5.12). With a toy budget of ${TOY.budget}: ${s.stay.length} decodes + ${E}'s ${TOY.newcomerPrompt} = ${s.stay.length + TOY.newcomerPrompt} tokens, one step.</p>`,
      `<p>A ${TOY.longPrompt}-token prompt would get the ${s.long.left} tokens left over now and its last ${s.long.later} in the next step, while the others keep writing.</p>`,
    ],
    callout: { kind: 'insight', text: `vLLM's docs: "${QUOTES.decodeFirst} ${QUOTES.fillBudget} ${QUOTES.autoChunk}"` },
    changes: [['+', `budget: ${TOY.budget} tokens per step`], ['~', `${TOY.longPrompt}-token prompt: ${s.long.now} now, ${s.long.later} next step`]],
    metrics: withBudget,
    scene: () => budgetBar({ prompt: TOY.longPrompt, hero: `decodes first, then ${s.long.now} of the prompt` }),
  },
  {
    short: 'Three limits', chapter: 'insight',
    title: 'The real server has three limits',
    body: [
      `<p>On an H100, vLLM ${VLLM.version} sets the budget to <b>${fmtInt(s.d.server)} tokens per step</b> for its API server (${fmtInt(s.d.offline)} when run from Python) and allows up to <b>${fmtInt(s.d.seqs)} requests</b> at once. The third limit is memory: before it admits a new request, vLLM checks that blocks for its whole prompt are free (lesson 5.8). Hugging Face's engine has similar limits: a token budget, a cache budget and a request cap.</p>`,
      `<p>Our ${s.chats} chats of ${T(s.chatTokens)} use ${s.chats} tokens of the budget (one each) and ${s.chats} of the seats, but ${fmtInt(s.usedBlocks)} of the ${fmtInt(s.p.pool)} blocks in our pool (lesson 5.8's estimate; a real engine keeps some memory free, so its pool is a little smaller). Each chat's next token starts a new block, so the decodes take ${s.decodeNewBlocks} more, leaving ${s.freeAfter}.</p>`,
      `<p>Now a new request arrives with lesson 5.9's ${fmtInt(s.newcomer)}-token prompt, none of it cached. The budget has ${fmtInt(s.leftBudget)} tokens to spare, so all of it could be read in one step. But its K and V need <b>${s.newBlocks} blocks</b>, and only <b>${s.freeAfter}</b> are free. The request waits until chats finish. (A running request that runs out of blocks is another story: lesson 5.13.)</p>`,
    ],
    callout: { kind: 'insight', text: `vLLM ${VLLM.version}'s default: "${QUOTES.reserveFull}". Its code then notes: "${QUOTES.cannot}"` },
    changes: [['~', `budget ${fmtInt(s.d.server)}, ${fmtInt(s.d.seqs)} requests, ${fmtInt(s.p.pool)} blocks`], ['+', `newcomer needs ${s.newBlocks} blocks; ${s.freeAfter} free`]],
    metrics: real,
    scene: limitsCard,
  },
  {
    short: 'The loop', chapter: 'solution',
    title: 'The loop, every step',
    body: [
      `<p>Put together, each step runs the same loop. Finished requests leave and free their blocks. Requests writing answers get one token each; a request partway through its prompt gets its next piece. Waiting prompts fill the rest of the budget, cut to fit, if a seat and blocks for their whole prompt are free.</p>`,
      `<p>Then one forward pass runs over the flat row. Each request writing an answer gets its next token, and the loop starts again.</p>`,
      `<p>vLLM's scheduler does not even keep separate prefill and decode stages. Each request only has a count of tokens already processed and a count it should reach; each step the scheduler hands out tokens so the first catches up with the second.</p>`,
    ],
    callout: { kind: 'insight', text: `vLLM's scheduler code: "${QUOTES.noPhase}"` },
    changes: [['+', 'one loop: leave, decode, admit, run']],
    metrics: real,
    scene: loopCard,
  },
  {
    short: 'Tuning', chapter: 'tradeoff',
    title: 'Choosing the budget',
    body: [
      `<p>The budget trades two kinds of waiting. <b>Time to first token</b> (TTFT) is how long a new user waits for the first word; <b>inter-token latency</b> (ITL) is the gap between words in an answer already running (lesson 5.4 measures both). <b>Throughput</b> is how many tokens the whole server writes per second.</p>`,
      `<p>A small budget lets fewer prompt tokens into each step, so steps stay short and running answers flow smoothly: better ITL. A large one reads new prompts faster, better TTFT, and gets more done per step. vLLM's docs give ${fmtInt(VLLM.itlExample)} as an example of a smaller value with better ITL, and recommend over ${fmtInt(VLLM.throughputAbove)} for throughput, especially for small models on large GPUs.</p>`,
      `<p>Hugging Face Transformers defaults to ${fmtInt(HF.maxBatchTokens)} and warns that a larger budget needs bigger input buffers, which leaves less memory for KV blocks. Lesson 5.22 returns to tuning with measured symptoms.</p>`,
    ],
    callout: { kind: 'tip', text: `vLLM's docs: "${QUOTES.smallerItl}" And: "${QUOTES.higherTtft}"` },
    changes: [['+', `vLLM: ${fmtInt(VLLM.itlExample)} for smooth output (an example), over ${fmtInt(VLLM.throughputAbove)} for throughput`]],
    metrics: real,
    scene: tuneCard,
  },
  {
    short: 'Orca', chapter: 'case',
    title: 'Case: where the idea came from',
    body: [
      `<p>Orca (Yu et al., OSDI ${ORCA.year}) introduced iteration-level scheduling, along with selective batching, "${QUOTES.selective}". On ${ORCA.model} it reached <b>${ORCA.speedup}×</b> the throughput of NVIDIA's FasterTransformer at the same latency. FasterTransformer batched whole requests: Sarathi-Serve's authors list it among "request-level batching systems".</p>`,
      `<p>Orca still kept each request's KV cache in one piece; the vLLM paper says such systems "${QUOTES.contiguous}". vLLM kept the per-step schedule and added PagedAttention (lesson 5.8). Its paper reports <b>${VLLM_PAPER.speedLow}–${VLLM_PAPER.speedHigh}×</b> the throughput of FasterTransformer and of its authors' own version of Orca, since Orca's code was not public.</p>`,
      `<p>These come from different papers and setups, so they don't stack, and the toy's ${st.steps} → ${co.steps} steps counts lanes only. Today the idea is standard: Hugging Face's TGI lists "${QUOTES.tgi}" among its features.</p>`,
    ],
    callout: { kind: 'insight', text: `Orca's abstract, on the old way: "${QUOTES.orcaWait}".` },
    changes: [['+', `Orca: ${ORCA.speedup}× vs FasterTransformer; vLLM: ${VLLM_PAPER.speedLow}–${VLLM_PAPER.speedHigh}× (separate papers)`]],
    metrics: real,
    scene: orcaCard,
  },
  {
    short: 'Recap', chapter: 'recap',
    title: 'Recap',
    body: [
      `<ul class="takeaways">
        <li>Static batches wait for their longest answer and pad every prompt: in the toy, ${st.steps} steps at ${pct(st.busyPct)} busy.</li>
        <li>Choosing the batch every step refills lanes at once: ${co.steps} steps, ${pct(co.busyPct)} busy. The gain comes from uneven lengths and is capped by the number of lanes.</li>
        <li>Ragged batching puts all of a step's tokens in one row; cumulative lengths tell attention which tokens belong to which request. No padding. Together, the two make continuous batching.</li>
        <li>Each step has a token budget (answers first, then prompts cut to fit), a request cap and the KV pool. On the H100: ${fmtInt(s.d.server)} tokens, ${fmtInt(s.d.seqs)} requests, ${fmtInt(s.p.pool)} blocks.</li>
      </ul>`,
    ],
    callout: { kind: 'next', text: `Next: 5.12 Long prompts without stalls, how cutting prompts into pieces keeps everyone else talking.` },
    changes: [],
    metrics: real,
    scene: () => gantt(co, { mode: 'continuous', hero: 'refill a lane the moment it frees' }),
  },
];

// ---------- extras: calculator, code, quiz, sources -------------------------

function tryIt(el) {
  const gpu = GPUS['h100-sxm'], m = MODELS['qwen3-8b'];
  const perTok = bytesPerToken(m, KV_DTYPES.bf16.bytes), pool = poolBlocks(kvBudget(gpu.bytes, m.weightBytes), perTok, s.B);
  const budgets = [VLLM.itlExample, s.d.server, s.d.offline];
  el.innerHTML = `
    <h2>Try it: one step on the H100</h2>
    <p class="lead">${m.name} on one ${gpu.name}, vLLM ${VLLM.version}'s order: running requests first, then the new prompt, cut to fit the budget.</p>
    <div class="calc">
      <div>
        <label for="b-run">Running chats: <span class="val" id="b-run-v"></span></label>
        <input type="range" id="b-run" min="0" max="${s.d.seqs}" step="1" value="${s.chats}" />
        <label for="b-len">Tokens each chat holds: <span class="val" id="b-len-v"></span></label>
        <input type="range" id="b-len" min="${s.B}" max="${m.maxContext}" step="${s.B}" value="${s.chatTokens}" />
        <label for="b-new">New prompt: <span class="val" id="b-new-v"></span></label>
        <input type="range" id="b-new" min="1" max="${m.maxContext}" step="1" value="${s.newcomer}" />
        <label for="b-budget">Token budget per step</label>
        <select id="b-budget">${budgets.map((b) => `<option value="${b}" ${b === s.d.server ? 'selected' : ''}>${fmtInt(b)}</option>`).join('')}</select>
        <div class="out" id="b-out" aria-live="polite"></div>
        <div class="note" id="b-note" aria-live="polite"></div>
      </div>
      <div><svg viewBox="0 0 900 560" id="b-svg" class="stage" role="img" aria-label="Token budget and KV blocks for one step"></svg></div>
    </div>`;
  const $ = (id) => el.querySelector('#' + id);
  const update = () => {
    const R = +$('b-run').value, L = +$('b-len').value, P = +$('b-new').value, budget = +$('b-budget').value;
    $('b-run-v').textContent = fmtInt(R); $('b-len-v').textContent = fmtTokens(L); $('b-new-v').textContent = fmtTokens(P);
    const r = stepTokens(budget, R, P);
    const used = R * blocksFor(L + 1, s.B), need = blocksFor(P, s.B), free = pool - used;
    const runs = used <= pool, admits = runs && need <= free && R + 1 <= s.d.seqs;
    const freeShown = Math.max(free, 0), more = r.steps - 1, plural = more > 1 ? 's' : '', held = used + (admits ? need : 0);
    $('b-out').innerHTML = [
      ['Decode tokens', runs ? fmtInt(r.dec) : '—'], ['Prompt tokens now', admits ? fmtInt(r.now) : 'none'],
      ['Steps to read the prompt', !admits ? 'waits' : isFinite(r.steps) ? fmtInt(r.steps) : 'no room'],
      ['KV blocks with the prompt read', runs ? `${fmtInt(held)} of ${fmtInt(pool)}` : '—'],
    ].map(([k, v]) => `<div class="metric set"><div class="k">${k}</div><div class="v">${v}</div></div>`).join('');
    const note = $('b-note');
    if (!runs) { note.className = 'note bad'; note.textContent = `These chats need ${fmtInt(used)} blocks; the pool holds ${fmtInt(pool)} (lesson 5.8). They can't all be running.`; }
    else if (R + 1 > s.d.seqs) { note.className = 'note bad'; note.textContent = `All ${fmtInt(s.d.seqs)} request seats are taken: the new prompt waits.`; }
    else if (need > free) { note.className = 'note bad'; note.textContent = `The prompt's K and V need ${fmtInt(need)} blocks; ${fmtInt(freeShown)} are free. vLLM ${VLLM.version} checks the whole prompt fits before admitting it, so it waits for chats to finish.`; }
    else if (r.left <= 0) { note.className = 'note bad'; note.textContent = `The running chats use the whole budget; the prompt waits for a step with room.`; }
    else { note.className = 'note'; note.textContent = r.steps > 1 ? `The prompt doesn't fit in one step: ${fmtInt(r.now)} tokens now, the rest over ${fmtInt(more)} more step${plural} (lesson 5.12).` : `The whole prompt is read this step, next to ${fmtInt(r.dec)} decode tokens.`; }
    paint($('b-svg'), () => {
      const W = 420, Lb = 250, lx = 150, H = 130;
      let inner = t2(14, 26, 'This step', { size: 14, weight: 700 });
      [['budget', r.dec, admits ? r.now : 0, budget], ['KV blocks', used, admits ? need : 0, pool]].forEach(([lab, a, b, cap], i) => {
        const y = 46 + i * 40, wa = Math.min(Lb, (Lb * a) / cap), wb = Math.min(Lb - wa, (Lb * b) / cap);
        inner += t2(14, y + 14, lab, { size: 14 }) + `<rect class="track" x="${lx}" y="${y}" width="${Lb}" height="18" rx="4"/>`;
        inner += `<rect class="bar" x="${lx}" y="${y}" width="${Math.max(1, wa).toFixed(1)}" height="18" rx="4" fill="var(--c-kv)"/>`;
        if (wb > 0) inner += `<rect class="bar" x="${(lx + wa).toFixed(1)}" y="${y}" width="${Math.max(1, wb).toFixed(1)}" height="18" rx="3" fill="var(--c-wait)"/>`;
      });
      const k = labelScaleNow();
      return card(450 - (W * k) / 2, 280 - (H * k) / 2, W, H, inner) + pill(450, 280 - (H * k) / 2 - 36, admits ? 'the new prompt runs' : 'the new prompt waits', { hero: true });
    });
  };
  el.addEventListener('input', update);
  let timer;
  window.addEventListener('resize', () => { clearTimeout(timer); timer = setTimeout(update, 200); });
  update();
}

export const lesson = {
  id: 'batching',
  number: '5.11',
  track: 'Track 5: Inference engineering',
  section: 'C. Batching and scheduling',
  title: 'Continuous batching with a token budget',
  summary: 'How a server swaps requests in and out at every step, with no padding, under one budget of tokens.',
  minutes: 12, // reading time: my estimate, the one number not computed
  level: 'Intermediate',
  nextLesson: '5.12 Long prompts without stalls',
  nextHref: '#/5.12/1',
  metrics: [
    { key: 'steps', label: 'Toy steps' },
    { key: 'busy', label: 'Lanes busy' },
    { key: 'wait', label: `${E} starts` },
    { key: 'budget', label: 'Token budget' },
  ],
  legend: [
    ...ids.map((id) => ({ label: `request ${id}`, color: REQ[id] })),
    { label: 'used / held', color: 'var(--c-kv)' },
  ],
  goals: [
    { text: 'Why a static batch wastes lanes and pads prompts', step: 1 },
    { text: 'How choosing the batch every step fixes it', step: 3 },
    { text: 'How one flat row removes padding', step: 5 },
    { text: 'How a token budget, a request cap and memory limit each step', step: 6 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    tryit: tryIt,
    code: (el) => codeCell(el, new URL('./kv_batching.py', import.meta.url), 'Static and continuous batching on the toy, one budgeted step, then the H100 numbers. Change the answer lengths and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/batching/math.js'),
  },
};
