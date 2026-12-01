// Lesson 5.12: Long prompts without stalls. Every number comes from ./math.js (and 5.7-5.11 through it);
// no number is typed here (tests/check-chunking.mjs fails if one is).
import {
  story, quiz, SCENE, SARATHI, VLLM, QUOTES, REREAD, H100_BF16, P99, FP32, OLD_ENGINE, MODELS, GPUS, KV_DTYPES, SOURCES, CHECKED,
  readPrompt, logitsBytes, blocksFor, poolBlocks, bytesPerToken, kvBudget, fmtInt, fmtGB, fmtTokens,
} from './math.js';
import { pill, pillStep, labelScaleNow } from '../../js/iso.js';
import { WORK, DEEPER } from './math.js';
import { workBox, deeperBox } from '../../js/extras.js';
import { paint } from '../../js/player.js';
import { codeCell, quizBox, sourcesBox } from '../../js/extras.js';
import { t2, card } from '../paged-attention/lesson.js';

const s = story();
const q = s.m, W = s.whole, Sm = s.small, Bg = s.big;
const T = (n) => fmtTokens(n);
const ms = (x) => `${(x * 1e3).toFixed(1)} ms`;
const metric = (v, tone, sub) => ({ v, tone, sub });
const MB = (b) => `${(b / 1e6).toFixed(1)} MB`;
const [budgetSmall, budgetBig] = SCENE.budgets;
const POLICY = {
  whole: { label: 'whole prompt', run: W },
  small: { label: `budget ${fmtInt(budgetSmall)}`, run: Sm },
  big: { label: `budget ${fmtInt(budgetBig)}`, run: Bg },
};
const PRE = 3, POST = 2; // plain decode steps drawn before and after the prompt arrives

// ---------- scenes ----------------------------------------------------------

// Token ticks for the running chats over time, while the new prompt is read (floors at peak speed).
function timeline(keys, { hero }) {
  const lx = 128, Wd = 430, span = (PRE + POST) * W.decodeS + Math.max(...keys.map((k) => POLICY[k].run.firstTokenS));
  const px = (Wd - lx - 16) / span, rowH = 48, H = 52 + keys.length * rowH + 24;
  let inner = t2(14, 26, `${s.R} chats decoding; a ${fmtInt(s.P)}-token prompt arrives`, { size: 14, weight: 700 });
  keys.forEach((k, i) => {
    const run = POLICY[k].run, y = 62 + i * rowH;
    inner += t2(14, y + 6, POLICY[k].label, { size: 14 });
    inner += `<line class="leader" x1="${lx}" y1="${y}" x2="${Wd - 12}" y2="${y}"/>`;
    let t = 0;
    const tick = (at, cls) => `<line x1="${(lx + at * px).toFixed(1)}" y1="${y - 9}" x2="${(lx + at * px).toFixed(1)}" y2="${y + 9}" stroke="var(--c-kv)" stroke-width="2.5"/>`;
    for (let j = 0; j < PRE; j++) { t += W.decodeS; inner += tick(t); }
    const start = t;
    run.steps.forEach((st) => { t += st.s; inner += tick(t); });
    inner += `<rect x="${(lx + start * px).toFixed(1)}" y="${y - 6}" width="${((t - start) * px).toFixed(1)}" height="12" rx="3" fill="var(--c-wait)" opacity="0.45"/>`;
    inner += `<circle cx="${(lx + t * px).toFixed(1)}" cy="${y - 16}" r="5" fill="var(--c-a)" stroke="var(--line)"/>`;
    for (let j = 0; j < POST && lx + (t + W.decodeS) * px < Wd - 12; j++) { t += W.decodeS; inner += tick(t); }
    inner += t2(lx, y + 28, `longest gap ${ms(run.longestGapS)}`, { size: 14, cls: 'muted' });
  });
  inner += t2(14, H - 10, 'tick: chats get tokens; dot: first token', { size: 14, cls: 'muted' });
  const k = labelScaleNow();
  let out = card(450 - (Wd * k) / 2, 285 - (H * k) / 2, Wd, H, inner);
  out += pill(450, 285 - (H * k) / 2 - 36, hero, { hero: true });
  return out;
}

// Decode-only step vs a step with a prompt piece: the time each needs to read memory and to compute.
function mixBars() {
  const Wd = 420, lx = 150, L = 180, mx = Math.max(Sm.steps[0].s, W.decodeS);
  const dec = { memoryS: W.decodeS, computeS: s.decodeComputeS };
  const mix = Sm.steps[0];
  const rows = [[`decode only (${s.R} tokens)`, dec], [`+ ${fmtInt(Sm.room)} prompt tokens`, mix]];
  const H = 60 + rows.length * 70;
  let inner = t2(14, 26, 'Floors for one step', { size: 14, weight: 700 });
  rows.forEach(([lab, r], i) => {
    const y = 52 + i * 70;
    inner += t2(14, y + 4, lab, { size: 14, weight: 700 });
    [['reading memory', r.memoryS, 'var(--c-kv)'], ['math', r.computeS, 'var(--c-wait)']].forEach(([what, v, col], j) => {
      const yy = y + 14 + j * 22;
      inner += t2(14, yy + 12, what, { size: 14, cls: 'muted' });
      inner += `<rect class="bar" x="${lx}" y="${yy}" width="${Math.max(2, (L * v) / mx).toFixed(1)}" height="14" rx="3" fill="${col}"/>` + t2(lx + 8 + (L * v) / mx, yy + 12, ms(v), { size: 14 });
    });
  });
  const k = labelScaleNow();
  let out = card(450 - (Wd * k) / 2, 280 - (H * k) / 2, Wd, H, inner);
  out += pill(450, 280 - (H * k) / 2 - 36, 'the prompt fills idle math', { hero: true });
  return out;
}

// Each piece's attention reads the K and V of every earlier piece again.
function rereadGrid() {
  const n = REREAD.chunks, c = 26, lx = 134, Wd = 400, H = 52 + n * (c + 5) + 26;
  let inner = t2(14, 26, `A prompt in ${n} pieces`, { size: 14, weight: 700 });
  for (let i = 0; i < n; i++) {
    const y = 40 + i * (c + 5);
    inner += t2(14, y + 18, `piece ${i + 1} reads`, { size: 14 });
    for (let j = 0; j <= i; j++) {
      const x = lx + j * (c + 5), again = j < i;
      inner += `<rect class="${again ? 'bar' : 'cell'}" x="${x}" y="${y}" width="${c}" height="${c}" rx="4"${again ? ' fill="var(--c-wait)"' : ''}/>` + t2(x + c / 2, y + 18, String(j + 1), { size: 14, weight: 700, anchor: 'middle', cls: 'num' });
    }
  }
  const extra = s.toyReread.reduce((a, x) => a + x, 0), nonzero = s.toyReread.filter((x) => x > 0);
  inner += t2(14, H - 12, `${extra} extra reads: ${nonzero.join(' + ')}`, { size: 14 });
  const k = labelScaleNow();
  let out = card(450 - (Wd * k) / 2, 280 - (H * k) / 2, Wd, H, inner);
  out += pill(450, 280 - (H * k) / 2 - 36, `${Sm.n} real pieces: ${fmtGB(Sm.rereadBytes)} read again`, { hero: true });
  return out;
}

// The three ways to read the prompt, side by side.
function budgetsCard() {
  const Wd = 420, rowH = 30, keys = ['whole', 'big', 'small'], cols = [14, 140, 200, 310], H = 64 + keys.length * rowH + 8;
  let inner = t2(14, 26, `Floors for the ${fmtInt(s.P)}-token prompt`, { size: 14, weight: 700 });
  ['read as', 'steps', 'longest gap', 'first token'].forEach((h, j) => { inner += t2(cols[j], 52, h, { size: 14, cls: 'muted' }); });
  keys.forEach((key, i) => {
    const r = POLICY[key].run, y = 80 + i * rowH;
    [POLICY[key].label, String(r.n), ms(r.longestGapS), ms(r.firstTokenS)].forEach((v, j) => { inner += t2(cols[j], y, v, { size: 14, weight: j === 2 ? 700 : 400 }); });
  });
  const k = labelScaleNow();
  let out = card(450 - (Wd * k) / 2, 280 - (H * k) / 2, Wd, H, inner);
  out += pill(450, 280 - (H * k) / 2 - 36, 'smaller pieces: shorter gaps', { hero: true });
  out += pill(450, 280 + (H * k) / 2 + 30, `plain decode step: ${ms(W.decodeS)}`, {});
  return out;
}

// Logits: one row per position, one column per vocabulary word.
function logitsCard({ only }) {
  const Wd = 420, H = 200, hBig = 120, hSmall = Math.max(4, (hBig * s.rows) / budgetBig);
  let inner = t2(14, 26, `Logits: ${fmtInt(s.vocab)} scores per row, FP32`, { size: 14, weight: 700 });
  inner += `<rect class="bar" x="30" y="${50}" width="120" height="${hBig}" rx="4" fill="var(--c-wait)" opacity="${only ? 0.25 : 0.9}"/>`;
  inner += t2(90, 50 + hBig + 22, `${fmtInt(budgetBig)} rows`, { size: 14, anchor: 'middle' }) + t2(90, 50 + hBig / 2 + 5, fmtGB(s.logitsAll), { size: 14, weight: 700, anchor: 'middle' });
  inner += `<rect class="bar" x="240" y="${50 + hBig - hSmall}" width="120" height="${hSmall.toFixed(1)}" rx="2" fill="var(--c-kv)" opacity="${only ? 0.95 : 0.3}"/>`;
  inner += t2(300, 50 + hBig + 22, `${s.rows} rows`, { size: 14, anchor: 'middle' }) + t2(300, 50 + hBig - hSmall - 10, MB(s.logitsRows), { size: 14, weight: 700, anchor: 'middle' });
  const k = labelScaleNow();
  let out = card(450 - (Wd * k) / 2, 280 - (H * k) / 2, Wd, H, inner);
  out += pill(450, 280 - (H * k) / 2 - 36, only ? `only rows that sample: ${MB(s.logitsRows)}` : `every row: ${fmtGB(s.logitsAll)}`, { hero: true });
  return out;
}

function sarathiCard() {
  const Wd = 420, t4 = SARATHI.table4, H = 200;
  let inner = t2(14, 26, `Sarathi-Serve, measured (OSDI ${SARATHI.year})`, { size: 14, weight: 700 });
  SARATHI.capacity.forEach(([model, gpus, x], i) => { inner += t2(14, 56 + i * 24, `${model}, ${gpus}: ${x}× capacity`, { size: 14 }); });
  inner += t2(14, 120, `${t4.model}, budget ${fmtInt(t4.budget)}, long prompts:`, { size: 14, weight: 700 });
  inner += t2(14, 144, `p${P99} gap between tokens ${t4.tbtWhole} → ${t4.tbtChunked} s`, { size: 14 });
  inner += t2(14, 168, `median first token ${t4.ttftWhole} → ${t4.ttftChunked} s`, { size: 14 });
  const k = labelScaleNow();
  let out = card(450 - (Wd * k) / 2, 280 - (H * k) / 2, Wd, H, inner);
  out += pill(450, 280 - (H * k) / 2 - 36, `gaps ${t4.tbtWhole} s → ${t4.tbtChunked} s`, { hero: true });
  out += pill(450, 280 + (H * k) / 2 + 30, 'compared with vLLM at the time', {});
  return out;
}

// ---------- steps -----------------------------------------------------------

const stalled = { gap: metric(ms(W.longestGapS), 'bad', 'whole prompt'), ttft: metric(ms(W.firstTokenS), '', 'new first token'), steps: metric(`${W.n}`, '', 'step for the prompt') };
const chunked = { gap: metric(ms(Sm.longestGapS), 'good', `was ${ms(W.longestGapS)}`), ttft: metric(ms(Sm.firstTokenS), 'bad', `was ${ms(W.firstTokenS)}`), steps: metric(`${Sm.n}`, '', `pieces of ${fmtInt(Sm.room)}`) };
const withLogits = { ...chunked, logits: metric(MB(s.logitsRows), 'good', `not ${fmtGB(s.logitsAll)}`) };

const steps = [
  {
    short: 'The stall', chapter: 'problem',
    title: 'One long prompt freezes everyone',
    body: [
      `<p>${s.R} chats are mid-answer on ${q.name}, each holding ${T(s.L)}. A user pastes a ${fmtInt(s.P)}-token document. Before its first answer token, the model must read the whole prompt: its <b>prefill</b>.</p>`,
      `<p>No step can beat its <b>floor</b>: its math at the H100's peak speed (about ${s.fwd} × tokens × ${(s.layerParams / 1e9).toFixed(2)} billion operations, one pass over the layers' weights, at ${s.tflops} trillion per second) or its memory reads at ${s.gpu.bandwidthTBs} TB/s, whichever takes longer. Attention's own math is left out, so real steps are slower.</p>`,
      `<p>Read in one step, the prefill-first way of Orca and the vLLM of that time (lesson 5.11; Orca mixed the decodes into that step, vLLM ran it on its own), the step does at least ${fmtInt(s.P)} tokens of work: with the decodes, a floor of <b>${ms(W.longestGapS)}</b>. A plain decode step's floor is ${ms(W.decodeS)}. No chat gets a token until the step ends, so its wait grows ${s.stallRatio.toFixed(0)}×: a <b>stall</b>.</p>`,
    ],
    callout: { kind: 'warn', text: `Sarathi-Serve, which named these stalls: "${QUOTES.stalls}". In vLLM it measured stalls that "last over several seconds".` },
    changes: [['+', `a ${fmtInt(s.P)}-token prompt arrives`], ['~', `gap: ${ms(W.decodeS)} → ${ms(W.longestGapS)}`]],
    metrics: stalled,
    scene: () => timeline(['whole'], { hero: `a ${ms(W.longestGapS)} stall` }),
  },
  {
    short: 'Pieces', chapter: 'technique',
    title: 'Cut the prompt into pieces',
    body: [
      `<p>Lesson 5.11's budget already does it: answers first, one token each, then the next piece of the prompt, as much as the budget leaves. This is <b>chunked prefill</b> (the pieces are often called chunks).</p>`,
      `<p>With a budget of ${fmtInt(budgetSmall)}, the ${s.R} answers take ${s.R} tokens and the prompt gets ${fmtInt(Sm.room)} per step: <b>${Sm.n} steps</b>, the last one ${fmtInt(Sm.steps[Sm.n - 1].chunk)} tokens. Each step's floor is at most ${ms(Sm.longestGapS)}, and after every step, each chat gets its next token.</p>`,
      `<p>So the longest gap a chat sees drops from ${ms(W.longestGapS)} to <b>${ms(Sm.longestGapS)}</b>.</p>`,
    ],
    callout: { kind: 'insight', text: `Sarathi-Serve: "${QUOTES.stallFree}"` },
    changes: [['+', `${Sm.n} pieces of up to ${fmtInt(Sm.room)} tokens`], ['~', `longest gap: ${ms(Sm.longestGapS)}`]],
    metrics: chunked,
    scene: () => timeline(['whole', 'small'], { hero: `gaps of ${ms(Sm.longestGapS)}, not ${ms(W.longestGapS)}` }),
  },
  {
    short: 'Why cheap', chapter: 'insight',
    title: 'Why mixing costs so little',
    body: [
      `<p>Every step reads all the weights once, however many tokens it carries. A decode step reads ${fmtGB(q.weightBytes)} of weights and ${fmtGB(s.R * s.L * s.perTok)} of K and V for only ${s.R} tokens of work: reading takes at least ${ms(W.decodeS)}, the math at least ${ms(s.decodeComputeS)}. The GPU's math units mostly wait (lesson 5.3 goes deeper).</p>`,
      `<p>Adding ${fmtInt(Sm.room)} prompt tokens fills that idle math. The step's floor grows to ${ms(Sm.steps[0].s)}, set by the math now, and the chats still get their tokens.</p>`,
      `<p>That is why the pieces ride in the same step as the decodes instead of taking turns with them.</p>`,
    ],
    callout: { kind: 'insight', text: `Sarathi-Serve: decode batches have spare math; "${QUOTES.slack}"` },
    changes: [['~', `decode step: ${ms(W.decodeS)} reading, ${ms(s.decodeComputeS)} math`]],
    metrics: chunked,
    scene: mixBars,
  },
  {
    short: 'First token', chapter: 'tradeoff',
    title: 'The new user waits a little longer',
    body: [
      `<p>The first answer token comes from the prompt's last position, which is in the last piece. Earlier pieces only fill the KV cache, so the new user's first token comes after all ${Sm.n} steps: a floor of <b>${ms(Sm.firstTokenS)}</b>, against ${ms(W.firstTokenS)} for the whole prompt in one step.</p>`,
      `<p>In these floors the difference is small, because the same math is done either way. Real pieces cost more: every step has fixed costs, such as reading the weights and starting the GPU's work.</p>`,
      `<p>Sarathi-Serve measured both sides on ${SARATHI.table4.model} (${SARATHI.table4.gpus}, budget ${fmtInt(SARATHI.table4.budget)}, ${SARATHI.table4.requests} requests with long prompts). Mixing whole prompts into decode steps gave a p${P99} gap between tokens of ${SARATHI.table4.tbtWhole} seconds; its pieces brought it to ${SARATHI.table4.tbtChunked}, while the median time to first token rose from ${SARATHI.table4.ttftWhole} to ${SARATHI.table4.ttftChunked} seconds (under load, so queueing is included).</p>`,
    ],
    callout: { kind: 'tip', text: `p${P99} means ${P99}% of the gaps were shorter than this (lesson 5.4).` },
    changes: [['~', `first token: ${ms(W.firstTokenS)} → ${ms(Sm.firstTokenS)}`]],
    metrics: chunked,
    scene: () => timeline(['whole', 'small'], { hero: `first token: ${ms(Sm.firstTokenS)}` }),
  },
  {
    short: 'Re-reads', chapter: 'tradeoff',
    title: 'Each piece re-reads the earlier ones',
    body: [
      `<p>Each piece's tokens attend to the whole prompt so far, so its attention reads the K and V of every earlier piece again. With ${REREAD.chunks} pieces, the first is read again ${s.toyReread[0]} times, the second ${s.toyReread[1]} times, and so on.</p>`,
      `<p>Our ${Sm.n} pieces read <b>${fmtGB(Sm.rereadBytes)}</b> of K and V again in total. At this budget each step is limited by its math, and the GPU reads these bytes while that math runs, so the floors above don't grow.</p>`,
      `<p>Sarathi-Serve found the same: prompt attention stays limited by math even in small pieces.</p>`,
    ],
    callout: { kind: 'insight', text: `Sarathi-Serve: "${QUOTES.reread}"` },
    changes: [['+', `${fmtGB(Sm.rereadBytes)} of K and V read again`]],
    metrics: chunked,
    scene: rereadGrid,
  },
  {
    short: 'Piece size', chapter: 'technique',
    title: 'Choosing the piece size',
    body: [
      `<p>The budget sets the piece size. Larger pieces mean fewer steps but longer gaps: with ${fmtInt(budgetBig)}, the prompt takes ${Bg.n} steps of up to ${ms(Bg.longestGapS)}. Too small hurts as well: with ${fmtInt(SCENE.tiny)}, every step still reads the weights and all ${s.R} chats' K and V, so the prompt's ${s.tiny.n} steps take at least <b>${ms(s.tiny.firstTokenS)}</b> before its first token.</p>`,
      `<p>Sarathi-Serve measured the extra time from cutting a prompt, for the prompt's own reading only, on ${SARATHI.table4.model}: up to about ${SARATHI.overhead.maxPct}% with pieces of ${SARATHI.overhead.chunk}, almost nothing at ${fmtInt(SARATHI.overhead.negligibleAt)}. Our ${fmtInt(SCENE.tiny)} floor is worse because each of our steps also reads the ${s.R} chats' K and V. Sizes matter too: GPUs multiply matrices in fixed-size tiles, so a piece just over a whole number of tiles needs one more, mostly empty tile of work. Pieces of ${SARATHI.tile.bad} tokens could be ${SARATHI.tile.slowerPct}% slower than ${SARATHI.tile.good}.</p>`,
      `<p>Their advice: measure once, then pick the largest budget whose steps still meet your target gap between tokens.</p>`,
    ],
    callout: { kind: 'tip', text: `Sarathi-Serve: "${QUOTES.tiles}".` },
    changes: [['+', `budget ${fmtInt(SCENE.tiny)}: first token after at least ${ms(s.tiny.firstTokenS)}`]],
    metrics: chunked,
    scene: budgetsCard,
  },
  {
    short: 'Logits', chapter: 'problem',
    title: 'The logits tensor',
    body: [
      `<p>After the last layer, each position becomes <b>logits</b>: the model's raw score for every token it knows, which the sampler turns into the next token (lesson 5.5). The list of tokens it knows is its <b>vocabulary</b>: ${fmtInt(s.vocab)} for ${q.name}.</p>`,
      `<p>Hugging Face samples in FP32, ${FP32}-byte numbers (twice BF16's size; vLLM keeps the model's own type), so one position's logits take ${fmtInt(s.logitsFp32Row)} bytes. A long prompt brings thousands of positions into a step: for every position of an ${fmtInt(budgetBig)}-token step, that would be <b>${fmtGB(s.logitsAll)}</b>, memory the KV cache needs.</p>`,
      `<p>And almost all of those rows would be wasted: only a position whose next token is actually needed is worth scoring.</p>`,
    ],
    callout: { kind: 'warn', text: `Hugging Face's docs: the logits are cast to FP32 for sampling, "which doubles the footprint".` },
    changes: [['+', `logits: ${fmtInt(s.logitsFp32Row)} bytes per position`]],
    metrics: chunked,
    scene: () => logitsCard({ only: false }),
  },
  {
    short: 'One per request', chapter: 'solution',
    title: 'One row per request',
    body: [
      `<p>So engines score only each request's last position in the step: one row per request, whatever the budget. In our steps that is ${s.R} answers + the prompt = <b>${s.rows} rows</b>, ${MB(s.logitsRows)} instead of ${fmtGB(s.logitsAll)}.</p>`,
      `<p>vLLM ${VLLM.version} picks those rows out before the final multiplication by the vocabulary (<code>logits_indices</code> in its code). While the prompt is still being read, its row can't give an answer token yet; only the row from its last piece does.</p>`,
      `<p>Each request adds a row, and each row grows with the vocabulary, which is why Hugging Face caps the requests per step.</p>`,
    ],
    callout: { kind: 'insight', text: `Hugging Face's docs: "${QUOTES.oneRow}". And: "${QUOTES.logitsCap}"` },
    changes: [['~', `logits: ${MB(s.logitsRows)} for ${s.rows} rows`]],
    metrics: withLogits,
    scene: () => logitsCard({ only: true }),
  },
  {
    short: 'Today', chapter: 'case',
    title: 'Case: Sarathi-Serve, and engines today',
    body: [
      `<p>Sarathi-Serve (OSDI ${SARATHI.year}) built a scheduler around these pieces. Under latency targets it served up to ${SARATHI.capacity[0][2]}× more load than vLLM with ${SARATHI.capacity[0][0]} on ${SARATHI.capacity[0][1]}, and up to ${SARATHI.capacity[1][2]}× with ${SARATHI.capacity[1][0]} on ${SARATHI.capacity[1][1]}.</p>`,
      `<p>vLLM now works this way by default: chunked prefill is on, and answers go first (lesson 5.11). Its docs on setting the budget (<code>max_num_batched_tokens</code>) as large as the longest prompt (<code>max_model_len</code>), where ${OLD_ENGINE} is vLLM's old engine: "${QUOTES.v0}" Hugging Face's TGI also cuts prompts: "${QUOTES.tgiChunk}"</p>`,
      `<p>One more knob: <code>long_prefill_token_threshold</code> marks prompts above a length as long, so vLLM can cap how much of a step they take (off by default).</p>`,
    ],
    callout: { kind: 'insight', text: `vLLM's config: "${QUOTES.longThreshold}" And: "${QUOTES.capNote}"` },
    changes: [['+', `Sarathi-Serve: up to ${SARATHI.capacity[1][2]}× capacity (${SARATHI.capacity[1][0]}, vs vLLM)`]],
    metrics: withLogits,
    scene: sarathiCard,
  },
  {
    short: 'Recap', chapter: 'recap',
    title: 'Recap',
    body: [
      `<ul class="takeaways">
        <li>A long prompt read in one step stalls every running answer: a floor of ${ms(W.longestGapS)} instead of ${ms(W.decodeS)}.</li>
        <li>Chunked prefill reads it in pieces that ride along with the decodes; the longest gap falls to ${ms(Sm.longestGapS)} with a budget of ${fmtInt(budgetSmall)}.</li>
        <li>The price: the new user's first token comes after the last piece, every piece re-reads the earlier ones' K and V, and pieces that are too small waste steps.</li>
        <li>Logits are computed once per request per step: ${MB(s.logitsRows)} for ${s.rows} rows, not ${fmtGB(s.logitsAll)}.</li>
      </ul>`,
    ],
    callout: { kind: 'next', text: `Next: 5.13 When memory runs out, whom the server pauses, and why.` },
    changes: [],
    metrics: withLogits,
    scene: () => timeline(['whole', 'big', 'small'], { hero: 'pieces keep everyone talking' }),
  },
];

// ---------- extras: calculator, code, quiz, sources -------------------------

function tryIt(el) {
  const m = MODELS['qwen3-8b'], gpu = GPUS['h100-sxm'];
  const perTok = bytesPerToken(m, KV_DTYPES.bf16.bytes), pool = poolBlocks(kvBudget(gpu.bytes, m.weightBytes), perTok, s.B);
  const budgets = [VLLM.itlExample / 4, VLLM.itlExample / 2, VLLM.itlExample, VLLM.big.server, VLLM.big.offline];
  el.innerHTML = `
    <h2>Try it: read a long prompt</h2>
    <p class="lead">${m.name} on one ${gpu.name}. Floors at peak speed: real steps are slower.</p>
    <div class="calc">
      <div>
        <label for="c-run">Chats decoding: <span class="val" id="c-run-v"></span></label>
        <input type="range" id="c-run" min="0" max="${VLLM.big.seqs / 4}" step="1" value="${s.R}" />
        <label for="c-len">Tokens each chat holds: <span class="val" id="c-len-v"></span></label>
        <input type="range" id="c-len" min="${s.B}" max="${m.maxContext}" step="${s.B}" value="${s.L}" />
        <label for="c-new">New prompt: <span class="val" id="c-new-v"></span></label>
        <input type="range" id="c-new" min="${s.B}" max="${m.maxContext}" step="${s.B}" value="${s.P}" />
        <label for="c-budget">Token budget</label>
        <select id="c-budget"><option value="whole">whole prompt in one step</option>${budgets.map((b) => `<option value="${b}" ${b === budgetSmall ? 'selected' : ''}>${fmtInt(b)}</option>`).join('')}</select>
        <div class="out" id="c-out" aria-live="polite"></div>
        <div class="note" id="c-note" aria-live="polite"></div>
      </div>
      <div><svg viewBox="0 0 900 560" id="c-svg" class="stage" role="img" aria-label="Gaps between tokens while a prompt is read"></svg></div>
    </div>`;
  const $ = (id) => el.querySelector('#' + id);
  const update = () => {
    const R = +$('c-run').value, L = +$('c-len').value, P = +$('c-new').value, bv = $('c-budget').value;
    const budget = bv === 'whole' ? null : +bv;
    $('c-run-v').textContent = fmtInt(R); $('c-len-v').textContent = fmtTokens(L); $('c-new-v').textContent = fmtTokens(P);
    const blocks = R * blocksFor(L, s.B) + blocksFor(P, s.B), note = $('c-note');
    if (budget != null && budget <= R) {
      $('c-out').innerHTML = ''; note.className = 'note bad'; note.textContent = `The budget (${fmtInt(budget)}) has no room left after ${fmtInt(R)} decode tokens: the prompt waits.`;
      paint($('c-svg'), () => ''); return;
    }
    const r = readPrompt({ R, L, P, budget }, m, gpu), fits = blocks <= pool;
    $('c-out').innerHTML = !fits ? '' : [
      ['Steps to read the prompt', fmtInt(r.n)], ['Longest gap for the chats', ms(r.longestGapS)],
      ['Plain decode step', ms(r.decodeS)], ['New first token after', ms(r.firstTokenS)], ['K and V read again', fmtGB(r.rereadBytes)],
    ].map(([k, v]) => `<div class="metric set"><div class="k">${k}</div><div class="v">${v}</div></div>`).join('');
    if (!fits) { note.className = 'note bad'; note.textContent = `These chats and the prompt need ${fmtInt(blocks)} blocks; the pool holds ${fmtInt(pool)} (lesson 5.8). The prompt has to wait.`; paint($('c-svg'), () => ''); return; }
    else if (!R) { note.className = 'note'; note.textContent = `No chats are decoding, so nobody waits; the prompt's first token comes after at least ${ms(r.firstTokenS)}.`; }
    else { const w = readPrompt({ R, L, P, budget: null }, m, gpu); note.className = 'note'; note.textContent = `Gaps grow ${(r.longestGapS / r.decodeS).toFixed(1)}× while the prompt is read. The new first token comes after at least ${ms(r.firstTokenS)} (whole prompt: ${ms(w.firstTokenS)}).`; }
    paint($('c-svg'), () => {
      const Wd = 420, lx = 150, Lb = 240, H = 120, mx = Math.max(r.longestGapS, r.decodeS);
      let inner = t2(14, 26, 'Gap between a chat\'s tokens', { size: 14, weight: 700 });
      [['plain step', r.decodeS, 'var(--c-kv)'], ['while reading', r.longestGapS, 'var(--c-wait)']].forEach(([lab, v, col], i) => {
        const y = 44 + i * 34;
        inner += t2(14, y + 13, lab, { size: 14 }) + `<rect class="bar" x="${lx}" y="${y}" width="${Math.max(2, (Lb * v) / mx).toFixed(1)}" height="18" rx="4" fill="${col}"/>`;
      });
      const k = labelScaleNow();
      return card(450 - (Wd * k) / 2, 280 - (H * k) / 2, Wd, H, inner) + pill(450, 280 - (H * k) / 2 - 36, `longest gap ${ms(r.longestGapS)}`, { hero: true });
    });
  };
  el.addEventListener('input', update);
  let timer;
  window.addEventListener('resize', () => { clearTimeout(timer); timer = setTimeout(update, 200); });
  update();
}

export const lesson = {
  id: 'chunking',
  number: '5.12',
  track: 'Track 5: Inference engineering',
  section: 'C. Batching and scheduling',
  title: 'Long prompts without stalls',
  summary: 'How cutting a long prompt into pieces keeps every other answer flowing, what it costs, and why logits are computed for only a few rows.',
  minutes: 12, // reading time: my estimate, the one number not computed
  level: 'Intermediate',
  nextLesson: '5.13 When memory runs out',
  nextHref: '#/5.13/1',
  metrics: [
    { key: 'gap', label: 'Longest gap' },
    { key: 'ttft', label: 'New first token' },
    { key: 'steps', label: 'Prompt steps' },
    { key: 'logits', label: 'Logits memory' },
  ],
  legend: [
    { label: 'a chat gets a token', color: 'var(--c-kv)' },
    { label: 'reading the prompt', color: 'var(--c-wait)' },
    { label: 'the new first token', color: 'var(--c-a)' },
  ],
  goals: [
    { text: 'Why a long prompt stalls every running answer', step: 1 },
    { text: 'How chunked prefill keeps the gaps short, and why it is cheap', step: 2 },
    { text: 'What chunking costs: a later first token, re-reads, overhead', step: 4 },
    { text: 'Why logits are computed for only a few rows', step: 7 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    tryit: tryIt,
    code: (el) => codeCell(el, new URL('./kv_chunking.py', import.meta.url), 'Step floors for the whole prompt and for pieces, the re-reads, and the logits. Change the budget and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/chunking/math.js'),
  },
};
