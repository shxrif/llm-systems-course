// Lesson 5.20: One engine step. Every fact comes from ./math.js; no number is typed here
// (tests/check-step.mjs fails if one is).
import { story, quiz, tryStep, BUDGET, BLOCK, VERSION, M, G, VOCAB_SIZE, HIDDEN, Q_HEADS, GUMBEL_PAPER, TRY, say, SOURCES, CHECKED, fmtInt, fmtMs, fmtMB, f0, pct, STAGES } from './math.js';
import { pill, labelScaleNow } from '../../js/iso.js';
import { WORK, DEEPER } from './math.js';
import { workBox, deeperBox } from '../../js/extras.js';
import { paint } from '../../js/player.js';
import { codeCell, quizBox, sourcesBox } from '../../js/extras.js';
import { t2, card } from '../paged-attention/lesson.js';

const s = story(), p = s.plan, [a, b, c] = p.reqs;
const metric = (v, tone, sub) => ({ v, tone, sub });
const code = (k) => `<code>${say(k).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const list = (xs) => `[${xs.map(fmtInt).join(', ')}]`;

// ---------- cards ----------------------------------------------------------------

function place(W, H, inner, hero) {
  const k = labelScaleNow();
  return card(450 - (W * k) / 2, 280 - (H * k) / 2, W, H, inner) + pill(450, 280 - (H * k) / 2 - 36, hero, { hero: true });
}
// A stage card: a strip of the stages (the current one filled), a title, then lines of text.
function stageCard(stage, title, lines, hero) {
  const W = 420, H = 82 + lines.length * 26 + 8, dx = (W - 28) / STAGES.length, at = STAGES.indexOf(stage);
  let inner = '';
  STAGES.forEach((st, i) => { inner += `<rect x="${(14 + i * dx + 2).toFixed(1)}" y="14" width="${(dx - 4).toFixed(1)}" height="12" rx="3" class="bar" fill="${i === at ? 'var(--c-a)' : i < at ? 'var(--c-c)' : 'none'}"/>`; });
  inner += t2(14, 52, title, { size: 14, weight: 700 });
  lines.forEach((txt, i) => { inner += t2(14, 82 + i * 26, txt, { size: 14, cls: i ? 'muted' : '' }); });
  return place(W, H, inner, hero);
}
function tableCard(stage, title, cols, rows, hero) {
  const W = 420, H = 82 + (rows.length + 1) * 26 + 6, dx = (W - 28) / STAGES.length, at = STAGES.indexOf(stage);
  let inner = '';
  STAGES.forEach((st, i) => { inner += `<rect x="${(14 + i * dx + 2).toFixed(1)}" y="14" width="${(dx - 4).toFixed(1)}" height="12" rx="3" class="bar" fill="${i === at ? 'var(--c-a)' : i < at ? 'var(--c-c)' : 'none'}"/>`; });
  inner += t2(14, 52, title, { size: 14, weight: 700 });
  cols.forEach(([label, x, anchor]) => { inner += t2(x, 82, label, { size: 14, weight: 700, anchor, cls: 'muted' }); });
  rows.forEach((r, i) => r.forEach((v, j) => { inner += t2(cols[j][1], 108 + i * 26, v, { size: 14, anchor: cols[j][2], weight: j === 0 ? 700 : 400 }); }));
  return place(W, H, inner, hero);
}

// ---------- steps -----------------------------------------------------------------

// Chips: the stage we are in (or the whole step), where it runs, and how many rows are in play.
const where = (stage, at, rows) => ({
  stage: metric(STAGES.includes(stage) ? stage : stage || 'whole step', '', STAGES.includes(stage) ? `stage ${STAGES.indexOf(stage) + 1} of ${STAGES.length}` : stage ? 'one step and the next' : `all ${STAGES.length} stages`),
  at: metric(at, '', 'where it runs'),
  rows: metric(rows == null ? '—' : fmtInt(rows), '', 'rows in play (one per token)'),
});
const range = (r) => (r.query > 1 ? `${fmtInt(r.firstPos)}-${fmtInt(r.lastPos)}` : fmtInt(r.firstPos));

const steps = [
  {
    short: 'Batch chosen', chapter: 'problem', title: 'The batch is chosen. Then what?',
    body: [
      `<p>The scheduler (lesson 5.11) has picked this step's work on a server running ${M.name} on one ${G.name}: chat ${a.name} and chat ${b.name} each need ${a.query} new token, and a new prompt ${c.name} has ${fmtInt(c.query)} tokens to read. That is ${fmtInt(p.tokens)} tokens in one forward pass. Each token is one row of the batch, so the step has ${fmtInt(p.tokens)} rows.</p>`,
      `<p>Between "batch chosen" and "tokens out", the worker builds the inputs, runs the model, scores each request's last row, samples, and copies the new tokens back. This lesson follows vLLM ${VERSION}'s GPU model runner through one step, the one the GPU worker builds (${code('runner')}). It is the only GPU runner left in ${VERSION}; the release notes say: "${say('onlyRunner')}"</p>`,
      `<p>The step's floor is about <b>${fmtMs(p.floor.s)}</b>: the time to read the weights and the cache once at the GPU's peak bandwidth, with every weight counted as read (the floor of lessons 5.2 and 5.12), so about ${f0(p.stepsPerS)} steps per second by this counting. The forward-pass step shows why the true floor is a little lower. Everything the CPU does must fit around that.</p>`,
    ],
    callout: { kind: 'insight', text: `Every function and comment named here is quoted from the vLLM ${VERSION} files. Old tutorials describe vLLM's old engine; some of their names, such as a swapped queue, are not in this code.` },
    changes: [['+', `${p.reqs.length} requests, ${fmtInt(p.tokens)} tokens`]], metrics: where(null, 'CPU and GPU', p.tokens),
    scene: () => tableCard('', 'This step\'s batch', [['req', 14, 'start'], ['kind', 120, 'start'], ['new tokens', 300, 'end'], ['done so far', 406, 'end']],
      p.reqs.map((r) => [r.name, r.query > 1 ? 'prompt' : 'decode', fmtInt(r.query), fmtInt(r.computed)]), `${fmtInt(p.tokens)} tokens, one pass`),
  },
  {
    short: 'Two calls', chapter: 'concept', title: 'Two calls, not one',
    body: [
      `<p>A step is two calls to the worker. First execute_model: it runs the forward pass, keeps the result (${code('saveState')}) and returns None. The worker's base class says: "${say('contract')}"</p>`,
      `<p>In between, the engine core, on the CPU, works out the grammar mask for requests that must follow a format (${code('bitmask')}, lesson 5.29) and passes it to the second call: ${code('sampleCall')}. The same comment ties this design to that feature: "${say('contractWhy')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'A None from execute_model is not an error: it means the forward pass ran and nothing has been sampled yet.' },
    changes: [['+', 'execute_model, then sample_tokens']], metrics: where(null, 'CPU and GPU', p.tokens),
    scene: () => stageCard('', 'Two calls per step', ['execute_model: forward, returns None', 'then the engine core: grammar mask (CPU)', 'then sample_tokens: logits, sample, copy'], 'forward, then sample'),
  },
  {
    short: 'Update', chapter: 'technique', title: 'Bring the runner up to date (CPU, then GPU)',
    body: [
      `<p>The runner keeps its own copy of every request. The scheduler's output, a SchedulerOutput (${code('schedOut')}), says what changed, and execute_model applies it in Python on the CPU: ${code('update')}. finish_requests drops finished requests, and paused ones too (${code('finishUnion')}); free_states frees cached encoder outputs, for example from image inputs (the scheduler lists them in ${code('encoderField')}; none here); add_requests registers new requests; update_requests: "${say('updateDoc').replace('# ', '')}"</p>`,
      `<p>New requests arrive with all their data; known ones only with what changed: "${say('diff').replace('# ', '')}" Token ids are stored in UVA: pinned CPU memory that the GPU can read directly (${code('uva')}). The changes are queued, then a kernel (a small program that runs on the GPU) per buffer writes them in: token ids, lengths, counts, block tables (${code('writeDiffs')}). For the token ids, that buffer is the pinned CPU memory itself, which the GPU reaches directly.</p>`,
      `<p>If no tokens are scheduled, the step ends here: ${code('noModel')}.</p>`,
    ],
    callout: { kind: 'insight', text: 'Sending only the changes keeps each step\'s message small: lesson 5.19\'s chat sends its prompt once, then only new block ids and counts.' },
    changes: [['+', 'request copies updated']], metrics: where('update', 'CPU, then GPU', p.tokens),
    scene: () => stageCard('update', 'Update the request copies', ['finish, free, add, update (CPU)', 'new requests: all data; known: the diff', 'token ids in pinned CPU memory (UVA)', 'staged writes: a GPU kernel per buffer'], 'only the changes'),
  },
  {
    short: 'Order', chapter: 'technique', title: 'Order the batch and flatten it (CPU)',
    body: [
      `<p>The runner sorts the requests: ${code('order')} Verification means checking drafted tokens (lesson 5.25; none here); after the decoding requests come the rest, those bringing the fewest new tokens first. So ${a.name} and ${b.name}, decoding, come before the prompt ${c.name}.</p>`,
      `<p>All ${fmtInt(p.tokens)} tokens then sit in one flat list of rows, request after request, with no padding between them. Where each request starts is a running sum, computed with NumPy on the CPU (${code('cumsum')}): query_start_loc = ${list(p.qsl)}.</p>`,
      `<p>It goes to the GPU without the CPU waiting for the copy: ${code('copyUp')}.</p>`,
    ],
    callout: { kind: 'tip', text: `Each request owns the rows from its own query_start_loc up to the next one: ${a.name} row ${a.start}, ${b.name} row ${b.start}, ${c.name} rows ${c.start} to ${c.end - 1}.` },
    changes: [['+', `query_start_loc = ${list(p.qsl)}`]], metrics: where('order', 'CPU', p.tokens),
    scene: () => tableCard('order', 'One flat list of rows', [['req', 14, 'start'], ['rows', 250, 'end'], ['count', 406, 'end']],
      p.reqs.map((r) => [r.name, r.query > 1 ? `${r.start}-${r.end - 1}` : String(r.start), fmtInt(r.query)]), `query_start_loc ${list(p.qsl)}`),
  },
  {
    short: 'Inputs', chapter: 'technique', title: 'Token ids and positions (GPU)',
    body: [
      `<p>Kernels fill the input buffers. For ${c.name}'s prompt rows, one copies the next ${fmtInt(c.query)} token ids from the request's stored tokens.</p>`,
      `<p>For ${a.name} and ${b.name}, the input is the token the previous step just sampled. It never left the GPU: it sits in last_sampled_tokens (${code('lastOnGpu')}), and a second kernel copies it in. That kernel first marks the rows to be scored later, the last row of every request, prompt rows included: ${code('logitsStart')}, with num_logits = ${a.query} here, so logits_indices = ${list(p.logitsIndices)}. Then for prompt rows it stops, as there is no sampled token to copy (${code('prefillRow')}); for decoding rows it copies the token in (${code('lastToken')}). The previous step's sampling put it there: ${code('postWrite')}, in a kernel that runs after each sampling.</p>`,
      `<p>Each token's position continues from where its request left off: ${code('pos')}, where num_computed_tokens is what the request had done before this step and block counts its new tokens from zero. So ${a.name} is at position ${fmtInt(a.firstPos)}, ${b.name} at ${fmtInt(b.firstPos)}, and ${c.name} at ${range(c)}. Each request's length after the step is ${code('seqLen')}, query_len being its new tokens: ${p.reqs.map((r) => fmtInt(r.seqLen)).join(', ')}.</p>`,
    ],
    callout: { kind: 'insight', text: 'Because decoding rows read their token from the GPU, the CPU can build a step before it has seen the previous step\'s tokens. The last step of this lesson uses that.' },
    changes: [['+', 'input_ids, positions, seq_lens']], metrics: where('inputs', 'GPU', p.tokens),
    scene: () => tableCard('inputs', 'Positions (GPU kernels)', [['req', 14, 'start'], ['token from', 120, 'start'], ['positions', 330, 'end'], ['length', 406, 'end']],
      p.reqs.map((r) => [r.name, r.query > 1 ? 'stored prompt' : 'last sampled', range(r), fmtInt(r.seqLen)]), 'each continues where it stopped'),
  },
  {
    short: 'Slots', chapter: 'technique', title: 'Where K and V go (GPU)',
    body: [
      `<p>Each new token's K and V need a place in the cache (lesson 5.8). A kernel gathers each request's block table, and another turns every position into a slot: ${code('blockIndex')}, ${code('blockOffset')}, then ${code('slot')}.</p>`,
      `<p>${a.name}'s token at position ${fmtInt(a.firstPos)} lands in its block ${a.block} at offset ${a.offset}; ${b.name}'s at ${fmtInt(b.firstPos)} in block ${b.block} at offset ${b.offset}; ${c.name}'s ${fmtInt(c.query)} tokens fill its blocks ${c.block} to ${c.lastBlock} (counting from zero). The slot is that block's id in the pool × ${BLOCK} + the offset (lesson 5.19 did this for one token).</p>`,
    ],
    callout: { kind: 'tip', text: 'Reading old K and V uses the block tables; writing this step\'s new K and V uses the slots.' },
    changes: [['+', `${fmtInt(p.tokens)} slots`]], metrics: where('slots', 'GPU', p.tokens),
    scene: () => tableCard('slots', `Blocks of ${BLOCK} tokens`, [['req', 14, 'start'], ['positions', 200, 'end'], ['block', 300, 'end'], ['offset', 406, 'end']],
      p.reqs.map((r) => [r.name, range(r), r.lastBlock > r.block ? `${r.block}-${r.lastBlock}` : String(r.block), r.query > 1 ? `${r.offset}-${BLOCK - 1}` : String(r.offset)]), `slot = block id × ${BLOCK} + offset`),
  },
  {
    short: 'Metadata', chapter: 'concept', title: 'Attention metadata, built once',
    body: [
      `<p>Attention needs to know, for every request, where its rows start (query_start_loc), how long it is (seq_lens), its block table and its slots. The runner puts these into one CommonAttentionMetadata per cache group.</p>`,
      `<p>Then each attention backend's builder makes its own metadata from it, once per step (${code('buildOnce')}), and every layer that uses the backend gets the same object: ${code('shared')}. Which backend runs, and how its kernel reads the blocks, is lesson 5.10.</p>`,
    ],
    callout: { kind: 'insight', text: `${M.name} has ${M.layers} layers, but the metadata is built once per step, not once per layer.` },
    changes: [['+', 'one metadata object, shared']], metrics: where('metadata', 'CPU builds it', p.tokens),
    scene: () => stageCard('metadata', 'One metadata for all layers', ['query_start_loc, seq_lens', 'block table, slot mapping', `built once, shared by ${M.layers} layers`], 'built once per step'),
  },
  {
    short: 'Forward', chapter: 'technique', title: 'The forward pass (GPU)',
    body: [
      `<p>Now the model runs: ${code('runModel')}. It runs one of three ways: replaying one captured CUDA graph for the whole model (${code('full')}), replaying graphs piece by piece (${code('piecewise')}), or plain calls. Lesson 5.21 explains the graphs and which batches use which.</p>`,
      `<p>Each row goes through the embedding, then every layer's attention and MLP (Track 2); the output layer that turns a row into scores waits for the sampling call. What leaves the layers is each row's hidden state, ${fmtInt(HIDDEN)} numbers: ${fmtInt(p.tokens)} × ${fmtInt(HIDDEN)}, ${fmtMB(p.hiddenBytes)} in BF16. Each layer writes the new K and V into their slots and reads the old ones through the block tables. ${M.name} has ${Q_HEADS} query heads but only ${M.kvHeads} K/V heads (lesson 2.13), so the cache it reads is small (lesson 5.7).</p>`,
      `<p>The floor of this pass is the memory side: reading all the weights takes ${fmtMs(p.weightsS)} at the datasheet's peak ${G.bandwidthTBs} TB/s, and the cache adds the rest of the ${fmtMs(p.floor.s)}. The layers' matrix multiplications for ${fmtInt(p.tokens)} tokens would take only ${fmtMs(p.floor.computeS)} (attention and the ${p.reqs.length}-row output layer not counted). Like the earlier lessons' floor, this counts every weight as read; the step reads only ${fmtInt(p.tokens)} of the embedding table's ${fmtInt(VOCAB_SIZE)} rows, so the true floor is a little lower: about ${fmtMs(p.lowerS)}, worked out here at peak bandwidth.</p>`,
    ],
    callout: { kind: 'insight', text: 'The new prompt rode along almost for free: the weights are read once per step whatever the rows (lesson 5.3).' },
    changes: [['+', `hidden states ${fmtInt(p.tokens)} × ${fmtInt(HIDDEN)}`]], metrics: where('forward', 'GPU', p.tokens),
    scene: () => stageCard('forward', 'One pass over the weights', [`hidden states: ${fmtInt(p.tokens)} × ${fmtInt(HIDDEN)}`, `weights read: ${fmtMs(p.weightsS)}`, `floor: ${fmtMs(p.floor.s)}, every weight read`, `layer matmuls: ${fmtMs(p.floor.computeS)}`], `floor about ${fmtMs(p.floor.s)}`),
  },
  {
    short: 'Last rows', chapter: 'insight', title: 'Only the last row of each request is scored',
    body: [
      `<p>sample_tokens starts here. The rows to score were marked while the inputs were built: logits_indices = ${list(p.logitsIndices)}. The runner cuts the hidden states to those rows (${code('cut')}), then runs the output layer on them (${code('logits')}): one score, a logit, for each of the ${fmtInt(VOCAB_SIZE)} tokens in the vocabulary, per row.</p>`,
      `<p>If a request must follow a format, its grammar mask is applied to those logits first (${code('grammarApply')}, lesson 5.29). A comment on the sampler's warm-up pass says the first real step's logits are in "${say('modelDtype')}"; for ${M.name} that is bfloat16 (its config: ${code('modelType')}): ${p.reqs.length} × ${fmtInt(VOCAB_SIZE)} is ${fmtMB(p.logitsBytes)}, against ${fmtMB(p.allLogitsBytes)} for all ${fmtInt(p.tokens)} rows. The sampler makes an FP32 copy, ${fmtMB(p.logitsFp32)}, only when a request needs its scores changed (next step).</p>`,
      `<p>${c.name}'s other ${fmtInt(c.query - 1)} prompt rows are not scored here: they only fed the cache. Only a request asking for prompt logprobs would score them, on a separate path (${code('promptLogprobs')}).</p>`,
    ],
    callout: { kind: 'tip', text: `The output layer of ${M.name} holds ${fmtInt(VOCAB_SIZE)} × ${fmtInt(HIDDEN)} weights. Multiplying ${p.reqs.length} rows by it instead of ${fmtInt(p.tokens)} skips ${pct(p.lmSkip)} of its work (lesson 5.12 priced the logits).` },
    changes: [['-', `${fmtInt(p.tokens)} rows → ${p.reqs.length}`]], metrics: where('logits', 'GPU', p.reqs.length),
    scene: () => stageCard('logits', 'Score the last rows only', [`logits_indices = ${list(p.logitsIndices)}`, `logits: ${p.reqs.length} × ${fmtInt(VOCAB_SIZE)}, ${fmtMB(p.logitsBytes)}`, `all rows: ${fmtMB(p.allLogitsBytes)} (BF16)`], `${p.reqs.length} rows, not ${fmtInt(p.tokens)}`),
  },
  {
    short: 'Sample', chapter: 'technique', title: 'Sampling (GPU)',
    body: [
      `<p>The sampler changes the scores in a fixed order (lesson 5.5): first bias, penalties and banned words (${code('procOrder')}), then the end marker of a thinking budget, if one ran out ("${say('forcing')}"), then ${code('temperature')}, then ${code('minP')}; top-k and top-p come last, just before the pick (${code('topKPLate')}).</p>`,
      `<p>If no request needs any of this, the scores are used as they are (${code('skipped')}); a request needs it when it asks for changed sampling, a temperature other than zero together with any non-default setting (${code('needsProc')}…), or when a logits processor or a thinking budget may mask its scores: ${code('mayMask')}. Otherwise they are first copied to FP32 (${code('toFloat')}), and temperature, min_p and penalties each skip their kernel when no request uses them (${code('skipTemp')}).</p>`,
      `<p>Then the pick: "${say('gumbel')}" It runs as two small kernels: each finds the best score in one slice of the vocabulary (${code('gumbelKernel')}), then one combines them (${code('combineKernel')}). With temperature zero (greedy) it is a plain argmax: the highest score wins. When requests use top-k or top-p and none is greedy or seeded (a seed fixes a request's random draws so they repeat), a fused sampler from the FlashInfer library may be used instead (${code('fusedNo')} …). Which path a step takes depends on its requests' sampling settings, which our example leaves open.</p>`,
    ],
    callout: { kind: 'insight', text: `Adding random Gumbel noise to the scores and taking the highest is the Gumbel-Max trick, which "${say('gumbelTrick')}" with the softmax's probabilities (${GUMBEL_PAPER.who}, ${GUMBEL_PAPER.year}), without computing the softmax. The paper adds the noise to log-probabilities; logits differ from those by one constant per row, so the pick is the same (worked out here).` },
    changes: [['+', `${p.reqs.length} tokens sampled`]], metrics: where('sample', 'GPU', p.reqs.length),
    scene: () => stageCard('sample', 'Sample one token per request', ['bias, penalties, banned words', 'temperature, min_p, then top-k / top-p', 'argmax, with Gumbel noise unless greedy'], 'skipped when unused'),
  },
  {
    short: 'Copy back', chapter: 'technique', title: 'Tokens back without stopping the GPU',
    body: [
      `<p>The sampled ids must reach the CPU to be turned into text (lesson 5.19). A CUDA stream is a queue of GPU jobs that run in order; jobs on two streams can run at the same time. The copy runs on a second stream that first waits for the main one, where the sampling was queued (${code('copyWait')}). After the copy, an event is recorded: a marker that is reached when the jobs before it are done (${code('record')}).</p>`,
      `<p>The main stream is free for the next step meanwhile. When the engine needs the tokens, the CPU waits for that event, then makes Python lists: ${code('getOutput')}.</p>`,
      `<p>The same tokens also stay on the GPU, in last_sampled_tokens, where the next step's input kernel will read them.</p>`,
    ],
    callout: { kind: 'tip', text: 'Two copies of each new token: one to the CPU for the user, one kept on the GPU for the model.' },
    changes: [['+', 'ids on their way to the CPU']], metrics: where('copy back', 'GPU → CPU', p.reqs.length),
    scene: () => stageCard('copy back', 'Copy back on a second stream', ['copy stream waits for the main stream', 'event recorded after the copy', 'CPU waits on the event, makes lists', 'tokens also stay on the GPU'], 'the GPU does not wait'),
  },
  {
    short: 'Next step', chapter: 'insight', title: 'The next step is already planned',
    body: [
      `<p>Async scheduling is on by default (${code('asyncOn')}): "${say('asyncWhy')}" The config explains how: ${code('twoBatches')}.</p>`,
      `<p>So while the GPU runs this step, the engine core can schedule the next one. It does not know the new tokens yet; the scheduler counts them as placeholders, places held for tokens not yet sampled (${code('placeholders')}), and the next step's input kernel reads them from the GPU. The engine core waits only when it must: "${say('dontBlock').replace('# ', '')} ${say('dontBlockToo')}"</p>`,
      `<p>Async scheduling lets the CPU's work for the next step overlap the GPU's work on this one. Launching the GPU's many small kernels one by one also costs CPU time; lesson 5.21 shows how CUDA graphs cut it. All the times in this lesson are floors worked out from bytes and FLOPs, not measured steps; lesson 5.18 ran a real engine.</p>`,
    ],
    callout: { kind: 'insight', text: 'One step: the CPU plans, the GPU computes, tokens flow back, and the next plan can already be waiting.' },
    changes: [['+', 'two steps in flight']], metrics: where('across steps', 'CPU and GPU', null),
    scene: () => stageCard('', 'Two steps in flight', ['GPU: runs step N', 'CPU: schedules step N + 1', 'placeholders for tokens not yet sampled'], 'overlapping steps'),
  },
];

// ---------- extras: calculator, code, quiz, sources -------------------------

function tryIt(el) {
  el.innerHTML = `
    <h2>Try it: build a step</h2>
    <p class="lead">${M.name} on one ${G.name}, vLLM ${VERSION}. Some chats decoding, plus one new prompt read whole. Times are floors (lessons 5.2 and 5.12).</p>
    <div class="calc">
      <div>
        <label for="s-r">Chats decoding: <span class="val" id="s-r-v"></span></label>
        <input type="range" id="s-r" min="${TRY.chats.min}" max="${TRY.chats.max}" step="1" value="${TRY.chats.start}" />
        <label for="s-l">Tokens each chat holds: <span class="val" id="s-l-v"></span></label>
        <input type="range" id="s-l" min="${TRY.length.min}" max="${TRY.length.max}" step="${TRY.length.step}" value="${TRY.length.start}" />
        <label for="s-p">New prompt tokens: <span class="val" id="s-p-v"></span></label>
        <input type="range" id="s-p" min="${TRY.prompt.min}" max="${TRY.prompt.max}" step="${TRY.prompt.step}" value="${TRY.prompt.start}" />
        <div class="out" id="s-out" aria-live="polite"></div>
        <div class="note" id="s-note" aria-live="polite"></div>
      </div>
      <div><svg viewBox="0 0 900 560" id="s-svg" class="stage" role="img" aria-label="Your step's rows, logits and floor"></svg></div>
    </div>`;
  const $ = (id) => el.querySelector('#' + id);
  const update = () => {
    const R = +$('s-r').value, L = +$('s-l').value, P = +$('s-p').value, x = tryStep({ R, L, P });
    $('s-r-v').textContent = fmtInt(R); $('s-l-v').textContent = fmtInt(L); $('s-p-v').textContent = fmtInt(P);
    if (!x) { $('s-out').innerHTML = ''; $('s-note').textContent = 'No requests, no step: execute_model returns at once.'; return; }
    $('s-out').innerHTML = [
      ['Tokens in the step', fmtInt(x.tokens)], ['Rows scored', fmtInt(x.reqs.length)], ['Logits (BF16)', fmtMB(x.logitsBytes)],
      ['Floor (all weights read)', fmtMs(x.floor.s)], ['Limited by', x.floor.bound], ['Steps per second, about', f0(x.stepsPerS)],
    ].map(([k, v]) => `<div class="metric set"><div class="k">${k}</div><div class="v">${v}</div></div>`).join('');
    $('s-note').textContent = `All ${fmtInt(x.tokens)} rows would be ${fmtMB(x.allLogitsBytes)} of logits; the weights alone take ${fmtMs(x.weightsS)} to read.`
      + (x.tokens > BUDGET ? ` That is more than the ${fmtInt(BUDGET)}-token budget of lesson 5.11: a real server would split the prompt across steps (lesson 5.12).` : '');
    paint($('s-svg'), () => stageCard('forward', 'Your step', [`${fmtInt(x.tokens)} tokens, ${fmtInt(x.reqs.length)} rows scored`, `floor ${fmtMs(x.floor.s)} (${x.floor.bound})`, `layer matmuls ${fmtMs(x.floor.computeS)}`], `about ${f0(x.stepsPerS)} steps/s`));
  };
  el.addEventListener('input', update);
  let timer;
  window.addEventListener('resize', () => { clearTimeout(timer); timer = setTimeout(update, 200); });
  update();
}

export const lesson = {
  id: 'engine-step', number: '5.20', track: 'Track 5: Inference engineering', section: 'D. Inside an engine',
  title: 'One engine step',
  summary: 'From "batch chosen" to "tokens out" in vLLM\'s GPU model runner: inputs, slots, metadata, forward, last rows, sampling and the copy back.',
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '5.21 CUDA graphs and compile', nextHref: '#/5.21/1',
  metrics: [{ key: 'stage', label: 'Stage' }, { key: 'at', label: 'Runs on' }, { key: 'rows', label: 'Rows' }],
  legend: [],
  goals: [
    { text: 'Why one step is two calls', step: 2 },
    { text: 'Flat rows, positions and slots for a mixed batch', step: 4 },
    { text: 'The forward pass and its floor', step: 8 },
    { text: 'Scoring, sampling and the copy back', step: 9 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    tryit: tryIt,
    code: (el) => codeCell(el, new URL('./kv_step.py', import.meta.url), 'This step\'s rows, positions, blocks, logits and floor. Change the batch and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/engine-step/math.js'),
  },
};
