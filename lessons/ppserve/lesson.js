// Lesson 5.39: pipeline stages for serving. Every fact comes from ./math.js; no number is typed here
// (tests/check-ppserve.mjs fails if one is).
import {
  story, quiz, say, FORMULA, CMD, EXPR, GPIPE, LAT, LATS, M32, M70, JIT, VERSION, SOURCES, CHECKED, WORK, DEEPER,
  fmtInt, fmtMs, pct, ms, gb, f1, times, kib,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story();
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const [d1, d2, d3, dP] = s.dec;                  // one, two, three and P groups in flight
const d8 = s.dec8[3];                           // as many groups as stages, for the larger pipeline
const lastStage = s.P - 1;
const LAT_NOTE = CMD.latNote;

// The pipeline as a grid: one row per stage, one column per time step, each cell the batch that stage runs (a dot is idle).
function gridCard(title, cols, grid, hero) {
  const step = Math.floor(300 / cols.length);
  const heads = [['stage', 14, 'start'], ...cols.map((c, i) => [String(c), 120 + i * step, 'end'])];
  const rows = grid.map((r, i) => [`stage ${i + 1}`, ...r.map((v) => (v ? String(v) : '·'))]);
  return tableCard(title, heads, rows, hero);
}

const steps = [
  {
    short: 'The question', chapter: 'problem', title: 'One chat leaves most stages idle',
    body: [
      `<p>Lesson 5.38 split a model by slicing every layer across the GPUs (tensor parallel, TP). This lesson cuts the other way: <b>pipeline parallel</b> (PP) cuts the model by layers, so the first GPU holds the first blocks, the next GPU the next blocks, and so on. Each group of blocks is a <b>stage</b> (full lesson 4.7, coming). A token walks through the stages in order.</p>`,
      `<p>That order is the trouble. A chat's next token needs its last token, so one chat is inside one stage at a time. With ${s.P} stages, the other ${s.P - 1} wait: ${pct(s.one.idle, 0)} of the stage time is idle. The plan question for this lesson: why can't one request fill a pipeline, and how many groups of requests (micro-batches) keep it busy?</p>`,
      `<p>Our setup: ${M32.name} in BF16 on H100 GPUs (${s.gpuGB} GB, ${s.bwTBs} TB/s), vLLM ${VERSION}. Every time below is a floor by our model (weight reads, plus syncs where we say so), our arithmetic, never a GPU run.</p>`,
    ],
    callout: { kind: 'insight', text: 'One chat can be in one stage at a time, so a pipeline needs more chats in flight than stages.' },
    changes: [['+', 'a model cut into stages']], metrics: chips('GPUs in a line', `${pct(s.one.idle, 0)} idle with one chat`, 'a picture of the problem'),
    scene: () => gridCard('One chat, one token (columns are time steps)', s.one.cols, s.one.grid, `${pct(s.one.idle, 0)} idle`),
  },
  {
    short: 'Cut and send', chapter: 'concept', title: 'What is cut, and what travels',
    body: [
      `<p>${M32.name} has ${M32.layers} blocks. In four stages that is ${s.split.even[0]} blocks each. vLLM's rule: "${say('ppIndices')}" The first stage also holds the embedding table (it turns a token into a vector) and the last holds the final norm and the output matrix; the stages that do not own a piece keep a placeholder, for example ${code('qwenNoEmbed')}.</p>`,
      `<p>Between two stages one thing travels: the stage's output. In vLLM it is two tensors, ${raw(CMD.hs)} and ${raw(CMD.residual)} (the code: ${code('qwenResidual')}). For ${s.boundary.B} chats at once that is ${FORMULA.boundary}: ${EXPR.boundary} (${kib(s.boundary.kib)}), our arithmetic. Over one ${s.nicGbit} Gb/s network port (${EXPR.nic}; the ConnectX-7 page: "${say('ndr')}") that is ${f1(s.boundary.usNic)} µs of sending time, bandwidth only. When a stage is also cut by tensor parallel, each GPU sends one slice and the receiver puts them together. The code's comment: "${say('sendSlice')}".</p>`,
      `<p>Compare the syncs. Tensor parallel does an all-reduce (every GPU adds up its partial result and gets the sum; full lessons 4.2 and 4.3, coming) after each row-parallel layer (the code: ${code('rowAllReduce')}). Lesson 5.38 counts two per block and two per step: ${EXPR.colls} for this model. A pipeline sends once per boundary, ${s.P - 1} per step here. Fewer messages is not yet less time: it depends on how long one all-reduce takes. Our figure: ${LAT_NOTE}. A later step shows a range.</p>`,
    ],
    callout: { kind: 'tip', text: 'Tensor parallel syncs inside every block; pipeline parallel sends once per boundary.' },
    changes: [['+', 'two tensors per boundary']], metrics: chips('between stages', `${kib(s.boundary.kib)} at ${s.boundary.B} chats`, `${f1(s.boundary.usNic)} µs of sending`),
    scene: () => tableCard(`${M32.name} in ${s.P} stages`, [['stage', 14, 'start'], ['blocks', 190, 'end'], ['also holds', 406, 'end']],
      s.split.even.map((n, i) => [`stage ${i + 1}`, String(n), i === 0 ? 'embedding table' : i === lastStage ? 'norm, output matrix' : '—']), 'two tensors per hop'),
  },
  {
    short: 'A burst', chapter: 'concept', title: 'A burst: fill, then drain',
    body: [
      `<p>Take work that goes through once and never comes back: one big batch, or one long prompt. Cut it into M pieces and send them one after another. The first piece reaches the last stage only after ${s.P - 1} hops, and the last piece leaves the first stage late. Those corners are idle. GPipe's paper calls it the bubble: "${say('gpipeBubble')}"</p>`,
      `<p>The picture shows ${s.P} stages and ${s.M} pieces: ${s.burst.makespan} time steps, ${s.burst.cells} cells, ${s.burst.idleCells} of them idle, ${pct(s.burst.idle)}. The formula is ${FORMULA.fill}. Our simulation equals it at the sizes we ran (M = ${s.burstRows.map((r) => r.M).join(', ')}). For ${s.P} stages: ${s.fillRows.map((r) => `M = ${r.M}: ${pct(r.idle)}`).join('; ')}. GPipe found the overhead almost negligible at ${GPIPE.times} times as many pieces as stages. That is a training result (with re-computation), so read it for the shape, not as a serving number.</p>`,
      `<p>Serving has bursts too. SGLang's blog describes a long prompt cut into chunks: "${say('lmsChunks')}" On the cost of starting up it says: "${say('lmsStart')}" Long prompts are lesson 5.40a's job. Decoding is not a burst, and the next steps show why it needs a different count.</p>`,
    ],
    callout: { kind: 'insight', text: `A burst through equal stages wastes ${FORMULA.fill} of the time.` },
    changes: [['+', 'fill and drain, once']], metrics: chips('start and end of a burst', `${pct(s.burst.idle)} idle at ${s.P} pieces`, 'shrinks as M grows'),
    scene: () => gridCard('A burst of pieces (columns are time steps)', s.burst.cols, s.burst.grid, `${pct(s.burst.idle)} idle`),
  },
  {
    short: 'Decode returns', chapter: 'concept', title: 'Decode: every group comes back',
    body: [
      `<p>Decoding is a loop. A group of chats goes through all stages, one token comes out, and the group goes round again for the next token. So the work comes back to stage one, and it has to wait for the trip to finish first.</p>`,
      `<p>With ${s.P} stages and only two groups in flight, the picture shows the first stage busy for ${s.decGrid2[0].filter(Boolean).length} of ${s.decCols.length} steps: ${pct(d2.steady, 0)} idle. Add a third group and ${pct(d3.steady, 0)} is idle. With ${s.P} groups every stage has a group waiting the moment it frees up, and in steady state nothing is idle. This is our simulation, with equal stages and no CPU gaps.</p>`,
      `<p>The fill-and-drain formula does not describe this. It counts a start and an end that happen once; here the loop runs for hundreds of tokens, so the start and end are a small part.</p>`,
    ],
    callout: { kind: 'insight', text: 'In decode, each group returns for its next token, so the stages are busy a fraction M ÷ P of the time.' },
    changes: [['~', 'groups come back round the loop']], metrics: chips('every decode step', `${pct(d2.steady, 0)} idle with two groups`, 'full at P groups'),
    scene: () => gridCard('Decode, two groups (columns are time steps)', s.decCols, s.decGrid2, `${pct(d2.steady, 0)} idle`),
  },
  {
    short: 'The rule', chapter: 'concept', title: 'The rule: P groups fill P stages',
    body: [
      `<p>The rule for steady decode, equal stages: idle share = ${FORMULA.steady}. M is the number of groups in flight, P the number of stages. One group leaves ${pct(d1.steady)} idle, P groups leave none. More than P adds nothing at the pace of equal stages.</p>`,
      `<p>Our simulation (each group makes ${JIT.T} trips) against the rule and against the burst formula, for ${s.P} stages: ${s.dec.map((r) => `M = ${r.M}: ${pct(r.idle)} (rule ${pct(r.steady)}, burst formula ${pct(r.fill)})`).join('; ')}. The small leftover at M = P is the one fill at the start and one drain at the end.</p>`,
      `<p>The same holds for ${s.P8} stages: ${s.dec8.map((r) => `M = ${r.M}: ${pct(r.idle)}`).join('; ')}. The burst formula says ${pct(d8.fill)} at M = ${s.P8}, wrong for decode. So the plan question has an answer: <b>about P groups, at least</b>. This is our derivation and our simulation, not a GPU measurement.</p>`,
    ],
    callout: { kind: 'tip', text: 'Keep at least as many groups of chats in flight as there are stages.' },
    changes: [['+', 'busy share is M ÷ P, up to one']], metrics: chips('the number of groups', `${pct(d1.steady, 0)} idle at one group`, `${pct(dP.idle)} idle at P`),
    scene: () => barsCard(`Idle share, ${s.P} stages (simulation)`, [d1, d2, d3, dP].map((r, i) => ({ label: `M = ${r.M}`, v: r.idle, text: pct(r.idle), color: [COL.changed, COL.changed, COL.mixed, COL.hit][i] })), 'P groups fill it'),
  },
  {
    short: 'vLLM', chapter: 'concept', title: 'What vLLM does',
    body: [
      `<p>vLLM's config sets how many batches may be in flight: "${say('vcfgComment')}" The value is the pipeline size, and one more with async scheduling, the size plus one (${code('vcfgReturn')}). The engine core makes a queue that long: ${code('coreSize')} A comment there says the queue helps it "${say('coreQueue')}" and, in its words, "${say('coreBubbles')}" In words, its loop schedules another batch only while the queue is not full.</p>`,
      `<p>Our reading, not a measurement: each batch holds different requests, because a chat's next token needs its last one, so a chat cannot sit in two batches at once. Epoch AI says why batches are slices, in their model: "${say('epochSlice')}" So, by our reading, you need at least as many running requests as stages. The saved code does not show whether one request can sit in two batches in flight, and the async-scheduling comment suggests that consecutive steps may overlap. We did not read the scheduler's rule for requests already in flight.</p>`,
      `<p>Real stages are not equal, and the CPU adds gaps between steps, so real idle time sits above these numbers. Nobody we found has measured a bubble in vLLM on our model.</p>`,
    ],
    callout: { kind: 'insight', text: 'vLLM allows as many batches in flight as there are stages. Filling them needs enough running requests (our reading).' },
    changes: [['+', 'a queue as long as the pipeline']], metrics: chips('engine core', 'idle if too few requests', 'a queue of P batches'),
    scene: () => textCard('vLLM and a pipeline', [
      'queue length = number of stages',
      'one more with async scheduling',
      'a new batch while the queue has room',
      'filling them needs enough requests',
    ], 'P batches in flight'),
  },
  {
    short: 'Uneven stages', chapter: 'concept', title: 'The heaviest stage sets the pace',
    body: [
      `<p>vLLM cuts blocks as evenly as it can. Its docstring has two cases. When the rest is large: "${say('lastExcluded')}" When the rest is small (at most the stages minus two): "${say('middleExcluded')}" The code adds one block at a time, middle stage first. For ${s.split.n} blocks on three stages the rest is one, so the middle stage takes it: ${JSON.stringify(s.split.three)}. For ${s.split.eightyN} blocks (${M70.name}) on three the rest is two, and the middle and the first take it: ${JSON.stringify(s.split.eighty)} (our run of the copied rule). The docs: it "${say('dpsUneven')}"</p>`,
      `<p>But blocks are not the only weight, and the docstring's reason is the tables. The first stage also holds the embedding table (${gb(s.split.embedGB)}) and the last holds the output matrix of the same size, so the stage with the table is the heaviest even when the blocks are even. For ${M32.name} on ${s.P} stages the heaviest stage holds ${gb(s.split.heavy)} and the lightest ${gb(s.split.light)}: ${times(s.split.ratio)}. In a full pipeline every stage waits for the slowest, so the pace is the heavy stage's weight read, ${ms(s.split.paceMs)}, not the even ${ms(s.split.evenMs)} (floors, our arithmetic).</p>`,
      `<p>Our simulation with those stage times and ${s.split.groups} groups in flight has no start-up gap, yet ${pct(s.split.idle)} of the stage time is idle, because the light stages wait for the heavy one. Held weight and read weight are not the same thing. A table lookup reads only the rows of the batch, while the output matrix is read in full. Our model charges the whole table to the first stage's read time anyway, a simplification of ours. It also counts only weight reads: attention and CPU gaps would add more.</p>`,
    ],
    callout: { kind: 'tip', text: 'vLLM already keeps small remainders off the first and last stage. Change the split only if a measurement shows a stage late.' },
    changes: [['~', 'stages are not equal']], metrics: chips('first and last stage', `${times(s.split.ratio)} heavy to light`, `${pct(s.split.idle)} idle, ${s.split.groups} groups`),
    scene: () => tableCard(`${M32.name}, weights per stage`, [['stage', 14, 'start'], ['blocks', 190, 'end'], ['weights', 406, 'end']],
      s.split.even.map((n, i) => [`stage ${i + 1}`, String(n), gb(s.split.bytes[i])]), `${times(s.split.ratio)} heavier`, 0),
  },
  {
    short: 'Jitter', chapter: 'concept', title: 'A toy with noisy stages: a few spare groups',
    body: [
      `<p>Real stage times wobble. Our toy: each stage visit takes ${JIT.base} to ${JIT.max} time units, picked with Park-Miller random numbers from seed ${JIT.seed} (the same in the Python cell), ${JIT.T} trips per group. The size of the wobble is our assumption, not data. We compare it with equal stages of ${JIT.base} units.</p>`,
      `<p>Idle share for ${s.P} stages: ${s.jit.map((r) => `M = ${r.M}: ${pct(r.flat)} with equal stages, ${pct(r.rough)} with wobble`).join('; ')}.</p>`,
      `<p>When one stage runs long, the stage after it waits. A spare group gives it something to do: that is our reading of the toy. So P groups is the least, and a few more cover the noise. vLLM also adds one batch with async scheduling, but its comment gives a different reason: "${say('vcfgAsync')}" How many spare groups real hardware needs is not something we measured.</p>`,
    ],
    callout: { kind: 'tip', text: 'Treat P groups as the minimum, and plan for a few more.' },
    changes: [['~', 'noise needs spare groups']], metrics: chips('toy, seeded', `${pct(s.jit[0].rough)} idle at P groups`, `${pct(s.jit[2].rough)} at more`),
    scene: () => tableCard(`Idle share, ${s.P} stages (toy)`, [['groups', 14, 'start'], ['equal', 250, 'end'], ['noisy', 406, 'end']], s.jit.map((r) => [`M = ${r.M}`, pct(r.flat), pct(r.rough)]), 'noise eats the margin', 0),
  },
  {
    short: 'Room', chapter: 'concept', title: 'What a pipeline gives: room',
    body: [
      `<p>${M32.name} fits one H100, but only just. Its weights are ${gb(s.rooms[0].weightGB)}. vLLM can use a share of the card's memory for weights and cache. The fixed share it uses when the extensible cache is off is ${s.util} ("${say('gmu')}"; the extensible cache is a pool sized from memory measured at start-up), so ${EXPR.pool} = ${gb(s.rooms[0].poolGB)} is left for the KV cache (the saved keys and values of every chat, lesson 5.7). We use that fixed share as a round figure of ours, with no activation or graph reserve taken out; the default extensible cache in this version measures free memory instead, so a real pool can differ. One token costs ${kib(s.perTokKiB)}, so that is ${fmtInt(s.rooms[0].tokens)} tokens, ${f1(s.rooms[0].chats)} chats of ${s.CTX} tokens (the chat length set in lesson 5.25: the prompt plus half the answer).</p>`,
      `<p>Cut it into two stages. Each GPU holds half the blocks: ${gb(s.rooms[1].weightGB)} of weights at most and ${gb(s.rooms[1].poolGB)} for cache, and each stores the cache of only its own blocks. Together they hold ${fmtInt(s.rooms[1].tokens)} tokens, ${f1(s.rooms[1].chats)} chats: ${times(s.roomX, 1)} the room, not two times. Most of one card is weights, so splitting them frees most of the card for cache. Four stages: ${fmtInt(s.rooms[3].tokens)} tokens, counted from the heaviest stage (${gb(s.rooms[3].weightGB)}), because it has the smallest pool. Splitting with tensor parallel gives the same room here (eight KV heads split in two, lesson 5.38). The docs' own rule starts the other way: "${say('dpsFits')}"</p>`,
      `<p>Room lets the batch grow, which decoding likes, because the weights are read once for every chat in the batch. It does not make one token faster. That is the next step.</p>`,
    ],
    callout: { kind: 'insight', text: 'Stages split the weights and the cache, so each GPU has more room for chats.' },
    changes: [['+', `${times(s.roomX, 1)} the cache room on two GPUs`]], metrics: chips('KV cache pool', `weights split two ways`, `${fmtInt(s.rooms[0].tokens)} to ${fmtInt(s.rooms[1].tokens)} tokens`),
    scene: () => barsCard(`Cache room, ${M32.name} (tokens)`, [s.rooms[0], s.rooms[1], s.rooms[3]].map((r, i) => ({ label: `GPUs: ${r.gpus}`, v: r.tokens, text: fmtInt(r.tokens), color: [COL.changed, COL.mixed, COL.hit][i] })), `${times(s.roomX, 1)} more room`),
  },
  {
    short: 'Not speed', chapter: 'concept', title: 'What a pipeline does not give: speed',
    body: [
      `<p>A token still walks through every stage, one after another. So the weight-read floor per token is ${FORMULA.token}, however the layers are cut. ${M32.name}: ${ms(s.floor1)} on one GPU, ${ms(s.floorPP)} with two stages, ${ms(s.floorTP)} with tensor parallel on two GPUs (floors, our arithmetic; the pipeline's hop time is left out, which helps the pipeline).</p>`,
      `<p>Tensor parallel pays for its speed in syncs: ${s.colls} per step, which is ${s.reduces} all-reduces and one logits gather (our model charges the gather the same). As before, ${LAT_NOTE}. So we show a range: the ${LATS[0]} and ${LATS[2]} µs are our assumed values around it. Our model counts latency only; Epoch says size matters only above about ten megabytes. Per-token floor, weight read plus syncs (${FORMULA.stage}): ${s.tbl.map((r) => `${r.lat} µs: tensor parallel ${fmtMs(r.tp)} (${fmtInt(r.tpRate)} tokens/s at ${s.BATCH} chats) against pipeline ${fmtMs(r.pp)} (${fmtInt(r.ppRate)})`).join('; ')}. Tensor parallel runs one batch of ${s.BATCH}; the pipeline splits them into two groups of ${s.half}, so both stages stay busy, and both read their weights at the floor, so the rates compare. The floor counts every stored weight, the embedding table included: a floor by our model. Tensor parallel stays ahead until one all-reduce costs about ${s.breakEven.toFixed(0)} µs (${EXPR.breakEven}).</p>`,
      `<p>Epoch AI's model reaches the same view: "${say('epochOnly')}" With the same GPUs and the same batch, a pipeline gives room, not speed.</p>`,
    ],
    callout: { kind: 'warn', text: 'A pipeline does not make a token faster. Tensor parallel inside a node does, if its syncs are cheap.' },
    changes: [['~', 'floor per token stays put']], metrics: chips('every token', `${ms(s.floorPP)} floor, any cut`, `${ms(s.floorTP)} with TP`),
    scene: () => tableCard(`Per-token floor, ${M32.name}`, [['one all-reduce', 14, 'start'], ['TP', 280, 'end'], ['PP', 406, 'end']], s.tbl.map((r) => [`${r.lat} µs`, fmtMs(r.tp), fmtMs(r.pp)]), 'room, not speed', 1),
  },
  {
    short: 'When to use', chapter: 'concept', title: 'When stages are the right tool',
    body: [
      `<p><b>The model does not fit.</b> ${M70.name} has ${gb(s.l70.weightGB, 1)} of weights and an H100 has ${gb(s.l70.usableGB, 1)} usable by our arithmetic: it does not fit one GPU. Over two GPUs only ${gb(s.l70.two.poolGB)} each is left: ${fmtInt(s.l70.two.tokens)} tokens per copy, ${f1(s.l70.two.chats)} chats. Two such copies on four GPUs hold ${fmtInt(s.l70.bothTokens)} tokens; one copy cut four ways holds ${fmtInt(s.l70.four.tokens)}, ${times(s.l70.mult, 1)} more. Epoch AI: pipeline parallel is for fitting a model, not for speed.</p>`,
      `<p><b>No fast link.</b> This sits in the docs' note on uneven splits: "${say('dpsUnevenNote')}" and the note adds: "${say('dpsNvlink')}"</p>`,
      `<p><b>Across nodes.</b> NVIDIA's H100 page: NVLink "${say('nvlink')}" (our reading: that link joins the GPUs of one node); between nodes one ${s.nicGbit} Gb/s port per GPU is ${s.nicGBs} GB/s (our division; the DGX H100 guide lists "${say('dgxNics')}" cards: each cage serves two cards, the guide's port table lists a first and a second port per cage). Hence vLLM's rule: "${say('dpsNodes')}" Their example: "${say('dpsExample')}" SGLang adds that "${say('lmsNotRec')}" (GPU links: full lesson 4.1, coming). Which layout to pick is lesson 5.40.</p>`,
    ],
    callout: { kind: 'tip', text: 'Tensor parallel inside a node, pipeline stages between nodes, and no stages if the model fits.' },
    changes: [['+', 'stages for fitting and for slow links']], metrics: chips('no fit, or slow links', `${s.l70.mult.toFixed(1)}× more cache`, 'room, cheaper links'),
    scene: () => tableCard(`${M70.name}, cache room (tokens)`, [['layout', 14, 'start'], ['tokens', 406, 'end']], [
      ['one GPU', 'does not fit'],
      [`${s.l70.two.gpus} GPUs, one copy`, fmtInt(s.l70.two.tokens)],
      [`${s.l70.four.gpus} GPUs, two copies`, fmtInt(s.l70.bothTokens)],
      [`${s.l70.four.gpus} GPUs, one copy`, fmtInt(s.l70.four.tokens)],
    ], `${times(s.l70.mult, 1)} more room`, 3),
  },
  {
    short: '1F1B', chapter: 'concept', title: 'A training idea that does not fix serving',
    body: [
      `<p>Pipeline papers talk a lot about <b>${CMD.oneF}</b> (one forward, one backward). It is a training schedule: after a stage finishes a forward pass for a micro-batch, it can start that micro-batch's backward pass early. The Ultra-Scale Playbook says what it buys: "${say('hfMemory')}" and the bubble does not change: "${say('hfSame')}"</p>`,
      `<p>Serving has no backward pass, so there is nothing to alternate and no activations to keep. The serving fix is the one we found: enough groups in flight. Other training schedules (interleaved stages, zero-bubble) are lesson 6.9's. We drop any claim that they cut a serving bubble; none of the sources we saved measures that.</p>`,
    ],
    callout: { kind: 'warn', text: `${CMD.oneF} saves activation memory in training. It does not shrink the bubble, and serving has no backward pass.` },
    changes: [['-', 'a training fix, not a serving one']], metrics: chips('training only', 'a backward pass', 'memory, not bubble'),
    scene: () => textCard('Training schedules', [
      'training: forward, then backward',
      `${CMD.oneF}: same bubble, less memory`,
      'serving: no backward pass',
      'serving fix: P groups in flight',
    ], 'memory, not bubble'),
  },
  {
    short: 'Result', chapter: 'result', title: 'Why one request cannot fill a pipeline',
    body: [
      `<p>A chat's next token needs its last token, so one chat occupies one stage at a time: with ${s.P} stages, ${pct(d1.steady, 0)} idle. In steady decode, M groups in flight leave ${FORMULA.steady} idle, so <b>P groups fill P stages</b>. vLLM allows that many batches in flight; filling them needs enough running requests (our reading). A burst, such as one long prompt cut into chunks, follows ${FORMULA.fill} instead.</p>`,
      `<p>Stages give room (${times(s.roomX, 1)} the cache for ${M32.name} on two GPUs) and cheaper links between nodes, not speed: the per-token floor stays ${ms(s.floorPP)} for any cut, and tensor parallel inside a node beats it unless one all-reduce costs about ${s.breakEven.toFixed(0)} µs. Uneven stages, CPU gaps and noise add idle time that we only modelled, never measured.</p>`,
      `<p>Next: choosing a TP × PP layout (lesson 5.40).</p>`,
    ],
    callout: { kind: 'tip', text: 'Fit the model with the fewest stages, keep at least as many requests as stages, and measure idle time yourself.' },
    changes: [['+', 'P groups, room, not speed']], metrics: chips('all', 'groups in flight', 'room, not speed'),
    scene: () => textCard('Pipeline stages for serving', [
      'one chat: one busy stage',
      'decode: P groups in flight',
      'burst: fill and drain',
      'gives room, not speed',
    ], 'P groups fill P stages'),
  },
];

export const lesson = {
  id: 'ppserve', number: '5.39', track: 'Track 5: Inference engineering', section: 'G. More than one GPU',
  title: 'Pipeline stages for serving',
  summary: `Why one request cannot fill a pipeline of stages, how many groups of requests keep it busy, and what stages give and do not give in vLLM ${VERSION}.`,
  minutes: 16, // reading time: my estimate, the one number not computed
  level: 'Advanced', nextLesson: '5.40 Choosing a TP × PP layout', nextHref: '#/5.40/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Why one chat leaves stages idle', step: 1 },
    { text: 'Fill and drain for a burst', step: 3 },
    { text: 'The decode rule: P groups', step: 5 },
    { text: 'Room versus speed', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./ppserve.py', import.meta.url), 'A small pipeline simulation for a burst and for decode, the seeded noisy toy, the layer split, cache room and the token floors for Qwen3-32B. Change the stages, the groups in flight or the all-reduce time and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/ppserve/math.js'),
  },
};
