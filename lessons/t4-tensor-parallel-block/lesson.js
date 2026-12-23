// Lesson 4.6: Tensor parallel in a block. Every fact comes from ./math.js; no number is typed here
// (tests/check-t4-tensor-parallel-block.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, DEMO, N, CFG, TPS, LINK_GBPS, SOURCES, CHECKED, WORK, DEEPER,
  ATT, fmtInt, fmtGB, fmtMB, fmtUs, fmtMs, f3, vec, v2,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), d = s.demo, sp = s.sp;
const metric = (v, sub) => ({ v, tone: '', sub });
const raw = (x) => `<code>${String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });
const [t1, t2] = s.tokenRows;
const gpus = Array.from({ length: DEMO.tp }, (_, g) => g);
const sh = s.shapes, att = s.att, back = s.back, six = s.six;
const mixed = sh.bands.find((b) => b.q && b.k);   // the GPU whose equal band straddles queries and keys
const bandText = (b) => [['Q', b.q], ['K', b.k], ['V', b.v]].filter(([, n]) => n).map(([k, n]) => `${n} ${k}`).join(' + ');
const rowOf = (tp) => s.rows.find((r) => r.tp === tp);

const steps = [
  {
    short: 'The ask', chapter: 'problem', title: 'One block, eight GPUs',
    body: [
      `<p>Our example for this track is Qwen3-8B on one node of ${N} GPUs (lesson 4.2). Lesson 4.5 showed how one matrix multiply splits two ways: by <b>columns</b> (each GPU makes a slice of the output) or by <b>rows</b> (each GPU makes a partial sum of the whole output, and the partial sums must be added). A transformer block is more than one multiply. It has an attention half and an MLP half (the MLP is the feed-forward part: it widens the vector, then narrows it again).</p>`,
      `<p>The config gives the shape: ${raw(say('layers'))} ${raw(say('heads'))} ${raw(say('kvHeads'))} ${raw(say('hidden'))} ${raw(say('inter'))}. The question: where in a block do the GPUs have to talk, and why must the group size divide the head count?</p>`,
      `<p>This is an inference-and-training idea. vLLM says its implementation includes Megatron-LM's algorithm: "${say('vllmDocs')}" We use the paper for the ideas and vLLM's code for the exact rules. Nothing here ran on a GPU.</p>`,
    ],
    callout: { kind: 'insight', text: 'Tensor parallel: every GPU holds a slice of every layer, so every layer needs some talking.' },
    changes: [['+', `${s.cfg.layers} layers split ${N} ways`]], metrics: chips('every layer', 'some sums', 'a block split'),
    scene: () => textCard('The job', [
      `Qwen3-8B, ${N} GPUs, ${s.cfg.layers} layers`,
      'each layer: attention, then MLP',
      'each GPU holds a slice of each',
      'where must they talk?',
    ], 'split a block'),
  },
  {
    short: 'The MLP', chapter: 'concept', title: 'The MLP: columns first, then rows',
    body: [
      `<p>The MLP takes the hidden vector, widens it (${fmtInt(s.cfg.hidden)} to ${fmtInt(s.cfg.inter)} numbers in Qwen3-8B), applies a nonlinear function, then narrows it back. Megatron's split: "${say('mlp')}"</p>`,
      `<p>In vLLM the same split is named in the code. The first matrix is ${raw(say('gateUp'))} (it holds the gate and up matrices side by side) and the second is ${raw(say('downProj'))} ("column" and "row" in the class names). Qwen3-8B uses this class: ${raw(say('qwen3Mlp'))}.</p>`,
      `<p>With ${N} GPUs each holds ${EXPR.mlp} of the wide columns, and applies the nonlinear function to its own columns alone. The second multiply then takes those same columns as its rows, so it needs no data from another GPU. It makes a <b>partial sum</b>: the right shape (${fmtInt(s.cfg.hidden)} numbers) but only one GPU's share of the total.</p>`,
    ],
    callout: { kind: 'insight', text: 'Column split then row split: the wide middle never leaves its GPU.' },
    changes: [['+', `${EXPR.mlp} columns per GPU`]], metrics: chips('inside the MLP', 'nothing sent', 'a partial sum'),
    scene: () => textCard('MLP on each GPU', [
      `matrix one: columns, ${fmtInt(s.mlpPer)} each`,
      'nonlinear function on its own columns',
      'matrix two: rows, the same slice',
      'output: a partial sum per GPU',
    ], 'columns, then rows'),
  },
  {
    short: 'Demo', chapter: 'concept', title: 'A tiny MLP, split across two GPUs',
    body: [
      `<p>A small case of our own, to see the sum. A hidden size of ${DEMO.h}, a wide size of ${DEMO.i}, ${DEMO.tp} GPUs, whole numbers from a seeded random generator, and relu (keep positives, turn negatives into zero) as the nonlinear function. The input is ${vec(d.inp)}.</p>`,
      `<p>Run the full MLP on one GPU: the output is ${vec(d.y)}. Now split. GPU ${gpus[0]} holds the first ${d.per} wide columns and GPU ${gpus[1]} the last ${d.per}. Each makes a partial output (table). Add them place by place and you get ${vec(d.summed)}: the same as the full run. The code prints ${d.same ? 'True' : 'False'}.</p>`,
      `<p>That addition is an all-reduce (lesson 4.2): every GPU needs the full output to feed the next layer, so the sum goes to all of them.</p>`,
    ],
    callout: { kind: 'tip', text: 'The partial outputs add up to exactly the full output. That sum is the all-reduce.' },
    changes: [['+', 'partial outputs add to the full one']], metrics: chips('after the MLP', 'one all-reduce', 'the full output'),
    scene: () => tableCard('Partial outputs, then the sum', [['who', 14, 'start'], ['output', 406, 'end']], [
      ...gpus.map((g) => [`GPU ${g}`, vec(d.partial[g])]),
      ['sum', vec(d.summed)],
      ['one GPU alone', vec(d.y)],
    ], 'adds up exactly'),
  },
  {
    short: 'Why', chapter: 'concept', title: 'Why columns come first',
    body: [
      `<p>Why not split the first matrix by rows too? A row split gives each GPU only a partial sum of each wide value, and the nonlinear function is not allowed to see partial sums: relu of a sum is not the sum of relus (our reading, shown below).</p>`,
      `<p>Our demo, the wrong way: each GPU holds half the input features and applies relu to its partial value before adding. Then ${d.wrongDiff} of the ${DEMO.i} wide values differs from the right ones (right: ${vec(d.hid)}; wrong: ${vec(d.wrongHid)}). With the column split every GPU computes whole values, so relu is exact and nothing needs sending until the end.</p>`,
      `<p>That is the point of Megatron's design: the pair is arranged so the nonlinear function sees whole values and only one sum is needed per half. In the paper: "${say('single')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'A nonlinear function must see a whole value. Split columns first so each GPU owns whole values.' },
    changes: [['-', 'no sum needed between the two matrices']], metrics: chips('between matrices', 'no sends', 'one sum at the end'),
    scene: () => tableCard('Wide values, right and wrong', [['', 14, 'start'], ['values', 406, 'end']], [
      ['right', vec(d.hid)],
      ['relu too early', vec(d.wrongHid)],
    ], `${d.wrongDiff} value differs`),
  },
  {
    short: 'Attention', chapter: 'concept', title: 'Attention: split by heads',
    body: [
      `<p>Attention has the same shape. A <b>head</b> is one independent attention calculation with its own queries, keys and values. Megatron: "${say('attn')}" So each GPU owns whole heads: no GPU needs another's head to finish its own.</p>`,
      `<p>Qwen3-8B has ${s.cfg.heads} query heads, so with ${N} GPUs: ${EXPR.heads} heads each (${FORMULA.heads}). vLLM's code names the first layer ${raw(say('qkv'))} (the query, key and value matrices together, split by columns) and the output layer ${raw(say('oProj'))}.</p>`,
      `<p>The output layer takes each GPU's heads as its input rows, so it is a row split: "${say('outProj')}" Like the MLP, it leaves a partial sum on every GPU.</p>`,
    ],
    callout: { kind: 'insight', text: 'Attention splits by heads, the output layer by rows: the same column-then-row pair as the MLP.' },
    changes: [['+', `${s.qPer} heads per GPU`]], metrics: chips('inside attention', 'nothing sent', 'a partial sum'),
    scene: () => textCard('Attention on each GPU', [
      `${s.cfg.heads} heads ÷ ${N} GPUs = ${s.qPer} heads each`,
      'queries, keys, values: columns',
      'each head finished on its GPU',
      'output layer: rows, a partial sum',
    ], 'whole heads each'),
  },
  {
    short: 'One GPU', chapter: 'concept', title: 'What one GPU really holds',
    body: [
      `<p>Put sizes on it. A head here is ${s.cfg.headDim} numbers wide (${raw(say('headDim'))}). One GPU holds ${s.qPer} query heads, so ${EXPR.qCols} query columns. Its query matrix is ${fmtInt(s.cfg.hidden)} × ${sh.q} (input × output), its key and value matrices ${fmtInt(s.cfg.hidden)} × ${sh.kv} each (one head), and its output matrix ${sh.q} × ${fmtInt(s.cfg.hidden)}. Our arithmetic from the config.</p>`,
      `<p>Which columns? GPU i holds ${FORMULA.cols}. GPU ${sh.cols[1].g} has ${sh.cols[1].from} to ${fmtInt(sh.cols[1].to)}: heads ${sh.cols[1].headFrom} to ${sh.cols[1].headTo}, counting from zero. Every cut falls on a multiple of ${s.cfg.headDim}, or it would slice a head.</p>`,
      `<p>For b sequences of s tokens, the queries on one GPU have shape [b, ${s.qPer}, s, ${s.cfg.headDim}], the keys and values [b, ${s.kvPer}, s, ${s.cfg.headDim}], and the partial output [b, s, ${fmtInt(s.cfg.hidden)}]: already full width.</p>`,
      `<p>The attention kernel (the code that computes the scores) stays the same. It just gets a smaller head count (our reading). vLLM: ${raw(say('localHeads'))}. In your own code, reshape with ${s.qPer} and ${s.kvPer} heads, not ${s.cfg.heads} and ${s.cfg.kv}.</p>`,
    ],
    callout: { kind: 'tip', text: 'Use the local head count in every reshape. The input and the partial output keep the full hidden width.' },
    changes: [['+', `${sh.q} query columns per GPU`]], metrics: chips('attention weights', `${sh.q} query columns`, 'full-width output'),
    scene: () => tableCard(`One GPU of ${N}`, [['piece', 14, 'start'], ['shape', 406, 'end']], [
      ['query matrix', `${fmtInt(s.cfg.hidden)} × ${sh.q}`],
      ['key matrix', `${fmtInt(s.cfg.hidden)} × ${sh.kv}`],
      ['value matrix', `${fmtInt(s.cfg.hidden)} × ${sh.kv}`],
      ['output matrix', `${sh.q} × ${fmtInt(s.cfg.hidden)}`],
      ['partial output', `b × s × ${fmtInt(s.cfg.hidden)}`],
    ], 'narrow inside, full width out'),
  },
  {
    short: 'QKV trap', chapter: 'concept', title: 'The trap in one wide matrix',
    body: [
      `<p>vLLM keeps the query, key and value matrices side by side as one wide matrix, called QKV. Some checkpoints store it that way too. vLLM's loader has a special case for "${say('fused')}" Its example is ${raw(say('fusedModel'))}. At the sizes of Qwen3-8B it would be ${EXPR.wide} columns: all queries, then all keys, then all values.</p>`,
      `<p>Now cut it into ${N} equal bands of ${sh.band} columns. The first ${sh.onlyQ} GPUs get only queries. GPU ${mixed.g} gets ${mixed.q} query and ${mixed.k} key columns. The last one gets only values. No GPU can run a full attention head, because a head needs its query, key and value columns on the same GPU.</p>`,
      `<p>The right way: cut each of the three by head, then join each GPU's pieces, ${EXPR.joined} columns. That is the same shape as the wrong band, so a shape check passes and nothing warns you (our arithmetic). vLLM's QKV layer cuts it the right way: "${say('headDimSplit')}"</p>`,
      `<p>To catch this mistake, run one prompt on one GPU and on the group, and compare the outputs.</p>`,
    ],
    callout: { kind: 'warn', text: 'Cut queries, keys and values one by one, by head. An equal cut of the joined matrix has the right shape and the wrong contents.' },
    changes: [['-', 'no equal bands across QKV']], metrics: chips('loading weights', 'no error shown', 'cut each by head'),
    scene: () => tableCard('Columns each GPU gets', [['', 14, 'start'], ['equal bands', 230, 'end'], ['cut by head', 406, 'end']],
      sh.bands.map((b) => [`GPU ${b.g}`, bandText(b), `${sh.q} + ${sh.kv} + ${sh.kv}`]), `${sh.band} columns both ways`),
  },
  {
    short: 'Head toy', chapter: 'concept', title: 'A tiny attention, split by heads',
    body: [
      `<p>The tiny MLP showed the sum for one half of the block. Here is the same test for attention (ours): two tokens, width ${att.width}, ${ATT.heads} heads of ${ATT.headDim} numbers, ${ATT.tp} GPUs, small whole-number weights from the same generator. Each token looks at itself and at what came before it. GPU ${gpus[0]} runs heads ${att.gpuHeads[0].join(' and ')} and multiplies by its ${att.rowsEach} rows of the output matrix. GPU ${gpus[1]} does the same with heads ${att.gpuHeads[1].join(' and ')}.</p>`,
      `<p>For the first token the partial outputs are ${vec(att.parts[0][0])} and ${vec(att.parts[1][0])}, which add to ${vec(att.full[0])}. The table shows the second token, to two decimals. Both sums match the one-GPU run.</p>`,
      `<p>Why it works: the softmax (it turns scores into shares that add to one) runs inside one head, so no GPU needs another's scores. The heads meet only in the output matrix. There each output number is a sum over all heads, and a sum can be done in parts.</p>`,
      `<p>Compare with a small tolerance: computers round fractions, so another order of adding can change the last digits.</p>`,
    ],
    callout: { kind: 'insight', text: 'Heads never read each other. They meet only in the output matrix, and that meeting is a sum.' },
    changes: [['+', 'partial attention outputs add up']], metrics: chips('after attention', 'one all-reduce', 'the full output'),
    scene: () => tableCard('Second token: partial outputs', [['who', 14, 'start'], ['output', 406, 'end']], [
      ...gpus.map((g) => [`GPU ${g}`, v2(att.parts[g][1])]),
      ['sum', v2(att.sum[1])],
      ['one GPU alone', v2(att.full[1])],
    ], 'the same answer'),
  },
  {
    short: 'Two sums', chapter: 'concept', title: 'The two sums in the forward pass',
    body: [
      `<p>Put the halves together. Each half ends in a row-split layer, so each ends in a sum. vLLM's row-split layer does it itself: ${raw(say('rowAr'))}. Per block: one sum after the attention output layer, one after the MLP output layer. That is ${s.arLayer} (our reading of the two halves; the paper says it for the whole layer: "${say('two')}").</p>`,
      `<p>Across the model: ${FORMULA.ar}, ${EXPR.ar} in one forward pass. Our reading: nothing else in a block needs to cross GPUs, because the norms and the residual add work on the full vector that every GPU holds after a sum.</p>`,
      `<p>One more sits at the start: the input embedding table is split by vocabulary, so "${say('embed')}" That is outside the blocks.</p>`,
    ],
    callout: { kind: 'insight', text: 'Two halves, two row-split layers, two sums per block.' },
    changes: [['+', `${s.arForward} sums per forward pass`]], metrics: chips('end of each half', `${s.arLayer} per block`, `${s.arForward} per forward`),
    scene: () => textCard('One block, forward', [
      'attention on whole heads',
      'output layer: rows → ALL-REDUCE',
      'MLP: columns, then rows',
      'down layer: rows → ALL-REDUCE',
    ], 'two sums a block'),
  },
  {
    short: 'Backward', chapter: 'concept', title: 'Two more in the backward pass',
    body: [
      `<p>Training also runs backward, to get gradients. Megatron defines two small operators: "${say('conj')}" They are a pair.</p>`,
      `<p>Our reading of why: in the forward pass the block input is the same on every GPU, but each GPU uses a different slice of the weights on it. In the backward pass each GPU therefore holds only its own part of the gradient on that input, and the parts must be added. So the operator at the start of each half does nothing going forward and a sum going backward, and the operator at the end of each half does the reverse.</p>`,
      `<p>Count: ${s.arLayer} per block forward and ${s.arLayer} per block backward, ${s.comm4} in all; for the model ${s.arForward} forward and ${s.arBackward} backward, ${s.arBoth} (our arithmetic). Serving only runs forward, so serving has half that.</p>`,
    ],
    callout: { kind: 'tip', text: 'Training: two sums each way per block. Serving: the forward two only.' },
    changes: [['+', `${s.arBackward} more in training`]], metrics: chips('start of each half', `${s.arLayer} backward per block`, `${s.arBoth} per step`),
    scene: () => tableCard('Sums per block', [['pass', 14, 'start'], ['where', 200, 'start'], ['sums', 406, 'end']], [
      ['forward', 'end of each half', String(s.arLayer)],
      ['backward', 'start of each half', String(s.arLayer)],
      ['training total', 'per block', String(s.comm4)],
    ], 'two each way'),
  },
  {
    short: 'Weight grads', chapter: 'concept', title: 'The weight gradients stay where they are',
    body: [
      `<p>Those backward sums are for the gradient on each half's input. The gradients of the split matrices, which the optimizer uses, need none. Write a layer as Y = X W. The gradient of W is X, turned on its side, times the gradient of Y.</p>`,
      `<p>Column layer: a GPU has all of X and makes its own slice of Y, so it finishes the gradient of its own columns alone. Row layer: after the forward sum every GPU has the same Y, so the same gradient of Y, and it has its own slice of X. It finishes alone too.</p>`,
      `<p>We ran the MLP of step three backward (loss: the sum of its outputs). Put together, the two GPUs' weight gradients equal the one-GPU ones. Only the input gradient of the column layer is partial: ${vec(back.inParts[0])} + ${vec(back.inParts[1])} = ${vec(back.inFull)}.</p>`,
      `<p>So gradients and Adam states (the two running averages Adam keeps per parameter) stay cut like the weights: for these matrices, the ${s.trainBytes} bytes per parameter of lesson 3.3 are divided by the group size. The exceptions are weights copied to several GPUs that see different heads, such as Qwen3's query and key norms. Their gradients are partial and need a sum (our reading).</p>`,
    ],
    callout: { kind: 'insight', text: 'Activation gradients travel. The gradients of the split matrices do not.' },
    changes: [['-', 'no sum for split weights']], metrics: chips('split matrices', 'no weight traffic', 'states stay cut'),
    scene: () => tableCard('Backward: what each GPU has', [['gradient of', 14, 'start'], ['on one GPU', 200, 'start'], ['sum?', 406, 'end']], [
      ['column weights', 'its slice, final', 'no'],
      ['row weights', 'its slice, final', 'no'],
      ['row input', 'its slice, final', 'no'],
      ['column input', 'a partial sum', 'yes'],
    ], 'one sum per half', 3),
  },
  {
    short: 'Divide', chapter: 'concept', title: 'Why the group size must divide the heads',
    body: [
      `<p>A head cannot be cut: its queries, keys and values meet inside one attention calculation. So the ${s.cfg.heads} heads go to the GPUs whole, and the group size must divide ${s.cfg.heads}. vLLM checks it: ${raw(say('headsAssert'))}. Its helper for the other widths says: "${say('divide')}"</p>`,
      `<p>The table lists some group sizes for Qwen3-8B (our arithmetic from the config). Three GPUs fail: ${EXPR.no3} heads is not a whole number. A size larger than the head count fails too, because a GPU would get less than one head.</p>`,
      `<p>The MLP width is easier: ${fmtInt(s.cfg.inter)} has many divisors. The head count is the tighter rule, and it is the answer to the lesson's question.</p>`,
      `<p>Why not force it? With ${six.tp} GPUs, ${six.more} would hold ${six.hi} heads and ${six.less} would hold ${six.lo}, and at every sum the others would wait for the GPUs with ${six.hi}. Padding to ${six.up} heads adds work that does nothing. Dropping to ${six.down} changes the trained model. So change the group size, not the heads (our reading).</p>`,
    ],
    callout: { kind: 'warn', text: 'Whole heads only: a group size that does not divide the head count is refused.' },
    changes: [['-', `${s.tpNo.tp} GPUs not allowed`]], metrics: chips('at start-up', 'a refused size', 'whole heads'),
    scene: () => tableCard('Group sizes for Qwen3-8B', [['GPUs', 14, 'start'], ['heads each', 160, 'end'], ['MLP columns', 290, 'end'], ['allowed', 406, 'end']],
      TPS.map((tp) => { const r = rowOf(tp); return [String(tp), r.qOk ? String(r.qPer) : '-', r.mlpOk ? fmtInt(r.mlpPer) : '-', r.valid ? 'yes' : 'no']; }), 'whole heads only'),
  },
  {
    short: 'KV heads', chapter: 'concept', title: 'Fewer key and value heads than GPUs',
    body: [
      `<p>Qwen3-8B has ${s.cfg.kv} key and value heads for ${s.cfg.heads} query heads: ${s.headsPerKv} query heads share each one (grouped-query attention, covered in Track 2). The key and value heads obey a second rule in vLLM. When there are enough of them: "${say('kvSplit')}" When there are not: "${say('kvRep')}" with the check ${raw(say('kvRepAssert'))}.</p>`,
      `<p>So up to ${CFG.kv} GPUs, each holds ${CFG.kv} ÷ GPUs key and value heads (${s.kvPer} at ${N}). Beyond that, each GPU still needs one, so GPUs share: at ${s.tp16.tp} GPUs, ${EXPR.kvRep} GPUs hold a copy of each. The copies cost memory for the saved keys and values (the KV cache; Track 2). Our reading: this is why very wide groups pay less than you might hope.</p>`,
      `<p>An allowed size can still waste work, because of the attention kernel. vLLM's recipe for DeepSeek-V3.2 says, for Hopper GPUs (such as the H100) and the newer Blackwell ones, to "${say('ds32Avoid')}" (-tp is the group size; FlashMLA-Sparse is the attention kernel.) That model has ${s.ds32.heads} heads, so ${EXPR.ds32} per GPU: "${say('ds32Pad')}" The code in v0.34.0 says why: "${say('ds32Code')}" (h_q is the number of query heads on the GPU).</p>`,
      `<p>The recipe prefers a group of one or two GPUs there, "${say('ds32Prefer')}" (a rank is one GPU of the group). So check the recipe for your model as well as the division.</p>`,
    ],
    callout: { kind: 'tip', text: 'Past the key and value head count, those heads are copied, not split.' },
    changes: [['~', `${s.tp16.replicas} copies at ${s.tp16.tp} GPUs`]], metrics: chips('key and value heads', `${s.tp16.replicas} copies at ${s.tp16.tp}`, 'more cache'),
    scene: () => tableCard('Key and value heads per GPU', [['GPUs', 14, 'start'], ['each', 200, 'end'], ['copies', 406, 'end']],
      [1, 2, 4, 8, 16, 32].map((tp) => { const r = rowOf(tp); return [String(tp), String(r.kvPer), String(r.replicas)]; }), 'split, then copied', 3),
  },
  {
    short: 'Cost', chapter: 'concept', title: 'What each sum costs',
    body: [
      `<p>Each sum moves one hidden vector per token: ${FORMULA.tensor}. For a step of one token that is ${fmtInt(t1.tensor)} bytes; for a prefill chunk of ${fmtInt(t2.t)} tokens (our choice), ${fmtMB(t2.tensor)}. The ring sends ${f3(s.fr)} times that per GPU (${EXPR.ring}; lesson 4.2).</p>`,
      `<p>At our round number of ${LINK_GBPS} GB/s (not a hardware figure; lesson 4.1), the bandwidth-only time is ${fmtUs(t1.secs)} for one token and ${fmtUs(t2.secs, 1)} for the chunk. Times ${s.arForward} sums: ${fmtUs(t1.secsAll)} and ${fmtMs(t2.secsAll)} per forward pass (our arithmetic).</p>`,
      `<p>Our reading: for one token the bytes are tiny, so the time is set by the cost of starting ${s.arForward} separate sums, not by bandwidth. Lesson 4.4 puts numbers on that. This is why tensor parallel wants fast links: the sums sit on the critical path, every layer. vLLM's docs: "${say('noNvlink')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'These are bounds from a formula with our link speed, not measurements. Start-up cost is left out.' },
    changes: [['+', `${fmtMs(t2.secsAll)} of sending per chunk`]], metrics: chips('every layer, twice', `${fmtMs(t2.secsAll)} per chunk`, 'on the critical path'),
    scene: () => barsCard(`Sending time per forward pass`, [
      { label: 'one token', v: t1.secsAll, text: fmtUs(t1.secsAll), color: COL.hit },
      { label: 'chunk', v: t2.secsAll, text: fmtMs(t2.secsAll), color: COL.changed },
    ], 'bytes grow with tokens'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'What to remember',
    body: [
      `<p>A block splits in two halves, each a column split then a row split. Inside a half nothing crosses GPUs. At the end of each half the partial sums are added by an all-reduce: ${s.arLayer} per block, ${s.arForward} per forward pass of Qwen3-8B, and ${s.arBackward} more going backward when training.</p>`,
      `<p>The group size must divide the query head count (${s.cfg.heads}), because heads stay whole. Key and value heads split while there are enough of them and are copied after that. The MLP width, ${fmtInt(s.cfg.inter)}, divides easily.</p>`,
      `<p>Each sum is a hidden vector per token, so bytes grow with the step's tokens and the sums sit on the critical path. Next: cutting a model by layers instead, with pipeline stages (lesson 4.7).</p>`,
    ],
    callout: { kind: 'tip', text: 'Two sums per block; the group size must divide the heads; copy key and value heads past their count.' },
    changes: [['+', `${s.arForward} sums per forward pass`]], metrics: chips('every block', `${s.arLayer} sums forward`, 'heads stay whole'),
    scene: () => textCard('Tensor parallel in a block', [
      'columns then rows, per half',
      'a sum at the end of each half',
      'group size divides the heads',
      'key and value heads: split, then copied',
    ], 'two sums, whole heads'),
  },
];

export const lesson = {
  id: 't4-tensor-parallel-block', number: '4.6', track: 'Track 4: Many GPUs', section: 'Lessons',
  title: 'Tensor parallel in a block',
  summary: 'Why a transformer block needs two all-reduces in the forward pass and two more going backward, and why the group size must divide the head count, shown on Qwen3-8B and a tiny split MLP.',
  minutes: 18, // reading time: my estimate, the one number not computed
  level: 'Intermediate', nextLesson: '4.7 Pipeline stages', nextHref: '#/4.7/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'Split the MLP: columns, then rows', step: 2 },
    { text: 'Split attention by heads', step: 5 },
    { text: 'Count the sums, forward and backward', step: 10 },
    { text: 'Why the group size must divide the heads', step: 12 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t4-tensor-parallel-block.py', import.meta.url), 'Which group sizes Qwen3-8B allows, the sum count and size per forward pass, a tiny MLP and a tiny attention split over two GPUs, what each GPU holds, and the gradients of the MLP. Change the group size or the seed and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t4-tensor-parallel-block/math.js'),
  },
};
