// Lesson 9.2: hooks. Every fact comes from ./math.js; no number is typed here
// (tests/check-t9-hooks.mjs fails if one is).
import {
  story, quiz, say, EXPR, FORMULA, CMD, NET, GPT2, BILL, TORCH, SOURCES, CHECKED, WORK, DEEPER, fmtInt, fmtMB, fmtKB, fmtGB, fmtTB,
} from './math.js';
import { codeCell, quizBox, sourcesBox, workBox, deeperBox } from '../../js/extras.js';
import { textCard, tableCard, barsCard, COL } from '../prefix/lesson.js';

const s = story(), t = s.t, b = s.b;
const metric = (v, sub) => ({ v, tone: '', sub });
const esc = (x) => String(x).replace(/&/g, '&amp;').replace(/</g, '&lt;');
const code = (k) => `<code>${esc(say(k))}</code>`;
const raw = (x) => `<code>${esc(x)}</code>`;
const chips = (where, cost, result) => ({ where: metric(where, 'where it happens'), cost: metric(cost, 'what it costs'), result: metric(result, 'what you get') });

const steps = [
  {
    short: 'The wall', chapter: 'problem', title: 'You can see the answer, not the middle',
    body: [
      `<p>A trained network is a stack of layers. You give it text and get a result. To ask "what did layer seven hold, and what if it held something else?" you need the value in the middle, and a way to change it.</p>`,
      `<p>You could copy the model's code and add print lines, then edit again for the next question. That is slow, and easy to get wrong in someone else's code. PyTorch has a built-in way in: the <b>hook</b>, a function you hand to a layer that PyTorch calls for you.</p>`,
      `<p>This lesson builds the idea on a tiny network you can check by hand, using the same call rules as PyTorch ${TORCH}, then does the memory sum for saving layers of GPT-2. We ran no real GPT-2 here. Which question each method of looking inside answers is lesson 9.1; the tool that wraps all this is lesson 9.3.</p>`,
    ],
    callout: { kind: 'insight', text: 'A hook lets you read or replace a value inside a model without editing the model.' },
    changes: [['+', 'a way into the middle']], metrics: chips('inside a model', 'a small function', 'read and replace'),
    scene: () => textCard('Without a hook', [
      'input goes in',
      'layers run, hidden from you',
      'only the final output comes out',
      'a hook adds a window in the middle',
    ], 'see the middle'),
  },
  {
    short: 'What a hook is', chapter: 'concept', title: 'A function PyTorch calls around a layer',
    body: [
      `<p>In PyTorch every layer is a <b>module</b>. You register a hook on a module, and PyTorch calls it for you at a fixed moment. The two you need first: a <b>forward hook</b>, which runs after the layer has its output ("${say('fwdWhen')}"), and a <b>forward pre-hook</b>, which runs before the layer ("${say('preWhen')}").</p>`,
      `<p>A third kind, the <b>backward hook</b>, watches the gradients (the signals used in training, which say how the loss changes with each value) on the way back. We touch it only near the end.</p>`,
      `<p>You write the function; the signature is fixed: ${raw(CMD.hookSig)} for a forward hook and ${raw(CMD.preSig)} for a pre-hook. Registering is ${raw(CMD.fwdHook)}, and it returns a handle, which matters later.</p>`,
    ],
    callout: { kind: 'tip', text: 'Forward hook: after the layer, sees its output. Pre-hook: before the layer, sees its input.' },
    changes: [['+', 'hook after the layer'], ['+', 'pre-hook before it']], metrics: chips('on one module', 'one function', 'called for you'),
    scene: () => textCard('One layer, in call order', [
      'pre-hook(module, args)',
      'the layer\'s own forward code',
      'forward hook(module, args, output)',
      'the result goes to the next layer',
    ], 'before and after'),
  },
  {
    short: 'The toy', chapter: 'concept', title: 'Our small network',
    body: [
      `<p>To see every number, we use a toy: three layers named l1, l2 and l3, each ${NET.width} numbers wide, with whole-number weights from the same seeded random generator in JavaScript and Python. l1 and l2 end in a rule that turns negatives into zero (ReLU). A skip carries l1's output around l2 and adds it back, as a residual connection does in a transformer. The add is plain code, not a module (our toy's design, to make a point near the end).</p>`,
      `<p>Two inputs: a clean one ${raw(EXPR.cleanIn)} and a corrupt one ${raw(EXPR.corruptIn)}. They give outputs ${raw(EXPR.clean)} and ${raw(EXPR.corrupt)}, which differ by ${t.baseGap} (the sum of the gaps, our arithmetic). The Python cell below runs all of this.</p>`,
      `<p>The toy copies PyTorch's rules for when a hook runs and what its return value does (from ${raw('module.py')}, ${TORCH}). It is not PyTorch, and nothing here ran on a GPU.</p>`,
    ],
    callout: { kind: 'tip', text: 'A toy you can check by hand is the best place to learn what a hook does.' },
    changes: [['+', 'three layers and a skip']], metrics: chips('toy network', 'whole numbers', 'checkable by hand'),
    scene: () => tableCard('Clean input through the toy', [['step', 14, 'start'], ['value', 406, 'end']], [
      ['input', EXPR.cleanIn],
      ['l1 output', EXPR.l1],
      ['l2 output', EXPR.l2],
      ['l3 output', EXPR.clean],
    ], 'three layers and a skip', 3),
  },
  {
    short: 'Read', chapter: 'concept', title: 'Read: save the output, return nothing',
    body: [
      `<p>The simplest hook saves what it is shown. On each layer we register a forward hook that copies the output into a dictionary and returns nothing. After one run on the clean input the dictionary holds l1 ${raw(EXPR.l1)}, l2 ${raw(EXPR.l2)}, l3 ${raw(EXPR.l3)}.</p>`,
      `<p>The signature is ${raw(say('fwdSig'))}. "None" means: leave the output alone. PyTorch's code does the check in two lines: ${code('codeReplace')} then ${code('codeSet')}. So a hook that only saves changes nothing, and the final output is the same ${raw(EXPR.clean)} with or without it. Our toy ran that check and it held.</p>`,
      `<p>A library's hidden states are the saved output of each layer; this is the same idea, written by hand (our reading).</p>`,
    ],
    callout: { kind: 'insight', text: 'A hook that returns nothing is a read-only window.' },
    changes: [['+', 'saved outputs, model unchanged']], metrics: chips('forward hook', 'a dictionary entry', 'every layer\'s output'),
    scene: () => tableCard('What the saving hooks hold', [['layer', 14, 'start'], ['output', 406, 'end']], [
      ['l1', EXPR.l1], ['l2', EXPR.l2], ['l3', EXPR.l3],
    ], 'read, change nothing', 1),
  },
  {
    short: 'A tuple', chapter: 'concept', title: 'The input is a tuple, not a vector',
    body: [
      `<p>A hook gets <code>args</code>, and <code>args</code> is a <b>tuple</b> (a fixed list) of everything passed to the layer. A layer called with one vector gets a tuple holding one vector. Our pre-hook on l2 saw ${t.argsLen} item; that item had ${t.argLen} numbers. A hook that treats <code>args</code> itself as the vector gets the wrong thing.</p>`,
      `<p>A pre-hook may also change the input. PyTorch's docs: "${say('preWrap')}" Keyword arguments are left out unless you ask: "${say('fwdKw')}" PyTorch has a flag, <code>with_kwargs</code>, for that.</p>`,
      `<p>The forward hook is the same: it gets the input tuple and the output. Changing the input there does nothing, because the layer has already run (the docs say so in the same place).</p>`,
    ],
    callout: { kind: 'warn', text: 'Read the first input as args[0]; treating args as the vector is the commonest first bug.' },
    changes: [['~', 'args is a tuple']], metrics: chips('pre-hook', `${t.argsLen} item, ${t.argLen} numbers`, 'args[0] is the input'),
    scene: () => textCard('What the pre-hook on l2 saw', [
      `items in args: ${t.argsLen}`,
      `numbers in args[0]: ${t.argLen}`,
      'args itself is not the vector',
    ], 'args is a tuple'),
  },
  {
    short: 'Replace', chapter: 'concept', title: 'Replace: return a value',
    body: [
      `<p>Now return something. PyTorch: "${say('fwdModify')}" The value you return takes the place of the layer's output, and every later layer sees it. Nothing in the model's code changes.</p>`,
      `<p>Two replacements on our toy, both on l2's output, both run on the clean input. <b>Zero it</b>: the final output moves from ${raw(EXPR.clean)} to ${raw(EXPR.zero)}, a change of ${t.zeroGap}. <b>Patch it</b>: save l2's output from the corrupt run, ${raw(EXPR.saved)}, and put it into the clean run. The final output becomes ${raw(EXPR.patch)}: ${t.patchFromClean} away from the clean output and ${t.patchFromCorrupt} away from the corrupt one, while those two are ${t.baseGap} apart. (Our arithmetic.)</p>`,
      `<p>It does not become the corrupt output, because the skip still carries the clean l1 output past l2. A hook on one module changes only that module's output. Which replacement value to use (zero, an average, a copy from another run) changes the answer; that is lessons 9.13 and 9.14.</p>`,
    ],
    callout: { kind: 'warn', text: 'A big change after a replacement says this value matters for this input; it does not say it is the whole story.' },
    changes: [['~', 'l2 output replaced'], ['+', 'later layers see the new value']], metrics: chips('forward hook', 'return the new value', `zero moved it ${t.zeroGap}`),
    scene: () => barsCard('Output change from the clean run', [
      { label: 'zero l2', v: t.zeroGap, text: String(t.zeroGap), color: COL.changed },
      { label: 'patch l2', v: t.patchFromClean, text: String(t.patchFromClean), color: COL.mixed },
      { label: 'corrupt input', v: t.baseGap, text: String(t.baseGap), color: COL.own },
    ], 'return a value, replace it'),
  },
  {
    short: 'Order', chapter: 'concept', title: 'Two hooks on one layer: order matters',
    body: [
      `<p>Hooks on one layer run in the order you added them, and each gets the result of the one before. PyTorch: "${say('fwdOrder')}" module (a new hook goes last unless you say otherwise). Add a zeroing hook, then a saving hook, and the saver holds ${raw(EXPR.afterZero)}, not the layer's real output. You saved your own edit.</p>`,
      `<p>To save the real output, put the saver first: "${say('fwdPrepend')}" Prepend means "put this hook first"; the flag is ${raw(CMD.prepend)}. Our toy then saved ${raw(EXPR.beforeZero)}, the true l2 output from the reading step, and the zeroing hook still ran after it.</p>`,
    ],
    callout: { kind: 'tip', text: 'Savers go first (prepend), editors after; or keep one hook per layer.' },
    changes: [['~', 'hooks chain, each sees the last one\'s result']], metrics: chips('same layer', 'registration order', 'saver sees edits'),
    scene: () => tableCard('What a saving hook holds', [['position', 14, 'start'], ['saved', 406, 'end']], [
      ['after zeroing hook', EXPR.afterZero],
      ['prepend', EXPR.beforeZero],
    ], 'the saver\'s place decides', 1),
  },
  {
    short: 'Handles', chapter: 'concept', title: 'Registering returns a handle; remove it',
    body: [
      `<p>A hook stays on the module until you take it off, and runs on every later call. Registering gives back a handle. PyTorch's code describes it as "${say('handle')}"</p>`,
      `<p>Our toy shows the pile-up. A hook appended each layer output to a list. After ${NET.runs} runs the list held ${t.leakNoRemove} entries. We called ${raw(CMD.remove)} and ran ${NET.runs} more times: still ${t.leakAfterRemove}, and ${t.hooksLeft} hooks left on the module. A hook left on keeps growing the list, and a hook left on with an edit keeps editing, in every later experiment, including ones where you forgot it was there.</p>`,
      `<p>The safe habit is a block that removes the hooks when it ends, even if the code in it fails (a context manager, in Python's words).</p>`,
    ],
    callout: { kind: 'warn', text: 'Keep every handle and remove it. A forgotten hook silently changes later runs.' },
    changes: [['+', 'handle returned'], ['-', 'hook removed']], metrics: chips('after registering', 'one call to remove', `${t.hooksLeft} hooks left`),
    scene: () => tableCard('The saving hook, run by run', [['moment', 14, 'start'], ['entries', 406, 'end']], [
      [`after ${NET.runs} runs`, String(t.leakNoRemove)],
      [`remove, ${NET.runs} more runs`, String(t.leakAfterRemove)],
    ], 'remove what you add', 1),
  },
  {
    short: 'The bill', chapter: 'concept', title: 'Saving layers costs memory',
    body: [
      `<p>Saving an output means keeping a tensor (a block of numbers) alive. For one layer the size is batch × tokens × width × bytes; times the layer count for all of them. Take GPT-2 small: width ${fmtInt(GPT2.width)}, ${GPT2.layers} layers, texts up to ${fmtInt(GPT2.ctx)} tokens, all from its config file. Our choices: a batch of ${BILL.batch} texts, float32 (${BILL.fp32} bytes per number).</p>`,
      `<p>One layer: ${EXPR.row} = ${fmtInt(b.layerB)} bytes, ${fmtMB(b.layerB)}. All ${GPT2.layers} layers for one pass: ${EXPR.all} = ${fmtMB(b.allB)}. Keep those for ${fmtInt(BILL.passes)} passes without clearing and the pile is ${EXPR.kept} = ${fmtGB(b.kept)}. (Our arithmetic, one saved output per layer; decimal units.) A saving hook that never clears is a slow memory leak.</p>`,
    ],
    callout: { kind: 'insight', text: 'Memory for saved layers is batch × tokens × width × bytes × layers, per pass kept.' },
    changes: [['+', `${fmtMB(b.allB)} per pass`]], metrics: chips('GPT-2 small, batch', fmtMB(b.allB), `${fmtGB(b.kept)} if kept`),
    scene: () => tableCard('Saved layer outputs (our arithmetic)', [['kept', 14, 'start'], ['size', 406, 'end']], [
      ['one layer', fmtMB(b.layerB)],
      [`all ${GPT2.layers} layers`, fmtMB(b.allB)],
      [`${fmtInt(BILL.passes)} passes`, fmtGB(b.kept)],
    ], 'the pile grows each pass', 2),
  },
  {
    short: 'Cut it', chapter: 'concept', title: 'Save less',
    body: [
      `<p>You can shrink the sum by changing one factor at a time. Save fewer layers: the layers factor. Save fewer positions: if you only need the last token, the tokens factor drops from ${fmtInt(GPT2.ctx)} to one, ${fmtKB(b.last)} per pass for all layers instead of ${fmtMB(b.allB)}. Save fewer bytes: float16 is ${BILL.fp16} bytes a number instead of ${BILL.fp32}, half the size.</p>`,
      `<p>For ${fmtInt(BILL.passes)} passes kept: ${fmtGB(b.kept)} at float32, ${fmtGB(b.halfKept)} at float16, ${fmtGB(b.lastKept)} with the last position only. float16 numbers are rounded more coarsely, so check that the result you care about does not move. A fourth way is to save a summary (a mean per layer) instead of the values.</p>`,
    ],
    callout: { kind: 'tip', text: 'Decide what you will look at first, then save only that.' },
    changes: [['-', 'fewer positions'], ['-', 'fewer bytes']], metrics: chips('before saving', 'pick the factor', `${fmtGB(b.lastKept)} last position`),
    scene: () => barsCard('Kept for all passes (our arithmetic)', [
      { label: 'float32, all', v: b.kept, text: fmtGB(b.kept), color: COL.changed },
      { label: 'float16, all', v: b.halfKept, text: fmtGB(b.halfKept), color: COL.mixed },
      { label: 'last position', v: b.lastKept, text: fmtGB(b.lastKept), color: COL.hit },
    ], 'cut a factor'),
  },
  {
    short: 'Limits', chapter: 'concept', title: 'What a forward hook cannot reach',
    body: [
      `<p>A hook sits on a module. In our toy the skip add is plain code, so no hook sees the sum of l1's output and l2's output; you see the two parts, not the sum. The same holds in a real transformer for anything computed inside a layer's code without being its own module, such as the attention scores (our reading of how the hook is attached). Tools that wrap those values as hook points exist for this reason (lesson 9.3).</p>`,
      `<p>Libraries also give a no-hook route. Hugging Face says what you miss without the flags: "${say('hfNoHidden')}" And take care with the last hidden state: "${say('hfLast')}"</p>`,
      `<p>Backward hooks see gradients: ${raw(say('backSig'))}. The older backward hook is deprecated (still there, but not advised). PyTorch's code says "${say('oldBack')}" so use ${raw(CMD.fullBack)}. PyTorch also warns: "${say('backInplace')}"</p>`,
    ],
    callout: { kind: 'warn', text: 'A hook only reaches a module\'s input and output; check the value you want is one of them.' },
    changes: [['~', 'hooks reach modules only']], metrics: chips('module boundary', 'know the edge', 'built-in outputs help'),
    scene: () => textCard('Where a hook can look', [
      'a module\'s input: pre-hook',
      'a module\'s output: forward hook',
      'a gradient: backward hook',
      'inside plain code: no hook',
    ], 'modules, not code'),
  },
  {
    short: 'Checklist', chapter: 'result', title: 'Read, write, clean up',
    body: [
      `<p>Read: a forward hook that saves the output and returns nothing. Write: return the new value, with the right shape. Clean up: keep the handle and remove it. Order: savers first. Memory: ${FORMULA.bill}, worked out before the first run.</p>`,
      `<p>What a replacement tells you is limited: it shows a value matters for one input, not that it is the whole explanation. The next lessons build on this: a tool that records every layer in one pass (9.3), and the replacement choices themselves (9.13, 9.14).</p>`,
      `<p>Next: TransformerLens, which gives names and shapes to every value.</p>`,
    ],
    callout: { kind: 'tip', text: 'Save, replace, remove: and work out the memory first.' },
    changes: [['+', 'read'], ['+', 'replace'], ['-', 'remove']], metrics: chips('any module', 'one function', 'no model edits'),
    scene: () => textCard('Hooks in four lines', [
      'read: save the output, return nothing',
      'write: return the new value',
      'order: savers first',
      'clean up: remove the handle',
    ], 'read, write, clean up'),
  },
];

export const lesson = {
  id: 't9-hooks', number: '9.2', track: 'Track 9: Interpretability', section: 'Lessons',
  title: 'Hooks',
  summary: `How to read or replace the value of any layer in a PyTorch model without editing it, shown on a toy network with PyTorch ${TORCH}'s hook rules, and what saving layers costs in memory.`,
  minutes: 14, // reading time: my estimate, the one number not computed
  level: 'Foundations', nextLesson: '9.3 TransformerLens', nextHref: '#/9.3/1',
  metrics: [{ key: 'where', label: 'Where' }, { key: 'cost', label: 'Costs' }, { key: 'result', label: 'Gives' }],
  legend: [],
  goals: [
    { text: 'What a hook is and which kinds exist', step: 2 },
    { text: 'Read and replace a layer\'s output', step: 6 },
    { text: 'Order and removal of hooks', step: 8 },
    { text: 'What saved layers cost in memory', step: 10 },
  ],
  steps,
  extras: {
    atwork: (el) => workBox(el, WORK),
    deeper: (el) => deeperBox(el, DEEPER),
    code: (el) => codeCell(el, new URL('./t9-hooks.py', import.meta.url), 'A toy network with PyTorch\'s hook rules: read, replace, patch, order and remove, then the memory sum for saved GPT-2 layers. Change the weights, the inputs or the batch and run it again.'),
    quiz: (el) => quizBox(el, quiz()),
    sources: (el) => sourcesBox(el, SOURCES, CHECKED, 'lessons/t9-hooks/math.js'),
  },
};
