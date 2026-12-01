// Lesson 9.2, "Hooks": the single source of truth for every fact and number.
// Facts: sources/t9-hooks/ (README.txt says how each file was saved). Our toy network and its hook rules copy the
// rules in PyTorch's module.py (v2.9.1); tests/check-t9-hooks.mjs finds every quote below in its saved file.
import { fmtInt } from '../chunking/math.js';

export { fmtInt };
export const CHECKED = '1 Dec 2026';
export const TORCH = 'v2.9.1';
export const RNG = { mul: 48271, mod: 2147483647 };   // Park-Miller, the same in the Python cell

// ---- the toy: a small network with three layers and a skip, built from whole numbers so JS and Python agree exactly ----
export const NET = { width: 4, seed: 3, spread: 7, shift: 3, clean: [2, -1, 3, 1], corrupt: [-1, 3, 1, 2], runs: 5 };
function weights() {
  let x = NET.seed;
  return [0, 1, 2].map(() => Array.from({ length: NET.width }, () => Array.from({ length: NET.width }, () => { x = (x * RNG.mul) % RNG.mod; return (x % NET.spread) - NET.shift; })));
}
export const W = weights();
const matvec = (M, v) => M.map((row) => row.reduce((a, w, i) => a + w * v[i], 0));
const relu = (v) => v.map((a) => Math.max(0, a));

// A tuple (what PyTorch passes as `args`) and a handle that removes its hook.
export class Tup { constructor(...items) { this.items = items; } }
class Handle { constructor(list, hook) { this.list = list; this.hook = hook; } remove() { const i = this.list.indexOf(this.hook); if (i >= 0) this.list.splice(i, 1); } }
// One module, with the call rules of torch.nn.Module: pre-hooks, forward, then forward hooks; a hook that returns something replaces the value.
export class Mod {
  constructor(name, forward) { this.name = name; this.forward = forward; this.pre = []; this.post = []; }
  addPre(hook, prepend = false) { prepend ? this.pre.unshift(hook) : this.pre.push(hook); return new Handle(this.pre, hook); }
  addPost(hook, prepend = false) { prepend ? this.post.unshift(hook) : this.post.push(hook); return new Handle(this.post, hook); }
  call(x) {
    let args = [x];
    for (const h of [...this.pre]) { const r = h(this, args); if (r !== undefined) args = r instanceof Tup ? r.items : [r]; }
    let out = this.forward(...args);
    for (const h of [...this.post]) { const r = h(this, args, out); if (r !== undefined) out = r; }
    return out;
  }
}
export function build() {
  const l1 = new Mod('l1', (x) => relu(matvec(W[0], x)));
  const l2 = new Mod('l2', (x) => relu(matvec(W[1], x)));
  const l3 = new Mod('l3', (x) => matvec(W[2], x));
  const run = (x) => { const h1 = l1.call(x); const d = l2.call(h1); return l3.call(h1.map((a, i) => a + d[i])); };   // the skip add is plain code, not a module
  return { l1, l2, l3, run, mods: [l1, l2, l3] };
}
const l1d = (a, b) => a.reduce((s, v, i) => s + Math.abs(v - b[i]), 0);
export const vec = (v) => `[${v.join(', ')}]`;
const py = (b) => (b ? 'True' : 'False');

let memo;
export function toy() {
  if (memo) return memo;
  const r = {};
  let m = build();
  r.clean = m.run(NET.clean); r.corrupt = m.run(NET.corrupt);
  r.baseGap = l1d(r.clean, r.corrupt);
  // read: one hook per layer saves the output and returns nothing
  m = build(); const cache = {};
  m.mods.forEach((mod) => mod.addPost((self, args, out) => { cache[self.name] = out; }));
  const yRead = m.run(NET.clean);
  r.cache = cache; r.readSame = vec(yRead) === vec(r.clean);
  // the input is a tuple of arguments
  m = build(); let seen;
  m.l2.addPre((self, args) => { seen = args; });
  m.run(NET.clean);
  r.argsLen = seen.length; r.argLen = seen[0].length;
  // replace: zero the output of l2
  m = build(); m.l2.addPost(() => [0, 0, 0, 0]);
  r.zero = m.run(NET.clean); r.zeroGap = l1d(r.zero, r.clean);
  // patch: copy l2's output from the corrupt run into the clean run
  m = build(); let saved; const hs = m.l2.addPost((self, args, out) => { saved = out; });
  m.run(NET.corrupt); hs.remove();
  m.l2.addPost(() => saved);
  r.saved = saved; r.patch = m.run(NET.clean); r.patchFromClean = l1d(r.patch, r.clean); r.patchFromCorrupt = l1d(r.patch, r.corrupt);
  // order: a zeroing hook, then a capturing hook; with prepend the capture comes first
  m = build(); let after;
  m.l2.addPost(() => [0, 0, 0, 0]); m.l2.addPost((self, args, out) => { after = out; });
  m.run(NET.clean); r.afterZero = after;
  m = build(); let before;
  m.l2.addPost(() => [0, 0, 0, 0]); m.l2.addPost((self, args, out) => { before = out; }, true);
  m.run(NET.clean); r.beforeZero = before;
  // forgetting the handle: a hook that appends to a list on every run
  m = build(); const keep = []; const h = m.l2.addPost((self, args, out) => { keep.push(out); });
  for (let i = 0; i < NET.runs; i++) m.run(NET.clean);
  r.leakNoRemove = keep.length;
  h.remove(); for (let i = 0; i < NET.runs; i++) m.run(NET.clean);
  r.leakAfterRemove = keep.length; r.hooksLeft = m.l2.post.length;
  return (memo = r);
}

// ---- the cache bill, on GPT-2 small (config.json: width, layers, longest text) ----
export const GPT2 = { width: 768, layers: 12, ctx: 1024 };
export const BILL = { batch: 8, fp32: 4, fp16: 2, passes: 1000 };
export function bill() {
  const row = BILL.batch * GPT2.ctx * GPT2.width;          // numbers in one saved layer output
  const layerB = row * BILL.fp32, allB = layerB * GPT2.layers;
  return {
    row, layerB, allB, kept: allB * BILL.passes, half: allB * BILL.fp16 / BILL.fp32, last: allB / GPT2.ctx,
    lastKept: (allB / GPT2.ctx) * BILL.passes, halfKept: (allB / 2) * BILL.passes,
  };
}
export const fmtMB = (b) => `${(b / 1e6).toFixed(2)} MB`;
export const fmtKB = (b) => `${(b / 1e3).toFixed(1)} KB`;
export const fmtGB = (b) => `${(b / 1e9).toFixed(2)} GB`;
export const fmtTB = (b) => `${(b / 1e12).toFixed(2)} TB`;

export function story() { return { t: toy(), b: bill(), width: NET.width }; }

// The lines the Python cell prints (the test compares them).
export function pyLines() {
  const t = toy(), b = bill(), c = t.cache;
  return [
    `clean input ${vec(NET.clean)} gives ${vec(t.clean)}; corrupt input ${vec(NET.corrupt)} gives ${vec(t.corrupt)}; they differ by ${t.baseGap}`,
    `read: l1 ${vec(c.l1)}, l2 ${vec(c.l2)}, l3 ${vec(c.l3)}; output unchanged: ${py(t.readSame)}`,
    `pre-hook on l2: len(args) = ${t.argsLen}, len(args[0]) = ${t.argLen}`,
    `replace: zero l2 gives ${vec(t.zero)}, moved by ${t.zeroGap}`,
    `patch: l2 from the corrupt run ${vec(t.saved)} gives ${vec(t.patch)}, ${t.patchFromClean} from clean and ${t.patchFromCorrupt} from corrupt`,
    `order: a capture after the zeroing hook sees ${vec(t.afterZero)}; with prepend it sees ${vec(t.beforeZero)}`,
    `handles: ${t.leakNoRemove} entries after ${NET.runs} runs; ${t.leakAfterRemove} after remove and ${NET.runs} more runs; hooks left ${t.hooksLeft}`,
    `bill: ${fmtInt(b.row)} numbers = ${fmtInt(b.layerB)} bytes per layer, ${fmtInt(b.allB)} bytes for ${GPT2.layers} layers per pass`,
    `kept for ${fmtInt(BILL.passes)} passes: ${fmtGB(b.kept)}; float16 ${fmtGB(b.halfKept)}; last position only ${fmtGB(b.lastKept)}`,
  ];
}

// ---- formatting and strings that hold digits ----
export const CMD = {
  fwdHook: 'module.register_forward_hook(hook)', preHook: 'module.register_forward_pre_hook(hook)', fullBack: 'register_full_backward_hook',
  remove: 'handle.remove()', hidden: 'output_hidden_states=True', prepend: 'prepend=True', hookSig: 'hook(module, args, output)', preSig: 'hook(module, args)',
};
export const EXPR = {
  cleanIn: vec(NET.clean), corruptIn: vec(NET.corrupt), clean: vec(toy().clean), corrupt: vec(toy().corrupt),
  l1: vec(toy().cache.l1), l2: vec(toy().cache.l2), l3: vec(toy().cache.l3),
  zero: vec(toy().zero), saved: vec(toy().saved), patch: vec(toy().patch), afterZero: vec(toy().afterZero), beforeZero: vec(toy().beforeZero),
  row: `${BILL.batch} × ${fmtInt(GPT2.ctx)} × ${fmtInt(GPT2.width)} × ${BILL.fp32} bytes`,
  all: `${fmtInt(bill().layerB)} bytes × ${GPT2.layers} layers`,
  kept: `${fmtMB(bill().allB)} × ${fmtInt(BILL.passes)} passes`,
};
export const FORMULA = { bill: 'batch × tokens × width × bytes × layers' };

// ---- quotes: [text, file under sources/] ----
const D = 't9-hooks/', MOD = D + 'torch-v2.9.1-nn-modules-module.py';
export const Q = {
  fwdWhen: ['The hook will be called every time after :func:`forward` has computed an output.', MOD],
  fwdSig: ['hook(module, args, output) -> None or modified output', MOD],
  fwdModify: ['The hook can modify the output.', MOD],
  fwdOrder: ['the provided ``hook`` will be fired after all existing ``forward`` hooks on this', MOD],
  fwdPrepend: ['If ``True``, the provided ``hook`` will be fired before all existing ``forward`` hooks', MOD],
  fwdKw: ["Keyword arguments won't be passed to the hooks and only to the ``forward``.", MOD],
  preWhen: ['The hook will be called every time before :func:`forward` is invoked.', MOD],
  preSig: ['hook(module, args) -> None or modified input', MOD],
  preWrap: ['We will wrap the value into a tuple if a single value is returned (unless that value is already a tuple).', MOD],
  handle: ['a handle that can be used to remove the added hook by calling ``handle.remove()``', MOD],
  codeReplace: ['if hook_result is not None:', MOD],
  codeSet: ['result = hook_result', MOD],
  backSig: ['hook(module, grad_input, grad_output) -> tuple(Tensor) or None', MOD],
  backInplace: ['Modifying inputs or outputs inplace is not allowed when using backward hooks and will raise an error.', MOD],
  oldBack: ['This function is deprecated in favor of :meth:`~torch.nn.Module.register_full_backward_hook`', MOD],
  hfNoHidden: ["we don't have `hidden_states` and `attentions` because we didn't pass `output_hidden_states=True` or `output_attentions=True`.", D + 'transformers-v4.57.0-main_classes-output.md'],
  hfLast: ['you may expect the `outputs.hidden_states[-1]` to match `outputs.last_hidden_state` exactly. However, this is not always the case.', D + 'transformers-v4.57.0-main_classes-output.md'],
  width: ['"n_embd": 768,', D + 'gpt2-config.json'],
  layers: ['"n_layer": 12,', D + 'gpt2-config.json'],
  ctx: ['"n_ctx": 1024,', D + 'gpt2-config.json'],
};
export const say = (k) => Q[k][0];

const GT = `https://github.com/pytorch/pytorch/blob/${TORCH}/torch/nn/modules/module.py`;
export const SOURCES = {
  torchModule: { label: `PyTorch ${TORCH}: torch/nn/modules/module.py (the hook methods and the module call)`, url: GT },
  hfOutput: { label: 'Hugging Face Transformers v4.57.0 docs: model outputs', url: 'https://github.com/huggingface/transformers/blob/v4.57.0/docs/source/en/main_classes/output.md' },
  gpt2: { label: 'openai-community/gpt2 config.json (Hugging Face, revision 607a30d7)', url: 'https://huggingface.co/openai-community/gpt2/blob/607a30d783dfa663caf39e06633721c8d4cfcd7e/config.json' },
};

export const WORK = {
  lead: 'Use this when you want to read or change a value inside a PyTorch model that you did not write, without editing its code.',
  rows: [
    { want: 'Read one layer\'s output.', do: 'Register a forward hook on that module that saves its output and returns nothing. Keep the handle.', check: 'Run the model with and without the hook: the final output must be identical.' },
    { want: 'Replace one layer\'s output.', do: 'Return the new value from the forward hook (same shape and type as the old one). Return nothing everywhere else.', check: 'Print the shape before and after, and run once with the replacement set to the original value: the result must not move.' },
    { want: 'Stop hooks from piling up.', do: 'Call `handle.remove()` when the experiment ends, or wrap the hooks in a `with` block that removes them even when the code fails.', check: 'After the run, look at the module\'s hook table (`module._forward_hooks`): it must be empty.' },
    { want: 'Keep the saved values from filling memory.', do: 'Work out batch × tokens × width × bytes × layers first. Save only the layers and positions you need, in a smaller number format, or save a statistic.', check: 'Compare the sum with the memory you have before the first run, and read the real figure from the allocator after.' },
    { want: 'Reach a value that is not a module\'s output.', do: 'Check the library\'s own options first (for Transformers, `output_hidden_states=True`), or use a tool that wraps those values in hook points (a later lesson on TransformerLens).', check: 'Compare the last saved layer with the model\'s own final hidden state; they can differ.' },
  ],
};

export const DEEPER = [
  { title: 'PyTorch nn.Module source', url: SOURCES.torchModule.url, why: 'The exact rules: when each hook runs, what its return value does, and the order. Read the call method near the end of the hook section.' },
  { title: 'Hugging Face model outputs', url: SOURCES.hfOutput.url, why: 'The built-in way to get every layer\'s hidden state without a hook, and the note on why the last one can differ.' },
  { title: 'GPT-2 config.json', url: SOURCES.gpt2.url, why: 'Where the width, layer count and longest text come from for the memory sums.' },
];

export function quiz() {
  const s = story(), t = s.t, b = s.b;
  return [
    { q: 'A forward hook returns nothing. What happens to the layer\'s output?',
      a: `Nothing: it passes on unchanged. In PyTorch's own code the output is replaced only when the hook's result is not None. In our toy a saving hook left the final output at ${EXPR.clean}.` },
    { q: 'A forward hook returns a new value. Whose value do the later layers see?',
      a: `The new one. Our toy replaced the output of l2 with zeros and the final output moved from ${EXPR.clean} to ${EXPR.zero}, a change of ${t.zeroGap}.` },
    { q: 'Two hooks sit on one layer: first one that zeroes, then one that saves. What does the saver hold, and how do you change that?',
      a: `The zeros, ${EXPR.afterZero}, because hooks run in the order they were added and the second gets the first one's result. Register the saver with ${CMD.prepend} and it holds the real output, ${EXPR.beforeZero}.` },
    { q: `You saved every layer of GPT-2 for a batch of ${BILL.batch} texts of full length on every pass and never cleared the saved values. How big does the pile get?`,
      a: `${FORMULA.bill}: ${EXPR.row} is ${fmtMB(b.layerB)} per layer, ${fmtMB(b.allB)} for all ${GPT2.layers} layers per pass, ${fmtGB(b.kept)} after ${fmtInt(BILL.passes)} passes. Our arithmetic, one saved output per layer.` },
    { q: 'You want the attention scores inside a layer. Why can a plain forward hook fail to give them?',
      a: 'A hook is attached to a module and sees what that module takes in and gives out. Attention scores are computed inside a module\'s forward code; unless that step is its own module, no hook sits around it (our reading). Library options and tools that add hook points fix this.' },
  ];
}
